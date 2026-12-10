"""Models imported from the Hugging Face Hub (``POST /v1/models``): the API form of ``scripts/add_hf_model.py``.

The API resolves ``hub``@``revision`` to a commit, reads the checkpoint's ``config.json`` to write its ``model.yaml``,
checks a control stack here runs that policy type for the robot, and starts the dataset job image's model mirror
(``MODEL_IMPORT=<name>``, Fargate), which copies and verifies every file into ``models/hub/<name>/``. Once it has
succeeded the model is in the catalog like a trained one (runs fetch it with ``MODEL_PREFIX``).

    POST   /v1/models          {hub, revision?, name?, robot, task?}   -> 202 the import
    GET    /v1/models          the imports
    GET    /v1/models/{name}
    DELETE /v1/models/{name}   its files and its item
"""
from __future__ import annotations

import re
import time
from typing import Any

from robots_sim_contracts.hub import HubClient, HubError
from robots_sim_contracts.hub_model import (MAX_BYTES, MODEL_ITEM, MODEL_KEY_PREFIX, PREFIX, model_doc, model_files,
                                            parse_model_repo, read_config)
from robots_sim_contracts.packages import model_fits

from . import isolation
from . import catalog
from .datasets import DatasetLauncher
from .router import ApiError, Request, Router

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,62}$")
TERMINAL = ("succeeded", "failed")
MAX_ACTIVE = 4


class ModelNotFound(Exception):
    pass


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _key(name: str) -> str:
    return MODEL_KEY_PREFIX + name


def model_prefix(name: str) -> str:
    return f"{PREFIX}/{name}"


def _get(store, name: str) -> dict[str, Any]:
    item = next((i for i in store.get_run(_key(name)) if i.get("itemId") == MODEL_ITEM), None)
    if item is None:
        raise ModelNotFound(name)
    return item


def imported_models(store) -> list[dict[str, Any]]:
    """Catalog entries (``catalog.load_catalog`` shape) of every imported model that is mirrored."""
    out = []
    for m in store.list_items(MODEL_ITEM):
        if m.get("status") != "succeeded" or m.get("deleting"):
            continue
        doc = m["model"]
        out.append({"name": doc["name"], "display_name": doc.get("display_name", doc["name"]),
                    "description": doc.get("description", ""), "doc": doc, "policy_type": doc.get("policy_type"),
                    "robots": list(doc.get("robots") or []), "size_bytes": m.get("bytes"), "imported": True,
                    **isolation.inherit(m),
                    "package_prefix": m["packagePrefix"]})
    return out


def _validate(store, payload: Any, hub: HubClient) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ApiError(400, "body must be a JSON object")
    robot = payload.get("robot")
    if not isinstance(robot, str) or not robot:
        raise ApiError(400, "'robot' must name the robot package the checkpoint was trained for")
    robot_item = catalog.get("robots", robot)
    try:
        repo, rev = parse_model_repo(payload.get("hub"), payload.get("revision"))
        info = hub.model_info(repo, rev)
        commit = info["sha"]
        files = model_files(repo, info)
        if not any(f["name"] == "config.json" for f in files):
            raise ApiError(400, f"{repo}@{commit[:10]} has no config.json: not a LeRobot policy checkpoint")
        if not any(f["name"].endswith(".safetensors") for f in files):
            raise ApiError(400, f"{repo}@{commit[:10]} has no .safetensors weights at its top level")
        cfg = read_config(hub.read_model_file(repo, commit, "config.json"), repo, commit)
    except HubError as e:
        raise ApiError(e.status if e.status in (400, 404) else 502, str(e)) from e
    total = sum(f["size"] for f in files)
    if total > MAX_BYTES:
        raise ApiError(400, f"{repo} is {total / 2**30:.1f} GiB; at most {MAX_BYTES / 2**30:.0f} GiB can be imported")
    name = str(payload.get("name") or "").strip() or re.sub(r"[^a-z0-9_]", "_", repo.split("/")[-1].lower()).strip("_")
    if not NAME_RE.match(name):
        raise ApiError(400, "'name' must be 3-63 lower-case letters, digits or underscores, starting with a letter "
                            "(it becomes the model's package name)")
    if any(m["name"] == name for m in catalog.load_catalog().get("models", [])):
        raise ApiError(409, f"a model called {name!r} exists already")
    for m in store.list_items(MODEL_ITEM):
        if m.get("name") == name and m.get("status") != "failed" and not m.get("deleting"):
            raise ApiError(409, f"model {name!r} is being imported already ({m.get('status')})")
    task = payload.get("task")
    doc = model_doc(repo=repo, commit=commit, info=info, config=cfg, name=name, robots=[robot],
                    tasks=[task] if isinstance(task, str) and task else [], branch=None if rev == commit else rev)
    stacks = [c["name"] for c in catalog.load_catalog().get("controllers", []) if model_fits(c["doc"], doc, robot_item["doc"])]
    if not stacks:
        raise ApiError(400, f"no control stack here runs {cfg.get('type')} policies for robot {robot}")
    return {"name": name, "model": doc, "files": files, "bytes": total, "controlStacks": stacks,
            "source": {"hub": repo, "revision": rev, "commit": commit, "url": doc["source"]["url"],
                       "licence": doc.get("licence")}}


def create_model(store, launcher: DatasetLauncher, payload: Any, *, user: str, hub: HubClient | None = None) -> dict[str, Any]:
    req = _validate(store, payload, hub or HubClient(timeout_s=8.0))
    active = [m for m in store.list_items(MODEL_ITEM) if m.get("status") not in TERMINAL]
    if len(active) >= MAX_ACTIVE:
        raise ApiError(429, f"{len(active)} model imports are in progress (at most {MAX_ACTIVE}); try again later")
    from robots_sim_contracts.pricing import dataset_estimate

    now, name = _now_iso(), req["name"]
    store.delete_run(_key(name))                                  # a failed earlier import of the same name
    store.put({"runId": _key(name), "itemId": MODEL_ITEM, **req, "status": "queued", "createdAt": now, "updatedAt": now,
               **isolation.stamp(user), "mode": launcher.mode, "packagePrefix": model_prefix(name),
               "estimate": dataset_estimate(hub_bytes=req["bytes"])})
    res = launcher.launch(f"model-{name}", {"MODEL_IMPORT": name})
    if "ecsTaskArn" in res:
        store.update(_key(name), MODEL_ITEM, {"ecsTaskArn": res["ecsTaskArn"], "queuedAt": _now_iso()})
    else:
        store.update(_key(name), MODEL_ITEM, {"status": "failed", "failureReason": res.get("error", "launch failed"),
                                              "finishedAt": _now_iso()})
    return public(_get(store, name))


def public(item: dict[str, Any]) -> dict[str, Any]:
    from robots_sim_contracts.pricing import dataset_cost

    out = {k: v for k, v in item.items() if k not in ("runId", "itemId", "files")}
    out["files"] = len(item.get("files") or [])
    t0, t1 = item.get("startedAt"), item.get("finishedAt") if item.get("status") in TERMINAL else None
    if t0:
        def ts(v: str) -> float:
            return time.mktime(time.strptime(v, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
        out["cost"] = dataset_cost((ts(t1) if t1 else time.time()) - ts(t0))
    return out


def list_models(store, visible=None) -> list[dict[str, Any]]:
    return sorted((public(m) for m in isolation.keep(store.list_items(MODEL_ITEM), visible) if not m.get("deleting")),
                  key=lambda m: m.get("createdAt") or "", reverse=True)


def delete_model(store, launcher: DatasetLauncher, artifacts, name: str) -> dict[str, Any]:
    item = _get(store, name)
    if item.get("status") not in TERMINAL and item.get("ecsTaskArn"):
        launcher.cancel(item["ecsTaskArn"], "model deleted")
    objects = artifacts.delete_prefix(item.get("packagePrefix") or model_prefix(name))
    n = store.delete_run(_key(name))
    catalog.invalidate()
    return {"name": name, "deleted": True, "objects": objects, "items": n}


def register_routes(router: Router, store, launcher: DatasetLauncher, artifacts, prefix: str = "/v1",
                    hub: HubClient | None = None) -> None:
    def _nf(fn):
        def wrapped(req: Request):
            try:
                return fn(req)
            except ModelNotFound:
                raise ApiError(404, "model import not found")
        return wrapped

    router.add("POST", f"{prefix}/models", lambda req: (202, create_model(store, launcher, req.body, user=req.user, hub=hub)))
    router.add("GET", f"{prefix}/models", lambda req: {"items": list_models(store, visible=isolation.predicate(req, "model", "name"))})
    router.add("GET", f"{prefix}/models/{{name}}", _nf(lambda req: public(_get(store, req.path_params["name"]))))
    router.add("DELETE", f"{prefix}/models/{{name}}",
               _nf(lambda req: delete_model(store, launcher, artifacts, req.path_params["name"])))
