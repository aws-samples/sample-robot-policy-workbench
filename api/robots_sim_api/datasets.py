"""LeRobot v3 datasets (design §5.8): the scored episodes of one or more runs, converted by a job, or a public
LeRobot dataset imported from the Hugging Face Hub.

``POST /v1/datasets`` with ``runs`` checks the runs (finished, one robot that exports datasets, recorded with what the
export needs), records the dataset and starts the converter job (``robots-sim/dataset`` image, an ECS task on
Fargate: no GPU). The job owns the item from then on: status, progress, summary and where the files are. Every
episode is labelled by its ground-truth verdict; ``onlySuccess`` keeps the successes only.

``POST /v1/datasets`` with ``hub`` (``owner/name`` or a Hub URL, optional ``revision``) imports instead: the API
resolves the revision to a commit and checks that it is a public LeRobot v2.1 or v3.0 dataset of an acceptable size,
then the same job mirrors it at that commit (v2.1 converted to v3.0). The item records the source, the licence the
Hub declares and the robots whose layout the dataset matches (``compatibleRobots``).

Table: partition ``dataset#<id>``, sort key ``#dataset`` (run listings filter on ``#run`` and never see them).
S3: ``datasets/<id>/dataset/`` (the LeRobot tree) and, for exports, ``datasets/<id>/<name>.tar`` (the same, one
download).
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any

from robots_sim_contracts.dataset import DATASET_ITEM, DATASET_PREFIX, MAX_FPS, dataset_s3_prefix
from robots_sim_contracts.hub import (SUPPORTED_FORMATS, HubClient, HubError, camera_keys, dataset_files, licence_of,
                                      parse_repo, robot_fit, tree_url)

from . import isolation
from . import catalog, fleet
from .router import ApiError, Request, Router
from .runs import HEADER, TERMINAL, ArtifactStore, RunStore, is_episode

MAX_RUNS = int(os.environ.get("MAX_RUNS_PER_DATASET", "20"))
MAX_ACTIVE = int(os.environ.get("MAX_ACTIVE_DATASETS", "4"))           # conversions queued or running at once
MAX_IMPORT_BYTES = int(float(os.environ.get("MAX_IMPORT_GIB", "60")) * 2**30)   # the job has 100 GB of scratch
VIDEO_CODECS = ("libsvtav1", "h264")
NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def started_by(dataset_id: str) -> str:
    return f"dataset:{dataset_id}"[:36]


# ----------------------------------------------------------------------------- launcher


class DatasetLauncher(ABC):
    mode = "stub"

    @abstractmethod
    def launch(self, dataset_id: str, env: dict[str, str]) -> dict[str, Any]:
        """Start the converter task; {"ecsTaskArn": ...} or {"error": ...}."""

    def cancel(self, ecs_task_arn: str, reason: str) -> None:  # noqa: B027 - optional
        pass


class StubDatasetLauncher(DatasetLauncher):
    def launch(self, dataset_id: str, env: dict[str, str]) -> dict[str, Any]:
        return {"error": "stub: no converter job configured on this deployment (deploy the RobotsSimFleet stack)"}


class EcsDatasetLauncher(DatasetLauncher):
    """RunTask of the fleet's converter task definition on Fargate (fleet config ``dataset``)."""

    mode = "live"

    def __init__(self, cfg: dict[str, Any], client: Any = None) -> None:
        self.cfg, self._client = cfg, client

    @property
    def _ecs(self) -> Any:
        if self._client is None:
            import boto3  # lazy

            self._client = boto3.client("ecs")
        return self._client

    def launch(self, dataset_id: str, env: dict[str, str]) -> dict[str, Any]:
        c = self.cfg
        try:
            resp = self._ecs.run_task(
                cluster=c["cluster"], taskDefinition=c["taskDefinition"], count=1,
                capacityProviderStrategy=[{"capacityProvider": c.get("capacityProvider", "FARGATE"), "weight": 1}],
                networkConfiguration={"awsvpcConfiguration": {"subnets": c["subnets"], "securityGroups": c["securityGroups"],
                                                              "assignPublicIp": "DISABLED"}},
                overrides={"containerOverrides": [{"name": c.get("container", "dataset"),
                                                   "environment": [{"name": k, "value": v} for k, v in env.items()]}]},
                startedBy=started_by(dataset_id), tags=[{"key": "robots-sim:datasetId", "value": dataset_id}],
                propagateTags="TASK_DEFINITION", enableExecuteCommand=False)
        except Exception as exc:  # noqa: BLE001 - surfaced on the dataset item, never a 500
            return {"error": f"RunTask failed: {exc}"}
        if resp.get("failures"):
            f = resp["failures"][0]
            return {"error": f"RunTask failure: {f.get('reason')} {f.get('detail', '')}".strip()}
        return {"ecsTaskArn": resp["tasks"][0]["taskArn"]}

    def cancel(self, ecs_task_arn: str, reason: str) -> None:
        try:
            self._ecs.stop_task(cluster=self.cfg["cluster"], task=ecs_task_arn, reason=reason[:255])
        except Exception:  # noqa: BLE001
            pass


class FleetDatasetLauncher(DatasetLauncher):
    """The converter's task definition from the fleet config (SSM), read when needed; stub while absent."""

    def __init__(self, cfg: fleet.FleetConfig | None = None) -> None:
        self._cfg = cfg
        self._inner: DatasetLauncher | None = None
        self._for: Any = None

    def _resolve(self) -> DatasetLauncher:
        cfg = (self._cfg or fleet.default()).get() or {}
        ds = cfg.get("dataset")
        if ds is not self._for or self._inner is None:
            ok = ds and all(ds.get(k) for k in ("cluster", "taskDefinition", "subnets", "securityGroups"))
            self._inner, self._for = (EcsDatasetLauncher(ds) if ok else StubDatasetLauncher()), ds
        return self._inner

    @property
    def mode(self) -> str:  # type: ignore[override]
        return self._resolve().mode

    def launch(self, dataset_id: str, env: dict[str, str]) -> dict[str, Any]:
        return self._resolve().launch(dataset_id, env)

    def cancel(self, ecs_task_arn: str, reason: str) -> None:
        self._resolve().cancel(ecs_task_arn, reason)


# ----------------------------------------------------------------------------- domain


class DatasetNotFound(Exception):
    pass


def _key(dataset_id: str) -> str:
    return DATASET_PREFIX + dataset_id


def _get(store: RunStore, dataset_id: str) -> dict[str, Any]:
    item = next((i for i in store.get_run(_key(dataset_id)) if i.get("itemId") == DATASET_ITEM), None)
    if item is None:
        raise DatasetNotFound(dataset_id)
    return item


def _validate(store: RunStore, payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ApiError(400, "body must be a JSON object")
    runs = payload.get("runs")
    if not isinstance(runs, list) or not runs or not all(isinstance(r, str) and r for r in runs):
        raise ApiError(400, "'runs' must be a non-empty list of run ids")
    runs = list(dict.fromkeys(runs))
    if len(runs) > MAX_RUNS:
        raise ApiError(400, f"at most {MAX_RUNS} runs per dataset")
    headers, scored = [], 0
    for rid in runs:
        items = store.get_run(rid)
        h = next((i for i in items if i.get("itemId") == HEADER), None)
        if h is None:
            raise ApiError(400, f"run {rid!r} not found")
        if h.get("deleting"):
            raise ApiError(409, f"run {rid} is being deleted")
        if h.get("status") not in TERMINAL:
            raise ApiError(409, f"run {rid} is still {h.get('status')}: export it once it has finished")
        scored += sum(1 for e in items if is_episode(e) and e.get("verdict"))
        headers.append(h)
    robots = sorted({h["robot"] for h in headers})
    if len(robots) > 1:
        raise ApiError(400, f"a dataset has one embodiment; these runs use robots {robots}")
    robot = catalog.get("robots", robots[0])
    spec = catalog.dataset_summary(robot["doc"])
    if not spec:
        raise ApiError(400, f"robot {robot['name']!r} does not export datasets (no dataset section in its robot.yaml)")
    if spec["needs_record_dataset"]:
        missing = [h["runId"] for h in headers if not h.get("recordDataset")]
        if missing:
            raise ApiError(400, f"runs {missing} were recorded without recordDataset: their bags hold no camera frames "
                                "(start new runs with recordDataset)")
    if not scored:
        raise ApiError(400, "these runs have no scored episode")
    fps = payload.get("fps")
    if fps is not None and (not isinstance(fps, int) or isinstance(fps, bool) or not 1 <= fps <= MAX_FPS):
        raise ApiError(400, f"'fps' must be an integer in [1, {MAX_FPS}]")
    vcodec = payload.get("vcodec") or "libsvtav1"
    if vcodec not in VIDEO_CODECS:
        raise ApiError(400, f"'vcodec' must be one of {list(VIDEO_CODECS)}")
    tasks = sorted({h["task"] for h in headers})
    name = NAME_RE.sub("_", str(payload.get("name") or f"{robot['name']}_{'_'.join(tasks)}")).strip("._-")[:80]
    # the components (folders) and commits that produced the episodes, for a dataset made from component runs
    components = list({c["bundle"]: {k: c.get(k) for k in ("bundle", "name", "git")}
                       for h in headers if (c := h.get("component"))}.values())
    return {"runs": runs, "robot": robot["name"], "tasks": tasks, "controllers": sorted({h["controller"] for h in headers}),
            **({"components": components} if components else {}),
            "scenes": sorted({h["scene"] for h in headers}), "name": name or "dataset", "fps": fps or spec["fps"],
            "vcodec": vcodec, "onlySuccess": bool(payload.get("onlySuccess", False)),
            "trimIdle": bool(payload.get("trimIdle", True)), "scoredEpisodes": scored}


def _robot_specs() -> dict[str, dict[str, Any]]:
    """Every robot that exports datasets -> its layout (what an imported dataset is matched against)."""
    out = {}
    for r in catalog.load_catalog().get("robots", []):
        spec = catalog.dataset_summary(r["doc"])
        if spec:
            out[r["name"]] = spec
    return out


def _validate_import(store: RunStore, payload: dict[str, Any], hub: HubClient) -> dict[str, Any]:
    """Resolve ``hub``@``revision`` to a commit and check it can be mirrored; the job does the rest."""
    try:
        repo, rev = parse_repo(payload.get("hub"), payload.get("revision"))
        info = hub.dataset_info(repo, rev)
        commit = info["sha"]
        files = dataset_files(info)
        if not any(f["path"] == "meta/info.json" for f in files):
            raise ApiError(400, f"{repo}@{commit[:10]} has no meta/info.json: not a LeRobot dataset")
        meta = json.loads(hub.read_file(repo, commit, "meta/info.json"))
    except HubError as e:
        raise ApiError(e.status if e.status in (400, 404) else 502, str(e)) from e
    except ValueError as e:                                    # info.json is not JSON
        raise ApiError(400, f"{repo}: meta/info.json is unreadable ({e})") from e
    fmt = meta.get("codebase_version")
    if fmt not in SUPPORTED_FORMATS:
        raise ApiError(400, f"{repo} is a LeRobot {fmt} dataset; v2.1 (converted on import) and v3.0 can be imported")
    total = sum(f["size"] for f in files)
    if total > MAX_IMPORT_BYTES:
        raise ApiError(400, f"{repo} is {total / 2**30:.1f} GiB; at most {MAX_IMPORT_BYTES / 2**30:.0f} GiB can be imported")
    for d in store.list_items(DATASET_ITEM):                   # one mirror per commit
        src = d.get("source") or {}
        if d.get("origin") == "huggingface" and src.get("commit") == commit and d.get("status") != "failed" \
                and not d.get("deleting"):
            raise ApiError(409, f"{repo}@{commit[:10]} is already imported as dataset {d['datasetId']} ({d.get('name')})")
    features = meta.get("features") or {}
    fit = {name: robot_fit(features, spec) for name, spec in _robot_specs().items()}
    compatible = sorted(n for n, why in fit.items() if not why)
    codecs = sorted({str((features[k].get("info") or features[k].get("video_info") or {}).get("video.codec"))
                     for k in camera_keys(features) if features[k].get("dtype") == "video"} - {"None"})
    name = NAME_RE.sub("_", str(payload.get("name") or repo.split("/")[-1])).strip("._-")[:80]
    return {"origin": "huggingface",
            "source": {"hub": repo, "revision": rev, "commit": commit, "url": tree_url(repo, commit),
                       "licence": licence_of(info)},
            "runs": [], "robot": compatible[0] if len(compatible) == 1 else None, "compatibleRobots": compatible,
            "robotFit": {n: why for n, why in fit.items() if why}, "tasks": [], "scenes": [], "controllers": [],
            "name": name or "dataset", "fps": meta.get("fps"), "vcodec": ",".join(codecs) or None, "format": fmt,
            "expected": {"episodes": meta.get("total_episodes"), "frames": meta.get("total_frames"), "bytes": total,
                         "files": len(files), "robotType": meta.get("robot_type"), "cameras": camera_keys(features)},
            "onlySuccess": False, "trimIdle": False, "scoredEpisodes": 0}


MAX_MIX = 8


def _validate_mix(store: RunStore, payload: dict[str, Any]) -> dict[str, Any]:
    """``mix: [{dataset, episodes?}]``: finished LeRobot v3 datasets of one robot and frame rate; each gives its first
    ``episodes`` episodes (all when unset). The job checks the features match."""
    mix = payload.get("mix")
    if not isinstance(mix, list) or not 1 <= len(mix) <= MAX_MIX:
        raise ApiError(400, f"'mix' must be a list of 1 to {MAX_MIX} sources {{dataset, episodes?}}")
    sources, robots, fps, tasks, total = [], None, set(), [], 0
    for i, m in enumerate(mix):
        if not isinstance(m, dict) or not isinstance(m.get("dataset"), str):
            raise ApiError(400, f"mix[{i}] must be {{dataset: <id>, episodes?: <count>}}")
        try:
            d = _get(store, m["dataset"])
        except DatasetNotFound:
            raise ApiError(400, f"mix[{i}]: dataset {m['dataset']!r} not found") from None
        if d.get("deleting") or d.get("status") != "succeeded" or not d.get("datasetPrefix"):
            raise ApiError(409, f"mix[{i}]: dataset {d.get('name')} ({m['dataset']}) is {d.get('status')}: "
                                "only finished datasets mix")
        n = int((d.get("summary") or {}).get("episodes") or 0)
        k = m.get("episodes")
        if k is not None and (not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= n):
            raise ApiError(400, f"mix[{i}].episodes must be an integer in [1, {n}] (dataset {d.get('name')})")
        fits = set(d.get("compatibleRobots") or ([d["robot"]] if d.get("robot") else []))
        robots = fits if robots is None else robots & fits
        if not robots:
            raise ApiError(400, f"mix[{i}]: dataset {d.get('name')} fits no robot the earlier sources fit")
        fps.add(d.get("fps") or (d.get("summary") or {}).get("fps"))
        tasks += [t for t in d.get("tasks") or [] if t not in tasks]
        total += k or n
        sources.append({"datasetId": d["datasetId"], "name": d.get("name"), "datasetPrefix": d["datasetPrefix"],
                        "episodes": k, "of": n})
    if len(fps) > 1:
        raise ApiError(400, f"the sources are recorded at different frame rates ({sorted(map(str, fps))})")
    compatible = sorted(robots or [])
    name = NAME_RE.sub("_", str(payload.get("name") or "mix_" + "_".join(str(s["name"]) for s in sources))).strip("._-")[:80]
    return {"origin": "mix", "sources": sources, "runs": [], "robot": compatible[0] if len(compatible) == 1 else None,
            "compatibleRobots": compatible, "tasks": tasks, "scenes": [], "controllers": [], "name": name or "mix",
            "fps": next(iter(fps)), "expected": {"episodes": total}, "onlySuccess": False, "trimIdle": False,
            "scoredEpisodes": 0}


def create_dataset(store: RunStore, launcher: DatasetLauncher, payload: Any, *, user: str,
                   hub: HubClient | None = None) -> dict[str, Any]:
    if isinstance(payload, dict) and payload.get("mix") is not None:
        if payload.get("runs") or payload.get("hub") is not None:
            raise ApiError(400, "a dataset is exported from 'runs', imported from 'hub' or mixed from 'mix': one of them")
        req = _validate_mix(store, payload)
    elif isinstance(payload, dict) and payload.get("hub") is not None:
        if payload.get("runs"):
            raise ApiError(400, "a dataset is either exported from 'runs' or imported from 'hub', not both")
        req = _validate_import(store, payload, hub or HubClient(timeout_s=8.0))
    else:
        req = _validate(store, payload)
    active = [d for d in store.list_items(DATASET_ITEM) if d.get("status") not in TERMINAL]
    if len(active) >= MAX_ACTIVE:
        raise ApiError(429, f"{len(active)} conversions are already in progress (at most {MAX_ACTIVE}); try again "
                            "when one has finished")
    dataset_id = time.strftime("%Y%m%d-%H%M%S-", time.gmtime()) + uuid.uuid4().hex[:6]
    now = _now_iso()
    item = {"runId": _key(dataset_id), "itemId": DATASET_ITEM, "datasetId": dataset_id, **req, "createdAt": now,
            "updatedAt": now, **isolation.stamp(user), "status": "queued", "mode": launcher.mode,
            "prefix": dataset_s3_prefix(dataset_id)}
    from robots_sim_contracts.pricing import dataset_estimate
    item["estimate"] = dataset_estimate(episodes=req.get("scoredEpisodes") or (req.get("expected") or {}).get("episodes"),
                                        hub_bytes=(req.get("expected") or {}).get("bytes"))
    store.put(item)
    res = launcher.launch(dataset_id, {"DATASET_ID": dataset_id})
    if "ecsTaskArn" in res:
        store.update(_key(dataset_id), DATASET_ITEM, {"ecsTaskArn": res["ecsTaskArn"], "queuedAt": _now_iso()})
    else:
        store.update(_key(dataset_id), DATASET_ITEM, {"status": "failed", "failureReason": res.get("error", "launch failed"),
                                                      "finishedAt": _now_iso()})
    return _public(_get(store, dataset_id))


def _public(item: dict[str, Any], artifacts: ArtifactStore | None = None) -> dict[str, Any]:
    from robots_sim_contracts.pricing import dataset_cost

    out = {k: v for k, v in item.items() if k not in ("runId", "itemId")}
    # one shape for every origin (runs, huggingface, isaaclab_expert): the web app reads these unconditionally
    for k in ("runs", "tasks", "scenes", "controllers", "compatibleRobots"):
        if not isinstance(out.get(k), list):
            out[k] = []
    if not isinstance(out.get("robotFit"), dict):
        out["robotFit"] = {}
    if item.get("origin") != "isaaclab_expert" and item.get("createdAt") and item.get("finishedAt"):
        def ts(v: str) -> float:
            import calendar
            return calendar.timegm(time.strptime(v[:19], "%Y-%m-%dT%H:%M:%S"))
        try:
            out["cost"] = dataset_cost(ts(item["finishedAt"]) - ts(item["createdAt"]))      # design §1.1 F20
        except ValueError:
            pass
    if artifacts is not None and item.get("status") == "succeeded":
        out["urls"] = {k: artifacts.presign(v) for k, v in (("archive", item.get("archiveKey")),
                                                            ("info", f"{item.get('datasetPrefix', '')}meta/info.json"))
                       if v and item.get("datasetPrefix")}
        if item.get("datasetPrefix") and artifacts.bucket:
            out["s3Uri"] = f"s3://{artifacts.bucket}/{item['datasetPrefix']}"
    return out


def list_datasets(store: RunStore, limit: int = 50, visible=None) -> list[dict[str, Any]]:
    items = sorted(isolation.keep(store.list_items(DATASET_ITEM), visible), key=lambda i: i.get("createdAt", ""),
                   reverse=True)[:limit]
    return [_public(i) for i in items]


def describe_dataset(store: RunStore, artifacts: ArtifactStore, dataset_id: str) -> dict[str, Any]:
    return _public(_get(store, dataset_id), artifacts)


def purge_dataset(store: RunStore, artifacts: ArtifactStore, dataset_id: str, item: dict[str, Any] | None = None) -> dict[str, Any]:
    """Delete the dataset's files, then its item (last, so a failure part-way can be retried)."""
    item = item or _get(store, dataset_id)
    objects = artifacts.delete_prefix(item.get("prefix") or dataset_s3_prefix(dataset_id))
    n = store.delete_run(_key(dataset_id))
    return {"datasetId": dataset_id, "deleted": True, "objects": objects, "items": n}


def delete_dataset(store: RunStore, launcher: DatasetLauncher, artifacts: ArtifactStore, dataset_id: str, *,
                   user: str) -> tuple[int, dict[str, Any]]:
    """Delete the dataset's files and its item. A finished dataset goes now (200). While its job may still write,
    the job is stopped and the dataset marked ``deleting``; the stopped-task watcher purges it once ECS reports
    the task stopped (202). Calling again after DELETE_FORCE_AFTER_S purges regardless."""
    from .runs import DELETE_FORCE_AFTER_S, _parse_iso

    item = _get(store, dataset_id)
    t0 = _parse_iso(item.get("deleteRequestedAt"))
    forced = t0 is not None and time.time() - t0 > DELETE_FORCE_AFTER_S
    if item.get("status") not in TERMINAL and item.get("ecsTaskArn") and not forced:
        if not item.get("deleting"):
            launcher.cancel(item["ecsTaskArn"], f"dataset deleted by {user} {_now_iso()}")
            store.update(_key(dataset_id), DATASET_ITEM, {"deleting": True, "deleteRequestedAt": _now_iso(),
                                                          "deleteRequestedBy": user})
        return 202, {"datasetId": dataset_id, "deleting": True,
                     "note": "Stopping the conversion; the dataset is deleted as soon as its job has stopped."}
    return 200, purge_dataset(store, artifacts, dataset_id, item)


def register_routes(router: Router, store: RunStore, launcher: DatasetLauncher, artifacts: ArtifactStore,
                    prefix: str = "/v1", hub: HubClient | None = None) -> None:
    def _nf(fn):
        def wrapped(req: Request):
            try:
                return fn(req)
            except DatasetNotFound:
                raise ApiError(404, "dataset not found")
        return wrapped

    router.add("POST", f"{prefix}/datasets",
               lambda req: (202, create_dataset(store, launcher, req.body, user=req.user, hub=hub)))
    router.add("GET", f"{prefix}/datasets",
               lambda req: {"items": list_datasets(store, min(int(req.query.get("limit", 50)), 200),
                                                 visible=isolation.predicate(req, "dataset", "datasetId"))})
    router.add("GET", f"{prefix}/datasets/{{datasetId}}",
               _nf(lambda req: describe_dataset(store, artifacts, req.path_params["datasetId"])))
    router.add("DELETE", f"{prefix}/datasets/{{datasetId}}",
               _nf(lambda req: delete_dataset(store, launcher, artifacts, req.path_params["datasetId"], user=req.user)))
