"""Assemble the HTTP API: catalog, runs, datasets, training, live view. Every /v1 route sits behind the Cognito JWT authorizer."""
from __future__ import annotations

import os
import re
from typing import Any

from . import catalog, components, datasets, hub_models, isolation, suites, trainings, transfer
from .live_view import get_live_view_credentials
from .router import ApiError, Router
from .runs import ArtifactStore, Launcher, RunStore, TaskLogs, default_launcher, default_store, register_routes

KINDS = ("robots", "scenes", "tasks", "controllers", "models")
# Members of this Cognito group (automated clients, such as an AI Researcher's user) may cancel, retry or delete only
# what they created; everyone else keeps the shared-deployment rights (design §8).
AUTOMATION_GROUP = "automation"
OWNED = [(re.compile(r"^/v1/runs/(?P<id>[^/]+)(?P<action>/cancel|/retry)?$"), "run"),
         (re.compile(r"^/v1/datasets/(?P<id>[^/]+)(?P<action>)$"), "dataset"),
         (re.compile(r"^/v1/trainings/(?P<id>[^/]+)(?P<action>/cancel)?$"), "training"),
         (re.compile(r"^/v1/models/(?P<id>[^/]+)(?P<action>)$"), "model")]


def owner_of(store: RunStore, kind: str, item_id: str) -> str | None:
    """Who created a run, dataset or training job (``createdBy``), or None when it does not exist."""
    try:
        if kind == "run":
            from .runs import HEADER
            head = next((i for i in store.get_run(item_id) if i.get("itemId") == HEADER), None)
            return head.get("createdBy") if head else None
        if kind == "dataset":
            return datasets._get(store, item_id).get("createdBy")
        if kind == "model":
            return hub_models._get(store, item_id).get("createdBy")
        return trainings._get(store, item_id).get("createdBy")
    except Exception:  # noqa: BLE001 - not found: the handler answers 404
        return None


TERMINAL_STATES = ("succeeded", "failed", "cancelled")


def _num(v):
    """A stored number as a float (DynamoDB returns Decimal), or None."""
    return None if v is None else float(v)


def list_costs(store: RunStore, launcher: Launcher, training: trainings.TrainingBackend, user: str,
               since: str | None = None) -> dict[str, Any]:
    """Every call of ``user`` that spends money (runs, dataset jobs, trainings) with its estimate and, once it has
    finished, its cost: what a caller with a budget reserves and settles (docs/autoresearch-integration-plan.md §5.3).
    Suites and experiments are their runs."""
    from .runs import RunNotFound, describe_run

    items: list[dict[str, Any]] = []

    def row(kind: str, rid: str, d: dict[str, Any]) -> dict[str, Any]:
        status = d.get("status")
        return {"kind": kind, "id": rid, "status": status, "final": status in TERMINAL_STATES,
                "createdAt": d.get("createdAt"), "finishedAt": d.get("finishedAt"),
                "estimateUsd": _num((d.get("estimate") or {}).get("usd")), "costUsd": _num((d.get("cost") or {}).get("usd")),
                **({"suiteId": d["suiteId"]} if d.get("suiteId") else {})}

    for h in store.list_headers():
        if h.get("createdBy") != user or (since and (h.get("createdAt") or "") < since):
            continue
        try:
            items.append(row("run", h["runId"], describe_run(store, h["runId"], launcher)))
        except RunNotFound:
            continue
    for d in store.list_items(datasets.DATASET_ITEM):
        if d.get("createdBy") == user and not (since and (d.get("createdAt") or "") < since):
            items.append(row("dataset", d["datasetId"], datasets._public(d)))
    for m in store.list_items(hub_models.MODEL_ITEM):
        if m.get("createdBy") == user and not (since and (m.get("createdAt") or "") < since):
            items.append(row("model", m["name"], hub_models.public(m)))
    for t in store.list_items(trainings.TRAINING_ITEM):
        if t.get("createdBy") == user and not (since and (t.get("createdAt") or "") < since):
            items.append(row("training", t["trainingId"], trainings._public(t, training)))
    items.sort(key=lambda i: i.get("createdAt") or "")
    spent = sum(i["costUsd"] or 0.0 for i in items if i["final"])
    # a running call is a reservation: its estimate, or its cost so far once that is higher
    pending = sum(max(i["costUsd"] or 0.0, i["estimateUsd"] or 0.0) for i in items if not i["final"])
    return {"user": user, "items": items, "finalUsd": round(spent, 2), "activeUsd": round(pending, 2)}


def automation_guard(store: RunStore):
    def guard(req) -> None:
        if AUTOMATION_GROUP not in req.groups or req.method not in ("POST", "DELETE"):
            return
        for regex, kind in OWNED:
            m = regex.match(req.path)
            # DELETE the record itself, or POST one of its actions (cancel, retry)
            if not m or bool(m.group("action")) != (req.method == "POST"):
                continue
            owner = owner_of(store, kind, m.group("id"))
            if owner is not None and owner != req.user:
                raise ApiError(403, f"{req.user} is in the {AUTOMATION_GROUP} group: it may change only what it "
                                    f"created (this {kind} was created by {owner})")
            return
    return guard


# the routes that name one item of another client: an isolated client gets 404 for one it may not see (design §9)
DETAIL = [(re.compile(r"^/v1/runs/(?P<id>[^/]+)(/.*)?$"), "run"),
          (re.compile(r"^/v1/suites/(?P<id>[^/]+)$"), "suite"),
          (re.compile(r"^/v1/datasets/(?P<id>[^/]+)(/.*)?$"), "dataset"),
          (re.compile(r"^/v1/models/(?P<id>[^/]+)$"), "model"),
          (re.compile(r"^/v1/trainings/(?P<id>[^/]+)(/.*)?$"), "training")]
NOT_FOUND = {"run": "run not found", "suite": "suite not found", "dataset": "dataset not found",
             "model": "model import not found", "training": "training job {id} not found"}


def item_of(store: RunStore, kind: str, item_id: str) -> dict[str, Any] | None:
    """The stored record of a run (its header), suite, dataset, imported model or training job, or None."""
    try:
        if kind == "run":
            from .runs import HEADER
            return next((i for i in store.get_run(item_id) if i.get("itemId") == HEADER), None)
        if kind == "suite":
            return suites._get(store, item_id)
        if kind == "dataset":
            return datasets._get(store, item_id)
        if kind == "model":
            return hub_models._get(store, item_id)
        return trainings._get(store, item_id)
    except Exception:  # noqa: BLE001 - not found: the handler answers 404
        return None


def _hidden(store: RunStore, kind: str, item_id: str, req) -> bool:
    item = item_of(store, kind, item_id)
    return item is not None and not isolation.visible(item, req, (kind, item_id))


def _catalog_model(name: str) -> dict[str, Any] | None:
    return next((m for m in catalog.load_catalog().get("models", []) if m.get("name") == name), None)


def _bundle_hidden(artifacts: ArtifactStore, bundle: str, req) -> bool:
    import json

    try:
        prov = json.loads(artifacts.get_text(f"sources/{bundle}/_provenance.json") or "null")
    except ValueError:
        prov = None
    return prov is not None and not isolation.bundle_visible(prov, req, bundle)


# keys of a request body that name an item by id or name (any depth: suite variants, dataset mixes)
REFERENCES = {"resumeFrom": "training", "trainingId": "training", "dataset": "dataset", "datasetId": "dataset",
              "runId": "run", "runs": "run", "initFrom": "catalog-model", "model": "catalog-model", "models": "catalog-model"}


def _references(body: Any):
    """(kind, id) of every item a request body names."""
    if isinstance(body, dict):
        for k, v in body.items():
            kind = REFERENCES.get(k)
            if k == "component" and isinstance(v, dict) and isinstance(v.get("bundle"), str):
                yield "bundle", v["bundle"]
            elif kind and isinstance(v, str) and v:
                yield kind, v
            elif kind and isinstance(v, list):
                yield from ((kind, x) for x in v if isinstance(x, str) and x)
            if isinstance(v, (dict, list)):
                yield from _references(v)
    elif isinstance(body, list):
        for x in body:
            yield from _references(x)


def isolation_guard(store: RunStore, artifacts: ArtifactStore):
    """An isolated client (group ``automation``, isolation.py) cannot read, change or name what another isolated client
    created: as far as it can tell, those items do not exist."""
    def guard(req) -> None:
        if not isolation.is_isolated(req):
            return
        for regex, kind in DETAIL:
            m = regex.match(req.path)
            if m:
                if _hidden(store, kind, m.group("id"), req):
                    raise ApiError(404, NOT_FOUND[kind].format(id=m.group("id")))
                break
        if req.path == "/v1/compare":
            for rid in str(req.query.get("runs", "")).split(","):
                if rid and _hidden(store, "run", rid, req):
                    raise ApiError(404, f"run {rid} not found")
        if req.method in ("POST", "PUT") and req.body:
            for kind, ref in _references(req.body):
                if kind == "bundle":
                    hidden = _bundle_hidden(artifacts, ref, req)
                elif kind == "catalog-model":
                    hidden = not isolation.visible(_catalog_model(ref), req, ("model", ref))
                else:
                    hidden = _hidden(store, kind, ref, req)
                if hidden:
                    raise ApiError(404 if kind != "catalog-model" else 400,
                                   f"unknown model {ref!r}" if kind == "catalog-model" else f"{kind} {ref} not found")
    return guard


def _visible_models(items: list[dict[str, Any]], req) -> list[dict[str, Any]]:
    return [m for m in items if isolation.visible(m, req, ("model", str(m.get("name"))))]


def _visible_catalog(kind: str, items: list[dict[str, Any]], req) -> list[dict[str, Any]]:
    """A catalog kind as the caller may see it: models filtered, and the model names that control stacks and robots list
    (``models``, ``firmware_models``) cut to the visible ones."""
    if not isolation.is_isolated(req):
        return items
    if kind == "models":
        return _visible_models(items, req)
    if kind not in ("controllers", "robots"):
        return items
    names = {m["name"] for m in _visible_models(catalog.load_catalog().get("models", []), req)}
    field = "models" if kind == "controllers" else "firmware_models"
    return [{**i, field: [n for n in i[field] if n in names]} if isinstance(i.get(field), list) else i for i in items]


LINEAGE_TTL_S = 30.0


def shared_lineage(store: RunStore) -> dict[str, set[str]]:
    """What the models and datasets people made were made from, transitively (isolation.py): every dataset, run, model,
    training job and component bundle that a person's training job, imported model or dataset (or anything already in this
    set) names. These are the baselines' resources, and an agent keeps full access to them. People's runs and suites are not
    roots: a person evaluating one project's model must not publish it to the other projects."""
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for h in store.list_headers():
        records[("run", str(h.get("runId")))] = h
    for kind, item, field in (("suite", suites.SUITE_ITEM, "suiteId"), ("dataset", datasets.DATASET_ITEM, "datasetId"),
                              ("model", hub_models.MODEL_ITEM, "name"), ("training", trainings.TRAINING_ITEM, "trainingId")):
        for i in store.list_items(item):
            records[(kind, str(i.get(field)))] = i
    by_model: dict[str, tuple[str, str]] = {}       # a trained model is its training job; an imported one its import record
    for (kind, ident), r in records.items():
        if kind == "training" and isinstance(r.get("model"), dict) and r["model"].get("name"):
            by_model[r["model"]["name"]] = ("training", ident)
        elif kind == "model":
            by_model[ident] = ("model", ident)
    shared: dict[str, set[str]] = {k: set() for k in ("run", "suite", "dataset", "model", "training", "bundle")}
    todo = [key for key, r in records.items()
            if key[0] in ("training", "model", "dataset") and r.get("scope") != isolation.ISOLATED]
    seen = set(todo)

    def reach(kind: str, ref: str) -> None:
        shared[kind].add(ref)
        nxt = by_model.get(ref) if kind == "model" else (kind, ref)
        if nxt is not None and kind != "bundle" and nxt not in seen:
            seen.add(nxt)
            todo.append(nxt)

    while todo:
        key = todo.pop()
        r = records.get(key)
        if r is None:
            continue
        for kind, ref in _references({k: v for k, v in r.items() if k not in ("runId", "itemId")}):
            reach({"catalog-model": "model"}.get(kind, kind), ref)
        for row in (r.get("runs") or []) if key[0] == "suite" else []:          # a suite's runs
            if isinstance(row, dict) and row.get("runId"):
                reach("run", str(row["runId"]))
        for src in (r.get("sources") or []) if key[0] == "dataset" else []:     # a mix's sources
            if isinstance(src, dict) and src.get("datasetId"):
                reach("dataset", str(src["datasetId"]))
    return shared


def lineage_provider(store: RunStore):
    """``shared_lineage``, cached for ``LINEAGE_TTL_S`` (computed only when an isolated client meets another one's item)."""
    import time

    cache: dict[str, Any] = {"at": -1e9, "value": None}

    def provider() -> dict[str, set[str]]:
        if cache["value"] is None or time.monotonic() - cache["at"] > LINEAGE_TTL_S:
            cache.update(at=time.monotonic(), value=shared_lineage(store))
        return cache["value"]
    return provider


def build_app(store: RunStore | None = None, launcher: Launcher | None = None, artifacts: ArtifactStore | None = None,
              logs: TaskLogs | None = None, dataset_launcher: datasets.DatasetLauncher | None = None,
              hub: datasets.HubClient | None = None, training: trainings.TrainingBackend | None = None) -> Router:
    store = store or default_store()
    launcher = launcher or default_launcher()
    dataset_launcher = dataset_launcher or (datasets.FleetDatasetLauncher() if os.environ.get("FLEET_CONFIG_PARAM")
                                            else datasets.StubDatasetLauncher())
    artifacts = artifacts or ArtifactStore(os.environ.get("DATA_BUCKET"))
    training = training or trainings.default_backend()
    # trained models (design §5.10) join the packaged ones in the catalog
    # and so do the checkpoints imported from the Hub (POST /v1/models)
    catalog.set_trained_models(lambda: [*trainings.trained_models(store), *hub_models.imported_models(store)])
    router = Router()
    # first: another isolated client's item does not exist for the caller (a 403 would name its creator)
    isolation.set_lineage(lineage_provider(store))
    router.guards.append(isolation_guard(store, artifacts))
    router.guards.append(automation_guard(store))

    @router.route("GET", "/health")
    def health(_req):
        return {"ok": True, "mode": launcher.mode}

    @router.route("GET", "/v1/me")
    def me(req):
        return {"user": req.user, "fleet": launcher.mode, "training": training.mode}

    @router.route("GET", "/v1/costs")
    def costs(req):
        return list_costs(store, launcher, training, req.user, req.query.get("since") or None)

    @router.route("GET", "/v1/catalog")
    def all_catalog(req):
        return {k: _visible_catalog(k, catalog.summaries(k), req) for k in KINDS}     # other clients' models left out

    @router.route("GET", "/v1/catalog/{kind}")
    def kind_catalog(req):
        kind = req.path_params["kind"]
        if kind not in KINDS:
            raise ApiError(404, f"unknown catalog {kind!r}")
        return {"items": _visible_catalog(kind, catalog.summaries(kind), req)}

    @router.route("GET", "/v1/catalog/scenes/{name}/preview")
    def scene_preview(req):
        item = catalog.get("scenes", req.path_params["name"])
        url = catalog.preview_url(item)
        if not url:
            raise ApiError(404, "no preview for this scene")
        return {"url": url}

    @router.route("GET", "/v1/catalog/{kind}/{name}/model")
    def item_model(req):
        kind = req.path_params["kind"]
        if kind not in ("robots", "scenes"):
            raise ApiError(404, "3D previews exist for robots and scenes")
        item = catalog.get(kind, req.path_params["name"])
        url = catalog.model_url(item)
        if not url:
            raise ApiError(404, item.get("model_note") or "no 3D preview for this package")
        return {"url": url, "bytes": item.get("model_bytes")}

    @router.route("GET", "/v1/live-view/{channel}/credentials")
    def live_creds(req):
        return get_live_view_credentials(req.path_params["channel"])

    register_routes(router, store, launcher, artifacts, logs=logs or TaskLogs())
    suites.register_routes(router, store, launcher, artifacts)
    components.register_routes(router, artifacts)
    datasets.register_routes(router, store, dataset_launcher, artifacts, hub=hub)
    hub_models.register_routes(router, store, dataset_launcher, artifacts, hub=hub)
    trainings.register_routes(router, store, training, artifacts)
    trainings.set_evaluator(trainings.run_evaluator(store, launcher, artifacts))
    def _training(tid: str):
        try:
            return trainings._get(store, tid)
        except trainings.TrainingNotFound as e:
            raise ApiError(404, f"training job {tid} not found") from e

    transfer.register_routes(router, store, _training)
    return router
