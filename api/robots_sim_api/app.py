"""Assemble the HTTP API: catalog, runs, datasets, training, live view. Every /v1 route sits behind the Cognito JWT authorizer."""
from __future__ import annotations

import os
import re
from typing import Any

from . import catalog, components, datasets, hub_models, suites, trainings, transfer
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
    def all_catalog(_req):
        return {k: catalog.summaries(k) for k in KINDS}

    @router.route("GET", "/v1/catalog/{kind}")
    def kind_catalog(req):
        kind = req.path_params["kind"]
        if kind not in KINDS:
            raise ApiError(404, f"unknown catalog {kind!r}")
        return {"items": catalog.summaries(kind)}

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
