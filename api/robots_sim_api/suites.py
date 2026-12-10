"""Run suites (design §1.1 F18): several runs on the same episodes, compared pairwise.

``POST /v1/suites`` takes one scene, task, seed and episode count and a list of **variants** (each a robot, control stack
and/or model), starts one run per variant (the episodes are generated from scene, task and seed, so every variant meets
the same instances) and records the suite. ``GET /v1/suites/{id}`` reports each run's status and metrics and, once two
or more have finished, the paired comparison of every pair (``runs.compare``: McNemar on the shared episodes). The same
mechanism serves the locomotion patrol (bundled vs Isaac Lab pretrained vs ours), controller A vs B benchmarks (design.md
L10) and trained VLAs against reference models (L11).

Table: partition ``suite#<id>``, sort key ``#suite``; each run's header carries ``suiteId``.
"""
from __future__ import annotations

import itertools
import time
import uuid
from typing import Any

from . import isolation
from .router import ApiError, Request, Router
from .runs import HEADER, TERMINAL, ArtifactStore, Launcher, RunNotFound, RunStore, compare, create_run, describe_run
from .serialization import to_json_safe

SUITE_PREFIX = "suite#"
SUITE_ITEM = "#suite"
MAX_VARIANTS = 6
SHARED = ("scene", "task", "episodes", "seed")
PER_VARIANT = ("robot", "controller", "model", "params", "component")


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _get(store: RunStore, suite_id: str) -> dict[str, Any]:
    item = next((i for i in store.get_run(SUITE_PREFIX + suite_id) if i.get("itemId") == SUITE_ITEM), None)
    if item is None:
        raise ApiError(404, "suite not found")
    return to_json_safe(item)


def create_suite(store: RunStore, launcher: Launcher, artifacts: ArtifactStore, payload: Any, *, user: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ApiError(400, "body must be a JSON object")
    variants = payload.get("variants")
    if not isinstance(variants, list) or not 1 <= len(variants) <= MAX_VARIANTS:
        raise ApiError(400, f"'variants' must list 1 to {MAX_VARIANTS} variants ({{robot, controller, model}})")
    base = {k: payload[k] for k in ("robot", "controller", *SHARED, "recordVideo", "liveView") if k in payload}
    bodies = []
    for i, v in enumerate(variants):
        if not isinstance(v, dict) or set(v) - set(PER_VARIANT) - {"label"}:
            raise ApiError(400, f"variant {i + 1}: only {list(PER_VARIANT)} and 'label' may differ between the runs")
        label = str(v.get("label") or v.get("model") or (v.get("component") or {}).get("bundle", "")[:8] or v.get("controller") or v.get("robot") or f"variant {i + 1}")[:60]
        own = {k: v[k] for k in PER_VARIANT if k in v}
        if own.get("component") is not None:                   # a folder's policy runs on the component stack
            own.setdefault("controller", "component")
        bodies.append((label, {**base, "liveView": False, **own,
                               "name": f"{payload.get('name') or 'suite'}: {label}"[:120]}))
    if len({lbl for lbl, _ in bodies}) != len(bodies):
        raise ApiError(400, "variant labels must be distinct")
    suite_id = time.strftime("%Y%m%d-%H%M%S-", time.gmtime()) + uuid.uuid4().hex[:4]
    runs, estimate = [], 0.0
    for label, body in bodies:
        run = create_run(store, launcher, artifacts, body, user=user)       # validates each variant (400 on the first bad)
        store.update(run["runId"], HEADER, {"suiteId": suite_id, "suiteLabel": label})
        runs.append({"label": label, "runId": run["runId"]})
        estimate += float((run.get("estimate") or {}).get("usd") or 0.0)     # DynamoDB returns a Decimal
    now = _now_iso()
    store.put({"runId": SUITE_PREFIX + suite_id, "itemId": SUITE_ITEM, "suiteId": suite_id,
               "name": str(payload.get("name") or f"suite {suite_id}")[:120], "createdAt": now, **isolation.stamp(user),
               **{k: base.get(k) for k in SHARED}, "runs": runs,
               "estimate": {"usd": round(estimate, 2), "basis": "the sum of its runs' upper estimates"}})
    return describe_suite(store, suite_id, launcher)


def describe_suite(store: RunStore, suite_id: str, launcher: Launcher | None = None) -> dict[str, Any]:
    s = _get(store, suite_id)
    rows, finished = [], []
    for r in s["runs"]:
        try:
            d = describe_run(store, r["runId"], launcher)
        except RunNotFound:
            rows.append({**r, "status": "deleted"})
            continue
        m = d.get("metrics") or {}
        rows.append({**r, "status": d.get("status"), "phase": d.get("phase"), "robot": d.get("robot"), "controller": d.get("controller"),
                     "model": d.get("model"), "metrics": {k: m.get(k) for k in ("total", "done", "successes", "successRate",
                                                                               "successRateCI95", "falls", "collisions",
                                                                               "meanDurationS", "infrastructureFailures",
                                                                               "itemsPlacedMean", "itemsPlacedCI95",
                                                                               "itemsEverMean", "itemsTotal",
                                                                               "itemsPlacedFraction")},
                     "cost": d.get("cost")})
        # only runs with scored episodes are compared (a run whose episodes all failed for infrastructure is not)
        if d.get("status") in TERMINAL and (m.get("done") or 0) > (m.get("infrastructureFailures") or 0):
            finished.append(r)
    pairs = []
    for a, b in itertools.combinations(finished, 2):
        try:
            c = compare(store, a["runId"], b["runId"])
        except ApiError as e:
            pairs.append({"a": a["label"], "b": b["label"], "error": e.message})
            continue
        pairs.append({"a": a["label"], "b": b["label"], **{k: c.get(k) for k in (
            "verdict", "paired", "discordant", "pMcNemar", "pFisher", "meanDurationBothS", "episodesNeeded",
            "items")}})
    total = sum(((r.get("cost") or {}).get("usd") or 0.0) for r in rows)
    return {**{k: v for k, v in s.items() if k not in ("runId", "itemId")}, "runs": rows, "pairs": pairs,
            "status": "done" if all(r.get("status") in TERMINAL or r.get("status") == "deleted" for r in rows) else "running",
            "costUsd": round(total, 2)}


def list_suites(store: RunStore, limit: int = 50, visible=None) -> list[dict[str, Any]]:
    items = sorted(isolation.keep((to_json_safe(i) for i in store.list_items(SUITE_ITEM)), visible),
                   key=lambda i: i.get("createdAt", ""), reverse=True)[:limit]
    return [{k: v for k, v in i.items() if k not in ("runId", "itemId")} for i in items]


def register_routes(router: Router, store: RunStore, launcher: Launcher, artifacts: ArtifactStore,
                    prefix: str = "/v1") -> None:
    router.add("POST", f"{prefix}/suites", lambda req: (202, create_suite(store, launcher, artifacts, req.body, user=req.user)))
    router.add("GET", f"{prefix}/suites", lambda req: {"items": list_suites(store, min(int(req.query.get("limit", 50)), 200),
                                                                               visible=isolation.predicate(req, "suite", "suiteId"))})
    router.add("GET", f"{prefix}/suites/{{suiteId}}", lambda req: describe_suite(store, req.path_params["suiteId"], launcher))


__all__ = ["create_suite", "describe_suite", "list_suites", "register_routes", "Request"]
