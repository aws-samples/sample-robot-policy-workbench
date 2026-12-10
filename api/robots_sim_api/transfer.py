"""Transfer report (design §5.11): what a trained policy showed in Isaac Lab next to what it does in robots-sim.

For a training job: per policy (ours, NVIDIA's pretrained one registered with it, the bundled firmware policy where the
robot has one), the Isaac Lab evaluation, the parity check, and every robots-sim run that used it (with its suite).
For an expert's dataset: the runs that replayed it or started a policy on its recorded starts (``REPLAY_DATASET``).
For the Models page: per model, its runs' episodes and successes in robots-sim.

Nothing is stored for this: it is joined from the training record and the run headers on every request.
"""
from __future__ import annotations

from typing import Any

from . import isolation
from .router import Router
from .runs import RunNotFound, RunStore, describe_run
from .serialization import to_json_safe


def _run_row(store: RunStore, h: dict[str, Any]) -> dict[str, Any] | None:
    try:
        d = describe_run(store, h["runId"])
    except RunNotFound:
        return None
    m = d.get("metrics") or {}
    scored = (m.get("done") or 0) - (m.get("infrastructureFailures") or 0)
    return {"runId": h["runId"], "name": h.get("name"), "status": d.get("status"), "suiteId": h.get("suiteId"),
            "suiteLabel": h.get("suiteLabel"), "scene": h.get("scene"), "task": h.get("task"),
            "controller": h.get("controller"), "model": h.get("model"), "episodes": scored,
            "successes": m.get("successes"), "successRate": m.get("successRate"),
            "successRateCI95": m.get("successRateCI95"), "falls": m.get("falls"), "collisions": m.get("collisions"),
            "createdAt": h.get("createdAt")}


def _total(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eps = sum(r.get("episodes") or 0 for r in rows)
    ok = sum(r.get("successes") or 0 for r in rows)
    return {"runs": len(rows), "episodes": eps, "successes": ok, "successRate": (ok / eps) if eps else None,
            "falls": sum(r.get("falls") or 0 for r in rows)}


def training_transfer(store: RunStore, t: dict[str, Any]) -> dict[str, Any]:
    headers = [to_json_safe(h) for h in store.list_headers()]
    robot = t.get("robot")
    ev = ((t.get("media") or {}).get("evaluation") or {})
    ours = (t.get("model") or {}).get("name")
    extra = [m["model"]["name"] for m in t.get("extraModels") or [] if (m.get("model") or {}).get("name")]
    policies: list[dict[str, Any]] = []

    def runs_of(model: str | None, suites: set[str] | None = None) -> list[dict[str, Any]]:
        out = []
        for h in headers:
            if h.get("robot") != robot or h.get("model") != model:
                continue
            if suites is not None and h.get("suiteId") not in suites:
                continue
            row = _run_row(store, h)
            if row and row["episodes"]:
                out.append(row)
        return sorted(out, key=lambda r: r.get("createdAt") or "", reverse=True)

    if ours:
        rows = runs_of(ours)
        policies.append({"label": "ours", "model": ours, "isaacLab": ev.get("ours"), "parity": t.get("parity"),
                         "robotsSim": rows, "total": _total(rows)})
    for name in extra:
        rows = runs_of(name)
        policies.append({"label": "Isaac Lab pretrained", "model": name, "isaacLab": ev.get("reference"),
                         "robotsSim": rows, "total": _total(rows)})
    suites = {r["suiteId"] for p in policies for r in p["robotsSim"] if r.get("suiteId")}
    if suites and t.get("policyType") == "isaaclab_locomotion":
        rows = runs_of(None, suites)            # the bundled firmware policy in the same suites
        policies.append({"label": "bundled (NVIDIA)", "model": None, "isaacLab": None, "robotsSim": rows,
                         "total": _total(rows)})
    out: dict[str, Any] = {"trainingId": t.get("trainingId"), "robot": robot, "policies": policies}
    ds = (t.get("expertDataset") or {}).get("datasetId")
    if ds:
        rows = [r for r in (_run_row(store, h) for h in headers
                            if ((h.get("params") or {}).get("REPLAY_DATASET") == ds)) if r and r["episodes"]]
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            key = "replay of the demonstrations" if r["controller"] == "replay" else f"{r['controller']}: {r.get('model')}"
            groups.setdefault(key, []).append(r)
        out["dataset"] = {"datasetId": ds, "groups": [{"label": k, "runs": v, "total": _total(v)}
                                                     for k, v in sorted(groups.items())]}
    return out


def models_transfer(store: RunStore, visible=None) -> dict[str, Any]:
    """Per model: its robots-sim runs' scored episodes, successes and falls (the Models page)."""
    by: dict[str, list[dict[str, Any]]] = {}
    for h in isolation.keep(store.list_headers(), visible):
        h = to_json_safe(h)
        if h.get("model"):
            row = _run_row(store, h)
            if row and row["episodes"]:
                by.setdefault(h["model"], []).append(row)
    return {"models": {k: _total(v) for k, v in by.items()}}


def register_routes(router: Router, store: RunStore, get_training, prefix: str = "/v1") -> None:
    router.add("GET", f"{prefix}/trainings/{{trainingId}}/transfer",
               lambda req: training_transfer(store, get_training(req.path_params["trainingId"])))
    router.add("GET", f"{prefix}/models-transfer", lambda req: models_transfer(store, visible=isolation.predicate(req, "run", "runId")))
