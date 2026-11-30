"""EventBridge target for "ECS Task State Change" (STOPPED) on the fleet cluster.

A task that dies before its runner writes a terminal state (image pull failure, OOM, instance loss, the simulator
never becoming ready) gets its run — and every episode without a verdict — marked ``failed`` with ECS's stop reason,
so a run never shows as running forever. Such failures are flagged as infrastructure failures (retryable).

A run marked ``deleting`` (DELETE while its task was alive) is purged here once its task has stopped: from then on
nothing can write to it any more.

A dataset converter task (``DATASET_ID`` override, Fargate on the same cluster) that stops before its job reported
a terminal state gets its dataset marked ``failed`` the same way; a dataset deleted while converting is purged.

The same function is the target of "SageMaker Training Job State Change" (the training stack's rule, design §5.10): a
robots-sim training job moves on to its next stage, fails, or registers its model (``trainings.on_job_event``).
"""
from __future__ import annotations

import os
import time
from typing import Any

from robots_sim_contracts.dataset import DATASET_ITEM, DATASET_PREFIX

from .runs import (HEADER, TERMINAL, ArtifactStore, Launcher, RunStore, TaskLogs, _launch, alive_tasks, default_launcher,
                   default_store, is_episode, purge_run, start_pending)

# a task ECS could not place for lack of GPU/CPU/memory on the fleet (all instances busy) is launched again rather than
# failing the run: a suite of several runs on a fleet of two instances queues instead of failing (design §8)
from .runs import CAPACITY_LAUNCHES as CAPACITY_RELAUNCHES  # noqa: E402 - one cap for both kinds of capacity refusal


def placement_failure(detail: dict[str, Any]) -> bool:
    """ECS gave up placing the task for lack of resources (``TaskFailedToStart``, ``RESOURCE:GPU`` / ``:MEMORY`` ...)."""
    return detail.get("stopCode") == "TaskFailedToStart" and "RESOURCE:" in str(detail.get("stoppedReason", ""))


def _env_of(detail: dict[str, Any]) -> dict[str, str]:
    env: dict[str, str] = {}
    for c in (detail.get("overrides") or {}).get("containerOverrides") or []:
        for kv in c.get("environment") or []:
            env[kv.get("name", "")] = kv.get("value", "")
    return env


def on_task_stopped(event: dict[str, Any], _context: Any = None) -> dict[str, Any]:
    if event.get("source") == "aws.sagemaker":
        from . import catalog, trainings

        store = default_store()
        catalog.set_trained_models(lambda: trainings.trained_models(store))
        # a finished job's evaluation run (training request ``evaluate``) is started from here
        trainings.set_evaluator(trainings.run_evaluator(store, default_launcher(), ArtifactStore(os.environ.get("DATA_BUCKET"))))
        return trainings.on_job_event(store, trainings.default_backend(), event)
    launcher = default_launcher()
    out = handle_stopped(event, default_store(), ArtifactStore(os.environ.get("DATA_BUCKET")), TaskLogs(), launcher)
    if (event.get("detail") or {}).get("lastStatus") == "STOPPED":
        try:
            # a task stopped, so an instance may be free: start a run that ECS refused for capacity (runs.start_pending)
            if started := start_pending(default_store(), launcher):
                out = {**out, "startedPending": started}
        except Exception as e:  # noqa: BLE001 - never lose the stopped task's handling
            out = {**out, "startPendingError": repr(e)[:300]}
    return out


def handle_stopped(event: dict[str, Any], store: RunStore, artifacts: ArtifactStore, logs: TaskLogs | None,
                   launcher: Launcher | None = None) -> dict[str, Any]:
    detail = event.get("detail") or {}
    if detail.get("lastStatus") != "STOPPED":
        return {"ignored": "not stopped"}
    env = _env_of(detail)
    if env.get("DATASET_ID"):
        return _dataset_stopped(store, artifacts, env["DATASET_ID"], detail)
    if env.get("MODEL_IMPORT"):
        return _model_import_stopped(store, env["MODEL_IMPORT"], detail)
    run_id = env.get("RUN_ID")
    if not run_id:
        return {"ignored": "no RUN_ID override"}
    items = store.get_run(run_id)
    header = next((i for i in items if i.get("itemId") == HEADER), None)
    if header is not None and header.get("deleting"):
        # purge once no task of the run can write to it any more (this event's task has stopped)
        others = [a for a in (alive_tasks(launcher, run_id, header) if launcher else []) if a != detail.get("taskArn")]
        if others:
            return {"waiting": others, "runId": run_id}
        if detail.get("taskArn"):
            header = {**header, "taskArns": list(dict.fromkeys([*(header.get("taskArns") or []), detail["taskArn"]]))}
        return {"purged": purge_run(store, artifacts, logs, run_id, header)}
    if header is None or header.get("status") in TERMINAL:
        if header is not None and detail.get("taskArn") and detail["taskArn"] == header.get("ecsTaskArn"):
            _stop_companions(launcher, run_id, detail["taskArn"])
        return {"ignored": "run unknown or already terminal", "runId": run_id}
    if header.get("ecsTaskArn") and detail.get("taskArn") and header["ecsTaskArn"] != detail["taskArn"]:
        return {"ignored": "an older attempt of this run, or its control task", "runId": run_id}
    if launcher is not None and placement_failure(detail) and int(header.get("capacityRelaunches", 0)) < CAPACITY_RELAUNCHES:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        n = int(header.get("capacityRelaunches", 0)) + 1
        store.update(run_id, HEADER, {"capacityRelaunches": n, "updatedAt": now,
                                      "note": f"No fleet instance was free ({detail.get('stoppedReason')}); queued again ({n})."})
        relaunched = _launch(store, launcher, {**header, "capacityRelaunches": n})
        return {"relaunched": run_id, "attempt": n, "status": relaunched.get("status")}
    exits = {c.get("name"): c.get("exitCode") for c in detail.get("containers") or []}
    reasons = [f"{c.get('name')}: {c.get('reason')}" for c in detail.get("containers") or [] if c.get("reason")]
    reason = f"task stopped before reporting: {detail.get('stoppedReason', 'unknown')} (exit codes {exits})"
    if reasons:
        reason += "; " + "; ".join(reasons)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for e in items:
        if is_episode(e) and e.get("status") not in TERMINAL:
            store.update(run_id, e["itemId"], {"status": "failed", "failureReason": "run stopped before this episode was scored",
                                               "infrastructureFailure": True, "updatedAt": now})
    store.update(run_id, HEADER, {"status": "failed", "phase": "error", "finishedAt": now, "updatedAt": now,
                                  "failureReason": reason[:2000], "ecsStopCode": detail.get("stopCode", ""),
                                  "infrastructureFailure": True})
    stopped = _stop_companions(launcher, run_id, detail.get("taskArn"))
    return {"marked": "failed", "runId": run_id, "reason": reason, **({"stoppedControl": stopped} if stopped else {})}


def _stop_companions(launcher: Launcher | None, run_id: str, run_task_arn: str | None) -> list[str]:
    """The run's simulation task has stopped: stop what it started (its control task, design §3.8), which would
    otherwise wait for a runner that is gone (it also exits by itself after CONTROL_IDLE_EXIT_S)."""
    if launcher is None:
        return []
    try:
        others = [a for a in launcher.live_tasks(run_id) if a != run_task_arn]
    except Exception:  # noqa: BLE001 - best effort
        return []
    for arn in others:
        launcher.cancel(arn, "the run's simulation task stopped")
    return others


def _model_import_stopped(store: RunStore, name: str, detail: dict[str, Any]) -> dict[str, Any]:
    """A model mirror task (POST /v1/models) that stopped before its job reported: the import failed."""
    from robots_sim_contracts.hub_model import MODEL_ITEM, MODEL_KEY_PREFIX

    item = next((i for i in store.get_run(MODEL_KEY_PREFIX + name) if i.get("itemId") == MODEL_ITEM), None)
    if item is None or item.get("status") in ("succeeded", "failed"):
        return {"ignored": "model import unknown or already terminal", "model": name}
    if item.get("ecsTaskArn") and detail.get("taskArn") and item["ecsTaskArn"] != detail["taskArn"]:
        return {"ignored": "another task of this import", "model": name}
    exits = {c.get("name"): c.get("exitCode") for c in detail.get("containers") or []}
    reason = f"model mirror task stopped before reporting: {detail.get('stoppedReason', 'unknown')} (exit codes {exits})"
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    store.update(MODEL_KEY_PREFIX + name, MODEL_ITEM, {"status": "failed", "failureReason": reason[:2000],
                                                      "finishedAt": now, "updatedAt": now})
    return {"marked": "failed", "model": name, "reason": reason}


def _dataset_stopped(store: RunStore, artifacts: ArtifactStore, dataset_id: str, detail: dict[str, Any]) -> dict[str, Any]:
    from .datasets import purge_dataset

    key = DATASET_PREFIX + dataset_id
    item = next((i for i in store.get_run(key) if i.get("itemId") == DATASET_ITEM), None)
    if item is not None and item.get("deleting"):
        return {"purged": purge_dataset(store, artifacts, dataset_id, item)}     # its job can't write any more
    if item is None or item.get("status") in TERMINAL:
        return {"ignored": "dataset unknown or already terminal", "datasetId": dataset_id}
    if item.get("ecsTaskArn") and detail.get("taskArn") and item["ecsTaskArn"] != detail["taskArn"]:
        return {"ignored": "another task of this dataset", "datasetId": dataset_id}
    exits = {c.get("name"): c.get("exitCode") for c in detail.get("containers") or []}
    reason = f"converter task stopped before reporting: {detail.get('stoppedReason', 'unknown')} (exit codes {exits})"
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    store.update(key, DATASET_ITEM, {"status": "failed", "failureReason": reason[:2000], "finishedAt": now, "updatedAt": now})
    return {"marked": "failed", "datasetId": dataset_id, "reason": reason}
