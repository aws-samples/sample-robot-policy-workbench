"""The demo job of a finished training (``POST /v1/trainings/{id}/demo``, Record Demo; design §5.15): a separate
SageMaker job that renders a clip with the training's own checkpoint, plugin and overrides. A failed demo never changes
the training's own status.
"""
from __future__ import annotations

from typing import Any

from robots_sim_contracts import solution_user_agent, trainers
from robots_sim_contracts.training import RL_RECIPES, capacity_error, checkpoint_prefix, job_name, training_s3_prefix

from .router import ApiError
from .runs import RunStore
from .training_jobs import _busy_types, _chain, _chain_free, _rl_hps, _stuck_on_capacity
from .training_store import JobExists, TrainingBackend, _get, _now_iso, _set
from .training_views import _public


DEMO_MAX_RUNTIME_S = 40 * 60


DEMO_MAX_MOVES = 3                    # a demo job moved to another instance type this many times stays where it is


DEMO_MAX_ATTEMPTS_KEPT = 10


def _media_root(tid: str, recipe: str) -> str:
    return f"{checkpoint_prefix(tid, 'train')}{recipe}/media/"


def _demo_spec(backend: TrainingBackend, t: dict[str, Any], inst: str, attempt: int) -> dict[str, Any]:
    """The job that renders a clip for a finished Sprout training: the training's own hyperparameters (its plugin and overrides, so a
    checkpoint of its own algorithm loads) with ``demo=true``, its newest checkpoint in S3, and the media folder it leaves the clip in."""
    cfg = backend.config()
    bucket = cfg["bucket"]
    image = backend.rl_image_uri()
    if not image:
        raise RuntimeError("the RL training image is not built yet (infrastructure/scripts/build_images.sh with IMAGES=rl)")
    tid, recipe = t["trainingId"], t["recipe"]
    hps = _rl_hps({**t, "resumeFrom": None, "initFrom": None, "spot": False}, smoke=False, bucket=bucket,
                  publish_s3=f"s3://{bucket}/{checkpoint_prefix(tid, 'train')}{recipe}/published/")
    hps.update(demo="true", stage="demo", media="false",
               checkpoint_s3=f"s3://{bucket}/{checkpoint_prefix(tid, 'train')}{recipe}/logs/",
               media_s3=f"s3://{bucket}/{_media_root(tid, recipe)}")
    for k in ("resume_s3", "sync_every_s", "train_wall_s", "video"):
        hps.pop(k, None)
    return {
        "TrainingJobName": job_name(tid, "demo", attempt),
        "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File"},
        "RoleArn": cfg["roleArn"], "HyperParameters": hps,
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/{training_s3_prefix(tid)}demo/output/"},
        "ResourceConfig": {"InstanceType": inst, "InstanceCount": 1, "VolumeSizeInGB": int(cfg.get("volumeGb") or 100)},
        "StoppingCondition": {"MaxRuntimeInSeconds": DEMO_MAX_RUNTIME_S},
        "EnableNetworkIsolation": False, "ProfilerConfig": {"DisableProfiler": True},
        "Environment": {"PYTHONUNBUFFERED": "1", **solution_user_agent.job_environment()},
        "Tags": [{"Key": "project", "Value": "robots-sim"}, {"Key": "robots-sim:trainingId", "Value": tid},
                 {"Key": "robots-sim:stage", "Value": "demo"}, {"Key": "robots-sim:kind", "Value": "rl"}],
    }


def _create_demo_job(backend: TrainingBackend, t: dict[str, Any], inst: str, attempt: int) -> tuple[str, int, Exception | None]:
    """Create the demo job under the first free name from ``attempt`` on: a name that belongs to a finished job (an earlier try) is
    skipped, a name that belongs to a job still running means the same request already started it. Returns (name, attempt, error)."""
    for _ in range(100):
        name = job_name(t["trainingId"], "demo", attempt)
        try:
            backend.create_job(_demo_spec(backend, t, inst, attempt))
            return name, attempt, None
        except JobExists:
            d = backend.describe(name)
            if d and d.get("TrainingJobStatus") in ("Completed", "Failed", "Stopped"):
                attempt += 1
                continue
            return name, attempt, None
        except Exception as e:  # noqa: BLE001 - the caller decides: capacity, a race, or a real failure
            return name, attempt, e
    raise RuntimeError(f"no free name for the demo job of {t['trainingId']}")


def _start_demo(store: RunStore, backend: TrainingBackend, t: dict[str, Any], *, user: str | None = None,
                skip: tuple[str, ...] = ()) -> dict[str, Any]:
    """Start (or restart on another instance type) the demo job of a finished training; it waits when every type it can use is busy."""
    tid = t["trainingId"]
    prev = dict(t.get("demo") or {})
    attempts = list(prev.get("attempts") or [])
    attempt = max(int(prev.get("attempt") or 0) + 1 if prev.get("job") else 1, len(attempts) + 1)
    busy = _busy_types(store, but=tid)
    for inst in [i for i in _chain(backend, t) if i not in skip and i not in busy]:
        name, attempt, err = _create_demo_job(backend, t, inst, attempt)
        if err is not None:
            try:
                exists = backend.describe(name) is not None
            except Exception:  # noqa: BLE001
                exists = False
            if not exists:
                if capacity_error(str(err)):
                    attempts.append({"instanceType": inst, "job": name, "reason": str(err)[:300], "at": _now_iso()})
                    attempt += 1
                    continue
                _set(store, tid, {"demo": {**prev, "status": "failed", "job": name, "instanceType": inst, "attempt": attempt,
                                           "attempts": attempts[-DEMO_MAX_ATTEMPTS_KEPT:],
                                           "failureReason": f"could not start the demo job: {err}"[:500], "endedAt": _now_iso()}})
                return _get(store, tid)
        # startedAt is this job's: the capacity fallback measures how long THIS job has waited for an instance
        _set(store, tid, {"demo": {"status": "running", "job": name, "instanceType": inst, "attempt": attempt,
                                   "startedAt": _now_iso(), "requestedAt": prev.get("requestedAt") or _now_iso(),
                                   "requestedBy": user or prev.get("requestedBy"),
                                   **({"attempts": attempts[-DEMO_MAX_ATTEMPTS_KEPT:]} if attempts else {})}})
        return _get(store, tid)
    why = "; ".join(f"{a['instanceType']}: {a['reason'][:120]}" for a in attempts[-3:]) or \
        f"every instance type it can use is busy ({sorted(busy & set(_chain(backend, t)))})"
    _set(store, tid, {"demo": {**prev, "status": "waiting", "job": None, "attempts": attempts[-DEMO_MAX_ATTEMPTS_KEPT:],
                               "attempt": attempt - 1 if attempts else 0,
                               "waitingReason": why[:500], "requestedBy": user or prev.get("requestedBy"),
                               "requestedAt": prev.get("requestedAt") or _now_iso()}})
    return _get(store, tid)


def start_demo(store: RunStore, backend: TrainingBackend, training_id: str, *, user: str, force: bool = False) -> dict[str, Any]:
    """``POST /v1/trainings/{id}/demo``: render the demo clip of a finished Sprout training, the same result ``video: true`` gives at
    training time, but afterwards and for a training with a plugin. The training itself is not touched."""
    t = _get(store, training_id)
    r = RL_RECIPES.get(t["recipe"]) or {}
    if not trainers.supports(r, "demo"):
        raise ApiError(400, f"recipe {t['recipe']} does not take a demo clip (its job records its own reel)")
    if t.get("status") != "succeeded":
        raise ApiError(409, f"training job {training_id} is {t.get('status')}: a demo needs a finished, successful training")
    demo = t.get("demo") or {}
    if demo.get("status") in ("running", "waiting"):
        raise ApiError(409, f"a demo is already being recorded for {training_id} ({demo['status']})")
    if ((t.get("media") or {}).get("videos") or {}).get("final") and not force:
        raise ApiError(409, f"training job {training_id} has a demo clip already (send force: true to record it again)")
    if backend.mode != "live":
        raise ApiError(400, "recording a demo needs a live deployment")
    fresh = {k: v for k, v in demo.items() if k in ("attempt", "job")}          # a new request: no earlier attempts, no earlier clock
    return _public(_start_demo(store, backend, {**t, "demo": fresh or None}, user=user), backend)


def advance_demo(store: RunStore, backend: TrainingBackend, training_id: str,
                 desc: dict[str, Any] | None = None) -> dict[str, Any]:
    """Move a training's demo job on by what SageMaker reports. A failed demo never changes the training's own status."""
    t = _get(store, training_id)
    demo = t.get("demo") or {}
    if demo.get("status") == "waiting":
        return _start_demo(store, backend, t) if _chain_free(store, backend, t) else t
    if demo.get("status") != "running" or not demo.get("job"):
        return t
    name = demo["job"]
    if desc is None or desc.get("TrainingJobName") != name:
        desc = backend.describe(name)
    if not desc:
        return t
    status = desc.get("TrainingJobStatus")
    if status in ("Completed", "Failed", "Stopped") and not desc.get("BillableTimeInSeconds"):
        desc = backend.describe(name) or desc
    ended = {"endedAt": _now_iso(), "billableSeconds": desc.get("BillableTimeInSeconds")}
    if status in ("Failed", "Stopped"):
        reason = desc.get("FailureReason") or f"the demo job ended {status} ({desc.get('SecondaryStatus')})"
        _set(store, training_id, {"demo": {**demo, **ended, "status": "failed", "failureReason": reason[:500]}})
    elif status == "Completed":
        res = backend.read_json(_media_root(training_id, t["recipe"]) + "demo.json") or {}
        if res.get("ok") and res.get("video"):
            media = dict(t.get("media") or {})
            media.setdefault("reel", [])
            media.setdefault("errors", [])
            media.setdefault("reference", None)
            media["prefix"] = f"{checkpoint_prefix(training_id, 'train')}{t['recipe']}/"
            media["videos"] = {**(media.get("videos") or {}), "final": res["video"]}
            if res.get("renderCheck"):                 # where the renderer drew the robot against the physics (fauna_clip.py)
                media["renderCheck"] = res["renderCheck"]
            _set(store, training_id, {"media": media, "demo": {
                **demo, **ended, "status": "succeeded",
                **({"movedM": res["moved_m"]} if res.get("moved_m") is not None else {}),
                **({"note": "; ".join(res["errors"])[:500]} if res.get("errors") else {})}})
        else:
            why = "; ".join(res.get("errors") or []) or "the demo job wrote no result"
            _set(store, training_id, {"demo": {**demo, **ended, "status": "failed", "failureReason": why[:500]}})
    else:
        msg = ((desc.get("SecondaryStatusTransitions") or [{}])[-1] or {}).get("StatusMessage")
        if len(demo.get("attempts") or []) < DEMO_MAX_MOVES and _stuck_on_capacity(demo, desc, msg) and \
                [i for i in _chain(backend, t) if i != demo.get("instanceType") and i not in _busy_types(store, but=training_id)]:
            backend.stop(name)
            attempts = list(demo.get("attempts") or []) + [{"instanceType": demo.get("instanceType"), "job": name,
                                                            "reason": (msg or "")[:300], "at": _now_iso(), "stopped": True}]
            return _start_demo(store, backend, {**t, "demo": {**demo, "attempts": attempts}}, skip=(demo.get("instanceType"),))
        if demo.get("secondaryStatus") != desc.get("SecondaryStatus") or demo.get("message") != msg:
            _set(store, training_id, {"demo": {**demo, "secondaryStatus": desc.get("SecondaryStatus"), "message": msg}})
    return _get(store, training_id)
