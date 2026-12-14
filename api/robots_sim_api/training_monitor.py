"""What can be seen of a training job while it runs, and after (design §5.10, "Observability").

``GET /v1/trainings/{id}/monitor?stage=smoke|train`` gathers, for one stage's SageMaker job:

  job          SageMaker's own record: status, the secondary-status timeline (Starting, Pending, Downloading,
               Training, Uploading, Interrupted...) with durations, billable vs training seconds (Spot savings),
               instance, time limit and how much of it is left
  progress     step / total, rate, ETA, and how long ago the last metrics point was logged
  series       one point per lerobot log line (every log_freq steps): loss, gradient norm, learning rate, update
               and data-loading time per step, samples/s, GPU memory, rate (the trainer's [metrics] lines in
               CloudWatch Logs; raw lerobot lines for jobs from before the tap)
  hardware     SageMaker's host metrics for the instance (CloudWatch, 1 min): GPU and GPU-memory utilisation, CPU,
               memory, disk
  phases       the trainer's own sections (dataset check, training, held-out evaluation, publish), from its log
  datasetCheck the dataset check's OK / WARN / FAIL lines
  errors       the last error-looking log lines
  checkpoints  the checkpoints mirrored to S3 so far: step, size, when
  evals        the held-out evaluation of every evaluated checkpoint: error vs holding still, overall and per joint
  health       findings computed from all of the above (NaN loss, stalled, data-bound, idle GPU, slower than the
               smoke test, time limit at risk, held-out error rising, not beating holding still, Spot interruptions)

``GET /v1/trainings/{id}/logs?stage=...&limit=N`` is the log tail (progress bars left out).
"""
from __future__ import annotations

import math
import re
import statistics
import time
from typing import Any

from robots_sim_contracts.training import checkpoint_prefix
from robots_sim_contracts.training_metrics import METRICS_PREFIX, parse_metrics_line, parse_step_line, parse_tqdm

HOST_METRICS = ["GPUUtilization", "GPUMemoryUtilization", "CPUUtilization", "MemoryUtilization", "DiskUtilization"]
# what the monitor reads from the log (a CloudWatch filter pattern: any of these terms)
LOG_PATTERN = '?"[metrics]" ?"smpl:" ?"===" ?"WARN " ?"FAIL " ?"FATAL" ?"Traceback" ?"Error" ?"WARNING: evaluation"'
PHASES = [("dataset sanity", "Dataset check"), ("training ->", "Training"), ("held-out evaluation", "Held-out evaluation"),
          ("done: ", "Publish + reload check"), ("SIGTERM", "Interrupted (SIGTERM)"), ("=== done ===", "Published")]
CHECK_RE = re.compile(r"^(OK|WARN|FAIL)\s+(.*)")
BENIGN = ("flash-attn", "torchcodec", "UserWarning", "FutureWarning", "deprecat", "Deprecat", "warnings.warn")


def _ts(v: Any) -> float | None:
    if v is None:
        return None
    if hasattr(v, "timestamp"):
        return v.timestamp()
    if isinstance(v, (int, float)):
        return float(v)
    try:
        import datetime as dt

        return dt.datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def job_view(desc: dict[str, Any] | None, now: float) -> dict[str, Any] | None:
    if not desc:
        return None
    tr = []
    for x in desc.get("SecondaryStatusTransitions") or []:
        a, b = _ts(x.get("StartTime")), _ts(x.get("EndTime"))
        tr.append({"status": x.get("Status"), "start": a, "end": b, "message": x.get("StatusMessage"),
                   "durationS": round((b or now) - a, 1) if a else None})
    started = _ts(desc.get("TrainingStartTime")) or _ts(desc.get("CreationTime"))
    ended = _ts(desc.get("TrainingEndTime"))
    cap = (desc.get("StoppingCondition") or {}).get("MaxRuntimeInSeconds")
    billable, training = desc.get("BillableTimeInSeconds"), desc.get("TrainingTimeInSeconds")
    elapsed = ((ended or now) - started) if started else None
    return {"name": desc.get("TrainingJobName"), "status": desc.get("TrainingJobStatus"),
            "secondaryStatus": desc.get("SecondaryStatus"), "failureReason": desc.get("FailureReason"),
            "instanceType": (desc.get("ResourceConfig") or {}).get("InstanceType"),
            "spot": bool(desc.get("EnableManagedSpotTraining")), "transitions": tr,
            "createdAt": _ts(desc.get("CreationTime")), "startedAt": started, "endedAt": ended,
            "elapsedS": round(elapsed, 1) if elapsed is not None else None, "maxRuntimeS": cap,
            "remainingS": round(cap - elapsed, 1) if cap and elapsed is not None and not ended else None,
            "billableS": billable, "trainingS": training,
            "spotSavingsPct": round(100 * (1 - billable / training), 1) if billable and training and desc.get(
                "EnableManagedSpotTraining") else None,
            "interruptions": sum(1 for x in tr if x["status"] == "Interrupted")}


def series_from_events(events: list[tuple[int, str]]) -> list[dict[str, Any]]:
    """Metrics points with their time: the tap's [metrics] lines (they carry "t"), else the raw lerobot lines."""
    tapped = [(ts, parse_metrics_line(m)) for ts, m in events if METRICS_PREFIX in m]
    if any(p for _, p in tapped):
        return [{**p, "t": p.get("t") or ts / 1000} for ts, p in tapped if p]
    out, bar = [], None
    for ts, m in events:
        p = parse_step_line(m, bar)
        bar = parse_tqdm(m) or bar
        if p:
            out.append({**p, "t": ts / 1000})
    return out


def log_view(events: list[tuple[int, str]]) -> dict[str, Any]:
    points = series_from_events(events)
    phases, check, errors = [], [], []
    for ts, m in events:
        line = m.strip()
        if line.startswith("==="):
            label = next((name for key, name in PHASES if key in line), None)
            if label and not any(p["label"] == label for p in phases):
                phases.append({"label": label, "t": ts / 1000, "line": line[:200]})
        cm = CHECK_RE.match(line)
        if cm:
            check.append({"level": cm.group(1), "message": cm.group(2)[:300]})
        elif any(k in line for k in ("FATAL", "Traceback", "Error", "WARNING: evaluation")) and not any(b in line for b in BENIGN):
            errors.append({"t": ts / 1000, "message": line[:400]})
    for i, p in enumerate(phases):
        nxt = phases[i + 1]["t"] if i + 1 < len(phases) else None
        p["durationS"] = round(nxt - p["t"], 1) if nxt else None
    return {"series": points, "phases": phases, "datasetCheck": check, "errors": errors[-10:]}


def checkpoints_view(objects: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    by: dict[str, dict[str, Any]] = {}
    for o in objects:
        rest = o["key"][len(prefix):].split("/")
        if len(rest) < 2 or not rest[0].isdigit():
            continue
        c = by.setdefault(rest[0], {"name": rest[0], "step": int(rest[0]), "bytes": 0, "files": 0, "modified": 0.0,
                                    "weights": False, "optimizerState": False})
        c["bytes"] += o["size"]
        c["files"] += 1
        c["modified"] = max(c["modified"], o["modified"])
        c["weights"] |= o["key"].endswith("pretrained_model/model.safetensors")
        c["optimizerState"] |= "/training_state/" in o["key"]
    return sorted(by.values(), key=lambda c: c["step"])


def eval_view(name: str, d: dict[str, Any], joint_names: list[str]) -> dict[str, Any] | None:
    try:
        allj = d["mae"]["all"]["all_joints"]
    except (KeyError, TypeError):
        return None
    digits = "".join(ch for ch in name if ch.isdigit())
    per = (d.get("per_dim") or {}).get("all") or {}
    joints = []
    for i, (k, v) in enumerate(sorted(per.items(), key=lambda kv: int("".join(c for c in kv[0] if c.isdigit()) or 0))):
        if v.get("model") is None:
            continue
        joints.append({"name": joint_names[i] if i < len(joint_names) else k, "mae": v["model"], "hold": v.get("hold"),
                       "ratio": round(v["model"] / v["hold"], 3) if v.get("hold") else None})
    mae, hold = allj.get("model"), allj.get("hold")
    return {"checkpoint": name.removeprefix("eval_").removesuffix(".json"), "step": int(digits) if digits else None,
            "mae": mae, "hold": hold, "ratio": round(mae / hold, 3) if mae is not None and hold else None,
            "joints": joints, "episodes": d.get("episodes"), "stride": d.get("stride"), "samples": d.get("n_samples")}


def health(job: dict[str, Any] | None, logv: dict[str, Any], hw: dict[str, list], evals: list[dict[str, Any]],
           progress: dict[str, Any] | None, smoke_rate: float | None, now: float) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []

    def add(level: str, code: str, message: str) -> None:
        out.append({"level": level, "code": code, "message": message})

    pts = logv["series"]
    bad = next((p for p in pts if "loss" in p and not _finite(p["loss"])), None)       # an RL job logs no loss: its series has no key
    if bad:
        add("error", "loss_not_finite", f"the loss is {bad.get('loss')} at step {bad.get('step')}: training diverged")
    running = job and job["status"] == "InProgress" and job["secondaryStatus"] == "Training"
    if running and pts and progress and progress.get("lastPointAgeS") is not None:
        rate = progress.get("rate") or 1.0
        interval = (pts[-1]["step"] - pts[-2]["step"]) / rate if len(pts) > 1 and pts[-1].get("step") else 60
        if progress["lastPointAgeS"] > max(600, 5 * interval) and progress.get("step") != progress.get("total"):
            add("warning", "stalled", f"no training progress logged for {progress['lastPointAgeS'] / 60:.0f} min "
                                      f"(expected every {interval:.0f} s)")
    steady = [p for p in pts[2:] if _finite(p.get("data_s")) and _finite(p.get("update_s"))]
    if len(steady) >= 3:
        d, u = statistics.median(p["data_s"] for p in steady[-10:]), statistics.median(p["update_s"] for p in steady[-10:])
        if u and d > 0.3 * u:
            add("warning", "data_bound", f"data loading takes {d:.3f} s per step against {u:.3f} s of compute: the GPU "
                                         "waits on the data loader (more workers, or a smaller video resolution)")
    if smoke_rate and progress and progress.get("rate") and progress["rate"] < 0.8 * smoke_rate:
        add("warning", "slower_than_smoke", f"{progress['rate']:.2f} steps/s, {100 * progress['rate'] / smoke_rate:.0f} % "
                                            f"of the smoke test's {smoke_rate:.2f}")
    if running and job.get("remainingS") is not None and progress and progress.get("etaS") is not None \
            and progress["etaS"] + 20 * 60 > job["remainingS"]:
        add("warning", "time_limit", f"ETA {progress['etaS'] / 60:.0f} min + evaluation, but only "
                                     f"{job['remainingS'] / 60:.0f} min left of the time limit")
    # GPU utilisation over the trainer's own Training phase only (evaluation and upload legitimately idle the GPU)
    tr = next((i for i, p in enumerate(logv["phases"]) if p["label"] == "Training"), None)
    if tr is not None:
        a = logv["phases"][tr]["t"] + 180                      # past data-loader and compile warm-up
        b = logv["phases"][tr + 1]["t"] if tr + 1 < len(logv["phases"]) else now
        gpu = [v for t, v in hw.get("GPUUtilization") or [] if a <= t <= b]
        if len(gpu) >= 5 and statistics.mean(gpu) < 40:
            add("info", "gpu_idle", f"GPU utilisation averages {statistics.mean(gpu):.0f} % while training: the "
                                    "instance is larger than the job needs or the job is bound elsewhere")
    for name, label, limit in (("GPUMemoryUtilization", "GPU memory", 95), ("MemoryUtilization", "memory", 95),
                               ("DiskUtilization", "disk", 90)):
        series = [v for t, v in hw.get(name) or []]
        if series and max(series) >= limit:
            add("warning", f"{name}_high", f"{label} reached {max(series):.0f} %")
    gmem = [v for t, v in hw.get("GPUMemoryUtilization") or []]
    if len(gmem) >= 3 and max(gmem) < 30:
        mem_gb = max((p.get("gpu_mem_gb") or 0) for p in pts) if pts else None
        add("info", "gpu_memory_headroom", f"the job uses at most {max(gmem):.0f} % of the GPU memory"
            + (f" ({mem_gb:.1f} GB)" if mem_gb else "") + ": a larger batch would fit (or a smaller GPU would do)")
    rl = any("reward" in p for p in pts)
    if rl:
        rewards = [p["reward"] for p in pts if "reward" in p]
        if any(not _finite(r) for r in rewards):
            add("error", "reward_not_finite", "the mean reward is not a finite number: training diverged")
        elif len(rewards) >= 20:
            k = max(3, len(rewards) // 5)
            first, last = statistics.mean(rewards[:k]), statistics.mean(rewards[-k:])
            if last <= first:
                add("warning", "reward_flat", f"the mean reward has not improved: {first:.2f} over the first {k} "
                                              f"iterations, {last:.2f} over the last {k}")
    finite = [p for p in pts if _finite(p.get("loss"))] if not rl else []   # an RL value loss is not a convergence signal
    if len(finite) >= 8:
        tail = finite[-max(2, len(finite) // 5):]
        best = min(p["loss"] for p in finite)
        last = statistics.mean(p["loss"] for p in tail)
        if best > 0 and last > 1.5 * best:
            add("warning", "loss_rising", f"the loss averages {last:.3f} over the last points, {last / best:.1f}x its "
                                          f"minimum {best:.3f}")
    scored = [e for e in evals if e.get("ratio") is not None and e.get("step") is not None]
    if scored:
        best = min(scored, key=lambda e: e["ratio"])
        last = max(scored, key=lambda e: e["step"])
        if last["ratio"] >= 1.0:
            add("warning", "no_better_than_hold", f"the held-out error is {last['ratio']:.2f}x holding still: the model "
                                                  "does not beat a robot that does not move")
        if best is not last and last["ratio"] > 1.05 * best["ratio"]:
            add("warning", "overfitting", f"the held-out error rose from {best['ratio']:.3f}x at step {best['step']} to "
                                          f"{last['ratio']:.3f}x at step {last['step']}: later steps may overfit")
    if job and job.get("interruptions"):
        add("info", "spot_interrupted", f"interrupted {job['interruptions']} time(s) (Spot); resumed from checkpoints")
    for c in logv["datasetCheck"]:
        if c["level"] == "FAIL":
            add("error", "dataset_check", c["message"])
    for e in logv["errors"][-3:]:
        add("warning", "log_error", e["message"])
    return out


def monitor(t: dict[str, Any], stage: str, backend: Any, joint_names: list[str], now: float | None = None) -> dict[str, Any]:
    now = now or time.time()
    st = (t.get("stages") or {}).get(stage) or {}
    name = st.get("job")
    if not name:
        return {"stage": stage, "available": False}
    rk = {"region": st["region"]} if st.get("region") else {}          # a job in a GPU region: its logs and metrics are there
    desc = backend.describe(name, **rk)
    job = job_view(desc, now)
    logv = log_view(backend.log_events(name, LOG_PATTERN, **rk))
    pts = logv["series"]
    last = pts[-1] if pts else None
    progress = None
    if last and last.get("step") is not None:
        total = last.get("total") or (t.get("steps") if stage == "train" else 200)
        rate = last.get("rate")
        progress = {"step": last["step"], "total": total, "pct": round(100 * last["step"] / total, 1) if total else None,
                    "rate": rate, "etaS": round((total - last["step"]) / rate) if rate and total else None,
                    "lastPointAgeS": round(now - last["t"], 1) if last.get("t") else None}
        if job and job["status"] != "InProgress":
            progress["etaS"] = 0 if job["status"] == "Completed" else None
    hw = {}
    if job and job.get("startedAt"):
        hw = backend.metric_data(name, HOST_METRICS, job["startedAt"] - 60, (job.get("endedAt") or now) + 60, **rk)
    base = f"{checkpoint_prefix(t['trainingId'], stage)}{t['recipe']}/"
    objects = backend.list_objects(base)
    ckpts = checkpoints_view(objects, base + "train/checkpoints/")
    evals = []
    for o in objects:
        rel = o["key"][len(base):]
        if rel.startswith("eval/eval_") and rel.endswith(".json"):
            d = backend.read_json(o["key"])
            v = eval_view(rel.split("/", 1)[1], d or {}, joint_names)
            if v:
                evals.append(v)
    evals.sort(key=lambda e: (e["step"] is None, e["step"] or 0))
    smoke_rate = (t.get("smokeResult") or {}).get("stepRate") if stage == "train" else None
    return {"stage": stage, "available": True, "job": job, "progress": progress, "series": pts, "hardware": hw,
            "phases": logv["phases"], "datasetCheck": logv["datasetCheck"], "errors": logv["errors"],
            "checkpoints": ckpts, "evals": evals,
            "health": health(job, logv, hw, evals, progress, smoke_rate, now), "generatedAt": now}


def tail(backend: Any, job: str, limit: int = 200, region: str | None = None) -> list[dict[str, Any]]:
    """The last ``limit`` log lines, progress bars left out (an old job's log is mostly bars)."""
    events = backend.log_tail(job, limit=min(10000, limit * 20), **({"region": region} if region else {}))
    lines = [(ts, m) for ts, m in events if not (parse_tqdm(m) and " step:" not in m and "INFO" not in m)]
    return [{"t": ts / 1000, "message": m[:2000]} for ts, m in lines[-limit:]]
