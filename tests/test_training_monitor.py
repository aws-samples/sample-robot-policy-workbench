"""Training observability (design §5.10): the log parser and tap, the monitor view, its health findings, the routes.

The line formats are those of the first deployed training job (lerobot 0.6.1 on SageMaker).
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "api")]

from robots_sim_api import training_monitor as tm  # noqa: E402
from robots_sim_contracts.training import job_name  # noqa: E402
from robots_sim_contracts.training_metrics import (METRIC_DEFINITIONS, format_metrics_line, parse_metrics_line,  # noqa: E402
                                                   parse_step_line, parse_tqdm, points_from_log)

from test_api import call  # noqa: E402
from test_training import REQ, tenv  # noqa: E402,F401 - the fixture

BAR = "Training:  48%|████▊     | {s}/20000 [23:16<24:38,  {r}step/s]"
LINE = ("INFO 2026-11-13 14:50:27 ot_train.py:641 step:{label} smpl:154K ep:254 epch:4.71 loss:{loss} grdn:1.170 "
        "lr:5.5e-05 updt_s:0.140 data_s:{data} smp/s:112 mem_gb:5.11 losses_after_forward:0.084")


def raw(step, loss=0.086, data=0.003, rate=7.03, label=None):
    return BAR.format(s=step, r=rate) + LINE.format(label=label or f"{round(step / 1000)}K", loss=loss, data=data)


def test_the_exact_step_is_tqdms_not_lerobots_rounded_label():
    p = parse_step_line(raw(9600, label="10K"))
    assert p["step"] == 9600 and p["total"] == 20000 and p["rate"] == 7.03
    assert p["loss"] == 0.086 and p["grad_norm"] == 1.17 and p["lr"] == 5.5e-05 and p["update_s"] == 0.14
    assert p["data_s"] == 0.003 and p["samples"] == 154000 and p["gpu_mem_gb"] == 5.11 and p["epoch"] == 4.71
    # the bar on its own line before the logger's
    p2 = parse_step_line(LINE.format(label="200", loss=0.4, data=0.1), parse_tqdm(BAR.format(s=200, r=6.9)))
    assert p2["step"] == 200 and p2["rate"] == 6.9
    assert parse_tqdm("Training:   0%| | 3/200 [00:30<30:00, 10.20s/step]")["rate"] == pytest.approx(1 / 10.2)
    assert parse_step_line("Loading weights from local directory") is None
    assert math.isnan(parse_step_line(raw(200, loss="nan"))["loss"])


def test_metrics_lines_round_trip_and_feed_sagemaker():
    import re

    p = parse_step_line(raw(9600))
    line = format_metrics_line(p)
    assert parse_metrics_line(line) == p and points_from_log(["noise", line]) == [p]
    for d in METRIC_DEFINITIONS:                      # SageMaker's regexes find every value on a [metrics] line
        m = re.search(d["Regex"], line)
        assert m, d["Name"]
        assert float(m.group(1)) == pytest.approx(float(p[d["Name"].split(":")[1]]))


def test_the_tap_passes_through_thins_the_bar_and_emits_metrics(tmp_path):
    lines = [f"Training:   {i // 200}%| | {i}/20000 [00:01<10:00,  7.00step/s]" for i in range(1, 401)]
    lines += [raw(400), "=== held-out evaluation (stride 10) on episodes: 0 10 ===", BAR.format(s=20000, r=7.0)]
    tap = ROOT / "images" / "train" / "trainer" / "metrics_tap.py"
    work = tmp_path / "code"
    work.mkdir()
    (work / "metrics_tap.py").write_text(tap.read_text())
    (work / "training_metrics.py").write_text((ROOT / "contracts" / "robots_sim_contracts" / "training_metrics.py").read_text())
    out = subprocess.run([sys.executable, str(work / "metrics_tap.py"), "--out", str(tmp_path / "m.jsonl")],
                         input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout.splitlines()
    assert sum(1 for x in out if x.startswith("Training:")) <= 4       # 401 bars -> first, last, maybe one more
    assert raw(400) in out and "=== held-out evaluation (stride 10) on episodes: 0 10 ===" in out
    m = [parse_metrics_line(x) for x in out if x.startswith("[metrics]")]
    assert len(m) == 1 and m[0]["step"] == 400 and "t" in m[0]
    assert (tmp_path / "m.jsonl").read_text().count("\n") == 1
    # without its parser it only passes lines through
    (work / "training_metrics.py").unlink()
    out = subprocess.run([sys.executable, str(work / "metrics_tap.py")], input="a\nb\n", capture_output=True,
                         text=True, check=True).stdout
    assert out == "a\nb\n"


def test_the_train_job_evaluates_every_kept_checkpoint_and_defines_metrics(tenv):  # noqa: F811
    from test_training import GOOD_SMOKE
    from robots_sim_api import trainings
    from robots_sim_contracts.training import checkpoint_prefix

    app, store, sm = tenv
    _, t = call(app, "POST", "/v1/trainings", REQ)
    tid = t["trainingId"]
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "stage")))
    sm.objects[f"{checkpoint_prefix(tid, 'smoke')}smolvla_base/SUMMARY.json"] = GOOD_SMOKE
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    train = sm.jobs[job_name(tid, "train")]["spec"]
    assert train["HyperParameters"]["eval_ckpts"] == "010000 015000 020000"
    assert {d["Name"] for d in train["AlgorithmSpecification"]["MetricDefinitions"]} >= {"train:loss", "train:rate"}
    assert "MetricDefinitions" not in sm.jobs[job_name(tid, "stage")]["spec"]["AlgorithmSpecification"]


# ----------------------------------------------------------------------------- the monitor view

T0 = 1_794_580_000.0
EVAL = {"mae": {"all": {"all_joints": {"model": 7.0, "hold": 10.0}}}, "episodes": [0, 10], "stride": 10, "n_samples": 4,
        "per_dim": {"all": {"dim0": {"model": 6.0, "hold": 12.0}, "dim1": {"model": 11.0, "hold": 10.0}}}}


class MonitorBackend:
    def __init__(self, events, *, status="InProgress", secondary="Training", hw=None, objects=None, jsons=None):
        self.events, self.hw, self.objects, self.jsons = events, hw or {}, objects or [], jsons or {}
        self.desc = {"TrainingJobName": "rs-t1-train", "TrainingJobStatus": status, "SecondaryStatus": secondary,
                     "TrainingStartTime": T0, "CreationTime": T0 - 60, "StoppingCondition": {"MaxRuntimeInSeconds": 3 * 3600},
                     "ResourceConfig": {"InstanceType": "ml.g7e.2xlarge"},
                     "SecondaryStatusTransitions": [{"Status": "Downloading", "StartTime": T0, "EndTime": T0 + 180,
                                                     "StatusMessage": "Downloading the training image"},
                                                    {"Status": "Training", "StartTime": T0 + 180}]}

    def describe(self, name):
        return self.desc

    def log_events(self, job, pattern=None, max_events=5000):
        return self.events

    def log_tail(self, job, limit=200):
        return self.events[-limit:]

    def metric_data(self, job, names, start, end, period=60):
        return self.hw

    def list_objects(self, prefix):
        return self.objects

    def read_json(self, key):
        return self.jsons.get(key)


TRAINING = {"trainingId": "t1", "recipe": "smolvla_base", "steps": 20000, "stages": {"train": {"job": "rs-t1-train"}},
            "smokeResult": {"stepRate": 7.0}}
BASE = "training/t1/train/checkpoints/smolvla_base/"


def events(points, start=T0 + 200):
    """Raw lerobot lines (a job from before the tap), one every 30 s."""
    return [(int((start + 30 * i) * 1000), raw(**p)) for i, p in enumerate(points)]


def test_monitor_gathers_job_progress_series_hardware_checkpoints_and_evals():
    ev = [(int(T0 * 1000), "=== dataset sanity + split: /opt/ml/input/data/train ==="),
          (int(T0 * 1000), "OK   60 episodes, 36293 frames, 30 fps, 6 action dims"),
          (int(T0 * 1000), "WARN gripper.pos: max is far above q99"),
          (int((T0 + 5) * 1000), "=== training -> /opt/ml/checkpoints/smolvla_base/train ===")]
    ev += events([{"step": s} for s in range(200, 2001, 200)])
    objs = [{"key": BASE + f"train/checkpoints/001000/{f}", "size": 10, "modified": T0 + 300}
            for f in ("pretrained_model/model.safetensors", "training_state/optimizer_state.safetensors")]
    objs += [{"key": BASE + "eval/eval_001000.json", "size": 1, "modified": T0}]
    hw = {"GPUUtilization": [[T0 + 60 * i, 70.0] for i in range(12)], "GPUMemoryUtilization": [[T0 + 60 * i, 6.0] for i in range(12)]}
    b = MonitorBackend(ev, hw=hw, objects=objs, jsons={BASE + "eval/eval_001000.json": EVAL})
    v = tm.monitor(TRAINING, "train", b, ["shoulder_pan", "shoulder_lift"], now=T0 + 200 + 30 * 9 + 10)
    assert v["available"] and v["job"]["instanceType"] == "ml.g7e.2xlarge" and v["job"]["remainingS"] > 0
    assert [x["status"] for x in v["job"]["transitions"]] == ["Downloading", "Training"]
    assert len(v["series"]) == 10 and v["series"][-1]["step"] == 2000 and v["series"][0]["t"] == pytest.approx(T0 + 200)
    p = v["progress"]
    assert p["step"] == 2000 and p["total"] == 20000 and p["pct"] == 10.0 and p["etaS"] == round(18000 / 7.03)
    assert p["lastPointAgeS"] == pytest.approx(10, abs=0.01)
    assert [x["label"] for x in v["phases"]] == ["Dataset check", "Training"] and v["phases"][0]["durationS"] == 5
    assert [c["level"] for c in v["datasetCheck"]] == ["OK", "WARN"]
    assert v["checkpoints"] == [{"name": "001000", "step": 1000, "bytes": 20, "files": 2, "modified": T0 + 300,
                                 "weights": True, "optimizerState": True}]
    e = v["evals"][0]
    assert e["step"] == 1000 and e["ratio"] == 0.7 and e["joints"][0] == {"name": "shoulder_pan", "mae": 6.0, "hold": 12.0, "ratio": 0.5}
    assert [h["code"] for h in v["health"]] == ["gpu_memory_headroom"]


def codes(v):
    return {h["code"] for h in v["health"]}


def test_health_findings():
    now = T0 + 200 + 30 * 20
    # NaN loss, data-bound steps
    pts = [{"step": s, "data": 0.1} for s in range(200, 2001, 200)] + [{"step": 2200, "loss": "nan"}]
    v = tm.monitor(TRAINING, "train", MonitorBackend(events(pts)), [], now=now)
    assert {"loss_not_finite", "data_bound"} <= codes(v)
    # an RL job (the Sprout's trainer included) logs rewards, not a loss: no loss key is not a diverged loss
    import json
    events_rl = [(1000 * i, "[metrics] " + json.dumps({"step": i + 1, "total": 5, "reward": float(i), "rate": 0.9})) for i in range(5)]
    rl = tm.log_view(events_rl)
    assert "loss" not in rl["series"][0] and "loss_not_finite" not in {h["code"] for h in tm.health(None, rl, {}, [], None, None, 0)}
    events_rl[2] = (2000, "[metrics] " + json.dumps({"step": 3, "total": 5, "reward": 2.0, "rate": 0.9, "loss": "nan"}))
    assert "loss_not_finite" in {h["code"] for h in tm.health(None, tm.log_view(events_rl), {}, [], None, None, 0)}
    # stalled: nothing logged for 15 min while SageMaker says Training; slower than the smoke test
    pts = [{"step": s, "rate": 4.0} for s in range(200, 1401, 200)]
    b = MonitorBackend(events(pts))
    b.desc["StoppingCondition"]["MaxRuntimeInSeconds"] = 3600          # 18.6k steps at 4/s won't fit in what is left
    v = tm.monitor(TRAINING, "train", b, [], now=T0 + 200 + 30 * 6 + 900)
    assert {"stalled", "slower_than_smoke", "time_limit"} <= codes(v)
    # held-out error rising over checkpoints, and not beating holding still
    objs = [{"key": BASE + f"eval/eval_{s:06d}.json", "size": 1, "modified": T0} for s in (10000, 15000, 20000)]
    ratios = {10000: 0.6, 15000: 0.8, 20000: 1.1}
    jsons = {BASE + f"eval/eval_{s:06d}.json": {**EVAL, "mae": {"all": {"all_joints": {"model": 10 * r, "hold": 10.0}}}}
             for s, r in ratios.items()}
    b = MonitorBackend(events([{"step": 20000}]), status="Completed", secondary="Completed", objects=objs, jsons=jsons)
    v = tm.monitor(TRAINING, "train", b, [], now=now)
    assert {"overfitting", "no_better_than_hold"} <= codes(v) and "stalled" not in codes(v)
    assert [e["step"] for e in v["evals"]] == [10000, 15000, 20000] and v["progress"]["etaS"] == 0
    # a healthy job: nothing to report
    v = tm.monitor(TRAINING, "train", MonitorBackend(events([{"step": s} for s in range(200, 2001, 200)])), [],
                   now=T0 + 200 + 30 * 9 + 5)
    assert v["health"] == []
    # GPU idle during training is reported; idle during the evaluation after it is not
    ph = [(int(T0 * 1000), "=== training -> x ==="), (int((T0 + 1200) * 1000), "=== held-out evaluation (stride 10) ===")]
    busy_then_idle = {"GPUUtilization": [[T0 + 60 * i, 70.0 if i < 20 else 0.0] for i in range(40)]}
    b = MonitorBackend(ph + events([{"step": 2000}]), status="Completed", secondary="Completed", hw=busy_then_idle)
    assert "gpu_idle" not in codes(tm.monitor(TRAINING, "train", b, [], now=T0 + 2400))
    b.hw = {"GPUUtilization": [[T0 + 60 * i, 20.0] for i in range(40)]}
    assert "gpu_idle" in codes(tm.monitor(TRAINING, "train", b, [], now=T0 + 2400))


def test_monitor_and_log_routes(tenv):  # noqa: F811
    app, store, sm = tenv
    _, t = call(app, "POST", "/v1/trainings", REQ)
    tid = t["trainingId"]
    sm.log_events = lambda job, pattern=None, max_events=5000: events([{"step": 200}, {"step": 400}])
    sm.log_tail = lambda job, limit=200: [(1, BAR.format(s=5, r=7.0)), (2, "=== training -> x ==="), (3, raw(400))]
    code, v = call(app, "GET", f"/v1/trainings/{tid}/monitor")
    assert code == 200 and v["stage"] == "stage" and v["progress"]["step"] == 400
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["progress"]["step"] == 400 and d["progress"]["stage"] == "stage"      # the snapshot the list shows
    code, logs = call(app, "GET", f"/v1/trainings/{tid}/logs?limit=10")
    assert code == 200 and [x["message"][:3] for x in logs["lines"]] == ["===", "Tra"] and "logsUrl" in logs
    assert call(app, "GET", f"/v1/trainings/{tid}/monitor?stage=train")[1] == {"stage": "train", "available": False}
    assert call(app, "GET", f"/v1/trainings/{tid}/monitor?stage=bogus")[0] == 400
    assert call(app, "GET", "/v1/trainings/nope/monitor")[0] == 404
