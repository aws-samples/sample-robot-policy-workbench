"""The render probe's pure parts (dev/demo-video-recording.md): the render-side verdict, the projection, the variant configs and
the SageMaker request of the launcher. The probe itself needs Isaac Lab and runs in the RL image."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "images" / "rl" / "trainer"))

import fauna_render_check as rc  # noqa: E402
import fauna_render_probe_matrix as matrix  # noqa: E402


def _launcher():
    spec = importlib.util.spec_from_file_location("render_probe_launcher", ROOT / "infrastructure" / "scripts" / "render_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EYE, LOOK = (-1.0, -4.0, 1.6), (1.2, 0.0, 0.4)
F, HA = 18.0, 20.955


def _rows(n=60, walk=1.5, drawn="follow", px=4000):
    """Frames of a robot walking ``walk`` m along x; the drawn centroid follows the projection, stays put, or is absent."""
    rows = []
    for i in range(n):
        x = walk * i / (n - 1)
        p = [x, 0.0, 0.6]
        proj = rc.project(p, EYE, LOOK, F, HA)
        if drawn == "follow":
            c = (proj[0] + 15, proj[1] + 30)
        elif drawn == "frozen":
            p0 = rc.project([0.0, 0.0, 0.6], EYE, LOOK, F, HA)
            c = (p0[0] + 15, p0[1] + 30)
        else:
            c = None
        rows.append({"i": i, "phys": p, "fabric_body": p, "fabric_mesh": p, "usd_body": [0.0, 0.0, 0.6], "proj": proj,
                     "px": px if c else 0, "cx": c[0] if c else None, "cy": c[1] if c else None})
    return rows


def test_projection_centre_and_direction():
    u, v = rc.project(LOOK, EYE, LOOK, F, HA)
    assert u == pytest.approx(rc.W / 2) and v == pytest.approx(rc.H / 2)
    right = rc.project([LOOK[0] + 0.5, LOOK[1] - 0.5 * 4.4 / 2.2, LOOK[2]], EYE, LOOK, F, HA)   # a point to the camera's right
    assert right[0] > rc.W / 2
    assert rc.project([EYE[0] - 1, EYE[1] - 1, EYE[2]], EYE, LOOK, F, HA) is None                # behind the camera


def test_verdict_pass_when_the_drawn_robot_follows_the_physics():
    v = rc.verdict(_rows())
    assert v["verdict"] == "pass"
    assert v["visible"] == 1.0 and v["expected_px"] > 100 and v["centroid_px"] > 0.9 * v["expected_px"]
    assert v["moved_m"] == pytest.approx(1.5 * (59 - rc.WARMUP_FRAMES) / 59, abs=0.01)          # warm-up frames are skipped
    assert v["usd_body_moved_m"] == 0.0


def test_verdict_frozen_render():
    v = rc.verdict(_rows(drawn="frozen"))
    assert v["verdict"] == "robot-drawn-frozen" and v["centroid_px"] == 0.0


def test_verdict_no_robot_and_no_segmentation():
    assert rc.verdict(_rows(drawn="absent"))["verdict"] == "robot-not-drawn"
    rows = _rows()
    for r in rows:
        r["px"] = None
    assert rc.verdict(rows)["verdict"] == "no-segmentation"


def test_verdict_standing_robot_is_not_a_render_failure():
    assert rc.verdict(_rows(walk=0.05))["verdict"] == "robot-did-not-walk"


def test_verdict_partly_drawn():
    rows = _rows()
    for r in rows[10:30]:
        r["px"] = 10
    assert rc.verdict(rows)["verdict"] == "robot-partly-drawn"


def test_variant_config_sets_device_fabric_and_recorder(tmp_path):
    base = {"inference": {"device": "cpu", "disable_fabric": False}, "inference_video": {"resolution": [1280, 720]}}
    kit = matrix.variant_config({"id": "a", "capture": "kit", "device": "cuda:0"}, base, tmp_path, 100)
    assert kit["inference"]["device"] == "cuda:0" and kit["inference"]["disable_fabric"] is False
    assert kit["inference_video"]["enabled"] and kit["inference_video"]["folder"] == str(tmp_path / "kit_clip")
    assert kit["inference_video"]["resolution"] == [1280, 720]
    sensor = matrix.variant_config({"id": "b", "capture": "sensor", "device": "cpu", "disable_fabric": True}, base, tmp_path, 100)
    assert not sensor["inference_video"]["enabled"] and sensor["inference"]["disable_fabric"] is True
    assert base["inference"]["device"] == "cpu"                       # the base config is not changed


def test_variant_command_passes_launcher_flags(tmp_path):
    cmd = matrix.command({"capture": "kit", "args": ["--viz", "kit", "--kit_args=--/a=b"]}, tmp_path / "c.yaml", tmp_path,
                         Path("/opt/fauna-lab/m.pt"), 120)
    assert cmd[1] == "-p" and cmd[2].endswith("fauna_render_probe.py")
    assert cmd[cmd.index("--steps") + 1] == "120" and cmd[-3:] == ["--viz", "kit", "--kit_args=--/a=b"]


def test_launcher_job_spec_runs_the_matrix_from_the_code_channel():
    lp = _launcher()
    spec = lp.job_spec(name="rs-probe-x", image="img@sha256:1", role="arn:role", bucket="b", run="x", instance="ml.g5.4xlarge",
                       hp={"out_s3": "s3://b/training/_probe/x/out", "parallel": 2}, max_s=3600)
    alg = spec["AlgorithmSpecification"]
    assert alg["ContainerEntrypoint"][1] == "/opt/ml/input/data/code/fauna_render_probe_matrix.py"
    assert spec["InputDataConfig"][0]["ChannelName"] == "code"
    assert spec["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"] == "s3://b/training/_probe/x/code/"
    assert spec["HyperParameters"] == {"out_s3": "s3://b/training/_probe/x/out", "parallel": "2"}
    ids = [v["id"] for v in lp.DEFAULT_VARIANTS]
    assert len(ids) == len(set(ids)) and "base-gpu" in ids and "sensor-gpu" in ids
