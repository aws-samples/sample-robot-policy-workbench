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


def _dev_job():
    spec = importlib.util.spec_from_file_location("dev_job", ROOT / "infrastructure" / "scripts" / "dev_job.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dev_job_spec_runs_a_script_of_the_code_channel():
    dj = _dev_job()
    spec = dj.job_spec(name="rs-probe-x", image="img@sha256:1", role="arn:role", bucket="b", run="x",
                       entry="fauna_render_probe_matrix.py", instance="ml.g5.4xlarge", hp={"parallel": 2}, max_s=3600,
                       kind="probe")
    alg = spec["AlgorithmSpecification"]
    assert alg["ContainerEntrypoint"] == ["/opt/isaaclab-venv/bin/python", "/opt/ml/input/data/code/fauna_render_probe_matrix.py"]
    assert spec["InputDataConfig"][0]["ChannelName"] == "code"
    assert spec["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"] == "s3://b/dev/x/code/"
    assert spec["HyperParameters"] == {"out_s3": "s3://b/dev/x/out", "parallel": "2"}
    assert "RemoteDebugConfig" not in spec and {"Key": "robots-sim:kind", "Value": "probe"} in spec["Tags"]
    debug = dj.job_spec(name="n", image="i", role="r", bucket="b", run="x", entry="e.py", instance="t", hp={}, max_s=1,
                        remote_debug=True)
    assert debug["RemoteDebugConfig"] == {"EnableRemoteDebug": True}


def test_dev_job_uploads_a_folder_without_caches(tmp_path):
    dj = _dev_job()
    (tmp_path / "pkg" / "__pycache__").mkdir(parents=True)
    (tmp_path / "pkg" / "__pycache__" / "m.pyc").write_bytes(b"x")
    (tmp_path / "pkg" / "m.py").write_text("x = 1\n")
    (tmp_path / ".env").write_text("SECRET=1\n")
    (tmp_path / "run.py").write_text("print(1)\n")
    assert sorted(dj.folder_files(tmp_path)) == ["pkg/m.py", "run.py"]


def test_the_probe_matrix_holds_the_demo_configuration():
    ids = [v["id"] for v in _launcher().DEFAULT_VARIANTS]
    assert len(ids) == len(set(ids)) and {"base-gpu", "sensor-gpu", "rcam-gpu"} <= set(ids)


def test_robot_pixels_counts_only_prims_under_the_robot():
    import numpy as np

    seg = np.zeros((10, 10), dtype=np.int32)
    seg[2:4, 2:6] = 3
    seg[8:, 8:] = 4
    labels = {"3": "/World/envs/env_0/Robot/base", "4": "/World/envs/env_0/Robot2/base", "0": "/World/ground"}
    n, cx, cy = rc.robot_pixels(seg, labels, "/World/envs/env_0/Robot")
    assert (n, cx, cy) == (8, 3.5, 2.5)                    # Robot2 is not the robot
    assert rc.robot_pixels(seg, {}, "/World/envs/env_0/Robot") is None
    assert rc.robot_pixels(seg, {"0": "/World/ground"}, "/World/envs/env_0/Robot") == (0, None, None)


def test_a_walk_towards_the_camera_is_judged_by_the_track_error():
    rows = _rows()
    for r in rows:                                        # little travel in the picture, but the drawn robot is on the projection
        r["proj"] = [400.0, 500.0 + r["i"] * 0.1]
        r["cx"], r["cy"] = 410.0, 520.0 + r["i"] * 0.1
    v = rc.verdict(rows)
    assert v["expected_px"] < rc.MIN_EXPECTED_PX and v["verdict"] == "pass"
    for r in rows[-10:]:                                  # ... and drawn far from it at the end: elsewhere
        r["cx"] = 1200.0
    assert rc.verdict(rows)["verdict"] == "robot-drawn-elsewhere"
    assert "pass" in rc.PUBLISHABLE and "robot-drawn-frozen" not in rc.PUBLISHABLE


def test_the_demo_clip_check_judges_rows_of_physics_and_pixels_only():
    """The demo job's ClipCheck records no Fabric or USD poses; the verdict failed on them live (demo job ...-demo-a94)."""
    import fauna_clip

    check = fauna_clip.ClipCheck("/World/envs/env_0/Robot", EYE, LOOK, (F, HA))
    for r in _rows():
        row = check.add(r["phys"])
        row.update(px=r["px"], cx=r["cx"], cy=r["cy"])
    res = check.result()
    assert res["verdict"] == "pass" and res["publishable"] and res["frames"] == 60
