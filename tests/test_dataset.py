"""LeRobot v3 export (design §5.8): robot dataset specs, ground-truth labels, MCAP + trace -> dataset (no ROS, no
Isaac Sim). The bags are written with the ROS 2 message definitions rosbag2 stores, so the converter decodes them
exactly as it decodes a real run's bag.

Set LEROBOT_PYTHON to an interpreter with lerobot (>= 0.4) installed to also load the result with LeRobotDataset.
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "packages"
sys.path.insert(0, str(ROOT / "images" / "dataset"))

from robots_sim_contracts.dataset import (bag_topics, dataset_spec, frame_labels, scoring_instance,  # noqa: E402
                                          to_motor)
from robots_sim_contracts.instances import make_instances  # noqa: E402
from robots_sim_contracts.packages import PackageError, load_robot, load_scene, load_task  # noqa: E402
from robots_sim_contracts.scoring import score_episode  # noqa: E402
from robots_sim_contracts.validate import Report, validate_robot  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is needed to encode dataset videos")

SEP = "=" * 80 + "\n"
TIME = "MSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n"
DURATION = "MSG: builtin_interfaces/Duration\nint32 sec\nuint32 nanosec\n"
HEADER = "MSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n"
VEC3 = "MSG: geometry_msgs/Vector3\nfloat64 x\nfloat64 y\nfloat64 z\n"
TWIST = "MSG: geometry_msgs/Twist\nVector3  linear\nVector3  angular\n"
MSGDEFS = {
    "sensor_msgs/msg/JointState": "std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\n"
                                  "float64[] effort\n" + SEP + HEADER + SEP + TIME,
    "sensor_msgs/msg/CompressedImage": "std_msgs/Header header\nstring format\nuint8[] data\n" + SEP + HEADER + SEP + TIME,
    "trajectory_msgs/msg/JointTrajectory": "std_msgs/Header header\nstring[] joint_names\nJointTrajectoryPoint[] points\n"
        + SEP + HEADER + SEP + "MSG: trajectory_msgs/JointTrajectoryPoint\nfloat64[] positions\nfloat64[] velocities\n"
        "float64[] accelerations\nfloat64[] effort\nbuiltin_interfaces/Duration time_from_start\n" + SEP + DURATION
        + SEP + TIME,
    "geometry_msgs/msg/Twist": "Vector3  linear\nVector3  angular\n" + SEP + VEC3,
    "nav_msgs/msg/Odometry": "std_msgs/Header header\nstring child_frame_id\ngeometry_msgs/PoseWithCovariance pose\n"
        "geometry_msgs/TwistWithCovariance twist\n" + SEP + HEADER + SEP + TIME + SEP
        + "MSG: geometry_msgs/PoseWithCovariance\nPose pose\nfloat64[36] covariance\n" + SEP
        + "MSG: geometry_msgs/Pose\nPoint position\nQuaternion orientation\n" + SEP
        + "MSG: geometry_msgs/Point\nfloat64 x\nfloat64 y\nfloat64 z\n" + SEP
        + "MSG: geometry_msgs/Quaternion\nfloat64 x 0\nfloat64 y 0\nfloat64 z 0\nfloat64 w 1\n" + SEP
        + "MSG: geometry_msgs/TwistWithCovariance\nTwist twist\nfloat64[36] covariance\n" + SEP + TWIST + SEP + VEC3,
}


def stamp(t: float) -> dict:
    sec = int(math.floor(t))
    return {"sec": sec, "nanosec": int(round((t - sec) * 1e9)) % 1_000_000_000}


def jpeg(i: int, w: int = 64, h: int = 48) -> bytes:
    """Frame ``i`` with its index drawn as 8 white/black 8-pixel blocks (bit b at x = 8b), so a decoded video frame
    can be matched to the camera frame it came from."""
    from PIL import Image

    img = Image.new("RGB", (w, h), (0, 0, 0))
    px = img.load()
    for b in range(8):
        if (i >> b) & 1:
            for x in range(b * 8, b * 8 + 8):
                for y in range(16):
                    px[x, y] = (255, 255, 255)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


class Bag:
    """A rosbag2-like MCAP: ROS 2 schemas, CDR messages, sim-time log times."""

    def __init__(self, path: Path) -> None:
        from mcap_ros2.writer import Writer

        self.f = open(path, "wb")
        self.w = Writer(self.f)
        self.schemas = {k: self.w.register_msgdef(k, v) for k, v in MSGDEFS.items()}

    def write(self, topic: str, msgtype: str, msg: dict, t: float) -> None:
        self.w.write_message(topic, self.schemas[msgtype], msg, log_time=int(round(t * 1e9)))

    def close(self) -> None:
        self.w.finish()
        self.f.close()


# ----------------------------------------------------------------------------- fixtures: an SO-101 PickOrange episode

SO101 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
REST_RAD = [math.radians(v) for v in (0, -100, 90, 50, 0, -10)]
T_START, T_TRAJ, T_END = 10.0, 11.0, 14.0
STEP = 1 / 60


def arm_episode(dirpath: Path, *, success: bool = True, cameras=("front", "wrist")) -> tuple[dict, dict]:
    """runs/<run>/ep-001/{bag_0.mcap, trace.jsonl, verdict.json}; returns (instance, verdict)."""
    robot = load_robot("so101", PKG)
    inst = make_instances(load_task("pick_orange", PKG), load_scene("leisaac_kitchen_orange", PKG), seed=3, count=1)[0]
    dirpath.mkdir(parents=True)
    bag = Bag(dirpath / "bag_0.mcap")
    for k in range(int((T_END - T_START) * 60) + 1):                   # joint states at 60 Hz
        t = T_START + k / 60
        q = [0.0] * 6 if t < T_TRAJ else [0.1 * (t - T_TRAJ)] * 6
        bag.write("/so101/joint_states", "sensor_msgs/msg/JointState",
                  {"header": {"stamp": stamp(t), "frame_id": ""}, "name": SO101, "position": q, "velocity": [], "effort": []}, t)
    for k in range(int((T_END - T_START) * 30) + 1):                   # cameras at 30 Hz
        t = T_START + k / 30
        for cam in cameras:
            bag.write(f"/so101/camera/{cam}/image_raw/compressed", "sensor_msgs/msg/CompressedImage",
                      {"header": {"stamp": stamp(t), "frame_id": cam}, "format": "jpeg", "data": jpeg(k)}, t)
    for c, t0 in enumerate((T_TRAJ, T_TRAJ + 1.0)):                      # two 30-point chunks, the second replaces the first
        pts = [{"positions": [0.01 * (i + 1) + c] * 6, "velocities": [], "accelerations": [], "effort": [],
                "time_from_start": stamp((i + 1) * STEP)} for i in range(30)]
        bag.write("/so101/joint_trajectory", "trajectory_msgs/msg/JointTrajectory",
                  {"header": {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": ""}, "joint_names": SO101, "points": pts}, t0)
    bag.close()
    eid = dirpath.name
    plate = [2.4153, -0.3384, 0.9375]
    away = {n: [2.1, -0.3, 0.92] for n in ("Orange001", "Orange002", "Orange003")}
    events = [{"type": "episode_start", "episode": eid, "t": T_START}]
    for k in range(int((T_END - T_START) * 10) + 1):                   # ground truth at 10 Hz
        t = round(T_START + k / 10, 4)
        objs = {**away, "Plate": plate}
        for n, t_in in (("Orange001", 12.0), ("Orange002", 12.5), ("Orange003", 13.0)):
            if success and t >= t_in or (not success and n == "Orange001" and t >= t_in):
                objs[n] = [plate[0] + 0.02, plate[1], plate[2] + 0.01]
        rest = success and t >= 13.2
        joints = {j: (math.degrees(r) if rest else 0.0) for j, r in zip(SO101, REST_RAD)}
        events.append({"type": "objects", "episode": eid, "t": t, "objects": objs, "joints_deg": joints})
    events.append({"type": "episode_end", "episode": eid, "t": T_END})
    verdict = score_episode(events, scoring_instance(inst, robot.doc))
    (dirpath / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (dirpath / "verdict.json").write_text(json.dumps({**verdict, "controller": "smolvla"}))
    return inst, verdict


def make_source(tmp: Path, episodes: dict[str, dict]) -> Path:
    """A local copy of the data bucket: packages/robots/<robot>/ and runs/<run>/{instances.json, ep-NNN/}."""
    src = tmp / "bucket"
    for robot in ("so101", "rover"):
        shutil.copytree(PKG / "robots" / robot, src / "packages" / "robots" / robot, ignore=shutil.ignore_patterns("fetched"))
    for run, eps in episodes.items():
        insts = []
        for i, kw in enumerate(eps):
            inst, _ = arm_episode(src / "runs" / run / f"ep-{i + 1:03d}", **kw)
            insts.append({**inst, "index": i})
        (src / "runs" / run / "instances.json").write_text(json.dumps(insts))
    return src


def convert(src: Path, out: Path, **kw):
    from robots_sim_dataset.job import convert as _convert
    from robots_sim_dataset.sources import LocalStore

    return _convert(LocalStore(src), kw.pop("robot", "so101"), kw.pop("runs", ["r1"]), out, vcodec=kw.pop("vcodec", "h264"), **kw)


# ----------------------------------------------------------------------------- specs and validation


def test_reference_robots_export_datasets_that_validate():
    for name in ("so101", "rover", "quadruped"):
        rep = Report()
        validate_robot(rep, PKG, name)
        assert not [f for f in rep.errors if "dataset" in f.message], rep.errors
    s = dataset_spec(load_robot("so101", PKG).doc)
    assert s["robot_type"] == "so101_follower" and s["fps"] == 30
    assert s["state"]["names"] == [f"{j}.pos" for j in SO101] == s["action"]["names"]
    assert [c["key"] for c in s["cameras"]] == ["observation.images.front", "observation.images.wrist"]
    assert bag_topics(load_robot("so101", PKG).doc) == sorted(["/so101/joint_states", "/so101/joint_trajectory",
                                                               "/so101/camera/front/image_raw/compressed",
                                                               "/so101/camera/wrist/image_raw/compressed"])
    r = dataset_spec(load_robot("rover", PKG).doc)
    assert r["state"]["names"] == ["x", "y", "yaw", "vx", "wz"] and r["action"]["names"] == ["vx", "vy", "wz"]


def test_malformed_dataset_sections_are_rejected(tmp_path):
    doc = load_robot("so101", PKG).doc
    for bad in ({"fps": 0}, {"cameras": ["top"]}, {"state": {"source": "odometry", "topic": "/odom"}},
                {"action": {"source": "joint_trajectory", "topic": "/x", "units": "furlongs"}}):
        with pytest.raises(PackageError):
            dataset_spec({**doc, "dataset": {**doc["dataset"], **bad}})
    rep = Report()
    root = tmp_path
    shutil.copytree(PKG / "robots" / "so101", root / "robots" / "so101", ignore=shutil.ignore_patterns("fetched"))
    y = root / "robots" / "so101" / "robot.yaml"
    y.write_text(y.read_text().replace("topic: /so101/joint_trajectory", "topic: /so101/arm_cmd"))
    validate_robot(rep, root, "so101")
    assert any("dataset.action.topic /so101/arm_cmd" in f.message for f in rep.errors)


def test_motor_units_match_leisaac_calibration():
    # the control stack's MotorUnits (images/control/.../arm.py) and LeIsaac: rest pose -> these motor values
    motor = load_robot("so101", PKG).doc["base"]["motor_units"]
    assert to_motor(REST_RAD, SO101, motor) == pytest.approx([0.0, -100.0, 100.0, 52.63, 0.0, 0.0], abs=0.01)
    assert to_motor([0.1], ["not_calibrated"], motor) == [0.1]


def test_frame_labels_follow_ground_truth():
    spec = {"items": ["A", "B"], "container": "P", "container_xy_m": 0.1, "container_z_m": 0.07, "require_rest_pose": False}
    inst = {"kind": "manipulation", "success_spec": spec, "timeout_s": 60}
    s = lambda t, a, b: {"type": "objects", "episode": "e", "t": t, "joints_deg": {},  # noqa: E731
                         "objects": {"A": a, "B": b, "P": [0, 0, 0]}}
    ev = [{"type": "episode_start", "episode": "e", "t": 0.0}, s(0.0, [1, 0, 0], [1, 0, 0]), s(1.0, [0, 0, 0], [1, 0, 0]),
          s(2.0, [0, 0, 0], [0, 0, 0]), {"type": "episode_end", "episode": "e", "t": 3.0}]
    v = score_episode(ev, inst)
    lab = frame_labels(ev, inst, v, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    assert lab["reward"] == [0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0]
    assert lab["success"] == [False, False, False, False, True, True, True]
    assert lab["done"] == [False] * 6 + [True]
    nav = {"kind": "navigation", "success_spec": {}, "timeout_s": 60}
    vn = {"success": False, "mode": "task", "waypointsTotal": 2, "waypoints": [{"name": "a", "t": 1.0}, {"name": "b", "t": None}]}
    ln = frame_labels([{"type": "episode_start", "episode": "e", "t": 10.0}], nav, vn, [10.0, 11.0, 12.0])
    assert ln["reward"] == [0.0, 0.5, 0.5] and ln["success"] == [False, False, False]


# ----------------------------------------------------------------------------- conversion


def test_arm_episodes_convert_to_lerobot_v3(tmp_path):
    src = make_source(tmp_path, {"r1": [{"success": True}, {"success": False}]})
    out = tmp_path / "ds"
    summary = convert(src, out)
    assert summary["episodes"] == 2 and summary["successes"] == 1 and not summary["skipped"]
    info = json.loads((out / "meta" / "info.json").read_text())
    n = int(math.floor((T_END - T_TRAJ) * 30 + 1e-6)) + 1          # trimmed to the first command
    assert info["codebase_version"] == "v3.0" and info["robot_type"] == "so101_follower" and info["fps"] == 30
    assert info["total_episodes"] == 2 and info["total_frames"] == 2 * n and info["total_tasks"] == 1
    f = info["features"]
    assert f["observation.state"]["shape"] == [6] and f["observation.images.wrist"]["shape"] == [48, 64, 3]
    assert f["observation.images.front"]["info"]["video.codec"] == "h264"
    assert f["time.measured"] == {"dtype": "float64", "shape": [1], "names": ["seconds"]}
    import pyarrow.parquet as pq
    t = pq.read_table(next((out / "data").rglob("*.parquet")))
    tm, ep = t.column("time.measured").to_pylist(), t.column("episode_index").to_pylist()
    first = tm[:ep.count(0)]                                  # per episode: from 0, never backwards
    assert first[0] == 0.0 and all(b >= a for a, b in zip(first, first[1:])) and first[-1] > 0
    units = json.loads((out / "meta" / "units.json").read_text())             # what the strands-robots library reads
    assert units["units"] == "lerobot" and units["robot"] == "so101_follower"
    assert units["joints"]["gripper.pos"] == {"range": [0.0, 100.0], "rad": [math.radians(-10), math.radians(100)],
                                              "mode": "range_0_100"}
    assert units["joints"]["elbow_flex.pos"]["range"] == [-100.0, 100.0]
    assert units["joints"]["elbow_flex.pos"]["mode"] == "range_m100_100"
    data = pq.read_table(out / "data" / "chunk-000" / "file-000.parquet").to_pydict()
    assert data["index"] == list(range(2 * n)) and data["episode_index"] == [0] * n + [1] * n
    assert data["timestamp"][:3] == pytest.approx([0, 1 / 30, 2 / 30])
    motor = load_robot("so101", PKG).doc["base"]["motor_units"]
    # frame 0 (t = 11.0): the first chunk has arrived but its first point plays on the next physics step: the arm
    # still holds its state; frame 1 (t = 11.033): its second point; frame 30 (t = 12.0): the second chunk's first
    # point is not applied yet, the first chunk's last point holds
    assert data["action"][0] == pytest.approx(to_motor(data_state_rad(0.0), SO101, motor), abs=1e-3)
    assert data["action"][1] == pytest.approx(to_motor([0.02] * 6, SO101, motor), abs=1e-3)
    assert data["action"][30] == pytest.approx(to_motor([0.30] * 6, SO101, motor), abs=1e-3)
    assert data["action"][32] == pytest.approx(to_motor([1.04] * 6, SO101, motor), abs=1e-3)
    assert data["observation.state"][30] == pytest.approx(to_motor([0.1] * 6, SO101, motor), abs=1e-3)
    # ground truth: the third orange lands at t = 13.0, the arm is at rest from t = 13.2 -> success from frame 66
    succ, rew = data["next.success"][:n], data["next.reward"][:n]
    assert not any(succ[:66]) and all(succ[66:]) and rew[0] == 0 and rew[48] == pytest.approx(2 / 3) and rew[-1] == 1
    assert not any(data["next.success"][n:]) and data["next.reward"][-1] == pytest.approx(1 / 3)
    assert data["next.done"].count(True) == 2 and data["next.done"][n - 1]
    eps = pq.read_table(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pylist()
    assert [e["success"] for e in eps] == [True, False] and eps[1]["failure_reason"].startswith("stopped with 1/3")
    assert eps[0]["tasks"] == ["Grab orange and place into plate"] and eps[0]["length"] == n
    assert eps[1]["dataset_from_index"] == n and eps[1]["videos/observation.images.front/from_timestamp"] == pytest.approx(n / 30)
    assert eps[0]["source/run_id"] == "r1" and eps[1]["source/episode_id"] == "ep-002"
    assert len(eps[0]["stats/observation.images.front/mean"]) == 3
    tasks = pq.read_table(out / "meta" / "tasks.parquet")
    assert tasks.column("__index_level_0__").to_pylist() == ["Grab orange and place into plate"]
    stats = json.loads((out / "meta" / "stats.json").read_text())
    assert stats["observation.state"]["count"] == [2 * n] and len(stats["observation.images.front"]["q50"]) == 3
    from robots_sim_dataset.lerobot_v3 import video_frames

    assert video_frames(out / "videos" / "observation.images.front" / "chunk-000" / "file-000.mp4") == 2 * n
    prov = json.loads((out / "meta" / "robots_sim.json").read_text())
    assert prov["robot"] == "so101" and len(prov["episodes"]) == 2


def data_state_rad(v: float) -> list[float]:
    return [v] * 6


def test_only_success_and_unusable_episodes_are_skipped(tmp_path):
    src = make_source(tmp_path, {"r1": [{"success": True}, {"success": False}, {"cameras": ("front",)}]})
    summary = convert(src, tmp_path / "ds", only_success=True)
    reasons = {s["episode"]: s["skipped"] for s in summary["skipped"]}
    assert summary["episodes"] == 1
    assert "only successful" in reasons["ep-002"] and "recordDataset" in reasons["ep-003"]
    (src / "runs" / "r1" / "ep-001" / "verdict.json").unlink()
    with pytest.raises(ValueError, match="no episode could be converted"):
        convert(src, tmp_path / "ds2", only_success=True)


def test_rover_odometry_and_stale_cmd_vel(tmp_path):
    from robots_sim_dataset.bag import read_streams
    from robots_sim_dataset.episode import build_episode

    spec = dataset_spec(load_robot("rover", PKG).doc)
    p = tmp_path / "bag.mcap"
    bag = Bag(p)
    for k in range(51):                                        # odometry 10 Hz, 5 s, yaw 0.5 rad
        t = 100 + k / 10
        bag.write("/odom", "nav_msgs/msg/Odometry", {
            "header": {"stamp": stamp(t), "frame_id": "odom"}, "child_frame_id": "base_link",
            "pose": {"pose": {"position": {"x": 0.1 * k, "y": 0.0, "z": 0.0},
                              "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(0.25), "w": math.cos(0.25)}},
                     "covariance": [0.0] * 36},
            "twist": {"twist": {"linear": {"x": 1.0, "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 0.2}},
                      "covariance": [0.0] * 36}}, t)
    for k in range(26):
        t = 100 + k / 5
        bag.write("/rover/camera/front/image_raw/compressed", "sensor_msgs/msg/CompressedImage",
                  {"header": {"stamp": stamp(t), "frame_id": "cam"}, "format": "jpeg", "data": jpeg(k)}, t)
    for t in (101.0, 101.2, 101.4):                            # then nothing: stale after 0.5 s
        bag.write("/cmd_vel", "geometry_msgs/msg/Twist", {"linear": {"x": 0.5, "y": 0.0, "z": 0.0},
                                                          "angular": {"x": 0.0, "y": 0.0, "z": -0.3}}, t)
    bag.close()
    streams = read_streams(p, ["/odom", "/cmd_vel", "/rover/camera/front/image_raw/compressed"])
    inst = {"kind": "navigation", "instruction": "go", "success_spec": {}, "timeout_s": 60}
    verdict = {"success": True, "mode": "task", "waypointsTotal": 1, "durationS": 2.0, "waypoints": [{"name": "a", "t": 2.0}]}
    events = [{"type": "episode_start", "episode": "e", "t": 100.0}, {"type": "episode_end", "episode": "e", "t": 105.0}]
    ep = build_episode(spec, streams, events, inst, verdict)
    assert ep.times[0] == pytest.approx(101.0) and len(ep) == 21          # 5 fps from the first command to 105 s
    assert ep.state[0].tolist() == pytest.approx([1.0, 0.0, 0.5, 1.0, 0.2], abs=1e-5)
    assert ep.action[0].tolist() == pytest.approx([0.5, 0.0, -0.3]) and ep.action[4].tolist() == pytest.approx([0.5, 0, -0.3])
    assert ep.action[5].tolist() == [0.0, 0.0, 0.0]                      # t = 102.0: last command 0.6 s old
    assert ep.success.tolist() == [False] * 5 + [True] * 16                # reached at 100 + 2.0 s
    assert ep.reward[-1] == 1.0


def test_files_rotate_at_their_size_limits(tmp_path):
    src = make_source(tmp_path, {"r1": [{"success": True}, {"success": False}, {"success": True}]})
    out = tmp_path / "ds"
    convert(src, out, writer_opts={"data_file_mb": 0, "video_file_mb": 0})
    eps = pq.read_table(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pylist()
    assert [e["data/file_index"] for e in eps] == [0, 1, 2]
    assert [e["videos/observation.images.wrist/file_index"] for e in eps] == [0, 1, 2]
    assert all(e["videos/observation.images.wrist/from_timestamp"] == 0 for e in eps)
    assert len(list((out / "videos" / "observation.images.front" / "chunk-000").glob("*.mp4"))) == 3
    assert len(list((out / "data" / "chunk-000").glob("*.parquet"))) == 3


def test_a_bad_episode_is_skipped_and_leaves_no_trace(tmp_path, monkeypatch):
    src = make_source(tmp_path, {"r1": [{"success": True}, {"success": False}, {"success": True}]})
    bag = src / "runs" / "r1" / "ep-002" / "bag_0.mcap"
    bag.write_bytes(bag.read_bytes()[: len(bag.read_bytes()) // 2])          # a recorder killed mid-write
    from robots_sim_dataset import lerobot_v3

    real, calls = lerobot_v3.encode_jpegs, {"n": 0}

    def flaky(jpegs, out, fps, vcodec):          # the wrist video of the third episode fails to encode
        calls["n"] += 1
        if calls["n"] == 4:
            raise RuntimeError("encoder crashed")
        return real(jpegs, out, fps, vcodec)

    monkeypatch.setattr(lerobot_v3, "encode_jpegs", flaky)
    out = tmp_path / "ds"
    summary = convert(src, out)
    reasons = {e["episode"]: e["skipped"] for e in summary["skipped"]}
    assert summary["episodes"] == 1 and set(reasons) == {"ep-002", "ep-003"}
    assert "conversion failed" in reasons["ep-002"] and "encoder crashed" in reasons["ep-003"]
    info = json.loads((out / "meta" / "info.json").read_text())
    data = pq.read_table(out / "data" / "chunk-000" / "file-000.parquet").to_pydict()
    assert info["total_episodes"] == 1 and set(data["episode_index"]) == {0} and len(data["index"]) == info["total_frames"]
    from robots_sim_dataset.lerobot_v3 import video_frames

    for cam in ("front", "wrist"):
        assert video_frames(out / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4") == info["total_frames"]
    assert not list((out / "videos").rglob("*-00000*.mp4"))               # no stray parts


def test_the_run_snapshot_of_the_robot_package_wins(tmp_path):
    src = make_source(tmp_path, {"r1": [{"success": True}], "r2": [{"success": True}]})
    snap = src / "runs" / "r1" / "package"
    snap.mkdir()
    shutil.copy(PKG / "robots" / "so101" / "contract.yaml", snap / "contract.yaml")
    (snap / "robot.yaml").write_text((PKG / "robots" / "so101" / "robot.yaml").read_text().replace("  fps: 30", "  fps: 15"))
    summary = convert(src, tmp_path / "ds", runs=["r1", "r2"])
    assert summary["fps"] == 15 and summary["packages"] == {"r1": "run snapshot", "r2": "current packages"}
    assert summary["episodes"] == 1 and "another dataset layout" in summary["skipped"][0]["skipped"]


def test_last_frame_is_a_success_only_within_one_frame_of_it():
    inst = {"kind": "navigation", "success_spec": {}, "timeout_s": 60}
    ev = [{"type": "episode_start", "episode": "e", "t": 0.0}]
    v = {"success": True, "mode": "task", "waypointsTotal": 1, "durationS": 2.1, "waypoints": [{"name": "a", "t": 2.1}]}
    assert frame_labels(ev, inst, v, [0.0, 1.0, 2.0])["success"] == [False, False, True]      # 0.1 s after the last frame
    v = {**v, "durationS": 3.5}
    assert frame_labels(ev, inst, v, [0.0, 1.0, 2.0])["success"] == [False, False, False]     # 1.5 s after it


class _FakeItem:
    def __init__(self, item, delete_after=None):
        self.item, self.updates, self.delete_after = item, [], delete_after

    def get(self):
        if self.item is None:
            raise KeyError("gone")
        return self.item

    def update(self, **attrs):
        from robots_sim_dataset.job import DatasetGone

        if self.item is None or (self.delete_after is not None and len(self.updates) >= self.delete_after):
            self.item = None
            raise DatasetGone("deleted")
        self.updates.append(attrs)
        self.item.update(attrs)


def _job_env(tmp_path, monkeypatch, item):
    from robots_sim_dataset import job
    from robots_sim_dataset.sources import LocalStore

    src = make_source(tmp_path, {"r1": [{"success": True}, {"success": False}]})
    uploaded = tmp_path / "uploaded"

    class Bucket(LocalStore):
        def __init__(self, _bucket):
            super().__init__(src)

        def upload_dir(self, local, prefix):
            shutil.copytree(local, uploaded / prefix)
            return sum(1 for p in Path(local).rglob("*") if p.is_file())

        def upload_file(self, local, key, content_type):
            (uploaded / key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(local, uploaded / key)

    monkeypatch.setattr(job, "S3Store", Bucket)
    monkeypatch.setattr(job, "DatasetItem", lambda _t, _d: item)
    return job, uploaded


def test_job_converts_uploads_and_reports(tmp_path, monkeypatch):
    item = _FakeItem({"robot": "so101", "runs": ["r1"], "name": "pick", "vcodec": "h264", "status": "queued"})
    job, uploaded = _job_env(tmp_path, monkeypatch, item)
    assert job.run_job("d1", "bucket", "table") == 0
    assert item.item["status"] == "succeeded" and item.item["summary"]["episodes"] == 2
    assert item.item["datasetPrefix"] == "datasets/d1/dataset/" and item.item["archiveKey"] == "datasets/d1/pick.tar"
    assert (uploaded / "datasets/d1/dataset/meta/info.json").exists() and (uploaded / "datasets/d1/pick.tar").exists()
    assert [u.get("status") for u in item.updates][0] == "running"


def test_job_stops_without_uploading_when_the_dataset_is_deleted(tmp_path, monkeypatch):
    item = _FakeItem({"robot": "so101", "runs": ["r1"], "name": "pick", "vcodec": "h264"}, delete_after=2)
    job, uploaded = _job_env(tmp_path, monkeypatch, item)
    assert job.run_job("d1", "bucket", "table") == 0
    assert item.item is None and not uploaded.exists()


@pytest.mark.skipif(not os.environ.get("LEROBOT_PYTHON"), reason="set LEROBOT_PYTHON to a Python with lerobot>=0.4")
@pytest.mark.parametrize("vcodec", ["h264", "libsvtav1"])
def test_lerobot_loads_the_dataset(tmp_path, vcodec):
    src = make_source(tmp_path, {"r1": [{"success": True}, {"success": False}]})
    out = tmp_path / "ds"
    convert(src, out, vcodec=vcodec)
    script = textwrap.dedent(f"""
        import json
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        ds = LeRobotDataset("local/robots-sim-test", root={str(out)!r}, video_backend="pyav")
        n = ds.meta.total_frames
        last = ds[n - 1]
        first = ds[0]
        def frame_no(img):              # the camera frame index drawn by jpeg()
            a = img.numpy().mean(0)
            return sum(1 << b for b in range(8) if a[0:16, b * 8 + 2:b * 8 + 6].mean() > 0.5)
        e1 = ds.meta.episodes[1]["dataset_from_index"]
        frames = [frame_no(ds[e1 + f][k]) for f in (0, 45, 90)
                  for k in ("observation.images.front", "observation.images.wrist")]
        print(json.dumps({{"len": len(ds), "episodes": ds.num_episodes, "fps": ds.fps, "frames": frames,
                          "img": list(first["observation.images.wrist"].shape),
                          "task": first["task"], "ep": int(last["episode_index"]),
                          "success": bool(ds[ds.meta.episodes[0]["dataset_to_index"] - 1]["next.success"]),
                          "ts": float(last["timestamp"]), "state_norm": list(ds.meta.stats["observation.state"]["mean"].shape)}}))
    """)
    r = subprocess.run([os.environ["LEROBOT_PYTHON"], "-c", script], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    n = int(math.floor((T_END - T_TRAJ) * 30 + 1e-6)) + 1
    assert got["len"] == 2 * n and got["episodes"] == 2 and got["fps"] == 30
    assert got["img"] == [3, 48, 64] and got["task"] == "Grab orange and place into plate"
    assert got["ep"] == 1 and got["success"] and got["ts"] == pytest.approx((n - 1) / 30, abs=1e-4)
    assert got["state_norm"] == [6]
    # the second episode's video span starts where its rows start: camera frame 30 is t = 11.0 (first command)
    assert got["frames"] == [30, 30, 75, 75, 120, 120]


def test_a_robots_sim_dataset_replays_in_strands_robots(tmp_path):
    """The library reads the dataset's units (meta/units.json) and replays an episode on its own SO-101 model."""
    pytest.importorskip("mujoco")
    pytest.importorskip("strands_robots")
    from strands_robots import Policy, Robot, Simulation

    src = make_source(tmp_path, {"r1": [{"success": True}]})
    out = tmp_path / "ds"
    convert(src, out)
    p = Policy(f"{out}?episode=0")
    assert p.units == "lerobot"
    res = Robot("so101", sim=Simulation()).run(p, hz=p.hz, seconds=1)
    assert res.steps >= 25


def test_a_mujoco_engine_recording_becomes_a_dataset_episode(tmp_path):
    """A MuJoCo engine episode has no bag: its recording (frames at the dataset's rate, joints in radians, one JPEG per
    camera) with the episode's trace and verdict converts like an Isaac episode: the robot's motor units, its camera
    keys, the ground-truth labels."""
    from PIL import Image

    from robots_sim_contracts.recording import FILE, save

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is needed to encode the videos")
    task, scene = load_task("pick_orange", PKG), load_scene("leisaac_kitchen_orange", PKG)
    inst = {**make_instances(task, scene, seed=3, count=1)[0], "index": 0}
    src = tmp_path / "bucket"
    shutil.copytree(PKG / "robots" / "so101", src / "packages" / "robots" / "so101", ignore=shutil.ignore_patterns("fetched"))
    ep = src / "runs" / "m1" / "ep-001"
    ep.mkdir(parents=True)
    n, fps = 45, 30
    t = [0.5 + i / fps for i in range(n)]
    q = [[0.0, -0.5 + 0.01 * i, 0.4, 0.2, 0.0, 0.3] for i in range(n)]

    def jpeg(i):
        b = io.BytesIO()
        Image.new("RGB", (64, 48), (i * 5 % 255, 80, 120)).save(b, format="JPEG")
        return b.getvalue()

    save(ep / FILE, t, q, [[v + 0.05 for v in r] for r in q], {"front": [jpeg(i) for i in range(n)],
                                                                 "wrist": [jpeg(i + 1) for i in range(n)]})
    plate = next(o["xyz"] for o in inst["objects"] if o["name"] == "Plate")
    oranges = [o["name"] for o in inst["objects"] if o["name"].startswith("Orange")]
    trace = [{"type": "episode_start", "t": 0.5, "episode": "ep-001"}]
    for i, ti in enumerate(t):
        objs = {o["name"]: list(o["xyz"]) for o in inst["objects"]}
        if i > n // 2:                                        # in the second half every orange is on the plate
            objs.update({k: [plate[0], plate[1], plate[2] + 0.01] for k in oranges})
        trace.append({"type": "objects", "t": ti, "episode": "ep-001", "objects": objs, "joints_deg": {}})
    trace.append({"type": "episode_end", "t": t[-1], "episode": "ep-001"})
    (ep / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in trace))
    (ep / "verdict.json").write_text(json.dumps({"success": True, "mode": "manipulation", "engine": "mujoco",
                                                 "itemsInContainer": 3, "itemsTotal": 3}))
    (src / "runs" / "m1" / "instances.json").write_text(json.dumps([inst]))
    summary = convert(src, tmp_path / "ds", runs=["m1"])
    assert summary["episodes"] == 1 and summary["frames"] == n and summary["successes"] == 1, summary
    data = pq.read_table(next((tmp_path / "ds" / "data").rglob("*.parquet"))).to_pydict()
    robot = load_robot("so101", PKG)
    mu = robot.doc["base"]["motor_units"]["shoulder_lift"]
    (j0, j1), (m0, m1) = mu["joint_deg"], mu["motor"]
    want = (math.degrees(q[0][1]) - j0) / (j1 - j0) * (m1 - m0) + m0
    assert abs(data["observation.state"][0][1] - want) < 1e-3                # the robot's motor units
    assert data["next.success"][-1] and not data["next.success"][0]          # labelled from the trace
    info = json.loads((tmp_path / "ds" / "meta" / "info.json").read_text())
    assert {"observation.images.front", "observation.images.wrist"} <= set(info["features"])


# ----------------------------------------------------------------------------- mixtures


def test_datasets_mix_without_reencoding(tmp_path):
    from robots_sim_dataset.lerobot_v3 import video_frames
    from robots_sim_dataset.mix import mix_datasets

    a, b = tmp_path / "a", tmp_path / "b"
    convert(make_source(tmp_path / "sa", {"r1": [{"success": True}, {"success": False}, {"success": True}]}), a,
            writer_opts={"data_file_mb": 0, "video_file_mb": 0})            # one file per episode
    convert(make_source(tmp_path / "sb", {"r1": [{"success": False}, {"success": True}]}), b)   # one file for both
    out = tmp_path / "mix"
    s = mix_datasets([{"root": a, "name": "a", "episodes": 2}, {"root": b, "name": "b"}], out)
    info = json.loads((out / "meta" / "info.json").read_text())
    eps = pq.read_table(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pylist()
    src_a = pq.read_table(a / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pylist()
    src_b = pq.read_table(b / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pylist()
    n = src_a[0]["length"]
    assert s["episodes"] == info["total_episodes"] == 4 and s["frames"] == info["total_frames"] == 4 * n
    assert [e["mix/source"] for e in eps] == ["a", "a", "b", "b"] and [e["mix/source_episode"] for e in eps] == [0, 1, 0, 1]
    assert [e["episode_index"] for e in eps] == [0, 1, 2, 3]
    assert [(e["dataset_from_index"], e["dataset_to_index"]) for e in eps] == [(i * n, (i + 1) * n) for i in range(4)]
    # b's two episodes share one video file: copied once, spans kept
    cam = "observation.images.wrist"
    assert [e[f"videos/{cam}/file_index"] for e in eps] == [0, 1, 2, 2]
    assert [e[f"videos/{cam}/from_timestamp"] for e in eps[2:]] == [r[f"videos/{cam}/from_timestamp"] for r in src_b]
    assert len(list((out / "videos" / cam / "chunk-000").glob("*.mp4"))) == 3
    assert video_frames(out / "videos" / cam / "chunk-000" / "file-002.mp4") == 2 * n
    rows = pa.concat_tables([pq.read_table(f) for f in sorted((out / "data").rglob("*.parquet"))]).to_pydict()
    assert rows["index"] == list(range(4 * n)) and sorted(set(rows["episode_index"])) == [0, 1, 2, 3]
    assert set(rows["task_index"]) == {0}
    stats = json.loads((out / "meta" / "stats.json").read_text())
    assert stats["action"]["count"] == [4 * n] and len(stats[cam]["mean"]) == 3
    assert s["cameras"] and s["sources"] == [{"name": "a", "episodes": 2, "of": 3, "frames": 2 * n},
                                             {"name": "b", "episodes": 2, "of": 2, "frames": 2 * n}]


def test_datasets_of_different_rates_do_not_mix(tmp_path):
    from robots_sim_dataset.mix import mix_datasets

    a = tmp_path / "a"
    convert(make_source(tmp_path / "sa", {"r1": [{"success": True}]}), a)
    b = tmp_path / "b"
    shutil.copytree(a, b)
    info = json.loads((b / "meta" / "info.json").read_text())
    (b / "meta" / "info.json").write_text(json.dumps({**info, "fps": 15}))
    with pytest.raises(ValueError, match="frame rate"):
        mix_datasets([{"root": a}, {"root": b}], tmp_path / "out")


@pytest.mark.skipif(not os.environ.get("LEROBOT_PYTHON"), reason="set LEROBOT_PYTHON to a Python with lerobot>=0.4")
def test_lerobot_loads_a_mixture(tmp_path):
    from robots_sim_dataset.mix import mix_datasets

    a, b = tmp_path / "a", tmp_path / "b"
    convert(make_source(tmp_path / "sa", {"r1": [{"success": True}, {"success": False}]}), a,
            writer_opts={"data_file_mb": 0, "video_file_mb": 0})
    convert(make_source(tmp_path / "sb", {"r1": [{"success": False}, {"success": True}]}), b)
    out = tmp_path / "mix"
    mix_datasets([{"root": a, "episodes": 1}, {"root": b}], out)
    script = textwrap.dedent(f"""
        import json
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        ds = LeRobotDataset("local/robots-sim-mix", root={str(out)!r}, video_backend="pyav")
        def frame_no(img):
            a = img.numpy().mean(0)
            return sum(1 << b for b in range(8) if a[0:16, b * 8 + 2:b * 8 + 6].mean() > 0.5)
        got = []
        for e in range(ds.num_episodes):
            s = ds.meta.episodes[e]["dataset_from_index"]
            got.append([frame_no(ds[s + f][k]) for f in (0, 45)
                        for k in ("observation.images.front", "observation.images.wrist")])
        print(json.dumps({{"episodes": ds.num_episodes, "len": len(ds), "frames": got,
                          "ep": [int(ds[ds.meta.episodes[e]["dataset_from_index"]]["episode_index"]) for e in range(3)]}}))
    """)
    r = subprocess.run([os.environ["LEROBOT_PYTHON"], "-c", script], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["episodes"] == 3 and got["ep"] == [0, 1, 2]
    assert got["frames"] == [[30, 30, 75, 75]] * 3          # every episode's span, including b's second in a shared file


def test_a_hub_dataset_without_labels_mixes_on_the_common_features(tmp_path):
    from robots_sim_dataset.mix import mix_datasets

    a, hub = tmp_path / "a", tmp_path / "hub"
    convert(make_source(tmp_path / "sa", {"r1": [{"success": True}]}), a)
    convert(make_source(tmp_path / "sb", {"r1": [{"success": True}]}), hub)
    labels = ["next.reward", "next.success", "next.done", "time.measured"]
    info = json.loads((hub / "meta" / "info.json").read_text())       # as LeIsaac's Hub dataset: no labels
    (hub / "meta" / "info.json").write_text(json.dumps({**info, "features": {k: v for k, v in info["features"].items()
                                                                            if k not in labels}}))
    for f in (hub / "data").rglob("*.parquet"):
        t = pq.read_table(f)
        pq.write_table(t.select([c for c in t.column_names if c not in labels]), f)
    s = mix_datasets([{"root": a, "name": "mujoco"}, {"root": hub, "name": "leisaac"}], tmp_path / "mix")
    assert s["droppedFeatures"] == sorted(labels) and s["episodes"] == 2
    out = json.loads((tmp_path / "mix" / "meta" / "info.json").read_text())
    assert not set(labels) & set(out["features"])
    cols = pq.read_table(next((tmp_path / "mix" / "data").rglob("*.parquet"))).column_names
    assert not set(labels) & set(cols) and "observation.state" in cols
    eps = pq.read_table(tmp_path / "mix" / "meta" / "episodes" / "chunk-000" / "file-000.parquet").column_names
    assert not any(c.startswith("stats/next.") for c in eps)
    # nothing in common to learn from: refused
    info2 = json.loads((hub / "meta" / "info.json").read_text())
    (hub / "meta" / "info.json").write_text(json.dumps({**info2, "features": {k: v for k, v in info2["features"].items()
                                                                             if k != "action"}}))
    with pytest.raises(ValueError, match="share no action"):
        mix_datasets([{"root": a}, {"root": hub}], tmp_path / "mix2")


def _pts(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts", "-of", "csv=p=0",
                        str(path)], capture_output=True, text=True, check=True)
    return sorted(int(x) for x in r.stdout.split())


def test_mixing_puts_drifted_frames_back_on_their_exact_times(tmp_path):
    """Long exports from the converter's concat drifted by a few ticks (1/30000 s) per frame late in a file; LeRobot
    rejects more than 0.1 ms. A mixture (even of one dataset) retimes every frame onto its grid."""
    from robots_sim_dataset.mix import mix_datasets

    a = tmp_path / "a"
    convert(make_source(tmp_path / "sa", {"r1": [{"success": True}, {"success": True}]}), a)
    vid = a / "videos" / "observation.images.front" / "chunk-000" / "file-000.mp4"
    drifted = vid.with_suffix(".drift.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(vid), "-c", "copy", "-bsf:v",
                    r"setts=pts=PTS-4*gt(N\,40):dts=DTS-4*gt(N\,40)", "-video_track_timescale", "30000", str(drifted)], check=True)
    drifted.replace(vid)
    assert any(p % 1000 for p in _pts(vid))                     # 4 ticks early after frame 40: as the old exports
    mix_datasets([{"root": a}], tmp_path / "mix")
    out = _pts(tmp_path / "mix" / "videos" / "observation.images.front" / "chunk-000" / "file-000.mp4")
    assert out == [i * 1000 for i in range(len(out))]


def test_concatenated_episodes_stay_on_their_exact_times(tmp_path):
    src = make_source(tmp_path, {"r1": [{"success": True}] * 3})
    convert(src, tmp_path / "ds")
    out = _pts(tmp_path / "ds" / "videos" / "observation.images.wrist" / "chunk-000" / "file-000.mp4")
    assert out == [i * 1000 for i in range(len(out))]


def test_repair_retimes_only_drifted_videos_in_place(tmp_path):
    from robots_sim_dataset import repair

    a = tmp_path / "bucket" / "datasets" / "d1" / "dataset"
    convert(make_source(tmp_path / "sa", {"r1": [{"success": True}]}), a)
    vid = a / "videos" / "observation.images.front" / "chunk-000" / "file-000.mp4"
    tmp = vid.with_suffix(".x.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(vid), "-c", "copy", "-bsf:v",
                    r"setts=pts=PTS-3*gt(N\,10):dts=DTS-3*gt(N\,10)", "-video_track_timescale", "30000", str(tmp)], check=True)
    tmp.replace(vid)

    class S3:                                     # the bucket as a local folder
        root = tmp_path / "bucket"

        def get_object(self, Bucket, Key):
            import io
            return {"Body": io.BytesIO((self.root / Key).read_bytes())}

        def get_paginator(self, _):
            class P:
                def paginate(_s, Bucket, Prefix):
                    return [{"Contents": [{"Key": str(p.relative_to(S3.root))} for p in S3.root.rglob("*")
                                          if p.is_file() and str(p.relative_to(S3.root)).startswith(Prefix)]}]
            return P()

        def download_file(self, Bucket, Key, dest):
            shutil.copyfile(self.root / Key, dest)

        def upload_file(self, src, Bucket, Key, ExtraArgs=None):
            shutil.copyfile(src, self.root / Key)

    r = repair.repair(S3(), "b", "d1")
    assert r["retimed"] == ["videos/observation.images.front/chunk-000/file-000.mp4"] and r["videos"] == 2
    assert repair.on_grid(vid) and repair.repair(S3(), "b", "d1")["retimed"] == []
