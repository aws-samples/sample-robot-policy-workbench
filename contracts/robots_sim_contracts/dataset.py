"""LeRobot v3 dataset export (design §5.8): what a robot records into a dataset, and the ground-truth labels.

A robot package opts in with a ``dataset`` section in ``robot.yaml``; the converter job
(``images/dataset/robots_sim_dataset``) turns an episode's MCAP bag (what the robot saw and was told) plus its
ground-truth trace and verdict (what really happened) into LeRobot v3 frames:

    dataset:
      robot_type: so101_follower          # LeRobot's robot_type (info.json)
      fps: 30                             # frame rate of the dataset (the bag is resampled onto this grid)
      state:  {source: joint_state, topic: /so101/joint_states, units: motor}
      action: {source: joint_trajectory, topic: /so101/joint_trajectory, units: motor}
      cameras: [front, wrist]             # sensors.cameras names -> observation.images.<name>

Sources (``names`` are the LeRobot feature names, in order):
  state  joint_state       sensor_msgs/JointState, base.joints   -> "<joint>.pos"
         odometry          nav_msgs/Odometry                     -> x, y, yaw, vx, wz
  action joint_trajectory  trajectory_msgs/JointTrajectory: the point being played at the frame time (one point per
                           physics step after it arrived, then hold); before the first one the arm holds its state
         twist             geometry_msgs/Twist, held until base.cmd_timeout_s (the robot stops on a stale command)
                                                                 -> vx, vy, wz
  ``units: motor`` maps joint radians to the robot's motor units (``base.motor_units``, LeRobot's calibration), the
  units policies trained on LeRobot data use; ``rad`` keeps radians.

Ground-truth labels (never visible to the controller; computed from the trace and the verdict, the same scorer the
run used):
  next.reward   per-frame progress in [0, 1]: items in the container / items (manipulation), waypoints reached /
                waypoints (navigation)
  next.success  the episode's ground-truth success has been reached by this frame (monotone; all false in a failed
                episode)
  next.done     the last frame of the episode
  episode       success, failure reason and the verdict's metrics in meta/episodes (one row per episode)

Dependency-free like the rest of this package: the converter does the numerics.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from typing import Any

from .packages import PackageError
from .scoring import first_success, item_start, items_in_container

STATE_SOURCES = ("joint_state", "odometry")
ACTION_SOURCES = ("joint_trajectory", "twist")
UNITS = ("motor", "rad")
ODOM_NAMES = ["x", "y", "yaw", "vx", "wz"]
TWIST_NAMES = ["vx", "vy", "wz"]
DEFAULT_FPS = 30
MAX_FPS = 120
# A dataset (one export job) in the runs table: partition DATASET_PREFIX + id, sort key DATASET_ITEM. Its files go
# to s3://<data>/datasets/<id>/: dataset/ (the LeRobot tree) and <name>.tar (the same tree, one download).
DATASET_PREFIX = "dataset#"
DATASET_ITEM = "#dataset"


def dataset_s3_prefix(dataset_id: str) -> str:
    return f"datasets/{dataset_id}/"


def camera_topic(ns: str, cam: str) -> str:
    return f"/{ns}/camera/{cam}/image_raw/compressed"


def depth_topic(ns: str, cam: str) -> str:
    """A depth camera's frames: ``sensor_msgs/CompressedImage``, 16-bit PNG of millimetres (format ``16UC1; png``)."""
    return f"/{ns}/camera/{cam}/depth/image_raw/compressed"


def dataset_spec(robot_doc: dict[str, Any]) -> dict[str, Any] | None:
    """The resolved ``dataset`` section of a robot.yaml (None if the robot does not export datasets).

    Raises PackageError when the section is malformed or does not fit the robot."""
    d = robot_doc.get("dataset")
    if d is None:
        return None
    name = robot_doc.get("name", "?")
    if not isinstance(d, dict):
        raise PackageError(f"robot {name}: dataset must be a mapping")
    base = robot_doc.get("base") or {}
    ns = robot_doc.get("namespace", name)
    fps = d.get("fps", DEFAULT_FPS)
    if not isinstance(fps, int) or isinstance(fps, bool) or not 1 <= fps <= MAX_FPS:
        raise PackageError(f"robot {name}: dataset.fps must be an integer in [1, {MAX_FPS}]")
    joints = [str(j) for j in base.get("joints") or []]

    def stream(key: str, sources: tuple[str, ...]) -> dict[str, Any]:
        s = d.get(key)
        if not isinstance(s, dict) or s.get("source") not in sources or not s.get("topic"):
            raise PackageError(f"robot {name}: dataset.{key} needs source ({' | '.join(sources)}) and topic")
        src, units = s["source"], s.get("units", "rad")
        if src in ("joint_state", "joint_trajectory"):
            if not joints:
                raise PackageError(f"robot {name}: dataset.{key}.source {src} needs base.joints")
            if units not in UNITS:
                raise PackageError(f"robot {name}: dataset.{key}.units must be motor or rad")
            if units == "motor" and (missing := [j for j in joints if j not in (base.get("motor_units") or {})]):
                raise PackageError(f"robot {name}: dataset.{key}.units motor needs base.motor_units for every joint "
                                   f"(missing {missing})")
            names = [f"{j}.pos" for j in joints]
        else:
            units = None
            names = list(ODOM_NAMES if src == "odometry" else TWIST_NAMES)
        return {"source": src, "topic": str(s["topic"]), "units": units, "names": names}

    state, action = stream("state", STATE_SOURCES), stream("action", ACTION_SOURCES)
    if (state["source"] == "joint_state") != (action["source"] == "joint_trajectory"):
        raise PackageError(f"robot {name}: dataset state/action must be joint_state + joint_trajectory (an arm) or "
                           "odometry + twist (a mobile base)")
    known = {c.get("name"): c for c in (robot_doc.get("sensors") or {}).get("cameras") or []}
    cams = d.get("cameras", list(known))
    if not isinstance(cams, list) or not cams:
        raise PackageError(f"robot {name}: dataset.cameras must list at least one camera")
    cameras = []
    for c in cams:
        if c not in known:
            raise PackageError(f"robot {name}: dataset.cameras names {c!r}, which is not in sensors.cameras")
        k = known[c]
        cameras.append({"name": c, "key": f"observation.images.{c}", "topic": camera_topic(ns, c),
                        "width": int(k["width"]), "height": int(k["height"]), "rate_hz": float(k.get("rate_hz", fps))})
    # depth frames: ``dataset.depth`` names depth cameras; each becomes observation.images.<name>_depth, a
    # grey video of depth over [0, depth.max_m] (LeRobot's video.is_depth_map)
    depth = d.get("depth") or []
    if not isinstance(depth, list):
        raise PackageError(f"robot {name}: dataset.depth must be a list of camera names")
    for c in depth:
        if c not in known or not known[c].get("depth"):
            raise PackageError(f"robot {name}: dataset.depth names {c!r}, which is not a depth camera (sensors.cameras "
                               "with depth)")
        k = known[c]
        cameras.append({"name": f"{c}_depth", "key": f"observation.images.{c}_depth", "topic": depth_topic(ns, c),
                        "width": int(k["width"]), "height": int(k["height"]), "rate_hz": float(k.get("rate_hz", fps)),
                        "depth_max_m": float(k["depth"].get("max_m", 10.0))})
    return {"robot_type": str(d.get("robot_type") or name), "fps": fps, "state": state, "action": action,
            "cameras": cameras, "cmd_timeout_s": float(base.get("cmd_timeout_s", 0.5)),
            "trajectory_max_points": int(base.get("trajectory_max_points", 400)),
            "joints": joints, "motor_units": dict(base.get("motor_units") or {})}


def units_json(spec: dict[str, Any]) -> dict[str, Any] | None:
    """``meta/units.json`` in the strands-robots recording's form (``units``, ``joints``: per ``<joint>.pos`` the stored
    range, its radians and LeRobot's norm mode), so a library ``Policy`` trained on this dataset reads state and
    action in the units the dataset stores. None when the dataset stores radians or the robot has no motor units."""
    if spec["state"].get("units") != "motor" or not spec["motor_units"]:
        return None
    joints = {}
    for j in spec["joints"]:
        m = spec["motor_units"][j]
        lo, hi = (float(x) for x in m["motor"])
        joints[f"{j}.pos"] = {"range": [lo, hi], "rad": [math.radians(float(x)) for x in m["joint_deg"]],
                              "mode": "range_0_100" if (lo, hi) == (0.0, 100.0) else "range_m100_100"}
    return {"units": "lerobot", "joints": joints, "robot": spec["robot_type"]}


def bag_topics(robot_doc: dict[str, Any]) -> list[str]:
    """Topics an episode's bag must contain for the dataset export (empty if the robot exports none)."""
    try:
        spec = dataset_spec(robot_doc)
    except PackageError:
        return []
    if spec is None:
        return []
    return sorted({spec["state"]["topic"], spec["action"]["topic"], *(c["topic"] for c in spec["cameras"])})


def to_motor(q_rad: list[float], joints: list[str], table: dict) -> list[float]:
    """Joint radians -> the robot driver's motor units (LeRobot calibration; same map as the control stack's)."""
    out = []
    for j, v in zip(joints, q_rad):
        if j in table:
            (j0, j1), (m0, m1) = table[j]["joint_deg"], table[j]["motor"]
            out.append((math.degrees(v) - j0) / (j1 - j0) * (m1 - m0) + m0)
        else:
            out.append(float(v))
    return out


def scoring_instance(instance: dict, robot_doc: dict | None) -> dict:
    """A task instance plus what scoring needs from the robot package (an arm's rest pose); the runner scores with
    this, and the converter labels with it."""
    if instance.get("kind") != "manipulation" or robot_doc is None:
        return instance
    b = robot_doc.get("base") or {}
    return {**instance, "rest_pose_deg": b.get("rest_pose_deg") or {}, "rest_tolerance_deg": b.get("rest_tolerance_deg", 30)}


# ----------------------------------------------------------------------------- ground-truth labels


def episode_bounds(events: list[dict]) -> tuple[float | None, float | None]:
    """Simulated start and end of an episode in its trace (episode_start / episode_end, else the samples)."""
    ts = [e["t"] for e in events if "t" in e]
    start = next((e["t"] for e in events if e.get("type") == "episode_start"), min(ts) if ts else None)
    end = next((e["t"] for e in events if e.get("type") == "episode_end"), max(ts) if ts else None)
    return start, end


def success_time(events: list[dict], instance: dict, verdict: dict) -> float | None:
    """When ground truth says the episode was won (simulated time), or None for a failed episode."""
    if not verdict.get("success"):
        return None
    t_start, t_end = episode_bounds(events)
    if instance.get("kind") == "manipulation":
        samples = [e for e in events if e.get("type") == "objects"]
        won = first_success(samples, instance["success_spec"], instance.get("rest_pose_deg") or {},
                            float(instance.get("rest_tolerance_deg", 30.0)))
        return won["t"] if won else t_end
    if verdict.get("mode") == "session" or not verdict.get("waypointsTotal"):
        return t_end                       # a session has no goal: it is won by staying safe to the end
    return (t_start or 0.0) + float(verdict.get("durationS") or 0.0)


def frame_labels(events: list[dict], instance: dict, verdict: dict, times: list[float]) -> dict[str, list]:
    """Per-frame ground-truth labels at the given simulated times: reward (progress in [0, 1]), success (reached by
    then), done (last frame)."""
    n = len(times)
    t_win = success_time(events, instance, verdict)
    success = [t_win is not None and t >= t_win - 1e-6 for t in times]
    if success and t_win is not None and not success[-1]:
        # the bag can end a little before the trace's success sample (the runner stops on success): label the last
        # frame a success only if the success came within one frame period of it
        period = times[-1] - times[-2] if n > 1 else 0.0
        success[-1] = t_win - times[-1] <= period + 1e-6
    if instance.get("kind") == "manipulation":
        spec = instance["success_spec"]
        samples = sorted((e for e in events if e.get("type") == "objects"), key=lambda e: e["t"])
        st = [s["t"] for s in samples]
        total = max(len(spec["items"]), 1)
        start = item_start(samples)
        reward = []
        for t in times:
            i = bisect_right(st, t + 1e-9) - 1
            reward.append(len(items_in_container(samples[i], spec, start)) / total if i >= 0 else 0.0)
    else:
        t_start, _ = episode_bounds(events)
        reached = sorted((t_start or 0.0) + float(w["t"]) for w in verdict.get("waypoints") or [] if w.get("t") is not None)
        total = len(verdict.get("waypoints") or [])
        if total:
            reward = [bisect_right(reached, t + 1e-9) / total for t in times]
        else:
            reward = [1.0 if s else 0.0 for s in success]
    return {"reward": reward, "success": success, "done": [i == n - 1 for i in range(n)]}


EPISODE_METRICS = ("durationS", "episodeSimS", "itemsInContainer", "itemsTotal", "itemsPeak", "waypointsReached",
                   "waypointsTotal", "collisions", "falls", "pathLengthM", "timedOut", "endedAtRest")


def episode_labels(verdict: dict) -> dict[str, Any]:
    """Episode-level ground truth for meta/episodes: success, the failure reason and the verdict's metrics."""
    out: dict[str, Any] = {"success": bool(verdict.get("success")), "failure_reason": verdict.get("failureReason") or ""}
    for k in EPISODE_METRICS:
        v = verdict.get(k)
        out[f"verdict/{k}"] = None if v is None else (bool(v) if isinstance(v, bool) else float(v))
    return out


def features_summary(features: dict[str, Any]) -> dict[str, Any]:
    """The dataset's cameras, state and action as a training job's model registration reads them (the same keys an
    Isaac Lab expert's dataset item carries): without them a model trained on a fleet export had no cameras."""
    cams = [{"key": k, "dtype": f["dtype"], "shape": list(f["shape"])} for k, f in features.items()
            if f.get("dtype") == "video"]
    return {"cameras": cams, "state": list((features.get("observation.state") or {}).get("names") or []),
            "action": list((features.get("action") or {}).get("names") or [])}
