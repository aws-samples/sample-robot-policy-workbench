"""One episode -> dataset frames on a fixed-rate grid of simulated time.

Inputs: the robot's dataset spec (``robots_sim_contracts.dataset.dataset_spec``), the bag's streams, the episode's
ground-truth trace events, its scoring instance and its verdict. Every stream is sampled by zero-order hold (the
latest message at or before the frame time), which is what the robot itself would have had at that moment:

  state   the latest joint state / odometry
  action  the joint target being played at the frame time (a trajectory plays one point per physics step after it
          arrives, then holds its last point; a new one replaces it) / the latest /cmd_vel, zero once stale
  images  the latest JPEG of each camera (the encoder turns them into the episode's video)
  labels  ground truth: progress reward, success reached, last frame (``robots_sim_contracts.dataset.frame_labels``)

The episode starts when every observed stream has a message and, with ``trim_idle``, at the first command (a VLA
loads its model and a navigation stack plans before anything moves; those frames carry no behaviour). It ends at
the end of the bag or of the trace's episode segment, whichever comes first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from robots_sim_contracts.dataset import episode_bounds, episode_labels, frame_labels, to_motor

from .bag import Stream


class EpisodeError(ValueError):
    """The episode cannot be converted (missing streams, too short); the job skips it with this reason."""


@dataclass
class EpisodeFrames:
    times: np.ndarray                       # simulated seconds, one per frame
    state: np.ndarray                       # (n, d) float32
    action: np.ndarray                      # (n, d) float32
    images: dict[str, list[bytes]]          # feature key -> one JPEG per frame
    reward: np.ndarray                      # (n,) float32
    success: np.ndarray                     # (n,) bool
    done: np.ndarray                        # (n,) bool
    task: str
    meta: dict[str, Any] = field(default_factory=dict)
    # when each frame's observation was read (the state sample's stamp), seconds from the first frame; None: the grid
    measured: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.times)


def depth_png_to_jpeg(png: bytes, max_m: float, quality: int = 95) -> bytes:
    """A depth frame (16-bit PNG, millimetres; 0 = no return) as an 8-bit grey JPEG: 0 m black, ``max_m`` and beyond
    (and no return) white. The dataset's video of it is LeRobot's ``is_depth_map``; ``video.depth_max_m`` is the scale."""
    from io import BytesIO

    from PIL import Image

    mm = np.asarray(Image.open(BytesIO(png)), dtype=np.float64)
    mm = np.where(mm <= 0, max_m * 1000.0, mm)
    g = np.clip(mm / (max_m * 1000.0) * 255.0, 0, 255).astype(np.uint8)
    out = BytesIO()
    Image.fromarray(g, mode="L").convert("RGB").save(out, format="JPEG", quality=quality)
    return out.getvalue()


def hold_index(stamps: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Index of the latest stamp <= each time (-1 before the first)."""
    return np.searchsorted(stamps, times + 1e-9, side="right") - 1


def _joint_vector(names: list[str], values: list[float], joints: list[str]) -> list[float] | None:
    idx = {n: i for i, n in enumerate(names)}
    if not all(j in idx for j in joints):
        return None
    return [float(values[idx[j]]) for j in joints]


def joint_states(stream: Stream, joints: list[str]) -> tuple[np.ndarray, np.ndarray]:
    t, q = [], []
    for ts, m in zip(stream.times, stream.msgs):
        v = _joint_vector(list(m.name), list(m.position), joints)
        if v is not None:
            t.append(ts)
            q.append(v)
    return np.asarray(t, dtype=np.float64), np.asarray(q, dtype=np.float64).reshape(len(q), len(joints))


def odometry(stream: Stream) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for m in stream.msgs:
        p, o, tw = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist
        yaw = math.atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z))
        rows.append([p.x, p.y, yaw, tw.linear.x, tw.angular.z])
    return np.asarray(stream.times, dtype=np.float64), np.asarray(rows, dtype=np.float64).reshape(len(rows), 5)


def _duration(d: Any) -> float:
    return float(d.sec) + float(d.nanosec) * 1e-9


def trajectory_targets(stream: Stream, joints: list[str], times: np.ndarray, fallback: np.ndarray,
                       max_points: int = 400) -> tuple[np.ndarray, int]:
    """The joint target the robot is driven to at each time, and how many trajectories were unusable (a joint
    missing, no points). ``fallback`` (n, d): the target before any trajectory (the arm holds where it is)."""
    trajs = []                               # (t_recv, apply times (k,), points (k, d))
    dropped = 0
    for t_recv, m in zip(stream.times, stream.msgs):
        names = list(m.joint_names)
        pts, tfs = [], []
        for p in m.points:
            v = _joint_vector(names, list(p.positions), joints)
            if v is None:
                break
            pts.append(v)
            tfs.append(_duration(p.time_from_start))
        if not pts or len(pts) != len(m.points) or len(pts) > max_points:
            dropped += 1                     # the robot's adapter refuses these too: they never moved the arm
            continue
        tfs_a = np.asarray(tfs)
        if not np.all(tfs_a > 0):            # informational only: fall back to one point per frame of the bag rate
            tfs_a = np.arange(1, len(pts) + 1, dtype=np.float64) * (tfs_a[tfs_a > 0].min() if np.any(tfs_a > 0) else 1 / 60)
        trajs.append((float(t_recv), t_recv + tfs_a, np.asarray(pts, dtype=np.float64)))
    out = fallback.astype(np.float64).copy()
    if not trajs:
        return out, dropped
    recv = np.asarray([tr[0] for tr in trajs])

    def target(k: int, t: float, i_frame: int) -> np.ndarray:
        while k >= 0:
            _, apply_t, pts = trajs[k]
            i = int(np.searchsorted(apply_t, t + 1e-9, side="right")) - 1
            if i >= 0:
                return pts[i]
            t = trajs[k][0]                  # its first point is not applied yet: the previous target still holds
            k -= 1
        return fallback[i_frame]

    for n, (t, k) in enumerate(zip(times, hold_index(recv, times))):
        out[n] = target(int(k), float(t), n)
    return out, dropped


def twist_commands(stream: Stream, times: np.ndarray, timeout_s: float) -> np.ndarray:
    if not len(stream):
        return np.zeros((len(times), 3))
    st = np.asarray(stream.times, dtype=np.float64)
    cmds = np.asarray([[m.linear.x, m.linear.y, m.angular.z] for m in stream.msgs], dtype=np.float64)
    idx = hold_index(st, times)
    out = np.zeros((len(times), 3))
    live = (idx >= 0) & (times - st[np.clip(idx, 0, None)] <= timeout_s + 1e-9)
    out[live] = cmds[idx[live]]
    return out


def _sample(t_stream: np.ndarray, values: np.ndarray, times: np.ndarray) -> np.ndarray:
    return values[np.clip(hold_index(t_stream, times), 0, None)]


def build_episode(spec: dict, streams: dict[str, Stream], events: list[dict], instance: dict, verdict: dict, *,
                  fps: int | None = None, trim_idle: bool = True) -> EpisodeFrames:
    fps = int(fps or spec["fps"])
    st_spec, ac_spec = spec["state"], spec["action"]
    arm = st_spec["source"] == "joint_state"
    joints = spec["joints"]
    # -- state
    s_stream = streams.get(st_spec["topic"]) or Stream(st_spec["topic"])
    if arm:
        t_state, state_vals = joint_states(s_stream, joints)
    else:
        t_state, state_vals = odometry(s_stream)
    if not len(t_state):
        raise EpisodeError(f"no {st_spec['source']} messages on {st_spec['topic']} in the bag")
    # -- cameras
    cams: dict[str, tuple[np.ndarray, list[bytes]]] = {}
    for c in spec["cameras"]:
        cs = streams.get(c["topic"]) or Stream(c["topic"])
        if not len(cs):
            raise EpisodeError(f"no frames of camera {c['name']} ({c['topic']}) in the bag; an arm's cameras are bagged "
                               "only in runs recorded with recordDataset")
        cams[c["key"]] = (np.asarray(cs.times, dtype=np.float64), [bytes(m.data) for m in cs.msgs])
    # -- window
    a_stream = streams.get(ac_spec["topic"]) or Stream(ac_spec["topic"])
    t0 = max([t_state[0], *(v[0][0] for v in cams.values())])
    t1 = min([t_state[-1], *(v[0][-1] for v in cams.values())])
    tr_start, tr_end = episode_bounds(events)
    if tr_start is not None:
        t0 = max(t0, tr_start)
    if tr_end is not None:
        t1 = min(t1, tr_end)
    if trim_idle and len(a_stream):
        t0 = max(t0, a_stream.times[0])
    if t1 - t0 < 1.0 / fps:
        raise EpisodeError(f"episode too short to convert ({max(t1 - t0, 0):.2f} s of overlapping data)")
    n = int(math.floor((t1 - t0) * fps + 1e-6)) + 1
    times = t0 + np.arange(n, dtype=np.float64) / fps
    # -- sample
    state = _sample(t_state, state_vals, times)
    dropped = 0
    if arm:
        action, dropped = trajectory_targets(a_stream, joints, times, fallback=state,
                                             max_points=spec.get("trajectory_max_points", 400))
        if st_spec["units"] == "motor":
            state = np.asarray([to_motor(list(r), joints, spec["motor_units"]) for r in state])
        if ac_spec["units"] == "motor":
            action = np.asarray([to_motor(list(r), joints, spec["motor_units"]) for r in action])
    else:
        action = twist_commands(a_stream, times, spec["cmd_timeout_s"])
    images = {k: [jpegs[i] for i in np.clip(hold_index(ts, times), 0, None)] for k, (ts, jpegs) in cams.items()}
    for c in spec["cameras"]:              # depth cameras: 16-bit PNG millimetres -> a grey JPEG over [0, max_m]
        if c.get("depth_max_m") and c["key"] in images:
            images[c["key"]] = [depth_png_to_jpeg(b, c["depth_max_m"]) for b in images[c["key"]]]
    labels = frame_labels(events, instance, verdict, [float(t) for t in times])
    read_t = np.asarray(t_state, dtype=np.float64)[np.clip(hold_index(np.asarray(t_state, dtype=np.float64), times), 0, None)]
    return EpisodeFrames(measured=read_t - read_t[0],
        times=times, state=state.astype(np.float32), action=action.astype(np.float32), images=images,
        reward=np.asarray(labels["reward"], dtype=np.float32), success=np.asarray(labels["success"], dtype=bool),
        done=np.asarray(labels["done"], dtype=bool), task=str(instance.get("instruction") or ""),
        meta={**episode_labels(verdict), "source/sim_t0": float(t0), "source/sim_t1": float(times[-1]),
              "source/commands": len(a_stream), "source/commands_unusable": dropped})


def episode_from_recording(spec: dict, rec: dict, events: list[dict], instance: dict, verdict: dict, *,
                           fps: int | None = None) -> EpisodeFrames:
    """A MuJoCo engine episode (``robots_sim_control.mujoco_record``: frames at the dataset's rate, joint positions and
    commanded targets in radians, one JPEG per camera) as an episode of the dataset: the same units, camera keys and
    per-frame labels (from the ground-truth trace) as an Isaac episode's."""
    fps = int(fps or spec["fps"])
    t = np.asarray(rec["t"], dtype=np.float64)
    if len(t) < 2:
        raise EpisodeError(f"the recording has {len(t)} frame(s)")
    if abs(float(np.median(np.diff(t))) - 1.0 / fps) > 0.5 / fps:
        raise EpisodeError(f"recorded at {1 / float(np.median(np.diff(t))):.1f} fps, the dataset is {fps} fps")
    joints = spec["joints"]
    state, action = np.asarray(rec["state_rad"], dtype=np.float64), np.asarray(rec["action_rad"], dtype=np.float64)
    if spec["state"]["units"] == "motor":
        state = np.asarray([to_motor(list(r), joints, spec["motor_units"]) for r in state])
    if spec["action"]["units"] == "motor":
        action = np.asarray([to_motor(list(r), joints, spec["motor_units"]) for r in action])
    images = {}
    for c in spec["cameras"]:
        frames = rec["images"].get(c["name"])
        if not frames or len(frames) != len(t):
            raise EpisodeError(f"no frames of camera {c['name']} in the recording")
        images[c["key"]] = frames
    t0 = float(t[0])
    times = t0 + np.arange(len(t), dtype=np.float64) / fps
    labels = frame_labels(events, instance, verdict, [float(x) for x in times])
    return EpisodeFrames(measured=t - t[0], times=times, state=state.astype(np.float32),
                         action=action.astype(np.float32), images=images,
                         reward=np.asarray(labels["reward"], dtype=np.float32),
                         success=np.asarray(labels["success"], dtype=bool), done=np.asarray(labels["done"], dtype=bool),
                         task=str(instance.get("instruction") or ""),
                         meta={**episode_labels(verdict), "source/sim_t0": t0, "source/sim_t1": float(times[-1]),
                               "source/engine": "mujoco"})
