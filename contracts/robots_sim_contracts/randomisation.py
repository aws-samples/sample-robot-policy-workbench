"""One randomisation spec for both simulators (design §5.7, §5.11).

A manipulation task declares the ranges of its robustness randomisation in ``task.yaml``::

    randomisation:
      object_yaw_rad: 0.4          # each tracked object's yaw, uniform in [-a, a]
      light_intensity: [0.5, 1.5]  # factor on every light of the scene
      camera_xyz_m: 0.01           # each robot camera's position offset, uniform per axis in [-a, a]
      camera_rpy_rad: 0.05         # each robot camera's orientation offset (roll, pitch, yaw)

The ranges are the randomisation at **level 1**. A robots-sim run applies them at the level of its ``RANDOMISATION``
parameter (default 0: none); the Isaac Lab task of the same scene applies them at the level of
``ROBOTS_SIM_RANDOMISATION`` (default 0). Level 0.5 halves every range (light: around 1). The object noise of
``instances.object_noise_m`` is part of the task's episodes, not of this spec, and is always applied.

Per episode the values are sampled from the run's seed and the episode index, so two runs with the same seed and
level meet the same randomisation. In robots-sim they travel in the runner's ground-truth episode marker to the
simulator; the control stack does not receive them.
"""
from __future__ import annotations

import math
import random
from typing import Any

KEYS = {"object_yaw_rad", "light_intensity", "camera_xyz_m", "camera_rpy_rad"}


def spec(task_doc: dict[str, Any] | None) -> dict[str, Any]:
    r = dict(((task_doc or {}).get("randomisation") or {}))
    lo, hi = (float(v) for v in r.get("light_intensity", (1.0, 1.0)))
    return {"object_yaw_rad": float(r.get("object_yaw_rad", 0.0)), "light_intensity": (lo, hi),
            "camera_xyz_m": float(r.get("camera_xyz_m", 0.0)), "camera_rpy_rad": float(r.get("camera_rpy_rad", 0.0))}


def problems(task_doc: dict[str, Any]) -> list[str]:
    r = task_doc.get("randomisation")
    if r is None:
        return []
    if not isinstance(r, dict):
        return ["randomisation must be a mapping"]
    out = [f"unknown randomisation key {k!r} (known: {sorted(KEYS)})" for k in sorted(set(r) - KEYS)]
    for k, hi in (("object_yaw_rad", math.pi), ("camera_xyz_m", 0.1), ("camera_rpy_rad", 0.5)):
        v = r.get(k, 0.0)
        if not isinstance(v, (int, float)) or not 0 <= v <= hi:
            out.append(f"randomisation.{k} must be a number in [0, {hi}]")
    li = r.get("light_intensity", [1.0, 1.0])
    if not (isinstance(li, (list, tuple)) and len(li) == 2 and all(isinstance(v, (int, float)) for v in li)
            and 0 < li[0] <= 1 <= li[1] <= 10):
        out.append("randomisation.light_intensity must be [lo, hi] with 0 < lo <= 1 <= hi <= 10")
    return out


def scaled(sp: dict[str, Any], level: float) -> dict[str, Any]:
    """The ranges at ``level`` (0: none, 1: as declared)."""
    level = max(0.0, float(level))
    lo, hi = sp["light_intensity"]
    return {"object_yaw_rad": sp["object_yaw_rad"] * level, "light_intensity": (1 - (1 - lo) * level, 1 + (hi - 1) * level),
            "camera_xyz_m": sp["camera_xyz_m"] * level, "camera_rpy_rad": sp["camera_rpy_rad"] * level}


def sample(task_doc: dict[str, Any], *, seed: int, index: int, level: float, objects: list[str]) -> dict[str, Any] | None:
    """One episode's values (None at level 0 or without a spec). Cameras get a seed: the simulator draws each of its
    cameras' offsets from it in the robot's camera order (``camera_offsets``)."""
    if level <= 0 or not (task_doc or {}).get("randomisation"):
        return None
    sp = scaled(spec(task_doc), level)
    rng = random.Random(f"randomisation:{task_doc.get('name')}:{seed}:{index}")
    lo, hi = sp["light_intensity"]
    return {"level": round(float(level), 3),
            "object_yaw": {o: round(rng.uniform(-sp["object_yaw_rad"], sp["object_yaw_rad"]), 4) for o in objects},
            "light_scale": round(rng.uniform(lo, hi), 4),
            "camera": {"xyz_m": sp["camera_xyz_m"], "rpy_rad": sp["camera_rpy_rad"], "seed": rng.randrange(1 << 30)}}


def camera_offsets(r: dict[str, Any] | None, names: list[str]) -> dict[str, list[float]]:
    """[dx, dy, dz, droll, dpitch, dyaw] per camera, in the order given (deterministic from the episode's values)."""
    if not r or not r.get("camera"):
        return {}
    c = r["camera"]
    rng = random.Random(int(c.get("seed", 0)))
    a, b = float(c.get("xyz_m", 0.0)), float(c.get("rpy_rad", 0.0))
    return {n: [rng.uniform(-a, a) for _ in range(3)] + [rng.uniform(-b, b) for _ in range(3)] for n in names}


def yaw_quat_wxyz(base_wxyz, yaw: float) -> list[float]:
    """``base`` turned by ``yaw`` about the world z axis."""
    w, x, y, z = (float(v) for v in base_wxyz)
    c, s = math.cos(yaw / 2), math.sin(yaw / 2)
    return [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
