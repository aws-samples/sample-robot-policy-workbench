"""Task instances: the concrete episodes of a run (start pose + ordered waypoints + instruction), seeded.

The same (task, scene, seed, index) always yields the same instance, so a verdict can be reproduced and two
controllers can be compared on identical episodes.
"""
from __future__ import annotations

import math
import random

from .randomisation import sample, yaw_quat_wxyz

from .packages import Scene, Task


def _fmt_wp(w: dict, with_heading: bool) -> str:
    s = f"{w['name']} (x={w['x']:.1f}, y={w['y']:.1f}"
    if with_heading:
        s += f", heading={math.degrees(w['yaw']):.0f} deg"
    return s + ")"


def make_instance(task: Task, scene: Scene, *, seed: int, index: int, level: float = 0.0) -> dict:
    if task.doc.get("kind") == "manipulation":
        return make_manipulation_instance(task, scene, seed=seed, index=index, level=level)
    spec = task.doc["instances"]
    rng = random.Random(f"{task.name}:{scene.name}:{seed}:{index}")
    spawn_name = spec.get("spawn", next(iter(scene.doc["spawns"])))
    spawn = scene.doc["spawns"].get(spawn_name) or scene.location(spawn_name)
    noise_m, noise_r = float(spec.get("start_noise_m", 0.0)), float(spec.get("start_noise_rad", 0.0))
    start = {
        "x": spawn["x"] + rng.uniform(-noise_m, noise_m),
        "y": spawn["y"] + rng.uniform(-noise_m, noise_m),
        "yaw": spawn["yaw"] + rng.uniform(-noise_r, noise_r),
    }
    candidates = [c for c in spec["candidates"] if c in scene.doc["locations"]]
    k = min(int(spec.get("waypoints_per_instance", 3)), len(candidates))
    names = rng.sample(candidates, k)
    if spec.get("return_to"):
        names.append(spec["return_to"])
    waypoints = [{"name": n, **scene.location(n)} for n in names]
    with_heading = task.doc["success"].get("heading_tolerance_rad") is not None
    instruction = task.doc["instruction"].format(waypoints=", ".join(_fmt_wp(w, with_heading) for w in waypoints))
    return {
        "index": index,
        "seed": seed,
        "task": task.name,
        "scene": scene.name,
        "start": start,
        "waypoints": waypoints,
        "instruction": instruction,
        "timeout_s": float(task.doc["timeout_s"]),
        "success_spec": dict(task.doc["success"]),
        "interactive": bool(task.doc.get("interactive", False)),
        "idle_timeout_s": float(task.doc.get("idle_timeout_s", 0) or 0),
    }


def make_manipulation_instance(task: Task, scene: Scene, *, seed: int, index: int, level: float = 0.0) -> dict:
    """A table-top episode: the arm at its mount, every listed object at its scene pose plus uniform x/y noise."""
    spec = task.doc["instances"]
    rng = random.Random(f"{task.name}:{scene.name}:{seed}:{index}")
    spawn_name = spec.get("spawn", next(iter(scene.doc["spawns"])))
    start = dict(scene.doc["spawns"][spawn_name])
    noise = float(spec.get("object_noise_m", 0.0))
    by_name = {o["name"]: o for o in scene.objects}
    objects = []
    for name in spec.get("objects") or list(by_name):
        o = by_name[name]
        x, y, z = (float(v) for v in o["pose"]["xyz"])
        objects.append({"name": name, "xyz": [round(x + rng.uniform(-noise, noise), 4), round(y + rng.uniform(-noise, noise), 4), z],
                        "quat_wxyz": [float(v) for v in o["pose"].get("quat_wxyz", [1, 0, 0, 0])]})
    # robustness randomisation (randomisation.py): yaw of the objects here; lights and cameras in the simulator
    rnd = sample(task.doc, seed=seed, index=index, level=level, objects=[o["name"] for o in objects])
    if rnd:
        for o in objects:
            o["quat_wxyz"] = [round(v, 6) for v in yaw_quat_wxyz(o["quat_wxyz"], rnd["object_yaw"].get(o["name"], 0.0))]
    return {
        **({"randomisation": rnd} if rnd else {}),
        "index": index,
        "seed": seed,
        "task": task.name,
        "scene": scene.name,
        "kind": "manipulation",
        "start": start,
        "objects": objects,
        "waypoints": [],
        "instruction": task.doc["instruction"],
        "timeout_s": float(task.doc["timeout_s"]),
        "settle_s": float(spec.get("settle_s", 0.5)),
        "success_spec": dict(task.doc["success"]),
        "interactive": bool(task.doc.get("interactive", False)),
        "idle_timeout_s": float(task.doc.get("idle_timeout_s", 0) or 0),
    }


def make_instances(task: Task, scene: Scene, *, seed: int, count: int, level: float = 0.0) -> list[dict]:
    return [make_instance(task, scene, seed=seed, index=i, level=level) for i in range(count)]
