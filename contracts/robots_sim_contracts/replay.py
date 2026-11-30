"""Replaying a dataset's episodes in robots-sim (design §5.11, §0.3).

A demonstration recorded in another simulator (the Isaac Lab expert) is replayed open loop: the runner puts the scene's
objects where the recorded episode started, and the ``replay`` control stack sends the recorded actions at the dataset's
rate. If the replay does not succeed in robots-sim, a policy trained on those demonstrations will not either: the check
costs one fleet run instead of a fine-tuning job.

The dataset carries ``meta/replay.json`` (written by the expert recorder, or backfilled by
``infrastructure/scripts/make_replay.py``)::

    {"fps": 30, "units": "motor", "joints": [...],
     "episodes": [{"index": 0, "start": {"objects": {"Cube": [x, y, z]}, "yaw": {"Cube": rad}}, "action": [[...], ...]}, ...]}

Positions are in the scene's world frame (Isaac Lab's env frame: the arm's seat is the scene's spawn in both); ``yaw``
(optional) turns an object about world z from its scene orientation (the task's randomisation, design §5.7).
"""
from __future__ import annotations

import copy
import re
from typing import Any

from .randomisation import yaw_quat_wxyz

DATASET_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


def replay_key(dataset_id: str) -> str:
    if not DATASET_ID.match(dataset_id or ""):
        raise ValueError(f"not a dataset id: {dataset_id!r}")
    return f"datasets/{dataset_id}/dataset/meta/replay.json"


def replay_doc(fps: float, joints: list[str], episodes: list[dict[str, Any]]) -> dict[str, Any]:
    out = []
    for i, ep in enumerate(episodes):
        start = ep.get("start") or {}
        objs = {str(k): [round(float(v), 4) for v in xyz] for k, xyz in (start.get("objects") or {}).items()}
        yaw = {str(k): round(float(v), 4) for k, v in (start.get("yaw") or {}).items() if v}
        out.append({"index": int(ep.get("index", i)), "start": {"objects": objs, **({"yaw": yaw} if yaw else {})},
                    "action": [[round(float(v), 3) for v in row] for row in ep["action"]]})
    return {"fps": float(fps), "units": "motor", "joints": list(joints), "episodes": out}


def apply_replay(instances: list[dict[str, Any]], doc: dict[str, Any]) -> list[dict[str, Any]]:
    """The run's instances with each one's objects where replay episode ``index % n`` started (position, and the yaw
    about world z when the recording randomised it), and that episode's index recorded (``replay_episode``), so the
    control stack plays the same episode."""
    eps = doc.get("episodes") or []
    if not eps:
        raise ValueError("replay.json has no episodes")
    out = []
    for inst in instances:
        inst = copy.deepcopy(inst)
        ep = eps[int(inst["index"]) % len(eps)]
        starts = (ep.get("start") or {}).get("objects") or {}
        yaws = (ep.get("start") or {}).get("yaw") or {}
        for o in inst.get("objects") or []:
            if o["name"] in starts:
                o["xyz"] = [float(v) for v in starts[o["name"]]]
            if o["name"] in yaws:
                # the recorded yaw replaces the run's own randomised yaw (if any): both are about the scene orientation
                own = float(((inst.get("randomisation") or {}).get("object_yaw") or {}).get(o["name"], 0.0))
                o["quat_wxyz"] = [round(v, 6) for v in yaw_quat_wxyz(o.get("quat_wxyz") or [1, 0, 0, 0],
                                                                     float(yaws[o["name"]]) - own)]
        inst["replay_episode"] = int(ep["index"])
        out.append(inst)
    return out


def episode_actions(doc: dict[str, Any], index: int) -> list[list[float]]:
    for ep in doc.get("episodes") or []:
        if int(ep["index"]) == int(index):
            return ep["action"]
    raise KeyError(f"replay episode {index} not in replay.json")
