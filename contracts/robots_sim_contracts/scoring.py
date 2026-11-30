"""Ground-truth scoring of one episode from the observer's trace (plane 3). Never sees what the controller saw.

Trace events (JSON lines written by the sim observer; see ``events.py``):
  episode_start / episode_end            {"type", "episode", "t"}
  pose                                   {"type", "episode", "t", "x", "y", "z", "yaw", "roll", "pitch", "v"}
  incident                               {"type", "episode", "t", "kind": collision|fall|tipped, ...}
"""
from __future__ import annotations

import math
from typing import Iterable

from .geometry import wrap


def episode_events(events: Iterable[dict], episode: str) -> list[dict]:
    return [e for e in events if e.get("episode") == episode]


def visited_locations(poses: list[dict], locations: dict, tol: float) -> list[dict]:
    """Named locations the robot actually came within `tol` of, in order of first arrival (ground truth)."""
    first: dict[str, float] = {}
    for p in poses:
        for name, loc in locations.items():
            if name not in first and math.hypot(p["x"] - loc["x"], p["y"] - loc["y"]) <= tol:
                first[name] = p["t"]
    return [{"name": n, "t": t} for n, t in sorted(first.items(), key=lambda kv: kv[1])]


def score_episode(events: list[dict], instance: dict, *, claim: dict | None = None) -> dict:
    if instance.get("kind") == "manipulation":
        return score_manipulation(events, instance, claim=claim)
    spec = instance["success_spec"]
    tol = float(spec["waypoint_tolerance_m"])
    htol = spec.get("heading_tolerance_rad")
    ordered = bool(spec.get("ordered", True))
    waypoints = instance["waypoints"]
    poses = [e for e in events if e.get("type") == "pose"]
    incidents = [e for e in events if e.get("type") == "incident"]
    t_start = next((e["t"] for e in events if e.get("type") == "episode_start"), poses[0]["t"] if poses else 0.0)
    t_end = next((e["t"] for e in events if e.get("type") == "episode_end"), poses[-1]["t"] if poses else t_start)

    reached: list[dict | None] = [None] * len(waypoints)
    path = 0.0
    prev = None
    for p in poses:
        if prev is not None:
            path += math.hypot(p["x"] - prev["x"], p["y"] - prev["y"])
        prev = p
        pending = [i for i, r in enumerate(reached) if r is None]
        if not pending:
            continue
        for i in (pending[:1] if ordered else pending):
            w = waypoints[i]
            if math.hypot(p["x"] - w["x"], p["y"] - w["y"]) > tol:
                continue
            if htol is not None and abs(wrap(p["yaw"] - w["yaw"])) > float(htol):
                continue
            reached[i] = {"t": round(p["t"] - t_start, 2), "error_m": round(math.hypot(p["x"] - w["x"], p["y"] - w["y"]), 3)}

    collisions = [e for e in incidents if e.get("kind") == "collision"]
    falls = [e for e in incidents if e.get("kind") in ("fall", "tipped")]
    n_reached = sum(r is not None for r in reached)
    all_reached = n_reached == len(waypoints)
    duration = (max(r["t"] for r in reached if r) if all_reached and reached else round(t_end - t_start, 2))
    timed_out = (t_end - t_start) >= float(instance["timeout_s"]) - 0.5 and not all_reached
    failure = None
    if not poses:
        failure = "no ground-truth samples (observer produced no trace for this episode)"
    elif instance.get("interactive") and not falls and len(collisions) <= int(spec.get("max_collisions", 0)):
        failure = None    # a session has no goal: it passes when the robot stayed safe
    elif falls and not spec.get("allow_fall", False):
        failure = f"robot {falls[0]['kind']} at t={falls[0]['t'] - t_start:.1f}s"
    elif len(collisions) > int(spec.get("max_collisions", 0)):
        c = collisions[0]
        failure = f"collision with {c.get('obstacle')} at t={c['t'] - t_start:.1f}s"
    elif not all_reached:
        missing = [waypoints[i]["name"] for i, r in enumerate(reached) if r is None]
        failure = ("timed out" if timed_out else "stopped") + f" with waypoints not reached: {', '.join(missing)}"
    success = failure is None
    min_clear = min((p.get("clearance", math.inf) for p in poses), default=math.inf)
    claimed = (claim or {}).get("status")
    return {
        "mode": "session" if instance.get("interactive") else "task",
        "success": success,
        "failureReason": failure,
        "waypointsReached": n_reached,
        "waypointsTotal": len(waypoints),
        "waypoints": [{"name": w["name"], **(r or {"t": None})} for w, r in zip(waypoints, reached)],
        "durationS": duration,
        "episodeSimS": round(t_end - t_start, 2),
        "pathLengthM": round(path, 2),
        "meanSpeedMps": round(path / max(t_end - t_start, 1e-6), 3),
        "minClearanceM": None if math.isinf(min_clear) else round(min_clear, 3),
        "collisions": len(collisions),
        "falls": len(falls),
        "timedOut": timed_out,
        "controllerClaim": claimed,
        # did the controller's own claim agree with ground truth? (an agent that says "done" while it is not)
        # a session has no goal, so its claim ("stopped" on the idle timeout, "done" when the operator ends it) is not
        # a claim about an outcome and is not checked
        "claimConsistent": None if claimed is None or instance.get("interactive")
                           else ((claimed == "done") == success),
    }


# ----------------------------------------------------------------------------- manipulation
#
# Trace events of an arm robot (sim observer, plane 3):
#   objects   {"type", "episode", "t", "objects": {name: [x, y, z]}, "joints_deg": {joint: deg}}


def items_in_container(sample: dict, spec: dict, start: dict | None = None) -> list[str]:
    """Items that meet the task's goal in one ``objects`` sample.

    ``goal: place`` (default, LeIsaac's task_done test): within the container's x/y and z tolerance.
    ``goal: lift`` (design §5.11; the Isaac Lab lift task's success): at least ``lift_m`` above where the item started
    (``start``: the item's first sampled position in the episode)."""
    objs = sample["objects"]
    if spec.get("goal") == "lift":
        lift = float(spec.get("lift_m", 0.04))
        return [n for n in spec["items"] if n in objs and start and n in start and objs[n][2] - start[n][2] > lift]
    c = objs.get(spec["container"])
    if c is None:
        return []
    xy, z = float(spec.get("container_xy_m", 0.10)), float(spec.get("container_z_m", 0.07))
    return [n for n in spec["items"] if n in objs and abs(objs[n][0] - c[0]) < xy and abs(objs[n][1] - c[1]) < xy
            and abs(objs[n][2] - c[2]) < z]


def at_rest(sample: dict, rest_deg: dict, tol_deg: float) -> bool:
    joints = sample.get("joints_deg") or {}
    return bool(rest_deg) and all(j in joints and abs(joints[j] - float(v)) < tol_deg for j, v in rest_deg.items())


def item_start(samples: list[dict]) -> dict:
    """Each item's position in the episode's first ``objects`` sample (the reference of ``goal: lift``)."""
    return dict(samples[0]["objects"]) if samples else {}


def first_success(samples: list[dict], spec: dict, rest_deg: dict, tol_deg: float) -> dict | None:
    """The first sample at which the goal holds (``goal: lift``: and has held for ``hold_s`` simulated seconds)."""
    start = item_start(samples)
    hold = float(spec.get("hold_s", 0.0)) if spec.get("goal") == "lift" else 0.0
    since = None
    for s in samples:
        ok = len(items_in_container(s, spec, start)) == len(spec["items"]) and (not spec.get("require_rest_pose")
                                                                               or at_rest(s, rest_deg, tol_deg))
        if not ok:
            since = None
            continue
        since = s["t"] if since is None else since
        if s["t"] - since >= hold:
            return s
    return None


def score_manipulation(events: list[dict], instance: dict, *, claim: dict | None = None) -> dict:
    """Success = at some moment every item is in the container (and the arm at rest, if required). Also reports how
    many items ended in the container and the most that were ever in it at once (a per-item partial score)."""
    spec = instance["success_spec"]
    rest = instance.get("rest_pose_deg") or {}
    tol = float(instance.get("rest_tolerance_deg", 30.0))
    samples = [e for e in events if e.get("type") == "objects"]
    t_start = next((e["t"] for e in events if e.get("type") == "episode_start"), samples[0]["t"] if samples else 0.0)
    t_end = next((e["t"] for e in events if e.get("type") == "episode_end"), samples[-1]["t"] if samples else t_start)
    won = first_success(samples, spec, rest, tol)
    start = item_start(samples)
    final = items_in_container(samples[-1], spec, start) if samples else []
    peak = max((len(items_in_container(s, spec, start)) for s in samples), default=0)
    ever = sorted({n for s in samples for n in items_in_container(s, spec, start)})
    lift = spec.get("goal") == "lift"
    where = "lifted" if lift else f"in the {spec.get('container')}"
    n_items = len(spec["items"])
    timed_out = (t_end - t_start) >= float(instance["timeout_s"]) - 0.5 and won is None
    failure = None
    if not samples:
        failure = "no ground-truth samples (observer produced no trace for this episode)"
    elif won is None:
        if peak == n_items and not lift:
            failure = f"all {n_items} items reached the {spec['container']} but the arm never returned to its rest pose"
        elif peak == n_items:
            failure = f"lifted, but not held for {spec.get('hold_s', 0)} s"
        else:
            failure = (("timed out" if timed_out else "stopped") + f" with {len(final)}/{n_items} items {where} "
                       f"(at most {peak} at once)")
    success = failure is None
    claimed = (claim or {}).get("status")
    return {
        "mode": "manipulation",
        "success": success,
        "failureReason": failure,
        "itemsTotal": n_items,
        "itemsInContainer": len(final),
        "itemsPeak": peak,
        "itemsEverInContainer": ever,
        "items": [{"name": n, "inContainerAtEnd": n in final, "everInContainer": n in ever} for n in spec["items"]],
        "endedAtRest": bool(samples) and at_rest(samples[-1], rest, tol),
        "durationS": round((won["t"] if won else t_end) - t_start, 2),
        "episodeSimS": round(t_end - t_start, 2),
        "timedOut": timed_out,
        # the navigation fields keep their meaning for aggregate views (no waypoints in a manipulation task)
        "waypointsReached": 0,
        "waypointsTotal": 0,
        "waypoints": [],
        "collisions": 0,
        "falls": 0,
        "controllerClaim": claimed,
        # only a claim about the outcome is checked: a stack stopped by the runner (timeout, success) claims nothing
        "claimConsistent": None if claimed in (None, "stopped") else ((claimed == "done") == success),
    }
