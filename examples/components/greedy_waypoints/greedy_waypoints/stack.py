"""Visit the episode's waypoints with Nav2. ``params.order``: ``given`` (the task's order) or ``nearest`` (nearest first:
shorter drives, but a task that scores the order fails it). A search over this parameter is the smallest autoresearch
example (examples/autoresearch/)."""
import json
import math
import os
import time

from robots_sim_control.controllers.base import Episode, Robot, log


def main() -> int:
    ep, robot = Episode(), Robot()
    t0, reached = time.time(), []
    left = list(ep.waypoints)
    x, y = 0.0, 0.0
    try:
        while left:
            w = left[0] if json.loads(os.environ.get("COMPONENT_PARAMS") or "{}").get("order", "given") == "given" else \
                min(left, key=lambda p: math.hypot(p["x"] - x, p["y"] - y))
            remaining = max(5.0, ep.timeout_s - (time.time() - t0))
            log(f"-> {w['name']} ({w['x']:.2f}, {w['y']:.2f})")
            ok, why = robot.go_to(w["x"], w["y"], w["yaw"], remaining)
            if not ok:
                ep.claim("stopped" if robot.stopped else "failed", reason=f"{w['name']}: {why}", reached=reached)
                return 0
            reached.append(w["name"])
            left.remove(w)
            x, y = w["x"], w["y"]
        ep.claim("done", reached=reached)
    finally:
        robot.close()
    return 0
