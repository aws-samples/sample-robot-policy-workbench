"""Deterministic baseline control stack: one Nav2 NavigateToPose goal per waypoint, in order, up to two retries each (costmaps cleared between attempts)."""
from __future__ import annotations

import time

from .base import Episode, Robot, log


def main() -> int:
    ep, robot = Episode(), Robot()
    t_start = time.time()
    reached = []
    try:
        for w in ep.waypoints:
            ok, why = False, ""
            for attempt in (1, 2, 3):
                remaining = max(5.0, ep.timeout_s - (time.time() - t_start))
                log(f"-> {w['name']} ({w['x']:.2f}, {w['y']:.2f}) attempt {attempt}")
                ok, why = robot.go_to(w["x"], w["y"], w["yaw"], remaining)
                if ok or robot.stopped:
                    break
                log(f"   {why}; clearing costmaps and retrying")
                robot.recover()
            if not ok:
                ep.claim("stopped" if robot.stopped else "failed", reason=f"{w['name']}: {why}", reached=reached)
                return 0
            reached.append(w["name"])
            log(f"   reached {w['name']}")
        ep.claim("done", reached=reached)
    finally:
        robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
