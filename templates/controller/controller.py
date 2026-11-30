"""Control stack `__NAME__`. Created by scripts/new_package.py from templates/controller.

Runs once per episode as `python -m robots_sim_control.controllers.__NAME__` inside the control container, with
Nav2 already up and the robot localised at the episode's start pose. It must:
  1. read the episode (Episode(): instruction, waypoints, timeout_s),
  2. drive the robot through contract interfaces only (Robot(): Nav2 goals, pose, camera; or your own rclpy node
     on the topics in the robot's contract.yaml),
  3. publish exactly one claim (done | failed | stopped) and return,
  4. stop promptly on SIGINT/SIGTERM (robot.stopped turns True; the runner stops it at the episode timeout).

The claim is what the stack *believes*; the verdict comes from ground truth, which this process can never see. The
static contract audit (contracts/robots_sim_contracts/audit.py) rejects simulator imports, the simulator-control
service interfaces and any access to the ground-truth trace, anywhere in the file (comments included).
Guide: docs/extending.md#adding-a-control-stack
"""
from __future__ import annotations

import time

from .base import Episode, Robot, log


def main() -> int:
    ep, robot = Episode(), Robot()
    t_start = time.time()
    reached: list[str] = []
    try:
        log(f"instruction: {ep.instruction}")
        for w in ep.waypoints:                                  # {name, x, y, yaw} in the map frame
            remaining = max(5.0, ep.timeout_s - (time.time() - t_start))
            ok, why = robot.go_to(w["x"], w["y"], w["yaw"], remaining)
            if robot.stopped:
                ep.claim("stopped", reached=reached)
                return 0
            if not ok:
                ep.claim("failed", reason=f"{w['name']}: {why}", reached=reached)
                return 0
            reached.append(w["name"])
            log(f"reached {w['name']}")
        ep.claim("done", reached=reached)
    finally:
        robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
