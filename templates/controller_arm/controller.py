"""__DISPLAY__: an arm control stack. Starts as a scripted example that moves every joint to its initial
position, waves the first joint and returns; replace the motion with your planner or policy.

Everything goes through the robot's contract (controllers/arm.py):
  io.joint_positions()             joint angles (rad), in robot.yaml base.joints order
  io.image(cam) / io.image_stamp   latest camera frame (HxWx3 uint8 RGB) and its simulated-time stamp
  io.send_trajectory(points, dt)   joint-position targets, one per physics step; returns when it will be done
  io.wait_sim_until(t)             wait for simulated time
  io.units.to_motor / to_rad       the real driver's joint units (robot.yaml base.motor_units)
"""
from __future__ import annotations

import numpy as np

from .arm import ArmIO
from .base import Episode, log


def main() -> int:
    ep, io = Episode(), ArmIO.from_env()
    try:
        if not io.wait_ready():
            ep.claim("failed", reason="no joint states or camera frames")
            return 0
        dt = float(io.robot.doc["sim"]["physics_dt"])
        q0 = io.joint_positions()
        home = np.array(io.robot.doc["base"]["init_joint_positions"], dtype=float)
        wave = home.copy()
        wave[0] += 0.5
        for target in (home, wave, home):           # 1 s linear moves
            q = io.joint_positions() if target is home else q0
            points = [q + (target - q) * (i + 1) / 60 for i in range(60)]
            done_at = io.send_trajectory(points, dt)
            if not io.wait_sim_until(done_at) or io.stopped:
                break
            q0 = target
        log(f"task: {ep.instruction!r}; final joints {np.round(io.joint_positions(), 3).tolist()}")
        ep.claim("done")
    finally:
        io.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
