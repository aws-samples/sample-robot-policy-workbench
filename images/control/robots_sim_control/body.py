"""The robot as strands-robots sees it: a ``Body`` (the library's driver protocol) over the robot's contract topics.

``ContractBody`` reads joint states and camera frames into the library's types (radians, RGB arrays) and writes an
``Action`` as joint trajectory points, one per physics step, held for the control period. ``SimClock`` is the
library's ``Clock`` on the simulator's ``/clock``: a run paces in simulated time, as the robot does. Together they let
``strands_robots.Robot.run`` drive a simulation, or a real arm with the same contract, with one loop:

    robot = Robot(description_path, driver=ContractBody(io, period_s), clock=SimClock(io))
    robot.run(policy, instruction=..., hz=1 / period_s, stop_event=io.stop_event)

``io`` is an ``ArmIO`` (any object with the same few members: ``joints``, ``cameras``, ``units``,
``joint_positions()``, ``image(camera)``, ``sim_time``, ``stopped``, ``send_trajectory(points, step_s)``,
``wait_sim_until(t)``, ``stop_event``). Nothing here imports ROS, so it is tested without it.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from strands_robots.types import JointState, Pose

WAIT_WALL_S = 120.0


class SimClock:
    """The simulator's clock: ``now()`` is simulated seconds, ``sleep(s)`` returns once that much has passed (or the
    run is being stopped)."""

    def __init__(self, io: Any, wall_timeout_s: float = WAIT_WALL_S) -> None:
        self.io, self.wall_timeout_s = io, wall_timeout_s

    def now(self) -> float:
        return float(self.io.sim_time)

    def sleep(self, seconds: float) -> None:
        if seconds <= 0 or self.io.stopped:
            return
        self.io.wait_sim_until(self.io.sim_time + seconds, timeout=self.wall_timeout_s)

    def __repr__(self) -> str:
        return "SimClock(/clock)"


class ContractBody:
    """A strands-robots driver over the robot's contract topics."""

    supports_position_hold = True      # the simulator's drives hold the last trajectory point
    calibration = None
    resolution = None

    def __init__(self, io: Any, period_s: float, physics_dt: float) -> None:
        self.io = io
        self.names = tuple(io.joints)
        self.period_s, self.physics_dt = float(period_s), float(physics_dt)
        # the simulator plays one trajectory point per physics step and holds the last: a target held for one control
        # period is ``period / physics_dt`` identical points
        self.points = max(1, int(round(self.period_s / self.physics_dt)))
        self.last_write: np.ndarray | None = None
        self.writes = 0
        self.stale: set[str] = set()

    def read(self) -> JointState:
        q = self.io.joint_positions()
        if q is None:
            raise RuntimeError("no joint states from the robot yet")
        n = len(self.names)
        nan = np.full(n, math.nan)         # the contract carries positions only: velocities and efforts are not measured
        return JointState(self.names, np.asarray(q, dtype=float), nan, nan.copy())

    def write(self, targets: np.ndarray) -> None:
        t = np.asarray(targets, dtype=float).reshape(-1)
        self.last_write = t
        self.writes += 1
        self.io.send_trajectory(np.tile(t, (self.points, 1)), self.physics_dt)

    def pose(self) -> Pose | None:
        return None

    def images(self) -> Mapping[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for cam in self.io.cameras:
            try:
                out[cam] = self.io.image(cam)
            except KeyError:               # no frame of this camera yet
                continue
        return out

    def extras(self) -> Mapping[str, Any]:
        return {}

    def hold(self) -> None:
        q = self.io.joint_positions()
        if q is not None:
            self.write(np.asarray(q, dtype=float))

    def estop(self) -> None:
        self.hold()

    def calibrate(self, *, interactive: bool = True) -> Any:
        raise NotImplementedError("a simulated arm has no calibration to run")

    def close(self) -> None:
        pass

