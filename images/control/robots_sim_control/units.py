"""The real arm driver's joint units, as robot.yaml declares them (``base.motor_units``). No ROS: the MuJoCo engine and
the policy runner share it."""
from __future__ import annotations

import numpy as np


class MotorUnits:
    """The real arm driver's joint units (LeRobot calibration): motor = linear map of the joint range (degrees)
    onto the motor range. ``robot.yaml: base.motor_units``; joints without an entry stay in radians."""

    def __init__(self, joints: list[str], table: dict) -> None:
        self.joints = joints
        self.table = table or {}

    def to_motor(self, q_rad) -> np.ndarray:
        out = np.array(q_rad, dtype=np.float64).copy()
        for i, j in enumerate(self.joints):
            if j in self.table:
                (j0, j1), (m0, m1) = self.table[j]["joint_deg"], self.table[j]["motor"]
                out[..., i] = (np.degrees(out[..., i]) - j0) / (j1 - j0) * (m1 - m0) + m0
        return out

    def to_rad(self, m) -> np.ndarray:
        out = np.array(m, dtype=np.float64).copy()
        for i, j in enumerate(self.joints):
            if j in self.table:
                (j0, j1), (m0, m1) = self.table[j]["joint_deg"], self.table[j]["motor"]
                out[..., i] = np.radians((out[..., i] - m0) / (m1 - m0) * (j1 - j0) + j0)
        return out
