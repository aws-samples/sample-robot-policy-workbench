"""The trained model as a strands-robots Policy: the dataset's motor units in and out (the robot package's motor_units),
radians to and from the loop."""
import json
from pathlib import Path

import numpy as np
from strands_robots import Policy


class BcState(Policy):
    units = "rad"

    def __init__(self, w: np.ndarray, hz: float, motor_units: dict, joints: list[str]):
        self.w, self.hz, self.t0 = w, hz, None
        deg = np.array([motor_units[j]["joint_deg"] for j in joints], dtype=float)
        mot = np.array([motor_units[j]["motor"] for j in joints], dtype=float)
        self.rad = np.radians(deg)
        self.mot = mot

    def to_motor(self, q):
        lo, hi = self.rad[:, 0], self.rad[:, 1]
        return self.mot[:, 0] + (np.asarray(q) - lo) / (hi - lo) * (self.mot[:, 1] - self.mot[:, 0])

    def to_rad(self, m):
        lo, hi = self.mot[:, 0], self.mot[:, 1]
        return self.rad[:, 0] + (np.asarray(m) - lo) / (hi - lo) * (self.rad[:, 1] - self.rad[:, 0])

    def act(self, obs, *, instruction=None):
        if self.t0 is None:
            self.t0 = obs.t
        t = obs.t - self.t0
        x = np.hstack([self.to_motor(obs.joints.positions), [t, t * t, 1.0]])
        return self.to_rad(x @ self.w)


def make_policy(robot, params, instruction):
    d = Path(params["model_dir"])
    meta = json.loads((d / "bc.json").read_text())
    base = robot["doc"]["base"]
    return BcState(np.load(d / "weights.npz")["w"], float(meta["fps"]), base["motor_units"], list(base["joints"]))
