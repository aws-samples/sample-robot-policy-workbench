"""Tracked scene objects (manipulation scenes): ground-truth poses for the observer and plane-2 placement.

``scene.yaml: objects`` lists each rigid body (name, prim, pose, mass, role). Nothing here is ever published on
the robot's graph; the observer writes poses to the trace (plane 3) and plane 2 moves objects between episodes.
"""
from __future__ import annotations

import math

import numpy as np


class TrackedObjects:
    def __init__(self, scene) -> None:
        self.items = list(scene.objects)
        self.names = [o["name"] for o in self.items]
        self.by_name = {o["name"]: o for o in self.items}
        self.view = None
        self._pending: dict[str, tuple[list[float], list[float]]] = {}

    def on_play(self) -> None:  # pragma: no cover - needs Isaac Sim
        if not self.items:
            return
        from isaacsim.core.experimental.prims import RigidPrim

        self.view = RigidPrim([o["prim"] for o in self.items])

    def positions(self) -> dict[str, list[float]]:  # pragma: no cover
        if self.view is None:
            return {}
        pos, _ = self.view.get_world_poses()
        p = pos.numpy()
        return {n: [float(v) for v in p[i]] for i, n in enumerate(self.names)}

    def poses(self) -> dict[str, tuple[list[float], list[float]]]:  # pragma: no cover
        if self.view is None:
            return {}
        pos, quat = self.view.get_world_poses()
        p, q = pos.numpy(), quat.numpy()
        return {n: ([float(v) for v in p[i]], [float(v) for v in q[i]]) for i, n in enumerate(self.names)}

    def nearest(self, point) -> dict | None:  # pragma: no cover
        pos = self.positions()
        if not pos:
            return None
        name = min(pos, key=lambda n: math.dist(pos[n], point))
        return self.by_name[name]

    def request_place(self, name: str, xyz, quat_wxyz) -> None:
        """Queue a placement (applied by the main loop between frames, with zero velocity)."""
        if name not in self.by_name:
            raise KeyError(name)
        self._pending[name] = ([float(v) for v in xyz], [float(v) for v in quat_wxyz])

    def request_reset(self) -> None:
        for o in self.items:
            self.request_place(o["name"], o["pose"]["xyz"], o["pose"].get("quat_wxyz", [1, 0, 0, 0]))

    def apply_pending(self) -> int:  # pragma: no cover
        if not self._pending or self.view is None:
            return 0
        pending, self._pending = self._pending, {}
        idx = [self.names.index(n) for n in pending]
        pos = np.array([pending[n][0] for n in pending], dtype=np.float32)
        quat = np.array([pending[n][1] for n in pending], dtype=np.float32)
        self.view.set_world_poses(positions=pos, orientations=quat, indices=idx)
        zero = np.zeros((len(idx), 3), dtype=np.float32)
        self.view.set_velocities(linear_velocities=zero, angular_velocities=zero, indices=idx)
        return len(idx)
