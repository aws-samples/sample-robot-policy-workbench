"""Plane 3: the ground-truth observer. Samples the true robot state (and, in a manipulation scene, the tracked
objects' positions) and writes it to a file only the sim and the
runner can see (``TRACE_DIR``, a volume the control container does not mount). Never published on any ROS graph.

Episode segmentation: the runner writes ``TRACE_DIR/episode.json`` ({"episode": id | null}); the observer tags
every sample with the current episode and emits episode_start / episode_end markers on change.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from robots_sim_contracts.geometry import clearance, footprint_points, quat_wxyz_to_rpy
from robots_sim_contracts.terrain import Terrain


class Observer:
    def __init__(self, trace_dir: Path, robot, scene) -> None:
        self.dir = Path(trace_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "events.jsonl"
        self.marker = self.dir / "episode.json"
        self.f = open(self.path, "a", buffering=1)
        self.outline = footprint_points(robot.doc["footprint"]) if robot.doc.get("footprint") else []
        self.obstacles = scene.doc.get("obstacles") or []
        self.safety = robot.doc["safety"]
        self.terrain = Terrain.from_doc(scene.doc)      # fall height above the ground under the robot
        self.episode: str | None = None
        self.randomisation: dict | None = None
        self._marker_mtime = 0.0
        self._in_contact = False
        self._fallen = False
        self._prev_xy = None

    def _emit(self, ev: dict) -> None:
        ev["wall"] = round(time.time(), 3)
        self.f.write(json.dumps(ev, separators=(",", ":")) + "\n")

    def _poll_marker(self, t: float) -> None:
        try:
            m = os.stat(self.marker).st_mtime
        except FileNotFoundError:
            return
        if m == self._marker_mtime:
            return
        self._marker_mtime = m
        try:
            doc = json.loads(self.marker.read_text())
        except (ValueError, OSError):
            return
        ep = doc.get("episode")
        self.randomisation = doc.get("randomisation") if ep else None   # the episode's lights and cameras
        if ep == self.episode:
            return
        if self.episode is not None:
            self._emit({"type": "episode_end", "episode": self.episode, "t": round(t, 4)})
        self.episode = ep
        self._in_contact = self._fallen = False
        if ep is not None:
            self._emit({"type": "episode_start", "episode": ep, "t": round(t, 4)})

    def sample(self, t: float, pos, quat_wxyz, lin_world) -> None:
        self._poll_marker(t)
        if self.episode is None:
            return
        x, y, z = (float(v) for v in pos)
        roll, pitch, yaw = quat_wxyz_to_rpy(*(float(q) for q in quat_wxyz))
        clear, ob = clearance(x, y, yaw, self.outline, self.obstacles)
        self._emit({"type": "pose", "episode": self.episode, "t": round(t, 4), "x": round(x, 4), "y": round(y, 4),
                    "z": round(z, 4), "yaw": round(yaw, 4), "roll": round(roll, 4), "pitch": round(pitch, 4),
                    "v": round(math.hypot(float(lin_world[0]), float(lin_world[1])), 3), "clearance": round(clear, 3)})
        # contact = footprint within 2 cm of an obstacle (PhysX keeps bodies from interpenetrating)
        if clear < 0.02 and not self._in_contact:
            self._in_contact = True
            self._emit({"type": "incident", "episode": self.episode, "t": round(t, 4), "kind": "collision",
                        "obstacle": ob, "x": round(x, 3), "y": round(y, 3)})
        elif clear > 0.10:
            self._in_contact = False
        fall_h = self.safety.get("fall_height")
        tilted = max(abs(roll), abs(pitch)) > float(self.safety["max_tilt_rad"])
        ground = self.terrain.height_at(x, y) if self.terrain else 0.0
        fallen = fall_h is not None and z - ground < float(fall_h)
        if (tilted or fallen) and not self._fallen:
            self._fallen = True
            self._emit({"type": "incident", "episode": self.episode, "t": round(t, 4),
                        "kind": "fall" if fallen else "tipped", "z": round(z, 3), "ground_z": round(ground, 3), "roll": round(roll, 3), "pitch": round(pitch, 3)})

    def sample_objects(self, t: float, objects: dict[str, list[float]], joints_deg: dict[str, float]) -> None:
        """Manipulation scenes: true object positions and the arm's joint angles (degrees)."""
        self._poll_marker(t)
        if self.episode is None:
            return
        self._emit({"type": "objects", "episode": self.episode, "t": round(t, 4),
                    "objects": {n: [round(v, 4) for v in p] for n, p in objects.items()},
                    "joints_deg": {n: round(v, 2) for n, v in joints_deg.items()}})

    def close(self, t: float) -> None:
        if self.episode is not None:
            self._emit({"type": "episode_end", "episode": self.episode, "t": round(t, 4), "reason": "sim_shutdown"})
        self.f.close()
