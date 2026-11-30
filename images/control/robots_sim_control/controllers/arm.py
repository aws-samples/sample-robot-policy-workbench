"""What an arm controller gets: the robot's joint states and cameras, a joint-trajectory publisher, the simulator
clock, and the robot's joint-unit calibration. Contract interfaces only (robot package + plane-1 topics).

    io = ArmIO.from_env()                    # ROBOT / PACKAGES_DIR from the control container's environment
    io.wait_ready()                          # joint states + every camera received
    q = io.joint_positions()                 # radians, in robot.yaml base.joints order
    rgb = io.image("front")                  # HxWx3 uint8 RGB, and its sim-time stamp: io.image_stamp("front")
    io.send_trajectory(points, step_s)       # list of joint-position vectors (radians), one per physics step
    io.wait_sim(seconds)                     # simulated time
"""
from __future__ import annotations

import os
import signal
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from robots_sim_contracts.packages import load_robot

from .base import USE_SIM_TIME

from ..units import MotorUnits  # noqa: F401 - the policy runner and tests import it from here
from .base import log


class ArmIO:
    def __init__(self, robot) -> None:
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CompressedImage, JointState
        from trajectory_msgs.msg import JointTrajectory

        self.robot = robot
        self.ns = robot.ns
        self.joints: list[str] = list(robot.doc["base"]["joints"])
        self.units = MotorUnits(self.joints, robot.doc["base"].get("motor_units") or {})
        self.cameras = [c["name"] for c in robot.doc["sensors"].get("cameras", [])]
        rclpy.init()
        self.node = rclpy.create_node("robots_sim_arm_controller")
        self._lock = threading.Lock()
        self._q: np.ndarray | None = None
        self._q_stamp = -1.0
        self._jpeg: dict[str, tuple[float, bytes]] = {}
        self._sim_t = -1.0
        self.JointTrajectory = JointTrajectory
        sensor_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.node.create_subscription(JointState, f"/{self.ns}/joint_states", self._on_joints, 10)
        self.node.create_subscription(Clock, "/clock", self._on_clock, 10)
        for cam in self.cameras:
            self.node.create_subscription(CompressedImage, f"/{self.ns}/camera/{cam}/image_raw/compressed",
                                          lambda m, cam=cam: self._on_image(cam, m), sensor_qos)
        self.pub = self.node.create_publisher(JointTrajectory, f"/{self.ns}/joint_trajectory", 10)
        self._stop = threading.Event()
        signal.signal(signal.SIGINT, lambda *_: self._stop.set())
        signal.signal(signal.SIGTERM, lambda *_: self._stop.set())
        self._spin = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin.start()

    @classmethod
    def from_env(cls) -> "ArmIO":
        return cls(load_robot(os.environ["ROBOT"], Path(os.environ.get("PACKAGES_DIR", "/packages"))))

    # -- ROS callbacks (executor thread) ----------------------------------------------------------------------
    def _spin_loop(self) -> None:
        while rclpy.ok() and not self._stop.is_set():
            rclpy.spin_once(self.node, timeout_sec=0.05)

    @staticmethod
    def _t(stamp) -> float:
        return stamp.sec + stamp.nanosec * 1e-9

    def _on_joints(self, m) -> None:
        idx = {n: i for i, n in enumerate(m.name)}
        if not all(j in idx for j in self.joints):
            return
        with self._lock:
            self._q = np.array([m.position[idx[j]] for j in self.joints], dtype=np.float64)
            self._q_stamp = self._t(m.header.stamp)

    def _on_clock(self, m) -> None:
        self._sim_t = self._t(m.clock)

    def _on_image(self, cam: str, m) -> None:
        with self._lock:
            self._jpeg[cam] = (self._t(m.header.stamp), bytes(m.data))

    # -- API --------------------------------------------------------------------------------------------------
    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    @property
    def stop_event(self) -> threading.Event:
        """Set when the runner stops the episode (SIGINT / SIGTERM): what ``Robot.run(stop_event=)`` waits on."""
        return self._stop

    @property
    def sim_time(self) -> float:
        """The robot's clock: the simulator's /clock, or wall time on a real robot (USE_SIM_TIME=0)."""
        return self._sim_t if USE_SIM_TIME else time.time()

    def wait_ready(self, timeout: float = 120.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout and not self.stopped:
            with self._lock:
                ok = self._q is not None and all(c in self._jpeg for c in self.cameras) and self.sim_time >= 0
            if ok:
                return True
            time.sleep(0.05)
        return False

    def joint_positions(self) -> np.ndarray:
        with self._lock:
            return None if self._q is None else self._q.copy()

    def image_stamp(self, cam: str) -> float:
        with self._lock:
            return self._jpeg.get(cam, (-1.0, b""))[0]

    def image(self, cam: str) -> np.ndarray:
        """Latest frame as an HxWx3 uint8 RGB array."""
        import cv2

        with self._lock:
            data = self._jpeg[cam][1]
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def wait_images_after(self, t_sim: float, timeout: float = 30.0) -> bool:
        """Block until every camera has a frame rendered at or after simulated time ``t_sim``."""
        t0 = time.time()
        while time.time() - t0 < timeout and not self.stopped:
            if all(self.image_stamp(c) >= t_sim - 1e-6 for c in self.cameras):
                return True
            time.sleep(0.005)
        return False

    def wait_frames(self, t_sim: float, cameras=None, timeout: float = 30.0, grace: float = 3.0) -> list[str] | None:
        """Wait for a frame at or after ``t_sim`` from every camera. A camera with no new frame after ``grace``
        seconds (wall) while another camera has one is stale (the renderer drops frames of a camera inside
        geometry, e.g. a wrist camera pressed into the table): its latest frame is used and its name returned.
        ``None`` when no camera has a new frame within ``timeout``."""
        cams = list(cameras or self.cameras)
        t0 = time.time()
        while time.time() - t0 < timeout and not self.stopped:
            fresh = [c for c in cams if self.image_stamp(c) >= t_sim - 1e-6]
            if len(fresh) == len(cams):
                return []
            if fresh and time.time() - t0 >= grace:
                return [c for c in cams if c not in fresh]
            time.sleep(0.005)
        return None

    def stamps(self, cameras=None) -> dict[str, float]:
        return {c: round(self.image_stamp(c), 3) for c in (cameras or self.cameras)}

    def send_trajectory(self, points, step_s: float) -> float:
        """Publish joint-position targets (radians), one per physics step. Returns the simulated time at which
        the last point will have been applied (approximately: the simulator starts on the next physics step)."""
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectoryPoint

        msg = self.JointTrajectory()
        msg.joint_names = list(self.joints)
        for i, q in enumerate(points):
            p = JointTrajectoryPoint()
            p.positions = [float(v) for v in q]
            t = (i + 1) * step_s
            p.time_from_start = Duration(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)) % 1_000_000_000)
            msg.points.append(p)
        t_now = self.sim_time
        self.pub.publish(msg)
        return t_now + len(msg.points) * step_s

    def wait_sim_until(self, t_sim: float, timeout: float = 120.0) -> bool:
        t0 = time.time()
        while self.sim_time < t_sim and time.time() - t0 < timeout and not self.stopped:
            time.sleep(0.002)
        return self.sim_time >= t_sim

    def close(self) -> None:
        self._stop.set()
        try:
            self.node.destroy_node()
            rclpy.try_shutdown()
        except Exception:  # noqa: BLE001
            pass
