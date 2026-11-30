"""What every controller gets: the episode's instance (instruction, named waypoints, start pose), a Nav2 client,
the localised pose, and a way to publish its claim. Only contract interfaces are used — nothing here can see
simulator ground truth (the static audit checks this package on every start).
"""
from __future__ import annotations

import json
import math
import os
import signal
import threading
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

EPISODE_DIR = Path(os.environ.get("EPISODE_DIR", "."))
# the simulator's /clock (default), or the robot's own wall-clock stamps on a real robot (USE_SIM_TIME=0)
USE_SIM_TIME = os.environ.get("USE_SIM_TIME", "1") == "1"


def log(msg: str) -> None:
    print(f"[controller {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Episode:
    def __init__(self, ready: bool = True) -> None:
        """ready=False: the stack calls ready() itself once it can act (e.g. after loading a model), and the runner
        starts the episode's clock only then, so start-up time is not counted against the task's timeout."""
        self.inst = json.loads((EPISODE_DIR / "instance.json").read_text())
        self.instruction: str = self.inst["instruction"]
        self.waypoints: list[dict] = self.inst["waypoints"]
        self.timeout_s: float = float(self.inst["timeout_s"])
        self._claimed = False
        if ready:
            self.ready()

    def ready(self) -> None:
        (EPISODE_DIR / "ready.json").write_text(json.dumps({"t": time.time()}))

    def claim(self, status: str, **extra) -> None:
        """status: done (the controller believes the task is complete) | failed | stopped."""
        if self._claimed:
            return
        self._claimed = True
        (EPISODE_DIR / "claim.json").write_text(json.dumps({"status": status, "t": time.time(), **extra}))
        log(f"claim: {status} {extra}")


class Robot:
    """Nav2 + localisation through ROS 2 only (on the robot's clock: sim time unless USE_SIM_TIME=0)."""

    def __init__(self) -> None:
        rclpy.init()
        self.nav = BasicNavigator(node_name="robots_sim_controller")
        self.nav.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, USE_SIM_TIME)])
        self.pose: tuple[float, float, float] | None = None
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.nav.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_pose, qos)
        self._stop = threading.Event()
        # one spinner at a time: an agent's tools run concurrently, and rclpy refuses a second spin of the same node
        self._spin_lock = threading.RLock()
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)

    def _on_signal(self, *_):
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def _on_pose(self, msg) -> None:
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, 2 * math.atan2(p.orientation.z, p.orientation.w))

    def _spin(self, timeout: float) -> None:
        with self._spin_lock:
            rclpy.spin_once(self.nav, timeout_sec=timeout)

    def spin_for(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end and not self.stopped:
            self._spin(0.05)

    def current_pose(self) -> tuple[float, float, float] | None:
        self.spin_for(0.2)
        return self.pose

    def go_to(self, x: float, y: float, yaw: float, timeout_s: float) -> tuple[bool, str]:
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp = self.nav.get_clock().now().to_msg()
        goal.pose.position.x, goal.pose.position.y = float(x), float(y)
        goal.pose.orientation.z, goal.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        with self._spin_lock:                 # BasicNavigator spins the node inside each of these calls
            if not self.nav.goToPose(goal):
                return False, "goal rejected by Nav2"
        t0 = time.time()
        while True:
            with self._spin_lock:
                if self.nav.isTaskComplete():
                    break
            time.sleep(0.05)
            if self.stopped or time.time() - t0 > timeout_s:
                with self._spin_lock:
                    self.nav.cancelTask()
                return False, "stopped" if self.stopped else "navigation timed out"
        with self._spin_lock:
            res = self.nav.getResult()
        if res == TaskResult.SUCCEEDED:
            return True, "arrived"
        return False, f"navigation {'canceled' if res == TaskResult.CANCELED else 'failed'}"

    def camera_jpeg(self, topic: str, timeout: float = 8.0) -> bytes | None:
        """Latest JPEG from a robot camera (sensor QoS: best effort, or nothing matches)."""
        from rclpy.qos import HistoryPolicy
        from sensor_msgs.msg import CompressedImage

        got: dict = {}
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        sub = self.nav.create_subscription(CompressedImage, topic, lambda m: got.setdefault("b", bytes(m.data)), qos)
        t0 = time.time()
        while "b" not in got and time.time() - t0 < timeout and not self.stopped:
            self._spin(0.1)
        self.nav.destroy_subscription(sub)
        return got.get("b")

    def drive(self, vx: float, wz: float, seconds: float, *, max_linear: float, max_angular: float) -> str:
        """Publish ``/cmd_vel`` at 10 Hz for ``seconds`` (at most 5), clamped to the base's limits, then stop."""
        from geometry_msgs.msg import Twist

        if not hasattr(self, "_cmd"):
            self._cmd = self.nav.create_publisher(Twist, "/cmd_vel", 10)
        vx = max(-max_linear, min(max_linear, float(vx)))
        wz = max(-max_angular, min(max_angular, float(wz)))
        seconds = max(0.0, min(5.0, float(seconds)))
        t = Twist()
        t.linear.x, t.angular.z = vx, wz
        end = time.time() + seconds
        while time.time() < end and not self.stopped:
            self._cmd.publish(t)
            self.spin_for(0.1)
        self.stop_motion()
        return f"drove vx={vx:.2f} m/s wz={wz:.2f} rad/s for {seconds:.1f} s"

    def stop_motion(self) -> None:
        from geometry_msgs.msg import Twist

        if not hasattr(self, "_cmd"):
            self._cmd = self.nav.create_publisher(Twist, "/cmd_vel", 10)
        for _ in range(3):
            self._cmd.publish(Twist())
            self.spin_for(0.05)

    def scan(self, topic: str, timeout: float = 5.0) -> dict | None:
        """The nearest return per sector (front, left, back, right) of the robot's 2D lidar, in metres."""
        from rclpy.qos import HistoryPolicy
        from sensor_msgs.msg import LaserScan

        got: dict = {}
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        sub = self.nav.create_subscription(LaserScan, topic, lambda m: got.setdefault("m", m), qos)
        t0 = time.time()
        while "m" not in got and time.time() - t0 < timeout and not self.stopped:
            self._spin(0.1)
        self.nav.destroy_subscription(sub)
        m = got.get("m")
        if m is None:
            return None
        sectors: dict[str, float] = {}
        for i, r in enumerate(m.ranges):
            if not (m.range_min <= r <= m.range_max):
                continue
            a = math.degrees(m.angle_min + i * m.angle_increment) % 360
            name = "front" if a < 45 or a >= 315 else "left" if a < 135 else "back" if a < 225 else "right"
            sectors[name] = min(sectors.get(name, float("inf")), r)
        return {k: round(v, 2) for k, v in sectors.items()}

    def recover(self) -> None:
        """Between attempts: clear both costmaps (stale marks) and give localisation a moment."""
        try:
            with self._spin_lock:
                self.nav.clearAllCostmaps()
        except Exception as e:  # noqa: BLE001
            log(f"clear costmaps failed: {e!r}")
        self.spin_for(2.0)

    def close(self) -> None:
        try:
            self.nav.cancelTask()
        except Exception:  # noqa: BLE001
            pass
        self.nav.destroy_node()
        rclpy.try_shutdown()


def params() -> dict:
    """The run's parameters for a component (``component.yaml: params`` with the run's values over them)."""
    import json

    return json.loads(os.environ.get("COMPONENT_PARAMS") or "{}")
