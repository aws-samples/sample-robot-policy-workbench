"""Control-container supervisor: the robot's companion computer, as seen by the runner.

  * joins the robot's graph through the control side of the plane-1 bridge (design §3.8): a zenoh-bridge-ros2dds
    child process on this container's own DDS domain, connected to the robot side (BRIDGE_CONNECT), routing exactly
    the robot's contract; this container shares no DDS graph, volume or file with the simulation side
  * brings up robot_state_publisher + Nav2 for a mobile robot (a `ros2 launch` child process); an arm has no
    navigation stack: it is ready once its joint states arrive
  * serves an HTTP API for the runner (CONTROL_BIND:CONTROL_PORT, loopback by default; every request carries the
    run's CONTROL_TOKEN as a bearer token when one is set):
      GET  /healthz          Nav2 lifecycle active + localised (map->base_link) -> 200
      GET  /audit            runtime contract audit of the live ROS graph + static audit of the controller code
      POST /episode/start    {episode_id, instance, controller}: set the AMCL pose, start recorder + bag + controller
      GET  /episode/status   controller running? its claim (claim.json), exit code
      POST /episode/stop     stop controller (cancel goals, zero cmd_vel), finalise recordings
      POST /episode/upload   upload the stopped episode's recordings (runs/<RUN_ID>/<episode>/ in DATA_BUCKET)
                             -> their S3 keys (after the runner has closed the episode: never episode time)
  * records what the robot sees: camera -> MP4 per episode (+ a live JPEG, uploaded every 2 s during an episode),
    contract topics -> MCAP (an arm's cameras only with RECORD_DATASET=1, for the LeRobot export)
  * live view: keeps the KVS WebRTC publisher (live_view.py) on the run's slot channel while the run is up

The runner never reaches into this container's processes; this container never sees the simulator's ground truth.
"""
from __future__ import annotations

import hmac
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from robots_sim_contracts.audit import runtime_audit, static_audit
from robots_sim_contracts.bridge import BRIDGE_BIN, bridge_env, write_bridge_files
from robots_sim_contracts.dataset import bag_topics as dataset_bag_topics
from robots_sim_contracts.packages import PackageError, load_controller, load_robot, load_scene

from . import bringup, live_view

PACKAGES = Path(os.environ.get("PACKAGES_DIR", "/packages"))
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", "/tmp/robots-sim-control/artifacts"))   # this container's own disk
WORK = Path(os.environ.get("CONTROL_WORK_DIR", "/tmp/robots-sim-control"))
PORT = int(os.environ.get("CONTROL_PORT", "8082"))
BIND = os.environ.get("CONTROL_BIND", "127.0.0.1")
TOKEN = os.environ.get("CONTROL_TOKEN", "")
RUN_ID = os.environ.get("RUN_ID", "")
# a control task of its own (design §3.8): exit when its runner has not called for this long (the runner polls every
# few seconds while a run is up), so a control task never outlives its run by much even if nobody stops it
IDLE_EXIT_S = float(os.environ.get("CONTROL_IDLE_EXIT_S", "0"))
LAST_REQUEST = {"t": time.time(), "busy": 0}
_BUSY = threading.Lock()


class _InFlight:
    """An authorised request being served: the idle exit never fires during one (an upload can take minutes)."""

    def __enter__(self):
        with _BUSY:
            LAST_REQUEST["busy"] += 1
            LAST_REQUEST["t"] = time.time()

    def __exit__(self, *exc):
        with _BUSY:
            LAST_REQUEST["busy"] -= 1
            LAST_REQUEST["t"] = time.time()
        return False


def idle_for() -> float:
    with _BUSY:
        return 0.0 if LAST_REQUEST["busy"] else time.time() - LAST_REQUEST["t"]
LIVE_EVERY_S = 2.0
CONTENT_TYPES = {"video": "video/mp4", "mcap": "application/octet-stream", "controller_log": "text/plain", "nav2_log": "text/plain",
                 "transcript": "application/x-ndjson", "agent_trace": "application/json"}
HERE = Path(__file__).resolve().parent
PYTHON = os.environ.get("CONTROLLER_PYTHON", sys.executable)
# controller.yaml: runtime -> the Python environment it runs in (policy: strands-robots 0.6; vla: that plus PyTorch + LeRobot)
RUNTIMES = {"default": PYTHON, "policy": os.environ.get("POLICY_PYTHON", "/opt/policy/bin/python"),
            "vla": os.environ.get("VLA_PYTHON", "/opt/vla/bin/python")}
CONTROLLER_PKG = "robots_sim_control.controllers."      # the package the static audit covers


def controller_module(name: str) -> tuple[str, str]:
    """The Python module a control-stack package runs (``controller.yaml: entrypoint``) and the interpreter
    (``runtime``). Only modules inside the audited controllers package are accepted, so no control stack can run
    code the contract audit has not seen."""
    runtime = "default"
    try:
        doc = load_controller(name, PACKAGES).doc
        entry, runtime = str(doc["entrypoint"]), str(doc.get("runtime", "default"))
    except PackageError:
        entry = CONTROLLER_PKG + name                   # local development without a controller package
    if not entry.startswith(CONTROLLER_PKG) or not (HERE / "controllers" / f"{entry[len(CONTROLLER_PKG):]}.py").exists():
        raise RuntimeError(f"control stack {name!r}: entrypoint {entry!r} must be a module in "
                           f"images/control/robots_sim_control/controllers/")
    if name == "component":                             # the component's own runtime and kind (component.yaml)
        runtime = os.environ.get("COMPONENT_RUNTIME", "policy")
        if os.environ.get("COMPONENT_KIND") == "controller":
            entry = CONTROLLER_PKG + "component_controller"
    if runtime not in RUNTIMES or not Path(RUNTIMES[runtime]).exists():
        raise RuntimeError(f"control stack {name!r}: runtime {runtime!r} is not available in this image "
                           f"(known: {sorted(RUNTIMES)})")
    return entry, RUNTIMES[runtime]


def log(msg: str) -> None:
    print(f"[control {time.strftime('%H:%M:%S')}] {msg}", flush=True)


SECRETS = ("CONTROL_TOKEN", "BRIDGE_PASSWORD")


def child_env() -> dict[str, str]:
    """The environment of this container's children (Nav2, the control stack, recorders): without the run's
    secrets. A control stack (an LLM agent's tools included) has no business with the control API's token or the
    bridge's password."""
    return {k: v for k, v in os.environ.items() if k not in SECRETS}


class LiveViewProcess:
    """Keeps the KVS WebRTC publisher (live_view.py) running while the run is up, if the run has a slot channel.

    The publisher gets static credentials (kvsplugin reads nothing else); it is restarted with fresh ones before
    they expire, and after a crash (back-off). Its output is redacted (kvsplugin can log request headers).
    """

    REFRESH_BEFORE_S = 15 * 60
    BACKOFF_S = (5, 10, 30, 60)

    def __init__(self, robot, cam: dict | None) -> None:
        self.channel = os.environ.get("KVS_CHANNEL", "").strip()
        self.region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or ""
        self.cam, self.robot = cam, robot
        self.proc: subprocess.Popen | None = None
        self.expiration: float | None = None
        self.restarts, self.next_start, self.started_at, self.last_error = 0, 0.0, 0.0, None
        self.enabled = bool(self.channel and cam and Path(live_view.KVS_ROOT, "gst", "libgstkvsplugin.so").exists())
        if self.channel and not self.enabled:
            log(f"live view: KVS_CHANNEL={self.channel} but no camera or no kvsplugin in this image; live view off")

    def _start(self) -> None:
        creds = live_view.metadata_credentials()
        if creds is None:
            self.last_error = "no AWS credentials from the metadata endpoint"
            log(f"live view: {self.last_error}")
            self.next_start = time.time() + 60
            return
        self.expiration = creds.get("expiration")
        topic = f"/{self.robot.ns}/camera/{self.cam['name']}/image_raw/compressed"
        cmd = ["/usr/bin/python3", "-m", "robots_sim_control.live_view", "--channel", self.channel, "--topic", topic,
               "--fps", str(min(int(self.cam.get("rate_hz", 5)), 15)), "--region", self.region]
        self.proc = subprocess.Popen(cmd, env=live_view.publisher_env(creds), cwd=str(WORK), stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, start_new_session=True, text=True, errors="replace")
        self.started_at = time.time()
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        log(f"live view: publisher started on channel {self.channel} (pid {self.proc.pid})")

    def _pump(self, proc: subprocess.Popen) -> None:
        with open(WORK / "kvs.log", "a") as f:
            for line in proc.stdout:
                line = live_view.redact(line.rstrip())
                f.write(line + "\n")
                f.flush()
                if line.startswith("[kvs]") or " ERROR " in line:
                    print(line if line.startswith("[kvs]") else f"[kvs] {line[:400]}", flush=True)

    def _stop_proc(self) -> None:
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)

    def tick(self) -> None:
        """Called from the supervisor's main loop about once a second."""
        if not self.enabled:
            return
        now = time.time()
        if self.proc is not None and self.proc.poll() is not None:
            self.last_error = f"publisher exited with {self.proc.returncode}"
            if now - self.started_at > 300:
                self.restarts = 0                    # it had been running fine: start the back-off over
            delay = self.BACKOFF_S[min(self.restarts, len(self.BACKOFF_S) - 1)]
            log(f"live view: {self.last_error}; restarting in {delay}s")
            self.proc, self.restarts, self.next_start = None, self.restarts + 1, now + delay
        if self.proc is not None and self.expiration and self.expiration - now < self.REFRESH_BEFORE_S:
            log("live view: credentials expire soon; restarting the publisher with fresh ones")
            self._stop_proc()
            self.next_start = now
        if self.proc is None and now >= self.next_start:
            self._start()

    def status(self) -> dict:
        return {"channel": self.channel or None, "enabled": self.enabled,
                "running": self.proc is not None and self.proc.poll() is None, "restarts": self.restarts,
                "error": self.last_error}

    def stop(self) -> None:
        self._stop_proc()


class BridgeProcess:
    """The control side of the plane-1 bridge (robots_sim_contracts.bridge): a zenoh-bridge-ros2dds child on this
    container's DDS domain, connected to the robot side (BRIDGE_CONNECT). Restarted with back-off if it exits (the
    bridge itself keeps retrying a robot side that is not up yet, or restarts). Off without BRIDGE_CONNECT: the
    control stack then shares the robot's DDS graph directly (a robot's own companion computer)."""

    BACKOFF_S = (1, 2, 5, 10, 30)

    def __init__(self, robot) -> None:
        self.robot = robot
        self.connect = os.environ.get("BRIDGE_CONNECT", "").strip()
        self.enabled = bool(self.connect)
        self.proc: subprocess.Popen | None = None
        self.restarts, self.next_start, self.started_at, self.last_error = 0, 0.0, 0.0, None
        self.config: Path | None = None

    def _start(self) -> None:
        if self.config is None:
            env = {k: v for k, v in os.environ.items() if k != "BRIDGE_LISTEN"}      # this side only connects
            self.config = write_bridge_files(self.robot.contract, "control", env, WORK / "bridge")
        binary = os.environ.get("BRIDGE_BIN") or BRIDGE_BIN
        self.proc = subprocess.Popen([binary, "-c", str(self.config)], env=bridge_env(dict(os.environ)),
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                                     text=True, errors="replace")
        self.started_at = time.time()
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        log(f"bridge: control side started (pid {self.proc.pid}), connecting to {self.connect}")

    def _pump(self, proc: subprocess.Popen) -> None:
        with open(WORK / "bridge.log", "a") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                # the bridge's own lifecycle and problems; never its configuration dump (it holds the password)
                if "Zenoh Config" in line or "plugin Config" in line:
                    continue
                if " WARN " in line or " ERROR " in line or "bridge detected" in line or "bridge left" in line:
                    print(f"[bridge] {line.rstrip()[-300:]}", flush=True)

    def tick(self) -> None:
        if not self.enabled:
            return
        now = time.time()
        if self.proc is not None and self.proc.poll() is not None:
            self.last_error = f"bridge exited with {self.proc.returncode}"
            if now - self.started_at > 300:
                self.restarts = 0
            delay = self.BACKOFF_S[min(self.restarts, len(self.BACKOFF_S) - 1)]
            log(f"bridge: {self.last_error}; restarting in {delay}s")
            self.proc, self.restarts, self.next_start = None, self.restarts + 1, now + delay
        if self.proc is None and now >= self.next_start:
            self._start()

    def status(self) -> dict:
        return {"enabled": self.enabled, "connect": self.connect or None,
                "running": self.proc is not None and self.proc.poll() is None, "restarts": self.restarts,
                "error": self.last_error}

    def stop(self) -> None:
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)


class Uploader:
    """This container's own artefacts to S3 (DATA_BUCKET, under runs/<RUN_ID>/): episode recordings and the live
    frame. Without a bucket (docker compose, a standalone control stack) they stay on this container's disk."""

    def __init__(self) -> None:
        self.bucket = os.environ.get("DATA_BUCKET", "").strip()
        self.enabled = bool(self.bucket and RUN_ID)
        self._s3 = None

    @property
    def s3(self):
        if self._s3 is None:
            import boto3

            self._s3 = boto3.client("s3")
        return self._s3

    def key(self, *parts: str) -> str:
        return "/".join(["runs", RUN_ID, *parts])

    def upload(self, path: Path, key: str, content_type: str | None) -> str | None:
        if not self.enabled:
            return None
        self.s3.upload_file(str(path), self.bucket, key, ExtraArgs={"ContentType": content_type} if content_type else {})
        return key

    def put(self, data: bytes, key: str, content_type: str) -> str | None:
        if not self.enabled:
            return None
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        return key


class Supervisor:
    def __init__(self) -> None:
        self.robot = load_robot(os.environ["ROBOT"], PACKAGES)
        self.scene = load_scene(os.environ["SCENE"], PACKAGES)
        spawn = os.environ.get("SPAWN") or next(iter(self.scene.doc["spawns"]))
        self.initial = self.scene.doc["spawns"].get(spawn) or self.scene.location(spawn)
        self.is_arm = self.robot.is_arm
        WORK.mkdir(parents=True, exist_ok=True)       # also the live-view publisher's working directory
        self.bridge = BridgeProcess(self.robot)       # first: the robot's topics arrive while the rest comes up
        self.bridge.tick()
        self.files = {} if self.is_arm else bringup.write_launch_files(self.robot, self.scene, self.initial, WORK)
        self.lock = threading.Lock()
        self.episode: dict | None = None
        self.finished: dict | None = None             # the stopped episode whose recordings await upload
        self.nav_proc: subprocess.Popen | None = None
        self.error: str | None = None
        rclpy.init()
        from rclpy.parameter import Parameter

        self.node = rclpy.create_node("robots_sim_supervisor",
                                      parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, bringup.USE_SIM_TIME)])
        self._active_cache: dict[str, bool] = {}
        from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
        from lifecycle_msgs.srv import GetState
        from sensor_msgs.msg import CompressedImage, JointState

        self.Pose, self.Twist, self.GetState = PoseWithCovarianceStamped, Twist, GetState
        self.pub_init = self.node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.pub_cmd = self.node.create_publisher(Twist, "/cmd_vel", 10)
        self.amcl_pose = None
        amcl_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_amcl, amcl_qos)
        self.joint_msgs = 0
        self.node.create_subscription(JointState, f"/{self.robot.ns}/joint_states", self._on_joints, 10)
        cams = self.robot.doc["sensors"].get("cameras", [])
        self.cam = cams[0] if cams else None
        self.frames = 0
        self.ffmpeg: subprocess.Popen | None = None
        if self.cam:
            topic = f"/{self.robot.ns}/camera/{self.cam['name']}/image_raw/compressed"
            self.node.create_subscription(CompressedImage, topic, self._on_image,
                                          QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
        from tf2_ros import Buffer, TransformListener

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.node, spin_thread=False)
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()
        self.static = static_audit(HERE / "controllers")
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        self.live = LiveViewProcess(self.robot, self.cam)
        self.uploader = Uploader()
        self._frame: bytes | None = None             # the camera's latest frame (the live snapshot)
        self._frame_t = 0.0
        self._last_upload = 0.0
        self.live_at: str | None = None              # when the latest live snapshot was uploaded

    # ------------------------------------------------------------------ Nav2
    def start_nav(self) -> None:
        if self.is_arm:
            log(f"{self.robot.name} is an arm: no navigation stack")
            return
        cmd = ["ros2", "launch", str(HERE / "launch_stack.py"), f"robot_ns:={self.robot.ns}",
               f"params:={self.files['params']}", f"urdf:={self.files['urdf']}"]
        self.nav_log = open(ARTIFACTS / "nav2.log", "ab")
        self.nav_proc = subprocess.Popen(cmd, stdout=self.nav_log, stderr=subprocess.STDOUT, start_new_session=True,
                                         env=child_env())
        log(f"Nav2 launched for {self.robot.name} on {self.scene.name} (pid {self.nav_proc.pid})")

    def lifecycle_active(self, name: str) -> bool:
        cli = self.node.create_client(self.GetState, f"/{name}/get_state")
        try:
            if not cli.wait_for_service(timeout_sec=0.5):
                return False
            fut = cli.call_async(self.GetState.Request())
            t0 = time.time()
            while not fut.done() and time.time() - t0 < 2.0:
                time.sleep(0.02)
            return fut.done() and fut.result() is not None and fut.result().current_state.id == 3
        finally:
            self.node.destroy_client(cli)

    def _on_joints(self, _msg) -> None:
        self.joint_msgs += 1

    def health(self) -> dict:
        bridge = self.bridge.status()
        if self.is_arm:
            ready = self.joint_msgs > 0 and not self.error
            return {"ready": ready, "joint_states": self.joint_msgs, "error": self.error, "robot": self.robot.name,
                    "episode": (self.episode or {}).get("id"), "live_view": self.live.status(), "bridge": bridge}
        nav_alive = self.nav_proc is not None and self.nav_proc.poll() is None
        active = {}
        if nav_alive:
            for n in bringup.LOCALIZATION_NODES + bringup.NAVIGATION_NODES:
                if not self._active_cache.get(n):          # once active, a node stays active for the life of the stack
                    self._active_cache[n] = self.lifecycle_active(n)
                active[n] = self._active_cache[n]
        ready = nav_alive and all(active.values()) and self.amcl_pose is not None and not self.error
        return {"ready": ready, "nav2_running": nav_alive, "lifecycle_active": active, "localised": self.amcl_pose is not None,
                "error": self.error, "robot": self.robot.name, "episode": (self.episode or {}).get("id"),
                "live_view": self.live.status(), "bridge": bridge}

    def _on_amcl(self, msg) -> None:
        p = msg.pose.pose
        self.amcl_pose = (p.position.x, p.position.y, 2 * math.atan2(p.orientation.z, p.orientation.w))

    # ------------------------------------------------------------------ audit
    def audit(self) -> dict:
        topics = [n for n, _ in self.node.get_topic_names_and_types()]
        services = [n for n, _ in self.node.get_service_names_and_types()]
        rt = runtime_audit(self.robot, topics, services)
        return {"ok": rt["ok"] and self.static["ok"], "runtime": rt, "static": self.static, "topics": sorted(topics)}

    # ------------------------------------------------------------------ recording
    def _on_image(self, msg) -> None:
        data = bytes(msg.data)
        self._frame, self._frame_t = data, time.time()
        ff = self.ffmpeg
        if ff is not None and ff.poll() is None:
            try:
                ff.stdin.write(data)
                self.frames += 1
            except (BrokenPipeError, ValueError):
                pass

    def _start_video(self, ep_dir: Path) -> None:
        if not self.cam or os.environ.get("RECORD_VIDEO", "1") != "1" or not shutil.which("ffmpeg"):
            return
        fps = str(self.cam.get("rate_hz", 5))
        self.frames = 0
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", fps,
             "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             str(ep_dir / "camera.mp4")], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=open(ep_dir / "ffmpeg.log", "wb"),
            env=child_env())

    def _stop_video(self) -> None:
        ff, self.ffmpeg = self.ffmpeg, None
        if ff is None:
            return
        try:
            ff.stdin.close()
            ff.wait(timeout=60)
        except Exception:  # noqa: BLE001
            ff.kill()

    def _bag_topics(self) -> list[str]:
        t = [x["name"] for x in self.robot.provided_topics()] + [x["name"] for x in self.robot.consumed_topics()]
        if self.is_arm:      # two 30 Hz VGA cameras would make the bag ~0.5 GB per episode: the MP4 covers them
            keep = set(dataset_bag_topics(self.robot.doc)) if os.environ.get("RECORD_DATASET", "0") == "1" else set()
            return sorted(n for n in set(t) if "/camera/" not in n or n.endswith("/camera_info") or n in keep)
        return sorted(set(t + ["/tf_static", "/amcl_pose", "/plan", "/initialpose"]))

    # ------------------------------------------------------------------ episodes
    def set_initial_pose(self, pose: dict) -> bool:
        msg = self.Pose()
        msg.header.frame_id = "map"
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(pose["x"]), float(pose["y"])
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(pose["yaw"] / 2), math.cos(pose["yaw"] / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.04
        cov[35] = 0.02
        msg.pose.covariance = cov
        self.amcl_pose = None
        for _ in range(30):
            msg.header.stamp = self.node.get_clock().now().to_msg()
            self.pub_init.publish(msg)
            time.sleep(0.5)
            if self.amcl_pose and math.hypot(self.amcl_pose[0] - pose["x"], self.amcl_pose[1] - pose["y"]) < 0.5:
                return True
        return False

    def wait_tf_pose(self, pose: dict, tol: float = 0.35, timeout: float = 30.0) -> bool:
        """After a relocalisation the planner and controller use TF map->base_link, not /amcl_pose: wait until TF
        reflects the new pose (a stale map->odom puts the plan metres away from the robot)."""
        from rclpy.time import Time

        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                tr = self.tf_buffer.lookup_transform("map", "base_link", Time()).transform.translation
                if math.hypot(tr.x - pose["x"], tr.y - pose["y"]) < tol:
                    return True
            except Exception:  # noqa: BLE001 - not available yet
                pass
            time.sleep(0.2)
        return False

    def clear_costmaps(self) -> None:
        from nav2_msgs.srv import ClearEntireCostmap

        for name in ("/global_costmap/clear_entirely_global_costmap", "/local_costmap/clear_entirely_local_costmap"):
            cli = self.node.create_client(ClearEntireCostmap, name)
            if cli.wait_for_service(timeout_sec=2.0):
                cli.call_async(ClearEntireCostmap.Request())
            self.node.destroy_client(cli)

    def cancel_all_goals(self) -> None:
        from action_msgs.srv import CancelGoal

        for action in ("/navigate_to_pose", "/navigate_through_poses", "/follow_path", "/compute_path_to_pose"):
            cli = self.node.create_client(CancelGoal, f"{action}/_action/cancel_goal")
            if cli.wait_for_service(timeout_sec=1.0):
                cli.call_async(CancelGoal.Request())   # zero goal id + zero stamp = cancel every goal
            self.node.destroy_client(cli)

    def stop_motion(self) -> None:
        if self.is_arm:
            return           # the arm holds its last target; the runner resets it between episodes
        self.cancel_all_goals()
        for _ in range(10):
            self.pub_cmd.publish(self.Twist())
            time.sleep(0.05)

    def start_episode(self, req: dict) -> dict:
        with self.lock:
            if self.episode and self.episode["proc"].poll() is None:
                raise RuntimeError(f"episode {self.episode['id']} still running")
            ep_id, inst = req["episode_id"], req["instance"]
            controller = req.get("controller") or os.environ["CONTROLLER"]
            module, python = controller_module(controller)       # fail before anything is started
            ep_dir = ARTIFACTS / ep_id
            if ep_dir.exists():
                shutil.rmtree(ep_dir)
            ep_dir.mkdir(parents=True)
            (ep_dir / "instance.json").write_text(json.dumps({**inst, "episode_id": ep_id, "scene": self.scene.name}))
            self.stop_motion()
            if self.is_arm:
                localised = True     # a fixed-base arm needs no localisation
            elif inst.get("start") is None:
                # standalone (robots_sim_control.episodes): a real robot is where the last episode left it; keep
                # AMCL's current estimate instead of re-initialising it
                localised = self.amcl_pose is not None
                self.clear_costmaps()
            else:
                localised = self.set_initial_pose(inst["start"]) and self.wait_tf_pose(inst["start"])
                self.clear_costmaps()
                time.sleep(1.0)
            self._start_video(ep_dir)
            bag = None
            if shutil.which("ros2"):
                bag = subprocess.Popen(["ros2", "bag", "record", "-s", "mcap",
                                        *(["--use-sim-time"] if bringup.USE_SIM_TIME else []), "-o", str(ep_dir / "bag"),
                                        *self._bag_topics()], stdout=open(ep_dir / "bag.log", "wb"), stderr=subprocess.STDOUT,
                                       start_new_session=True, env=child_env())
            env = {**child_env(), "EPISODE_DIR": str(ep_dir), "ROBOT_NS": self.robot.ns, "CONTROLLER": controller}
            proc = subprocess.Popen([python, "-m", module], env=env,
                                    stdout=open(ep_dir / "controller.log", "wb"), stderr=subprocess.STDOUT,
                                    start_new_session=True, cwd=str(HERE.parent))
            nav_at = (ARTIFACTS / "nav2.log").stat().st_size if (ARTIFACTS / "nav2.log").exists() else 0
            self.episode = {"id": ep_id, "dir": ep_dir, "proc": proc, "bag": bag, "t0": time.time(), "controller": controller,
                            "nav_at": nav_at}
            log(f"episode {ep_id} started: controller={controller} localised={localised}")
            return {"started": True, "localised": localised}

    def status(self) -> dict:
        ep = self.episode
        if not ep:
            return {"episode": None}
        claim_f = ep["dir"] / "claim.json"
        claim = json.loads(claim_f.read_text()) if claim_f.exists() else None
        rc = ep["proc"].poll()
        return {"episode": ep["id"], "running": rc is None, "exit_code": rc, "claim": claim,
                "ready": (ep["dir"] / "ready.json").exists(), "live_at": self.live_at,
                "wall_s": round(time.time() - ep["t0"], 1), "frames": self.frames}

    def live_snapshot(self) -> None:
        """During an episode, the camera's latest frame to runs/<id>/live/front.jpg every LIVE_EVERY_S (the run
        page's still image; the runner stamps the run with live_at)."""
        if not self.episode or not self.uploader.enabled or self._frame is None:
            return
        if self._frame_t <= self._last_upload or time.time() - self._last_upload < LIVE_EVERY_S:
            return
        self._last_upload = time.time()
        if self.uploader.put(self._frame, self.uploader.key("live", "front.jpg"), "image/jpeg"):
            self.live_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def post_message(self, body: dict) -> dict:
        ep = self.episode
        if not ep:
            raise RuntimeError("no episode running")
        with open(ep["dir"] / "inbox.jsonl", "a") as f:
            f.write(json.dumps({"id": body.get("id"), "text": body.get("text", ""), "t": time.time()}) + "\n")
        return {"queued": True}

    def transcript(self, after: int) -> dict:
        ep = self.episode
        if not ep:
            return {"episode": None, "entries": []}
        f = ep["dir"] / "transcript.jsonl"
        entries = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
        return {"episode": ep["id"], "entries": [e for e in entries if e.get("seq", 0) > after]}

    def stop_episode(self) -> dict:
        with self.lock:
            ep = self.episode
            if not ep:
                return {"episode": None}
            # a dataset run's bag holds two VGA cameras: give rosbag2 time to flush and close the MCAP
            bag_grace = 60 if os.environ.get("RECORD_DATASET", "0") == "1" else 15
            for p, grace in ((ep["proc"], 10), (ep["bag"], bag_grace)):
                if p is not None and p.poll() is None:
                    os.killpg(p.pid, signal.SIGINT)
                    try:
                        p.wait(timeout=grace)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)
            self.stop_motion()
            self._stop_video()
            st = self.status()
            d = ep["dir"]
            # what Nav2 logged during this episode (planner and controller messages: why a robot stalls; design §12, R7-R8)
            nav = ARTIFACTS / "nav2.log"
            if nav.exists() and nav.stat().st_size > ep.get("nav_at", 0):
                with nav.open("rb") as f:
                    f.seek(ep.get("nav_at", 0))
                    (d / "nav2.log").write_bytes(f.read()[-2_000_000:])           # the last 2 MB at most
            files = {"video": d / "camera.mp4", "controller_log": d / "controller.log", "transcript": d / "transcript.jsonl",
                     "agent_trace": d / "agent_trace.json", "nav2_log": d / "nav2.log"}
            bag_dir = d / "bag"
            mcaps = sorted(bag_dir.glob("*.mcap")) if bag_dir.exists() else []
            if mcaps:
                files["mcap"] = mcaps[0]
            files = {k: v for k, v in files.items() if v.exists() and v.stat().st_size > 0}
            st["files"] = {k: str(v) for k, v in files.items()}
            # uploaded on POST /episode/upload, once the runner has closed the episode's ground-truth segment
            # (an upload must never count as episode time)
            self.finished = {"id": ep["id"], "dir": d, "files": files}
            log(f"episode {ep['id']} stopped: claim={st.get('claim')} rc={st.get('exit_code')} frames={self.frames} "
                f"recordings={sorted(files)}")
            self.episode = None
            return st

    def upload_episode(self, body: dict) -> dict:
        """The stopped episode's recordings to runs/<RUN_ID>/<episode>/ (this container uploads its own: the runner
        never reads its files) -> their S3 keys; deleted locally once all are in S3."""
        with self.lock:
            fin = self.finished
            if not fin or (body.get("episode_id") and body["episode_id"] != fin["id"]):
                return {"episode": None, "artifacts": {}}
            keys, failed = {}, {}
            for k, p in fin["files"].items():
                try:
                    key = self.uploader.upload(p, self.uploader.key(fin["id"], p.name), CONTENT_TYPES.get(k))
                    if key:
                        keys[k] = key
                except Exception as e:  # noqa: BLE001 - one failed upload must not lose the others (or the verdict)
                    failed[k] = repr(e)[:300]
            log(f"episode {fin['id']}: uploaded {sorted(keys)}" + (f"; failed {failed}" if failed else ""))
            if self.uploader.enabled and not failed:
                shutil.rmtree(fin["dir"], ignore_errors=True)     # a dataset run's bags would fill the disk
            self.finished = None
            return {"episode": fin["id"], "artifacts": keys, **({"upload_errors": failed} if failed else {}),
                    "uploads": "s3" if self.uploader.enabled else "off"}


def serve(sup: Supervisor) -> None:
    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorised(self) -> bool:
            """With a CONTROL_TOKEN (every simulation task has a per-run one) each request must carry it."""
            if not TOKEN:
                return True
            got = self.headers.get("Authorization", "")
            if hmac.compare_digest(got.encode(), f"Bearer {TOKEN}".encode()):
                return True
            self._send(401, {"error": "unauthorised"})
            return False

        def do_GET(self):  # noqa: N802
            if self._authorised():
                with _InFlight():
                    self._get()

        def do_POST(self):  # noqa: N802
            if self._authorised():
                with _InFlight():
                    self._post()

        def _get(self):
            try:
                if self.path == "/healthz":
                    h = sup.health()
                    return self._send(200 if h["ready"] else 503, h)
                if self.path == "/audit":
                    return self._send(200, sup.audit())
                if self.path == "/episode/status":
                    return self._send(200, sup.status())
                if self.path.startswith("/episode/transcript"):
                    after = int(self.path.partition("after=")[2] or 0)
                    return self._send(200, sup.transcript(after))
                self._send(404, {"error": "not found"})
            except Exception as e:  # noqa: BLE001
                self._send(500, {"error": repr(e), "trace": traceback.format_exc()[-600:]})

        def _post(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/episode/start":
                    return self._send(200, sup.start_episode(body))
                if self.path == "/episode/stop":
                    return self._send(200, sup.stop_episode())
                if self.path == "/episode/upload":
                    return self._send(200, sup.upload_episode(body))
                if self.path == "/episode/message":
                    return self._send(200, sup.post_message(body))
                self._send(404, {"error": "not found"})
            except Exception as e:  # noqa: BLE001
                self._send(500, {"error": repr(e), "trace": traceback.format_exc()[-600:]})

        def log_message(self, *a):
            pass

    ThreadingHTTPServer((BIND, PORT), H).serve_forever()


def main() -> int:
    if BIND not in ("127.0.0.1", "localhost", "::1") and not TOKEN:
        raise SystemExit(f"CONTROL_BIND={BIND}: a control API reachable from other hosts needs a CONTROL_TOKEN")
    sup = Supervisor()
    log(f"robot={sup.robot.name} scene={sup.scene.name} domain={os.environ.get('ROS_DOMAIN_ID', '0')} "
        f"bridge={sup.bridge.connect or 'off'} api={BIND}:{PORT} token={'on' if TOKEN else 'off'} "
        f"uploads={'s3://' + sup.uploader.bucket if sup.uploader.enabled else 'off'} static audit ok={sup.static['ok']}")
    sup.start_nav()
    threading.Thread(target=serve, args=(sup,), daemon=True).start()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    def snapshots() -> None:            # off the main loop: an S3 call must never delay the watchdogs
        while not stop.is_set():
            try:
                sup.live_snapshot()
            except Exception as exc:  # noqa: BLE001 - best effort
                log(f"live snapshot: {exc!r}")
            stop.wait(0.5)

    threading.Thread(target=snapshots, daemon=True).start()
    last = 0.0
    while not stop.is_set():
        try:
            sup.bridge.tick()
        except Exception as exc:  # noqa: BLE001
            log(f"bridge: {exc!r}")
        try:
            sup.live.tick()
        except Exception as exc:  # noqa: BLE001 - the live view must never take the control stack down
            log(f"live view: {exc!r}")
        if sup.nav_proc and sup.nav_proc.poll() is not None and not sup.error:
            sup.error = f"Nav2 launch exited with {sup.nav_proc.returncode}"
            log(sup.error)
        if IDLE_EXIT_S and idle_for() > IDLE_EXIT_S:
            log(f"no request from the runner for {IDLE_EXIT_S:.0f}s: its run is gone; exiting")
            break
        if time.time() - last > 30:
            h = sup.health()
            if sup.is_arm:
                log(f"health ready={h['ready']} joint_states={h['joint_states']} episode={h['episode']}")
            else:
                log(f"health ready={h['ready']} localised={h['localised']} inactive="
                    f"{[k for k, v in h['lifecycle_active'].items() if not v]} episode={h['episode']}")
            last = time.time()
        stop.wait(1.0)
    if sup.episode:
        sup.stop_episode()
    if sup.finished:                    # the task is stopping: keep what was recorded, if there is time
        try:
            sup.upload_episode({})
        except Exception as exc:  # noqa: BLE001
            log(f"upload on shutdown: {exc!r}")
    sup.live.stop()
    if sup.nav_proc and sup.nav_proc.poll() is None:
        os.killpg(sup.nav_proc.pid, signal.SIGINT)
        try:
            sup.nav_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(sup.nav_proc.pid, signal.SIGKILL)
    sup.bridge.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
