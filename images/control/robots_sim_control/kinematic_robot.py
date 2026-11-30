"""A kinematic stand-in for a mobile robot's driver, on the scene's occupancy map: no simulator, no GPU.

What a real robot's driver would provide on plane 1, from the robot package's contract (design §3.3), so a control
stack can be exercised end to end anywhere ROS 2 runs (a laptop, CI, an edge device):

    /cmd_vel  -> unicycle kinematics clamped to base.max_linear / max_angular, a stale command (cmd_timeout_s) stops;
                 a move into an occupied map cell is refused (the robot stops at walls)
    /odom, /tf odom->base_link   exact wheel odometry, the odom frame at the start pose
    /scan     2D lidar ray-cast on the scene's map at the lidar's mount (rate, beams, range from the robot package)
    /<ns>/imu, /<ns>/joint_states (wheel joints), /<ns>/camera/<name>/image_raw/compressed + camera_info (a grey
                 frame: enough for recorders and live view, nothing to see)
    /<ns>/estop, /<ns>/estop_reset (std_srvs/Trigger)
    /clock    with --clock (simulation-style); without, stamps are wall time, as on a real robot (USE_SIM_TIME=0)

    python3 -m robots_sim_control.kinematic_robot --robot rover --scene warehouse_demo [--pose x,y,yaw |
        --task waypoint_nav --seed 7] [--clock] [--trace poses.jsonl] [--world mujoco] [--events events.jsonl]

--world mujoco moves the robot with MuJoCo instead (``mujoco_world.py``: the scene's obstacles as rigid boxes,
acceleration limits, contact, a ray-cast lidar on the same boxes): the GPU-free practice world. --events writes the
ground truth in the fleet observer's format (``pose`` at 10 Hz with the footprint's clearance, ``collision`` incidents
by the observer's rule), which ``robots_sim_control.episodes --events`` scores with the fleet's scorer.

The robot starts at --pose, else at the first episode's start pose of --task/--seed (what
robots_sim_control.episodes sends first), else at the scene's first spawn. It is the test double of the standalone
recipe (docs/standalone.md, scripts in infrastructure/scripts/standalone_check.*), not a simulator: without
--world mujoco, no dynamics, no slip, no drift, no collisions with anything but the map.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from robots_sim_contracts.geometry import clearance, footprint_points
from robots_sim_contracts.packages import load_robot, load_scene


class OccupancyMap:
    """The scene's ROS map (PGM + YAML): occupied cells are the walls, racks and pillars the simulator renders."""

    def __init__(self, scene) -> None:
        import yaml

        meta = yaml.safe_load((scene.dir / scene.doc["map"]).read_text())
        data = (scene.dir / meta["image"]).read_bytes()
        magic, dims, maxval, px = data.split(b"\n", 3)
        if magic.strip() != b"P5":
            raise ValueError("map: binary PGM (P5) expected")
        self.w, self.h = (int(v) for v in dims.split())
        grid = np.frombuffer(px[: self.w * self.h], dtype=np.uint8).reshape(self.h, self.w)
        self.occ = np.flipud(grid < 50)          # row 0 = lowest y, as the map's origin is its bottom-left corner
        self.res = float(meta["resolution"])
        self.ox, self.oy = (float(v) for v in meta["origin"][:2])

    def occupied(self, x, y):
        i = np.floor((np.asarray(x) - self.ox) / self.res).astype(int)
        j = np.floor((np.asarray(y) - self.oy) / self.res).astype(int)
        inside = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
        out = np.ones(np.shape(i), dtype=bool)                   # off the map counts as a wall
        out[inside] = self.occ[j[inside], i[inside]]
        return out

    def raycast(self, x: float, y: float, yaw: float, beams: int, rmin: float, rmax: float) -> np.ndarray:
        angles = yaw - math.pi + np.arange(beams) * (2 * math.pi / beams)
        d = np.arange(rmin, rmax, self.res / 2)
        px = x + np.cos(angles)[:, None] * d[None, :]
        py = y + np.sin(angles)[:, None] * d[None, :]
        hit = self.occupied(px, py)
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
        return np.where(first >= 0, d[np.maximum(first, 0)], np.inf)


class GroundTruth:
    """The fleet observer's pose and collision events (sim_app/observer.py, design §3.5), in wall time: ``pose`` every
    0.1 s with the footprint's clearance to the scene's obstacles, a ``collision`` incident when the clearance drops
    under 2 cm (again once it has been over 10 cm). Episodes are cut by the episode driver's start and end times."""

    def __init__(self, path: Path, robot_doc: dict, scene_doc: dict, period_s: float = 0.1) -> None:
        self.f = open(path, "a", buffering=1)
        self.outline = footprint_points(robot_doc["footprint"]) if robot_doc.get("footprint") else []
        self.obstacles = scene_doc.get("obstacles") or []
        self.period, self.next_t, self.in_contact = period_s, 0.0, False

    def _emit(self, ev: dict) -> None:
        self.f.write(json.dumps(ev, separators=(",", ":")) + "\n")

    def sample(self, t: float, x: float, y: float, yaw: float, v: float) -> None:
        if t < self.next_t:
            return
        self.next_t = t + self.period
        clear, ob = clearance(x, y, yaw, self.outline, self.obstacles)
        self._emit({"type": "pose", "t": round(t, 3), "x": round(x, 4), "y": round(y, 4), "z": 0.0, "yaw": round(yaw, 4),
                    "roll": 0.0, "pitch": 0.0, "v": round(abs(v), 3), "clearance": round(clear, 3)})
        if clear < 0.02 and not self.in_contact:
            self.in_contact = True
            self._emit({"type": "incident", "t": round(t, 3), "kind": "collision", "obstacle": ob,
                        "x": round(x, 3), "y": round(y, 3)})
        elif clear > 0.10:
            self.in_contact = False

    def close(self) -> None:
        self.f.close()


def start_pose(args, scene) -> tuple[float, float, float]:
    if args.pose:
        x, y, yaw = (float(v) for v in args.pose.split(","))
        return x, y, yaw
    if args.task:
        from robots_sim_contracts.instances import make_instances
        from robots_sim_contracts.packages import load_task

        s = make_instances(load_task(args.task, args.packages), scene, seed=args.seed, count=1)[0]["start"]
        return float(s["x"]), float(s["y"]), float(s["yaw"])
    s = next(iter(scene.doc["spawns"].values()))
    return float(s["x"]), float(s["y"]), float(s["yaw"])


def grey_jpeg(w: int, h: int) -> bytes | None:
    if not shutil.which("ffmpeg"):
        return None
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=gray:s={w}x{h}",
                        "-frames:v", "1", "-f", "mjpeg", "-"], capture_output=True, check=False)
    return r.stdout or None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--robot", default=os.environ.get("ROBOT", "rover"))
    ap.add_argument("--scene", default=os.environ.get("SCENE", "warehouse_demo"))
    ap.add_argument("--packages", type=Path, default=Path(os.environ.get("PACKAGES_DIR", "packages")))
    ap.add_argument("--pose", help="x,y,yaw in the map frame")
    ap.add_argument("--task", help="start where this task's first episode starts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clock", action="store_true", help="publish /clock (simulation-style); default: wall-clock stamps")
    ap.add_argument("--trace", type=Path, help="append the true pose (1 Hz) as JSON lines here")
    ap.add_argument("--world", choices=("kinematic", "mujoco"), default=os.environ.get("STANDIN_WORLD", "kinematic"),
                    help="kinematic: unicycle on the map; mujoco: rigid-body physics on the scene's obstacles")
    ap.add_argument("--events", type=Path, help="append the ground truth in the observer's format (pose 10 Hz, incidents)")
    a = ap.parse_args(argv)

    import rclpy
    from geometry_msgs.msg import TransformStamped, Twist
    from nav_msgs.msg import Odometry
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import CameraInfo, CompressedImage, Imu, JointState, LaserScan
    from std_srvs.srv import Trigger
    from tf2_msgs.msg import TFMessage

    robot, scene = load_robot(a.robot, a.packages), load_scene(a.scene, a.packages)
    base = robot.doc["base"]
    if base["type"] == "arm":
        raise SystemExit("kinematic_robot: mobile robots only (an arm has no /cmd_vel)")
    world = OccupancyMap(scene)
    ns = robot.ns
    sensors = robot.doc["sensors"]
    lidar, imu_cfg, cams = sensors.get("lidar"), sensors.get("imu"), sensors.get("cameras") or []
    x0, y0, yaw0 = start_pose(a, scene)
    physics_world = None
    if a.world == "mujoco":
        from .mujoco_world import MujocoWorld

        physics_world = MujocoWorld(scene.doc, robot.doc, x0, y0, yaw0)
    truth = GroundTruth(a.events, robot.doc, scene.doc) if a.events else None
    state = {"x": x0, "y": y0, "yaw": yaw0, "v": 0.0, "w": 0.0, "cmd": (0.0, 0.0), "cmd_t": 0.0, "estop": False,
             "wheels": 0.0, "blocked": 0}
    vmax, wmax = float(base.get("max_linear", 1.0)), float(base.get("max_angular", 1.5))
    cmd_timeout = float(base.get("cmd_timeout_s", 0.5))
    wheel_r = float(base.get("wheel_radius", 0.1))
    wheel_joints = list(base.get("left_joints") or []) + list(base.get("right_joints") or [])

    rclpy.init()
    node = rclpy.create_node(f"{ns}_kinematic_driver")
    sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
    pub_clock = node.create_publisher(Clock, "/clock", 10) if a.clock else None
    pub_odom, pub_tf = node.create_publisher(Odometry, "/odom", 10), node.create_publisher(TFMessage, "/tf", 100)
    pub_js = node.create_publisher(JointState, f"/{ns}/joint_states", 10)
    pub_imu = node.create_publisher(Imu, f"/{ns}/imu", sensor_qos) if imu_cfg else None
    pub_scan = node.create_publisher(LaserScan, lidar["topic"], 5) if lidar else None
    jpeg = {c["name"]: grey_jpeg(int(c["width"]), int(c["height"])) for c in cams}
    pub_img = {c["name"]: node.create_publisher(CompressedImage, f"/{ns}/camera/{c['name']}/image_raw/compressed",
                                                sensor_qos) for c in cams}
    pub_info = {c["name"]: node.create_publisher(CameraInfo, f"/{ns}/camera/{c['name']}/camera_info", sensor_qos)
                for c in cams}

    def on_cmd(m) -> None:
        state["cmd"], state["cmd_t"] = (float(m.linear.x), float(m.angular.z)), time.time()

    def trigger(engage: bool):
        def cb(_req, resp):
            state["estop"] = engage
            resp.success, resp.message = True, "e-stop engaged" if engage else "e-stop released"
            return resp
        return cb

    node.create_subscription(Twist, "/cmd_vel", on_cmd, 10)
    node.create_service(Trigger, f"/{ns}/estop", trigger(True))
    node.create_service(Trigger, f"/{ns}/estop_reset", trigger(False))

    def stamp(msg_stamp, t: float) -> None:
        msg_stamp.sec, msg_stamp.nanosec = int(t), int((t - int(t)) * 1e9)

    dt = 0.02
    last = {"t": time.time(), "trace": 0.0, "log": 0.0}
    trace = open(a.trace, "a") if a.trace else None

    def physics() -> None:
        now = time.time()
        step = min(now - last["t"], 0.1)
        last["t"] = now
        v, w = state["cmd"] if (now - state["cmd_t"] < cmd_timeout and not state["estop"]) else (0.0, 0.0)
        v, w = max(-vmax, min(vmax, v)), max(-wmax, min(wmax, w))
        if physics_world is not None:
            touching = physics_world.touching()
            physics_world.step(v, w, step)
            nx, ny, nyaw = physics_world.pose()
            v, w = physics_world.velocity()
            if physics_world.touching() and not touching:
                state["blocked"] += 1
            state.update(x=nx, y=ny, yaw=nyaw, v=v, w=w)
        else:
            yaw = state["yaw"] + w * step
            nx, ny = state["x"] + v * math.cos(yaw) * step, state["y"] + v * math.sin(yaw) * step
            if v and bool(world.occupied(nx, ny)):            # a wall: the robot stops (and says so)
                v, nx, ny = 0.0, state["x"], state["y"]
                state["blocked"] += 1
            state.update(x=nx, y=ny, yaw=math.atan2(math.sin(yaw), math.cos(yaw)), v=v, w=w)
        if truth is not None:
            truth.sample(now, state["x"], state["y"], state["yaw"], v)
        state["wheels"] += v / wheel_r * step
        if pub_clock is not None:
            c = Clock()
            stamp(c.clock, now)
            pub_clock.publish(c)
        # odometry: exact, in the odom frame = the start pose
        dx, dy = state["x"] - x0, state["y"] - y0
        ox, oy = dx * math.cos(-yaw0) - dy * math.sin(-yaw0), dx * math.sin(-yaw0) + dy * math.cos(-yaw0)
        oyaw = state["yaw"] - yaw0
        qz, qw = math.sin(oyaw / 2), math.cos(oyaw / 2)
        o = Odometry()
        stamp(o.header.stamp, now)
        o.header.frame_id, o.child_frame_id = "odom", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = ox, oy
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = qz, qw
        o.twist.twist.linear.x, o.twist.twist.angular.z = v, w
        pub_odom.publish(o)
        tf = TransformStamped()
        tf.header = o.header
        tf.child_frame_id = "base_link"
        tf.transform.translation.x, tf.transform.translation.y = ox, oy
        tf.transform.rotation.z, tf.transform.rotation.w = qz, qw
        pub_tf.publish(TFMessage(transforms=[tf]))
        js = JointState()
        stamp(js.header.stamp, now)
        js.name = wheel_joints
        js.position = [state["wheels"]] * len(wheel_joints)
        js.velocity = [v / wheel_r] * len(wheel_joints)
        pub_js.publish(js)
        if pub_imu is not None:
            m = Imu()
            stamp(m.header.stamp, now)
            m.header.frame_id = imu_cfg.get("frame", "imu_link")
            m.orientation.z, m.orientation.w = qz, qw
            m.angular_velocity.z = w
            m.linear_acceleration.z = 9.81
            pub_imu.publish(m)
        if trace is not None and now - last["trace"] >= 1.0:
            trace.write(json.dumps({"t": round(now, 3), "x": round(state["x"], 3), "y": round(state["y"], 3),
                                    "yaw": round(state["yaw"], 3), "blocked": state["blocked"]}) + "\n")
            trace.flush()
            last["trace"] = now
        if now - last["log"] >= 10.0:
            print(f"[kinematic {time.strftime('%H:%M:%S')}] pose ({state['x']:.2f}, {state['y']:.2f}, "
                  f"{state['yaw']:.2f}) v={v:.2f} w={w:.2f} blocked={state['blocked']}", flush=True)
            last["log"] = now

    def scan() -> None:
        mx, my, mz, _, _, myaw = (float(v) for v in lidar.get("mount", [0, 0, 0, 0, 0, 0]))
        c, s = math.cos(state["yaw"]), math.sin(state["yaw"])
        lx, ly = state["x"] + c * mx - s * my, state["y"] + s * mx + c * my
        rmin, rmax = float(lidar["range_min"]), float(lidar["range_max"])
        if physics_world is not None:
            ranges = physics_world.raycast(lx, ly, max(mz, 0.05), state["yaw"] + myaw, int(lidar["beams"]), rmin, rmax)
        else:
            ranges = world.raycast(lx, ly, state["yaw"] + myaw, int(lidar["beams"]), rmin, rmax)
        m = LaserScan()
        stamp(m.header.stamp, time.time())
        m.header.frame_id = lidar["frame"]
        n = int(lidar["beams"])
        m.angle_min, m.angle_increment = -math.pi, 2 * math.pi / n
        m.angle_max = m.angle_min + m.angle_increment * (n - 1)
        m.scan_time, m.range_min, m.range_max = 1.0 / float(lidar["rate_hz"]), rmin, rmax
        m.ranges = [float(r) for r in ranges]
        pub_scan.publish(m)

    def camera(cam: dict):
        def cb() -> None:
            data = jpeg.get(cam["name"])
            if not data:
                return
            now = time.time()
            img = CompressedImage()
            stamp(img.header.stamp, now)
            img.header.frame_id, img.format, img.data = cam["frame"], "jpeg", data
            pub_img[cam["name"]].publish(img)
            info = CameraInfo()
            info.header = img.header
            info.width, info.height = int(cam["width"]), int(cam["height"])
            f = info.width / 2 / math.tan(math.radians(float(cam.get("hfov_deg", 90))) / 2)
            info.k = [f, 0.0, info.width / 2, 0.0, f, info.height / 2, 0.0, 0.0, 1.0]
            pub_info[cam["name"]].publish(info)
        return cb

    node.create_timer(dt, physics)
    if lidar:
        node.create_timer(1.0 / float(lidar["rate_hz"]), scan)
    for cam in cams:
        node.create_timer(1.0 / float(cam.get("rate_hz", 5)), camera(cam))
    print(f"[kinematic] {robot.name} on {scene.name} ({a.world} world) at ({x0:.2f}, {y0:.2f}, {yaw0:.2f}); domain "
          f"{os.environ.get('ROS_DOMAIN_ID', '0')}; clock={'/clock' if a.clock else 'wall'}", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if trace is not None:
            trace.close()
        if truth is not None:
            truth.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
