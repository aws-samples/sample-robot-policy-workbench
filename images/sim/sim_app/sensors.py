"""Sensor models published on plane 1: wheel/leg odometry with drift, IMU, 2D lidar (PhysX ray casts), RGB camera.

Odometry is integrated from base_link pose increments with a per-episode scale bias plus noise, so it drifts like
encoders/leg odometry do; it is never the ground-truth pose. The lidar is a gravity-levelled 2D scanner (yaw-only ray directions), which
keeps a walking robot's body pitch from painting the floor into the scan.
"""
from __future__ import annotations

import math
import random

import numpy as np

from robots_sim_contracts.geometry import quat_wxyz_to_rpy, rpy_to_quat_wxyz

CAM_FROM_LINK_WXYZ = (0.5, 0.5, -0.5, -0.5)   # USD camera (-Z fwd, +Y up) looking along the link's +X with +Z up


class Odometry:
    """Wheel-encoder / leg odometry: a per-episode calibration error (scale bias) plus small per-sample noise, the
    way real odometry drifts. odometry.linear_noise / angular_noise are the 1-sigma of the bias; per-sample noise is
    a quarter of it."""

    def __init__(self, robot, start: dict, seed: int = 0) -> None:
        o = robot.doc["odometry"]
        self.sl, self.sa = float(o["linear_noise"]), float(o["angular_noise"])
        self.rng = random.Random(seed)
        self.bias_l = 1 + self.rng.gauss(0, self.sl)
        self.bias_a = 1 + self.rng.gauss(0, self.sa)
        # odom frame starts at the robot's start pose, like a robot that zeroes odometry at power-on
        self.x = self.y = self.yaw = 0.0
        self.vx = self.vy = self.wz = 0.0
        self._last_t: float | None = None

    def update(self, sim_t: float, pos: np.ndarray, gt_yaw: float, teleported: bool = False) -> None:
        """Integrate the increment of the base_link ORIGIN between frames (what encoders measure). PhysX body
        velocities are centre-of-mass velocities, which on an AMR whose base_link is the drive axle add a sideways
        component on every turn; increments of the link pose do not."""
        x, y = float(pos[0]), float(pos[1])
        if self._last_t is None or teleported:
            self._last_t, self._prev = sim_t, (x, y, gt_yaw)   # a teleport is not motion: re-anchor, odom continues
            return
        dt = sim_t - self._last_t
        if dt <= 0:
            return
        px, py, pyaw = self._prev
        c, s = math.cos(pyaw), math.sin(pyaw)
        dxb = c * (x - px) + s * (y - py)
        dyb = -s * (x - px) + c * (y - py)
        dyaw = math.atan2(math.sin(gt_yaw - pyaw), math.cos(gt_yaw - pyaw))
        kl = self.bias_l + self.rng.gauss(0, self.sl / 4)
        ka = self.bias_a + self.rng.gauss(0, self.sa / 4)
        dxb, dyb, dyaw = dxb * kl, dyb * kl, dyaw * ka
        mid = self.yaw + dyaw / 2
        self.x += math.cos(mid) * dxb - math.sin(mid) * dyb
        self.y += math.sin(mid) * dxb + math.cos(mid) * dyb
        self.yaw += dyaw
        self.vx, self.vy, self.wz = dxb / dt, dyb / dt, dyaw / dt
        self._last_t, self._prev = sim_t, (x, y, gt_yaw)


class Imu:
    def __init__(self, seed: int = 1) -> None:
        self.rng = random.Random(seed)
        self._prev_v: np.ndarray | None = None
        self._prev_t: float | None = None
        self.ang_body = np.zeros(3)
        self.acc_body = np.array([0.0, 0.0, 9.81])
        self.quat = (1.0, 0.0, 0.0, 0.0)

    def update(self, sim_t: float, quat_wxyz: np.ndarray, lin_world: np.ndarray, ang_world: np.ndarray, odom_yaw: float) -> None:
        w, x, y, z = (float(q) for q in quat_wxyz)
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        acc_world = np.array([0.0, 0.0, 9.81])
        if self._prev_v is not None and self._prev_t is not None and sim_t > self._prev_t:
            acc_world = acc_world + (lin_world - self._prev_v) / (sim_t - self._prev_t)
        self._prev_v, self._prev_t = lin_world.copy(), sim_t
        self.ang_body = R.T @ ang_world + np.array([self.rng.gauss(0, 0.005) for _ in range(3)])
        self.acc_body = R.T @ acc_world + np.array([self.rng.gauss(0, 0.05) for _ in range(3)])
        # orientation estimate: true roll/pitch (gravity-observable), heading from the robot's own odometry
        roll, pitch, _ = quat_wxyz_to_rpy(w, x, y, z)
        self.quat = rpy_to_quat_wxyz(roll, pitch, odom_yaw)


class Lidar2D:
    def __init__(self, cfg: dict, robot_prim: str) -> None:
        self.cfg = cfg
        self.n = int(cfg["beams"])
        self.rmin, self.rmax = float(cfg["range_min"]), float(cfg["range_max"])
        self.mount = [float(v) for v in cfg["mount"]]
        self.robot_prim = robot_prim
        self.angles = -math.pi + np.arange(self.n) * (2 * math.pi / self.n)
        self._sq = None

    def scan(self, pos: np.ndarray, quat_wxyz: np.ndarray) -> list[float]:  # pragma: no cover - needs PhysX
        if self._sq is None:
            from omni.physx import get_physx_scene_query_interface

            self._sq = get_physx_scene_query_interface()
        w, x, y, z = (float(q) for q in quat_wxyz)
        _, _, yaw = quat_wxyz_to_rpy(w, x, y, z)
        mx, my, mz = self.mount[:3]
        c, s = math.cos(yaw), math.sin(yaw)
        ox, oy, oz = pos[0] + c * mx - s * my, pos[1] + s * mx + c * my, pos[2] + mz
        ranges = []
        robot = self.robot_prim
        for a in self.angles:
            d = (math.cos(yaw + a), math.sin(yaw + a), 0.0)
            best = [math.inf]

            def report(hit, best=best):
                # every hit along the ray; the robot's own shapes are ignored (a ray that starts inside the robot's
                # collision mesh reports it at 0 m — with raycast_closest the whole scan came back empty)
                if hit.distance < best[0] and not str(hit.rigid_body).startswith(robot) \
                        and not str(hit.collision).startswith(robot):
                    best[0] = hit.distance
                return True

            self._sq.raycast_all((ox, oy, oz), d, self.rmax, report)
            r = best[0]
            ranges.append(r if self.rmin <= r <= self.rmax else math.inf)
        return ranges


class Lidar3D:
    """A multi-channel lidar (robots_sim_contracts.lidar3d): one PhysX ray per channel and beam from the mount, the
    robot's own shapes ignored; points in the sensor frame."""

    def __init__(self, cfg: dict, robot_prim: str) -> None:
        from robots_sim_contracts import lidar3d

        self.cfg, self.robot_prim = cfg, robot_prim
        self.L = lidar3d
        self.dirs = lidar3d.directions(cfg)                        # sensor frame
        m = [float(v) for v in cfg["mount"]]
        self.mount, self.dirs_base = m, lidar3d.rotate(self.dirs, m[3], m[4], m[5])   # base frame
        self.rmin, self.rmax = float(cfg["range_min"]), float(cfg["range_max"])
        self._sq = None

    def cloud(self, pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:  # pragma: no cover - needs PhysX
        if self._sq is None:
            from omni.physx import get_physx_scene_query_interface

            self._sq = get_physx_scene_query_interface()
        w, x, y, z = (float(q) for q in quat_wxyz)
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        origin = np.asarray(pos[:3], dtype=float) + R @ np.asarray(self.mount[:3])
        world = self.dirs_base @ R.T
        robot = self.robot_prim
        ranges = np.full(len(world), np.inf)
        for i, d in enumerate(world):
            best = [math.inf]

            def report(hit, best=best):
                if hit.distance < best[0] and not str(hit.rigid_body).startswith(robot) \
                        and not str(hit.collision).startswith(robot):
                    best[0] = hit.distance
                return True

            self._sq.raycast_all(tuple(origin), tuple(float(v) for v in d), self.rmax, report)
            ranges[i] = best[0]
        # in base_link as the TF tree has it (planar: at the floor under the body, turned by the yaw only), so the
        # voxel layer sees true heights above the floor whatever the body's height, pitch and roll
        hits = self.L.points(world, ranges, self.rmin, self.rmax).astype(np.float64) + origin
        return self.L.to_base_link(hits, pos, quat_wxyz)


def camera_parent(robot, cam_cfg: dict, robot_prim: str) -> str:
    """The prim a camera is mounted on: ``parent`` (a robot link) or the robot's base link."""
    return f"{robot_prim}/{cam_cfg.get('parent', robot.doc['sim']['base_link_prim'])}"


class Camera:
    """An RGB camera on a robot link. Placed either by ``mount`` [x y z roll pitch yaw] in base_link (+X forward)
    with ``hfov_deg``, or by ``pose`` {xyz, quat_wxyz, convention} in any link (``parent``) with pinhole
    intrinsics ``focal_length`` / ``horizontal_aperture`` (mm, USD camera units). convention ros: the quaternion
    rotates a camera that looks along +Z with +Y down (Isaac Lab's OffsetCfg convention="ros")."""

    def __init__(self, cfg: dict, parent_prim: str) -> None:
        self.cfg = cfg
        self.name = cfg["name"]
        self.w, self.h = int(cfg["width"]), int(cfg["height"])
        if "pose" in cfg:
            self.h_ap = float(cfg["horizontal_aperture"])
            self.focal = float(cfg["focal_length"])
        else:
            hfov = math.radians(float(cfg["hfov_deg"]))
            self.h_ap = 20.955
            self.focal = self.h_ap * ((self.w / 2) / math.tan(hfov / 2)) / self.w
        self.fx = self.w * self.focal / self.h_ap
        self.path = f"{parent_prim}/{self.name}_camera"     # rides on the robot link
        self.sensor = None
        self.quality = int(cfg.get("jpeg_quality", 80))

    def local_pose(self) -> tuple[list[float], tuple[float, float, float, float]]:
        """Translation and USD-camera orientation (wxyz) in the parent link."""
        if "pose" in self.cfg:
            p = self.cfg["pose"]
            q = tuple(float(v) for v in p["quat_wxyz"])
            if p.get("convention", "ros") == "ros":
                q = _qmul(q, (0.0, 1.0, 0.0, 0.0))        # ROS optical (+Z fwd, +Y down) -> USD (-Z fwd, +Y up)
            return [float(v) for v in p["xyz"]], q
        m = [float(v) for v in self.cfg["mount"]]
        return m[:3], _qmul(rpy_to_quat_wxyz(m[3], m[4], m[5]), CAM_FROM_LINK_WXYZ)

    def offset_pose(self, off: list[float] | None) -> tuple[list[float], tuple[float, float, float, float]]:
        """The mounting pose moved by ``off`` = [dx dy dz droll dpitch dyaw] in the parent link (design §5.7)."""
        t, q = self.local_pose()
        if not off:
            return t, q
        return [a + float(b) for a, b in zip(t, off[:3])], _qmul(rpy_to_quat_wxyz(*(float(v) for v in off[3:6])), q)

    def set_offset(self, off: list[float] | None) -> None:  # pragma: no cover - needs Isaac Sim
        t, q = self.offset_pose(off)
        self._rtx.set_local_poses(translations=[t], orientations=[list(q)])

    def author(self) -> None:  # pragma: no cover - needs Isaac Sim
        import omni.usd
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        from pxr import UsdGeom

        cam = RtxCamera(self.path)
        self._rtx = cam
        t, q = self.local_pose()
        cam.set_local_poses(translations=[t], orientations=[list(q)])
        prim = UsdGeom.Camera(omni.usd.get_context().get_stage().GetPrimAtPath(self.path))
        prim.GetHorizontalApertureAttr().Set(self.h_ap)
        prim.GetVerticalApertureAttr().Set(self.h_ap * self.h / self.w)
        prim.GetFocalLengthAttr().Set(self.focal)
        prim.GetClippingRangeAttr().Set(tuple(float(v) for v in self.cfg.get("clipping", (0.05, 100.0))))
        annotators = ["rgb", "distance_to_image_plane"] if self.cfg.get("depth") else ["rgb"]
        self.sensor = CameraSensor(cam, resolution=(self.h, self.w), annotators=annotators)

    def depth_png(self) -> bytes | None:  # pragma: no cover - needs Isaac Sim
        """The depth frame as a 16-bit PNG of millimetres (0: no return or beyond 65.5 m)."""
        import cv2

        d = self.sensor.get_data("distance_to_image_plane")
        arr = d[0] if isinstance(d, tuple) else d
        if arr is None:
            return None
        arr = arr.numpy() if hasattr(arr, "numpy") else np.asarray(arr)
        if arr.size == 0:
            return None
        ok, buf = cv2.imencode(".png", depth_mm(arr))
        return buf.tobytes() if ok else None

    def jpeg(self) -> bytes | None:  # pragma: no cover
        import cv2

        d = self.sensor.get_data("rgb")
        arr = d[0] if isinstance(d, tuple) else d
        if arr is None:
            return None
        arr = arr.numpy() if hasattr(arr, "numpy") else np.asarray(arr)
        if arr.size == 0:
            return None
        bgr = cv2.cvtColor(arr[..., :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        return buf.tobytes() if ok else None


def depth_mm(metres: np.ndarray) -> np.ndarray:
    """Depth in metres (H, W[, 1]; inf or nan where nothing was hit) as uint16 millimetres, 0 for no return."""
    m = np.asarray(metres, dtype=np.float64).reshape(metres.shape[0], metres.shape[1])
    mm = np.where(np.isfinite(m) & (m > 0), np.round(m * 1000.0), 0.0)
    return np.clip(mm, 0, 65535).astype(np.uint16)


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)
