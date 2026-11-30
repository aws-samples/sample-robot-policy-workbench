"""A multi-channel (3D) lidar of a robot package (design §5.1): the beam pattern and the point cloud it gives.

``sensors.lidar3d`` in robot.yaml::

    lidar3d: {name: lidar3d, frame: lidar3d_link, topic: /points, rate_hz: 5, beams: 120,
              channels_deg: [-25, -20, -15, -10, -6, -3, 0, 3], range_min: 0.3, range_max: 12.0,
              mount: [x, y, z, roll, pitch, yaw]}

The simulator casts one ray per (channel, beam) from the mount; the hits are published as a ``sensor_msgs/PointCloud2``
(x, y, z float32) in ``base_link`` as robots-sim's TF tree has it (planar: on the floor under the body, turned by the
yaw only), without the misses, so heights are heights above the floor for Nav2's voxel layer. Pure NumPy: the ray
caster is the simulator's.
"""
from __future__ import annotations

import math

import numpy as np

FIELDS = (("x", 0), ("y", 4), ("z", 8))        # float32 each, 12 bytes per point
POINT_STEP = 12


def directions(cfg: dict) -> np.ndarray:
    """(channels x beams, 3) unit ray directions in the sensor frame (+x forward, +z up), channel-major."""
    beams = int(cfg["beams"])
    az = -math.pi + np.arange(beams) * (2 * math.pi / beams)
    el = np.radians(np.asarray(cfg["channels_deg"], dtype=float))
    a, e = np.meshgrid(az, el)                     # (channels, beams)
    d = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=-1)
    return d.reshape(-1, 3)


def points(dirs: np.ndarray, ranges: np.ndarray, rmin: float, rmax: float) -> np.ndarray:
    """(N, 3) float32 points of the rays that returned within [rmin, rmax]."""
    r = np.asarray(ranges, dtype=float)
    ok = np.isfinite(r) & (r >= rmin) & (r <= rmax)
    return (dirs[ok] * r[ok, None]).astype(np.float32)


def pack(pts: np.ndarray) -> bytes:
    """The PointCloud2 data of ``pts`` (little-endian float32 x, y, z)."""
    return np.ascontiguousarray(np.asarray(pts, dtype="<f4").reshape(-1, 3)).tobytes()


def rotate(dirs: np.ndarray, roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Directions turned from the sensor frame by the mount's roll, pitch, yaw (URDF convention: R = Rz Ry Rx)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    R = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                  [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                  [-sp, cp * sr, cp * cr]])
    return dirs @ R.T


def to_base_link(hits_w: np.ndarray, base_pos, base_quat_wxyz) -> np.ndarray:
    """World points into the planar base_link frame: origin on the floor under the base, x along its heading."""
    w, x, y, z = (float(v) for v in base_quat_wxyz)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(hits_w, dtype=float).reshape(-1, 3) - [float(base_pos[0]), float(base_pos[1]), 0.0]
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], axis=1).astype(np.float32)
