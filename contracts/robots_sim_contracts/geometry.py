"""Small, dependency-free geometry helpers shared by the sim adapter, the observer and the scorer."""
from __future__ import annotations

import math


def wrap(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def yaw_to_quat_wxyz(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def quat_wxyz_to_rpy(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    sinr = 2 * (w * x + y * z)
    cosr = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny = 2 * (w * z + x * y)
    cosy = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


def rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def point_box_distance(px: float, py: float, cx: float, cy: float, sx: float, sy: float) -> float:
    """Distance from a point to an axis-aligned box footprint (0 inside)."""
    dx = max(abs(px - cx) - sx / 2, 0.0)
    dy = max(abs(py - cy) - sy / 2, 0.0)
    return math.hypot(dx, dy)


def footprint_points(footprint: dict, step: float = 0.05) -> list[tuple[float, float]]:
    """Points on the robot's footprint outline in base_link (polygon edges sampled every `step`, or a circle)."""
    poly = footprint.get("polygon")
    if not poly:
        r = float(footprint["radius"])
        n = max(12, int(2 * math.pi * r / step))
        return [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    pts: list[tuple[float, float]] = []
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        pts += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(n)]
    return pts


def clearance(px: float, py: float, yaw: float, outline: list[tuple[float, float]],
              obstacles: list[dict]) -> tuple[float, str | None]:
    """Smallest distance between the robot outline at (px, py, yaw) and any obstacle footprint (0 = touching)."""
    c, s = math.cos(yaw), math.sin(yaw)
    world = [(px + c * x - s * y, py + s * x + c * y) for x, y in outline]
    best, name = math.inf, None
    for ob in obstacles:
        (cx, cy), (sx, sy) = ob["center"], ob["size"]
        # cheap reject: far-away boxes
        if point_box_distance(px, py, cx, cy, sx, sy) > best + 2.0:
            continue
        for wx, wy in world:
            d = point_box_distance(wx, wy, cx, cy, sx, sy)
            if d < best:
                best, name = d, ob["name"]
    return best, name
