"""Dependency-free map rendering: occupancy map previews and ground-truth trajectory plots as PNG."""
from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

from .packages import load_doc

FREE, OCC, UNKNOWN = (255, 255, 255), (40, 44, 52), (200, 202, 206)
ORANGE, GREEN, RED, BLUE, PATH = (236, 114, 17), (3, 125, 80), (209, 50, 18), (0, 115, 187), (0, 115, 187)


def png(width: int, height: int, rows: list[bytes]) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + r for r in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


class MapCanvas:
    def __init__(self, scene_dir: Path, scene_doc: dict, scale: int = 2) -> None:
        meta = load_doc(Path(scene_dir) / scene_doc["map"])
        data = (Path(scene_dir) / meta["image"]).read_bytes()
        parts = data.split(b"\n", 3)
        self.w, self.h = (int(v) for v in parts[1].split())
        px = parts[3]
        self.res, (self.ox, self.oy) = float(meta["resolution"]), meta["origin"][:2]
        self.scale = scale
        colour = {0: OCC, 205: UNKNOWN}
        W, H = self.w * scale, self.h * scale
        self.img = [[FREE] * W for _ in range(H)]
        for j in range(self.h):
            for i in range(self.w):
                c = colour.get(px[j * self.w + i], FREE)
                if c is not FREE:
                    for dj in range(scale):
                        row = self.img[j * scale + dj]
                        for di in range(scale):
                            row[i * scale + di] = c
        self.W, self.H = W, H

    def to_px(self, x: float, y: float) -> tuple[int, int]:
        return (int((x - self.ox) / self.res * self.scale), self.H - 1 - int((y - self.oy) / self.res * self.scale))

    def put(self, i: int, j: int, rgb) -> None:
        if 0 <= i < self.W and 0 <= j < self.H:
            self.img[j][i] = rgb

    def dot(self, x: float, y: float, rgb, r: int = 10) -> None:
        ci, cj = self.to_px(x, y)
        for dj in range(-r, r + 1):
            for di in range(-r, r + 1):
                if di * di + dj * dj <= r * r:
                    self.put(ci + di, cj + dj, rgb)

    def ring(self, x: float, y: float, rgb, r: int, width: int = 2) -> None:
        ci, cj = self.to_px(x, y)
        for dj in range(-r, r + 1):
            for di in range(-r, r + 1):
                if (r - width) ** 2 <= di * di + dj * dj <= r * r:
                    self.put(ci + di, cj + dj, rgb)

    def line(self, x0: float, y0: float, x1: float, y1: float, rgb, width: int = 2) -> None:
        (i0, j0), (i1, j1) = self.to_px(x0, y0), self.to_px(x1, y1)
        n = max(abs(i1 - i0), abs(j1 - j0), 1)
        for k in range(n + 1):
            i, j = i0 + (i1 - i0) * k // n, j0 + (j1 - j0) * k // n
            for d in range(-(width // 2), width - width // 2):
                self.put(i + d, j, rgb)
                self.put(i, j + d, rgb)

    def arrow(self, x: float, y: float, yaw: float, rgb, length: float = 0.6) -> None:
        self.line(x, y, x + length * math.cos(yaw), y + length * math.sin(yaw), rgb, 3)

    def png(self) -> bytes:
        return png(self.W, self.H, [b"".join(bytes(c) for c in row) for row in self.img])


def map_preview(scene_dir: Path, scene_doc: dict) -> bytes:
    c = MapCanvas(scene_dir, scene_doc)
    for loc in scene_doc.get("locations", {}).values():
        c.dot(loc["x"], loc["y"], ORANGE, 12)
    for sp in scene_doc.get("spawns", {}).values():
        c.dot(sp["x"], sp["y"], GREEN, 10)
    return c.png()


def trajectory_plot(scene_dir: Path, scene_doc: dict, poses: list[dict], waypoints: list[dict], reached: set[str],
                    start: dict | None = None, incidents: list[dict] | None = None) -> bytes:
    """Ground-truth path (blue) over the map; waypoints green if reached, red if not; incidents red rings."""
    c = MapCanvas(scene_dir, scene_doc)
    for a, b in zip(poses, poses[1:]):
        c.line(a["x"], a["y"], b["x"], b["y"], PATH, 3)
    for w in waypoints:
        col = GREEN if w["name"] in reached else RED
        c.ring(w["x"], w["y"], col, 14, 4)
        c.arrow(w["x"], w["y"], w["yaw"], col)
    if start:
        c.dot(start["x"], start["y"], BLUE, 8)
    for inc in incidents or []:
        if "x" in inc:
            c.ring(inc["x"], inc["y"], RED, 20, 3)
    if poses:
        c.dot(poses[-1]["x"], poses[-1]["y"], (0, 0, 0), 6)
    return c.png()
