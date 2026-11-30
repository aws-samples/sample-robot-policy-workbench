"""Rough terrain for a scene package (design §5.11, the rough-terrain scene): steps, box fields and random rough
patches on the flat floor, the sub-terrain families Isaac Lab's rough locomotion tasks train on
(``isaaclab.terrains.config.rough``: pyramid stairs, random grid boxes, random uniform rough).

One description (``scene.yaml`` ``terrain``, written by the scene's generate.py) gives everything the simulator needs:

- ``mesh()``: one static triangle mesh (vertices, faces) for the stage (``scenegen`` writes it as a collider) and for
  the height scanner's ray casts (as Isaac Lab casts only against its terrain mesh, never the robot);
- ``height_at(x, y)``: the ground height under a point, for the fall test (a robot on a step is not fallen).

Features are axis-aligned and placed on the floor (z = 0); all heights are >= 0. Pure Python + NumPy.

    stairs  {type: stairs, x0, y0, y1, step_depth, step_height, steps, platform}  up then down, along +x
    boxes   {type: boxes, x0, x1, y0, y1, cell, height: [lo, hi], seed}          a grid of random-height blocks
    rough   {type: rough, x0, x1, y0, y1, cell, height: [lo, hi], step, seed}   a random heightfield
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _cuboid(x0, x1, y0, y1, z0, z1, base: int) -> tuple[list, list]:
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return v, [(a + base, b + base, c + base) for a, b, c in f]


@dataclass
class _Block:
    x0: float
    x1: float
    y0: float
    y1: float
    h: float


class Terrain:
    def __init__(self, features: list[dict]) -> None:
        self.features = [dict(f) for f in features]
        self.blocks: list[_Block] = []
        self.fields: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []    # (xs, ys, z[ny, nx])
        for f in self.features:
            kind = f.get("type")
            if kind == "stairs":
                self._stairs(f)
            elif kind == "boxes":
                self._boxes(f)
            elif kind == "rough":
                self._rough(f)
            else:
                raise ValueError(f"terrain feature type {kind!r}: stairs, boxes or rough")

    @classmethod
    def from_doc(cls, scene_doc: dict) -> "Terrain | None":
        t = scene_doc.get("terrain")
        return cls(t["features"]) if t else None

    # -- features ---------------------------------------------------------------------------------------------
    def _stairs(self, f: dict) -> None:
        x, d, h, n = float(f["x0"]), float(f["step_depth"]), float(f["step_height"]), int(f["steps"])
        y0, y1, top = float(f["y0"]), float(f["y1"]), float(f.get("platform", 1.0))
        length = 2 * (n - 1) * d + top                  # n steps up, the platform, n steps down
        for k in range(n):                              # level k + 1, nested: each a step's depth shorter per side
            self.blocks.append(_Block(x + k * d, x + length - k * d, y0, y1, (k + 1) * h))

    def _boxes(self, f: dict) -> None:
        rng = np.random.default_rng(int(f.get("seed", 0)))
        c = float(f["cell"])
        lo, hi = (float(v) for v in f["height"])
        xs = np.arange(float(f["x0"]), float(f["x1"]) - 1e-9, c)
        ys = np.arange(float(f["y0"]), float(f["y1"]) - 1e-9, c)
        for x in xs:
            for y in ys:
                self.blocks.append(_Block(float(x), float(min(x + c, f["x1"])), float(y), float(min(y + c, f["y1"])),
                                          float(rng.uniform(lo, hi))))

    def _rough(self, f: dict) -> None:
        rng = np.random.default_rng(int(f.get("seed", 0)))
        c = float(f["cell"])
        lo, hi = (float(v) for v in f["height"])
        step = float(f.get("step", 0.01))
        xs = np.arange(float(f["x0"]), float(f["x1"]) + 1e-9, c)
        ys = np.arange(float(f["y0"]), float(f["y1"]) + 1e-9, c)
        levels = np.arange(lo, hi + 1e-9, step)
        z = rng.choice(levels, size=(len(ys), len(xs)))
        z[0, :] = z[-1, :] = z[:, 0] = z[:, -1] = 0.0     # meets the floor at the border
        self.fields.append((xs, ys, z))

    # -- outputs ----------------------------------------------------------------------------------------------
    def boxes(self) -> list[tuple[float, float, float, float, float, float]]:
        """The blocks as boxes standing on the floor: (cx, cy, sx, sy, sz, top). The stage authors them as solid
        box colliders: a foot pushed into a box is pushed out, where a triangle-mesh box is a thin shell a foot can
        end up inside (the first terrain stage was one mesh, and quadrupeds froze in a step)."""
        return [((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, b.x1 - b.x0, b.y1 - b.y0, b.h, b.h) for b in self.blocks]

    def mesh(self, *, blocks: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """All of the terrain as triangles (the height scanner's ray casts), or only its heightfields
        (``blocks=False``: the stage's mesh collider; the blocks are boxes)."""
        verts: list = []
        faces: list = []
        for b in self.blocks if blocks else []:
            v, f = _cuboid(b.x0, b.x1, b.y0, b.y1, 0.0, b.h, len(verts))
            verts += v
            faces += f
        for xs, ys, z in self.fields:
            base = len(verts)
            nx = len(xs)
            verts += [(float(x), float(y), float(z[j, i])) for j, y in enumerate(ys) for i, x in enumerate(xs)]
            for j in range(len(ys) - 1):
                for i in range(nx - 1):
                    a, b2, c, d = base + j * nx + i, base + j * nx + i + 1, base + (j + 1) * nx + i + 1, base + (j + 1) * nx + i
                    faces += [(a, b2, c), (a, c, d)]
        return np.asarray(verts, dtype=np.float64).reshape(-1, 3), np.asarray(faces, dtype=np.int64).reshape(-1, 3)

    def height_at(self, x: float, y: float) -> float:
        """Ground height under (x, y): the top of the highest block there, the heightfield (on the mesh's
        triangles), else the floor (0)."""
        h = 0.0
        for b in self.blocks:
            if b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1 and b.h > h:
                h = b.h
        for xs, ys, z in self.fields:
            if not (xs[0] <= x <= xs[-1] and ys[0] <= y <= ys[-1]):
                continue
            i = min(int(np.searchsorted(xs, x, side="right")) - 1, len(xs) - 2)
            j = min(int(np.searchsorted(ys, y, side="right")) - 1, len(ys) - 2)
            u = (x - xs[i]) / (xs[i + 1] - xs[i])
            w = (y - ys[j]) / (ys[j + 1] - ys[j])
            z00, z10, z11, z01 = z[j, i], z[j, i + 1], z[j + 1, i + 1], z[j + 1, i]
            # the mesh's split along the (i, j) -> (i+1, j+1) diagonal
            v = z00 + u * (z10 - z00) + w * (z11 - z10) if u >= w else z00 + w * (z01 - z00) + u * (z11 - z01)
            h = max(h, float(v))
        return h

    def max_height(self) -> float:
        hs = [b.h for b in self.blocks] + [float(z.max()) for _, _, z in self.fields]
        return max(hs, default=0.0)
