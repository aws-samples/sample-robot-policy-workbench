"""Isaac Lab's height-scan observation, reproduced for a policy that runs outside Isaac Lab (design §5.11).

A rough-terrain locomotion policy observes ``height_scan``: a grid of vertical rays cast from above the robot's base
onto the terrain (Isaac Lab's ``RayCaster`` with a ``GridPattern``), each value ``base_z - hit_z - offset``, clipped.
Isaac Lab's IO descriptor does not describe the term (``mdp.height_scan`` carries no descriptor), so the scanner
and the term are read from the bundle's ``env.yaml``: ``scene.<sensor>`` (pattern, offset, alignment, max distance)
and ``observations.policy.height_scan`` (offset, clip, scale, position among the terms).

Pure NumPy: the simulator casts the rays against the terrain mesh (``cast``) and this module does the rest, so the
geometry is tested without Isaac Sim. Matches Isaac Lab v3.0 (``isaaclab.sensors.ray_caster``):

- grid: ``x = arange(-L/2, L/2 + 1e-9, res)``, ``y = arange(-W/2, W/2 + 1e-9, res)``, ``meshgrid(x, y, "xy")``
  flattened (y outer, x inner); ray starts are the grid plus the sensor offset, directions the pattern's (down);
- ``ray_alignment: yaw``: starts rotated by the base's yaw only, directions not rotated;
- the value uses the sensor position, the base frame here (the sensor is on the base prim), not the ray start.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

HEIGHT_SCAN_FUNC = "isaaclab.envs.mdp.observations:height_scan"
#: the passthrough task-context semantic of Isaac Sim's policy runner that carries the scan (``task_joint_pos`` reads
#: ``context["<ref>.joint_pos"]`` and applies the term's clip and scale, which is exactly what the scan needs)
CONTEXT_REF = "height_scan"
CONTEXT_KEY = f"{CONTEXT_REF}.joint_pos"


def _val(x):
    """A value of Isaac Lab's env.yaml: tuples are ``!!python/tuple`` nodes (``policy_bundle.Tagged``)."""
    return getattr(x, "value", x)


def _func_path(func) -> str:
    return str(_val(func) or "").replace(":", ".")


@dataclass(frozen=True)
class ScannerConfig:
    resolution: float = 0.1
    size: tuple[float, float] = (1.6, 1.0)
    offset: tuple[float, float, float] = (0.0, 0.0, 20.0)
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    alignment: str = "yaw"
    ordering: str = "xy"
    max_distance: float = 1e6
    sensor: str = "height_scanner"
    body: str = "base"

    @property
    def shape(self) -> tuple[int, int]:
        nx = len(np.arange(-self.size[0] / 2, self.size[0] / 2 + 1.0e-9, self.resolution))
        ny = len(np.arange(-self.size[1] / 2, self.size[1] / 2 + 1.0e-9, self.resolution))
        return nx, ny

    @property
    def num_rays(self) -> int:
        nx, ny = self.shape
        return nx * ny


@dataclass(frozen=True)
class HeightScanTerm:
    """Where the scan sits in the policy's observation and how it is processed."""

    index: int                    # position among the policy's observation terms (env.yaml order)
    names: tuple[str, ...]        # every policy term name, in order
    funcs: tuple[str, ...] = ()   # their functions' dotted paths (the IO descriptor's ``full_path``)
    offset: float = 0.5
    clip: tuple[float, float] | None = (-1.0, 1.0)
    scale: float | None = None
    scanner: ScannerConfig = field(default_factory=ScannerConfig)

    @property
    def width(self) -> int:
        return self.scanner.num_rays


def policy_terms(env: dict) -> list[tuple[str, dict]]:
    """The policy group's observation terms in order (env.yaml keeps the configclass's order)."""
    group = ((env.get("observations") or {}).get("policy")) or {}
    return [(k, v) for k, v in group.items() if isinstance(v, dict) and "func" in v]


def height_scan_term(env: dict) -> HeightScanTerm | None:
    """The policy's height-scan term and its scanner, from a parsed env.yaml; None when the policy has none."""
    terms = policy_terms(env)
    for i, (name, t) in enumerate(terms):
        if _func_path(t["func"]) != HEIGHT_SCAN_FUNC.replace(":", "."):
            continue
        params = t.get("params") or {}
        sensor = str(((params.get("sensor_cfg") or {}).get("name")) or "height_scanner")
        sc = (env.get("scene") or {}).get(sensor)
        if not isinstance(sc, dict):
            raise ValueError(f"env.yaml: observation {name} reads sensor {sensor!r}, which the scene does not define")
        pat = sc.get("pattern_cfg") or {}
        if "resolution" not in pat or "size" not in pat:
            raise ValueError(f"env.yaml: sensor {sensor} has no grid pattern (resolution, size): {sorted(pat)}")
        off = (sc.get("offset") or {}).get("pos") or (0.0, 0.0, 0.0)
        rot = tuple(float(v) for v in _val((sc.get("offset") or {}).get("rot") or (0.0, 0.0, 0.0, 1.0)))
        # identity in either quaternion order (Isaac Lab 3 writes x, y, z, w: (0, 0, 0, 1))
        if not any(all(abs(a - b) < 1e-9 for a, b in zip(rot, ident)) for ident in ((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))):
            raise ValueError(f"env.yaml: sensor {sensor} has a rotated offset {rot}; only an unrotated scanner is supported")
        prim = str(sc.get("prim_path") or "")
        scanner = ScannerConfig(
            resolution=float(pat["resolution"]), size=tuple(float(v) for v in _val(pat["size"])),
            offset=tuple(float(v) for v in _val(off)),
            direction=tuple(float(v) for v in _val(pat.get("direction") or (0.0, 0.0, -1.0))),
            alignment=str(sc.get("ray_alignment") or ("yaw" if sc.get("attach_yaw_only") else "base")),
            ordering=str(pat.get("ordering") or "xy"), max_distance=float(sc.get("max_distance") or 1e6),
            sensor=sensor, body=prim.rsplit("/", 1)[-1] or "base")
        if scanner.alignment not in ("yaw", "world"):
            raise ValueError(f"env.yaml: sensor {sensor} ray_alignment {scanner.alignment!r}: yaw or world supported")
        if scanner.ordering != "xy":
            raise ValueError(f"env.yaml: sensor {sensor} grid ordering {scanner.ordering!r}: xy supported")
        clip = _val(t.get("clip"))
        scale = _val(t.get("scale"))
        if isinstance(scale, (list, tuple)):
            raise ValueError(f"env.yaml: observation {name} has a per-element scale; a scalar is supported")
        return HeightScanTerm(index=i, names=tuple(n for n, _ in terms),
                              funcs=tuple(_func_path(v["func"]) for _, v in terms), offset=float(params.get("offset", 0.5)),
                              clip=(float(clip[0]), float(clip[1])) if clip else None,
                              scale=None if scale is None else float(scale), scanner=scanner)
    return None


def local_rays(cfg: ScannerConfig) -> tuple[np.ndarray, np.ndarray]:
    """Ray starts (N, 3) in the sensor frame, offset applied, and directions (N, 3): Isaac Lab's grid_pattern."""
    x = np.arange(-cfg.size[0] / 2, cfg.size[0] / 2 + 1.0e-9, cfg.resolution)
    y = np.arange(-cfg.size[1] / 2, cfg.size[1] / 2 + 1.0e-9, cfg.resolution)
    gx, gy = np.meshgrid(x, y, indexing="xy")
    starts = np.zeros((gx.size, 3), dtype=np.float64)
    starts[:, 0], starts[:, 1] = gx.ravel(), gy.ravel()
    starts += np.asarray(cfg.offset, dtype=np.float64)
    dirs = np.tile(np.asarray(cfg.direction, dtype=np.float64), (len(starts), 1))
    return starts, dirs


def yaw_of(quat_wxyz) -> float:
    w, x, y, z = (float(v) for v in quat_wxyz)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def world_rays(cfg: ScannerConfig, pos_w, quat_wxyz) -> tuple[np.ndarray, np.ndarray]:
    """World-frame ray starts and directions for a base at ``pos_w`` with orientation ``quat_wxyz``."""
    starts, dirs = local_rays(cfg)
    if cfg.alignment == "yaw":
        c, s = math.cos(yaw_of(quat_wxyz)), math.sin(yaw_of(quat_wxyz))
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        starts = starts @ rot.T
    return starts + np.asarray(pos_w, dtype=np.float64).reshape(3), dirs


def scan_values(term: HeightScanTerm, pos_w, hit_z: np.ndarray) -> np.ndarray:
    """The raw term (before the policy runner's clip and scale): ``base_z - hit_z - offset``. A ray that hits nothing
    gives +inf in Isaac Lab, which the clip turns into the upper bound; here too."""
    v = float(np.asarray(pos_w).reshape(3)[2]) - np.asarray(hit_z, dtype=np.float64) - term.offset
    return np.where(np.isfinite(v), v, np.inf).astype(np.float32)


class HeightScanner:
    """The scan of one robot: ``read(pos_w, quat_wxyz)`` casts the grid with ``cast(starts, dirs, max_distance)``
    (returning the hit z per ray, +inf for a miss) and gives the raw term values."""

    def __init__(self, term: HeightScanTerm, cast: Callable[[np.ndarray, np.ndarray, float], np.ndarray]) -> None:
        self.term, self.cast = term, cast

    def read(self, pos_w, quat_wxyz) -> np.ndarray:
        starts, dirs = world_rays(self.term.scanner, pos_w, quat_wxyz)
        hit_z = np.asarray(self.cast(starts, dirs, self.term.scanner.max_distance), dtype=np.float64)
        return scan_values(self.term, pos_w, hit_z)


# -- a reference ray caster (tests, and the check of the simulator's caster) -------------------------------------
def raycast_mesh_z(vertices: np.ndarray, faces: np.ndarray, starts: np.ndarray, dirs: np.ndarray,
                   max_distance: float = 1e6) -> np.ndarray:
    """Hit z of the nearest triangle along each ray (Moller-Trumbore, vectorised over triangles); +inf for a miss."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1, e2 = b - a, c - a
    out = np.full(len(starts), np.inf)
    for i, (o, d) in enumerate(zip(np.asarray(starts, float), np.asarray(dirs, float))):
        p = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, p)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - a
        u = np.einsum("ij,ij->i", s, p) * inv
        q = np.cross(s, e1)
        w = (q @ d) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t >= 0) & (t <= max_distance)
        if hit.any():
            out[i] = o[2] + d[2] * t[hit].min()
    return out
