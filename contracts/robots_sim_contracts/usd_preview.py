"""USD -> glTF binary (GLB) for the web app's 3D preview of scene and robot packages.

Browsers cannot render USD, so the publish step derives a small GLB from the package's own stage (the same
approach as the DPW prototype's ``pipeline/usd_to_glb.py``). Only files inside the package are used: a stage
that references something outside it (e.g. the Isaac Sim asset library) previews without it.

What is converted:
  * every visible, render-purpose ``Mesh``, ``Cube``, ``Cylinder`` and ``Sphere`` (instance proxies included),
    baked to world space with the full transform stack, scaled to metres and turned from Z-up to glTF's Y-up;
  * one flat colour per prim: ``primvars:displayColor``, else the bound material's diffuse colour
    (UsdPreviewSurface ``diffuseColor``, OmniPBR ``diffuse_color_constant``), or the average colour of its
    diffuse texture; prims with the same colour share a glTF material;
  * positions + triangle indices only: the viewer shades flat (normals from screen-space derivatives), so no
    normals or UVs are stored. Above ``max_triangles`` the geometry is simplified by vertex clustering.

Needs ``usd-core``, ``numpy`` and (for texture colours) ``Pillow``; imported lazily so the package still imports
without them. Command line:

    python -m robots_sim_contracts.usd_preview STAGE.usda OUT.glb [--max-triangles 200000]
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

DEFAULT_COLOR = (0.62, 0.64, 0.68)
MAX_TRIANGLES = 200_000
_FLOAT, _UINT, _ARRAY, _ELEMENTS = 5126, 5125, 34962, 34963


# ----------------------------------------------------------------------------- primitives

def _cube(size: float):
    import numpy as np

    h = size / 2.0
    pts = np.array([[x, y, z] for z in (-h, h) for y in (-h, h) for x in (-h, h)], dtype=np.float64)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    return pts, np.array(tris, dtype=np.int64)


def _cylinder(radius: float, height: float, axis: str, n: int = 24):
    import numpy as np

    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = np.stack([radius * np.cos(ang), radius * np.sin(ang)], axis=1)
    lo = np.c_[ring, np.full(n, -height / 2)]
    hi = np.c_[ring, np.full(n, height / 2)]
    pts = np.vstack([lo, hi, [[0, 0, -height / 2], [0, 0, height / 2]]])
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    order = {"X": [2, 0, 1], "Y": [1, 2, 0], "Z": [0, 1, 2]}[axis]
    return pts[:, order], np.array(tris, dtype=np.int64)


def _sphere(radius: float, n: int = 16):
    import numpy as np

    pts, tris = [], []
    for i in range(n + 1):
        th = math.pi * i / n
        for j in range(2 * n):
            ph = math.pi * j / n
            pts.append((radius * math.sin(th) * math.cos(ph), radius * math.sin(th) * math.sin(ph), radius * math.cos(th)))
    for i in range(n):
        for j in range(2 * n):
            a, b = i * 2 * n + j, i * 2 * n + (j + 1) % (2 * n)
            c, d = a + 2 * n, b + 2 * n
            tris += [(a, c, d), (a, d, b)]
    return np.array(pts, dtype=np.float64), np.array(tris, dtype=np.int64)


def _mesh(prim):
    import numpy as np
    from pxr import UsdGeom

    m = UsdGeom.Mesh(prim)
    pts, counts, idx = m.GetPointsAttr().Get(), m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
    if not pts or not counts or not idx:
        return None
    pts = np.asarray(pts, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    idx = np.asarray(idx, dtype=np.int64)
    if counts.size and (counts == 3).all():
        tris = idx.reshape(-1, 3)
    else:                                            # fan-triangulate polygons
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        out = [np.stack([idx[s] * np.ones(c - 2, dtype=np.int64), idx[s + 1:s + c - 1], idx[s + 2:s + c]], axis=1)
               for s, c in zip(starts, counts) if c >= 3]
        tris = np.vstack(out) if out else np.zeros((0, 3), dtype=np.int64)
    tris = tris[(tris < len(pts)).all(axis=1)]
    return pts, tris


def _geometry(prim):
    from pxr import UsdGeom

    t = prim.GetTypeName()
    if t == "Mesh":
        return _mesh(prim)
    if t == "Cube":
        return _cube(float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0))
    if t == "Cylinder":
        c = UsdGeom.Cylinder(prim)
        return _cylinder(float(c.GetRadiusAttr().Get() or 1.0), float(c.GetHeightAttr().Get() or 2.0),
                         str(c.GetAxisAttr().Get() or "Z"))
    if t == "Sphere":
        return _sphere(float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0))
    return None


# ----------------------------------------------------------------------------- colour

_texture_cache: dict[str, tuple[float, float, float] | None] = {}


def _texture_mean(path: str):
    if path in _texture_cache:
        return _texture_cache[path]
    rgb = None
    try:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            im = im.convert("RGB").resize((64, 64))
            px = list(im.getdata())
            # sRGB texture -> linear base colour (glTF baseColorFactor is linear)
            rgb = tuple(((sum(p[i] for p in px) / len(px)) / 255.0) ** 2.2 for i in range(3))
    except Exception:  # noqa: BLE001 - missing Pillow or an unreadable texture: no colour from it
        rgb = None
    _texture_cache[path] = rgb
    return rgb


def _asset_path(value) -> str | None:
    p = getattr(value, "resolvedPath", "") or ""
    return p if p and Path(p).exists() else None


def _shader_color(shader) -> tuple[float, float, float] | None:
    from pxr import UsdShade

    sid = shader.GetIdAttr().Get()
    names = ("diffuseColor",) if sid == "UsdPreviewSurface" else ("diffuse_color_constant", "diffuse_tint")
    tex_names = ("diffuse_texture",)
    for inp in shader.GetInputs():
        if inp.GetBaseName() in tex_names:
            path = _asset_path(inp.Get())
            if path and (rgb := _texture_mean(path)):
                return rgb
    for name in names:
        inp = shader.GetInput(name)
        if not inp:
            continue
        if inp.HasConnectedSource():                 # e.g. UsdPreviewSurface.diffuseColor <- UsdUVTexture
            src = inp.GetConnectedSources()[0][0].source
            tex = UsdShade.Shader(src.GetPrim())
            path = _asset_path(tex.GetInput("file").Get()) if tex.GetInput("file") else None
            if path and (rgb := _texture_mean(path)):
                return rgb
            continue
        v = inp.Get()
        if v is not None and len(v) >= 3:
            return (float(v[0]), float(v[1]), float(v[2]))
    return None


def _prim_color(prim) -> tuple[float, float, float]:
    from pxr import UsdGeom, UsdShade

    dc = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor")
    if dc and dc.HasAuthoredValue():
        v = dc.Get()
        if v is not None and len(v):
            return (float(v[0][0]), float(v[0][1]), float(v[0][2]))
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if mat:
        for out in (mat.GetSurfaceOutput("mdl"), mat.GetSurfaceOutput()):
            if out and out.HasConnectedSource():
                shader = UsdShade.Shader(out.GetConnectedSources()[0][0].source.GetPrim())
                if (rgb := _shader_color(shader)) is not None:
                    return rgb
        for child in mat.GetPrim().GetChildren():  # materials whose outputs are not wired the usual way
            if child.IsA(UsdShade.Shader) and (rgb := _shader_color(UsdShade.Shader(child))) is not None:
                return rgb
    return DEFAULT_COLOR


# ----------------------------------------------------------------------------- simplification

def simplify(pos, tris, max_triangles: int):
    """Vertex clustering: snap vertices to a grid sized so roughly ``max_triangles`` survive; drop collapsed
    and duplicate triangles. Good enough for a preview; keeps silhouettes, loses tiny detail."""
    import numpy as np

    if len(tris) <= max_triangles:
        return pos, tris
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    cell = diag / 2000.0

    def cluster(cell_size: float):
        keys = np.floor((pos - lo) / cell_size).astype(np.int64)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        t = inv[tris]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        _, first = np.unique(np.sort(t, axis=1), axis=0, return_index=True)
        return len(uniq), inv, t[np.sort(first)]

    for _ in range(40):
        n, inv, t = cluster(cell)
        if len(t) <= max_triangles:
            break
        cell *= 1.4
    centroids = np.zeros((n, 3))
    np.add.at(centroids, inv, pos)
    centroids /= np.maximum(np.bincount(inv, minlength=n), 1)[:, None]
    return centroids, t


# ----------------------------------------------------------------------------- conversion

def convert(stage_path: str | Path, out_path: str | Path, max_triangles: int = MAX_TRIANGLES) -> dict[str, Any]:
    """Write a GLB preview of a USD stage. Returns a report (prims, triangles, size, skipped prims)."""
    import numpy as np
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"cannot open USD stage {stage_path}")
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    z_up = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    groups: dict[tuple, dict[str, list]] = {}
    report = {"stage": str(stage_path), "prims": 0, "skipped": 0, "unsupported": {}}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible or img.ComputePurpose() in (UsdGeom.Tokens.guide,
                                                                                          UsdGeom.Tokens.proxy):
            report["skipped"] += 1
            continue
        geo = _geometry(prim)
        if geo is None:
            t = prim.GetTypeName()
            report["unsupported"][t] = report["unsupported"].get(t, 0) + 1
            continue
        pts, tris = geo
        if not len(tris):
            continue
        m = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)   # row-vector convention
        world = (np.c_[pts, np.ones(len(pts))] @ m)[:, :3] * mpu
        if z_up:
            world = world[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])
        color = tuple(round(c, 3) for c in _prim_color(prim))
        g = groups.setdefault(color, {"pos": [], "tris": [], "n": 0})
        g["pos"].append(world)
        g["tris"].append(tris + g["n"])
        g["n"] += len(world)
        report["prims"] += 1
    if not groups:
        raise RuntimeError(f"{stage_path}: no renderable geometry found")
    merged = {c: (np.vstack(g["pos"]), np.vstack(g["tris"])) for c, g in groups.items()}
    total = sum(len(t) for _, t in merged.values())
    report["triangles_in"] = int(total)
    if total > max_triangles:
        merged = {c: simplify(p, t, max(200, int(max_triangles * len(t) / total))) for c, (p, t) in merged.items()}
    report["triangles"] = int(sum(len(t) for _, t in merged.values()))
    allp = np.vstack([p for p, _ in merged.values()])
    report["bounds_m"] = {"min": allp.min(axis=0).round(3).tolist(), "max": allp.max(axis=0).round(3).tolist()}
    data = write_glb(merged)
    Path(out_path).write_bytes(data)
    report["bytes"] = len(data)
    report["materials"] = len(merged)
    return report


def write_glb(groups: dict[tuple, tuple]) -> bytes:
    """One glTF mesh primitive + material per colour group (positions float32, indices uint32)."""
    import numpy as np

    views, accessors, materials, primitives, chunks, offset = [], [], [], [], [], 0
    for i, (color, (pos, tris)) in enumerate(groups.items()):
        if not len(tris):
            continue
        p = np.ascontiguousarray(pos, dtype=np.float32)
        t = np.ascontiguousarray(tris, dtype=np.uint32)
        for arr, target in ((p, _ARRAY), (t, _ELEMENTS)):
            b = arr.tobytes()
            b += b"\0" * ((4 - len(b) % 4) % 4)
            views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(b), "target": target})
            chunks.append(b)
            offset += len(b)
        accessors.append({"bufferView": len(views) - 2, "componentType": _FLOAT, "count": int(len(p)), "type": "VEC3",
                          "min": p.min(axis=0).tolist(), "max": p.max(axis=0).tolist()})
        accessors.append({"bufferView": len(views) - 1, "componentType": _UINT, "count": int(t.size), "type": "SCALAR"})
        materials.append({"name": f"c{i}", "pbrMetallicRoughness": {"baseColorFactor": [*color, 1.0], "metallicFactor": 0.0,
                                                                      "roughnessFactor": 0.85}})
        primitives.append({"attributes": {"POSITION": len(accessors) - 2}, "indices": len(accessors) - 1,
                           "material": len(materials) - 1})
    binary = b"".join(chunks)
    doc = {"asset": {"version": "2.0", "generator": "robots-sim usd_preview"}, "scene": 0, "scenes": [{"nodes": [0]}],
           "nodes": [{"mesh": 0}], "meshes": [{"primitives": primitives}], "materials": materials,
           "buffers": [{"byteLength": len(binary)}], "bufferViews": views, "accessors": accessors}
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(binary))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js
    out += struct.pack("<II", len(binary), 0x004E4942) + binary
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="USD stage -> GLB preview")
    ap.add_argument("stage")
    ap.add_argument("out")
    ap.add_argument("--max-triangles", type=int, default=MAX_TRIANGLES)
    a = ap.parse_args(argv)
    print(json.dumps(convert(a.stage, a.out, a.max_triangles), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
