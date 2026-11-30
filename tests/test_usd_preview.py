"""USD -> GLB preview (publish step). Needs usd-core: skipped where it is not installed."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

pytest.importorskip("pxr")
np = pytest.importorskip("numpy")

from robots_sim_contracts import usd_preview  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _read_glb(data: bytes) -> dict:
    magic, version, length = struct.unpack("<III", data[:12])
    assert (magic, version, length) == (0x46546C67, 2, len(data))
    jlen, jtype = struct.unpack("<II", data[12:20])
    assert jtype == 0x4E4F534A
    return json.loads(data[20:20 + jlen])


def test_generated_scene_converts_with_colours_and_y_up(tmp_path):
    out = tmp_path / "w.glb"
    rep = usd_preview.convert(ROOT / "packages/scenes/warehouse_demo/scene.usda", out)
    doc = _read_glb(out.read_bytes())
    assert rep["prims"] > 10 and rep["skipped"] >= 1          # the invisible collision floor is not drawn
    assert len(doc["materials"]) > 1                           # displayColor survives
    # Z-up stage -> glTF Y-up: the 2 m racks stand along +Y, the 24 m hall spreads along X/Z
    lo, hi = rep["bounds_m"]["min"], rep["bounds_m"]["max"]
    assert hi[1] - lo[1] < 5 and hi[0] - lo[0] > 20


def test_usda_mesh_and_simplification(tmp_path):
    stage = tmp_path / "m.usda"
    stage.write_text('''#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 0.01
)
def Mesh "Quad" (prepend apiSchemas = ["MaterialBindingAPI"])
{
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    point3f[] points = [(0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 0)]
    color3f[] primvars:displayColor = [(1, 0, 0)]
}
''')
    out = tmp_path / "m.glb"
    rep = usd_preview.convert(stage, out)
    doc = _read_glb(out.read_bytes())
    assert rep["triangles"] == 2                                # quad fan-triangulated
    assert doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3] == [1.0, 0.0, 0.0]
    assert rep["bounds_m"]["max"][0] == pytest.approx(1.0)      # centimetres -> metres
    # vertex clustering keeps the budget on a dense surface (200 x 200 grid, 79 202 triangles)
    n = 200
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    pos = np.c_[xs.ravel(), ys.ravel(), 0.1 * np.sin(6 * xs.ravel())]
    i = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    tris = np.r_[np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]]
    p2, t2 = usd_preview.simplify(pos, tris, 2000)
    assert 0 < len(t2) <= 2000 and t2.max() < len(p2)
    assert np.allclose(p2.min(axis=0)[:2], 0, atol=0.05) and np.allclose(p2.max(axis=0)[:2], 1, atol=0.05)
