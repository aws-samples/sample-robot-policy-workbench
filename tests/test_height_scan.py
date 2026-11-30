"""Isaac Lab's height scan reproduced for Isaac Sim's policy runner, and the rough-terrain scene it scans."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "contracts"))

from robots_sim_contracts import height_scan as hs  # noqa: E402
from robots_sim_contracts.policy_bundle import Tagged  # noqa: E402
from robots_sim_contracts.terrain import Terrain  # noqa: E402

TUPLE = "tag:yaml.org,2002:python/tuple"


def _term(func: str, **kw) -> dict:
    return {"func": func, "params": kw.pop("params", {}), "noise": None, "clip": kw.pop("clip", None),
            "scale": kw.pop("scale", None), **kw}


def rough_env() -> dict:
    """The parts of Isaac-Velocity-Rough-UnitreeGo2's env.yaml the scan needs, as Isaac Lab writes them."""
    o = "isaaclab.envs.mdp.observations:"
    return {
        "scene": {"height_scanner": {
            "prim_path": "/World/envs/env_.*/Robot/base", "ray_alignment": "yaw", "max_distance": 1000000.0,
            "offset": {"pos": Tagged(TUPLE, "seq", [0.0, 0.0, 20.0]), "rot": Tagged(TUPLE, "seq", [0.0, 0.0, 0.0, 1.0])},   # x, y, z, w
            "pattern_cfg": {"resolution": 0.1, "size": [1.6, 1.0], "direction": Tagged(TUPLE, "seq", [0.0, 0.0, -1.0]),
                            "ordering": "xy"}}},
        "observations": {"policy": {
            "concatenate_terms": True, "history_length": None,
            "base_lin_vel": _term(o + "base_lin_vel"), "base_ang_vel": _term(o + "base_ang_vel"),
            "projected_gravity": _term(o + "projected_gravity"),
            "velocity_commands": _term(o + "generated_commands", params={"command_name": "base_velocity"}),
            "joint_pos": _term(o + "joint_pos_rel"), "joint_vel": _term(o + "joint_vel_rel"),
            "actions": _term(o + "last_action"),
            "height_scan": _term(o + "height_scan", params={"sensor_cfg": {"name": "height_scanner"}},
                                 clip=Tagged(TUPLE, "seq", [-1.0, 1.0])),
        }},
    }


def test_the_term_and_scanner_come_from_env_yaml():
    t = hs.height_scan_term(rough_env())
    assert t is not None and t.index == 7 and t.names[-1] == "height_scan"
    assert t.funcs[3] == "isaaclab.envs.mdp.observations.generated_commands"
    assert (t.offset, t.clip, t.scale) == (0.5, (-1.0, 1.0), None)
    assert t.scanner.shape == (17, 11) and t.width == 187 and t.scanner.alignment == "yaw"
    assert t.scanner.offset == (0.0, 0.0, 20.0) and t.scanner.body == "base"
    flat = rough_env()
    del flat["observations"]["policy"]["height_scan"]
    assert hs.height_scan_term(flat) is None
    turned = rough_env()
    turned["scene"]["height_scanner"]["offset"]["rot"] = Tagged(TUPLE, "seq", [0.0, 0.0, 0.7071068, 0.7071068])
    with pytest.raises(ValueError, match="rotated offset"):
        hs.height_scan_term(turned)
    bad = rough_env()
    bad["scene"]["height_scanner"]["ray_alignment"] = "base"
    with pytest.raises(ValueError, match="ray_alignment"):
        hs.height_scan_term(bad)


def test_ray_order_and_yaw_alignment_follow_isaac_lab():
    cfg = hs.ScannerConfig()
    starts, dirs = hs.local_rays(cfg)
    assert starts.shape == (187, 3) and np.allclose(dirs, [0, 0, -1])
    # torch.meshgrid(x, y, indexing="xy").flatten(): y outer, x inner
    assert np.allclose(starts[0], [-0.8, -0.5, 20.0]) and np.allclose(starts[1], [-0.7, -0.5, 20.0])
    assert np.allclose(starts[17], [-0.8, -0.4, 20.0]) and np.allclose(starts[-1], [0.8, 0.5, 20.0])
    yaw = math.pi / 2
    q = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    tilt = (math.cos(0.2), math.sin(0.2), 0.0, 0.0)                 # roll does not move a yaw-aligned grid
    w, _ = hs.world_rays(cfg, (1.0, 2.0, 0.4), q)
    assert np.allclose(w[1] - w[0], [0.0, 0.1, 0.0], atol=1e-9)    # +x of the grid is world +y at yaw 90 deg
    assert np.allclose(w[:, 2], 20.4)
    wt, _ = hs.world_rays(cfg, (0.0, 0.0, 0.4), tilt)
    assert np.allclose(wt[:, :2], starts[:, :2]) and np.allclose(wt[:, 2], 20.4)


def test_the_scan_of_a_step_ahead():
    term = hs.height_scan_term(rough_env())
    terrain = Terrain([{"type": "stairs", "x0": 0.3, "y0": -2, "y1": 2, "step_depth": 0.3, "step_height": 0.08,
                        "steps": 1, "platform": 3.0}])
    v, f = terrain.mesh()
    ground = np.vstack([v, [[-50, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0]]])
    faces = np.vstack([f, np.array([[0, 1, 2], [0, 2, 3]]) + len(v)])
    scanner = hs.HeightScanner(term, lambda s, d, m: hs.raycast_mesh_z(ground, faces, s, d, m))
    vals = scanner.read((0.0, 0.0, 0.4), (1.0, 0.0, 0.0, 0.0)).reshape(11, 17)
    xs = np.arange(-0.8, 0.8 + 1e-9, 0.1)
    assert np.allclose(vals[:, xs < 0.29], 0.4 - 0.0 - 0.5, atol=1e-5)          # the floor: -0.1
    assert np.allclose(vals[:, xs > 0.31], 0.4 - 0.08 - 0.5, atol=1e-5)         # the step: -0.18
    # turned around, the step is behind
    back = scanner.read((0.0, 0.0, 0.4), (0.0, 0.0, 0.0, 1.0)).reshape(11, 17)
    assert np.allclose(back[:, xs < -0.31], -0.18, atol=1e-5)
    # a miss is +inf (clipped to the upper bound by the runner, as in Isaac Lab)
    nothing = hs.HeightScanner(term, lambda s, d, m: np.full(len(s), np.inf))
    assert np.isinf(nothing.read((0, 0, 0.4), (1, 0, 0, 0))).all()


def test_terrain_height_matches_its_mesh():
    scene = json.loads((ROOT / "packages/scenes/rough_terrain_course/scene.yaml").read_text())
    terrain = Terrain.from_doc(scene)
    v, f = terrain.mesh()
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-6.5, 6.5, 60), rng.uniform(-2.4, 2.4, 60)])
    starts = np.column_stack([pts, np.full(len(pts), 5.0)])
    hit = hs.raycast_mesh_z(v, f, starts, np.tile([0.0, 0.0, -1.0], (len(pts), 1)))
    hit = np.where(np.isfinite(hit), hit, 0.0)                                  # the floor between features
    want = np.array([terrain.height_at(x, y) for x, y in pts])
    assert np.allclose(hit, want, atol=1e-6)
    assert terrain.height_at(-0.1, 0.0) == pytest.approx(0.32) and terrain.height_at(-8.0, 0.0) == 0.0
    assert 0.0 < terrain.max_height() <= 0.32


def test_the_terrain_scene_package():
    d = ROOT / "packages/scenes/rough_terrain_course"
    scene = json.loads((d / "scene.yaml").read_text())
    assert scene["terrain"]["mesh_prim"] == "/World/Environment/Terrain"
    usda = (d / "scene.usda").read_text()
    assert 'def Mesh "Terrain"' in usda and 'physics:approximation = "none"' in usda
    # the training ground's friction (Isaac Lab's terrain, Isaac Sim's policy examples) on the terrain and the floor
    assert scene["terrain"]["material"] == {"static_friction": 1.0, "dynamic_friction": 1.0, "restitution": 0.0}
    pytest.importorskip("pxr")
    from pxr import Usd, UsdShade

    stage = Usd.Stage.Open(str(d / "scene.usda"))
    # the steps and blocks are solid boxes (a foot inside a thin mesh shell stays stuck), the rough patch a mesh
    blocks = [p for p in stage.Traverse() if p.GetName().startswith("TerrainBlock")]
    assert len(blocks) == len(Terrain.from_doc(scene).boxes()) == 88 and blocks[0].GetTypeName() == "Cube"
    for p in ("/World/Environment/Terrain", "/World/Environment/FloorCollider", str(blocks[0].GetPath())):
        m, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(p)).ComputeBoundMaterial("physics")
        assert m and str(m.GetPath()) == "/World/Environment/GroundMaterial"
    # the terrain is free space in the occupancy map (the robot walks over it)
    import re

    head, data = (d / "map.pgm").read_bytes().split(b"255\n", 1)
    w, h = (int(v) for v in re.findall(rb"\d+", head)[1:3])
    meta = dict(line.split(": ", 1) for line in (d / "map.yaml").read_text().splitlines())
    res, (ox, oy) = float(meta["resolution"]), json.loads(meta["origin"])[:2]
    for x, y in [(-5.0, 0.0), (-0.1, 0.0), (4.0, 1.0)]:
        i, j = int((x - ox) / res), int((y - oy) / res)
        assert data[(h - 1 - j) * w + i] == 254


def test_lidar3d_pattern_cloud_and_ablation():
    """the 3D lidar's rays, its point cloud, and a run that switches it off (SENSORS_OFF)."""
    from robots_sim_contracts import lidar3d
    from robots_sim_contracts.audit import runtime_audit
    from robots_sim_contracts.packages import load_robot

    robot = load_robot("quadruped", ROOT / "packages")
    cfg = robot.doc["sensors"]["lidar3d"]
    d = lidar3d.directions(cfg)
    assert d.shape == (len(cfg["channels_deg"]) * cfg["beams"], 3) and np.allclose(np.linalg.norm(d, axis=1), 1.0)
    # channel 0 is the lowest (-30 deg); beam 60 of 120 looks straight ahead
    assert np.allclose(d[60], [math.cos(math.radians(-30)), 0.0, math.sin(math.radians(-30))], atol=1e-9)
    r = np.full(len(d), np.inf)
    r[60], r[61] = 2.0, 0.1                       # one return, one inside the minimum range
    pts = lidar3d.points(d, r, cfg["range_min"], cfg["range_max"])
    assert pts.shape == (1, 3) and np.allclose(pts[0], d[60] * 2.0)
    assert len(lidar3d.pack(pts)) == 12
    assert np.allclose(lidar3d.rotate(d[:1], 0, 0, math.pi / 2)[0, :2], [-d[0, 1], d[0, 0]], atol=1e-9)
    topics = [t["name"] for t in robot.provided_topics()]
    srv = [s["name"] for s in robot.services()]
    without = [t for t in topics if t != "/points"]
    assert runtime_audit(robot, topics, srv, set())["ok"]
    assert not runtime_audit(robot, without, srv, set())["ok"]
    assert runtime_audit(robot, without, srv, {"lidar3d"})["ok"]


def test_the_low_obstacle_is_scored_but_not_mapped():
    """the pallet is an obstacle of the scene (collisions are scored against it) and free space in the map."""
    import re

    d = ROOT / "packages/scenes/warehouse_low_obstacle"
    scene = json.loads((d / "scene.yaml").read_text())
    pallet = next(o for o in scene["obstacles"] if o["name"] == "LowPallet")
    assert pallet["unmapped"] and pallet["height"] == 0.35
    head, data = (d / "map.pgm").read_bytes().split(b"255\n", 1)
    w, h = (int(v) for v in re.findall(rb"\d+", head)[1:3])
    meta = dict(line.split(": ", 1) for line in (d / "map.yaml").read_text().splitlines())
    res, (ox, oy) = float(meta["resolution"]), json.loads(meta["origin"])[:2]
    i, j = int((pallet["center"][0] - ox) / res), int((pallet["center"][1] - oy) / res)
    assert data[(h - 1 - j) * w + i] == 254


def test_depth_frames_from_the_simulator_to_the_dataset():
    """the depth camera's frames (16-bit PNG millimetres) and the dataset's grey depth video."""
    import ast
    import io

    from PIL import Image

    from robots_sim_contracts.dataset import dataset_spec
    from robots_sim_contracts.packages import load_robot

    sys.path.insert(0, str(ROOT / "images/dataset"))
    from robots_sim_dataset.episode import depth_png_to_jpeg

    src = (ROOT / "images/sim/sim_app/sensors.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "depth_mm")
    ns: dict = {"np": np}
    exec(ast.get_source_segment(src, fn), ns)  # noqa: S102
    mm = ns["depth_mm"](np.array([[0.5, np.inf], [12.345, np.nan]], dtype=np.float32))
    assert mm.dtype == np.uint16 and mm.tolist() == [[500, 0], [12345, 0]]
    buf = io.BytesIO()
    Image.fromarray(np.array([[0, 5000], [10000, 20000]], dtype=np.uint16)).save(buf, format="PNG")
    grey = np.asarray(Image.open(io.BytesIO(depth_png_to_jpeg(buf.getvalue(), 10.0))).convert("L"), dtype=int)
    assert abs(grey[0, 1] - 128) <= 3 and grey[1, 0] >= 250 and grey[1, 1] >= 250
    spec = dataset_spec(load_robot("quadruped", ROOT / "packages").doc)
    depth = next(c for c in spec["cameras"] if c["key"] == "observation.images.front_depth")
    assert depth["topic"] == "/quadruped/camera/front/depth/image_raw/compressed" and depth["depth_max_m"] == 10.0


def test_lidar3d_points_are_heights_above_the_floor_in_base_link():
    from robots_sim_contracts.lidar3d import to_base_link

    yaw = math.pi / 2
    q = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    # the base at (1, 2) 0.65 m up, heading +y; a pallet top 0.35 m high, 1 m ahead of it
    p = to_base_link(np.array([[1.0, 3.0, 0.35]]), (1.0, 2.0, 0.65), q)
    assert np.allclose(p, [[1.0, 0.0, 0.35]], atol=1e-6)


def test_a_fleet_dataset_summary_names_its_features():
    """a model trained on a fleet export gets the dataset's cameras (it had none, and every episode failed)."""
    from robots_sim_contracts.dataset import features_summary

    s = features_summary({"observation.images.front": {"dtype": "video", "shape": [480, 640, 3]},
                          "observation.state": {"dtype": "float32", "shape": [2], "names": ["a.pos", "b.pos"]},
                          "action": {"dtype": "float32", "shape": [2], "names": ["a.pos", "b.pos"]},
                          "timestamp": {"dtype": "float32", "shape": [1]}})
    assert s["cameras"] == [{"key": "observation.images.front", "dtype": "video", "shape": [480, 640, 3]}]
    assert s["state"] == s["action"] == ["a.pos", "b.pos"]
