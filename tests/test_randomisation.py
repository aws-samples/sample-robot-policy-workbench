"""Robustness randomisation of a manipulation task (design §5.7): one spec for robots-sim and the Isaac Lab task."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "api"), str(ROOT / "images" / "sim" / "sim_app")]

from robots_sim_contracts import randomisation as rz  # noqa: E402
from robots_sim_contracts.geometry import quat_wxyz_to_rpy  # noqa: E402
from robots_sim_contracts.instances import make_instances  # noqa: E402
from robots_sim_contracts.packages import load_scene, load_task  # noqa: E402
from robots_sim_contracts.replay import apply_replay, replay_doc  # noqa: E402
from robots_sim_contracts.validate import Report, validate_task  # noqa: E402

PKG = ROOT / "packages"


def _lift():
    return load_task("lift_cube", PKG), load_scene("so101_table_lift", PKG)


def test_spec_scales_with_the_level():
    sp = rz.spec(_lift()[0].doc)
    assert sp["object_yaw_rad"] == 0.4 and sp["light_intensity"] == (0.5, 1.5)
    half = rz.scaled(sp, 0.5)
    assert half["object_yaw_rad"] == pytest.approx(0.2) and half["light_intensity"] == pytest.approx((0.75, 1.25))
    assert rz.scaled(sp, 0)["light_intensity"] == (1.0, 1.0) and rz.scaled(sp, 0)["camera_xyz_m"] == 0
    assert rz.spec({})["object_yaw_rad"] == 0.0


def test_problems():
    assert rz.problems({"randomisation": {"object_yaw_rad": 0.4, "light_intensity": [0.5, 1.5]}}) == []
    assert rz.problems({}) == []
    bad = rz.problems({"randomisation": {"object_yaw_rad": 5, "light_intensity": [1.2, 1.5], "colour": 1}})
    assert len(bad) == 3 and any("colour" in p for p in bad)
    assert rz.problems({"randomisation": [1]}) == ["randomisation must be a mapping"]


def test_validator_checks_the_spec(tmp_path):
    import shutil

    import yaml

    d = tmp_path / "tasks" / "lift_cube"
    shutil.copytree(PKG / "tasks" / "lift_cube", d)
    rep = Report()
    validate_task(rep, tmp_path, "lift_cube")
    assert not rep.errors, rep.errors
    doc = yaml.safe_load((d / "task.yaml").read_text())
    doc["randomisation"]["camera_rpy_rad"] = 2.0
    (d / "task.yaml").write_text(yaml.safe_dump(doc))
    rep = Report()
    validate_task(rep, tmp_path, "lift_cube")
    assert any("camera_rpy_rad" in str(e) for e in rep.errors)


def test_episodes_are_the_same_for_the_same_seed_and_level():
    task, scene = _lift()
    a = make_instances(task, scene, seed=7, count=4, level=1)
    b = make_instances(task, scene, seed=7, count=4, level=1)
    assert a == b
    assert len({i["randomisation"]["light_scale"] for i in a}) == 4
    assert make_instances(task, scene, seed=8, count=4, level=1) != a
    for i in a:
        r = i["randomisation"]
        assert 0.5 <= r["light_scale"] <= 1.5 and abs(r["object_yaw"]["Cube"]) <= 0.4


def test_level_zero_is_the_unrandomised_task_and_positions_do_not_depend_on_the_level():
    task, scene = _lift()
    plain = make_instances(task, scene, seed=7, count=3)
    zero = make_instances(task, scene, seed=7, count=3, level=0)
    full = make_instances(task, scene, seed=7, count=3, level=1)
    assert plain == zero and all("randomisation" not in i for i in zero)
    for p, f in zip(plain, full):
        assert p["objects"][0]["xyz"] == f["objects"][0]["xyz"]       # the object noise is the task's, not the level's
        yaw = quat_wxyz_to_rpy(*f["objects"][0]["quat_wxyz"])[2] - quat_wxyz_to_rpy(*p["objects"][0]["quat_wxyz"])[2]
        assert yaw == pytest.approx(f["randomisation"]["object_yaw"]["Cube"], abs=1e-4)


def test_a_task_without_a_spec_ignores_the_level():
    task, scene = load_task("pick_orange", PKG), load_scene("leisaac_kitchen_orange", PKG)
    assert make_instances(task, scene, seed=7, count=2, level=1) == make_instances(task, scene, seed=7, count=2)


def test_camera_offsets_are_deterministic_and_bounded():
    task, scene = _lift()
    r = make_instances(task, scene, seed=7, count=1, level=1)[0]["randomisation"]
    a = rz.camera_offsets(r, ["wrist", "front"])
    assert a == rz.camera_offsets(r, ["wrist", "front"]) and a["wrist"] != a["front"]
    for off in a.values():
        assert all(abs(v) <= 0.01 for v in off[:3]) and all(abs(v) <= 0.05 for v in off[3:])
    assert rz.camera_offsets(None, ["wrist"]) == {}


def test_simulator_camera_offset_moves_the_mount():
    from sensors import Camera

    cam = Camera({"name": "front", "width": 64, "height": 48, "hfov_deg": 60, "mount": [0.1, 0, 0.2, 0, 0, 0]}, "/World")
    t0, q0 = cam.offset_pose(None)
    t1, q1 = cam.offset_pose([0.01, 0, 0, 0, 0, 0.1])
    assert t1[0] == pytest.approx(t0[0] + 0.01) and q1 != q0
    assert cam.offset_pose([0] * 6) == (t0, pytest.approx(q0))


def test_yaw_quat_turns_about_world_z():
    q = rz.yaw_quat_wxyz([1, 0, 0, 0], 0.3)
    assert quat_wxyz_to_rpy(*q)[2] == pytest.approx(0.3)
    q2 = rz.yaw_quat_wxyz(q, -0.3)
    assert q2 == pytest.approx([1, 0, 0, 0], abs=1e-9)


def test_replay_places_objects_at_the_recorded_yaw():
    task, scene = _lift()
    doc = replay_doc(30, ["a"], [{"start": {"objects": {"Cube": [0.2, 0.0, 0.0125]}, "yaw": {"Cube": 0.25}},
                                  "action": [[1]]}])
    for level in (0, 1):
        out = apply_replay(make_instances(task, scene, seed=7, count=2, level=level), doc)
        for i in out:
            assert quat_wxyz_to_rpy(*i["objects"][0]["quat_wxyz"])[2] == pytest.approx(0.25, abs=1e-4)


def test_scripted_expert_closes_across_a_turned_cube():
    """The jaw lines up with a face of the cube at its yaw (the Isaac Lab task turns it at ROBOTS_SIM_RANDOMISATION)."""
    pytest.importorskip("pxr")
    usd = ROOT / "packages/robots/so101/fetched/so101_follower.usd"
    if not usd.exists():
        pytest.skip("so101 USD not fetched")
    import numpy as np

    sys.path.insert(0, str(ROOT / "images" / "rl" / "trainer"))
    from arm_kinematics import ArmChain, _pose_row, axis
    from scripted_lift import LIFT, ScriptedLift

    ch = ArmChain.from_usd(usd)
    root = _pose_row((0, 0, -0.03008), (math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)))
    start = np.array([0.0, -0.6, 0.8, 0.6, 0.0, 0.0])
    yaws = np.linspace(-0.4, 0.4, 9)
    n = len(yaws)
    cubes = np.tile([0.23, 0.0, 0.0125], (n, 1))
    ctl = ScriptedLift(ch, ch.joints[:5], start, 0.5, dt=1 / 30)
    q = np.tile(start, (n, 1))
    R = np.broadcast_to(root, (n, 4, 4))
    err = np.full(n, np.nan)
    for _ in range(180):
        arm, _ = ctl.act(q, R, cubes, yaws)
        q[:, :5] = start[:5] + 0.5 * arm
        closing = (ctl.phase >= 2) & np.isnan(err)
        x = axis(ch.fk(q, R)["gripper"], 0)
        d = np.arctan2(x[:, 1], x[:, 0]) - yaws
        e = np.abs(np.arctan2(np.sin(4 * d), np.cos(4 * d)) / 4)     # distance to the nearest face direction
        err[closing] = e[closing]
    assert (ctl.phase == LIFT).all()
    assert np.nanmax(err) < 0.1, err.round(3)


def test_run_and_training_take_a_level():
    from robots_sim_api import runs

    assert runs.ALLOWED_PARAMS["RANDOMISATION"]("0.5") == "0.5"
    with pytest.raises(ValueError):
        runs.ALLOWED_PARAMS["RANDOMISATION"]("3")


def test_isaac_lab_env_configs_do_not_shadow_their_imports():
    """The env configs only run inside Isaac Lab: a local name that hides an imported function (``spec``, a robot
    spec, once hid ``randomisation.spec``) fails only on the GPU. Check it here."""
    import ast

    for path in (ROOT / "images" / "rl" / "rl_envs").rglob("env_cfg.py"):
        tree = ast.parse(path.read_text())
        imported = {(a.asname or a.name).split(".")[0] for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
                    for a in n.names}
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            bound = {t.id for n in ast.walk(fn) if isinstance(n, (ast.Assign, ast.For, ast.With, ast.AnnAssign))
                     for t in ast.walk(n) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)}
            assert not bound & imported, f"{path.relative_to(ROOT)}:{fn.name} rebinds {sorted(bound & imported)}"
