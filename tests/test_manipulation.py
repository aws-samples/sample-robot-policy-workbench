"""Manipulation: external assets, the arm robot package, table-top instances, object-in-container scoring, the
LeRobot joint-unit mapping and joint-trajectory playback (no Isaac Sim, no ROS)."""
from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "packages"
sys.path.insert(0, str(ROOT / "images" / "sim" / "sim_app"))

from robots_sim_contracts import assets  # noqa: E402
from robots_sim_contracts.instances import make_instances  # noqa: E402
from robots_sim_contracts.packages import PackageError, compatible_controllers, load_controller, load_robot, load_scene, load_task  # noqa: E402
from robots_sim_contracts.scoring import items_in_container, score_episode  # noqa: E402
from robots_sim_contracts.validate import expected_robot_io  # noqa: E402


# ----------------------------------------------------------------------------- assets.yaml

def _pkg_with_asset(tmp: Path, data: bytes, name: str, unzip: bool = False, sha: str | None = None) -> Path:
    pkg = tmp / "pkg"
    pkg.mkdir()
    src = tmp / name
    src.write_bytes(data)
    (pkg / "assets.yaml").write_text(
        "assets:\n"
        f"  - {{url: '{src.as_uri()}', sha256: '{sha or hashlib.sha256(data).hexdigest()}', dest: fetched/,"
        f" unzip: {str(unzip).lower()}}}\n")
    return pkg


def test_fetch_verifies_installs_and_is_idempotent(tmp_path):
    pkg = _pkg_with_asset(tmp_path, b"usd bytes", "arm.usd")
    assert not assets.is_fetched(pkg)
    assert assets.is_external(pkg, "fetched/arm.usd") and not assets.is_external(pkg, "usd/arm.usd")
    assert assets.fetch(pkg, tmp_path / "cache", log=lambda *_: None) == 1
    assert (pkg / "fetched" / "arm.usd").read_bytes() == b"usd bytes" and assets.is_fetched(pkg)
    assert assets.fetch(pkg, tmp_path / "cache", log=lambda *_: None) == 0


def test_fetch_unzips_and_rejects_a_wrong_hash(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("scene/scene.usd", "#usda 1.0\n")
    pkg = _pkg_with_asset(tmp_path, buf.getvalue(), "scene.zip", unzip=True)
    assets.fetch(pkg, tmp_path / "cache", log=lambda *_: None)
    assert (pkg / "fetched" / "scene" / "scene.usd").exists()
    bad = tmp_path / "bad"
    bad.mkdir()
    pkg2 = _pkg_with_asset(bad, b"tampered", "x.usd", sha="a" * 64)
    with pytest.raises(PackageError, match="does not match"):
        assets.fetch(pkg2, bad / "cache", log=lambda *_: None)


def test_identical_files_under_two_names_are_both_installed(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    data, sha = b"same statistics", hashlib.sha256(b"same statistics").hexdigest()
    for name in ("pre.safetensors", "post.safetensors"):
        (tmp_path / name).write_bytes(data)
    (pkg / "assets.yaml").write_text("assets:\n" + "".join(
        f"  - {{url: '{(tmp_path / n).as_uri()}', sha256: '{sha}', dest: fetched/}}\n" for n in ("pre.safetensors", "post.safetensors")))
    assert assets.fetch(pkg, tmp_path / "cache", log=lambda *_: None) == 2
    assert {p.name for p in (pkg / "fetched").iterdir() if not p.name.startswith(".")} == {"pre.safetensors", "post.safetensors"}
    assert assets.is_fetched(pkg)


def test_assets_must_stay_in_fetched(tmp_path):
    (tmp_path / "assets.yaml").write_text(f"assets:\n  - {{url: 'file:///x', sha256: '{'b' * 64}', dest: usd/}}\n")
    with pytest.raises(PackageError, match="fetched/"):
        assets.declared_assets(tmp_path)


# ----------------------------------------------------------------------------- packages

def test_arm_package_contract_matches_the_simulator():
    r = load_robot("so101", PKG)
    assert r.is_arm
    exp = expected_robot_io(r.doc)
    assert {x["name"] for x in r.provided_topics()} == exp["provides"]
    assert {x["name"] for x in r.consumed_topics()} == {"/so101/joint_trajectory"} == exp["consumes"]
    assert "/odom" not in exp["provides"]


def test_vla_stack_is_offered_only_to_its_robot():
    docs = [load_controller(n, PKG).doc for n in ("smolvla", "nav2_waypoints")]
    so101 = load_robot("so101", PKG).doc
    assert compatible_controllers(so101, docs) == ["smolvla"]
    other_arm = {**so101, "name": "another_arm"}
    assert compatible_controllers(other_arm, docs) == []


def test_manipulation_instances_are_seeded_and_bounded():
    task, scene = load_task("pick_orange", PKG), load_scene("leisaac_kitchen_orange", PKG)
    a = make_instances(task, scene, seed=7, count=3)
    b = make_instances(task, scene, seed=7, count=3)
    assert a == b and a[0]["objects"] != a[1]["objects"]
    nominal = {o["name"]: o["pose"]["xyz"] for o in scene.objects}
    for inst in a:
        assert inst["kind"] == "manipulation" and inst["instruction"] == "Grab orange and place into plate"
        for o in inst["objects"]:
            dx, dy = (o["xyz"][i] - nominal[o["name"]][i] for i in (0, 1))
            assert abs(dx) <= 0.03 + 1e-9 and abs(dy) <= 0.03 + 1e-9 and o["xyz"][2] == nominal[o["name"]][2]


# ----------------------------------------------------------------------------- scoring

SPEC = {"items": ["A", "B"], "container": "P", "container_xy_m": 0.10, "container_z_m": 0.07, "require_rest_pose": True}
REST = {"j1": 0, "j2": -100}


def _sample(t, a, b, joints):
    return {"type": "objects", "episode": "e", "t": t, "objects": {"A": a, "B": b, "P": [0, 0, 0.9]},
            "joints_deg": joints}


def _inst():
    return {"kind": "manipulation", "success_spec": SPEC, "timeout_s": 60, "rest_pose_deg": REST, "rest_tolerance_deg": 30}


def test_items_in_container_uses_xy_and_z_tolerances():
    s = _sample(0, [0.05, -0.09, 0.95], [0.11, 0, 0.9], {})
    assert items_in_container(s, SPEC) == ["A"]
    assert items_in_container(_sample(0, [0, 0, 1.0], [0, 0, 0.9], {}), SPEC) == ["B"]       # A 10 cm above


def test_success_needs_all_items_and_the_rest_pose():
    away = {"j1": 0, "j2": 0}
    rest = {"j1": 10, "j2": -95}
    ev = [{"type": "episode_start", "episode": "e", "t": 0.0},
          _sample(1, [0.5, 0, 0.9], [0.5, 0, 0.9], away),
          _sample(2, [0.02, 0, 0.92], [0.5, 0, 0.9], away),
          _sample(3, [0.02, 0, 0.92], [0.03, 0.01, 0.92], away),
          _sample(4, [0.02, 0, 0.92], [0.03, 0.01, 0.92], rest),
          {"type": "episode_end", "episode": "e", "t": 5.0}]
    v = score_episode(ev, _inst())
    assert v["success"] and v["durationS"] == 4.0 and v["itemsInContainer"] == 2 and v["endedAtRest"]
    v = score_episode(ev[:4] + [ev[-1]], _inst())
    assert not v["success"] and "rest pose" in v["failureReason"] and v["itemsPeak"] == 2
    v = score_episode(ev[:3] + [ev[-1]], _inst())
    assert not v["success"] and v["itemsInContainer"] == 1 and v["itemsEverInContainer"] == ["A"]


# ----------------------------------------------------------------------------- arm control + adapter (pure parts)

def test_motor_unit_mapping_matches_leisaac_formula():
    # LeIsaac convert_leisaac_action_to_lerobot: motor = (deg - jmin) / (jmax - jmin) * (mmax - mmin) + mmin
    r = load_robot("so101", PKG)
    mu = r.doc["base"]["motor_units"]
    deg = {"shoulder_pan": 0.0, "shoulder_lift": -100.0, "elbow_flex": 90.0, "wrist_flex": 50.0, "wrist_roll": 0.0,
           "gripper": -10.0}
    want = {"shoulder_pan": 0.0, "shoulder_lift": -100.0, "elbow_flex": 100.0, "wrist_flex": 52.63, "wrist_roll": 0.0,
            "gripper": 0.0}
    for j, d in deg.items():
        (j0, j1), (m0, m1) = mu[j]["joint_deg"], mu[j]["motor"]
        assert (d - j0) / (j1 - j0) * (m1 - m0) + m0 == pytest.approx(want[j], abs=0.01)


def test_trajectory_player_one_point_per_step_then_hold():
    from adapters import JointTrajectoryPlayer

    p = JointTrajectoryPlayer(2, max_points=4)
    assert not p.load(np.zeros((5, 2))) and not p.load(np.zeros((2, 3))) and not p.load([[np.nan, 0]])
    assert p.load([[1, 1], [2, 2]])
    assert p.next_target().tolist() == [1, 1] and p.playing
    assert p.next_target().tolist() == [2, 2] and not p.playing
    assert p.next_target() is None                      # hold the last target
    p.load([[3, 3], [4, 4]])
    p.load([[9, 9]])                                    # a new trajectory replaces the one playing
    assert p.next_target().tolist() == [9, 9]
