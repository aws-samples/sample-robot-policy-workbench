"""Offline tests: packages load and validate, instances are reproducible, the scorer and audits behave."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from robots_sim_contracts import audit
from robots_sim_contracts.geometry import clearance, footprint_points, quat_wxyz_to_rpy, rpy_to_quat_wxyz
from robots_sim_contracts.instances import make_instances
from robots_sim_contracts.packages import (PackageError, check_compatible, full_catalog, load_controller, load_robot,
                                           load_scene, load_task)
from robots_sim_contracts.scoring import score_episode
from robots_sim_contracts.stats import aggregate, wilson

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "packages"


@pytest.mark.parametrize("name", ["rover", "quadruped"])
def test_robot_packages_load(name):
    r = load_robot(name, PKG)
    assert r.ns == name
    assert any(t["name"] == "/cmd_vel" for t in r.consumed_topics())
    assert any(t["name"] == "/scan" for t in r.provided_topics())
    for t in load_task("waypoint_nav", PKG), load_task("inspection", PKG):
        check_compatible(r, t)


def test_missing_package_is_a_clear_error():
    with pytest.raises(PackageError):
        load_robot("does_not_exist", PKG)


def test_catalog_lists_control_stacks_per_robot():
    cat = full_catalog(PKG)
    robots = {r["name"]: r for r in cat["robots"]}
    assert set(robots) == {"rover", "quadruped", "go2", "h1", "so101", "sprout"}
    for name in ("rover", "quadruped", "go2", "h1", "sprout"):
        assert set(robots[name]["control_stacks"]) == {"nav2_waypoints", "fm_agent", "component"}
    assert robots["so101"]["control_stacks"] == ["component", "policy_server", "replay", "smolvla"]
    for r in robots.values():
        assert r["contract"]["robot_io"]["provides"]
    assert {c["name"] for c in cat["controllers"]} == {"nav2_waypoints", "fm_agent", "smolvla", "replay", "policy_server", "component"}
    assert load_controller("fm_agent", PKG).doc["uses_llm"] is True


def test_scene_map_matches_manifest():
    scene = load_scene("warehouse_demo", PKG)
    pgm = (scene.dir / "map.pgm").read_bytes()
    assert pgm.startswith(b"P5\n")
    # every named location and spawn is in free space, clear of every obstacle by > 0.5 m
    for name, loc in {**scene.doc["locations"], **scene.doc["spawns"]}.items():
        d, ob = clearance(loc["x"], loc["y"], 0.0, [(0.0, 0.0)], scene.doc["obstacles"])
        assert d > 0.5, (name, ob, d)


def test_instances_are_reproducible_and_valid():
    task, scene = load_task("waypoint_nav", PKG), load_scene("warehouse_demo", PKG)
    a = make_instances(task, scene, seed=7, count=4)
    b = make_instances(task, scene, seed=7, count=4)
    assert a == b
    assert len({tuple(w["name"] for w in i["waypoints"]) for i in a}) > 1   # instances differ from each other
    for inst in a:
        assert len(inst["waypoints"]) == 3
        assert all(w["name"] in inst["instruction"] for w in inst["waypoints"])
    insp = make_instances(load_task("inspection", PKG), scene, seed=1, count=1)[0]
    assert insp["waypoints"][-1]["name"] == "dock" and "heading" in insp["instruction"]


def _trace(points, ep="ep-001", incidents=()):
    ev = [{"type": "episode_start", "episode": ep, "t": 0.0}]
    for i, (x, y, yaw) in enumerate(points):
        ev.append({"type": "pose", "episode": ep, "t": float(i), "x": x, "y": y, "z": 0.0, "yaw": yaw, "roll": 0, "pitch": 0,
                   "v": 0.5, "clearance": 1.0})
    ev += list(incidents)
    ev.append({"type": "episode_end", "episode": ep, "t": float(len(points))})
    return ev


INSTANCE = {"waypoints": [{"name": "a", "x": 1.0, "y": 0.0, "yaw": 0.0}, {"name": "b", "x": 2.0, "y": 0.0, "yaw": math.pi / 2}],
            "timeout_s": 100.0,
            "success_spec": {"waypoint_tolerance_m": 0.3, "ordered": True, "heading_tolerance_rad": None, "max_collisions": 0,
                             "allow_fall": False}}


def test_score_success_and_claim_consistency():
    v = score_episode(_trace([(0, 0, 0), (1, 0, 0), (2, 0, 0)]), INSTANCE, claim={"status": "done"})
    assert v["success"] and v["waypointsReached"] == 2 and v["claimConsistent"] is True
    assert v["pathLengthM"] == 2.0


def test_score_order_heading_collision_fall():
    # wrong order: b visited first doesn't count until a is reached
    v = score_episode(_trace([(0, 0, 0), (2, 0, 0), (1, 0, 0)]), INSTANCE, claim={"status": "done"})
    assert not v["success"] and v["waypointsReached"] == 1 and v["claimConsistent"] is False
    heading = {**INSTANCE, "success_spec": {**INSTANCE["success_spec"], "heading_tolerance_rad": 0.3}}
    assert not score_episode(_trace([(0, 0, 0), (1, 0, 0), (2, 0, 0)]), heading)["success"]
    assert score_episode(_trace([(0, 0, 0), (1, 0, 0), (2, 0, math.pi / 2)]), heading)["success"]
    col = [{"type": "incident", "episode": "ep-001", "t": 1.5, "kind": "collision", "obstacle": "RackB"}]
    v = score_episode(_trace([(0, 0, 0), (1, 0, 0), (2, 0, 0)], incidents=col), INSTANCE)
    assert not v["success"] and "RackB" in v["failureReason"]
    fall = [{"type": "incident", "episode": "ep-001", "t": 1.0, "kind": "fall"}]
    assert "fall" in score_episode(_trace([(0, 0, 0), (1, 0, 0), (2, 0, 0)], incidents=fall), INSTANCE)["failureReason"]
    assert score_episode([], INSTANCE)["failureReason"].startswith("no ground-truth")


def test_footprint_clearance_uses_orientation():
    outline = footprint_points({"polygon": [[0.5, 0.1], [0.5, -0.1], [-0.5, -0.1], [-0.5, 0.1]]})
    wall = [{"name": "W", "center": [0.0, 1.0], "size": [10.0, 0.2]}]
    d_along, _ = clearance(0.0, 0.0, 0.0, outline, wall)
    d_across, _ = clearance(0.0, 0.0, math.pi / 2, outline, wall)
    assert d_along == pytest.approx(0.8, abs=0.03)
    assert d_across == pytest.approx(0.4, abs=0.03)


def test_quaternion_roundtrip():
    r, p, y = quat_wxyz_to_rpy(*rpy_to_quat_wxyz(0.1, -0.2, 2.5))
    assert (r, p, y) == pytest.approx((0.1, -0.2, 2.5))


def test_stats():
    lo, hi = wilson(8, 10)
    assert 0.49 < lo < 0.5 and 0.94 < hi < 0.95
    agg = aggregate([{"success": True, "durationS": 10}, {"success": False, "collisions": 1}, None])
    assert agg["episodes"] == 2 and agg["successRate"] == 0.5 and agg["collisions"] == 1


def test_runtime_audit_flags_leaks_and_gaps():
    r = load_robot("rover", PKG)
    topics = [t["name"] for t in r.provided_topics()]
    services = [s["name"] for s in r.services()]
    assert audit.runtime_audit(r, topics, services)["ok"]
    bad = audit.runtime_audit(r, topics[1:], services + ["/get_entity_state"])
    assert not bad["ok"] and bad["missing_topics"] == [topics[0]] and bad["forbidden_visible"] == ["/get_entity_state"]


def test_static_audit(tmp_path):
    (tmp_path / "ok.py").write_text("import rclpy\n")
    assert audit.static_audit(tmp_path)["ok"]
    (tmp_path / "bad.py").write_text("from isaacsim import foo\nopen('/trace/events.jsonl')\n")
    res = audit.static_audit(tmp_path)
    assert not res["ok"] and {f["line"] for f in res["findings"]} == {1, 2}


def test_session_scoring_is_safety_only():
    session = {**INSTANCE, "waypoints": [], "interactive": True}
    v = score_episode(_trace([(0, 0, 0), (1, 0, 0)]), session)
    assert v["success"] and v["mode"] == "session"
    col = [{"type": "incident", "episode": "ep-001", "t": 1.0, "kind": "collision", "obstacle": "RackB"}]
    assert not score_episode(_trace([(0, 0, 0)], incidents=col), session)["success"]
    from robots_sim_contracts.scoring import visited_locations
    # a session's claim is not about an outcome: neither the idle timeout ("stopped") nor the operator ending it
    # ("done", even after a collision) counts as a claim contradicting ground truth
    idle = score_episode(_trace([(0, 0, 0), (1, 0, 0)]), session, claim={"status": "stopped"})
    ended = score_episode(_trace([(0, 0, 0)], incidents=col), session, claim={"status": "done"})
    assert idle["claimConsistent"] is None and ended["claimConsistent"] is None
    assert aggregate([idle, ended])["claimInconsistencies"] == 0

    poses = [{"t": 1.0, "x": 0.0, "y": 0.0}, {"t": 2.0, "x": 5.0, "y": 0.1}]
    assert [v["name"] for v in visited_locations(poses, {"a": {"x": 5, "y": 0}, "b": {"x": 0, "y": 0}, "c": {"x": 9, "y": 9}}, 0.5)] == ["b", "a"]


def test_chat_task_instance():
    inst = make_instances(load_task("operator_chat", PKG), load_scene("warehouse_demo", PKG), seed=1, count=1)[0]
    assert inst["interactive"] and inst["waypoints"] == [] and inst["idle_timeout_s"] == 900
