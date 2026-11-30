"""The GPU-free practice world (design §3.8): MuJoCo physics on the scene's obstacles behind the stand-in driver,
and the fleet's scorer on its ground truth."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "images" / "control")]

pytest.importorskip("mujoco")

from robots_sim_contracts.instances import make_instances  # noqa: E402
from robots_sim_contracts.packages import load_robot, load_scene, load_task  # noqa: E402
from robots_sim_control.episodes import episode_events, score  # noqa: E402
from robots_sim_control.kinematic_robot import GroundTruth, OccupancyMap  # noqa: E402
from robots_sim_control.mujoco_world import MujocoWorld, footprint_box  # noqa: E402

PKG = ROOT / "packages"


def _world(x=-10.0, y=0.0, yaw=0.0):
    robot, scene = load_robot("rover", PKG), load_scene("warehouse_demo", PKG)
    return robot, scene, MujocoWorld(scene.doc, robot.doc, x, y, yaw)


def test_footprint_box_follows_the_polygon():
    assert footprint_box({"polygon": [[0.14, 0.26], [0.14, -0.26], [-0.61, -0.26], [-0.61, 0.26]]}) == \
        pytest.approx((-0.235, 0.0, 0.375, 0.26))
    assert footprint_box({"radius": 0.3}) == (0.0, 0.0, 0.3, 0.3)


def test_lidar_matches_the_scene_map():
    robot, scene, w = _world()
    a = w.raycast(-10.0, 0.0, 0.25, 0.0, 360, 0.1, 20.0)
    b = OccupancyMap(scene).raycast(-10.0, 0.0, 0.0, 360, 0.1, 20.0)
    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 300
    assert np.median(np.abs(a[both] - b[both])) < 0.05        # the map is the obstacles rasterised at its resolution


def test_a_wall_stops_the_robot_and_acceleration_is_limited():
    _, _, w = _world()
    w.step(1.0, 0.0, 0.05)
    assert 0.0 < w.velocity()[0] < 0.5                      # no instant speed (2 m/s^2 default)
    for _ in range(500):
        w.step(1.0, 0.0, 0.02)
    x, y, _ = w.pose()
    assert w.touching() and x == pytest.approx(-7.14, abs=0.03) and abs(y) < 0.05   # RackB's face, front overhang 0.14 m
    assert abs(w.velocity()[0]) < 0.05


def _plan(scene, start, goal, cell=0.2, inflate=0.75):
    """A* on the scene's map, obstacles inflated by the rover's reach: the path a planner would give the stack."""
    import heapq

    occ = OccupancyMap(scene)
    xs = np.arange(occ.ox, occ.ox + occ.w * occ.res, cell)
    ys = np.arange(occ.oy, occ.oy + occ.h * occ.res, cell)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    blocked = occ.occupied(gx, gy)
    k = int(math.ceil(inflate / cell))
    grown = blocked.copy()
    for di in range(-k, k + 1):
        for dj in range(-k, k + 1):
            if di * di + dj * dj <= k * k:
                grown |= np.roll(np.roll(blocked, di, 0), dj, 1)
    idx = lambda x, y: (int(round((x - xs[0]) / cell)), int(round((y - ys[0]) / cell)))  # noqa: E731
    s, g = idx(*start), idx(*goal)
    grown[s] = grown[g] = False
    came, cost, q = {s: None}, {s: 0.0}, [(0.0, s)]
    while q:
        _, c = heapq.heappop(q)
        if c == g:
            break
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            n = (c[0] + d[0], c[1] + d[1])
            if not (0 <= n[0] < len(xs) and 0 <= n[1] < len(ys)) or grown[n]:
                continue
            nc = cost[c] + math.hypot(*d)
            if nc < cost.get(n, math.inf):
                cost[n], came[n] = nc, c
                heapq.heappush(q, (nc + math.hypot(n[0] - g[0], n[1] - g[1]), n))
    path, c = [], g
    while c is not None:
        path.append({"x": float(xs[c[0]]), "y": float(ys[c[1]])})
        c = came.get(c)
    return path[::-1][1::3] + [{"x": goal[0], "y": goal[1]}]


def _drive(w, waypoints, truth, t0=1000.0, dt=0.02, limit_s=300.0, scene=None):
    """A planner and pure pursuit standing in for a control stack: what Nav2 would send on /cmd_vel."""
    t = t0
    for wp in waypoints:
        x, y, _ = w.pose()
        for p in (_plan(scene, (x, y), (wp["x"], wp["y"])) if scene is not None else [wp]):
            while t - t0 < limit_s:
                x, y, yaw = w.pose()
                dx, dy = p["x"] - x, p["y"] - y
                if math.hypot(dx, dy) < 0.15:
                    break
                err = math.atan2(math.sin(math.atan2(dy, dx) - yaw), math.cos(math.atan2(dy, dx) - yaw))
                v = 0.6 if abs(err) < 0.4 else 0.0
                w.step(v, max(-1.5, min(1.5, 2.5 * err)), dt)
                t += dt
                truth.sample(t, *w.pose(), w.velocity()[0])
    return t


def test_the_fleet_scorer_scores_a_practice_world_episode(tmp_path):
    robot, scene = load_robot("rover", PKG), load_scene("warehouse_demo", PKG)
    inst = make_instances(load_task("waypoint_nav", PKG), scene, seed=7, count=1)[0]
    s = inst["start"]
    w = MujocoWorld(scene.doc, robot.doc, s["x"], s["y"], s["yaw"])
    ev = tmp_path / "events.jsonl"
    truth = GroundTruth(ev, robot.doc, scene.doc)
    t1 = _drive(w, inst["waypoints"], truth, scene=scene)
    truth.close()
    verdict = score(ev, inst, 1000.0, t1, {"status": "done"})
    assert verdict["success"], json.dumps(verdict)[:600]
    # the same events outside the episode window are not the episode's
    assert len(episode_events(ev, 0.0, 999.0)) == 2


def test_driving_into_an_obstacle_is_a_collision_for_the_scorer(tmp_path):
    robot, scene, w = _world()
    ev = tmp_path / "events.jsonl"
    truth = GroundTruth(ev, robot.doc, scene.doc)
    t = 1000.0
    for _ in range(400):
        w.step(1.0, 0.0, 0.02)
        t += 0.02
        truth.sample(t, *w.pose(), w.velocity()[0])
    truth.close()
    kinds = [json.loads(line).get("kind") for line in ev.read_text().splitlines()]
    assert kinds.count("collision") == 1
