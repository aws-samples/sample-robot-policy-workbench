"""Standalone control stack (design §3.8): the episode driver, the kinematic stand-in robot's map and lidar,
the bridge's discovery range, the arm64 host family and the run's CONTROL_HOST."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from robots_sim_contracts import bridge
from robots_sim_contracts.hosts import control_host, host_problems
from robots_sim_contracts.packages import load_controller, load_robot, load_scene

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "packages"


# ---------------------------------------------------------------------------------------------- the episode driver
class FakeControl:
    """The supervisor's HTTP API, as the episode driver sees it."""

    def __init__(self, claim_after: int = 2, token: str = "tok"):
        self.calls, self.claim_after, self.token, self.polls = [], claim_after, token, 0

    def serve(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _ok(self):
                if self.headers.get("Authorization") != f"Bearer {fake.token}":
                    self._send(401, {"error": "unauthorised"})
                    return False
                return True

            def do_GET(self):  # noqa: N802
                if not self._ok():
                    return
                fake.calls.append(("GET", self.path, None))
                if self.path == "/healthz":
                    return self._send(200, {"ready": True, "robot": "rover", "bridge": {"enabled": True}})
                if self.path == "/audit":
                    return self._send(200, {"ok": False, "runtime": {"ok": False, "missing_topics": ["/clock"],
                                                                     "missing_services": [], "forbidden_visible": []},
                                            "static": {"ok": True}})
                if self.path == "/episode/status":
                    fake.polls += 1
                    claim = {"status": "done"} if fake.polls > fake.claim_after else None
                    return self._send(200, {"ready": True, "running": True, "claim": claim})
                self._send(404, {})

            def do_POST(self):  # noqa: N802
                if not self._ok():
                    return
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                fake.calls.append(("POST", self.path, body))
                if self.path == "/episode/start":
                    fake.polls = 0
                    return self._send(200, {"started": True, "localised": True})
                if self.path == "/episode/stop":
                    return self._send(200, {"claim": {"status": "done"}, "files": {"video": "/x/camera.mp4"}})
                if self.path == "/episode/upload":
                    return self._send(200, {"episode": body.get("episode_id"), "artifacts": {}})
                self._send(404, {})

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv


def test_episode_driver_runs_task_instances(tmp_path):
    from robots_sim_control import episodes

    fake = FakeControl()
    srv = fake.serve()
    out = tmp_path / "summary.json"
    try:
        rc = episodes.main(["--url", f"http://127.0.0.1:{srv.server_address[1]}", "--token", "tok", "--packages", str(PKG),
                            "--task", "waypoint_nav", "--scene", "warehouse_demo", "--seed", "7", "--count", "2",
                            "--out", str(out)])
    finally:
        srv.shutdown()
    summary = json.loads(out.read_text())
    assert rc == 0 and summary["done"] == 2 and [e["episode"] for e in summary["episodes"]] == ["ep-001", "ep-002"]
    assert summary["audit"]["missing_topics"] == ["/clock"]            # a real robot has no /clock: reported only
    starts = [b["instance"]["start"] for m, p, b in fake.calls if p == "/episode/start"]
    assert starts[0] is not None and starts[1] is None                 # only the first episode sets the start pose
    paths = [p for m, p, b in fake.calls if m == "POST"]
    assert paths == ["/episode/start", "/episode/stop", "/episode/upload"] * 2


def test_episode_driver_refuses_ground_truth_and_bad_token():
    from robots_sim_control import episodes

    fake = FakeControl(token="right")
    srv = fake.serve()
    try:
        with pytest.raises(SystemExit, match="401"):
            episodes.wait_ready(episodes.Control(f"http://127.0.0.1:{srv.server_address[1]}", "wrong"), 5)
    finally:
        srv.shutdown()

    class Ctl:
        def call(self, *a, **k):
            return 200, {"runtime": {"forbidden_visible": ["/ground_truth/pose"]}, "static": {"ok": True}}

    with pytest.raises(SystemExit, match="forbidden"):
        episodes.audit(Ctl())


def test_plan_starts():
    from robots_sim_control.episodes import plan_starts

    inst = [{"start": {"x": 1}}, {"start": {"x": 2}}]
    assert [i["start"] for i in plan_starts(inst, "first")] == [{"x": 1}, None]
    assert [i["start"] for i in plan_starts(inst, "always")] == [{"x": 1}, {"x": 2}]
    assert [i["start"] for i in plan_starts(inst, "never")] == [None, None]


# ---------------------------------------------------------------------------------------------- kinematic robot
def test_kinematic_robot_map_and_lidar():
    from robots_sim_control.kinematic_robot import OccupancyMap

    scene = load_scene("warehouse_demo", PKG)
    world = OccupancyMap(scene)
    dock = scene.doc["spawns"]["dock"]
    assert not world.occupied(dock["x"], dock["y"])               # spawns are free space
    assert world.occupied(100.0, 100.0)                           # off the map is a wall
    lidar = load_robot("rover", PKG).doc["sensors"]["lidar"]
    r = world.raycast(dock["x"], dock["y"], dock["yaw"], int(lidar["beams"]), lidar["range_min"], lidar["range_max"])
    hits = r[np.isfinite(r)]
    assert r.shape == (360,) and len(hits) > 300 and (hits >= lidar["range_min"]).all()
    # the hall is 24 m wide, the dock 2.5 m from its west wall: looking back (beam 0 = yaw - pi) hits it within 3 m
    assert r[0] < 3.0 and r[180] > r[0]


# ---------------------------------------------------------------------------------------------- bridge + hosts
def test_bridge_discovery_range():
    c = load_robot("rover", PKG).contract
    assert bridge.discovery_range({}) == "LOCALHOST"
    assert bridge.discovery_range({"DDS_PROFILE": "lan"}) == "SUBNET"
    assert bridge.discovery_range({"BRIDGE_DISCOVERY_RANGE": "localhost", "DDS_PROFILE": "lan"}) == "LOCALHOST"
    with pytest.raises(ValueError):
        bridge.discovery_range({"BRIDGE_DISCOVERY_RANGE": "everywhere"})
    cfg = bridge.bridge_config(c, "robot", domain=0, listen="tcp/0.0.0.0:7447", discovery_range="SUBNET")
    assert cfg["plugins"]["ros2dds"]["ros_automatic_discovery_range"] == "SUBNET"


def test_arm64_host_family():
    nav = load_controller("nav2_waypoints", PKG).doc
    vla = load_controller("smolvla", PKG).doc
    assert control_host(nav)["family"] == "cpu" and control_host(nav, "arm64")["arch"] == "arm64"
    assert host_problems(nav, "arm64") == []
    assert any("GPU" in p for p in host_problems(vla, "arm64"))         # no VLA on the CPU image


def test_run_param_control_host(monkeypatch):
    from fixture_packages import TREE

    monkeypatch.setenv("PACKAGES_DIR", str(TREE))
    from robots_sim_api import catalog
    from robots_sim_api.router import ApiError
    from robots_sim_api.runs import _validate

    catalog._CACHE.update(at=0.0, data=None)
    base = {"robot": "rover", "scene": "warehouse_demo", "task": "waypoint_nav", "controller": "nav2_waypoints"}
    assert _validate({**base, "params": {"CONTROL_HOST": "arm64"}})["params"] == {"CONTROL_HOST": "arm64"}
    with pytest.raises(ApiError, match="CONTROL_HOST"):
        _validate({**base, "params": {"CONTROL_HOST": "tpu"}})
    arm = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "controller": "smolvla"}
    with pytest.raises(ApiError, match="GPU"):
        _validate({**arm, "params": {"CONTROL_HOST": "arm64"}})
