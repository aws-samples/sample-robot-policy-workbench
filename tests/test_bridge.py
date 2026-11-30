"""Plane-1 bridge (design §3.8): the zenoh-bridge-ros2dds allow-lists are exactly a robot's contract, in the right
direction per side; credentials and connection settings; the per-run package fetch both sides use.

An end-to-end check with the real bridge binary (two DDS domains joined only by the two bridges) runs only when
ZENOH_BRIDGE_BIN points at the binary and the cyclonedds Python package is installed (see test_bridge_binary_*)."""
from __future__ import annotations

import json
import re
import stat
from pathlib import Path

import pytest

from robots_sim_contracts import bridge
from robots_sim_contracts.fetch import fetch_run_packages, sync_prefix
from robots_sim_contracts.packages import load_robot

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "packages"
ROBOTS = ["rover", "quadruped", "so101"]


def _names(entries):
    """The allow entries back to interface names (they are escaped exact names)."""
    return sorted(re.sub(r"\\(.)", r"\1", e) for e in entries)


@pytest.mark.parametrize("name", ROBOTS)
def test_allow_lists_are_the_contract_in_both_directions(name):
    robot = load_robot(name, PKG)
    provides = sorted(t["name"] for t in robot.provided_topics())
    consumes = sorted(t["name"] for t in robot.consumed_topics())
    services = sorted(s["name"] for s in robot.services())
    r, c = bridge.allow_list(robot.contract, "robot"), bridge.allow_list(robot.contract, "control")
    assert _names(r["publishers"]) == provides and _names(r["subscribers"]) == consumes
    assert _names(r["service_servers"]) == services and r["service_clients"] == []
    # the control side is the mirror image
    assert _names(c["publishers"]) == consumes and _names(c["subscribers"]) == provides
    assert _names(c["service_clients"]) == services and c["service_servers"] == []
    assert r["action_servers"] == r["action_clients"] == c["action_servers"] == c["action_clients"] == []


@pytest.mark.parametrize("name", ROBOTS)
def test_nothing_denied_can_cross(name):
    """No allow entry matches the contract's deny patterns (ground truth, simulator control)."""
    robot = load_robot(name, PKG)
    deny = [re.compile(p) for p in robot.contract["controller"]["deny_patterns"]]
    for side in bridge.SIDES:
        for kind, entries in bridge.allow_list(robot.contract, side).items():
            for n in _names(entries):
                assert not any(p.search(n) for p in deny), (side, kind, n)
    for probe in ("/ground_truth/pose", "/get_entity_state", "/set_entity_state", "/robots_sim/sim/step", "/amcl_pose"):
        for entries in bridge.allow_list(robot.contract, "robot").values():
            assert not any(re.fullmatch(e, probe) for e in entries), probe


def test_entries_are_escaped_exact_names():
    contract = {"robot_io": {"provides": [{"name": "/a.b/c+d"}], "consumes": [], "services": []}}
    [entry] = bridge.allow_list(contract, "robot")["publishers"]
    assert re.fullmatch(entry, "/a.b/c+d") and not re.fullmatch(entry, "/aXb/c+d")


def test_unknown_side_rejected():
    with pytest.raises(ValueError):
        bridge.allow_list({}, "sim")


def test_config_shape():
    robot = load_robot("rover", PKG)
    r = bridge.bridge_config(robot.contract, "robot", domain=0, listen="tcp/0.0.0.0:7447", user="u", password="p",
                             dictionary_file="/tmp/users")
    c = bridge.bridge_config(robot.contract, "control", domain=1, connect=["tcp/10.0.0.5:7447"], user="u", password="p")
    assert r["mode"] == "router" and r["listen"]["endpoints"] == ["tcp/0.0.0.0:7447"] and r["connect"]["endpoints"] == []
    assert c["mode"] == "client" and c["connect"]["endpoints"] == ["tcp/10.0.0.5:7447"] and c["listen"]["endpoints"] == []
    for cfg in (r, c):
        assert cfg["scouting"] == {"multicast": {"enabled": False}, "gossip": {"enabled": False}}
        p = cfg["plugins"]["ros2dds"]
        assert p["ros_automatic_discovery_range"] == "LOCALHOST" and p["reliable_routes_blocking"] is False
        # a control side started before its robot keeps retrying instead of exiting
        assert cfg["connect"]["timeout_ms"] == -1 and cfg["connect"]["exit_on_failure"] is False
        assert any(x.startswith("/cmd_vel=") and x.endswith(":express") for x in p["pub_priorities"])
    assert r["plugins"]["ros2dds"]["domain"] == 0 and c["plugins"]["ros2dds"]["domain"] == 1
    assert r["transport"]["auth"]["usrpwd"] == {"user": "u", "password": "p", "dictionary_file": "/tmp/users"}
    assert c["transport"]["auth"]["usrpwd"] == {"user": "u", "password": "p"}
    plain = bridge.bridge_config(robot.contract, "control", domain=1, connect=["tcp/x:1"])
    assert "auth" not in plain["transport"]
    # camera frames (several 64 kB fragments) get a deep lowest-priority queue on every side
    for cfg in (r, c, plain):
        q = cfg["transport"]["link"]["tx"]["queue"]
        assert q["size"]["data_low"] == 16 and len(q["size"]) == 8
        assert q["congestion_control"]["drop"]["max_wait_before_drop_fragments"] >= 100000


def test_write_bridge_files(tmp_path):
    robot = load_robot("so101", PKG)
    env = {"ROS_DOMAIN_ID": "0", "BRIDGE_LISTEN": "tcp/127.0.0.1:7447", "BRIDGE_USER": "robots-sim",
           "BRIDGE_PASSWORD": "s3cret"}
    path = bridge.write_bridge_files(robot.contract, "robot", env, tmp_path)
    cfg = json.loads(path.read_text())
    users = Path(cfg["transport"]["auth"]["usrpwd"]["dictionary_file"])
    assert users.read_text() == "robots-sim:s3cret\n"
    for f in (path, users):                         # both hold the run's bridge password
        assert stat.S_IMODE(f.stat().st_mode) == 0o600
    ctl = json.loads(bridge.write_bridge_files(robot.contract, "control",
                                               {"ROS_DOMAIN_ID": "1", "BRIDGE_CONNECT": "tcp/a:1, tcp/b:2",
                                                "BRIDGE_USER": "robots-sim", "BRIDGE_PASSWORD": "s3cret"},
                                               tmp_path / "c").read_text())
    assert ctl["connect"]["endpoints"] == ["tcp/a:1", "tcp/b:2"] and ctl["plugins"]["ros2dds"]["domain"] == 1
    assert "dictionary_file" not in ctl["transport"]["auth"]["usrpwd"]


@pytest.mark.parametrize("env, msg", [({}, "BRIDGE_LISTEN"), ({"BRIDGE_CONNECT": "tcp/a:1", "BRIDGE_USER": "u"}, "together"),
                                      ({"BRIDGE_CONNECT": "tcp/a:1", "BRIDGE_USER": "a:b", "BRIDGE_PASSWORD": "p"}, "':'")])
def test_write_bridge_files_rejects(tmp_path, env, msg):
    with pytest.raises(ValueError, match=msg):
        bridge.write_bridge_files(load_robot("rover", PKG).contract, "robot", env, tmp_path)


def test_bridge_env_names_the_ros_distro():
    assert bridge.bridge_env({})["ROS_DISTRO"] == "jazzy"
    assert bridge.bridge_env({"ROS_DISTRO": "kilted"})["ROS_DISTRO"] == "kilted"


@pytest.mark.parametrize("level", [None, "debug", "trace,zenoh=info"])
def test_bridge_env_never_logs_its_configuration(level):
    """The bridge's start-up configuration dump (target zenoh_bridge_ros2dds) holds the password."""
    log = bridge.bridge_env({"RUST_LOG": level} if level else {})["RUST_LOG"]
    assert log.endswith(",zenoh_bridge_ros2dds=warn")


# ---------------------------------------------------------------------------------------------- per-run package fetch
class FakeS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def get_paginator(self, _name):
        objs = self.objects

        class P:
            def paginate(self, Bucket, Prefix):  # noqa: N803 - boto3's names
                yield {"Contents": [{"Key": k} for k in sorted(objs) if k.startswith(Prefix)]}

        return P()

    def download_file(self, _bucket, key, dest):
        Path(dest).write_bytes(self.objects[key])


def test_fetch_run_packages_control_kinds(tmp_path):
    s3 = FakeS3({"packages/robots/so101/robot.yaml": b"r", "packages/robots/rover/robot.yaml": b"x",
                 "packages/scenes/table/scene.yaml": b"s", "packages/controllers/smolvla/controller.yaml": b"c",
                 "packages/tasks/pick/task.yaml": b"t", "trainings/t1/package/model.yaml": b"m",
                 "packages/models/m1/model.yaml": b"published"})
    env = {"ROBOT": "so101", "SCENE": "table", "CONTROLLER": "smolvla", "TASK": "pick", "MODEL": "m1",
           "MODEL_PREFIX": "trainings/t1/package"}
    got = fetch_run_packages(s3, "b", tmp_path, env, ("robots", "scenes", "controllers", "models"))
    assert got == {"robots/so101": 1, "scenes/table": 1, "controllers/smolvla": 1, "models/m1": 1}
    assert (tmp_path / "models/m1/model.yaml").read_bytes() == b"m"          # a trained model: from its prefix
    assert not (tmp_path / "tasks").exists() and not (tmp_path / "robots/rover").exists()
    # no MODEL: nothing to fetch for it
    assert "models/m1" not in fetch_run_packages(s3, "b", tmp_path / "2", {**env, "MODEL": ""}, ("robots", "models"))


def test_sync_prefix_never_writes_outside_dest(tmp_path):
    s3 = FakeS3({"packages/robots/r/../../../evil": b"x"})
    with pytest.raises(ValueError, match="outside"):
        sync_prefix(s3, "b", "packages/robots/r", tmp_path / "dest")


# ---------------------------------------------------------------------------------------------- the real binary
def test_bridge_binary_routes_only_the_contract(tmp_path):
    """Optional: ZENOH_BRIDGE_BIN=<zenoh-bridge-ros2dds> and the cyclonedds package (see scripts/bridge_check.py)."""
    import os

    binary = os.environ.get("ZENOH_BRIDGE_BIN")
    if not binary:
        pytest.skip("ZENOH_BRIDGE_BIN not set")
    pytest.importorskip("cyclonedds")
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from bridge_check import run_check

    results = run_check(binary, load_robot("rover", PKG).contract, tmp_path)
    assert all(r["ok"] for r in results), results
    for side in ("robot", "control"):           # the password never reaches the bridge's log
        assert "s3cret-check" not in (tmp_path / f"{side}.log").read_text()
    assert not any(r["ok"] is False for r in run_check(binary, load_robot("rover", PKG).contract, tmp_path,
                                                       wrong_password=True, port=7498, seconds=8.0))
