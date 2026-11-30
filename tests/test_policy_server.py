"""A policy behind a server (design §5.9): the openpi wire format, the client stack's policy, the reference
server's keys, and the packages."""
from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "images" / "control"), str(ROOT / "api")]

pytest.importorskip("msgpack")
pytest.importorskip("websockets")

from robots_sim_contracts.packages import load_controller, load_model, load_robot, model_fits  # noqa: E402
from robots_sim_control import openpi_wire  # noqa: E402
from robots_sim_control.remote_policy import RemotePolicy, server_url  # noqa: E402
from robots_sim_control.serve_policy import image_key, make_infer  # noqa: E402

PKG = ROOT / "packages"


def test_wire_format_is_openpis():
    """openpi_client.msgpack_numpy's encoding: an array is a map with __ndarray__, data, dtype, shape."""
    import msgpack

    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    raw = msgpack.unpackb(openpi_wire.packb({"actions": a, "x": np.int64(3)}))
    assert raw["actions"][b"__ndarray__"] is True and raw["actions"][b"dtype"] == "<f4" and raw["actions"][b"shape"] == [3, 4]
    out = openpi_wire.unpackb(openpi_wire.packb({"actions": a, "x": np.int64(3), "prompt": "lift"}))
    assert np.array_equal(out["actions"], a) and out["x"] == 3 and out["prompt"] == "lift"
    with pytest.raises(ValueError):
        openpi_wire.packb(np.array([object()]))           # no pickle


class _Units:
    """The SO-101's motor units, as the stack binds them (MotorUnits)."""

    def __init__(self):
        r = load_robot("so101", PKG)
        sys.path.insert(0, str(ROOT / "images" / "control"))
        from robots_sim_control.units import MotorUnits

        self.u = MotorUnits(list(r.doc["base"]["joints"]), r.doc["base"].get("motor_units") or {})

    def __getattr__(self, k):
        return getattr(self.u, k)


class _FakePolicy:
    cameras = {"front": "observation.images.front", "wrist": "observation.images.wrist"}
    history, steps = 1, 50

    def __init__(self):
        self.seen = []

    def infer(self, frames, task):
        state, images = frames[-1]
        self.seen.append((state.copy(), {k: v.shape for k, v in images.items()}, task))
        return np.tile(state + 1.0, (self.steps, 1))


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture()
def server():
    fake, port = _FakePolicy(), _free_port()
    infer = make_infer(fake)

    def failing_or(obs):
        if obs.get("prompt") == "fail":
            raise RuntimeError("the model broke")
        return infer(obs)

    t = threading.Thread(target=openpi_wire.serve, args=(failing_or,), kwargs={"host": "127.0.0.1", "port": port,
                                                                                 "metadata": {"model": "fake"}}, daemon=True)
    t.start()
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    return fake, port


def test_the_stack_reaches_the_reference_server(server, monkeypatch):
    fake, port = server
    monkeypatch.setenv("POLICY_SERVER_URL", f"ws://127.0.0.1:{port}")
    model = load_model("remote_lerobot_so101", PKG)
    policy = RemotePolicy(model)
    policy.bind(_Units())
    assert policy.client.metadata == {"model": "fake"}
    state = np.array([1.0, -30.0, 50.0, 30.0, 0.0, 10.0])
    images = {"front": np.zeros((480, 640, 3), np.uint8), "wrist": np.full((480, 640, 3), 7, np.uint8)}
    chunk = policy.infer([(state, images)], "Lift the red cube")
    assert chunk.shape == (50, 6) and np.allclose(chunk[0], state + 1.0)
    got_state, shapes, task = fake.seen[-1]
    assert np.allclose(got_state, state) and shapes == {"front": (480, 640, 3), "wrist": (480, 640, 3)}
    assert task == "Lift the red cube"
    with pytest.raises(RuntimeError, match="the model broke"):
        policy.infer([(state, images)], "fail")


def test_rad_units_and_resizing(server, monkeypatch):
    _, port = server
    model = load_model("remote_lerobot_so101", PKG)
    doc = {**model.doc, "server": {"url": f"ws://127.0.0.1:{port}"},
           "interface": {**model.doc["interface"], "image_size": [224, 224],
                         "state": {"key": "observation/state", "units": "rad"},
                         "action": {"key": "actions", "dim": 6, "units": "rad"}}}
    policy = RemotePolicy(type(model)(name=model.name, dir=model.dir, doc=doc))
    units = _Units()
    policy.bind(units)
    state = np.array([0.0, -33.4, 55.0, 36.5, 0.0, 9.1])
    obs = policy.observation(state, {"front": np.zeros((480, 640, 3), np.uint8),
                                     "wrist": np.zeros((480, 640, 3), np.uint8)}, "t")
    assert obs[image_key("front")].shape == (224, 224, 3)
    assert np.allclose(obs["observation/state"], units.to_rad(state), atol=1e-5)


def test_server_url_comes_from_the_package_or_the_run(monkeypatch):
    assert server_url({"server": {"url": "ws://pi0.internal:8000"}}) == "ws://pi0.internal:8000"
    monkeypatch.setenv("POLICY_SERVER_URL", "wss://x.internal/serve")
    assert server_url({"server": {"url_env": "POLICY_SERVER_URL"}}) == "wss://x.internal/serve"
    monkeypatch.delenv("POLICY_SERVER_URL")
    with pytest.raises(ValueError):
        server_url({"server": {"url_env": "POLICY_SERVER_URL"}})


def test_packages_validate_and_fit(tmp_path):
    import shutil

    import yaml

    from robots_sim_contracts.validate import Report, validate_model

    ctl, model = load_controller("policy_server", PKG), load_model("remote_lerobot_so101", PKG)
    assert model_fits(ctl.doc, model.doc, load_robot("so101", PKG).doc)
    assert not model_fits(load_controller("smolvla", PKG).doc, model.doc)
    (tmp_path / "models").mkdir()
    shutil.copytree(PKG / "robots" / "so101", tmp_path / "robots" / "so101",
                    ignore=shutil.ignore_patterns("fetched"))
    shutil.copytree(PKG / "models" / "remote_lerobot_so101", tmp_path / "models" / "remote_lerobot_so101")
    rep = Report()
    validate_model(rep, tmp_path, "remote_lerobot_so101")
    assert not rep.errors, rep.errors
    f = tmp_path / "models" / "remote_lerobot_so101" / "model.yaml"
    doc = yaml.safe_load(f.read_text())
    doc["server"] = {"url": "http://x"}
    f.write_text(yaml.safe_dump(doc))
    rep = Report()
    validate_model(rep, tmp_path, "remote_lerobot_so101")
    assert any("ws://" in str(e) for e in rep.errors)


def test_the_run_parameter_reaches_the_control_task():
    from robots_sim_api import runs

    assert runs.ALLOWED_PARAMS["POLICY_SERVER_URL"]("ws://10.0.1.5:8000") == "ws://10.0.1.5:8000"
    for bad in ("http://x", "ws://a b", "ws://a;rm -rf"):
        with pytest.raises(ValueError):
            runs.ALLOWED_PARAMS["POLICY_SERVER_URL"](bad)
    src = (ROOT / "images" / "runner" / "robots_sim_runner" / "control_task.py").read_text()
    assert '"POLICY_SERVER_URL"' in src


def test_a_stale_camera_does_not_end_the_episode():
    """A camera the renderer stops delivering (a wrist camera pressed into the table) is used at its latest frame;
    the loop stops only when no camera has a new frame."""
    import ast

    src = (ROOT / "images/control/robots_sim_control/controllers/arm.py").read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "ArmIO")
    ns: dict = {"time": time}
    for fn in cls.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in ("wait_frames", "stamps", "image_stamp"):
            exec(ast.get_source_segment(src, fn).replace("\n    ", "\n"), ns)  # noqa: S102

    class IO:
        cameras = ["front", "wrist"]
        stopped = False
        wait_frames, stamps, image_stamp = ns["wait_frames"], ns["stamps"], ns["image_stamp"]

        def __init__(self, front, wrist):
            self._lock, self._jpeg = threading.Lock(), {"front": (front, b""), "wrist": (wrist, b"")}

    assert IO(2.0, 2.0).wait_frames(1.0) == []
    assert IO(2.0, 0.5).wait_frames(1.0, grace=0.05, timeout=1.0) == ["wrist"]
    assert IO(0.5, 0.5).wait_frames(1.0, grace=0.05, timeout=0.2) is None
    assert IO(2.0, 0.5).stamps() == {"front": 2.0, "wrist": 0.5}
