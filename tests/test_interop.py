"""strands-robots on robots-sim: the robot as a Body on the simulator's clock, policies as Policy objects, one loop."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("strands_robots")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "contracts"))

from robots_sim_contracts.description import joint_limits_rad, urdf_from_robot  # noqa: E402
from robots_sim_contracts.packages import load_robot  # noqa: E402

from strands_robots import Robot  # noqa: E402

from robots_sim_control.body import ContractBody, SimClock  # noqa: E402
from robots_sim_control.policies import ChunkPolicy, RecordedPolicy, stop_condition  # noqa: E402


def _units(robot):
    """The package's motor-unit conversion (``robots_sim_control.units``: no ROS)."""
    sys.path.insert(0, str(ROOT / "images" / "control"))
    from robots_sim_control.units import MotorUnits

    return MotorUnits(list(robot.doc["base"]["joints"]), robot.doc["base"].get("motor_units") or {})


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    robot = load_robot("so101", ROOT / "packages")
    import threading
    from types import SimpleNamespace

    io = SimpleNamespace()
    io.robot, io.joints, io.cameras = robot, list(robot.doc["base"]["joints"]), ["front", "wrist"]
    io.q, io.sim_time, io.stopped, io.sent, io.stop_event = np.zeros(6), 0.0, False, [], threading.Event()
    io.image = lambda cam: np.full((4, 6, 3), 7, dtype=np.uint8)
    io.joint_positions = lambda: io.q.copy()
    io.units = _units(robot)

    def send(points, step_s):
        io.sent.append(np.asarray(points))
        io.q = np.asarray(points)[-1].copy()
        io.sim_time += len(points) * step_s

    io.send_trajectory = send
    io.wait_sim_until = lambda t, timeout=0.0: setattr(io, "sim_time", max(io.sim_time, t)) or True
    urdf = tmp_path / "so101.urdf"
    urdf.write_text(urdf_from_robot(robot.doc))
    return robot, io, urdf


def test_description_from_the_package():
    robot = load_robot("so101", ROOT / "packages")
    lim = joint_limits_rad(robot.doc)
    assert list(lim) == robot.doc["base"]["joints"] and lim["shoulder_pan"][1] == pytest.approx(np.radians(110))
    with pytest.raises(ValueError, match="arms"):
        urdf_from_robot(load_robot("rover", ROOT / "packages").doc)


def test_robot_run_over_the_contract_body(rig):
    robot, io, urdf = rig
    body = ContractBody(io, 1 / 30, 1 / 60)
    assert body.points == 2
    arm = Robot(urdf, driver=body, clock=SimClock(io))
    assert arm.action_keys == tuple(robot.doc["base"]["joints"])

    class Fake:
        cameras = {"front": "observation.images.front", "wrist": "observation.images.wrist"}
        step_s, history, prompt = 1 / 30, 1, "task"
        calls: list = []

        def infer(self, frames, task):
            self.calls.append((len(frames), task, frames[-1][0].shape, sorted(frames[-1][1])))
            return np.tile(np.array([10.0, -20, 30, 5, 0, 50]), (4, 1)) + np.arange(4)[:, None]

    m = Fake()
    pol = ChunkPolicy(m, io.units, 6)
    res = arm.run(pol, instruction="Lift the red cube", hz=pol.hz, steps=8, units="rad")
    assert res.steps == 8 and res.stopped_by == "steps" and res.holds == 0
    assert m.calls == [(1, "Lift the red cube", (6,), ["front", "wrist"])] * 2        # one inference per 4 steps
    assert len(io.sent) == 8 and all(len(p) == 2 for p in io.sent)                     # 2 physics points per step
    first = io.units.to_rad(np.array([10.0, -20, 30, 5, 0, 50]))
    assert np.allclose(io.sent[0][0], first, atol=1e-6) and np.allclose(io.sent[0][0], io.sent[0][1])
    assert res.seconds == pytest.approx(8 / 30, rel=0.05)                              # paced on the simulated clock
    assert pol.trace[0]["steps"] == 4 and len(pol.trace) == 2


def test_a_camera_the_policy_needs_is_refused_before_the_first_step(rig):
    robot, io, urdf = rig
    io.cameras = ["front"]                                                              # the wrist camera is missing
    arm = Robot(urdf, driver=ContractBody(io, 1 / 30, 1 / 60), clock=SimClock(io))

    class Fake:
        cameras = {"front": "a", "wrist": "b"}
        step_s, history, prompt = 1 / 30, 1, "task"

        def infer(self, frames, task):
            raise AssertionError("must not run")

    with pytest.raises(ValueError, match="wrist"):
        arm.run(ChunkPolicy(Fake(), io.units, 6), hz=30, steps=3, units="rad")
    assert io.sent == []


def test_recorded_actions_play_once_then_hold(rig):
    robot, io, urdf = rig
    arm = Robot(urdf, driver=ContractBody(io, 1 / 30, 1 / 60), clock=SimClock(io))
    acts = np.linspace(0, 0.3, 5)[:, None] * np.ones((1, 6))
    pol = RecordedPolicy(acts, 30.0, hold_s=0.2)
    res = arm.run(pol, hz=30, stop_when=lambda obs: pol.finished(obs.t), units="rad")
    assert res.stopped_by == "stop_when" and res.steps >= 5 + 6
    assert len(io.sent) == 5 and np.allclose(io.sent[2][0], acts[2])                    # 5 writes, then holds
    assert res.holds == res.steps - 5


def test_stop_event_ends_the_run(rig):
    robot, io, urdf = rig
    arm = Robot(urdf, driver=ContractBody(io, 1 / 30, 1 / 60), clock=SimClock(io))
    pol = RecordedPolicy(np.zeros((1000, 6)), 30.0, 1.0)
    io.stop_event.set()
    res = arm.run(pol, hz=30, stop_when=stop_condition(object()),
                  stop_event=io.stop_event, units="rad")          # no step bound: the stop event ends it
    assert res.steps < 5 and res.stopped_by == "stopped"
