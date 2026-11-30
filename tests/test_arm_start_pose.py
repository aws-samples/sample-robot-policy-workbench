"""An arm's reset pose: the robot's init pose with the task's on top, the same for the simulator and the Isaac Lab env."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "contracts"))

from robots_sim_contracts.packages import PackageError, arm_start_pose, load_robot, load_task  # noqa: E402
from robots_sim_contracts.validate import Report, validate_task  # noqa: E402


def test_lift_task_sets_the_isaac_lab_start_pose():
    robot = load_robot("so101", ROOT / "packages").doc
    q = dict(zip(robot["base"]["joints"], arm_start_pose(robot, load_task("lift_cube", ROOT / "packages").doc)))
    assert q == pytest.approx({"shoulder_pan": 0.0, "shoulder_lift": -0.6, "elbow_flex": 0.8, "wrist_flex": 0.6,
                               "wrist_roll": 0.0, "gripper": 0.0})


def test_without_a_task_pose_the_robot_init_pose_is_used():
    robot = load_robot("so101", ROOT / "packages").doc
    assert arm_start_pose(robot, None) == [float(v) for v in robot["base"]["init_joint_positions"]]
    assert arm_start_pose(robot, {"instances": {}}) == arm_start_pose(robot, None)


def test_unknown_joint_is_rejected():
    robot = load_robot("so101", ROOT / "packages").doc
    with pytest.raises(PackageError):
        arm_start_pose(robot, {"name": "t", "instances": {"arm_joint_positions": {"elbow": 0.3}}})


def test_rl_env_has_no_own_start_pose():
    src = (ROOT / "images/rl/rl_envs/robots_sim_rl_envs/so101_lift/env_cfg.py").read_text()
    assert "INIT_JOINT_POS" not in src and "start_joint_pos(ROBOT, task)" in src


def test_validator_checks_the_key(tmp_path):
    rep = Report()
    validate_task(rep, ROOT / "packages", "lift_cube")
    assert not rep.errors
    assert math.isclose(load_task("lift_cube", ROOT / "packages").doc["instances"]["arm_joint_positions"]["elbow_flex"], 0.8)
