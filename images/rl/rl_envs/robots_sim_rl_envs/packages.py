"""robots-sim robot packages as Isaac Lab configs (design §5.11).

The RL job downloads the robot package it trains (``packages/robots/<name>/`` from the platform's bucket) into
``$ROBOTS_SIM_PACKAGES/robots/<name>`` before Isaac Lab starts; task configs call these functions in their
``__post_init__`` instead of restating the robot. The values come from ``robots_sim_contracts.rl_robot`` (shared with
the package validator), so the training env and the simulator spawn the same USD with the same drive, articulation and
cameras.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from robots_sim_contracts.packages import arm_start_pose
from robots_sim_contracts.rl_robot import arm_spec, gripper_effort

DEFAULT_ROOT = "/opt/ml/rl_work/packages"


def package_dir(robot: str, kind: str = "robots") -> Path:
    root = Path(os.environ.get("ROBOTS_SIM_PACKAGES", DEFAULT_ROOT))
    d = root / kind / robot
    doc = {"robots": "robot.yaml", "scenes": "scene.yaml", "tasks": "task.yaml"}[kind]
    if not (d / doc).is_file():
        raise FileNotFoundError(f"{kind[:-1]} package {robot!r} not found at {d} (the RL job downloads it before training; "
                                f"set ROBOTS_SIM_PACKAGES to a folder with {kind}/<name>/{doc})")
    return d


def scene_doc(name: str) -> dict[str, Any]:
    return yaml.safe_load((package_dir(name, "scenes") / "scene.yaml").read_text())


def task_doc(name: str) -> dict[str, Any]:
    return yaml.safe_load((package_dir(name, "tasks") / "task.yaml").read_text())


def start_joint_pos(robot: str, task: dict[str, Any]) -> dict[str, float]:
    """The arm's reset pose for a task, as the simulator applies it (``packages.arm_start_pose``)."""
    doc = robot_doc(robot)
    return dict(zip(doc["base"]["joints"], arm_start_pose(doc, task)))


def scene_object(scene: dict[str, Any], name: str) -> dict[str, Any]:
    obj = next((o for o in scene.get("objects") or [] if o["name"] == name), None)
    if obj is None:
        raise KeyError(f"scene {scene.get('name')}: no object {name!r}")
    return obj


def seat(scene: dict[str, Any], spawn: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """A scene spawn as an Isaac Lab initial state: position and quaternion x, y, z, w (a yaw about z)."""
    import math

    sp = scene["spawns"][spawn]
    yaw = float(sp.get("yaw", 0.0))
    return (float(sp["x"]), float(sp["y"]), float(sp.get("z", 0.0))), (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def robot_doc(robot: str) -> dict[str, Any]:
    return yaml.safe_load((package_dir(robot) / "robot.yaml").read_text())


def arm(robot: str, *, pos: tuple[float, float, float], rot_xyzw: tuple[float, float, float, float],
        joint_pos: dict[str, float] | None = None, object_mass_kg: float | None = None,
        prim_path: str = "{ENV_REGEX_NS}/Robot"):
    """An ``ArticulationCfg`` of an arm package, authored like the simulator's ArmAdapter: the package USD, implicit
    PD position drives with the package's gains and limits on every listed joint (the gripper's effort limit by the
    package's per-kg rule when the task handles one object), its self-collision and solver settings. ``joint_pos``:
    the task's start pose (default: the package's ``init_joint_positions``)."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

    doc = robot_doc(robot)
    spec = arm_spec(doc)
    usd = package_dir(robot) / spec["usd"]
    if not usd.is_file():
        raise FileNotFoundError(f"{usd}: the package's USD is missing (fetched/ not published?)")
    d, a = spec["drive"], spec["articulation"]
    grip = spec["gripper_joint"]
    arm_joints = [j for j in spec["joints"] if j != grip]
    actuators = {"arm": ImplicitActuatorCfg(joint_names_expr=arm_joints, stiffness=d["stiffness"], damping=d["damping"],
                                            joint_effort_limit=d["effort"], joint_velocity_limit=d["velocity"])}
    if grip:
        actuators["gripper"] = ImplicitActuatorCfg(
            joint_names_expr=[grip], stiffness=d["stiffness"], damping=d["damping"],
            joint_effort_limit=gripper_effort(spec, object_mass_kg), joint_velocity_limit=d["velocity"])
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd), activate_contact_sensors=False, fix_root_link=a["fix_root_link"],
            rigid_props=PhysxRigidBodyCfg(disable_gravity=False),
            articulation_props=[PhysxArticulationCfg(
                enabled_self_collisions=a["self_collisions"],
                solver_position_iteration_count=a["solver_position_iterations"],
                solver_velocity_iteration_count=a["solver_velocity_iterations"])]),
        init_state=ArticulationCfg.InitialStateCfg(pos=pos, rot=rot_xyzw, joint_pos=dict(joint_pos or spec["init_joint_pos"])),
        actuators=actuators,
        soft_joint_pos_limit_factor=1.0,
    ), spec


def cameras(spec: dict[str, Any], *, robot_prim: str = "{ENV_REGEX_NS}/Robot", data_types: tuple[str, ...] = ("rgb",)):
    """The package's cameras as tiled cameras on the same links, poses and intrinsics: name -> ``TiledCameraCfg``."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import TiledCameraCfg

    out = {}
    for c in spec["cameras"]:
        out[c["name"]] = TiledCameraCfg(
            prim_path=f"{robot_prim}/{c['prim']}",
            offset=TiledCameraCfg.OffsetCfg(pos=c["pos"], rot=c["rot_xyzw"], convention=c["convention"]),
            data_types=list(data_types),
            spawn=sim_utils.PinholeCameraCfg(focal_length=c["focal_length"], horizontal_aperture=c["horizontal_aperture"],
                                             clipping_range=c["clipping"]),
            width=c["width"], height=c["height"])
    return out
