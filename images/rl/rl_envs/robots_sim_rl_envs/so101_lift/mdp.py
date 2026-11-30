"""Reward terms of the SO-101 lift that pay for holding the cube, not for throwing it.

Isaac Lab's contrib lift rewards pay while the cube is above ``minimal_height`` and drops cost nothing. The first
SO-101 experts learnt to flick the cube into the air: 45 % of the evaluation episodes ended in the first ~15 steps with
the cube off the table (the untrained policy never does that), and only 36 of 60 recorded demonstrations were usable.
These terms pay only while the cube is within ``max_dist`` of the gripper, and a drop is penalised.
"""
from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg

from isaaclab_tasks.contrib.lift.mdp.rewards import object_goal_distance


def held(env, max_dist: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
         ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    """1 while the cube is within ``max_dist`` of the end-effector frame (the gripper link)."""
    obj = env.scene[object_cfg.name]
    ee = env.scene[ee_frame_cfg.name]
    d = torch.linalg.norm(obj.data.root_pos_w.torch - ee.data.target_pos_w.torch[..., 0, :], dim=1)
    return (d < max_dist).float()


def object_is_lifted_held(env, minimal_height: float, max_dist: float,
                          object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    obj = env.scene[object_cfg.name]
    return (obj.data.root_pos_w.torch[:, 2] > minimal_height).float() * held(env, max_dist, object_cfg)


class held_goal_distance(object_goal_distance):
    """The contrib goal-tracking term (tanh of the distance to the commanded point, lifted cubes only), times ``held``.

    The signature repeats the base class's plus ``max_dist``: Isaac Lab matches a term's parameters against its
    ``__call__`` signature when the manager is built, and a ``**kwargs`` there fails that check."""

    def __call__(self, env, std: float, minimal_height: float, command_name: str,
                 robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
                 success_threshold: float | None = None, max_dist: float = 0.1) -> torch.Tensor:
        base = super().__call__(env, std=std, minimal_height=minimal_height, command_name=command_name,
                                robot_cfg=robot_cfg, object_cfg=object_cfg, success_threshold=success_threshold)
        return base * held(env, max_dist, object_cfg)


# ---------------------------------------------------------------------------------------------- grasp-stage terms
# The reward-design study of the RL expert that grasps (design §5.11): terms on the pinch point between the jaw tips
# (the ee_frame target ``pinch``, index 2 in env_cfg) and on the gripper joint. Each is a term of the task with weight
# 0 (off); a sweep sets their weights (env.rewards.<term>.weight). Gripper joint: 1.745 rad open, 0 closed on nothing;
# closed on the cube it stops partway.

def pinch_distance(env, frame_index: int = 2, object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
                   ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    obj = env.scene[object_cfg.name]
    ee = env.scene[ee_frame_cfg.name]
    return torch.linalg.norm(obj.data.root_pos_w.torch - ee.data.target_pos_w.torch[..., frame_index, :], dim=1)


def gripper_position(env, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    return robot.data.joint_pos.torch[:, robot_cfg.joint_ids][:, 0]


def pinch_reach(env, std: float, frame_index: int = 2, object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
                ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    """1 - tanh(distance / std) from the pinch point to the cube: reach with the jaws, not the wrist."""
    return 1.0 - torch.tanh(pinch_distance(env, frame_index, object_cfg, ee_frame_cfg) / std)


def grasp(env, max_dist: float, closed_min: float, closed_max: float, frame_index: int = 2,
          robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["gripper"]),
          object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
          ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    """1 while the cube is between the jaws: the pinch point within ``max_dist`` of it and the gripper stopped
    partway closed (``closed_min`` < joint < ``closed_max``)."""
    g = gripper_position(env, robot_cfg)
    near = pinch_distance(env, frame_index, object_cfg, ee_frame_cfg) < max_dist
    return (near & (g > closed_min) & (g < closed_max)).float()


def open_approach(env, min_dist: float, open_above: float, frame_index: int = 2,
                  robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["gripper"]),
                  object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
                  ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    """1 while the jaws are open on the way to the cube (farther than ``min_dist``): a grasp starts open."""
    g = gripper_position(env, robot_cfg)
    far = pinch_distance(env, frame_index, object_cfg, ee_frame_cfg) > min_dist
    return (far & (g > open_above)).float()


def lift_held(env, minimal_height: float, max_dist: float, frame_index: int = 2,
              object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
              ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    """1 while the cube is lifted and still at the pinch point (held, not thrown)."""
    obj = env.scene[object_cfg.name]
    lifted = obj.data.root_pos_w.torch[:, 2] > minimal_height
    return (lifted & (pinch_distance(env, frame_index, object_cfg, ee_frame_cfg) < max_dist)).float()


# -- arm action: absolute targets, rate-limited (design §5.11) ------------------------------------------------------
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg  # noqa: E402
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402


class RateLimitedJointPositionAction(JointPositionAction):
    """Isaac Lab's absolute joint-position action (target = default pose + scale x action), but each physics step
    the target sent to the drives is at most ``max_step_rad`` from where the joint is. The policy still explores in
    absolute targets (what made the absolute expert learn to lift), while a target far from the arm, which drove the
    gripper into the table in one step and batted the cube up, becomes a speed-limited move: the drive never pulls
    harder than a ``max_step_rad`` error, so a strike cannot lift the cube in robots-sim's physics or in Isaac Lab's."""

    cfg: "RateLimitedJointPositionActionCfg"

    def apply_actions(self):
        q = self._asset.data.joint_pos.torch[:, self._joint_ids]
        step = float(self.cfg.max_step_rad)
        target = q + (self.processed_actions - q).clamp(-step, step)
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._joint_ids)


@configclass
class RateLimitedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = RateLimitedJointPositionAction
    max_step_rad: float = 0.025            # per physics step (1/60 s): 1.5 rad/s, the relative mode's speed limit


# -- reset curriculum: some episodes start with the open gripper over the cube (design §5.11) ----------------------
import os  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

from isaaclab.envs.mdp.events import reset_root_state_uniform  # noqa: E402
from isaaclab.utils import math as math_utils  # noqa: E402


def _scripted_modules():
    """The scripted expert's kinematics (images/rl/trainer: arm_kinematics.py, scripted_lift.py), one source for both."""
    d = os.environ.get("ROBOTS_SIM_TRAINER_DIR", "/opt/ml/code")
    if d not in sys.path:
        sys.path.insert(0, d)
    import arm_kinematics
    import scripted_lift
    return arm_kinematics, scripted_lift


class reset_cube_and_pregrasp(reset_root_state_uniform):
    """The cube's reset (``reset_root_state_uniform``, the task's object noise), then, for ``prob`` of the episodes,
    the arm at a pose of the scripted expert's grasp: the open gripper ``above_m`` over the cube or with the pinch point
    at the cube (``grasp_share`` of them). PPO with Isaac Lab's lift rewards never discovered a grasp from the start pose
    alone with speed-limited actions (measured: 0 lifts in 304 attempts for every reward variant); starting some
    episodes where the grasp begins puts closing and lifting within reach of exploration, and the other episodes
    keep the reach from the task's start pose in what the policy learns.

    The poses come from a table built once: ``ScriptedLift.ik`` (the package USD's kinematics) for an ``n x n`` grid of
    cube positions over the noise square, interpolated bilinearly at reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = cfg.params
        self.prob, self.share = float(p.get("prob", 0.0)), float(p.get("grasp_share", 0.5))
        self.table = None
        if self.prob <= 0:
            return
        ak, sl = _scripted_modules()
        robot = env.scene[p.get("robot_name", "robot")]
        self.robot = robot
        chain = ak.ArmChain.from_usd(p["usd"], base_link=p.get("base_link", "base"))
        pos, rot = robot.cfg.init_state.pos, robot.cfg.init_state.rot          # Isaac Lab 3: x, y, z, w
        root = ak._pose_row(pos, (rot[3], rot[0], rot[1], rot[2]))
        names = list(robot.data.joint_names)
        self.chain_ids = [names.index(j) for j in chain.joints]
        arm_joints = [j for j in chain.joints if j != p["gripper_joint"]]
        self.arm_ids = [names.index(j) for j in arm_joints]
        self.grip_id = names.index(p["gripper_joint"])
        self.grip_open = float(p["gripper_open"])
        default = robot.data.default_joint_pos.torch[0, self.chain_ids].cpu().numpy().astype(float)
        noise, n = float(p["noise_m"]), int(p.get("grid", 9))
        self.axis = np.linspace(-noise, noise, n) if noise > 0 else np.zeros(1)
        cube0 = np.asarray(p["cube_xyz"], dtype=float)
        gx, gy = np.meshgrid(self.axis, self.axis, indexing="ij")
        cubes = np.stack([cube0[0] + gx.ravel(), cube0[1] + gy.ravel(), np.full(gx.size, cube0[2])], axis=1)
        tables = []
        for dz in (float(p.get("above_m", 0.07)), float(p.get("grasp_dz", 0.004))):
            ctl = sl.ScriptedLift(chain, arm_joints, default, 1.0, dt=1 / 30)
            ctl.reset(len(cubes))
            q = np.tile(default, (len(cubes), 1))
            q[:, chain.joints.index(p["gripper_joint"])] = self.grip_open
            target = cubes + [0.0, 0.0, dz]
            for _ in range(15):                               # 15 x 4 damped least-squares iterations
                q = ctl.ik(q, np.tile(root, (len(cubes), 1, 1)), target)
            err = np.linalg.norm(ak.point(chain.fk(q, np.tile(root, (len(cubes), 1, 1)))["gripper"], sl.PINCH) - target, axis=1)
            print(f"[pregrasp] {'above' if dz > 0.02 else 'grasp'} poses for {len(cubes)} cube positions: pinch error "
                  f"median {np.median(err) * 1000:.1f} mm, max {err.max() * 1000:.1f} mm", flush=True)
            tables.append(q[:, ctl.idx].reshape(n if noise > 0 else 1, n if noise > 0 else 1, -1))
        self.table = [torch.as_tensor(t, dtype=torch.float32, device=env.device) for t in tables]
        self.cube0 = torch.as_tensor(cube0[:2], dtype=torch.float32, device=env.device)

    def _interp(self, k: int, dxy: torch.Tensor) -> torch.Tensor:
        t = self.table[k]
        n = t.shape[0]
        if n == 1:
            return t[0, 0].expand(dxy.shape[0], -1)
        lo, hi = float(self.axis[0]), float(self.axis[-1])
        f = ((dxy.clamp(lo, hi) - lo) / (hi - lo) * (n - 1))
        i0 = f.floor().long().clamp(0, n - 2)
        u = f - i0                                       # (k, 2): the fractions along x and y
        a, b = i0[:, 0], i0[:, 1]
        q00, q10, q01, q11 = t[a, b], t[a + 1, b], t[a, b + 1], t[a + 1, b + 1]
        return (q00 * (1 - u[:, 0:1]) * (1 - u[:, 1:2]) + q10 * u[:, 0:1] * (1 - u[:, 1:2])
                + q01 * (1 - u[:, 0:1]) * u[:, 1:2] + q11 * u[:, 0:1] * u[:, 1:2])

    def __call__(self, env, env_ids, pose_range, velocity_range, asset_cfg=SceneEntityCfg("object"),
                 prob=0.0, grasp_share=0.5, usd="", base_link="base", gripper_joint="gripper", gripper_open=1.745,
                 noise_m=0.0, cube_xyz=(0.0, 0.0, 0.0), above_m=0.07, grasp_dz=0.004, grid=9, robot_name="robot"):
        # (every param named: Isaac Lab's manager matches a term's params against its signature, no **kwargs)
        asset = env.scene[asset_cfg.name]
        default_root_pose = asset.data.default_root_pose.torch[env_ids]
        default_root_vel = asset.data.default_root_vel.torch[env_ids]
        rand = math_utils.sample_uniform_from_ranges(
            pose_range, ("x", "y", "z", "roll", "pitch", "yaw"), default_root_pose.shape[0], device=asset.device)
        offsets = rand[:, 0:3]
        positions = default_root_pose[:, 0:3] + env.scene.env_origins[env_ids] + offsets
        orientations = math_utils.quat_mul(default_root_pose[:, 3:7],
                                           math_utils.quat_from_euler_xyz(rand[:, 3], rand[:, 4], rand[:, 5]))
        vel = default_root_vel + math_utils.sample_uniform_from_ranges(
            velocity_range, ("x", "y", "z", "roll", "pitch", "yaw"), default_root_pose.shape[0], device=asset.device)
        asset.write_root_pose_to_sim_index(root_pose=torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
        if self.table is None or isinstance(env_ids, slice) or len(env_ids) == 0:
            return
        pick = torch.rand(len(env_ids), device=asset.device) < self.prob
        if not pick.any():
            return
        ids = env_ids[pick]
        dxy = offsets[pick, :2]
        grasp = torch.rand(len(ids), device=asset.device) < self.share
        q = torch.where(grasp.unsqueeze(-1), self._interp(1, dxy), self._interp(0, dxy))
        robot = self.robot
        joint_ids = self.arm_ids + [self.grip_id]
        qpos = torch.cat([q, torch.full((len(ids), 1), self.grip_open, device=q.device)], dim=1)
        robot.write_joint_position_to_sim_index(position=qpos, joint_ids=joint_ids, env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(qpos), joint_ids=joint_ids, env_ids=ids)
        robot.set_joint_position_target_index(target=qpos, joint_ids=joint_ids, env_ids=ids)
