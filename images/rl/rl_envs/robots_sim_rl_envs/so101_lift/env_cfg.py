"""SO-101 cube lift on Isaac Lab's contrib lift MDP, with the robot built from robots-sim's so101 package.

The arm is the package's (design §5.11; ``robots_sim_rl_envs.packages``): LeIsaac's ``so101_follower.usd``, the
package's drive gains and limits, its articulation settings, the gripper's per-kg effort rule for the cube's mass, and its
two cameras (``record_expert.py`` mounts them). Isaac Lab's own SO-101 asset is not used: its gripper link is oriented
differently, so a wrist camera mounted as in robots-sim would look at the jaw.

Task values (not the robot's) come from the scene and task packages: the seat on the table and the start pose (Isaac
Lab's SO-101 cube-stack values, isaaclab_tasks.contrib.stack.config.so101, moved into tasks/lift_cube so the simulator
resets the arm to the same pose); the reward terms are the contrib lift task's (reach 1, lifted 15, goal 16 + 5
fine, action-rate and joint-velocity penalties with a curriculum). Workspace and goal ranges are scaled to the arm's
~0.3 m reach. Timing: the package's physics step (1/60 s) and one action every 2 steps (30 Hz, the cameras' rate).
"""
import os

from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.contrib.lift import mdp
from isaaclab_tasks.contrib.lift.lift_env_cfg import LiftEnvCfg
from isaaclab_tasks.contrib.stack.stack_env_cfg import make_ee_frame_cfg

from robots_sim_rl_envs import packages
from robots_sim_rl_envs.so101_lift import mdp as held_mdp
from robots_sim_contracts import randomisation

ROBOT = "so101"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER_OPEN, GRIPPER_CLOSE = 1.745, 0.0
# The scene and the task are robots-sim's packages (design §5.11): the arm seat, the cube's pose, size, mass
# and colour come from scenes/so101_table_lift/scene.yaml, the cube's reset noise, the lift height and the arm's start
# pose (instances.arm_joint_positions) from tasks/lift_cube/task.yaml, so the training env and the robots-sim scene are one definition.
SCENE, TASK = "so101_table_lift", "lift_cube"
# The package USD's gripper link has its origin at the wrist; the jaws extend 0.104 m along the link's -z axis (measured on
# so101_follower.usd: link-frame bbox z in [-0.104, 0.001]). The end-effector frame is the pinch point between the jaw tips,
# and the cube counts as held within HOLD_DIST of it. (With the frame at the link origin the first held-cube run never
# earned a reward: the cube was never within range.)
# Both experiments are OFF: the validated expert (56 % of evaluation episodes lifted) uses the link origin and Isaac Lab's
# rewards; with the pinch-point frame and held-cube rewards three runs (20 Nov) did not learn to lift in 1500 iterations
# (reward stayed near 4 until the penalty curriculum made it negative). Demonstrations are filtered to successful
# episodes instead (record_expert.py --only-success).
# Arm actions. "absolute" (Isaac Lab's lift default: target = start pose + 0.5 x action) let the 56 % expert of 20 Nov
# win by striking: in one 33 ms step it drove the gripper 1.5 cm into the table under the cube and caught the cube in
# the air (forward kinematics of its recorded joints, checked against the poses Isaac Lab reported). The gripper never
# opened. robots-sim plays the same targets as an interpolated trajectory, so a VLA trained on those demonstrations
# reached the expert's hold pose with the cube still on the table (0/20). "relative": target = current position +
# action, clipped to MAX_JOINT_STEP_RAD per step (1.5 rad/s at 30 Hz): a strike cannot lift the cube, but in two runs
# (21 Nov) the policy only learnt to reach (reward 3.8, no lift). Default: absolute, so the recipe still learns what it
# did; ROBOTS_SIM_SO101_ARM_ACTION=relative selects the experiment. "limited" (22 Nov): absolute targets, the drive
# target clamped to LIMITED_STEP_RAD from the joint per physics step, so the policy explores as the absolute expert
# does and still cannot strike.
ARM_ACTION = os.environ.get("ROBOTS_SIM_SO101_ARM_ACTION", "absolute")
MAX_JOINT_STEP_RAD = 0.05
# "limited": absolute targets whose drive target moves at most this far from the joint per physics step (1.5 rad/s)
LIMITED_STEP_RAD = 0.025
RELATIVE_PENALTY_WEIGHT = -1e-3          # final joint-velocity and action-rate penalty weights with relative actions
GRASP_OFFSET = (0.0, 0.0, 0.0)           # (0.0, 0.0, -0.085): the jaw pinch point
PINCH_OFFSET = (0.0045, 0.0, -0.092)     # the pinch point in the gripper link frame (scripted_lift.PINCH)
HOLD_DIST = 0.06
PREGRASP_PROB = 0.0                       # share of episodes reset over the cube (a job sets it with an override)
HELD_REWARDS = False                     # True: pay for lifting only while the cube is near the gripper, penalise a drop
DROP_PENALTY = -50.0  # reward when the cube leaves the table (a good hold earns ~0.8 x 30 per step)


@configclass
class SO101CubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        scene, task = packages.scene_doc(SCENE), packages.task_doc(TASK)
        cube = packages.scene_object(scene, "Cube")
        size, mass = float(cube["size_m"]), float(cube["mass"])
        seat_pos, seat_rot = packages.seat(scene, task["instances"]["spawn"])
        noise = float(task["instances"].get("object_noise_m", 0.0))
        lift_m = float(task["success"].get("lift_m", 0.04))
        # the gripper's effort limit follows the cube's mass (the package's per-kg rule, as the simulator applies it)
        robot_cfg, spec = packages.arm(ROBOT, pos=seat_pos, rot_xyzw=seat_rot, joint_pos=packages.start_joint_pos(ROBOT, task),
                                       object_mass_kg=mass)
        self.sim.dt = spec["physics_dt"] or 1.0 / 60.0
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 6.0

        self.scene.robot = robot_cfg
        if ARM_ACTION == "relative":
            # each step moves a joint by at most MAX_JOINT_STEP_RAD from where it is: the expert cannot strike the
            # table to bat the cube up (design §5.11), so what it learns is a grasp another simulator can repeat
            self.actions.arm_action = mdp.RelativeJointPositionActionCfg(
                asset_name="robot", joint_names=ARM_JOINTS, scale=MAX_JOINT_STEP_RAD, use_zero_offset=True,
                clip={".*": (-MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD)})
            # the lift curriculum raises the joint-velocity and action-rate penalties to -0.1 after 10 000 steps: with
            # relative actions every move is joint velocity, so moving then cost more than reaching earned and the
            # policy learnt to stand still (21 Nov: reward 3, action std 0.07). The step clip already bounds speed.
            self.curriculum.joint_vel.params["weight"] = RELATIVE_PENALTY_WEIGHT
            self.curriculum.action_rate.params["weight"] = RELATIVE_PENALTY_WEIGHT
        elif ARM_ACTION == "limited":
            # absolute targets, as the default, but the drives' target is at most LIMITED_STEP_RAD from the joint each
            # physics step (held_mdp.RateLimitedJointPositionAction): the absolute expert's exploration without its
            # strike
            self.actions.arm_action = held_mdp.RateLimitedJointPositionActionCfg(
                asset_name="robot", joint_names=ARM_JOINTS, scale=0.5, use_default_offset=True,
                max_step_rad=LIMITED_STEP_RAD)
        else:
            self.actions.arm_action = mdp.JointPositionActionCfg(asset_name="robot", joint_names=ARM_JOINTS, scale=0.5,
                                                                 use_default_offset=True)
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot", joint_names=["gripper"], open_command_expr={"gripper": GRIPPER_OPEN},
            close_command_expr={"gripper": GRIPPER_CLOSE})
        # Goals are sampled in the robot's root frame. The seat turns the base 90 deg about z (quaternion x, y, z, w), so
        # the workspace in front of it (world +x; at rest the arm reaches along root -y) is root -y.
        self.commands.object_pose.body_name = "gripper"
        self.commands.object_pose.ranges.pos_x = (-0.08, 0.08)
        self.commands.object_pose.ranges.pos_y = (-0.28, -0.16)
        self.commands.object_pose.ranges.pos_z = (0.10, 0.22)

        x, y, z = (float(v) for v in cube["pose"]["xyz"])
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[x, y, z], rot=[0, 0, 0, 1]),
            spawn=sim_utils.CuboidCfg(
                size=(size, size, size),
                rigid_props=PhysxRigidBodyCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=1,
                                              max_depenetration_velocity=5.0, disable_gravity=False),
                mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(cube.get("color") or (0.9, 0.2, 0.1))),
            ),
        )
        # the cube's reset: the task's object noise around the scene pose (robots-sim randomises episodes the same way),
        # and the task's object yaw at the ROBOTS_SIM_RANDOMISATION level (randomisation.py; lights and cameras are
        # randomised in robots-sim only)
        rnd = randomisation.scaled(randomisation.spec(task), float(os.environ.get("ROBOTS_SIM_RANDOMISATION", "0") or 0))
        a = rnd["object_yaw_rad"]
        self.events.reset_object_position.params["pose_range"] = {"x": (-noise, noise), "y": (-noise, noise), "z": (0.0, 0.0),
                                                                  **({"yaw": (-a, a)} if a > 0 else {})}
        # the reset curriculum (held_mdp.reset_cube_and_pregrasp): with params.prob > 0 (a job's override
        # env.events.reset_object_position.params.prob) that share of the episodes starts with the open gripper over the
        # cube; 0 (default) is Isaac Lab's cube reset unchanged
        rdoc = packages.robot_doc(ROBOT)
        self.events.reset_object_position.func = held_mdp.reset_cube_and_pregrasp
        self.events.reset_object_position.params.update(
            prob=PREGRASP_PROB, grasp_share=0.5, usd=str(robot_cfg.spawn.usd_path),
            base_link=rdoc["sim"].get("base_link_prim", "base"), gripper_joint=rdoc["base"]["gripper_joint"],
            gripper_open=GRIPPER_OPEN, noise_m=noise, cube_xyz=[x, y, z], above_m=0.07, grasp_dz=0.004, grid=9)

        # end-effector frames on the package USD's links (LeIsaac names the moving jaw "jaw"); "pinch" is the point
        # between the jaw tips (the scripted expert's PINCH, scripted_lift.py), which the grasp-stage terms measure from
        self.scene.ee_frame = make_ee_frame_cfg(
            base_prim_path="{ENV_REGEX_NS}/Robot/base",
            target_specs=[("{ENV_REGEX_NS}/Robot/gripper", "end_effector", GRASP_OFFSET),
                          ("{ENV_REGEX_NS}/Robot/jaw", "tool_jaw", (0.0, 0.0, 0.0)),
                          ("{ENV_REGEX_NS}/Robot/gripper", "pinch", PINCH_OFFSET)],
            marker_scale=(0.05, 0.05, 0.05),
        )
        self.rewards.lifting_object.params["minimal_height"] = lift_m
        self.rewards.object_goal_tracking.params["minimal_height"] = lift_m
        self.rewards.object_goal_tracking_fine_grained.params["minimal_height"] = lift_m
        self.rewards.object_goal_tracking.params["std"] = 0.15
        self.rewards.object_goal_tracking_fine_grained.params["std"] = 0.03
        # grasp-stage terms (held_mdp; design §5.11), off (weight 0) unless a job sets env.rewards.<term>.weight
        gripper = SceneEntityCfg("robot", joint_names=["gripper"])
        self.rewards.pinch_reach = RewTerm(func=held_mdp.pinch_reach, params={"std": 0.05}, weight=0.0)
        self.rewards.grasp = RewTerm(func=held_mdp.grasp, weight=0.0, params={
            "max_dist": 0.02, "closed_min": 0.05, "closed_max": 1.0, "robot_cfg": gripper})
        self.rewards.open_approach = RewTerm(func=held_mdp.open_approach, weight=0.0, params={
            "min_dist": 0.05, "open_above": 1.2, "robot_cfg": gripper})
        self.rewards.lift_held = RewTerm(func=held_mdp.lift_held, weight=0.0,
                                         params={"minimal_height": lift_m, "max_dist": 0.03})
        self.rewards.dropped = RewTerm(func=mdp.is_terminated_term, params={"term_keys": "object_dropping"},
                                       weight=DROP_PENALTY if HELD_REWARDS else 0.0)
        if HELD_REWARDS:
            # pay for holding the cube near the gripper, not for throwing it, and penalise a drop (held_mdp says why)
            self.rewards.lifting_object.func = held_mdp.object_is_lifted_held
            self.rewards.lifting_object.params.update(minimal_height=lift_m, max_dist=HOLD_DIST)
            for term in (self.rewards.object_goal_tracking, self.rewards.object_goal_tracking_fine_grained):
                term.func = held_mdp.held_goal_distance
                term.params["max_dist"] = HOLD_DIST
