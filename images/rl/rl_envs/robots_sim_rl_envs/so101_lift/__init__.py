"""SO-101 cube lift (design §5.11): reach, grasp and lift a cube to a commanded point, state-based PPO.

``RobotsSim-Lift-Cube-SO101`` uses the robots-sim arm drive (implicit PD, stiffness 17.8, damping 0.6, effort and velocity
limits 10: what robots-sim's ArmAdapter applies, from LeIsaac) and robots-sim's control timing (1/60 s physics, a policy
action every 2 physics steps = 30 Hz, the cameras' rate), so a policy, or the demonstrations it produces, transfer to the
simulator the platform evaluates in. ``...-Play`` is the same with 16 environments and no observation noise.
"""
import gymnasium as gym

from . import agents

gym.register(
    id="RobotsSim-Lift-Cube-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:SO101CubeLiftEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SO101LiftPPORunnerCfg",
    },
)
