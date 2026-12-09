"""RL recipes of the Fauna Robotics Sprout robot: fauna-lab's trainers (HIM PPO, FIM PPO) in the RL training image.

A recipe here has ``trainer: fauna_lab``: the RL job runs fauna-lab's ``scripts/train.py`` (the recipe's ``fauna_config``)
instead of Isaac Lab's, and the result is a **Fauna deploy bundle** (``policy.onnx`` + ``settings.json`` +
``metadata.json``), registered as a model of policy type ``fauna_bundle`` once it validates (see ``fauna_runtime``).

The overrides a request may carry are an allowlist with a type and range for each path (levels L1 and L2 of the open
search space): environment paths (``env.<path>``, applied to fauna-lab's env cfg by its
own ``apply_overrides``) and runner paths (``agent.<path>``, applied to the runner cfg). Values may be numbers, integers,
booleans, lists and enumerated strings, which the stock Isaac Lab allowlist (numbers only) could not hold.

``iter_s`` is the measured training speed at 4096 environments on the RTX PRO 6000 of ``ml.g7e`` (5.1 s per iteration); the
example recipes have none (they train nothing).
"""
from __future__ import annotations

import json
from typing import Any

# Isaac Lab / Isaac Sim terms (the same notice the other RL recipes carry)
_EULA = {"class": "nvidia-omniverse",
         "url": "https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html",
         "requires_accept": True,
         "summary": "The training image contains NVIDIA Isaac Sim, used under the NVIDIA Omniverse License Agreement "
                    "(Isaac Lab itself is BSD-3-Clause). fauna-lab is Apache-2.0; the Sprout robot model and the "
                    "example policies are CC BY 4.0 (Fauna Robotics). The policy you train is yours."}

WALK_REWARD_TERMS = (
    "track_lin_vel_xy_exp", "track_ang_vel_z_exp", "dof_torques_l2", "dof_acc_l2", "action_rate_l2",
    "second_order_difference_l2", "dof_pos_limits", "joint_deviation_l1", "hip_deviation_l1", "tight_deviation_l1",
    "loose_deviation_l1", "flat_orientation_l2", "ang_vel_xy_l2", "self_collision", "feet_air_time",
    "both_feet_in_air", "feet_slide", "foot_clearance", "alive", "termination_penalty")
# extra terms of the compliant task (prevent_leaning_back's weight is driven by a curriculum: not offered)
COMPLIANT_REWARD_TERMS = ("action_exceeds_limits", "constellation", "tight_ankle")
ACTIVATIONS = ("elu", "selu", "relu", "lrelu", "tanh", "silu", "gelu")


# a spec is (kind, *args): ("ident",) a class name | ("num", lo, hi) | ("int", lo, hi) | ("bool",) | ("enum", values) |
#   ("pair", lo, hi) a list of two ordered numbers | ("ints", n_min, n_max, lo, hi) a list of integers
def _walk_specs(extra_terms: tuple[str, ...] = ()) -> dict[str, tuple]:
    s: dict[str, tuple] = {}
    for t in WALK_REWARD_TERMS + extra_terms:
        s[f"env.rewards.{t}.weight"] = ("num", -300.0, 300.0)
    s.update({
        "env.events.push_robot.interval_range_s": ("pair", 0.5, 60.0),
        "env.events.push_robot.params.velocity_range.x": ("pair", -3.0, 3.0),
        "env.events.push_robot.params.velocity_range.y": ("pair", -3.0, 3.0),
        "env.commands.base_velocity.ranges.lin_vel_x": ("pair", -2.0, 2.0),
        "env.commands.base_velocity.ranges.lin_vel_y": ("pair", -2.0, 2.0),
        "env.commands.base_velocity.ranges.ang_vel_z": ("pair", -3.0, 3.0),
        "env.commands.base_velocity.resampling_time_range": ("pair", 1.0, 30.0),
        "env.commands.base_velocity.rel_standing_envs": ("num", 0.0, 0.5),
        "env.commands.base_velocity.rel_heading_envs": ("num", 0.0, 1.0),
        "env.commands.base_velocity.rel_turning_envs": ("num", 0.0, 0.5),
        "env.commands.base_velocity.rel_lateral_envs": ("num", 0.0, 0.5),
        "env.commands.base_velocity.rel_forward_backward_envs": ("num", 0.0, 0.5),
        "env.curriculum.command_magnitude.params.final_step": ("int", 1000, 500000),
        # a name registered by a plugin (a component; the platform checks the name only), or fauna-lab's own
        "agent.algorithm.class_name": ("ident",),
        "agent.actor_critic.class_name": ("ident",),
        "agent.algorithm.learning_rate": ("num", 1e-6, 1e-2),
        "agent.algorithm.entropy_coef": ("num", 0.0, 0.1),
        "agent.algorithm.gamma": ("num", 0.9, 0.9999),
        "agent.algorithm.lam": ("num", 0.8, 1.0),
        "agent.algorithm.clip_param": ("num", 0.05, 0.5),
        "agent.algorithm.desired_kl": ("num", 1e-4, 0.1),
        "agent.algorithm.max_grad_norm": ("num", 0.1, 20.0),
        "agent.algorithm.value_loss_coef": ("num", 0.01, 10.0),
        "agent.algorithm.use_clipped_value_loss": ("bool",),
        "agent.algorithm.num_learning_epochs": ("int", 1, 20),
        "agent.algorithm.num_mini_batches": ("int", 1, 32),
        "agent.algorithm.schedule": ("enum", ("adaptive", "fixed")),
        "agent.algorithm.optimizer": ("enum", ("adam", "adamw")),
        "agent.algorithm.weight_decay": ("num", 0.0, 0.1),
        "agent.algorithm.symmetry": ("bool",),
        "agent.algorithm.symmetry_beta": ("num", 0.0, 5.0),
        "agent.num_steps_per_env": ("int", 16, 200),
        "agent.actor_critic.init_noise_std": ("num", 0.1, 2.0),
        "agent.actor_critic.actor.mlp_hidden_dims": ("ints", 2, 5, 32, 1024),
        "agent.actor_critic.actor.activation_fn": ("enum", ACTIVATIONS),
        "agent.actor_critic.critic.mlp_hidden_dims": ("ints", 2, 5, 32, 1024),
        "agent.actor_critic.critic.activation_fn": ("enum", ACTIVATIONS),
        "agent.actor_critic.estimator.mlp_hidden_dims": ("ints", 1, 4, 16, 512),
        "agent.actor_critic.estimator.n_latents": ("int", 4, 64),
        "agent.actor_critic.estimator.num_prototype": ("int", 8, 128),
    })
    return s


WALK_SPECS = _walk_specs()
COMPLIANT_SPECS = {**_walk_specs(COMPLIANT_REWARD_TERMS), "agent.actor_critic.action_lim": ("num", 1.0, 30.0)}

FAUNA_RECIPES: dict[str, dict[str, Any]] = {
    "fauna_sprout_walk": {
        "kind": "rl", "trainer": "fauna_lab", "demo": "D5", "rl_library": "fauna_lab", "presets": "",
        "robot": "sprout", "fauna_config": "configs/walk.yaml", "fauna_task": "Sprout-Walk-Env-v0",
        "display_name": "Sprout walks (fauna-lab, HIM PPO, velocity tracking)",
        "description": "Train the Fauna Robotics Sprout humanoid's velocity-tracking walk with fauna-lab's HIM PPO. The "
                       "result is a deploy bundle (ONNX) that the Sprout firmware runs, checked by the bundle validator.",
        "policy_type": "fauna_bundle", "task": "Sprout-Walk-Env-v0",
        # placeholder defaults: the shipped example was trained for 20000 iterations at 4096 envs. Measure (WP0).
        "defaults": {"iterations": 3000, "num_envs": 4096, "seed": 42}, "smoke": {"iterations": 30, "num_envs": 256},
        "steps_per_env": 100, "iter_s": {"RTX PRO 6000": 5.1}, "min_gpu_memory_gb": 24, "licence": _EULA,
        "video": {}, "reel": [], "reference": None, "eval": {"episodes": 64, "success": None},
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge", "ml.g5.8xlarge", "ml.g7e.8xlarge", "ml.g6.4xlarge"],
        "overrides": WALK_SPECS,
    },
    "fauna_sprout_compliant_walk": {
        "kind": "rl", "trainer": "fauna_lab", "demo": "D5", "rl_library": "fauna_lab", "presets": "",
        "robot": "sprout", "fauna_config": "configs/compliant-walk.yaml", "fauna_task": "Sprout-Compliant-Walk-Env-v0",
        "display_name": "Sprout compliant walk (fauna-lab, FIM PPO)",
        "description": "Train the Sprout humanoid's compliant walk with fauna-lab's FIM PPO (an inverse model of the "
                       "commanded velocity feeds the actor) under the robot's bus-current limits. The result is a deploy bundle.",
        "policy_type": "fauna_bundle", "task": "Sprout-Compliant-Walk-Env-v0",
        "defaults": {"iterations": 3000, "num_envs": 4096, "seed": 42}, "smoke": {"iterations": 30, "num_envs": 256},
        "steps_per_env": 100, "iter_s": {"RTX PRO 6000": 5.1}, "min_gpu_memory_gb": 24, "licence": _EULA,
        "video": {}, "reel": [], "reference": None, "eval": {"episodes": 64, "success": None},
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge", "ml.g5.8xlarge", "ml.g7e.8xlarge", "ml.g6.4xlarge"],
        "overrides": COMPLIANT_SPECS,
    },
}


# The two example policies Fauna ships with fauna-lab (assets/checkpoints, CC BY 4.0): exported to deploy bundles by a
# job of the same image (no training), so they are catalogue models with a job behind them like any other model.
for _src, _name, _cfg, _task, _ck in (
        ("fauna_sprout_walk", "fauna_sprout_walk_example", "configs/walk.yaml", "Sprout-Walk-Env-v0",
         "assets/checkpoints/walk/model.pt"),
        ("fauna_sprout_compliant_walk", "fauna_sprout_compliant_walk_example", "configs/compliant-walk.yaml",
         "Sprout-Compliant-Walk-Env-v0", "assets/checkpoints/compliant-walk/model.pt")):
    FAUNA_RECIPES[_name] = {
        **FAUNA_RECIPES[_src], "import_checkpoint": _ck, "imported_iterations": 20000, "overrides": {},
        "display_name": FAUNA_RECIPES[_src]["display_name"].replace("(fauna-lab,", "(Fauna's example policy,"),
        "description": "Exports the example policy that Fauna Robotics ships with fauna-lab (20000 iterations, CC BY 4.0) to "
                       "a deploy bundle and registers it as a model. Nothing is trained.",
        "defaults": {"iterations": 20000, "num_envs": 16, "seed": 42}, "smoke": {"iterations": 1, "num_envs": 16}, "iter_s": {},
        "instance_types": ["ml.g5.4xlarge", "ml.g7e.2xlarge", "ml.g7e.4xlarge"], "fauna_config": _cfg, "fauna_task": _task}


def is_fauna(recipe: dict | None) -> bool:
    return bool(recipe) and recipe.get("trainer") == "fauna_lab"


def _check(path: str, spec: tuple, v: Any) -> Any:
    kind = spec[0]

    def is_num(x: Any) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")

    if kind == "num":
        if not (is_num(v) and spec[1] <= float(v) <= spec[2]):
            raise ValueError(f"{path} must be a number in [{spec[1]:g}, {spec[2]:g}]")
        return float(v)
    if kind == "int":
        if isinstance(v, bool) or not isinstance(v, int) or not spec[1] <= v <= spec[2]:
            raise ValueError(f"{path} must be an integer in [{spec[1]}, {spec[2]}]")
        return int(v)
    if kind == "bool":
        if not isinstance(v, bool):
            raise ValueError(f"{path} must be true or false")
        return v
    if kind == "ident":
        import re
        if not (isinstance(v, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{1,63}", v)):
            raise ValueError(f"{path} must be a class name (letters, digits and _)")
        return v
    if kind == "enum":
        if v not in spec[1]:
            raise ValueError(f"{path} must be one of {list(spec[1])}")
        return v
    if kind == "pair":
        if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(is_num(x) for x in v)
                and spec[1] <= float(v[0]) <= float(v[1]) <= spec[2]):
            raise ValueError(f"{path} must be [low, high] with {spec[1]:g} <= low <= high <= {spec[2]:g}")
        return [float(v[0]), float(v[1])]
    if kind == "ints":
        _, n_min, n_max, lo, hi = spec
        if not (isinstance(v, (list, tuple)) and n_min <= len(v) <= n_max
                and all(isinstance(x, int) and not isinstance(x, bool) and lo <= x <= hi for x in v)):
            raise ValueError(f"{path} must be a list of {n_min} to {n_max} integers in [{lo}, {hi}]")
        return [int(x) for x in v]
    raise ValueError(f"{path}: unknown spec {spec!r}")


def fauna_overrides(values: dict[str, Any] | None, recipe_name: str) -> list[str]:
    """Validated overrides of a fauna recipe as sorted ``path=<compact JSON>`` strings (no spaces: the job's override
    string is split on whitespace). Raises ValueError naming every path that is not allowed or has a bad value."""
    specs = FAUNA_RECIPES[recipe_name]["overrides"]
    out, problems = [], []
    for path, v in sorted((values or {}).items()):
        if path not in specs:
            problems.append(f"{path!r} cannot be set (see GET /v1/training/recipes for the allowed paths)")
            continue
        try:
            out.append(f"{path}={json.dumps(_check(path, specs[path], v), separators=(',', ':'))}")
        except ValueError as e:
            problems.append(str(e))
    if problems:
        raise ValueError("; ".join(problems))
    return out


def split_overrides(items: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The validated ``path=json`` strings as (env overrides, runner overrides), the ``env.``/``agent.`` prefix removed."""
    env: dict[str, Any] = {}
    agent: dict[str, Any] = {}
    for it in items:
        path, _, raw = it.partition("=")
        root, _, rest = path.partition(".")
        (env if root == "env" else agent)[rest] = json.loads(raw)
    return env, agent
