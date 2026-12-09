"""What every fauna-lab process of a Sprout job shares: the plugin and the runner overrides of the candidate.

The training, the export and the evaluation each build fauna-lab's runner from its registered configuration, and a checkpoint
only loads into the same networks it was trained with. So all three apply the candidate's runner overrides (``agent.*``) and
its plugin (``register`` and the environment patches) the same way, through :func:`launcher_class`. Import this module only
after Isaac Sim has started (``_app.launch``): it imports fauna-lab.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def add_arguments(parser) -> None:
    parser.add_argument("--agent-overrides", default="{}")
    parser.add_argument("--component-dir", default=None, help="a plugin's folder (fauna_plugin.py)")
    parser.add_argument("--component-register", default=None)
    parser.add_argument("--component-params", default="{}")
    parser.add_argument("--component-train", default=None, help="a plugin's whole-trainer entry (level 5)")


def load_plugin(args) -> Any:
    """The PluginAPI after the candidate's ``register`` ran (None without a plugin). Call before building a launcher."""
    if not (args.component_dir and args.component_register):
        return None
    import fauna_plugin
    from fauna_lab.rl import fauna_on_policy_runner as runner_module

    api = fauna_plugin.PluginAPI(runner_module)
    fauna_plugin.load_plugin(Path(args.component_dir), args.component_register, json.loads(args.component_params), api)
    return api


def launcher_class(base: type, agent_overrides: dict[str, Any], plugin: Any) -> type:
    """``base`` (a fauna-lab launcher) that applies the plugin's environment patches and the runner overrides to the configs
    it loads, before the runner is built."""
    from fauna_lab.envs.config_overrides import apply_overrides

    class _Launcher(base):  # type: ignore[misc, valid-type]
        def _load_env_agent_cfg(self) -> None:
            super()._load_env_agent_cfg()
            if plugin is not None:
                plugin.apply_env_patches(self._env_cfg)
            if agent_overrides:
                apply_overrides(self._agent_cfg, agent_overrides)
                print(f"[fauna] runner overrides applied: {json.dumps(agent_overrides, sort_keys=True)}", flush=True)
            if plugin is not None and plugin.exporter is not None:
                from fauna_lab.rl.inference.policy_wrapper import PolicyWrapper
                if not issubclass(plugin.exporter, PolicyWrapper):
                    raise TypeError(f"the plugin's exporter {plugin.exporter.__name__} is not a PolicyWrapper subclass")
                self._agent_cfg.exporter = plugin.exporter

    return _Launcher


def load_pipeline(args) -> Any:
    """The plugin's ``train`` entry (level 5) as a function, or None."""
    if not (args.component_dir and getattr(args, "component_train", None)):
        return None
    import fauna_plugin

    return fauna_plugin.entry_point(Path(args.component_dir), args.component_train)


# The commands of a demo clip. fauna-lab's play loop takes its commands from a keyboard (or, headless, from a random generator that did
# not move the robot in our clips), so the clip drives the robot itself with a short schedule inside the ranges of the evaluation
# (vx +-0.4 m/s, vy +-0.3 m/s, wz +-0.8 rad/s): stand, walk forward, walk and turn, step sideways, walk forward.
DEMO_SCHEDULE = [(1.0, (0.0, 0.0, 0.0)), (3.0, (0.4, 0.0, 0.0)), (2.5, (0.3, 0.0, 0.6)), (1.5, (0.2, 0.25, 0.0)), (2.0, (0.4, 0.0, 0.0))]
MIN_DEMO_TRAVEL_M = 0.5


def demo_command(step: int, control_hz: float = 50.0) -> tuple[float, float, float]:
    """The (vx, vy, wz) of control step ``step`` of the demo schedule (the last segment goes on after the schedule ends)."""
    t = step / control_hz
    for seconds, cmd in DEMO_SCHEDULE:
        if t < seconds:
            return cmd
        t -= seconds
    return DEMO_SCHEDULE[-1][1]


# The command term of a demo clip and of the render probe must not resample or follow a heading: the schedule above is the
# command (the evaluator does the same). Paths into fauna-lab's play env cfg; a path the env cfg lacks is skipped.
COMMAND_OVERRIDES = {
    "commands.base_velocity.heading_command": False,
    "commands.base_velocity.resampling_time_range": (1.0e7, 1.0e7),
    "commands.base_velocity.rel_standing_envs": 0.0,
    "commands.base_velocity.rel_turning_envs": 0.0,
    "commands.base_velocity.rel_lateral_envs": 0.0,
    "commands.base_velocity.rel_forward_backward_envs": 0.0,
}


def has_path(cfg, path: str) -> bool:
    """Whether the dotted ``path`` exists on the config object ``cfg``."""
    obj = cfg
    for part in path.split("."):
        if not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True
