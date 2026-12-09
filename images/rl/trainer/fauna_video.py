"""fauna-lab's ``scripts/run.py`` with the candidate's plugin and runner overrides (fauna_common.py): plays a checkpoint and records a clip.

    isaaclab.sh -p fauna_video.py --config <yaml with inference_video enabled> --load-model <checkpoint> --max-steps N --headless
                                  [--component-*] [--agent-overrides JSON]

``run.py`` builds the runner with fauna-lab's own classes; a checkpoint of a candidate's own algorithm or critic only loads into the
classes the training registered, so the runner here is built the way training, export and evaluation build theirs.
"""
import argparse
import os
import sys
from pathlib import Path

FAUNA = Path(os.environ.get("FAUNA_LAB_PATH", "/opt/fauna-lab"))
sys.path.insert(0, str(FAUNA / "scripts"))

from _app import launch, load_config, run  # noqa: E402

import fauna_common  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", required=True)
parser.add_argument("--load-model", required=True)
parser.add_argument("--max-steps", type=int, default=None, help="stop after this many control steps")
fauna_common.add_arguments(parser)
args, simulation_app = launch(parser)

import json  # noqa: E402

import torch  # noqa: E402

from fauna_lab.envs.config_overrides import apply_overrides  # noqa: E402
from fauna_lab.envs.launchers import InferenceLauncher  # noqa: E402

# the command term must not resample or follow a heading: the schedule below is the command (the evaluator does the same)
COMMAND_OVERRIDES = {
    "commands.base_velocity.heading_command": False,
    "commands.base_velocity.resampling_time_range": (1.0e7, 1.0e7),
    "commands.base_velocity.rel_standing_envs": 0.0,
    "commands.base_velocity.rel_turning_envs": 0.0,
    "commands.base_velocity.rel_lateral_envs": 0.0,
    "commands.base_velocity.rel_forward_backward_envs": 0.0,
}

PLUGIN = fauna_common.load_plugin(args)
_Base = fauna_common.launcher_class(InferenceLauncher, json.loads(args.agent_overrides), PLUGIN)


def _has(cfg, path: str) -> bool:
    obj = cfg
    for part in path.split("."):
        if not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True


class _Launcher(_Base):
    def _load_env_agent_cfg(self) -> None:
        super()._load_env_agent_cfg()
        apply_overrides(self._env_cfg, {k: v for k, v in COMMAND_OVERRIDES.items() if _has(self._env_cfg, k)})


def _fixed_camera(launcher) -> bool:
    """fauna-lab's recorder moves its camera with the robot (eye and look-at are offsets from the robot's position every frame), so a
    walking robot stays in the same place in the picture and the clip looks still. Pin the camera where it starts: the robot walks
    across the frame. Replaces the frame source of the launcher's ``ClipRecorder``; changes nothing else."""
    env = launcher._env.unwrapped
    p0 = env.scene["robot"].data.root_pos_w[0].detach().cpu().tolist()
    vis = [v for v in (getattr(env.sim, "visualizers", None) or [])
           if getattr(v.cfg, "visualizer_type", None) == "kit" and hasattr(v, "render_rgb_array")]
    recorders = [w.recorder for w in _wrappers(launcher._env) if hasattr(getattr(w, "recorder", None), "_frame_source")]
    if not vis or not recorders:
        print(f"[fauna_video] camera not pinned (visualizers {len(vis)}, recorders {len(recorders)}): it follows the robot", flush=True)
        return False
    eye = tuple(p0[i] + DEMO_CAMERA_EYE[i] for i in range(3))
    look = tuple(p0[i] + DEMO_CAMERA_LOOKAT[i] for i in range(3))

    import numpy as np

    from isaaclab_physx.renderers.kit_viewport_utils import set_kit_renderer_camera_view

    def frame(_vis=vis[0]):
        _vis.set_camera_view(eye, look)
        # headless, set_camera_view only re-poses the USD camera prim, which the Fabric-backed RTX renderer does not read;
        # this moves the renderer's camera too (as fauna-lab c2457d8's own kit_frame_source does)
        set_kit_renderer_camera_view(eye=eye, target=look,
                                     camera_prim_path=getattr(_vis, "_controlled_camera_path", None) or "/OmniverseKit_Persp")
        img = _vis.render_rgb_array()
        small = np.asarray(img)[::8, ::8, :3].astype(np.float32).mean(axis=2)          # how much the picture changes
        if IMAGE["first"] is None:
            IMAGE["first"] = small
        else:
            IMAGE["change"] = max(IMAGE["change"], float(np.abs(small - IMAGE["first"]).mean()))
        return img
    for rec in recorders:
        rec._frame_source = frame
    print(f"[fauna_video] camera pinned at {[round(x, 2) for x in eye]} looking at {[round(x, 2) for x in look]}", flush=True)
    return True


def _wrappers(env):
    """The gym wrappers around the env, outermost first."""
    out, cur = [], env
    while cur is not None and len(out) < 20:
        out.append(cur)
        cur = getattr(cur, "env", None)
    return out


# the largest change of the picture from its first frame (grey levels): with the camera pinned, a robot that walks changes it; a render
# that does not follow the physics (the robot drawn in its first pose) does not
IMAGE = {"first": None, "change": 0.0}

# where the fixed camera stands, from the robot's start: behind and to the side, high enough to see 2 m of walk and the turn
DEMO_CAMERA_EYE = (-1.0, -4.0, 1.6)
DEMO_CAMERA_LOOKAT = (1.2, 0.0, 0.4)


def main() -> None:
    launcher = _Launcher(load_config(args.config), checkpoint_path=args.load_model)
    _fixed_camera(launcher)
    num_steps = launcher.num_inference_steps
    if args.max_steps is not None:
        num_steps = args.max_steps * launcher.decimation_multiplier
    env = launcher._env.unwrapped
    robot = env.scene["robot"]
    term = env.command_manager.get_term("base_velocity")
    command = term.vel_command_b if hasattr(term, "vel_command_b") else term.current_command     # a keyboard term in a viewer run
    mult = launcher.decimation_multiplier
    start = None
    step = 0
    while simulation_app.is_running() and step < num_steps:       # the loop of scripts/run.py, with the demo's commands
        if launcher.physics_paused:
            launcher.render_only()
            continue
        if step % mult == 0:
            command[:] = torch.tensor(fauna_common.demo_command(step // mult), device=command.device, dtype=command.dtype)
            with torch.inference_mode():
                outputs = launcher.run_inference(launcher.get_measurements())
            if start is None:
                start = robot.data.root_pos_w[0, :2].clone()
            if (step // mult) % 50 == 0:                              # once a second: where the robot is and what it is told to do
                p, v = robot.data.root_pos_w[0], robot.data.root_lin_vel_b[0]
                print(f"[fauna_video] t={(step // mult) / 50:.1f}s pos=({float(p[0]):.2f},{float(p[1]):.2f},{float(p[2]):.2f}) "
                      f"vel_b=({float(v[0]):.2f},{float(v[1]):.2f}) cmd=({float(command[0, 0]):.2f},{float(command[0, 1]):.2f},"
                      f"{float(command[0, 2]):.2f}) episode_step={int(env.episode_length_buf[0])}", flush=True)
        launcher.step(outputs)
        launcher.reset_carry_on_done()
        if launcher.warn_max_current:
            launcher.check_and_warn_current_limit()
        step += 1
    if start is not None:                                         # how far the robot walked: a clip of a standing robot is a failure
        moved = float(torch.linalg.norm(robot.data.root_pos_w[0, :2] - start))
        print(f"[fauna_video] moved={moved:.2f} m in {step // mult} control steps", flush=True)
    if IMAGE["first"] is not None:
        print(f"[fauna_video] image_change={IMAGE['change']:.2f}", flush=True)
    launcher.terminate()


if __name__ == "__main__":
    run(main)          # fauna-lab c2457d8: run() ends the process itself (os._exit)
