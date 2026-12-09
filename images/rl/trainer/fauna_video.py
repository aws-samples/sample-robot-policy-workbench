"""fauna-lab's ``scripts/run.py`` with the candidate's plugin and runner overrides (fauna_common.py): plays a checkpoint and records a clip.

    isaaclab.sh -p fauna_video.py --config <yaml with inference_video enabled> --load-model <checkpoint> --max-steps N --headless
                                  [--component-*] [--agent-overrides JSON]

``run.py`` builds the runner with fauna-lab's own classes; a checkpoint of a candidate's own algorithm or critic only loads into the
classes the training registered, so the runner here is built the way training, export and evaluation build theirs. The robot is
driven by the demo schedule (fauna_common.DEMO_SCHEDULE), the camera is pinned at its start, and every frame is checked against
the physics (fauna_clip.py); the last line ``[fauna_video] render_check=<json>`` tells the job whether the clip may be shown.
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

import numpy as np  # noqa: E402
import torch  # noqa: E402

import fauna_clip  # noqa: E402
from fauna_lab.envs.config_overrides import apply_overrides  # noqa: E402
from fauna_lab.envs.launchers import InferenceLauncher  # noqa: E402

PLUGIN = fauna_common.load_plugin(args)
_Base = fauna_common.launcher_class(InferenceLauncher, json.loads(args.agent_overrides), PLUGIN)


class _Launcher(_Base):
    def _load_env_agent_cfg(self) -> None:
        super()._load_env_agent_cfg()
        apply_overrides(self._env_cfg, {k: v for k, v in fauna_common.COMMAND_OVERRIDES.items()
                                        if fauna_common.has_path(self._env_cfg, k)})


# -- the parts of the clip check that need Isaac Sim (fauna_clip.pin_camera takes them as arguments) ---------------------------
def _move_renderer_camera(eye, look, camera_path) -> None:
    # headless, set_camera_view only re-poses the USD camera prim, which the Fabric-backed RTX renderer does not read
    from isaaclab_physx.renderers.kit_viewport_utils import set_kit_renderer_camera_view

    set_kit_renderer_camera_view(eye=eye, target=look, camera_prim_path=camera_path)


def _segmentation(render_product):
    import omni.replicator.core as rep

    annotator = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation_fast", init_params={"colorize": False}, device="cpu")
    annotator.attach([render_product])
    return annotator


def _read_segmentation(annotator):
    d = annotator.get_data()
    if not isinstance(d, dict):
        return None, None
    data = np.asarray(d.get("data"))
    labels = (d.get("info") or {}).get("idToLabels")
    return (data.reshape(data.shape[:2]) if data.ndim >= 2 else None), labels


def _intrinsics(stage):
    def read(camera_path):
        from pxr import UsdGeom

        try:
            c = UsdGeom.Camera(stage.GetPrimAtPath(camera_path))
            return float(c.GetFocalLengthAttr().Get()), float(c.GetHorizontalApertureAttr().Get())
        except Exception:  # noqa: BLE001 - no projection: the check then has no expected travel
            return None
    return read


def _robot_root(env) -> str:
    import re

    root = str(env.scene["robot"].cfg.prim_path).replace("{ENV_REGEX_NS}", "/World/envs/env_0")
    return re.sub(r"env_(\[\^/\]\+|\.\*)", "env_0", root)


def main() -> None:
    launcher = _Launcher(load_config(args.config), checkpoint_path=args.load_model)
    env = launcher._env.unwrapped
    check = fauna_clip.pin_camera(launcher, robot_root=_robot_root(env), move_renderer_camera=_move_renderer_camera,
                                  segmentation=_segmentation, read_segmentation=_read_segmentation,
                                  intrinsics=_intrinsics(env.sim.stage))
    num_steps = launcher.num_inference_steps
    if args.max_steps is not None:
        num_steps = args.max_steps * launcher.decimation_multiplier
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
    launcher.terminate()
    try:                                                          # a fault of the check must not lose the clip's report
        result = check.result() if check is not None else {"verdict": "camera-not-pinned", "publishable": False}
    except Exception as e:  # noqa: BLE001 - reported as a clip that could not be checked (not published)
        result = {"verdict": "check-failed", "publishable": False, "error": repr(e)[:300]}
    print(f"[fauna_video] render_check={json.dumps(result)}", flush=True)


if __name__ == "__main__":
    run(main)          # fauna-lab c2457d8: run() ends the process itself (os._exit)
