"""Score a Fauna deploy bundle on seeded velocity-tracking episodes in fauna-lab's own simulation (the T1 evaluator).

Runs in the fauna-lab checkout under Isaac Lab's Python, like ``scripts/run.py``:

    isaaclab.sh -p fauna_evaluate.py --config <yaml> --load-model <checkpoint> --bundle <bundle dir> \\
        --episodes 64 --seed 4242 --terrain flat --out evaluation.json

What is scored is the **exported graph**, not the PyTorch actor: every control step the observations the robot computes
(fauna-lab's own ``get_measurements``, the bridge the exporter uses) go through ``fauna_runtime.BundleRunner`` (ONNX
Runtime) and its ``actions`` output steps the simulation, as ``run.py`` steps it with the wrapper's. The checkpoint is
needed only to build fauna-lab's environment bridge; no output of the PyTorch policy is used.

The harness is fixed here, not by the candidate: the terrain, 20 s per episode, a velocity command that changes every 5 s
(drawn per episode from ``COMMAND_RANGES``, inside every shipped bundle's declared ranges), two pushes per episode of
``PUSH_MPS`` at fixed times, the tolerances and the fall rule. Everything random is drawn from ``numpy`` generators seeded by
(seed, episode), so two policies are scored on the same commands and pushes. Each episode counts once: from its first fall
on it scores nothing. Per episode:

  tracking_score   share of the 1000 control steps with the base's linear velocity within ``TOL_LIN`` of the command and the
                   yaw rate within ``TOL_ANG``, 0 after a fall (the dense score a search can climb)
  fell, fall_step  the base tilted by more than ``FALL_TILT_RAD`` or came lower than ``FALL_HEIGHT_M`` above the ground
  rms_lin, rms_ang root-mean-square tracking errors (m/s, rad/s) over the steps before a fall
  peak_current_a   the largest ``measured_total_current`` of the robot's bus model during the episode
  action_rate      mean absolute change of the raw action between control steps
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

FAUNA = Path(os.environ.get("FAUNA_LAB_PATH", "/opt/fauna-lab"))
sys.path.insert(0, str(FAUNA / "scripts"))

from _app import launch, load_config, run  # noqa: E402

STEPS = 1000                          # control steps per episode: 20 s at 50 Hz
SEGMENT_STEPS = 250                   # a new command every 5 s
COMMAND_RANGES = {"vx": (-0.4, 0.4), "vy": (-0.3, 0.3), "wz": (-0.8, 0.8)}
PUSH_STEPS = (350, 700)               # 7 s and 14 s
PUSH_MPS = 0.4                        # a push adds up to this to the base velocity, in x and y
TOL_LIN, TOL_ANG = 0.25, 0.35         # m/s, rad/s
FALL_TILT_RAD, FALL_HEIGHT_M = 0.9, 0.35

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", required=True)
parser.add_argument("--load-model", required=True, help="a checkpoint: only to build the environment bridge")
parser.add_argument("--bundle", required=True)
parser.add_argument("--episodes", type=int, default=64)
parser.add_argument("--seed", type=int, default=4242)
parser.add_argument("--terrain", default="flat", help="a fauna-lab terrain generator: flat | uneven | ...")
parser.add_argument("--out", required=True)
import fauna_common  # noqa: E402

fauna_common.add_arguments(parser)
args, simulation_app = launch(parser)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fauna_lab.envs.config_overrides import apply_overrides  # noqa: E402
from fauna_lab.envs.launchers import InferenceLauncher  # noqa: E402
from robots_sim_contracts.fauna_runtime import BundleRunner, RuntimeConfig, load_bundle  # noqa: E402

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


class _Launcher(_Base):
    def _load_env_agent_cfg(self) -> None:
        super()._load_env_agent_cfg()
        overrides = {k: v for k, v in COMMAND_OVERRIDES.items() if _has(self._env_cfg, k)}
        apply_overrides(self._env_cfg, overrides)


def _has(cfg, path: str) -> bool:
    obj = cfg
    for part in path.split("."):
        if not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True


def _write_velocity(robot, vel) -> None:
    """Set the root velocities (world frame, [n, 6]); Isaac Lab 3 names the call after the frame it sets."""
    for name in ("write_root_velocity_to_sim", "write_root_com_velocity_to_sim"):
        if hasattr(robot, name):
            getattr(robot, name)(vel)
            return
    raise AttributeError("the articulation has no write_root_velocity_to_sim")


def schedules(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(commands [n, STEPS, 3], pushes [n, len(PUSH_STEPS), 2]): the same for every policy."""
    cmd = np.zeros((n, STEPS, 3), np.float32)
    push = np.zeros((n, len(PUSH_STEPS), 2), np.float32)
    for e in range(n):
        g = np.random.default_rng([seed, e])
        for k in range(STEPS // SEGMENT_STEPS):
            lo, hi = zip(*COMMAND_RANGES.values())
            cmd[e, k * SEGMENT_STEPS:(k + 1) * SEGMENT_STEPS] = g.uniform(lo, hi).astype(np.float32)
        push[e] = g.uniform(-PUSH_MPS, PUSH_MPS, size=push[e].shape)
    return cmd, push


def main() -> None:
    n = args.episodes
    exp_cfg = load_config(args.config)
    exp_cfg["inference"].update(num_envs=n, episode_length=10 * STEPS, run_name="")
    exp_cfg.setdefault("environment", {}).update(terrain_type=args.terrain, seed=args.seed)
    exp_cfg.pop("inference_video", None)
    bundle = load_bundle(args.bundle)
    runner = BundleRunner(bundle, batch=n, config=RuntimeConfig())
    launcher = _Launcher(exp_cfg, checkpoint_path=args.load_model)
    genv = launcher._env
    env = genv.unwrapped
    robot = env.scene["robot"]
    term = env.command_manager.get_term("base_velocity")
    mult = launcher.decimation_multiplier
    dev = env.device
    cmds, pushes = schedules(args.seed, n)
    cmds_t = torch.from_numpy(cmds).to(dev)
    names = bundle.policy_inputs
    ok = torch.ones(n, dtype=torch.bool, device=dev)                   # still counted: no fall yet
    score = torch.zeros(n, device=dev)
    sq_lin = torch.zeros(n, device=dev)
    sq_ang = torch.zeros(n, device=dev)
    n_steps = torch.zeros(n, device=dev)
    fall_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    peak = torch.zeros(n, device=dev)
    arate = torch.zeros(n, device=dev)
    prev_actions = None
    actions_t = None

    with torch.inference_mode():
        for k in range(STEPS):
            term.vel_command_b[:] = cmds_t[:, k, :]
            meas = launcher.get_measurements()
            obs = {name: np.nan_to_num(meas[name].detach().float().cpu().numpy(), nan=0.0, posinf=1e3, neginf=-1e3).clip(-1e3, 1e3)
                   for name in names}
            res = runner.step(obs)
            actions = res.extras["actions"] if "actions" in res.extras else None
            if actions is None:
                raise RuntimeError("the bundle has no 'actions' output: fauna-lab steps its environment with it")
            actions_t = torch.from_numpy(actions).to(dev)
            if "measured_total_current" in meas:
                peak = torch.maximum(peak, torch.where(ok, meas["measured_total_current"].reshape(n).float(), peak))
            if prev_actions is not None:
                arate += torch.where(ok, (actions_t - prev_actions).abs().mean(dim=1), torch.zeros_like(arate))
            prev_actions = actions_t
            for _ in range(mult):
                genv.step(actions_t)
            if k in PUSH_STEPS:
                v = robot.data.root_vel_w.clone()
                d = torch.from_numpy(pushes[:, PUSH_STEPS.index(k), :]).to(dev)
                v[:, 0:2] += d
                _write_velocity(robot, v)
            lin = robot.data.root_lin_vel_b[:, :2]
            ang = robot.data.root_ang_vel_b[:, 2]
            cmd = cmds_t[:, k, :]
            e_lin = torch.linalg.norm(lin - cmd[:, :2], dim=1)
            e_ang = (ang - cmd[:, 2]).abs()
            tilt = torch.acos(torch.clamp(-robot.data.projected_gravity_b[:, 2], -1.0, 1.0))
            height = robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
            down = (tilt > FALL_TILT_RAD) | (height < FALL_HEIGHT_M)
            newly = ok & down
            fall_step[newly] = k
            ok &= ~down
            good = ok & (e_lin < TOL_LIN) & (e_ang < TOL_ANG)
            score += good.float()
            sq_lin += torch.where(ok, e_lin ** 2, torch.zeros_like(e_lin))
            sq_ang += torch.where(ok, e_ang ** 2, torch.zeros_like(e_ang))
            n_steps += ok.float()

    s = (score / STEPS).cpu().numpy()
    rms_lin = torch.sqrt(sq_lin / n_steps.clamp(min=1)).cpu().numpy()
    rms_ang = torch.sqrt(sq_ang / n_steps.clamp(min=1)).cpu().numpy()
    fell = (fall_step >= 0).cpu().numpy()
    half = 1.96 * float(np.std(s, ddof=1)) / math.sqrt(n) if n > 1 else None
    out = {
        "harness": {"steps": STEPS, "segment_steps": SEGMENT_STEPS, "command_ranges": COMMAND_RANGES, "push_steps": PUSH_STEPS,
                    "push_mps": PUSH_MPS, "tol_lin": TOL_LIN, "tol_ang": TOL_ANG, "fall_tilt_rad": FALL_TILT_RAD,
                    "fall_height_m": FALL_HEIGHT_M, "terrain": args.terrain, "seed": args.seed},
        "episodes": n,
        "tracking_score": {"mean": float(s.mean()), "ci95": half},
        "fall_rate": float(fell.mean()),
        "rms_lin": float(rms_lin.mean()), "rms_ang": float(rms_ang.mean()),
        "peak_current_a": float(peak.max().item()), "action_rate": float((arate / STEPS).mean().item()),
        "per_episode": [{"tracking_score": float(s[i]), "fell": bool(fell[i]), "fall_step": int(fall_step[i]),
                         "rms_lin": float(rms_lin[i]), "rms_ang": float(rms_ang[i]), "peak_current_a": float(peak[i])}
                        for i in range(n)],
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("[fauna_evaluate] " + json.dumps({k: v for k, v in out.items() if k not in ("per_episode", "harness")}), flush=True)
    launcher.terminate()


if __name__ == "__main__":
    run(main)          # fauna-lab c2457d8: run() ends the process itself (os._exit)
