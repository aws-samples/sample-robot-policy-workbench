"""Evaluation episodes of exported Isaac Lab policies on identical start states (design §5.11), and the robot check.

Run with the Isaac Lab Python (rl_job.py does, after training):

    isaaclab.sh -p rl_evaluate.py --task Isaac-Cartpole --policy final=<dir>/policy.pt --policy reference=<...>/policy.pt \
        --episodes 64 --seed 42 --success timeout --out eval.json [--robot so101 --library-asset Isaac/Robots/...]

One environment per episode: every environment runs one episode and the first episode of each counts, so ``episodes``
environments give ``episodes`` episodes. Every policy starts from the same seed (``env.reset(seed=...)`` before each),
so the start states are the same for all of them (up to GPU physics non-determinism). Reported per policy: mean return
(the sum of the env's rewards, as rsl_rl's "Mean reward"), its 95 % interval, mean length, the time-out fraction and,
with ``--success``:
  timeout   the episode ran to its time limit (did not fall or fail): locomotion, cartpole
  lift      the object is above ``--lift-m`` at the episode's end (read before the in-step reset)

The robot check (design §5.11): the USD the task spawns, and whether each robots-sim camera's parent link exists in
the spawned robot (``--robot``: the package name; its cameras come from robot.yaml under $ROBOTS_SIM_PACKAGES), and for a
package whose robot comes from Isaac Sim's asset library, whether the task spawns that library asset.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def parse() -> argparse.Namespace:
    from isaaclab.app import add_launcher_args

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", action="append", default=[], help="name=path of an exported TorchScript policy")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--success", default="", help='"timeout", "lift" or "term:<termination term>" (e.g. term:success)')
    ap.add_argument("--lift-m", type=float, default=0.04)
    ap.add_argument("--robot", default="")
    ap.add_argument("--library-asset", default="")
    ap.add_argument("--out", required=True)
    a, rest = ap.parse_known_args()
    lp = argparse.ArgumentParser(add_help=False)
    add_launcher_args(lp)
    la, unknown = lp.parse_known_args(rest)
    for k, v in vars(la).items():
        setattr(a, k, v)
    if unknown:
        print(f"[eval] passing {unknown} to Hydra", flush=True)
    sys.argv = [sys.argv[0]] + [x for x in rest if x not in unknown]
    a.hydra = unknown
    return a


def stats(returns: list[float], lengths: list[int], timeouts: list[bool], successes: list[bool] | None) -> dict:
    n = len(returns)
    if not n:
        return {"episodes": 0}
    mean = sum(returns) / n
    sd = math.sqrt(sum((r - mean) ** 2 for r in returns) / (n - 1)) if n > 1 else 0.0
    out = {"episodes": n, "mean_return": round(mean, 4), "std_return": round(sd, 4),
           "ci95": round(1.96 * sd / math.sqrt(n), 4), "mean_length": round(sum(lengths) / n, 1),
           "timeout_rate": round(sum(timeouts) / n, 4)}
    if successes is not None:
        k = sum(successes)
        out.update(successes=k, success_rate=round(k / n, 4))
    return out


def robot_check(base, a) -> dict:
    """Which USD the task spawned, and whether the robots-sim cameras' parent links are in it."""
    res: dict = {}
    try:
        spawn = base.cfg.scene.robot.spawn
        res["usd"] = str(getattr(spawn, "usd_path", "") or "")
    except Exception as e:  # noqa: BLE001
        res["error"] = f"no scene.robot: {e!r}"
        return res
    if a.library_asset:
        from robots_sim_contracts.rl_robot import equivalent_asset, same_library_asset

        res["library_asset"] = a.library_asset
        res["matches_package"] = same_library_asset(res["usd"], a.library_asset)
        alias = equivalent_asset(res["usd"], a.library_asset)
        if alias:
            res["equivalent_asset"] = alias            # a documented equivalent (rl_robot.LIBRARY_EQUIVALENTS)
    if a.robot:
        import os

        import yaml

        from robots_sim_contracts.rl_robot import camera_specs

        root = Path(os.environ.get("ROBOTS_SIM_PACKAGES", "/opt/ml/rl_work/packages")) / "robots" / a.robot
        if (root / "robot.yaml").is_file():
            doc = yaml.safe_load((root / "robot.yaml").read_text())
            # the links of the USD file the task spawned (the stage's env prims are cloned and patterned: read the file)
            from robots_sim_contracts.validate import usd_links_and_joints

            links = (usd_links_and_joints(Path(res["usd"])) or (set(), set()))[0] if Path(res["usd"]).is_file() else set()
            parents = sorted({c["parent"] for c in camera_specs(doc)})
            missing = [p for p in parents if p not in links] if links else []
            res.update(camera_parents=parents, missing_camera_parents=missing,
                       usd_is_package=res["usd"].startswith(str(root)))
            if not a.library_asset:
                res["matches_package"] = res["usd_is_package"] and not missing
    return res


def main() -> int:
    a = parse()
    import contextlib

    import gymnasium as gym
    from isaaclab.app import launch_simulation

    import isaaclab_tasks  # noqa: F401
    from isaaclab.cli import load_external_tasks
    from isaaclab_tasks.utils import resolve_task_config

    load_external_tasks()
    # the job's Hydra presets (physics=isaacsim_physx...): the policy is evaluated on the physics it was trained on
    env_cfg, _ = resolve_task_config(a.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=a.hydra or None)
    env_cfg.scene.num_envs = a.episodes
    env_cfg.seed = a.seed
    result: dict = {"task": a.task, "seed": a.seed, "episodes": a.episodes, "success": a.success or None, "policies": {}}
    with launch_simulation(env_cfg, a), contextlib.ExitStack():
        import torch
        from tensordict import TensorDict

        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        env = RslRlVecEnvWrapper(gym.make(a.task, cfg=env_cfg))
        base = env.unwrapped
        result["robot"] = robot_check(base, a)
        n = a.episodes
        max_steps = int(base.max_episode_length) + 5
        obj = base.scene["object"] if a.success == "lift" and "object" in base.scene.keys() else None
        for spec in a.policy:
            name, _, path = spec.partition("=")
            policy = torch.jit.load(path, map_location=base.device).eval()
            if len(list(policy.forward.schema.arguments)) > 2:
                # rsl_rl's CNN export takes (obs_1d, [images]) in the model's own group order, which the exported file
                # does not record: camera policies are shown in the reel (Isaac Lab's play) but not evaluated here
                result["policies"][name] = {"episodes": 0, "skipped": "multi-input (camera) policy", "path": path}
                print(f"[eval] {name}: skipped (multi-input policy)", flush=True)
                Path(a.out).write_text(json.dumps(result, indent=1))
                continue
            if hasattr(policy, "reset"):
                with contextlib.suppress(Exception):
                    policy.reset()
            obs_dict, _ = base.reset(seed=a.seed)    # the same start states for every policy
            obs = TensorDict(obs_dict, batch_size=[n])
            ret = torch.zeros(n, device=base.device)
            length = torch.zeros(n, dtype=torch.long, device=base.device)
            done = torch.zeros(n, dtype=torch.bool, device=base.device)
            final_ret = torch.zeros(n, device=base.device)
            final_len = torch.zeros(n, dtype=torch.long, device=base.device)
            timeout = torch.zeros(n, dtype=torch.bool, device=base.device)
            success = torch.zeros(n, dtype=torch.bool, device=base.device)
            z_prev = (obj.data.root_pos_w[:, 2] - base.scene.env_origins[:, 2]).clone() if obj is not None else None
            terms: dict[str, float] = {}           # which terminations fired (Isaac Lab's Episode_Termination/<name>)
            term_hit = torch.zeros(n, dtype=torch.bool, device=base.device)
            succ_term = a.success.split(":", 1)[1] if a.success.startswith("term:") else None
            for _ in range(max_steps):
                with torch.inference_mode():
                    act = policy(obs["policy"] if hasattr(obs, "keys") else obs)
                obs, rew, dones, extras = env.step(act)
                live = ~done
                ret += rew * live
                length += live.long()
                ended = dones.bool() & live
                if ended.any():
                    tm = getattr(base, "termination_manager", None)       # which term ended each first episode
                    for term in (getattr(tm, "active_terms", None) or []):
                        terms[term] = terms.get(term, 0.0) + float(tm.get_term(term)[ended].sum())
                    if succ_term and tm is not None and succ_term in (tm.active_terms or []):
                        term_hit[ended] = tm.get_term(succ_term).bool()[ended]
                    final_ret[ended], final_len[ended] = ret[ended], length[ended]
                    to = extras.get("time_outs")
                    if to is not None:
                        timeout[ended] = to.bool()[ended]
                    else:                    # a finite-horizon task: no time-out flag; the full length is one
                        timeout[ended] = (length >= int(base.max_episode_length))[ended]
                    if z_prev is not None:
                        success[ended] = z_prev[ended] > a.lift_m
                    done |= ended
                if z_prev is not None:
                    z_prev = (obj.data.root_pos_w[:, 2] - base.scene.env_origins[:, 2]).clone()
                if bool(done.all()):
                    break
            k = done.cpu().tolist()
            rets = [float(x) for x, d in zip(final_ret.cpu().tolist(), k) if d]
            lens = [int(x) for x, d in zip(final_len.cpu().tolist(), k) if d]
            tos = [bool(x) for x, d in zip(timeout.cpu().tolist(), k) if d]
            succ = None
            if a.success.startswith("term:"):            # the task's own success termination ended the episode
                succ = [bool(x) for x, d in zip(term_hit.cpu().tolist(), k) if d]
            elif a.success == "timeout":
                succ = tos
            elif a.success == "lift":
                succ = [bool(x) for x, d in zip(success.cpu().tolist(), k) if d]
            result["policies"][name] = {**stats(rets, lens, tos, succ), "unfinished": n - len(rets), "path": path,
                                       "terminations": {k: int(v) for k, v in terms.items()}}
            print(f"[eval] {name}: {json.dumps(result['policies'][name])}", flush=True)
            # written inside the simulation context and after every policy: closing the app can end the process
            # (the first full run lost its results this way)
            Path(a.out).write_text(json.dumps(result, indent=1))
        print("[eval] done", flush=True)
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
