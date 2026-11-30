"""Roll out a trained Isaac Lab expert with the robot's cameras and write a LeRobot v3 dataset (design §5.11).

Run with the Isaac Lab Python (rl_job.py does, after export, when the hyperparameter ``record_episodes`` > 0):

    isaaclab.sh -p record_expert.py --task RobotsSim-Lift-Cube-SO101 --policy <bundle>/policy.pt \
        --robot-yaml <so101 robot.yaml> --out <dir> --episodes 50 --num_envs 8 --instruction "Lift the red cube"

The cameras are the robot package's own (``robot.yaml: sensors.cameras``: parent link, pose, focal length, aperture,
resolution), attached to the same links, so the frames are what the robots-sim simulator renders for that robot. State and
action are in the robot's dataset units (``dataset_spec``: motor units through ``to_motor``), at 30 Hz (one policy step).
The action is the joint position target the expert commands in that step (arm targets and the gripper's binary target).
Labels: ``next.reward`` = the env's reward, ``next.success`` = the cube held above ``--lift-m`` from that frame on, one
episode per environment reset. Episodes that end early (the cube dropped) are kept, labelled unsuccessful.

The writer is robots-sim's own (images/dataset/robots_sim_dataset/lerobot_v3.py: the LeRobot v3.0 layout without
PyTorch or LeRobot), copied into the image.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def parse() -> argparse.Namespace:
    from isaaclab.app import add_launcher_args

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", required=True, help="exported TorchScript policy (policy.pt)")
    ap.add_argument("--robot-yaml", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--num_envs", type=int, default=8)
    ap.add_argument("--instruction", default="Lift the red cube")
    ap.add_argument("--lift-m", type=float, default=0.04)
    ap.add_argument("--min-grip-rad", type=float, default=0.0,
                    help="a success also needs the gripper open at least this far while the cube is up (the cube "
                         "between the jaws); 0: no check")
    ap.add_argument("--gripper-joint", default="gripper")
    ap.add_argument("--only-success", action="store_true",
                    help="write only episodes that end with the cube held; keep rolling out (at most --max-attempts "
                         "x --episodes finished episodes) until --episodes of them are written")
    ap.add_argument("--max-attempts", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--replay-object", default="Cube",
                    help="the scene object the task's 'object' is in robots-sim (meta/replay.json, design §5.11)")
    ap.add_argument("--randomisation-task", default="",
                    help="the robots-sim task package whose randomisation the episodes get (lights, camera mounts), at "
                         "the level of ROBOTS_SIM_RANDOMISATION (design §5.7); the env config turns the object")
    # Isaac Lab's launcher parses sys.argv again inside launch_simulation (Kit's AppLauncher), and rejects this script's
    # flags (seen in the first job). Parse what is ours, give the launcher its own parser, and leave sys.argv with only
    # what the launcher understands, as Isaac Lab's train.py does.
    a, rest = ap.parse_known_args()
    lp = argparse.ArgumentParser(add_help=False)
    add_launcher_args(lp)
    la, unknown = lp.parse_known_args(rest)
    for k, v in vars(la).items():
        setattr(a, k, v)
    if unknown:
        print(f"[record] passing {unknown} to Hydra", flush=True)
    sys.argv = [sys.argv[0]] + [x for x in rest if x not in unknown]
    a.hydra = unknown                      # presets (physics=...): the expert runs on the physics it was trained on
    a.enable_cameras = True
    return a


def add_cameras(env_cfg, robot_doc: dict) -> list[dict]:
    """The robot package's cameras as Isaac Lab tiled cameras on the same links (robots_sim_rl_envs.packages: the
    shared builder, so the expert's frames are what the simulator renders)."""
    from robots_sim_contracts.rl_robot import camera_specs
    from robots_sim_rl_envs.packages import cameras

    specs = camera_specs(robot_doc)
    for name, cfg in cameras({"cameras": specs}).items():
        setattr(env_cfg.scene, f"{name}_cam", cfg)
    return [c for c in (robot_doc.get("sensors") or {}).get("cameras") or []]


def held_mask(lifted):
    """``next.success`` per frame: True from the first frame after which the cube stays lifted to the episode's end
    (an episode that ends with the cube down has none)."""
    import numpy as np

    lifted = np.asarray(lifted, dtype=bool)
    held = np.zeros(len(lifted), dtype=bool)
    if len(lifted) and lifted[-1]:
        first = 0 if lifted.all() else len(lifted) - int(np.argmax(~lifted[::-1]))
        held[first:] = True
    return held


def held_in_jaws(b: dict, min_grip_rad: float) -> bool:
    """The cube was up with the gripper open by at least ``min_grip_rad`` (the cube between the jaws) for most of
    the frames it was up."""
    up = [g for g, lifted in zip(b["grip"], b["lifted"]) if lifted]
    return bool(up) and sum(g >= min_grip_rad for g in up) * 2 > len(up)


def episode_from_buffer(b: dict, instruction: str, env_index: int, *, min_frames: int = 10):
    """One environment's finished episode as EpisodeFrames, or None if it is too short to keep."""
    import numpy as np

    from robots_sim_dataset.episode import EpisodeFrames

    n = len(b["t"])
    if n < min_frames:
        return None
    held = held_mask(b["lifted"])
    return EpisodeFrames(times=np.array(b["t"], dtype=np.float64), state=np.array(b["state"], dtype=np.float32),
                         action=np.array(b["action"], dtype=np.float32), images=b["images"],
                         reward=np.array(b["reward"], dtype=np.float32), success=held,
                         done=np.eye(1, n, n - 1, dtype=bool)[0], task=instruction,
                         meta={"success": bool(held[-1]), "failure_reason": None if held[-1] else "not lifted",
                               "source": "isaaclab_expert", "env": env_index})


class _EpisodeRandomiser:
    """The task's lights and camera mounting per recorded episode (design §5.7), the values robots-sim's simulator
    applies (``robots_sim_contracts.randomisation``). Camera offsets are per environment; the scene's lights are shared
    by all environments, so the light factor changes when environment 0 starts an episode and every episode records
    the factor it started with."""

    def __init__(self, task_doc: dict, level: float, seed: int, num_envs: int, cams: list[dict], robot_doc: dict) -> None:
        import omni.usd
        from pxr import Usd, UsdGeom, UsdLux

        from robots_sim_contracts.rl_robot import camera_specs

        self.task, self.level, self.seed, self.count = task_doc, level, seed, 0
        self.names = [c["name"] for c in cams]
        stage = omni.usd.get_context().get_stage()
        kinds = tuple(getattr(UsdLux, n) for n in ("BoundableLightBase", "NonboundableLightBase") if hasattr(UsdLux, n))
        self.lights = []
        for prim in Usd.PrimRange(stage.GetPseudoRoot()):
            if prim.HasAPI(UsdLux.LightAPI) or any(prim.IsA(k) for k in kinds):
                attr = UsdLux.LightAPI(prim).GetIntensityAttr()
                if attr.Get() is not None:
                    self.lights.append((attr, float(attr.Get())))
        self.light_scale = 1.0
        prims = {s["name"]: s["prim"] for s in camera_specs(robot_doc)}
        # each environment's camera prims: their authored translate and orient ops and values
        self.mounts: list[dict] = []
        for e in range(num_envs):
            m = {}
            for n in self.names:
                prim = stage.GetPrimAtPath(f"/World/envs/env_{e}/Robot/{prims[n]}")
                if not prim.IsValid():
                    continue
                ops = {op.GetOpType(): op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
                t, o = ops.get(UsdGeom.XformOp.TypeTranslate), ops.get(UsdGeom.XformOp.TypeOrient)
                if t is not None and o is not None:
                    m[n] = (t, o, tuple(t.Get()), o.Get())
            self.mounts.append(m)
        print(f"[record] randomisation level {level}: {len(self.lights)} lights, "
              f"{sum(len(m) for m in self.mounts)} camera mounts", flush=True)

    def start(self, e: int) -> dict | None:
        """Environment ``e`` starts an episode: its values (None at level 0)."""
        from robots_sim_contracts.geometry import rpy_to_quat_wxyz
        from robots_sim_contracts.randomisation import camera_offsets, sample

        r = sample(self.task, seed=self.seed, index=self.count, level=self.level, objects=[])
        self.count += 1
        if r is None:
            return None
        if e == 0:
            self.light_scale = r["light_scale"]
            for attr, v in self.lights:
                attr.Set(v * self.light_scale)
        offs = camera_offsets(r, self.names)
        for n, (t_op, o_op, t0, q0) in self.mounts[e].items():
            d = offs.get(n) or [0.0] * 6
            t_op.Set(type(t_op.Get())(*(a + b for a, b in zip(t0, d[:3]))))
            w, x, y, z = _qmul(rpy_to_quat_wxyz(*d[3:6]), (q0.GetReal(), *q0.GetImaginary()))
            o_op.Set(type(q0)(w, x, y, z))
        return {"level": r["level"], "light_scale": self.light_scale,
                "camera_offsets": {n: [round(v, 4) for v in o] for n, o in offs.items()}}


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


class _ScriptedPolicy:
    """A scripted expert (``scripted_lift.ScriptedLift``) behind the recorder's policy interface: privileged state in
    (joint positions, the cube's position), the task's action vector out."""

    def __init__(self, ctl, chain_joints: list[str], joint_names: list[str], root, np) -> None:
        self.ctl, self.np, self.root = ctl, np, root
        self.qidx = [joint_names.index(j) for j in chain_joints]

    def act(self, robot, cube, base, torch):
        np = self.np
        q = robot.data.joint_pos[:, self.qidx].cpu().numpy().astype(float)
        c = (cube.data.root_pos_w - base.scene.env_origins).cpu().numpy().astype(float)
        # the cube's yaw (the task's randomisation turns it, design §5.7); this Isaac Lab's quaternions are x, y, z, w
        x, y, z, w = (cube.data.root_quat_w.cpu().numpy().astype(float)[:, i] for i in range(4))
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        arm, grip = self.ctl.act(q, np.broadcast_to(self.root, (q.shape[0], 4, 4)), c, yaw)
        out = np.concatenate([arm, grip[:, None]], axis=1)
        return torch.as_tensor(out, dtype=torch.float32, device=base.device)

    def reset_done(self, done) -> None:
        envs = self.np.nonzero(done)[0]
        if len(envs):
            self.ctl.reset(len(done), envs)


def make_scripted(name: str, robot_doc: dict, robot, base, np):
    """``scripted:lift``: the SO-101 lift expert of ``scripted_lift.py``, on the robot package's USD kinematics."""
    if name != "lift":
        raise SystemExit(f"unknown scripted expert {name!r} (known: lift)")
    from arm_kinematics import ArmChain, _pose_row
    from scripted_lift import ScriptedLift
    from robots_sim_rl_envs import packages

    usd = packages.package_dir(robot_doc["name"]) / robot_doc["sim"]["usd"]
    chain = ArmChain.from_usd(usd, base_link=robot_doc["sim"].get("base_link_prim", "base"))
    # the arm's seat as configured (Isaac Lab 3.0 quaternions are x, y, z, w); the base link is the articulation root
    pos, rot = robot.cfg.init_state.pos, robot.cfg.init_state.rot
    root = _pose_row(pos, (rot[3], rot[0], rot[1], rot[2]))
    grip = robot_doc["base"]["gripper_joint"]
    arm_joints = [j for j in chain.joints if j != grip]
    names = list(robot.data.joint_names)
    default = robot.data.default_joint_pos[0, [names.index(j) for j in chain.joints]].cpu().numpy().astype(float)
    term = base.action_manager.get_term("arm_action")
    if "Relative" in type(term.cfg).__name__:
        raise SystemExit("the scripted lift expert writes absolute joint targets: run the task with absolute arm actions")
    scale = float(term.cfg.scale)
    ctl = ScriptedLift(chain, arm_joints, default, scale, dt=float(base.step_dt))
    print(f"[record] scripted lift expert: chain {chain.joints}, seat {list(pos)} xyzw {list(rot)}, action scale {scale}",
          flush=True)
    return _ScriptedPolicy(ctl, chain.joints, names, root, np)


def main() -> int:
    a = parse()
    import yaml

    robot_doc = yaml.safe_load(Path(a.robot_yaml).read_text())

    import contextlib

    import gymnasium as gym
    from isaaclab.app import launch_simulation

    import isaaclab_tasks  # noqa: F401
    from isaaclab.cli import load_external_tasks
    from isaaclab_tasks.utils import resolve_task_config

    load_external_tasks()
    env_cfg, _ = resolve_task_config(a.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=a.hydra or None)
    env_cfg.scene.num_envs = a.num_envs
    env_cfg.seed = a.seed
    cams = add_cameras(env_cfg, robot_doc)

    with launch_simulation(env_cfg, a), contextlib.ExitStack():
        import numpy as np
        import torch
        from PIL import Image

        from robots_sim_contracts.dataset import dataset_spec, to_motor
        from robots_sim_dataset.lerobot_v3 import LeRobotV3Writer
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        spec = dataset_spec(robot_doc)
        joints, table = spec["joints"], spec["motor_units"]
        env = RslRlVecEnvWrapper(gym.make(a.task, cfg=env_cfg))
        base = env.unwrapped
        robot = base.scene["robot"]
        cube = base.scene["object"]
        jidx = [robot.data.joint_names.index(j) for j in joints]
        scripted = a.policy.startswith("scripted:")
        if scripted:
            policy = make_scripted(a.policy.split(":", 1)[1], robot_doc, robot, base, np)
        else:
            policy = torch.jit.load(a.policy, map_location=base.device).eval()
        writer = LeRobotV3Writer(Path(a.out), spec, fps=int(spec["fps"]), vcodec="libsvtav1")
        key_of = {c["name"]: f"observation.images.{c['name']}" for c in cams}

        def jpeg(rgb) -> bytes:
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=a.jpeg_quality)
            return buf.getvalue()

        def fresh() -> dict:
            return {"t": [], "state": [], "action": [], "reward": [], "lifted": [], "grip": [],
                    "images": {k: [] for k in key_of.values()}}

        buf = [fresh() for _ in range(a.num_envs)]
        grip_i = joints.index(a.gripper_joint) if a.min_grip_rad > 0 and a.gripper_joint in joints else None
        closed_lifts = 0
        level = float(os.environ.get("ROBOTS_SIM_RANDOMISATION", "0") or 0)
        rnd = None
        if a.randomisation_task and level > 0:
            from robots_sim_rl_envs.packages import task_doc

            rnd = _EpisodeRandomiser(task_doc(a.randomisation_task), level, a.seed, a.num_envs, cams, robot_doc)
        probe_cam = rnd is not None and bool(cams)     # log once that a mount moved (the render follows the USD edit)
        obs = env.get_observations()
        written, successes, finished, t0 = 0, 0, 0, time.time()
        replay_eps: list[dict] = []           # meta/replay.json: each written episode's start and actions
        dt = base.step_dt
        step = [0] * a.num_envs
        z_prev = np.zeros(a.num_envs)              # before the first step the cube rests on the table
        n_steps = 0
        print(f"[record] rolling out {a.num_envs} environments, step dt {dt:.4f} s", flush=True)
        while written < a.episodes:
            n_steps += 1
            if n_steps % 100 == 1:
                print(f"[record] step {n_steps}: {written} episodes written, longest open episode {max(step)} frames", flush=True)
            with torch.no_grad():
                if scripted:
                    act = policy.act(robot, cube, base, torch)
                else:
                    x = obs["policy"] if hasattr(obs, "keys") else obs
                    act = policy(x)
            q_before = robot.data.joint_pos[:, jidx].cpu().numpy()
            # where the episode starts, in the env's frame (design §5.11: the robots-sim replay places the cube there;
            # the poses also show whether the two simulators put the same arm at the same place)
            if 0 in step:
                org = base.scene.env_origins
                cube_p = (cube.data.root_pos_w - org).cpu().numpy()
                qx, qy, qz, qw = (cube.data.root_quat_w.cpu().numpy()[:, i] for i in range(4))   # x, y, z, w
                cube_yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                body = {n: (robot.data.body_pos_w[:, robot.data.body_names.index(n)] - org).cpu().numpy()
                        for n in ("base", "gripper", "jaw") if n in robot.data.body_names}
                for e in range(a.num_envs):
                    if step[e] == 0:
                        buf[e]["start"] = {"cube_xyz": [round(float(v), 4) for v in cube_p[e]],
                                           "cube_yaw": round(float(cube_yaw[e]), 4),
                                           **{f"{n}_xyz": [round(float(v), 4) for v in xyz[e]] for n, xyz in body.items()}}
                        if rnd is not None and (r := rnd.start(e)):
                            buf[e]["start"]["randomisation"] = r
                if probe_cam is True:
                    n0 = cams[0]["name"]
                    print(f"[record] {n0} camera of env 0, authored mount: "
                          f"{base.scene[f'{n0}_cam'].data.pos_w[0].cpu().numpy().round(4).tolist()}", flush=True)
                    probe_cam = n0
            frames = {name: base.scene[f"{name}_cam"].data.output["rgb"][..., :3].cpu().numpy() for name in key_of}
            obs, rew, dones, _ = env.step(act)
            if isinstance(probe_cam, str):
                print(f"[record] {probe_cam} camera of env 0 after the offset "
                      f"{buf[0].get('start', {}).get('randomisation', {}).get('camera_offsets', {}).get(probe_cam)}: "
                      f"{base.scene[f'{probe_cam}_cam'].data.pos_w[0].cpu().numpy().round(4).tolist()}", flush=True)
                probe_cam = False
            if scripted:
                policy.reset_done(dones.cpu().numpy().astype(bool))
            target = robot.data.joint_pos_target[:, jidx].cpu().numpy()
            # The cube's height for this frame is the one read after the previous step: on an episode's last step Isaac
            # Lab resets the environment inside env.step, so the height read now belongs to the next episode (the first
            # recording labelled all 60 episodes unsuccessful this way).
            z_now = (cube.data.root_pos_w[:, 2] - base.scene.env_origins[:, 2]).cpu().numpy()
            z, z_prev = z_prev, z_now
            for e in range(a.num_envs):
                b = buf[e]
                b["t"].append(step[e] * dt)
                step[e] += 1
                b["state"].append(to_motor(list(q_before[e]), joints, table))
                b["action"].append(to_motor(list(target[e]), joints, table))
                b["reward"].append(float(rew[e]))
                b["lifted"].append(bool(z[e] > a.lift_m))
                if grip_i is not None:
                    b["grip"].append(float(q_before[e][grip_i]))
                for name, k in key_of.items():
                    b["images"][k].append(jpeg(frames[name][e]))
                if bool(dones[e]):
                    dump = os.environ.get("RECORD_DUMP")       # a few frames as files, to look at the camera views
                    if dump and written == 0:
                        Path(dump).mkdir(parents=True, exist_ok=True)
                        n = len(b["t"])
                        for k, frames_k in b["images"].items():
                            for j in (0, n // 2, n - 1):
                                Path(dump, f"{k.rsplit('.', 1)[-1]}_{j:03d}.jpg").write_bytes(frames_k[j])
                    ep = episode_from_buffer(b, a.instruction, e) if written < a.episodes else None
                    if ep is not None and ep.meta["success"] and a.min_grip_rad > 0 and not held_in_jaws(b, a.min_grip_rad):
                        # lifted with the jaws shut (the cube wedged on a closed gripper): an Isaac Lab success that
                        # robots-sim's physics does not repeat (measured: 9 of 20 replays failed)
                        ep.meta.update(success=False, failure_reason="lifted with the jaws closed")
                        ep.success[:] = False
                        closed_lifts += 1
                    if ep is not None:
                        finished += 1
                        if a.only_success and not ep.meta["success"]:
                            ep = None                      # a failed attempt: not written (counted for the cap)
                    if ep is not None:
                        start = b.get("start") or {}
                        replay_eps.append({"index": written, "action": list(b["action"]),
                                           "start": {"objects": {a.replay_object: start.get("cube_xyz") or []},
                                                     "yaw": {a.replay_object: start.get("cube_yaw", 0.0)}}})
                        writer.add_episode(ep, source={"expert": a.policy, "task": a.task,
                                                       "start": json.dumps(start)})
                        if written < 3:
                            print(f"[record] start of episode {written + 1} (env frame): {json.dumps(start)}", flush=True)
                        written += 1
                        successes += int(ep.meta["success"])
                        print(f"[record] episode {written}/{a.episodes}: {len(ep)} frames, success={ep.meta['success']}",
                              flush=True)
                    buf[e], step[e] = fresh(), 0
            if a.only_success and finished >= a.max_attempts * a.episodes and written < a.episodes:
                print(f"[record] {finished} episodes finished, {written} successful: stopping at the attempt cap", flush=True)
                break
        info = writer.finalize({"robots_sim": {"source": "isaaclab_expert", "task": a.task, "policy": a.policy,
                                               "episodes": written, "successes": successes,
                                               "attempts": finished, "only_success": bool(a.only_success)}})
        from robots_sim_contracts.replay import replay_doc

        (Path(a.out) / "meta" / "replay.json").write_text(json.dumps(replay_doc(spec["fps"], joints, replay_eps)))
        summary = {"episodes": written, "successes": successes, "attempts": finished, "frames": info.get("total_frames"),
                   "closed_jaw_lifts": closed_lifts,
                   "wall_s": round(time.time() - t0, 1)}
        (Path(a.out) / "RECORD.json").write_text(json.dumps(summary, indent=1))
        print("[record] done", json.dumps(summary), flush=True)
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
