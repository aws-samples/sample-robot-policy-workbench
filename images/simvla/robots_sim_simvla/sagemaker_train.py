"""SageMaker training job: fine-tune SimVLA on a robots-sim LeRobot v3 dataset (recipe ``simvla``, design §5.10).

Inputs: the dataset in channel ``train`` (/opt/ml/input/data/train), hyperparameters (/opt/ml/input/config/
hyperparameters.json) as the platform writes them for every fine-tuning recipe: steps, batch_size, chunk, seed,
eval_stride, episodes (JSON list: train on these) and heldout (space separated), smoke ("1": a short run).
Outputs, under the checkpoint channel (/opt/ml/checkpoints, which SageMaker mirrors to the job's S3 prefix):
    simvla/SUMMARY.json              the gate's inputs (held-out error vs holding still, step rate, exit code)
    simvla/published/                the model: pretrained_model/, norm_stats.json, robots_sim.json, SUMMARY.json
SimVLA's own training script runs unchanged in this process (``train_smolvlm.main``), with robots-sim's action space
and LeRobot v3 handler registered (``simvla_ext``).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ML = Path(os.environ.get("SM_ML_ROOT", "/opt/ml"))
DATA = ML / "input" / "data" / "train"
OUT = ML / "checkpoints" / "simvla"
WORK = Path(os.environ.get("SIMVLA_WORK", "/tmp/simvla_run"))
RECIPE = "simvla"


def hyperparameters() -> dict[str, str]:
    p = ML / "input" / "config" / "hyperparameters.json"
    return {k: str(v) for k, v in (json.loads(p.read_text()) if p.exists() else {}).items()}


def split(n: int, hp: dict[str, str]) -> tuple[list[int], list[int]]:
    """(train, held out). The platform passes both for a subset; otherwise the last 10 % (1 to 20) are held out,
    as ``trainings.heldout_ids`` does."""
    held = [int(x) for x in hp.get("heldout", "").split()] if hp.get("heldout") else \
        list(range(n - max(1, min(20, round(0.1 * n))), n))
    train = json.loads(hp["episodes"]) if hp.get("episodes") else [i for i in range(n) if i not in held]
    return [int(i) for i in train], held


def held_out_eval(policy, ds, episodes: list[int], chunk: int, stride: int) -> dict:
    """Open-loop error on held-out episodes: the predicted chunk at every ``stride``-th frame against the recorded
    actions, and the hold-still baseline (the current state repeated); per joint and overall (motor units)."""
    err_m, err_h = [], []
    for e in episodes:
        ep = ds.episode(e)
        frames = {k: ds.frames(e, k) for k in policy.cameras}
        n = ep["length"]
        for t in range(0, n - 1, stride):
            pred = policy.predict({k: frames[k][t] for k in policy.cameras}, ep["state"][t], ep["task"])
            rows = [min(t + i, n - 1) for i in range(min(chunk, len(pred)))]
            gt = ep["action"][rows]
            err_m.append(np.abs(pred[: len(rows)] - gt).mean(0))
            err_h.append(np.abs(ep["state"][t][None] - gt).mean(0))
    m, h = np.mean(err_m, 0), np.mean(err_h, 0)
    return {"joints_mae": float(m.mean()), "joints_hold": float(h.mean()), "per_joint_mae": m.round(3).tolist(),
            "per_joint_hold": h.round(3).tolist(), "beats_hold": f"{int((m < h).sum())}/{len(m)}",
            "episodes": episodes, "stride": stride}


def main() -> int:
    hp = hyperparameters()
    smoke = hp.get("smoke") == "1"
    steps = int(hp.get("steps", 20000))
    chunk = int(hp.get("chunk", 30))
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    summary: dict = {"recipe": RECIPE, "framework": "SimVLA@" + os.environ.get("SIMVLA_COMMIT", "32700d0"),
                     "hyperparameters": hp, "smoke": {"steps": steps} if smoke else None}

    def write(where: Path) -> None:
        where.mkdir(parents=True, exist_ok=True)
        (where / "SUMMARY.json").write_text(json.dumps(summary, indent=1, default=str))

    rc = 0
    try:
        from . import simvla_ext
        from .infer import SimVLAPolicy
        from .lerobot_reader import LeRobotV3, norm_stats

        ds = LeRobotV3(DATA)
        n = len(ds.episodes)
        train, held = split(n, hp)
        feats = ds.info["features"]
        dim = int(feats["action"]["shape"][0])
        cams = ds.camera_keys
        space = simvla_ext.joint_space(dim)
        meta = {"dataset_name": simvla_ext.DATASET_NAME, "root": str(DATA), "datalist": train, "cameras": cams,
                "image_size": int(hp.get("image_size", 384))}
        (WORK / "meta.json").write_text(json.dumps(meta))
        (WORK / "norm_stats.json").write_text(json.dumps(norm_stats(ds, train)))
        summary["split"] = {"train": len(train), "heldout": held, "dataset_episodes": n}
        print(f"[simvla] {n} episodes ({len(train)} train, {len(held)} held out), {dim} joints, cameras {cams}, "
              f"action space {space}, chunk {chunk}, {steps} steps", flush=True)

        import train_smolvlm

        args = train_smolvlm.get_args_parser().parse_args([
            "--output_dir", str(WORK / "run"), "--train_metas_path", str(WORK / "meta.json"),
            "--smolvlm_model_path", os.environ.get("SMOLVLM_PATH", "/opt/models/SmolVLM-500M-Instruct"),
            "--action_mode", space, "--norm_stats_path", str(WORK / "norm_stats.json"),
            "--batch_size", hp.get("batch_size", "32"), "--learning_rate", hp.get("learning_rate", "1e-4"),
            "--learning_coef", hp.get("learning_coef", "0.1"), "--num_actions", str(chunk), "--iters", str(steps),
            "--warmup_steps", "0", "--freeze_steps", str(min(1000, steps // 10)), "--save_interval", str(steps),
            "--log_interval", "50", "--num_workers", hp.get("num_workers", "4"), "--seed", hp.get("seed", "0"),
            "--image_size", str(meta["image_size"]), "--hidden_size", "768", "--depth", "12", "--num_heads", "12"])
        t0 = time.time()
        train_smolvlm.main(args)
        wall = time.time() - t0
        summary.update(train_exitcode=0, train_wall_s=round(wall, 1), step_rate=round(steps / max(wall, 1e-6), 3),
                       checkpoint_step=steps)

        # the published model directory
        pub = OUT / "published"
        if pub.exists():
            shutil.rmtree(pub)
        shutil.copytree(WORK / "run" / f"ckpt-{steps}", pub / "pretrained_model")
        shutil.copy(WORK / "norm_stats.json", pub / "norm_stats.json")
        (pub / "robots_sim.json").write_text(json.dumps({
            "recipe": RECIPE, "action_mode": space, "dim": dim, "cameras": cams, "num_views": 3, "chunk": chunk,
            "fps": ds.fps, "image_size": meta["image_size"], "backbone": "HuggingFaceTB/SmolVLM-500M-Instruct",
            "state": feats["observation.state"].get("names"), "action": feats["action"].get("names")}, indent=1))

        policy = SimVLAPolicy(pub)
        stride = int(hp.get("eval_stride", 60 if smoke else 10))
        ev = held_out_eval(policy, ds, held[:2] if smoke else held, chunk, stride)
        summary["evals"] = {f"eval_{steps:06d}": ev}
        summary["reload_check"] = {"ok": True}
        print(f"[simvla] held-out error {ev['joints_mae']:.2f} vs holding still {ev['joints_hold']:.2f} "
              f"({ev['beats_hold']} joints better)", flush=True)
        if smoke:
            shutil.rmtree(pub, ignore_errors=True)          # a smoke model is not published
        else:
            write(pub)
    except Exception as e:  # noqa: BLE001 - the gate reads the reason from SUMMARY.json
        traceback.print_exc()
        summary.update(train_exitcode=summary.get("train_exitcode", 1) or 1, error=repr(e)[:1000])
        rc = 1
    write(OUT)
    return rc


if __name__ == "__main__":
    sys.exit(main())
