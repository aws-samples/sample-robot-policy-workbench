"""One Fauna Robotics Sprout training job in the robots-sim/rl image: train with fauna-lab, export a deploy bundle, publish.

Selected by ``rl_job.py`` when the hyperparameter ``trainer`` is ``fauna_lab`` (the recipes of contracts
``fauna_recipes.py``). Same outputs, same ``[metrics]`` lines and the same SUMMARY.json fields the platform reads as the
stock RL job (``rl_smoke_gate`` needs ``train_rc``, ``train``, ``exported`` and ``bundle_check``), with the bundle being
fauna-lab's deploy bundle instead of Isaac Lab's ``policy.pt``:

  <publish_s3>   policy.onnx [, policy.onnx.data], settings.json, metadata.json, BUNDLE.json (SHA-256 of each),
                 params/env.yaml and params/agent.yaml of the run, then SUMMARY.json last
  <publish_s3>/../logs/   fauna-lab's logs/ folder: TensorBoard events, params, the newest checkpoints

Hyperparameters (strings): recipe, fauna_config (a config of the fauna-lab checkout, e.g. configs/walk.yaml), max_iterations,
num_envs, seed, overrides (space separated ``env.<path>=<json>`` and ``agent.<path>=<json>``, validated by the platform),
publish_s3, stage (smoke | train), keep_checkpoints.

Not in this version (the platform refuses the requests that would need them): Spot and resuming, evaluation episodes, the
parity or runtime gate in the simulator, the progression reel.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fauna_plugin  # noqa: E402  (the plugin loader: chosen_checkpoint)
import rl_job as base  # noqa: E402  (helpers: hp, phase, run, diag, upload_dir, prune_*, newest_checkpoint, parse_train_log)

FAUNA = Path(os.environ.get("FAUNA_LAB_PATH", "/opt/fauna-lab"))
BUNDLE_FILES = ("policy.onnx", "policy.onnx.data", "settings.json", "metadata.json")


def _fetch_component(s3_uri: str, dest: Path) -> Path:
    """The plugin's bundle (``s3://bucket/sources/<hash>/``) into ``dest``; the platform's own files (``_manifest.json``...) stay."""
    import boto3

    bucket, _, prefix = s3_uri.removeprefix("s3://").partition("/")
    prefix = prefix.rstrip("/") + "/"
    s3 = boto3.client("s3")
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents", []):
            rel = o["Key"][len(prefix):]
            if not rel or rel.endswith("/") or rel.startswith("_"):
                continue
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, o["Key"], str(out))
            n += 1
    print(f"[fauna_job] plugin: {n} files from {s3_uri}", flush=True)
    return dest


def plugin_args(h: dict, work: Path, agent_ov: dict) -> list[str]:
    """The command-line arguments every fauna-lab process of the job takes for the candidate's plugin and runner overrides."""
    out = ["--agent-overrides", json.dumps(agent_ov)]
    if h.get("component_s3") and (h.get("component_register") or h.get("component_train")):
        folder = _fetch_component(str(h["component_s3"]), work / "plugin")
        out += ["--component-dir", str(folder), "--component-params", str(h.get("component_params") or "{}")]
        if h.get("component_register"):
            out += ["--component-register", str(h["component_register"])]
        if h.get("component_train"):
            out += ["--component-train", str(h["component_train"])]
    return out


class ResourceSampler(threading.Thread):
    """Peak GPU memory and utilisation (nvidia-smi) and host memory (/proc/meminfo) of the machine while the trainer runs,
    sampled every ``every`` seconds: what a recipe's ``min_gpu_memory_gb`` and its instance types should be set from."""

    def __init__(self, every: float = 15.0) -> None:
        super().__init__(daemon=True)
        self.every, self.stop_event = every, threading.Event()
        self.peak = {"gpu_mem_mib": 0, "gpu_util_pct": 0, "host_mem_mib": 0}
        self.total = {"gpu_mem_mib": None, "host_mem_mib": None}

    def run(self) -> None:
        import subprocess
        while not self.stop_event.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
                used, total, util = [float(x) for x in out.strip().splitlines()[0].split(",")]
                self.peak["gpu_mem_mib"] = max(self.peak["gpu_mem_mib"], int(used))
                self.peak["gpu_util_pct"] = max(self.peak["gpu_util_pct"], int(util))
                self.total["gpu_mem_mib"] = int(total)
                mem = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()}
                self.peak["host_mem_mib"] = max(self.peak["host_mem_mib"], (mem["MemTotal"] - mem["MemAvailable"]) // 1024)
                self.total["host_mem_mib"] = mem["MemTotal"] // 1024
            except Exception:  # noqa: BLE001 - a sampler never fails a job
                pass
            self.stop_event.wait(self.every)

    def result(self) -> dict:
        self.stop_event.set()
        return {"peak": self.peak, "total": self.total}


def _dir_mib(p: Path) -> int:
    return int(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2 ** 20) if p.exists() else 0


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_fauna_bundle(d: Path) -> dict:
    """The bundle against the runtime's own loader and, when fauna-lab is installed, its validator."""
    from robots_sim_contracts.fauna_runtime import BundleError, load_bundle

    out: dict = {"ok": True}
    try:
        b = load_bundle(d)
        out.update(joints=len(b.joint_names), inputs=b.policy_inputs, carry=sorted(b.carry), outputs=b.settings["policy_outputs"],
                   command_ranges=b.command_ranges)
    except BundleError as e:
        return {"ok": False, "error": "; ".join(e.problems)[:600]}
    try:
        from fauna_lab.deploy import validate_bundle
        validate_bundle(d)
        out["fauna_validator"] = "ok"
    except ImportError:
        out["fauna_validator"] = "not installed"
    except Exception as e:  # noqa: BLE001 - BundleValidationError lists every problem
        return {"ok": False, "error": f"fauna_lab.deploy: {e}"[:600]}
    return out


SAVE_EVERY = 25


def with_checkpoint_interval(agent_ov: dict) -> dict:
    """The runner overrides plus a checkpoint every ``SAVE_EVERY`` iterations (fauna-lab's default is 100). A training that the
    wall-clock limit cuts, or that Spot interrupts, keeps what it learned up to the last checkpoint: at 100 a cut before iteration
    100 exported the untrained policy. The candidate's own ``save_interval`` is kept."""
    return {"save_interval": SAVE_EVERY, **agent_ov}


def resume_config(cfg: dict, checkpoint: Path) -> dict:
    """``cfg`` with fauna-lab's own resume switched on from ``checkpoint`` (its runner restores the weights, the optimizer and
    the iteration counter, and the curriculum state)."""
    params = cfg["training"].setdefault("resume_train_params", {})
    params.update(resume_training=True, resume_path=str(checkpoint), resume_curriculum=True)
    return cfg


def iterations_left(total: int, done: int) -> int:
    """How many more iterations a run resumed at checkpoint ``done`` trains to reach ``total`` (at least one)."""
    return max(1, total - done - 1)


def record_video(h: dict, summary: dict, ck: Path, cfg_path: Path, work: Path, py: list[str]) -> None:
    """One clip of the policy walking, rendered by fauna-lab's own ``run.py`` (its ``inference_video`` recorder) from the checkpoint:
    ``media/clips/walk.mp4``, listed in ``summary["media"]``. Never fails the job: what goes wrong is listed in the media's errors.
    Not for a job with a plugin (``run.py`` does not load it)."""
    import yaml

    errors: list[str] = []
    media = {"videos": {}, "reel": [], "errors": errors, "reference": None}
    summary["media"] = media
    if h.get("component_s3"):
        errors.append("no video for a training with a plugin: fauna-lab's run.py does not load it")
        return
    length = int(h.get("video_length") or 500)
    raw = work / "media" / "raw"
    clips = work / "media" / "clips"
    raw.mkdir(parents=True, exist_ok=True)
    clips.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["inference_video"] = {**(cfg.get("inference_video") or {}), "enabled": True, "length": length, "interval": 0,
                              "folder": str(raw), "name_prefix": "walk"}
    vcfg = work / "video_config.yaml"
    vcfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
    base.phase(f"video: {length} control steps from {ck.name}")
    cmd = py + [str(FAUNA / "scripts" / "run.py"), "--config", str(vcfg), "--load-model", str(ck), "--headless",
                "--max-steps", str(length + 20)]
    try:
        rc = base.run(cmd, base.OUT / "video.log", timeout=1500, cwd=FAUNA)
    except Exception as e:  # noqa: BLE001 - the job's result does not depend on the clip
        errors.append(f"the video run failed: {e!r}")
        return
    summary["video_rc"] = rc
    found = sorted(raw.glob("**/*.mp4"))
    if rc != 0 or not found:
        errors.append(f"no clip (run.py exited {rc}; see video.log)")
        return
    shutil.copy2(found[0], clips / "walk.mp4")
    media["videos"]["final"] = "media/clips/walk.mp4"


def _export_and_finish(h: dict, summary: dict, ck: Path, cfg_path: Path, work: Path, published: Path, py: list[str],
                       write_summary, pargs: list[str]) -> int:
    """Export the checkpoint ``ck`` to a deploy bundle, check it, publish it and finish the job."""
    base.phase("export")
    exported = work / "exported"
    shutil.rmtree(exported, ignore_errors=True)
    summary["checkpoint"] = str(ck)
    exp = py + [str(Path(__file__).resolve().parent / "fauna_export.py"), "--config", str(cfg_path), "--load-model", str(ck),
                "--export-path", str(exported), "--headless", *pargs]
    summary["export_rc"] = base.run(exp, base.OUT / "export.log", timeout=1800, cwd=FAUNA)
    summary["exported"] = (exported / "policy.onnx").is_file()
    ok = summary["exported"]
    if ok:
        summary["bundle_check"] = check_fauna_bundle(exported)
        ok = bool(summary["bundle_check"]["ok"])
        files = {}
        for name in BUNDLE_FILES:
            if (exported / name).is_file():
                shutil.copy2(exported / name, published / name)
                files[name] = _sha(published / name)
        run_dir = ck.parent
        (published / "params").mkdir(exist_ok=True)
        for n in ("env.yaml", "agent.yaml"):
            if (run_dir / "params" / n).is_file():
                shutil.copy2(run_dir / "params" / n, published / "params" / n)
        summary["bundle"] = {"files": files, "source_run": run_dir.name if not summary.get("imported") else summary["imported"]}
        (published / "BUNDLE.json").write_text(json.dumps(summary["bundle"], indent=1))
    else:
        summary["bundle_check"] = {"ok": False, "error": "the export wrote no policy.onnx (see export.log)"}
    if ok and int(h.get("eval_episodes") or 0) > 0:
        base.phase(f"evaluation: {h['eval_episodes']} episodes through the bundle")
        out = work / "evaluation.json"
        ev = py + [str(Path(__file__).resolve().parent / "fauna_evaluate.py"), "--config", str(cfg_path), "--load-model", str(ck),
                   "--bundle", str(exported), "--episodes", str(h["eval_episodes"]), "--seed", str(h.get("eval_seed") or 4242),
                   "--terrain", str(h.get("eval_terrain") or "flat"), "--out", str(out), "--headless", *pargs]
        summary["eval_rc"] = base.run(ev, base.OUT / "evaluate.log", timeout=3000, cwd=FAUNA)
        if out.is_file():
            full = json.loads(out.read_text())
            summary["evaluation"] = {"seed": full["harness"]["seed"], "harness": full["harness"],
                                     "ours": {"episodes": full["episodes"], "success_rate": 1.0 - full["fall_rate"],
                                              "tracking_score": full["tracking_score"], "fall_rate": full["fall_rate"],
                                              "rms_lin": full["rms_lin"], "rms_ang": full["rms_ang"],
                                              "peak_current_a": full["peak_current_a"], "action_rate": full["action_rate"],
                                              "per_episode": full["per_episode"]}}
            for terrain in [t for t in str(h.get("eval_extra_terrains") or "").split(",") if t]:
                # the same episodes on another of fauna-lab's terrains: how far the policy's score travels
                tout = work / f"evaluation_{terrain}.json"
                tev = list(ev[:-len(["--headless", *pargs])])
                tev[tev.index("--terrain") + 1] = terrain
                tev[tev.index("--out") + 1] = str(tout)
                tev += ["--headless", *pargs]
                rc2 = base.run(tev, base.OUT / f"evaluate_{terrain}.log", timeout=3000, cwd=FAUNA)
                if tout.is_file():
                    tfull = json.loads(tout.read_text())
                    summary["evaluation"].setdefault("terrains", {})[terrain] = {
                        k: tfull[k] for k in ("episodes", "tracking_score", "fall_rate", "rms_lin", "rms_ang", "peak_current_a")}
                else:
                    summary["evaluation"].setdefault("terrain_errors", {})[terrain] = f"the evaluator wrote nothing (exit {rc2})"
            if str(h.get("eval_newton", "")).lower() == "true":
                # a second opinion: the same episodes in Newton (MuJoCo-Warp), fauna-lab's other physics backend. A failure
                # here is recorded, not fatal: the bundle was scored by the primary evaluation
                base.phase("evaluation in Newton")
                nout = work / "evaluation_newton.json"
                nev = ["env", "FAUNA_PHYSICS_BACKEND=newton", *ev[:-len(["--headless", *pargs])]]
                nev[nev.index("--out") + 1] = str(nout)
                nev += ["--headless", *pargs]
                summary["eval_newton_rc"] = base.run(nev, base.OUT / "evaluate_newton.log", timeout=3000, cwd=FAUNA)
                if nout.is_file():
                    nfull = json.loads(nout.read_text())
                    summary["evaluation"]["newton"] = {k: nfull[k] for k in ("episodes", "tracking_score", "fall_rate", "rms_lin",
                                                                              "rms_ang", "peak_current_a", "action_rate")}
                    summary["evaluation"]["newton"]["harness"] = nfull["harness"]
                else:
                    summary["evaluation"]["newton_error"] = f"the Newton evaluation wrote nothing (exit {summary['eval_newton_rc']})"
        else:
            summary["evaluation_error"] = f"the evaluator wrote nothing (exit {summary['eval_rc']}; see evaluate.log)"
    if ok and str(h.get("video", "false")).lower() == "true":
        record_video(h, summary, ck, cfg_path, work, py)
    summary["finished"], summary["ok"] = time.time(), ok
    write_summary()
    base.phase(f"done: {'ok' if ok else 'FAILED'}")
    print("[fauna_job] summary:", json.dumps({k: v for k, v in summary.items() if k not in ("diag", "train_cmd")}), flush=True)
    return 0 if ok else 1


def main() -> int:
    from robots_sim_contracts.fauna_recipes import split_overrides
    from robots_sim_contracts.training_metrics import RslRlParser

    h = base.hp()
    recipe = h.get("recipe", "adhoc")
    keep = int(h.get("keep_checkpoints", 3))
    cfg_rel = str(h.get("fauna_config") or "configs/walk.yaml")
    iterations = int(h.get("max_iterations", 50))
    work = base.WORK / recipe
    published, logs_target = work / "published", work / "logs"
    for d in (published, logs_target, base.OUT):
        d.mkdir(parents=True, exist_ok=True)
    publish_s3 = h.get("publish_s3")
    summary: dict = {"hyperparameters": h, "started": time.time(), "trainer": "fauna_lab",
                     "fauna_lab_commit": os.environ.get("FAUNA_LAB_COMMIT")}

    def write_summary() -> None:
        text = json.dumps(summary, indent=1)
        (published / "SUMMARY.json").write_text(text)
        (base.OUT / "SUMMARY.json").write_text(text)
        if not publish_s3:
            return
        parent = publish_s3.rstrip("/").rsplit("/", 1)[0]
        try:
            base.upload_dir(logs_target, parent + "/logs/")
            if (work / "media" / "clips").is_dir():
                base.upload_dir(work / "media" / "clips", parent + "/media/clips/")
            base.upload_dir(published, publish_s3, last=("SUMMARY.json",))
        except Exception as e:  # noqa: BLE001
            print(f"[fauna_job] upload to {publish_s3} failed: {e!r}", flush=True)
            raise

    base.phase(f"diagnostics (fauna-lab {cfg_rel})")
    summary["diag"] = base.diag()
    (base.OUT / "diag.json").write_text(json.dumps(summary["diag"], indent=1))
    print("[fauna_job] diag:", json.dumps(summary["diag"]), flush=True)
    if not summary["diag"]["torch"].get("cuda_available"):
        summary["error"] = "torch cannot see a CUDA device (driver / CUDA 13 mismatch?)"
        write_summary()
        return 2

    import yaml

    cfg = yaml.safe_load((FAUNA / cfg_rel).read_text())
    seed = int(h.get("seed") or cfg["training"].get("seed") or 42)
    # both: ``training.seed`` seeds Python, NumPy and torch, but Isaac Lab re-seeds when it builds the environment from
    # ``environment.seed`` (fixed at 42 in the shipped configs), so a seed set only in ``training`` changed nothing
    cfg["training"]["seed"] = seed
    cfg.setdefault("environment", {})["seed"] = seed
    resumed = None
    if h.get("stage") != "smoke" and (h.get("init_checkpoint") or h.get("resume_s3")):
        if h.get("init_checkpoint"):                       # Fauna's example policy: a checkpoint of the checkout
            ck0 = (FAUNA / str(h["init_checkpoint"])).resolve()
            got = (ck0, None) if ck0.is_file() and FAUNA.resolve() in ck0.parents else None
            source = str(h["init_checkpoint"])
        else:
            got = base.fetch_resume(str(h["resume_s3"]), logs_target)
            source = str(h["resume_s3"])
        if got is None and h.get("resume_optional") == "true":      # Spot: the first attempt has no checkpoint of its own yet
            print(f"[fauna_job] no checkpoint at {source}: training from the start", flush=True)
        elif got is None:
            summary["error"] = f"nothing to resume from at {source}"
            write_summary()
            return 2
        if got is not None:
            resumed = {"checkpoint": got[0].name, "iteration": got[1], "from": source,
                       "additional": h.get("resume_additional") == "true"}
            summary["resumed_from"] = resumed
            resume_config(cfg, got[0])
            if got[1] is not None and not resumed["additional"]:
                iterations = iterations_left(iterations, got[1])
            base.phase(f"resuming from {got[0].parent.name}/{got[0].name}: {iterations} more iterations")
    cfg_path = work / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    env_ov, agent_ov = split_overrides([o for o in str(h.get("overrides") or "").split() if o])
    agent_ov = with_checkpoint_interval(agent_ov)
    summary["overrides"] = {"env": env_ov, "agent": agent_ov}
    pargs = plugin_args(h, work, agent_ov)
    if h.get("component_s3"):
        summary["plugin"] = {"source": h["component_s3"], "register": h.get("component_register"),
                             "params": h.get("component_params"), "train": h.get("component_train")}

    # fauna-lab writes <log_path>/<group>/<timestamp>_<run>/ relative to its checkout
    link = FAUNA / cfg["experiment"]["log_path"]
    if link.is_symlink() or link.exists():
        shutil.rmtree(link, ignore_errors=True) if not link.is_symlink() else link.unlink()
    link.symlink_to(logs_target)
    stop = threading.Event()
    threading.Thread(target=base.prune_forever, args=(logs_target, keep, stop, None), daemon=True).start()
    if publish_s3 and float(h.get("sync_every_s") or 0) > 0:
        threading.Thread(target=base.sync_forever, args=(logs_target, publish_s3.rstrip("/").rsplit("/", 1)[0] + "/logs/",
                                                         float(h["sync_every_s"]), stop), daemon=True).start()

    py = [str(base.LAB / "isaaclab.sh"), "-p"]
    imported = h.get("import_checkpoint")
    if imported:
        # Fauna's example policy (a checkpoint of the fauna-lab checkout in this image, with the params it was trained
        # with next to it): nothing is trained; the export below produces its deploy bundle
        ck = (FAUNA / str(imported)).resolve()
        if not ck.is_file() or FAUNA.resolve() not in ck.parents:
            summary["error"] = f"import_checkpoint {imported!r} is not a file of the fauna-lab checkout"
            write_summary()
            return 2
        summary.update(imported=str(imported), train_rc=0)
        stop.set()
        return _export_and_finish(h, summary, ck, cfg_path, work, published, py, write_summary, pargs)
    train = py + [str(Path(__file__).resolve().parent / "fauna_train.py"), "--config", str(cfg_path), "--headless",
                  "--max_iterations", str(iterations), "--run_name", "rs"]
    if h.get("num_envs"):
        train += ["--num_envs", str(h["num_envs"])]
    train += ["--env-overrides", json.dumps(env_ov), *pargs]
    summary["train_cmd"] = train
    base.phase(f"training -> {iterations} iterations, {h.get('num_envs', 'default')} environments")
    t0 = time.time()
    wall = int(h.get("train_wall_s") or 0)
    sampler = ResourceSampler()
    sampler.start()
    rc = base.run(train, base.OUT / "train.log", tap=RslRlParser(), cwd=FAUNA, timeout=wall or None)
    summary["train_rc"], summary["train_wall_s"] = rc, round(time.time() - t0, 1)
    summary["resources"] = {**sampler.result(), "logs_mib": _dir_mib(logs_target),
                            "checkpoint_mib": max([int(c.stat().st_size / 2 ** 20 * 10) / 10 for c in logs_target.rglob("model_*.pt")] or [0]),
                            "disk_free_gib": int(shutil.disk_usage("/opt/ml").free / 2 ** 30)}
    if wall and summary["train_wall_s"] >= wall - 2:
        # the platform's compute limit: cut from outside, the newest checkpoint (saved every 100 iterations) is exported
        summary["train_cut_at_wall_clock_s"] = wall
        base.phase(f"the training was cut at its wall-clock limit of {wall} s")
        rc = summary["train_rc"] = 0
    if (base.OUT / "train.log").exists():
        summary["train"] = base.parse_train_log(base.OUT / "train.log")
    base.prune_once(logs_target, keep, None)

    ok = rc == 0
    ck = (fauna_plugin.chosen_checkpoint(logs_target) or base.newest_checkpoint(logs_target)) if ok else None
    if ok and ck is None:
        summary["exported"], ok = False, False
    stop.set()
    if ok:
        return _export_and_finish(h, summary, ck, cfg_path, work, published, py, write_summary, pargs)
    summary["finished"], summary["ok"] = time.time(), False
    write_summary()
    base.phase("done: FAILED")
    print("[fauna_job] summary:", json.dumps({k: v for k, v in summary.items() if k not in ("diag", "train_cmd")}), flush=True)
    return 1
