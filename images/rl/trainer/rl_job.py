"""One RL training job in the robots-sim/rl image: diagnostics, train, export, bundle, publish (design §5.11).

Runs as a platform job (``POST /v1/trainings`` with an RL recipe; api/robots_sim_api/trainings.py). Reads SageMaker's hyperparameters (all values are strings):

  recipe           robots-sim recipe name (names the published folder; default "adhoc")
  task             registered Isaac Lab task id (default Isaac-Cartpole; ``isaaclab list_envs`` in the image)
  max_iterations   PPO iterations (default 50)
  num_envs         parallel environments (default: the task's)
  seed             integer seed
  presets          extra Hydra overrides, space separated, e.g. "physics=isaacsim_physx"
  rl_library       rsl_rl | skrl | rl_games | sb3 (default rsl_rl; only rsl_rl logs are turned into [metrics] lines)
  export           "true": run play once to write exported/policy.pt (default true)
  keep_checkpoints how many model_*.pt to keep in the run folder while training (default 3)
  record_episodes  > 0: after export, roll the expert out with the robot's cameras into a LeRobot v3 dataset
                   (record_expert.py). Needs robot_yaml_s3 (the robot package's robot.yaml); with dataset_s3
                   the dataset is uploaded there, else it is only checked (the smoke stage records 2 episodes)
  record_only_success  "true": the dataset has only the episodes that end with the cube held (recording continues until
                   ``record_episodes`` of them, at most 5x as many attempts)
  instruction      the dataset's task string
  overrides        validated Isaac Lab Hydra overrides of the agent (``agent.algorithm.learning_rate=...``), space separated
  num_gpus         > 1: Isaac Lab's train_multigpu (torchrun, one process and ``num_envs`` environments per GPU)
  arm_action       the SO-101 lift's arm actions: absolute | relative | limited (ROBOTS_SIM_SO101_ARM_ACTION)
  randomisation    the task's robustness randomisation level (0-2, ROBOTS_SIM_RANDOMISATION; design §5.7);
                   randomisation_task: the robots-sim task package the recorder reads it from (lights, camera mounts)
  resume_s3        a logs/ prefix (this job's own on Spot, a finished job's to extend it): training continues from the
                   newest model_<n>.pt there, up to ``max_iterations`` in total (design §5.11)
  sync_every_s     > 0: upload new checkpoints to <publish_s3>/../logs/ this often while training (Spot, stopped jobs)
  parity           "true": after training, the parity gate (policy_parity.py, design §5.11) for a policy the robot's
                   firmware runs; the platform registers the model only if it passes
  strict_bundle    "true" (default): the IO descriptor must exist and agree with the policy (policies a robot's firmware runs);
                   "false": demo and expert policies, whose observation terms Isaac Lab may be unable to describe
  stage            smoke | train (smoke: a one-checkpoint reel, 8 evaluation episodes, no reference, no training clips)
  robot, robot_package_s3, robot_library_asset
                   the robots-sim robot package the task builds its robot from (downloaded before training into
                   $ROBOTS_SIM_PACKAGES; design §5.11), and for a robot from Isaac Sim's asset library the library path
                   the task's USD must match (checked by rl_evaluate.py, reported under evaluation.robot)
  media            "true": after training, the demo media and evaluation (design §5.11, media_phase):
    video_length   env steps per clip; train_clips: clips recorded while training (steps_per_env sizes the interval)
    reel           comma-separated fractions of the run played into the progression reel (reel_envs environments)
    reference      "pretrained": also play Isaac Lab's published checkpoint of the task
    eval_episodes, eval_success   evaluation episodes per policy on the same seed (rl_evaluate.py)

Outputs. The job uploads them itself at the end (boto3, with the training role) to ``publish_s3`` (a hyperparameter:
s3://<bucket>/training/<id>/<stage>/checkpoints/<recipe>/published/), the layout the platform reads:
  <publish_s3>             the bundle: policy.pt, env.yaml (normalised for Isaac Sim 6.2), IO_descriptors.yaml,
                           agent.yaml, BUNDLE.json, then SUMMARY.json last (its presence means the bundle is complete)
  <publish_s3>/../logs/    Isaac Lab's logs/ folder: TensorBoard events, params, the newest checkpoints
  <publish_s3>/../media/   reel.mp4 (the progression reel with captions), clips/ (one per reel checkpoint, final.mp4,
                           reference.mp4, train_*.mp4); outside the bundle, so a run that loads the model does not fetch them
  /opt/ml/model/           diag.json, train.log, SUMMARY.json (SageMaker's model.tar.gz)
There is no SageMaker CheckpointConfig: its sync left every job in "Uploading" for 4 to 20+ minutes (once never ending,
holding the instance quota) and writes empty ``*.sagemaker-uploaded`` markers into the folder it syncs. The cost is that
a job that is stopped mid-training keeps no progress; RL jobs do not resume (no Spot).

The log carries ``[metrics] {...}`` lines (one per iteration; the platform's Monitoring panel and the CloudWatch metric
definitions read them) and ``=== ...`` phase lines. Exit code 0 only if training succeeded and, with export on, the
bundle loads. Isaac Lab 3.0.0: no --headless flag (Kit runs headless), --export_io_descriptors is deprecated (removed in
3.2) but still the way to get IO_descriptors.yaml.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # training_metrics.py, policy_bundle.py sit next to this file
from robots_sim_contracts import solution_user_agent  # noqa: E402,F401  (AWS Solution user-agent token; before any boto3 client)

LAB = Path(os.environ.get("ISAACLAB_PATH", "/workspace/isaaclab"))
OUT = Path("/opt/ml/model")
WORK = Path("/opt/ml/rl_work")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
LEARN = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
REWARD = re.compile(r"Mean reward:\s*(-?[\d.]+)")
ITER_T = re.compile(r"Iteration time:\s*([\d.]+)s")
STEPS = re.compile(r"(?:Steps per second|Computation):\s*([\d.]+)")


def unquote(v):
    """A hyperparameter value without the quotes SageMaker may wrap it in: one pair at both ends, nothing else (an override
    such as ``agent.algorithm.class_name="X"`` ends with a quote that belongs to it)."""
    if isinstance(v, str) and len(v) >= 2 and v[0] == '"' and v[-1] == '"':
        try:
            out = json.loads(v)
            return out if isinstance(out, str) else v[1:-1]
        except ValueError:
            return v[1:-1]
    return v


def hp() -> dict:
    p = Path("/opt/ml/input/config/hyperparameters.json")
    raw = json.loads(p.read_text()) if p.exists() else {}
    return {k: unquote(v) for k, v in raw.items()}


def phase(text: str) -> None:
    print(f"=== {text}", flush=True)


def run(cmd: list[str], log: Path, *, stop_when=None, timeout: int | None = None, tap=None, cwd: Path | None = None) -> int:
    """Run cmd in the Isaac Lab directory, tee its output to ``log`` and the console (``tap``: a RslRlParser whose
    points are printed as [metrics] lines). With ``stop_when`` (an object with ``exists()``) the process is stopped once
    it is true: play never ends by itself."""
    from robots_sim_contracts.training_metrics import format_metrics_line

    t0 = time.time()
    with log.open("w") as f:
        p = subprocess.Popen(cmd, cwd=cwd or LAB, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             start_new_session=True)
        assert p.stdout is not None

        def pump() -> None:
            for line in p.stdout:  # type: ignore[union-attr]
                sys.stdout.write(line)
                f.write(line)
                if tap is not None:
                    point = tap.feed(line)
                    if point:
                        print(format_metrics_line(point), flush=True)
        th = threading.Thread(target=pump, daemon=True)
        th.start()
        while p.poll() is None:
            time.sleep(2)
            if stop_when is not None and stop_when.exists():
                time.sleep(3)
                break
            if timeout and time.time() - t0 > timeout:
                print(f"[rl_job] timeout after {timeout}s", flush=True)
                break
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
        th.join(10)
        rc = p.returncode if stop_when is None or not stop_when.exists() else 0
    return rc if rc is not None else 1


def prune_forever(logs: Path, keep: int, stop: threading.Event, targets: list[int] | None = None) -> None:
    """Keep the newest ``keep`` model_*.pt per run folder (and, with ``targets``, the ones the progression reel needs:
    design §5.11): Isaac Lab saves every 50 iterations (about 4 MB each), and a job with 80 of them sat in SageMaker's
    "Uploading" state for 15 minutes holding its instance quota."""
    while not stop.wait(60):
        prune_once(logs, keep, targets)


def _iteration(p: Path) -> int:
    return int(re.sub(r"\D", "", p.stem) or 0)


def prune_once(logs: Path, keep: int, targets: list[int] | None = None) -> None:
    from robots_sim_contracts.training import reel_keep

    for run_dir in {p.parent for p in logs.glob("**/model_*.pt")}:
        pts = sorted((p for p in run_dir.glob("model_*.pt") if re.fullmatch(r"model_\d+\.pt", p.name)), key=_iteration)
        if targets:
            wanted = reel_keep([_iteration(p) for p in pts], targets, newest=keep)
            old = [p for p in pts if _iteration(p) not in wanted]
        else:
            old = pts[:-keep]
        for p in old:
            p.unlink(missing_ok=True)


def newest_checkpoint(logs: Path) -> Path | None:
    """The newest ``model_<n>.pt``. Exact names only: SageMaker's checkpoint sync leaves an empty
    ``model_<n>.pt.sagemaker-uploaded`` marker next to every file, which Isaac Lab's own lookup picks (and fails on:
    "EOFError: Ran out of input", seen on the first platform job)."""
    pts = [p for p in logs.glob("**/model_*.pt") if re.fullmatch(r"model_\d+\.pt", p.name)]
    return max(pts, key=lambda p: (p.stat().st_mtime, int(re.sub(r"\D", "", p.stem))), default=None)


def upload_dir(src: Path, s3_uri: str, *, last: tuple[str, ...] = ()) -> list[str]:
    """Upload a folder to s3://bucket/prefix/ (files named in ``last`` after all others). Returns the keys."""
    import boto3

    bucket, _, prefix = s3_uri.removeprefix("s3://").partition("/")
    prefix = prefix.rstrip("/") + "/"
    s3 = boto3.client("s3")
    files = sorted((p for p in src.rglob("*") if p.is_file()), key=lambda p: (p.name in last, str(p)))
    keys = []
    for p in files:
        key = prefix + p.relative_to(src).as_posix()
        s3.upload_file(str(p), bucket, key)
        keys.append(key)
    return keys


def diag() -> dict:
    d: dict = {}
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader"],
                       capture_output=True, text=True)
    d["nvidia_smi"] = (r.stdout or r.stderr).strip()
    code = ("import json,torch;print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,"
            "'cuda_available':torch.cuda.is_available(),'archs':torch.cuda.get_arch_list(),"
            "'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    try:
        d["torch"] = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        d["torch"] = {"error": (r.stdout + r.stderr)[-500:]}
    d["isaaclab_version"] = (LAB / "VERSION").read_text().strip() if (LAB / "VERSION").exists() else None
    d["isaacsim_version"] = os.environ.get("ISAACSIM_VERSION")
    return d


def parse_train_log(path: Path) -> dict:
    steps, itt, rewards, last = [], [], [], None
    for line in ANSI.sub("", path.read_text(errors="replace")).splitlines():
        if m := STEPS.search(line):
            steps.append(float(m.group(1)))
        if m := ITER_T.search(line):
            itt.append(float(m.group(1)))
        if m := REWARD.search(line):
            rewards.append(float(m.group(1)))
        if m := LEARN.search(line):
            last = (int(m.group(1)) + 1, int(m.group(2)))

    def med(x: list[float]) -> float | None:
        return sorted(x)[len(x) // 2] if x else None
    return {"iterations_logged": len(itt), "last_iteration": last, "median_env_steps_per_s": med(steps[2:] or steps),
            "median_iteration_s": med(itt[2:] or itt), "first_reward": rewards[0] if rewards else None,
            "last_reward": rewards[-1] if rewards else None}


def check_bundle(bundle: Path, *, strict_descriptor: bool = True) -> dict:
    """Does the exported policy load and give a finite action of the right width for an input of the width it was built
    for? The model's own first layer gives the input width; the IO descriptor (when there is one) must agree with it and
    give the action width. ``strict_descriptor=False`` (an expert the simulator never runs): Isaac Lab could not describe
    every observation term (the contrib lift task's object position), so a disagreeing descriptor is noted, not fatal.
    (The runner's own binding needs a running Isaac Sim; this is what can be checked in a training job.)"""
    import torch
    import yaml

    try:
        model = torch.jit.load(str(bundle / "policy.pt"), map_location="cpu").eval()
        sd = model.state_dict()
        mats = [(k, v) for k, v in sd.items() if k.endswith("weight") and v.dim() == 2 and ".mlp." in f".{k}"] or \
            [(k, v) for k, v in sd.items() if k.endswith("weight") and v.dim() == 2]
        obs, act = int(mats[0][1].shape[1]), int(mats[-1][1].shape[0])
        res: dict = {"obs_dim": obs, "action_dim": act}
        if (bundle / "IO_descriptors.yaml").is_file():
            d = yaml.safe_load((bundle / "IO_descriptors.yaml").read_text())
            d_obs = sum(int(t["shape"][-1]) for t in d["observations"]["policy"])
            # Isaac Lab does not describe its height scan (mdp.height_scan has no IO descriptor): its width comes from
            # env.yaml's scanner, as robots-sim's runner binding adds it (robots_sim_contracts.height_scan_runner)
            from robots_sim_contracts.height_scan_runner import needs_height_scan
            scan = needs_height_scan(bundle) if (bundle / "env.yaml").is_file() else None
            if scan is not None and not any(str(t.get("full_path", "")).endswith(".height_scan")
                                            for t in d["observations"]["policy"]):
                d_obs += scan.width
                res["height_scan"] = {"rays": scan.width, "grid": list(scan.scanner.shape)}
            d_act = sum(int(a["shape"][-1]) for a in d["actions"])
            if (d_obs, d_act) != (obs, act):
                res["descriptor"] = f"declares {d_obs} -> {d_act}, the model is {obs} -> {act}"
                if strict_descriptor:
                    return {**res, "ok": False, "error": f"IO_descriptors.yaml {res['descriptor']}"}
        args = list(model.forward.schema.arguments)[1:] if hasattr(model.forward, "schema") else []
        if len(args) > 1:
            # a multi-input policy (rsl_rl's CNN export: forward(obs_1d, obs_2d: list[Tensor])): the image groups' shapes
            # are not in the bundle, so it cannot be probed with zeros; play.py ran it in Isaac Lab, which is the check
            return {**res, "ok": True, "inputs": [a.name for a in args],
                    "note": "multi-input (camera) policy: loaded, not probed"}
        with torch.no_grad():
            out = model(torch.zeros(1, obs))
        out = out[0] if isinstance(out, (tuple, list)) else out
        ok = tuple(out.shape)[-1] == act and bool(torch.isfinite(out).all())
        return {**res, "ok": ok, "output_shape": list(out.shape),
                **({} if ok else {"error": f"policy.pt gives shape {list(out.shape)} (or non-finite values), expected {act}"})}
    except Exception as e:  # noqa: BLE001 - reported as the gate's reason
        return {"ok": False, "error": repr(e)[:400]}


def fetch_package(s3_uri: str) -> Path:
    """Download a package (``s3://bucket/packages/<kind>/<name>/``) to WORK/packages/<kind>/<name> and point
    ``ROBOTS_SIM_PACKAGES`` at WORK/packages: the training env builds the robot (and, for robots-sim's own tasks, the
    scene and the task's randomisation) from them (robots_sim_rl_envs.packages)."""
    import boto3

    bucket, _, prefix = s3_uri.removeprefix("s3://").partition("/")
    prefix = prefix.rstrip("/") + "/"
    kind, name = prefix.rstrip("/").rsplit("/", 2)[-2:]          # .../packages/<robots|scenes|tasks>/<name>/
    root = WORK / "packages"
    dest = root / kind / name
    s3 = boto3.client("s3")
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents", []):
            rel = o["Key"][len(prefix):]
            if not rel or rel.endswith("/"):
                continue
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, o["Key"], str(out))
            n += 1
    os.environ["ROBOTS_SIM_PACKAGES"] = str(root)
    print(f"[rl_job] {kind[:-1]} package {name}: {n} files from {s3_uri}", flush=True)
    return dest


FONT = "/opt/robots-sim/font.ttf"          # images/rl/Dockerfile links a TrueType font there


def stitch(segments: list[tuple[Path, str]], out: Path, *, captions: bool = True) -> None:
    """One MP4 of the clips in order, each with its caption burnt in (ffmpeg drawtext; H.264, web playable). An ffmpeg
    without drawtext (no libfreetype) gives the reel without captions rather than none."""
    if not segments:
        raise ValueError("no clips to stitch")
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for p, _ in segments:
        cmd += ["-i", str(p)]
    parts = []
    for i, (_, caption) in enumerate(segments):
        # drawtext expands %{...} and the filter-graph parser strips one level of escaping first, so a literal % is
        # hard to pass through both; it is written as a word (the first reels with "success 100%" lost their captions)
        text = re.sub(r"[^A-Za-z0-9 .,/+()-]", " ", caption.replace("%", " percent"))
        draw = (f",drawtext=fontfile={FONT}:text='{text}':x=24:y=24:fontsize=28:fontcolor=white:"
                "box=1:boxcolor=black@0.55:boxborderw=10") if captions else ""
        parts.append(f"[{i}:v]scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1,fps=30{draw}[v{i}]")
    graph = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(len(segments))) + \
        f"concat=n={len(segments)}:v=1:a=0[out]"
    cmd += ["-filter_complex", graph, "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
            "-crf", "23", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and captions and "drawtext" in r.stderr:
        why = " | ".join(x for x in r.stderr.splitlines() if x.strip())[:700]
        print(f"[rl_job] ffmpeg failed with captions (font {FONT} exists: {Path(FONT).exists()}): {why}; "
              "the reel has no captions", flush=True)
        return stitch(segments, out, captions=False)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg exited {r.returncode}: {r.stderr[-400:]}")


class _Exported:
    """``exists()`` once an exported/policy.pt is under ``folder`` (run() stops a play that has exported)."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def exists(self) -> bool:
        return any(self.folder.rglob("exported/policy.pt"))


def newest_mp4(folder: Path, since: float) -> Path | None:
    vids = [p for p in folder.rglob("*.mp4") if p.stat().st_mtime >= since - 1]
    return max(vids, key=lambda p: p.stat().st_mtime, default=None)


def media_phase(h: dict, run_dir: Path, task: str, lib: str, py: list[str], presets: list[str], media: Path,
                summary: dict, *, smoke: bool) -> None:
    """The progression reel, Isaac Lab's pretrained reference and the evaluation episodes (design §5.11).
    Never fails the job: what goes wrong is listed in ``summary["media"]["errors"]`` and shown on the job's page."""
    from robots_sim_contracts.training import reel_pick, reel_targets

    errors: list[str] = []
    m: dict = {"videos": {}, "reel": [], "errors": errors, "reference": None}
    summary["media"] = m
    length = int(h.get("video_length") or 300)
    seed = int(h.get("seed") or 42)
    clips = media / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    total = int(h.get("max_iterations", 50))
    # every checkpoint of the experiment: a resumed job has the earlier run folder next to its own (the newest file wins)
    ckpts: dict[int, Path] = {}
    for p in sorted(run_dir.parent.glob("*/model_*.pt"), key=lambda q: q.stat().st_mtime):
        if re.fullmatch(r"model_\d+\.pt", p.name):
            ckpts[_iteration(p)] = p
    saved = sorted(ckpts)
    fractions = [float(x) for x in str(h.get("reel") or "0,0.1,0.5,1").split(",") if x.strip()]
    picks = reel_pick(saved, reel_targets(total, [1.0] if smoke else fractions))
    policies: list[tuple[str, Path]] = []
    reel_envs = str(h.get("reel_envs", 16))

    def play(checkpoint: str, label: str, *, video: bool = True) -> tuple[Path | None, Path | None]:
        """Play a checkpoint, with --video: (clip, exported policy) or Nones (the reason is in errors)."""
        t0 = time.time()
        cmd = py + ["scripts/reinforcement_learning/play.py", "--task", task, "--rl_library", lib, "--num_envs", reel_envs,
                    "--checkpoint", checkpoint, "--seed", str(seed)] + presets
        if video:
            cmd += ["--video", "--video_length", str(length)]
        rc = run(cmd, OUT / f"play_{label}.log", timeout=int(h.get("play_timeout_s", 1200)),
                 stop_when=None if video else _Exported(run_dir.parent if checkpoint != "pretrained" else LAB / ".pretrained_checkpoints"))
        if checkpoint == "pretrained":
            roots = [LAB / ".pretrained_checkpoints"]
        else:
            roots = [Path(checkpoint).parent]
        clip = next((v for v in (newest_mp4(r, t0) for r in roots if r.exists()) if v), None) if video else None
        pol = next((p for r in roots if r.exists() for p in r.rglob("exported/policy.pt") if p.stat().st_mtime >= t0 - 1), None)
        if video and clip is None:
            errors.append(f"{label}: play exited {rc} without a video (play_{label}.log)")
        if not video and pol is None:
            errors.append(f"{label}: play exited {rc} without an exported policy (play_{label}.log)")
        return clip, pol

    for it in picks:
        ck = ckpts[it]
        phase(f"reel: iteration {it}")
        clip, pol = play(str(ck), f"it{it}")
        entry: dict = {"iteration": it, "of": total}
        if clip is not None:
            dst = clips / f"iter_{it:06d}.mp4"
            shutil.move(str(clip), dst)
            entry["clip"] = f"media/clips/{dst.name}"
        if pol is not None:
            keep = WORK / "reel" / f"{it}" / "policy.pt"
            keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pol, keep)
            policies.append((f"it{it}", keep))
        m["reel"].append(entry)
    if m["reel"] and m["reel"][-1].get("clip"):
        shutil.copy2(media.parent / m["reel"][-1]["clip"], clips / "final.mp4")
        m["videos"]["final"] = "media/clips/final.mp4"

    ref_pol = None
    if h.get("reference") == "pretrained" and not smoke:
        phase("reference: Isaac Lab's pretrained checkpoint")
        # Isaac Lab looks the published checkpoint up by physics AND render backend ("<task>_physx_none_rsl_rl.pt"); with
        # --video the Kit renderer counts as "rtx" and nothing is found. So: fetch and export it without video, then play
        # the downloaded file with video.
        _, ref_pol = play("pretrained", "reference", video=False)
        m["reference"] = {"kind": "pretrained", "available": ref_pol is not None}
        if ref_pol is not None:
            ckpt = next((p for p in ref_pol.parent.parent.glob("*.pt")), None)
            m["reference"]["checkpoint"] = ckpt.name if ckpt else None
            if ckpt is not None:
                clip, _ = play(str(ckpt), "reference_clip")
                if clip is not None:
                    shutil.move(str(clip), clips / "reference.mp4")
                    m["videos"]["reference"] = "media/clips/reference.mp4"
            policies.append(("reference", ref_pol))
            if str(h.get("parity", "false")).lower() == "true":
                # the reference as a firmware model too (design §5.11): the same task contract, NVIDIA's policy
                from robots_sim_contracts.policy_bundle import swap_policy

                ref_bundle = media.parent / "reference_bundle"
                meta = swap_policy(media.parent / "published", ref_pol, ref_bundle, source=m["reference"].get("checkpoint") or "pretrained")
                chk = check_bundle(ref_bundle)
                m["reference"]["bundle"] = {"ok": bool(chk.get("ok")), "check": chk, "files": meta["files"]}
        else:
            if errors and errors[-1].startswith("reference:"):
                errors.pop()                 # not an error: the task has no published checkpoint for these backends
            m["reference"]["note"] = "Isaac Lab publishes no pretrained checkpoint for this task and these backends"

    eps = int(h.get("eval_episodes") or 0)
    if eps and policies:
        phase(f"evaluation: {len(policies)} policies x {min(eps, 8) if smoke else eps} episodes, seed {seed}")
        out = WORK / "eval.json"
        cmd = py + [str(Path(__file__).resolve().parent / "rl_evaluate.py"), "--task", task, "--episodes",
                    str(min(eps, 8) if smoke else eps), "--seed", str(seed), "--out", str(out)]
        for name, p in policies:
            cmd += ["--policy", f"{name}={p}"]
        if h.get("eval_success"):
            cmd += ["--success", str(h["eval_success"])]
        if h.get("robot"):
            cmd += ["--robot", str(h["robot"])]
        if h.get("robot_library_asset"):
            cmd += ["--library-asset", str(h["robot_library_asset"])]
        rc = run(cmd + presets, OUT / "eval.log", timeout=int(h.get("eval_timeout_s", 1800)))
        if rc == 0 and out.exists():
            ev = json.loads(out.read_text())
            pol = ev.get("policies") or {}
            final = f"it{picks[-1]}" if picks else None
            summary["evaluation"] = {"seed": ev.get("seed"), "episodes": ev.get("episodes"), "success": ev.get("success"),
                                     "ours": pol.get(final) if final else None, "reference": pol.get("reference"),
                                     "robot": ev.get("robot"), "policies": pol}
            for entry in m["reel"]:
                entry["eval"] = pol.get(f"it{entry['iteration']}")
            # the first reel point stands for the untrained policy, except in a resumed job (it starts trained)
            ref = pol.get("reference")
            first = pol.get(f"it{picks[0]}") if picks and not summary.get("resumed_from") else None
            if ref and first and ref.get("mean_return") is not None and first.get("mean_return") is not None \
                    and ref["mean_return"] <= first["mean_return"]:
                # a published checkpoint that does worse than the untrained policy does not run here as published
                # (the Humanoid one fell within 28 steps): not a baseline to compare with
                m["reference"] = {**(m.get("reference") or {}), "unreliable": True,
                                  "note": "Isaac Lab's pretrained policy did no better than the untrained one when played "
                                          "here, so it is not used as a baseline."}
        else:
            errors.append(f"evaluation exited {rc} (eval.log)")

    segs = []
    for entry in m["reel"]:
        if not entry.get("clip"):
            continue
        cap = f"Iteration {entry['iteration'] + 1} / {total}"
        ev = entry.get("eval") or {}
        if ev.get("mean_return") is not None:
            cap += f"   mean return {ev['mean_return']:.1f}"
        if ev.get("success_rate") is not None:
            cap += f"   success {ev['success_rate'] * 100:.0f}%"
        segs.append((media.parent / entry["clip"], cap))
    if m["videos"].get("reference"):
        ev = (summary.get("evaluation") or {}).get("reference") or {}
        cap = "Isaac Lab pretrained" + (f"   mean return {ev['mean_return']:.1f}" if ev.get("mean_return") is not None else "")
        segs.append((media.parent / m["videos"]["reference"], cap))
    if segs:
        try:
            stitch(segs, media / "reel.mp4")
            m["videos"]["reel"] = "media/reel.mp4"
        except Exception as e:  # noqa: BLE001
            errors.append(f"reel: {e!r}"[:400])
    train_clips = sorted((run_dir / "videos" / "train").glob("*.mp4")) if (run_dir / "videos" / "train").exists() else []
    if train_clips:
        m["videos"]["train"] = []
        for p in train_clips:
            shutil.copy2(p, clips / f"train_{p.name}")
            m["videos"]["train"].append(f"media/clips/train_{p.name}")


def parity_gate(h: dict, bundle: Path, pkg_doc: dict) -> dict:
    """Run the trained locomotion bundle and Isaac Sim's bundled policy for the robot through the simulator's own
    RobotPolicyRunner on a flat plane, with the robot package's speeds, spawn and fall heights (policy_parity.py).
    The platform registers the model only if ``ok`` (design §5.11)."""
    phase("parity gate: the trained policy in Isaac Sim's policy runner, against the bundled one")
    pol = (pkg_doc.get("sim") or {}).get("policy") or {}
    base, safety = pkg_doc.get("base") or {}, pkg_doc.get("safety") or {}
    out = WORK / "parity.json"
    out.unlink(missing_ok=True)
    py = h.get("isaacsim_python") or "/isaac-sim/python.sh"
    cmd = [py, str(Path(__file__).resolve().parent / "policy_parity.py"), str(bundle), str(out), "--spec", str(pol.get("spec")),
           "--spawn-z", str((pkg_doc.get("sim") or {}).get("spawn_z", 0.65)),
           "--fall-z", str(safety.get("fall_height") or 0.3),
           "--max-linear", str(base.get("max_linear", 0.8)), "--max-angular", str(base.get("max_angular", 1.0))]
    if h.get("parity_scene"):           # a rough-terrain policy also crosses the scene's terrain (design §5.11)
        cmd += ["--scene", str(WORK / "packages" / "scenes" / str(h["parity_scene"]))]
    t0 = time.time()
    rc = run(cmd, OUT / "parity.log", timeout=int(h.get("parity_timeout_s", 1500)))
    res = json.loads(out.read_text()) if out.exists() else {"ok": False, "error": f"policy_parity.py exited {rc} (parity.log)"}
    res["wall_s"] = round(time.time() - t0, 1)
    return {k: v for k, v in res.items() if k != "traceback"} | ({"error": res["traceback"][-600:]} if res.get("traceback") else {})


def sync_dir(src: Path, s3_uri: str, seen: dict) -> int:
    """Upload the files of ``src`` that are new or changed since the last call (``seen``: path -> (size, mtime))."""
    import boto3

    bucket, _, prefix = s3_uri.removeprefix("s3://").partition("/")
    prefix = prefix.rstrip("/") + "/"
    s3, n = boto3.client("s3"), 0
    for p in sorted(x for x in src.rglob("*") if x.is_file()):
        st = p.stat()
        sig = (st.st_size, st.st_mtime)
        if seen.get(str(p)) == sig:
            continue
        s3.upload_file(str(p), bucket, prefix + p.relative_to(src).as_posix())
        seen[str(p)] = sig
        n += 1
    return n


def sync_forever(src: Path, s3_uri: str, every_s: float, stop: threading.Event) -> None:
    """Checkpoints to S3 while training (design §5.11): a Spot interruption or a stopped job keeps its progress."""
    seen: dict = {}
    while not stop.wait(every_s):
        try:
            n = sync_dir(src, s3_uri, seen)
            if n:
                print(f"[rl_job] synced {n} files to {s3_uri}", flush=True)
        except Exception as e:  # noqa: BLE001 - the next round retries
            print(f"[rl_job] checkpoint sync failed: {e!r}", flush=True)


def resume_plan(keys: list[str]) -> tuple[str, int] | None:
    """(run folder, iteration) of the newest ``model_<n>.pt`` among S3 keys of a logs/ prefix, or None."""
    best = None
    for k in keys:
        m = re.search(r"(.*/)model_(\d+)\.pt$", k)
        if m and (best is None or int(m.group(2)) > best[1]):
            best = (m.group(1), int(m.group(2)))
    return best


def fetch_resume(s3_uri: str, dest: Path) -> tuple[Path, int] | None:
    """Download the run folder holding the newest checkpoint under ``s3_uri`` (a job's logs/ prefix) into ``dest``:
    (the checkpoint's local path, its iteration), or None when there is nothing to resume from."""
    import boto3

    bucket, _, prefix = s3_uri.removeprefix("s3://").partition("/")
    prefix = prefix.rstrip("/") + "/"
    s3 = boto3.client("s3")
    keys = [o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
            for o in page.get("Contents", [])]
    plan = resume_plan(keys)
    if plan is None:
        return None
    run_prefix, it = plan
    for k in keys:
        if k.startswith(run_prefix) and (not re.search(r"model_\d+\.pt$", k) or k.endswith(f"model_{it}.pt")):
            out = dest / k[len(prefix):]
            out.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, k, str(out))
    return dest / run_prefix[len(prefix):] / f"model_{it}.pt", it


def record(h: dict, policy: Path, task: str, episodes: int, py: list[str], presets: list[str]) -> dict:
    """Roll the expert out with cameras into a LeRobot v3 dataset; upload it to ``dataset_s3`` when given."""
    import boto3

    phase(f"recording {episodes} expert episodes")
    out, robot_yaml = WORK / "dataset", WORK / "robot.yaml"
    shutil.rmtree(out, ignore_errors=True)
    try:
        bucket, _, key = str(h["robot_yaml_s3"]).removeprefix("s3://").partition("/")
        boto3.client("s3").download_file(bucket, key, str(robot_yaml))
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"robot.yaml: {e!r}"[:400]}
    cmd = py + [str(Path(__file__).resolve().parent / "record_expert.py"), "--task", task, "--policy", str(policy),
                "--robot-yaml", str(robot_yaml), "--out", str(out), "--episodes", str(episodes),
                "--num_envs", str(h.get("record_envs", 8)), "--instruction", str(h.get("instruction", "Lift the red cube"))]
    if str(h.get("record_only_success", "false")).lower() == "true":
        cmd += ["--only-success"]
    if float(h.get("record_min_grip_rad") or 0) > 0:
        cmd += ["--min-grip-rad", str(h["record_min_grip_rad"]), "--gripper-joint", str(h.get("gripper_joint", "gripper"))]
    if h.get("randomisation_task"):
        cmd += ["--randomisation-task", str(h["randomisation_task"])]
    t0 = time.time()
    rc = run(cmd + presets, OUT / "record.log", timeout=int(h.get("record_timeout_s", 3600)))
    res: dict = {"rc": rc, "wall_s": round(time.time() - t0, 1)}
    if rc != 0 or not (out / "RECORD.json").exists():
        return {**res, "ok": False, "error": f"the recorder exited {rc} (record.log)"}
    rec = json.loads((out / "RECORD.json").read_text())
    info = json.loads((out / "meta" / "info.json").read_text())
    feats = info.get("features") or {}
    res.update(ok=rec.get("episodes", 0) >= min(episodes, 1), **rec, fps=info.get("fps"), robotType=info.get("robot_type"),
               cameras=[{"key": k, "shape": v.get("shape"), "dtype": "video"} for k, v in feats.items() if v.get("dtype") == "video"],
               state=(feats.get("observation.state") or {}).get("names"), action=(feats.get("action") or {}).get("names"),
               bytes=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()))
    if h.get("dataset_s3"):
        res["files"] = len(upload_dir(out, str(h["dataset_s3"])))
        res["s3"] = str(h["dataset_s3"])
    return res


def main() -> int:
    from robots_sim_contracts.policy_bundle import make_bundle
    from robots_sim_contracts.training_metrics import RslRlParser

    h = hp()
    recipe = h.get("recipe", "adhoc")
    task = h.get("task", "Isaac-Cartpole")
    lib = h.get("rl_library", "rsl_rl")
    presets = h.get("presets", "").split()
    keep = int(h.get("keep_checkpoints", 3))
    OUT.mkdir(parents=True, exist_ok=True)
    base = WORK / recipe
    publish_s3 = h.get("publish_s3")
    published, logs_target, media = base / "published", base / "logs", base / "media"
    published.mkdir(parents=True, exist_ok=True)
    logs_target.mkdir(parents=True, exist_ok=True)
    media.mkdir(parents=True, exist_ok=True)
    smoke = str(h.get("stage", "")).lower() == "smoke"
    if h.get("arm_action") in ("absolute", "relative", "limited"):
        # the SO-101 lift's arm action mode (so101_lift/env_cfg.py ARM_ACTION), for every Isaac Lab process of the job
        os.environ["ROBOTS_SIM_SO101_ARM_ACTION"] = h["arm_action"]
    if h.get("randomisation") not in (None, ""):
        # the task's robustness randomisation level (randomisation.py): read by the env config of every Isaac Lab process
        os.environ["ROBOTS_SIM_RANDOMISATION"] = f"{max(0.0, min(2.0, float(h['randomisation']))):g}"
    summary: dict = {"hyperparameters": h, "started": time.time()}

    def write_summary() -> None:
        text = json.dumps(summary, indent=1)
        (published / "SUMMARY.json").write_text(text)
        (OUT / "SUMMARY.json").write_text(text)
        if not publish_s3:
            return
        parent = publish_s3.rstrip("/").rsplit("/", 1)[0]
        try:
            if logs_target.exists():
                upload_dir(logs_target, parent + "/logs/")
            if any(media.rglob("*")):
                upload_dir(media, parent + "/media/")
            if (base / "reference_bundle" / "BUNDLE.json").is_file():
                upload_dir(base / "reference_bundle", parent + "/reference_bundle/", last=("BUNDLE.json",))
            upload_dir(published, publish_s3, last=("SUMMARY.json",))
        except Exception as e:  # noqa: BLE001 - the job's result is in model.tar.gz anyway; say why the platform sees nothing
            print(f"[rl_job] upload to {publish_s3} failed: {e!r}", flush=True)
            raise

    phase(f"diagnostics ({task})")
    summary["diag"] = diag()
    (OUT / "diag.json").write_text(json.dumps(summary["diag"], indent=1))
    print("[rl_job] diag:", json.dumps(summary["diag"]), flush=True)
    if not summary["diag"]["torch"].get("cuda_available"):
        summary["error"] = "torch cannot see a CUDA device (driver / CUDA 13 mismatch?)"
        write_summary()
        return 2

    # Isaac Lab writes <isaaclab>/logs; the link keeps the run folders out of the image's layers and next to the bundle
    logs = LAB / "logs"
    shutil.rmtree(logs, ignore_errors=True)
    logs.symlink_to(logs_target)
    if h.get("robot_package_s3"):
        try:
            pkg = fetch_package(str(h["robot_package_s3"]))
            import yaml

            from robots_sim_contracts.rl_robot import library_asset

            h.setdefault("robot", pkg.name)
            doc = yaml.safe_load((pkg / "robot.yaml").read_text())
            lib_asset = library_asset(yaml.safe_load((pkg / "assets.yaml").read_text())) \
                if (pkg / "assets.yaml").is_file() else None
            if lib_asset and (doc.get("sim") or {}).get("policy"):
                h["robot_library_asset"] = lib_asset    # the simulator loads this robot from Isaac Sim's library
            for uri in str(h.get("extra_packages_s3") or "").split():
                fetch_package(uri)                       # the scene and task packages a robots-sim task reads
        except Exception as e:  # noqa: BLE001
            summary["error"] = f"could not download the robot package {h['robot_package_s3']}: {e!r}"[:500]
            write_summary()
            return 2
    if h.get("scripted"):
        # a scripted expert (design §5.11): no training, the recorder rolls the scripted policy out with the cameras
        n_rec = int(h.get("record_episodes") or 0)
        py = [str(LAB / "isaaclab.sh"), "-p"]
        summary["scripted"] = h["scripted"]
        summary["dataset"] = record(h, Path(f"scripted:{h['scripted']}"), task, n_rec, py, presets)
        summary["finished"], summary["ok"] = time.time(), bool(summary["dataset"].get("ok"))
        write_summary()
        phase(f"done: {'ok' if summary['ok'] else 'FAILED'}")
        print("[rl_job] summary:", json.dumps({k: v for k, v in summary.items() if k != "diag"}), flush=True)
        return 0 if summary["ok"] else 1
    from robots_sim_contracts.training import reel_targets

    iterations = int(h.get("max_iterations", 50))
    fractions = [float(x) for x in str(h.get("reel") or "0,0.1,0.5,1").split(",") if x.strip()]
    want_media = str(h.get("media", "true")).lower() == "true"
    targets = reel_targets(iterations, [1.0] if smoke else fractions) if want_media else None
    stop = threading.Event()
    threading.Thread(target=prune_forever, args=(logs_target, keep, stop, targets), daemon=True).start()

    resumed_from = None
    if h.get("resume_s3") and not smoke:
        try:
            got = fetch_resume(str(h["resume_s3"]), logs_target)
        except Exception as e:  # noqa: BLE001
            got = None
            print(f"[rl_job] could not read {h['resume_s3']}: {e!r}; training from scratch", flush=True)
        if got is not None:
            resumed_from = {"checkpoint": got[0].name, "iteration": got[1], "from": str(h["resume_s3"])}
            summary["resumed_from"] = resumed_from
            phase(f"resuming from {got[0].parent.name}/{got[0].name}")
    if publish_s3 and not smoke and float(h.get("sync_every_s") or 0) > 0:
        threading.Thread(target=sync_forever, args=(logs_target, publish_s3.rstrip("/").rsplit("/", 1)[0] + "/logs/",
                                                    float(h["sync_every_s"]), stop), daemon=True).start()

    py = [str(LAB / "isaaclab.sh"), "-p"]
    ngpu = int(h.get("num_gpus") or 1)
    script = "train_multigpu.py" if ngpu > 1 else "train.py"
    todo = iterations - resumed_from["iteration"] - 1 if resumed_from else iterations
    if todo < 1:
        phase(f"nothing left to train: the checkpoint is at iteration {resumed_from['iteration']} of {iterations}")
        todo = 1
    train = py + [f"scripts/reinforcement_learning/{script}", "--task", task, "--rl_library", lib,
                  "--max_iterations", str(todo), "--export_io_descriptors"]
    if resumed_from:
        # rsl_rl restores the iteration counter: the run continues at the checkpoint's iteration for ``todo`` more
        train += ["--checkpoint", str(next(logs_target.rglob(resumed_from["checkpoint"])))]
    if ngpu > 1:
        train += ["--num_gpus", str(ngpu)]
        summary["num_gpus"] = ngpu
    if h.get("num_envs"):
        train += ["--num_envs", str(h["num_envs"])]
    if h.get("seed"):
        train += ["--seed", str(h["seed"])]
    clips = int(h.get("train_clips") or 0)
    if clips > 0 and want_media and not smoke and ngpu == 1:
        # clips spread over the run: env steps = iterations x steps per environment (rsl_rl's num_steps_per_env)
        length = int(h.get("video_length") or 300)
        steps = iterations * int(h.get("steps_per_env") or 24)
        train += ["--video", "--video_length", str(length), "--video_interval", str(max(length + 1, steps // clips))]
    train += presets + h.get("overrides", "").split()
    summary["train_cmd"] = train
    phase(f"training -> {iterations} iterations, {h.get('num_envs', 'default')} environments")
    t0 = time.time()
    rc = run(train, OUT / "train.log", tap=RslRlParser() if lib == "rsl_rl" else None)
    summary["train_rc"], summary["train_wall_s"] = rc, round(time.time() - t0, 1)
    if (OUT / "train.log").exists():
        summary["train"] = parse_train_log(OUT / "train.log")
    prune_once(logs_target, keep, targets)

    ok = rc == 0
    run_dir = None
    if ok and str(h.get("export", "true")).lower() == "true":
        phase("export")
        play = py + ["scripts/reinforcement_learning/play.py", "--task", task, "--rl_library", lib, "--num_envs", "16"]
        ck = newest_checkpoint(logs_target)
        if ck is not None:
            play += ["--checkpoint", str(ck)]
        play += presets

        def exported() -> Path | None:
            return next(iter(sorted(logs_target.glob("**/exported/policy.pt"))), None)

        class Glob:                       # run() stops play once its export is there
            def exists(self) -> bool:
                return exported() is not None
        summary["play_rc"] = run(play, OUT / "play.log", stop_when=Glob(), timeout=1200)  # type: ignore[arg-type]
        pol = exported()
        summary["exported"] = pol is not None
        if pol is not None:
            run_dir = pol.parent.parent
            strict = str(h.get("strict_bundle", "true")).lower() == "true" and int(h.get("record_episodes") or 0) == 0
            meta = make_bundle(run_dir, published, require_descriptor=strict)
            summary["bundle"] = meta
            summary["bundle_check"] = check_bundle(published, strict_descriptor=strict)
            ok = bool(summary["bundle_check"]["ok"])
            n_rec = int(h.get("record_episodes") or 0)
            if ok and n_rec > 0:
                summary["dataset"] = record(h, published / "policy.pt", task, n_rec, py, presets)
                ok = bool(summary["dataset"].get("ok"))
            if ok and not smoke and str(h.get("parity", "false")).lower() == "true" and h.get("robot_package_s3"):
                import yaml

                pkg_doc = yaml.safe_load((WORK / "packages" / "robots" / str(h["robot"]) / "robot.yaml").read_text())
                try:
                    summary["parity"] = parity_gate(h, published, pkg_doc)
                except Exception as e:  # noqa: BLE001 - the gate's result, not a crash of the job
                    summary["parity"] = {"ok": False, "error": repr(e)[:400]}
            if ok and want_media:
                try:
                    media_phase(h, run_dir, task, lib, py, presets, media, summary, smoke=smoke)
                except Exception as e:  # noqa: BLE001 - media never fails the job
                    summary.setdefault("media", {}).setdefault("errors", []).append(f"media: {e!r}"[:400])
            # NVIDIA's pretrained policy is registered for the robot's firmware too (<model>_isaaclab): it passes the same
            # gate first (NVIDIA's Go2 checkpoint tipped over in all 10 fleet episodes of 21 Nov)
            ref_bundle = media.parent / "reference_bundle"
            if "parity" in summary and (ref_bundle / "BUNDLE.json").is_file():
                try:
                    summary["parity_reference"] = parity_gate(h, ref_bundle, pkg_doc)
                except Exception as e:  # noqa: BLE001
                    summary["parity_reference"] = {"ok": False, "error": repr(e)[:400]}
        else:
            ok = False
    summary["finished"] = time.time()
    summary["ok"] = ok
    stop.set()
    write_summary()
    phase(f"done: {'ok' if ok else 'FAILED'}")
    print("[rl_job] summary:", json.dumps({k: v for k, v in summary.items() if k not in ("diag", "train_cmd")}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    # the job's trainer (robots_sim_contracts.trainers) names the module that runs it: this one for Isaac Lab's train.py,
    # fauna_job.py for fauna-lab's trainers (the Sprout recipes)
    import importlib

    from robots_sim_contracts import trainers

    job = trainers.TRAINERS[hp().get("trainer") or trainers.ISAACLAB]["job"]
    raise SystemExit(main() if job == "rl_job" else importlib.import_module(job).main())
