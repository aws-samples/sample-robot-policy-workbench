"""Model training (design §5.10): recipes, job naming, the smoke gate, and the model a training job produces.

A **training job** fine-tunes a policy on one dataset (exported from runs or imported, §5.8) with a **recipe**: the
policy's training settings in the trainer image's registry (``images/train/trainer/policies/<recipe>.yaml``, vendored
from aws-samples/sample-lerobot-policy-finetuning-on-sagemaker). It runs as up to three SageMaker training jobs in turn,
each started when the previous one has completed:

    stage    CPU job, network on: copies the recipe's base weights from the Hugging Face Hub to S3 (once per recipe
             and pinned revision; skipped when already staged)
    smoke    200 steps on the training job's instance type, network isolation on. The gate: the trainer exited 0, the
             held-out error is finite, at least half of the trainable tensors moved, no trainable parameter is stored
             in bf16, and the published checkpoint reloads offline. Its step rate sizes the training job's time limit
    train    the full run, network isolation on, checkpoints mirrored to S3 (Spot resumes from them); held-out
             evaluation against the hold-still baseline; the published model as plain files under ``published/``

When ``train`` completes, the platform writes a ``model.yaml`` next to the published weights: the training job's
output is then a **model** (§5.9) that any control stack running its policy type can load in a run.

Dependency-free, like the rest of this package. ``RECIPES`` repeats the registry facts the API needs (it has no YAML
of the image); tests/test_training.py checks that both agree.
"""
from __future__ import annotations

import math
import re
from typing import Any

TRAINING_PREFIX = "training#"            # runs table: partition training#<id>, sort key #training
TRAINING_ITEM = "#training"
STAGES = ("stage", "smoke", "train")
TERMINAL = ("succeeded", "failed", "cancelled")
SMOKE_STEPS = 200
HUB_STAGE_INSTANCE = "ml.m5.4xlarge"
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,62}$")      # a trained model's name = its package name
SMOLVLM2 = {"repo": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "revision": "7b375e1b73b11138ff12fe22c8f2822d8fe03467",
            "role": "vlm_backbone_and_tokenizer", "gated": False}

# GPU of each instance type a recipe may run on: (GPU, memory GB, GPUs). Single-GPU types only: the trainer is one
# process on one GPU, a multi-GPU type costs more for the same step rate.
INSTANCES = {
    # RTX PRO Server 6000 (Blackwell, sm_120: the trainer image's torch 2.8 cu129 is built for it); the default where
    # ml.g6e is not offered for training (eu-west-2). No step rate measured yet: the smoke test measures it.
    "ml.g7e.2xlarge": ("RTX PRO 6000", 96, 1), "ml.g7e.4xlarge": ("RTX PRO 6000", 96, 1),
    "ml.g7e.8xlarge": ("RTX PRO 6000", 96, 1),
    "ml.g6e.xlarge": ("L40S", 48, 1), "ml.g6e.2xlarge": ("L40S", 48, 1), "ml.g6e.4xlarge": ("L40S", 48, 1),
    "ml.g5.2xlarge": ("A10G", 24, 1), "ml.g5.4xlarge": ("A10G", 24, 1), "ml.g5.8xlarge": ("A10G", 24, 1), "ml.g6.4xlarge": ("L4", 24, 1),
    # multi-GPU types: RL recipes only (Isaac Lab's train_multigpu: one process and one set of environments per GPU)
    "ml.g7e.12xlarge": ("RTX PRO 6000", 96, 2), "ml.g6.12xlarge": ("L4", 24, 4), "ml.g5.12xlarge": ("A10G", 24, 4),
}

RECIPES: dict[str, dict[str, Any]] = {
    "smolvla_base": {
        "display_name": "Fine-tune lerobot/smolvla_base",
        "description": "SmolVLA's robot-pretrained action expert, fine-tuned on your dataset: the recipe the published "
                       "PickOrange models used. Licence of the base unresolved (Apache-2.0 tag, no licence text).",
        "policy_type": "smolvla",
        "base_model": "lerobot/smolvla_base",
        "hub_artifacts": [
            {"repo": "lerobot/smolvla_base", "revision": "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6", "role": "base_policy",
             "gated": False},
            SMOLVLM2],
        "licence": {"class": "unknown", "url": "https://huggingface.co/lerobot/smolvla_base", "requires_accept": True,
                    "summary": "The base's Hub card carries an Apache-2.0 tag but no licence text and no statement about "
                               "its pretraining data; a fine-tune inherits whatever terms bind the base."},
        "requires_language": True, "max_action_dim": 32, "max_cameras": 3, "camera_rename": True,
        "defaults": {"steps": 20000, "batch_size": 16, "chunk": 50, "save_freq": 5000},
        "step_rate": {"L40S": 4.77}, "min_gpu_memory_gb": 24, "checkpoint_gb": 3,
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g6e.4xlarge", "ml.g6e.2xlarge", "ml.g6e.xlarge",
                           "ml.g5.4xlarge"],
    },
    "smolvla": {
        "display_name": "Train SmolVLA's action expert on SmolVLM2",
        "description": "The action expert trained from scratch on the frozen SmolVLM2-500M backbone: licence-clean "
                       "(Apache-2.0), without the base's robot pretraining (the sample's measured recipe).",
        "policy_type": "smolvla",
        "base_model": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "hub_artifacts": [SMOLVLM2],
        "licence": {"class": "clean", "url": "https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
                    "requires_accept": False, "summary": "Apache-2.0 backbone; the action expert is trained from scratch."},
        "requires_language": True, "max_action_dim": 32, "max_cameras": None, "camera_rename": False,
        "defaults": {"steps": 20000, "batch_size": 16, "chunk": 50, "save_freq": 5000},
        "step_rate": {"L40S": 4.77}, "min_gpu_memory_gb": 24, "checkpoint_gb": 3,
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g6e.4xlarge", "ml.g6e.2xlarge", "ml.g6e.xlarge",
                           "ml.g5.4xlarge"],
    },
    # Imitation-learning policies trained from scratch on the dataset (design §5.10): no language input, no base weights
    # to stage (ACT's only inherited weights, torchvision's ResNet18 ImageNet file, are in the trainer image). The same
    # control stack runs them (packages/controllers/smolvla: any LeRobot policy type it lists).
    "act": {
        "display_name": "Train ACT (Action Chunking Transformer)",
        "description": "A transformer that predicts a chunk of joint targets from the cameras and joint state, trained "
                       "from scratch on your dataset (Apache-2.0; ResNet18 ImageNet initialisation). No language input.",
        "policy_type": "act",
        "base_model": None,
        "hub_artifacts": [],
        "licence": {"class": "clean", "url": "https://github.com/huggingface/lerobot/blob/v0.6.1/LICENSE",
                    "requires_accept": False,
                    "summary": "Trained from scratch with lerobot 0.6.1 (Apache-2.0); the ResNet18 initialisation is torchvision's (BSD-3-Clause)."},
        "requires_language": False, "max_action_dim": None, "max_cameras": None, "camera_rename": False,
        "defaults": {"steps": 100000, "batch_size": 8, "chunk": 24, "save_freq": 10000},
        "step_rate": {"L40S": 10.0, "A10G": 5.0, "T4": 1.74, "RTX PRO 6000": 11.9}, "min_gpu_memory_gb": 16, "checkpoint_gb": 1,
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g6e.4xlarge", "ml.g6e.2xlarge", "ml.g6e.xlarge",
                           "ml.g6.4xlarge", "ml.g5.4xlarge", "ml.g5.2xlarge"],
    },
    "diffusion": {
        "display_name": "Train Diffusion Policy",
        "description": "A denoising diffusion model over action chunks, conditioned on two consecutive observations, "
                       "trained from scratch on your dataset (Apache-2.0). No language input; slower to infer (100 "
                       "denoising steps per chunk).",
        "policy_type": "diffusion",
        "base_model": None,
        "hub_artifacts": [],
        "licence": {"class": "clean", "url": "https://github.com/huggingface/lerobot/blob/v0.6.1/LICENSE",
                    "requires_accept": False, "summary": "Trained from scratch with lerobot 0.6.1 (Apache-2.0)."},
        "requires_language": False, "max_action_dim": None, "max_cameras": None, "camera_rename": False,
        "defaults": {"steps": 100000, "batch_size": 16, "chunk": 24, "save_freq": 10000},
        "step_rate": {"L40S": 6.25, "RTX PRO 6000": 7.0}, "min_gpu_memory_gb": 24, "checkpoint_gb": 2.4,
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g6e.4xlarge", "ml.g6e.2xlarge", "ml.g6e.xlarge",
                           "ml.g6.4xlarge", "ml.g5.4xlarge"],
    },
    # SimVLA (arXiv 2602.18224; wiki comparisons/vla-model-selection-2026): the smallest VLA within 80 % of the best
    # published score on every major benchmark it reports. Its own code (github.com/LUOyk1999/SimVLA, pinned) in the
    # robots-sim/simvla image, not LeRobot: the job runs images/simvla (trainer "simvla"), and the model runs behind
    # the policy server (design §5.9; the fleet starts the server task for the run).
    "simvla": {
        "display_name": "Train SimVLA (0.5B, served by its own code)",
        "description": "SmolVLM-500M with a flow-matching action transformer, trained from the VLM on your dataset "
                       "with SimVLA's recipe (Apache-2.0). The model runs on the fleet behind the openpi protocol "
                       "(control stack policy_server).",
        "trainer": "simvla", "server": "simvla",
        "policy_type": "openpi_server",
        "base_model": "HuggingFaceTB/SmolVLM-500M-Instruct",
        "hub_artifacts": [],                 # the backbone is baked into the image at a pinned revision
        "licence": {"class": "clean", "url": "https://github.com/LUOyk1999/SimVLA/blob/main/LICENSE",
                    "requires_accept": False,
                    "summary": "SimVLA's code is Apache-2.0; the SmolVLM-500M-Instruct backbone is Apache-2.0."},
        "requires_language": True, "max_action_dim": None, "max_cameras": 3, "camera_rename": False,
        "defaults": {"steps": 20000, "batch_size": 32, "chunk": 30, "save_freq": 20000},
        "step_rate": {}, "min_gpu_memory_gb": 24, "checkpoint_gb": 2.5,
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge"],
    },
}
MAX_STEPS = 200_000
MAX_BATCH = 64


def training_s3_prefix(training_id: str) -> str:
    return f"training/{training_id}/"


def hub_s3_prefix(recipe: str) -> str:
    """Staged base weights of a recipe, shared by every training job that uses it (the hub channel)."""
    return f"training/hub/{recipe}/"


def checkpoint_prefix(training_id: str, stage: str) -> str:
    return f"{training_s3_prefix(training_id)}{stage}/checkpoints/"


def published_prefix(training_id: str, recipe: str) -> str:
    """The trained model's package directory: the published weights (``pretrained_model/``), its SUMMARY.json and
    licence notice, mirrored by the training job; the platform adds ``model.yaml`` here when it registers the model."""
    return f"{checkpoint_prefix(training_id, 'train')}{recipe}/published/"


def job_name(training_id: str, stage: str, attempt: int = 1) -> str:
    """Deterministic per stage and attempt: a second try to start the same attempt fails at SageMaker (the name exists),
    so advancing a training job twice (event and poll) can never start two jobs. ``attempt`` > 1: the stage was moved
    to another instance type (capacity fallback, design §5.11) and gets a new name (``-a2``)."""
    suffix = f"-a{attempt}" if attempt > 1 else ""
    name = re.sub(r"[^a-zA-Z0-9-]", "-", f"rs-{training_id}-{stage}")
    name = re.sub(r"-{2,}", "-", name)[:63 - len(suffix)].strip("-")
    return name + suffix


def parse_job_name(name: str) -> tuple[str, str] | None:
    m = re.match(r"^rs-(.+)-(stage|smoke|train|demo)(?:-a\d+)?$", name or "")
    return (m.group(1), m.group(2)) if m else None


def fallback_types(chain: list[str], current: str | None, *, min_gpu_memory_gb: int = 0) -> list[str]:
    """The instance types after ``current`` in a recipe's preference list that can run the same job: the same number of
    GPUs (a multi-GPU job stays multi-GPU) and enough GPU memory (design §5.11)."""
    if current not in INSTANCES:
        return []
    n = INSTANCES[current][2]
    after = chain[chain.index(current) + 1:] if current in chain else list(chain)
    return [i for i in after if i in INSTANCES and INSTANCES[i][2] == n and INSTANCES[i][1] >= min_gpu_memory_gb]


CAPACITY_MESSAGE = re.compile(r"capacity|ResourceLimitExceeded|resource limit", re.I)


def capacity_error(text: str | None) -> bool:
    """Is this SageMaker error or status message about instance capacity or the account's quota (so another
    instance type may start), rather than a fault of the job?"""
    return bool(text and CAPACITY_MESSAGE.search(text))


def max_runtime_seconds(steps: int, step_rate: float, *, multiplier: float = 3.0) -> int:
    """15 min of start-up + 20 min of evaluation and publishing + steps / rate x multiplier (the sample's rule)."""
    if step_rate <= 0:
        raise ValueError("step_rate must be > 0")
    return int(15 * 60 + 20 * 60 + steps / step_rate * multiplier)


class OverrideError(ValueError):
    pass


FREEZE_RECIPES = ("smolvla_base", "smolvla")          # policies with a vision encoder to freeze
CHUNK_RECIPES = {"smolvla": (8, 100), "act": (8, 100), "diffusion": (8, 63)}     # recipes whose chunk is a setting of ours


def sft_overrides(recipe: str, payload: dict[str, Any]) -> dict[str, Any]:
    """The method knobs of a LeRobot fine-tuning request, validated against what the recipe's trainer takes:

    ``learningRate`` (1e-7..1e-2), ``weightDecay`` (0..1), ``imageAugmentation`` (LeRobot's colour/sharpness transforms
    on the training frames), ``freezeVisionEncoder`` (SmolVLA recipes), ``chunkSize`` (the action chunk the policy is
    trained to predict; recipes that train theirs from scratch), ``seed``. Returns ``{"flags": [...extra trainer
    flags], "chunk": n | None, "seed": n | None, "applied": {name: value}}``; raises OverrideError on a bad value or a
    knob the recipe does not have (the flags are appended to the trainer's argv: a wrong one fails the smoke job)."""
    flags: list[str] = []
    applied: dict[str, Any] = {}

    def num(key: str, lo: float, hi: float) -> float | None:
        v = payload.get(key)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= float(v) <= hi:
            raise OverrideError(f"'{key}' must be a number in [{lo:g}, {hi:g}]")
        applied[key] = float(v)
        return float(v)

    def flag(key: str) -> bool | None:
        v = payload.get(key)
        if v is None:
            return None
        if not isinstance(v, bool):
            raise OverrideError(f"'{key}' must be true or false")
        applied[key] = v
        return v

    if (lr := num("learningRate", 1e-7, 1e-2)) is not None:
        flags.append(f"--policy.optimizer_lr={lr:g}")
    if (wd := num("weightDecay", 0.0, 1.0)) is not None:
        flags.append(f"--policy.optimizer_weight_decay={wd:g}")
    if flag("imageAugmentation"):
        flags.append("--dataset.image_transforms.enable=true")
    if (fz := flag("freezeVisionEncoder")) is not None:
        if recipe not in FREEZE_RECIPES:
            raise OverrideError(f"'freezeVisionEncoder' applies to the SmolVLA recipes {list(FREEZE_RECIPES)}")
        flags.append(f"--policy.freeze_vision_encoder={str(fz).lower()}")
    chunk = None
    if payload.get("chunkSize") is not None:
        if recipe not in CHUNK_RECIPES:
            raise OverrideError(f"'chunkSize' applies to recipes that train their own chunk {sorted(CHUNK_RECIPES)}: "
                                f"{recipe} keeps its pretrained chunk")
        lo, hi = CHUNK_RECIPES[recipe]
        v = payload["chunkSize"]
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            raise OverrideError(f"'chunkSize' must be an integer in [{lo}, {hi}] for {recipe}")
        chunk, applied["chunkSize"] = v, v
    seed = None
    if payload.get("seed") is not None:
        v = payload["seed"]
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < 2**31:
            raise OverrideError("'seed' must be a non-negative integer")
        seed, applied["seed"] = v, v
    return {"flags": flags, "chunk": chunk, "seed": seed, "applied": applied}


def estimate_hours(recipe: str, instance: str, steps: int, step_rate: float | None = None) -> float | None:
    rate = step_rate or RECIPES[recipe]["step_rate"].get(INSTANCES.get(instance, ("?",))[0])
    return None if not rate else round((steps / rate + 35 * 60) / 3600, 2)


def dataset_fit(recipe: str, dataset: dict[str, Any]) -> list[str]:
    """Why a dataset cannot train with this recipe ([] = it can). ``dataset`` is the dataset item (§5.8)."""
    r = RECIPES[recipe]
    why: list[str] = []
    if dataset.get("status") != "succeeded":
        why.append(f"the dataset is {dataset.get('status')}, not succeeded")
        return why
    s = dataset.get("summary") or {}
    cams = [c["key"] if isinstance(c, dict) else c for c in (s.get("cameras") or [])] or \
        [k for k in (dataset.get("expected") or {}).get("cameras") or []]
    if not cams and dataset.get("origin") != "huggingface":
        cams = list(dataset.get("cameras") or [])
    ntasks = int(s.get("tasks") or len(dataset.get("tasks") or []))
    if r["requires_language"] and ntasks < 1:
        why.append("the policy is conditioned on a language instruction, and the dataset has no task string")
    adim = len(s.get("action") or []) or None
    if adim and r["max_action_dim"] and adim > r["max_action_dim"]:
        why.append(f"{adim} action values; the policy pads actions to {r['max_action_dim']} and cannot take more")
    if r.get("max_cameras") and cams and len(cams) > r["max_cameras"]:
        why.append(f"{len(cams)} cameras; the base has {r['max_cameras']} camera slots")
    if int(s.get("episodes") or 0) < 2:
        why.append("fewer than 2 episodes: nothing left to hold out for the evaluation")
    return why


def smoke_gate(summary: dict[str, Any]) -> tuple[bool, list[str], float | None]:
    """(passed, reasons, step rate) from the smoke job's SUMMARY.json. Never asks a 200-step policy to beat holding
    still: that is expected to fail; what must hold is that the pipeline works end to end."""
    reasons = []
    evals = summary.get("evals") or {}
    first = next(iter(evals.values()), None) if isinstance(evals, dict) else (evals[0] if evals else None)
    mae = (first or {}).get("joints_mae")
    if mae is None or not math.isfinite(float(mae)):
        reasons.append("no finite held-out error (the evaluation did not run or produced NaN)")
    if summary.get("train_exitcode") not in (0, None):
        reasons.append(f"the trainer exited {summary.get('train_exitcode')}")
    sm = summary.get("smoke") or {}
    if sm.get("error"):
        reasons.append(f"the smoke checks failed to run: {sm['error']}")
    else:
        moved = sm.get("weights_moved_fraction")
        if moved is not None and moved < 0.5:
            reasons.append(f"only {moved:.0%} of the trainable tensors changed: the run trained (or loaded) nothing")
        if sm.get("bf16_trainable_params"):
            reasons.append(f"{sm['bf16_trainable_params']} trainable parameters are stored in bf16 (small updates are lost)")
    rc = summary.get("reload_check") or {}
    if rc and not rc.get("ok", True):
        reasons.append(f"the published checkpoint did not reload offline: {rc.get('error') or rc.get('max_abs_diff_vs_eval')}")
    rate = summary.get("step_rate")
    return not reasons, reasons, float(rate) if rate else None


KEEP_CHECKPOINTS = 3


def checkpoint_name(step: int, total_steps: int) -> str:
    """lerobot's checkpoint directory name (get_step_identifier): the step, zero-padded to at least 6 digits."""
    return f"{step:0{max(6, len(str(total_steps)))}d}"


def kept_checkpoints(steps: int, save_freq: int, keep: int = KEEP_CHECKPOINTS) -> list[str]:
    """The checkpoints a training job keeps (lerobot saves every save_freq steps and at the last step; the job prunes
    all but the newest ``keep``): the ones it evaluates on the held-out episodes, so the error can be followed."""
    saves = sorted({s for s in range(save_freq, steps + 1, save_freq)} | {steps})
    return [checkpoint_name(s, steps) for s in saves[-keep:]]


def _eval_step(name: str) -> float:
    digits = "".join(ch for ch in name if ch.isdigit())
    return float(digits) if digits else float("inf")        # eval_last.json: the newest


def held_out_result(summary: dict[str, Any]) -> dict[str, Any] | None:
    """The held-out open-loop error of the newest evaluated checkpoint, against the hold-still baseline."""
    evals = summary.get("evals") or {}
    items = [v for _, v in sorted(evals.items(), key=lambda kv: _eval_step(kv[0]))] if isinstance(evals, dict) \
        else list(evals)
    items = [e for e in items if isinstance(e, dict) and e.get("joints_mae") is not None]
    if not items:
        return None
    e = items[-1]
    mae, hold = e.get("joints_mae"), e.get("joints_hold")
    if mae is None:
        return None
    return {"mae": float(mae), "hold": float(hold) if hold is not None else None,
            "ratio": round(float(mae) / float(hold), 3) if hold else None, "beatsHold": e.get("beats_hold"),
            "episodes": e.get("episodes"), "stride": e.get("stride"), "checkpointStep": summary.get("checkpoint_step")}


def trained_model_doc(training: dict[str, Any], dataset: dict[str, Any], summary: dict[str, Any] | None, *,
                      step_s: float | None = None) -> dict[str, Any]:
    """The ``model.yaml`` of a trained model (§5.9): what a control stack needs to run it, and where it came from.

    Cameras: the dataset's keys (``observation.images.<robot camera>``), which is also what a ``smolvla_base``
    fine-tune takes (its preprocessor renames them onto the base's slots). Prompt: a single-task dataset's task
    string, byte-identical (a SmolVLA policy is sensitive to it), else the run's task instruction."""
    recipe = RECIPES[training["recipe"]]
    s = dataset.get("summary") or {}
    cams = [c["key"] if isinstance(c, dict) else c for c in (s.get("cameras") or [])]
    shape = next((c.get("shape") for c in s.get("cameras") or [] if isinstance(c, dict) and c.get("shape")), None)
    task_names = list(s.get("taskNames") or dataset.get("tasks") or [])
    prompt = task_names[0] if dataset.get("origin") == "huggingface" and len(task_names) == 1 else "task"
    src = dataset.get("source") or {}
    result = held_out_result(summary or {})
    fps = s.get("fps") or dataset.get("fps")
    doc = {
        "name": training["modelName"],
        "display_name": training.get("displayName") or training["modelName"],
        "description": (f"{recipe['display_name']} on dataset {dataset.get('name')} ({training.get('steps')} steps, "
                        f"batch {training.get('batchSize')}), trained in robots-sim (training job {training['trainingId']})."),
        "policy_type": recipe["policy_type"],
        "robots": [training["robot"]],
        "tasks": [t for t in dataset.get("tasks") or [] if dataset.get("origin") != "huggingface"],
        "source": {"training": training["trainingId"], "recipe": training["recipe"], "revision": None,
                   "url": None, "hub": None},
        "licence": "apache-2.0" if recipe["licence"]["class"] == "clean" else f"{recipe['licence']['class']} (see LICENCE_NOTICE.md)",
        "weights": "pretrained_model",
        "interface": {
            "cameras": {c.rsplit(".", 1)[-1]: c for c in cams},
            "state": {"dim": len(s.get("state") or []) or None, "units": "motor"},
            "action": {"dim": len(s.get("action") or []) or None, "units": "motor"},
            "image_shape": [shape[2], shape[0], shape[1]] if shape and len(shape) == 3 else None,
            "prompt": prompt,
        },
        "inference": {"action_steps": int(training.get("chunk") or recipe["defaults"]["chunk"]),
                      "step_s": step_s or (1 / fps if fps else 1 / 30)},
        "training": {"base_model": recipe["base_model"], "recipe": training["recipe"],
                     "datasets": [src.get("hub") or dataset.get("name")], "dataset_id": dataset.get("datasetId"),
                     "episodes": s.get("episodes"), "steps": training.get("steps"), "batch_size": training.get("batchSize"),
                     "framework": "SimVLA 32700d0" if recipe.get("trainer") == "simvla" else "lerobot 0.6.1",
                     "instance_type": training.get("instanceType")},
        "reported": {
            "result": (f"held-out open-loop error {result['ratio']}x the hold-still baseline ({result['beatsHold']} joints "
                       "better than holding still)") if result and result.get("ratio") is not None else "not evaluated",
            "setting": "open loop on held-out episodes of the training dataset (not a simulated rollout)",
            "source": f"robots-sim training job {training['trainingId']}",
        },
    }
    if recipe.get("server"):
        # a model behind a policy server (design §5.9): the fleet starts the server image for the run, and the
        # policy_server stack sends the robot's observation under the server's keys (robots_sim_simvla.serve)
        doc["server"] = {"image": recipe["server"]}
        doc["weights"] = "pretrained_model"
        doc["interface"] = {
            "cameras": {c.rsplit(".", 1)[-1]: "observation/images/" + c.rsplit(".", 1)[-1] for c in cams},
            "state": {"key": "observation/state", "dim": len(s.get("state") or []) or None, "units": "motor"},
            "action": {"key": "actions", "dim": len(s.get("action") or []) or None, "units": "motor"},
            "prompt": prompt, "prompt_key": "prompt",
        }
    return doc


# ----------------------------------------------------------------------------- RL recipes (Isaac Lab; design §5.11)
#
# A reinforcement-learning training job has no dataset and no base weights to stage: it runs an Isaac Lab task with an
# RL library in the ``robots-sim/rl`` image (images/rl) and publishes a policy bundle (policy_bundle.py). Stages: ``smoke``
# (a few iterations; the gate), ``train``, then the model is registered. Job names, S3 layout and the API are those of the
# fine-tuning jobs above; ``RECIPES`` stays the VLA registry (tests compare it with the vendored trainer's YAML).

MAX_RL_ITERATIONS = 30_000
MAX_RL_ENVS = 16_384
RL_BUNDLE_FILES = ("policy.pt", "env.yaml", "IO_descriptors.yaml", "agent.yaml", "BUNDLE.json")
# a Fauna deploy bundle (fauna_recipes.py): the graph, its settings and provenance, and the hashes the job recorded
FAUNA_BUNDLE_FILES = ("policy.onnx", "settings.json", "metadata.json", "BUNDLE.json")
# Demo media and evaluation of a finished RL job (design §5.11). Per recipe:
#   steps_per_env  rsl_rl's num_steps_per_env of the task's agent config (env steps per iteration; sizes clip intervals)
#   video      {"length": env steps per clip, "train_clips": clips recorded while training (0 = none: rendering the
#              training scene slows big runs)}
#   reel       fractions of the run whose checkpoints are played into the progression reel (same seed each)
#   reference  "pretrained": also play Isaac Lab's published checkpoint of the task, when one exists
#   eval       {"episodes": one per environment, "success": "timeout" (survived the whole episode) | "lift" | None}
#              "timeout" only where falling or failing ends the episode early and an untrained policy does end early (Cartpole,
#              walking); for Ant and Humanoid even a random policy runs to the time limit, so no success figure is shown;
#              "term:<name>": the task's own success termination ended the episode (Franka reach: term:success)
REEL_FRACTIONS = (0.0, 0.1, 0.5, 1.0)
MEDIA_MAX_S = 40 * 60                     # added to a train stage's time limit for the reel, reference and evaluation
ISAAC_EULA = {"class": "nvidia-omniverse", "url": "https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html",
              "requires_accept": True,
              "summary": "The training image contains NVIDIA Isaac Sim, used under the NVIDIA Omniverse License Agreement "
                         "(Isaac Lab itself is BSD-3-Clause). The policy you train is yours."}

# the SO-101 lift's grasp-stage reward weights (design §5.11; robots_sim_rl_envs/so101_lift: 0 = off): a sweep over
# them is the reward-design study of the RL expert that grasps
SO101_LIFT_REWARD_OVERRIDES = {f"env.rewards.{t}.weight": (0.0, 50.0) for t in (
    "reaching_object", "lifting_object", "object_goal_tracking", "object_goal_tracking_fine_grained", "pinch_reach",
    "grasp", "open_approach", "lift_held")} | {
    "env.rewards.dropped.weight": (-100.0, 0.0),
    # the reset curriculum: the share of episodes that start with the open gripper over the cube (design §5.11)
    "env.events.reset_object_position.params.prob": (0.0, 1.0)}


RL_RECIPES: dict[str, dict[str, Any]] = {
    "isaaclab_spot_flat": {
        "kind": "rl",
        "display_name": "Spot locomotion (Isaac Lab, flat terrain, PPO)",
        "description": "Retrain the Boston Dynamics Spot velocity-tracking locomotion policy the quadruped robot runs, "
                       "with rsl_rl PPO on PhysX. The result is a bundle the simulator loads in place of NVIDIA's.",
        "policy_type": "isaaclab_locomotion",
        "task": "IsaacContrib-Velocity-Flat-Spot", "rl_library": "rsl_rl", "presets": "physics=isaacsim_physx",
        "robot": "quadruped",
        "defaults": {"iterations": 4000, "num_envs": 4096, "seed": 42},
        "smoke": {"iterations": 30, "num_envs": 256},
        # measured on g7e.2xlarge, 4096 envs: 1.03-1.34 s/iteration (design §5.11a); other GPUs unmeasured
        "iter_s": {"RTX PRO 6000": 1.2},
        "min_gpu_memory_gb": 24, "licence": ISAAC_EULA,
        "steps_per_env": 24,
        "video": {"length": 400, "train_clips": 0}, "reel": list(REEL_FRACTIONS), "reference": "pretrained",
        "eval": {"episodes": 64, "success": "timeout"},
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge", "ml.g7e.12xlarge", "ml.g6.12xlarge"],
    },
    "isaaclab_so101_lift": {
        "kind": "rl",
        "display_name": "SO-101 cube lift expert (Isaac Lab, PPO) + demonstrations",
        "description": "Trains a state-based expert that lifts a cube to a commanded point, with the robots-sim arm "
                       "drive and 30 Hz control, then rolls it out with the robot's two cameras into a LeRobot v3 "
                       "dataset that a SmolVLA recipe can train on (design §5.11).",
        "note": "Known limitation (design §5.11): this expert lifts by striking the table so the cube jumps into the "
                "closed gripper, which Isaac Lab's physics allows within one control step. A VLA trained on its "
                "demonstrations does not lift in robots-sim.",
        "policy_type": "isaaclab_expert",
        "task": "RobotsSim-Lift-Cube-SO101", "rl_library": "rsl_rl", "presets": "", "robot": "so101",
        # the robots-sim scene and task the Isaac Lab task reads (design §5.11): downloaded with the robot package
        "packages": ["scenes/so101_table_lift", "tasks/lift_cube"],
        "defaults": {"iterations": 1500, "num_envs": 4096, "seed": 42},
        "smoke": {"iterations": 30, "num_envs": 256},
        "record": {"episodes": 60, "smoke_episodes": 2, "instruction": "Lift the red cube", "envs": 8,
                   "only_success": True,      # every demonstration ends with the cube held (the expert succeeds ~56 %)
                   # ... between the jaws: the gripper (closed at 0) stays open by the cube while it is up; a lift on
                   # shut jaws succeeded in Isaac Lab and failed every replay in robots-sim
                   "min_grip_rad": 0.05, "gripper_joint": "gripper"},
        # measured on g7e.4xlarge, 4096 envs, the package robot (self-collisions, 4/4 solver iterations): 1.3 s/iteration
        # (Isaac Lab's own SO-101 asset: 0.64 s; matching the simulator's robot costs a factor 2)
        "iter_s": {"RTX PRO 6000": 1.3},
        # host memory: 4096 environments of the package robot (self-collisions) ran out of RAM on a 64 GiB ml.g7e.2xlarge
        # ("ClientError: Please use an instance type with more memory") and fit a 128 GiB g7e.4xlarge
        "min_gpu_memory_gb": 24, "licence": ISAAC_EULA,
        "steps_per_env": 24,
        "video": {"length": 360, "train_clips": 3}, "reel": list(REEL_FRACTIONS), "reference": None,
        "eval": {"episodes": 64, "success": "lift"},
        "instance_types": ["ml.g7e.4xlarge", "ml.g7e.8xlarge"],
        "overrides": SO101_LIFT_REWARD_OVERRIDES,
        # the arm's action mode (env_cfg ARM_ACTION): absolute targets, relative steps clipped per step, or absolute
        # targets whose drive target is rate-limited per physics step
        "arm_actions": ["absolute", "relative", "limited"],
    },
    # A scripted expert (design §5.11): the same Isaac Lab task, scene, task package and recorder, but the actions come
    # from a top-down grasp computed from privileged state (images/rl/trainer/scripted_lift.py), speed-limited so another
    # simulator can follow them. No training stage: the job records the demonstrations and registers the dataset.
    "isaaclab_so101_lift_scripted": {
        "kind": "rl", "scripted": "lift", "demo": "D4",
        "display_name": "SO-101 cube lift demonstrations (Isaac Lab, scripted grasp)",
        "description": "Records demonstrations of a top-down grasp and lift of the cube with the robot's two cameras into a "
                       "LeRobot v3 dataset: open, move above the cube, descend, close, lift. The joint targets come from "
                       "inverse kinematics on the robot package's USD and move at most 1.8 rad/s, so the demonstrations "
                       "replay in robots-sim. No policy is trained.",
        "policy_type": "scripted_expert",
        "task": "RobotsSim-Lift-Cube-SO101", "rl_library": "rsl_rl", "presets": "", "robot": "so101",
        "packages": ["scenes/so101_table_lift", "tasks/lift_cube"],
        "defaults": {"iterations": 2, "num_envs": 16, "seed": 42},
        "smoke": {"iterations": 1, "num_envs": 16},
        "record": {"episodes": 60, "smoke_episodes": 2, "instruction": "Lift the red cube", "envs": 16,
                   "only_success": True},
        "iter_s": {"RTX PRO 6000": 1.0, "A10G": 1.0},
        "min_gpu_memory_gb": 16, "licence": ISAAC_EULA, "steps_per_env": 24,
        "video": {}, "reel": [], "reference": None, "eval": {},
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge"],
    },
    "isaaclab_cartpole": {
        "kind": "rl",
        "display_name": "Cartpole learns to balance (Isaac Lab, PPO)",
        "description": "The smallest Isaac Lab task: a cart learns to keep a pole upright (about 10 minutes on a g7e, "
                       "most of it start-up). Also the RL pipeline's test; it produces no model for a robot.",
        "policy_type": "isaaclab_cartpole", "demo": "D1",
        "task": "Isaac-Cartpole", "rl_library": "rsl_rl", "presets": "physics=isaacsim_physx", "robot": None,
        "defaults": {"iterations": 150, "num_envs": 4096, "seed": 42},     # Isaac Lab's own max_iterations
        "smoke": {"iterations": 5, "num_envs": 256},
        "iter_s": {"RTX PRO 6000": 0.2},
        "min_gpu_memory_gb": 16, "licence": ISAAC_EULA,
        "steps_per_env": 16,
        "video": {"length": 300, "train_clips": 3}, "reel": list(REEL_FRACTIONS), "reference": "pretrained",
        "eval": {"episodes": 64, "success": "timeout"},
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge", "ml.g7e.12xlarge", "ml.g6.12xlarge"],
    },
}

# D2 "Teach it to walk, then send it to work" (design §5.11): velocity-tracking locomotion for the robots whose package
# runs a bundled policy in the simulator, so the trained policy can be picked by model id in a run. Isaac Lab's own tasks
# and agent settings; the robot is the package's (robot_package_s3 + the library-asset check).
RL_RECIPES.update({
    "isaaclab_go2_flat": {
        "kind": "rl", "demo": "D2", "rl_library": "rsl_rl", "presets": "physics=isaacsim_physx", "robot": "go2",
        "display_name": "Go2 walks (Isaac Lab, flat terrain, PPO)",
        "description": "Train the Unitree Go2 velocity-tracking locomotion policy from scratch. The result is a policy the "
                       "go2 robot's simulated firmware can run in place of NVIDIA's, driven by Nav2 through /cmd_vel.",
        "policy_type": "isaaclab_locomotion", "task": "Isaac-Velocity-Flat-UnitreeGo2",
        "defaults": {"iterations": 1000, "num_envs": 4096, "seed": 42}, "smoke": {"iterations": 30, "num_envs": 256},
        "steps_per_env": 24, "iter_s": {}, "min_gpu_memory_gb": 24, "licence": ISAAC_EULA,
        "video": {"length": 400, "train_clips": 0}, "reel": list(REEL_FRACTIONS), "reference": "pretrained",
        "eval": {"episodes": 64, "success": "timeout"},
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge"]},
    "isaaclab_h1_flat": {
        "kind": "rl", "demo": "D2", "rl_library": "rsl_rl", "presets": "physics=isaacsim_physx", "robot": "h1",
        "display_name": "H1 humanoid walks (Isaac Lab, flat terrain, PPO)",
        "description": "Train the Unitree H1 humanoid velocity-tracking locomotion policy from scratch, for the h1 robot's "
                       "simulated firmware.",
        "policy_type": "isaaclab_locomotion", "task": "Isaac-Velocity-Flat-H1",
        "defaults": {"iterations": 1500, "num_envs": 4096, "seed": 42}, "smoke": {"iterations": 30, "num_envs": 256},
        "steps_per_env": 24, "iter_s": {}, "min_gpu_memory_gb": 24, "licence": ISAAC_EULA,
        "video": {"length": 400, "train_clips": 0}, "reel": list(REEL_FRACTIONS), "reference": "pretrained",
        "eval": {"episodes": 64, "success": "timeout"},
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge"]},
    # rough terrain in robots-sim. The policy observes Isaac Lab's height scan, which robots-sim's simulator adds
    # to Isaac Sim's policy runner (robots_sim_contracts.height_scan_runner); the parity gate also walks it across
    # the terrain scene, so the model is registered for the go2 firmware only if it crosses
    "isaaclab_go2_rough": {
        "kind": "rl", "demo": "D2", "rl_library": "rsl_rl", "presets": "physics=isaacsim_physx", "robot": "go2",
        "display_name": "Go2 walks on rough terrain (Isaac Lab, PPO, height scan)",
        "description": "Train the Unitree Go2 velocity-tracking policy on Isaac Lab's rough terrains (steps, blocks, rough "
                       "ground, slopes) with a terrain curriculum. The policy sees a 1.6 x 1.0 m height scan around the "
                       "robot; the go2 firmware runs it with robots-sim's height scan, on any scene.",
        "policy_type": "isaaclab_locomotion", "task": "Isaac-Velocity-Rough-UnitreeGo2",
        "defaults": {"iterations": 1500, "num_envs": 4096, "seed": 42}, "smoke": {"iterations": 30, "num_envs": 256},
        "steps_per_env": 24, "iter_s": {}, "min_gpu_memory_gb": 24, "licence": ISAAC_EULA,
        "video": {"length": 400, "train_clips": 0}, "reel": list(REEL_FRACTIONS), "reference": "pretrained",
        "eval": {"episodes": 64, "success": "timeout"},
        "packages": ["scenes/rough_terrain_course"], "parity_scene": "rough_terrain_course",
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge"]},
})

# D3 "Scale on AWS" (design §5.11): a task that is slow on one GPU, to show wall time and cost against GPUs. Multi-GPU
# jobs run Isaac Lab's train_multigpu with ``numEnvs`` environments on each GPU.
RL_RECIPES.update({
    "isaaclab_shadow_reorient": {
        "kind": "rl", "demo": "D3", "rl_library": "rsl_rl", "presets": "physics=isaacsim_physx", "robot": None,
        "display_name": "Shadow hand reorients a cube (Isaac Lab, PPO)",
        "description": "A 24-joint Shadow hand learns to turn a cube to a target orientation: a classic large RL "
                       "task (8192 environments), for the scaling demo on 1, 2 or 4 GPUs.",
        "policy_type": "isaaclab_demo", "task": "Isaac-Reorient-Cube-Shadow",
        "defaults": {"iterations": 3000, "num_envs": 8192, "seed": 42}, "smoke": {"iterations": 5, "num_envs": 256},
        "steps_per_env": 16, "iter_s": {}, "min_gpu_memory_gb": 24, "licence": ISAAC_EULA,
        "video": {"length": 300, "train_clips": 0}, "reel": list(REEL_FRACTIONS), "reference": "pretrained",
        "eval": {"episodes": 64, "success": None},
        # g6.4xlarge and g6.12xlarge: one L4 and four, the 4-GPU point without the g7e.24xlarge quota
        "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g7e.12xlarge", "ml.g6.4xlarge", "ml.g6.12xlarge",
                           "ml.g5.4xlarge", "ml.g5.12xlarge"]},
})

# D1 "Watch it learn" (design §5.11): Isaac Lab's classic educational tasks, trained with their own agent settings
# (iterations, steps per environment from the task's rsl_rl config) and compared with Isaac Lab's pretrained checkpoint.
# No robots-sim robot: the result is the reel, the curve and the evaluation, not a model a run loads.
# PhysX (as everything robots-sim runs): with Newton, Isaac Lab's Kit video capture lags the physics (the first Cartpole
# reel showed shadows that did not match the poles; Isaac Lab warns that frames need cubric under Newton)
_D1_COMMON = {"kind": "rl", "demo": "D1", "rl_library": "rsl_rl", "presets": "physics=isaacsim_physx", "robot": None, "min_gpu_memory_gb": 16,
              "licence": ISAAC_EULA, "reel": list(REEL_FRACTIONS), "reference": "pretrained",
              "instance_types": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge", "ml.g7e.12xlarge", "ml.g6.12xlarge"]}
RL_RECIPES.update({
    "isaaclab_ant": {**_D1_COMMON,
        "display_name": "Ant learns to run (Isaac Lab, PPO)",
        "description": "The four-legged Ant learns to run forward from scratch: the classic first locomotion demo.",
        "policy_type": "isaaclab_demo", "task": "Isaac-Ant",
        "defaults": {"iterations": 1000, "num_envs": 4096, "seed": 42}, "smoke": {"iterations": 5, "num_envs": 256},
        "steps_per_env": 32, "iter_s": {}, "video": {"length": 300, "train_clips": 3},
        "eval": {"episodes": 64, "success": None}},
    "isaaclab_humanoid": {**_D1_COMMON,
        "display_name": "Humanoid learns to run (Isaac Lab, PPO)",
        "description": "A simulated humanoid learns to stay up and run forward from scratch.",
        "policy_type": "isaaclab_demo", "task": "Isaac-Humanoid",
        "defaults": {"iterations": 1000, "num_envs": 4096, "seed": 42}, "smoke": {"iterations": 5, "num_envs": 256},
        "steps_per_env": 32, "iter_s": {}, "video": {"length": 300, "train_clips": 3},
        "eval": {"episodes": 64, "success": None}},
    "isaaclab_franka_reach": {**_D1_COMMON,
        "display_name": "Franka arm learns to reach (Isaac Lab, PPO)",
        "description": "A Franka Panda arm learns to bring its hand to random target poses: the classic manipulation "
                       "starter task.",
        "policy_type": "isaaclab_demo", "task": "Isaac-Reach-Franka",
        "defaults": {"iterations": 1000, "num_envs": 4096, "seed": 42}, "smoke": {"iterations": 5, "num_envs": 256},
        "steps_per_env": 24, "iter_s": {}, "video": {"length": 300, "train_clips": 3},
        "eval": {"episodes": 64, "success": "term:success"}},
    "isaaclab_cartpole_camera": {**_D1_COMMON,
        "display_name": "Cartpole from pixels (Isaac Lab, PPO)",
        "description": "Balancing the pole from camera images only: the same task as Cartpole, learnt from what a "
                       "camera sees (rendered for every environment).",
        "policy_type": "isaaclab_demo", "task": "Isaac-Cartpole-Camera",
        "defaults": {"iterations": 200, "num_envs": 1024, "seed": 42}, "smoke": {"iterations": 3, "num_envs": 64},
        "steps_per_env": 64, "iter_s": {}, "video": {"length": 300, "train_clips": 0}, "min_gpu_memory_gb": 24,
        "eval": {"episodes": 64, "success": "timeout"}},
    # rough terrain, Isaac Lab only (videos). The policy observes a height scan of the ground around the robot,
    # which Isaac Sim 6.2's policy runner (the robots-sim firmware) does not provide, so it is not offered to robots.
    "isaaclab_anymal_rough": {**_D1_COMMON, "demo": "D2",
        "display_name": "ANYmal-D learns to walk on rough terrain (Isaac Lab, PPO)",
        "description": "A quadruped learns to walk over slopes, stairs and rubble with a terrain curriculum: the "
                       "\"learning to walk in minutes\" task.",
        "note": "Isaac Lab only: the policy reads a height scan of the terrain, which the robots-sim simulator's policy "
                "runner (Isaac Sim 6.2) does not provide, so this policy cannot be run in a robots-sim scene.",
        "policy_type": "isaaclab_demo", "task": "Isaac-Velocity-Rough-AnymalD",
        "defaults": {"iterations": 1500, "num_envs": 4096, "seed": 42}, "smoke": {"iterations": 5, "num_envs": 256},
        "steps_per_env": 24, "iter_s": {}, "video": {"length": 400, "train_clips": 3}, "min_gpu_memory_gb": 24,
        "eval": {"episodes": 64, "success": None}},
})


# Fauna Robotics Sprout recipes (trainer: fauna_lab; see fauna_recipes.py)
from .fauna_recipes import FAUNA_RECIPES, fauna_overrides  # noqa: E402
from . import trainers  # noqa: E402

RL_RECIPES.update(FAUNA_RECIPES)


def is_rl(recipe: str) -> bool:
    return recipe in RL_RECIPES


def rl_max_runtime_seconds(iterations: int, iter_s: float, *, multiplier: float = 2.0) -> int:
    """20 min of start-up (image pull, shader compile), export and upload + iterations x seconds per iteration x 2."""
    if iter_s <= 0:
        raise ValueError("iter_s must be > 0")
    return int(20 * 60 + iterations * iter_s * multiplier)


def rl_estimate_hours(recipe: str, instance: str, iterations: int) -> float | None:
    s = RL_RECIPES[recipe]["iter_s"].get(INSTANCES.get(instance, ("?",))[0])
    return None if not s else round((iterations * s + 20 * 60) / 3600, 2)


def rl_smoke_gate(summary: dict[str, Any]) -> tuple[bool, list[str], float | None]:
    """(passed, reasons, seconds per iteration) from an RL job's SUMMARY.json. A few iterations cannot learn anything,
    so the gate asks only that the pipeline works end to end: it trained, the reward is a number, and the exported
    bundle loads and gives a finite action of the width its IO descriptor declares."""
    reasons: list[str] = []
    if summary.get("error"):
        reasons.append(str(summary["error"]))
    if summary.get("train_rc") not in (0,) and not summary.get("imported"):
        reasons.append(f"the trainer exited {summary.get('train_rc')}")
    tr = summary.get("train") or {}
    if not summary.get("imported"):                 # an imported checkpoint (Fauna's example policy) trains nothing
        if not tr.get("iterations_logged"):
            reasons.append("no training iteration was logged")
        last = tr.get("last_reward")
        if last is None or not math.isfinite(float(last)):
            reasons.append(f"the mean reward is {last}")
    if not summary.get("exported"):
        reasons.append("the policy was not exported (no exported/policy.pt)")
    chk = summary.get("bundle_check") or {}
    if summary.get("exported") and not chk.get("ok"):
        reasons.append(f"the exported bundle does not load: {chk.get('error') or 'not checked'}")
    ds = summary.get("dataset")
    if ds is not None and not ds.get("ok"):
        reasons.append(f"the expert's demonstrations were not recorded: {ds.get('error') or 'no episode'}")
    # the robot check (design §5.11): the task must spawn the robot package's robot, cameras on links it has
    rob = (summary.get("evaluation") or {}).get("robot") or {}
    if rob.get("missing_camera_parents"):
        reasons.append(f"the robot the task spawns has no link {rob['missing_camera_parents']} that the robot package "
                       "mounts cameras on")
    if rob.get("matches_package") is False:
        reasons.append(f"the task spawns {rob.get('usd')!r}, not the robot package's robot "
                       f"({rob.get('library_asset') or 'its own USD'})")
    it = tr.get("median_iteration_s")
    return not reasons, reasons, float(it) if it else None


def rl_result(summary: dict[str, Any]) -> dict[str, Any] | None:
    """What a finished RL job reports: the reward at the first and the last iteration, and the speed."""
    tr = summary.get("train") or {}
    if not tr:
        return None
    return {"iterations": (tr.get("last_iteration") or [None, None])[1],
            "iterationsDone": (tr.get("last_iteration") or [None, None])[0], "firstReward": tr.get("first_reward"),
            "lastReward": tr.get("last_reward"), "iterationS": tr.get("median_iteration_s"),
            "trainSeconds": summary.get("train_wall_s")}


def reel_targets(total: int, fractions: list[float] | tuple[float, ...] = REEL_FRACTIONS) -> list[int]:
    """The iterations a progression reel shows: ``fractions`` of a ``total``-iteration run (0 = the untrained policy)."""
    last = max(0, int(total) - 1)
    return sorted({min(last, max(0, round(f * last))) for f in fractions})


def reel_keep(saved: list[int], targets: list[int], newest: int = 2) -> set[int]:
    """The checkpoints (iterations) to keep while training so the reel can pick the closest to each target later
    (design §5.11): per target the largest saved iteration at or below it and the smallest at or above it (both stay
    fixed once later checkpoints exist), plus the ``newest`` ones (the final policy, and a spare)."""
    s = sorted(set(saved))
    keep = set(s[-newest:]) if newest else set()
    for t in targets:
        below = [i for i in s if i <= t]
        above = [i for i in s if i >= t]
        if below:
            keep.add(below[-1])
        if above:
            keep.add(above[0])
    return keep


def reel_pick(saved: list[int], targets: list[int]) -> list[int]:
    """The saved iteration closest to each target, in order, without repeats (ties: the later one)."""
    out: list[int] = []
    for t in targets:
        if not saved:
            break
        best = min(saved, key=lambda i: (abs(i - t), -i))
        if best not in out:
            out.append(best)
    return out


def rl_media(summary: dict[str, Any]) -> dict[str, Any] | None:
    """What a finished RL job shows an audience (design §5.11): the reel, the clips, Isaac Lab's pretrained
    reference and the evaluation episodes of ours and the reference, from SUMMARY.json."""
    m = summary.get("media") or {}
    ev = summary.get("evaluation") or {}
    if not m and not ev:
        return None
    return {"videos": m.get("videos") or {}, "reel": m.get("reel") or [], "errors": m.get("errors") or [],
            "reference": m.get("reference"), "evaluation": ev}


def rl_model_doc(training: dict[str, Any], summary: dict[str, Any] | None, bundle: dict[str, Any] | None) -> dict[str, Any]:
    """The ``model.yaml`` of a trained RL policy (§5.9): a locomotion policy bundle for ``robots``. It is not run by a
    control stack but by the simulator's robot adapter (``sim.policy.bundle``), so it has an interface block that
    says what command it tracks, not cameras."""
    r = RL_RECIPES[training["recipe"]]
    fauna = trainers.bundle_format(r) == "fauna_deploy"        # a deploy bundle of fauna-lab, not a policy.pt bundle
    res = rl_result(summary or {}) or {}
    return {
        "name": training["modelName"], "display_name": training.get("displayName") or training["modelName"],
        "description": ((f"{r['display_name']}: exported from the checkpoint Fauna Robotics ships with fauna-lab "
                         f"({r['imported_iterations']} iterations; job {training['trainingId']}).") if r.get("import_checkpoint") else
                        f"{r['display_name']}: {_iterations_text(training, res)}, {training['numEnvs']} environments, "
                        f"seed {training['seed']} (training job {training['trainingId']})."),
        "policy_type": r["policy_type"], "robots": [r["robot"]] if r["robot"] else [], "tasks": [],
        "source": {"training": training["trainingId"], "recipe": training["recipe"], "task": r["task"],
                   "rl_library": r["rl_library"], "presets": r["presets"], "revision": None, "url": None, "hub": None},
        "licence": ("trained with fauna-lab (Apache-2.0) for the Sprout robot (CC BY 4.0, Fauna Robotics) in NVIDIA Isaac Sim "
                    "under the NVIDIA Omniverse licence" if fauna else
                    "bsd-3-clause (policy); trained with NVIDIA Isaac Sim under the NVIDIA Omniverse licence"),
        "weights": ".", "bundle": {"files": list(FAUNA_BUNDLE_FILES if fauna else RL_BUNDLE_FILES),
                                   "sha256": (bundle or {}).get("files") or {}, "source_run": (bundle or {}).get("source_run")},
        "interface": ({"kind": "fauna_bundle", "command": "planar velocity [vx, vy, wz]", "control_hz": 50} if fauna else
                      {"kind": "isaaclab_policy", "command": "planar velocity [vx, vy, wz]"}),
        "inference": {"engine": "physx"},
        "training": {"framework": "fauna-lab (Isaac Lab 3.0.0)" if fauna else "isaaclab 3.0.0", "recipe": training["recipe"], "iterations": training["iterations"],
                     "num_envs": training["numEnvs"], "seed": training["seed"], "instance_type": training.get("instanceType")},
        "reported": {"result": _reported(res, (summary or {}).get("evaluation") or {}),
                     "setting": "training reward and evaluation episodes in Isaac Lab (not a robots-sim episode verdict)",
                     "source": f"robots-sim training job {training['trainingId']}"},
    }


def _iterations_text(training: dict[str, Any], res: dict[str, Any]) -> str:
    """``700 iterations``, or ``612 of 700 iterations (cut at the wall-clock limit)`` when the platform cut the training."""
    want, done = training["iterations"], res.get("iterationsDone")
    if training.get("trainWallMin") and done is not None and done < want:
        return f"{done} of {want} iterations (cut at the {training['trainWallMin']} min wall-clock limit)"
    return f"{want} iterations"


def _reported(res: dict[str, Any], ev: dict[str, Any]) -> str:
    ours, ref = ev.get("ours") or {}, ev.get("reference") or {}
    if ours.get("mean_return") is not None:
        text = (f"evaluation: mean return {ours['mean_return']:.1f} ± {ours.get('ci95') or 0:.1f} over "
                f"{ours.get('episodes')} episodes (seed {ev.get('seed')})")
        if ours.get("success_rate") is not None:
            text += f", success {ours['success_rate']:.0%}"
        if ref.get("mean_return") is not None:
            text += f"; Isaac Lab pretrained: {ref['mean_return']:.1f}"
        return text
    if res:
        return f"mean reward {res.get('firstReward')} -> {res.get('lastReward')} over {res.get('iterations')} iterations"
    return "not reported"


def expert_dataset_item(training: dict[str, Any], summary: dict[str, Any], dataset_id: str, prefix: str) -> dict[str, Any]:
    """The dataset item (§5.8) of an RL expert's recorded demonstrations: a finished dataset any fine-tuning recipe can
    train on, like an exported or an imported one."""
    d = summary.get("dataset") or {}
    instr = RL_RECIPES[training["recipe"]].get("record", {}).get("instruction")
    return {"datasetId": dataset_id, "name": f"{training['modelName']}_demos", "status": "succeeded",
            "origin": "isaaclab_expert", "robot": training["robot"], "compatibleRobots": [training["robot"]],
            "robotFit": {}, "runs": [], "scenes": [], "controllers": [], "tasks": [instr] if instr else [], "fps": d.get("fps"),
            "source": {"training": training["trainingId"], "recipe": training["recipe"], "model": training["modelName"]},
            "datasetPrefix": prefix, "prefix": prefix.rsplit("dataset/", 1)[0],
            "summary": {"episodes": d.get("episodes"), "frames": d.get("frames"), "successes": d.get("successes"),
                        "tasks": 1 if instr else 0, "taskNames": [instr] if instr else [], "fps": d.get("fps"),
                        "cameras": d.get("cameras") or [], "state": d.get("state") or [], "action": d.get("action") or [],
                        "robotType": d.get("robotType"), "bytes": d.get("bytes")}}


# Hyperparameters a sweep (or a single RL training job) may set: Isaac Lab Hydra overrides of the agent config. Anything
# else is refused, so a request can never pass arbitrary arguments to the training script.
RL_OVERRIDES = {"agent.algorithm.learning_rate": (1e-6, 1e-2), "agent.algorithm.entropy_coef": (0.0, 0.1),
                "agent.algorithm.gamma": (0.9, 0.9999), "agent.algorithm.lam": (0.8, 1.0),
                "agent.algorithm.clip_param": (0.05, 0.5), "agent.num_steps_per_env": (8, 128)}
MAX_SWEEP = 12


def rl_overrides(values: dict[str, Any] | None, recipe: str | None = None) -> list[str]:
    """Validated Hydra overrides ``key=value`` (sorted), or ValueError naming what is wrong. A recipe may allow more
    (``RL_RECIPES[recipe]["overrides"]``: its task's own settings)."""
    if recipe in RL_RECIPES and trainers.override_style(RL_RECIPES[recipe]) == "paths":
        return fauna_overrides(values, recipe)          # env./agent. config paths (the fauna-lab trainer)
    allowed = {**RL_OVERRIDES, **((RL_RECIPES.get(recipe) or {}).get("overrides") or {})}
    out = []
    for k, v in sorted((values or {}).items()):
        if k not in allowed:
            raise ValueError(f"{k!r} cannot be set; allowed: {sorted(allowed)}")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{k} must be a number")
        lo, hi = allowed[k]
        if not lo <= float(v) <= hi:
            raise ValueError(f"{k} must be in [{lo}, {hi}]")
        out.append(f"{k}={int(v) if k.endswith('steps_per_env') else float(v)}")
    return out


def gpus(instance: str) -> int:
    return int(INSTANCES.get(instance, ("?", 0, 1))[2])
