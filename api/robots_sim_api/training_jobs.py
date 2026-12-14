"""The SageMaker job of a training stage (trainings.py): hyperparameters, the job request, time limits, and the instance
types a stage may use.
"""
from __future__ import annotations

import calendar
import json
import os
import time
from typing import Any

from robots_sim_contracts import solution_user_agent, trainers
from robots_sim_contracts.training_metrics import METRIC_DEFINITIONS, RL_METRIC_DEFINITIONS
from robots_sim_contracts.training import (HUB_STAGE_INSTANCE, INSTANCES, KEEP_CHECKPOINTS, MEDIA_MAX_S, RECIPES,
                                           RL_RECIPES, capacity_error, fallback_types, is_rl, rl_estimate_hours,
                                           rl_max_runtime_seconds, SMOKE_STEPS, TRAINING_ITEM, checkpoint_prefix,
                                           estimate_hours, hub_s3_prefix, job_name, kept_checkpoints,
                                           max_runtime_seconds, slot, training_s3_prefix)

from . import component_training as ct
from .runs import RunStore
from .training_requests import _instance_types
from .training_store import DATASET_PREFIX_S3, TrainingBackend


SMOKE_MAX_S = 60 * 60


STAGE_MAX_S = 2 * 3600


def _rl_hps(t: dict[str, Any], *, smoke: bool, publish_s3: str, bucket: str = "") -> dict[str, str]:
    r = RL_RECIPES[t["recipe"]]
    rec = r.get("record") or {}
    extra: dict[str, Any] = {}
    if rec and r.get("robot"):
        # the expert's demonstrations, with the robot package's cameras (smoke: a 2-episode check, kept in the job)
        n_rec = rec["smoke_episodes"] if smoke else int(t.get("recordEpisodes") or rec["episodes"])
        extra = {"record_episodes": n_rec, "record_envs": rec.get("envs", 8),
                 "record_timeout_s": 900 if smoke else max(5400, 60 * n_rec), "record_only_success": str(bool(rec.get("only_success")) and not smoke).lower(),   # a 30-iteration smoke
                 # policy never lifts: the smoke checks that recording works, not that the expert succeeds
                 "instruction": rec.get("instruction", ""),
                 **({"record_min_grip_rad": rec["min_grip_rad"], "gripper_joint": rec.get("gripper_joint", "gripper")}
                    if rec.get("min_grip_rad") and not smoke else {}),
                 "robot_yaml_s3": f"s3://{bucket}/packages/robots/{r['robot']}/robot.yaml"}
        if not smoke and t.get("expertDatasetId"):
            extra["dataset_s3"] = f"s3://{bucket}/{DATASET_PREFIX_S3}{t['expertDatasetId']}/dataset/"
    if r.get("scripted"):
        extra["scripted"] = r["scripted"]   # rl_job.py records with the scripted expert, no training
    hp = {**extra,"recipe": t["recipe"], "task": r["task"], "rl_library": r["rl_library"], "presets": r["presets"],
          "max_iterations": r["smoke"]["iterations"] if smoke else t["iterations"],
          "num_envs": r["smoke"]["num_envs"] if smoke else t["numEnvs"], "seed": t["seed"], "export": "true",
          "keep_checkpoints": KEEP_CHECKPOINTS, "publish_s3": publish_s3,
          "overrides": " ".join(t.get("overrides") or []), "num_gpus": 1 if smoke else (t.get("numGpus") or 1),
          "stage": "smoke" if smoke else "train"}
    by_trainer = _TRAINER_HPS.get(trainers.trainer(r))
    if by_trainer is not None:                      # a trainer with its own job (robots_sim_contracts.trainers)
        return by_trainer(hp, r, t, smoke=smoke, publish_s3=publish_s3, bucket=bucket)
    if t.get("armAction"):
        hp["arm_action"] = t["armAction"]
    if t.get("randomisation"):
        hp["randomisation"] = f"{float(t['randomisation']):g}"
        # the robots-sim task whose spec the recorder applies to lights and cameras (the env config turns the object)
        tasks = [p.split("/", 1)[1] for p in r.get("packages") or [] if p.startswith("tasks/")]
        if tasks:
            hp["randomisation_task"] = tasks[0]
    # checkpoints to S3 while training; on Spot the restarted job resumes from its own, and an extension from the
    # finished job's (design §5.11)
    own_logs = publish_s3.rstrip("/").rsplit("/", 1)[0] + "/logs/"
    if not smoke:
        hp["sync_every_s"] = 300
        if t.get("resumeFrom"):
            hp["resume_s3"] = f"s3://{bucket}/{checkpoint_prefix(t['resumeFrom']['trainingId'], 'train')}{t['recipe']}/logs/"
        elif t.get("spot"):
            hp["resume_s3"] = own_logs
    # a locomotion policy for a robot's firmware passes the parity gate before it is registered (design §5.11)
    hp["parity"] = "true" if r.get("policy_type") == "isaaclab_locomotion" and r.get("robot") else "false"
    # only a policy a robot's firmware runs needs its IO descriptor to be complete (demos and experts do not)
    hp["strict_bundle"] = "true" if r.get("robot") and not rec else "false"
    if r.get("robot"):
        # the robot package the task builds its robot from (design §5.11) and the robot check
        hp.update(robot=r["robot"], robot_package_s3=f"s3://{bucket}/packages/robots/{r['robot']}/")
        if r.get("packages"):
            hp["extra_packages_s3"] = " ".join(f"s3://{bucket}/packages/{p}/" for p in r["packages"])
        if r.get("parity_scene"):         # a rough-terrain policy's parity gate also crosses this scene's terrain
            hp["parity_scene"] = r["parity_scene"]
    video, ev = r.get("video") or {}, r.get("eval") or {}
    hp.update(media="true" if (video or r.get("reel") or ev) else "false",
              video_length=video.get("length", 300), train_clips=video.get("train_clips", 0),
              steps_per_env=r.get("steps_per_env", 24),
              reel=",".join(str(f) for f in r.get("reel") or [1.0]), reference=r.get("reference") or "",
              eval_episodes=ev.get("episodes", 0), eval_success=ev.get("success") or "")
    return {k: str(v) for k, v in hp.items()}



def _fauna_lab_hps(hp: dict[str, Any], r: dict[str, Any], t: dict[str, Any], *, smoke: bool, publish_s3: str,
                   bucket: str) -> dict[str, str]:
    """The job of a fauna-lab recipe (trainer ``fauna_lab``; images/rl/trainer/fauna_job.py), from the common part ``hp``."""
    # fauna-lab's own trainer and deploy bundle (images/rl/trainer/fauna_job.py): no Isaac Lab task, no robot package
    # download, no media or parity gate yet
    hp.update(trainer="fauna_lab", fauna_config=r["fauna_config"], parity="false", strict_bundle="false", media="false")
    if r.get("import_checkpoint"):
        hp["import_checkpoint"] = r["import_checkpoint"]
    if t.get("trainWallMin") and not smoke:
        hp["train_wall_s"] = int(t["trainWallMin"]) * 60
    if t.get("spot") and not smoke:             # checkpoints go to S3 while training; a restart resumes from its own
        hp.update(sync_every_s=300, resume_optional="true",
                  resume_s3=publish_s3.rstrip("/").rsplit("/", 1)[0] + "/logs/")
    if t.get("initFrom") and not smoke:         # a model's checkpoint, and this many more iterations
        i0 = t["initFrom"]
        if i0.get("checkpoint"):
            hp["init_checkpoint"] = i0["checkpoint"]
        else:
            hp["resume_s3"] = f"s3://{bucket}/{checkpoint_prefix(i0['trainingId'], 'train')}{i0['recipe']}/logs/"
        hp["resume_additional"] = "true"
    if t.get("resumeFrom") and not smoke:       # the finished job's newest checkpoint: fauna-lab's own resume
        hp["resume_s3"] = f"s3://{bucket}/{checkpoint_prefix(t['resumeFrom']['trainingId'], 'train')}{t['recipe']}/logs/"
    if t.get("component"):
        c = t["component"]
        hp.update(component_s3=f"s3://{bucket}/sources/{c['bundle']}/", component_register=c.get("register") or "",
                  component_train=c.get("train") or "",
                  component_params=json.dumps(c.get("params") or {}, separators=(",", ":")))
    # the velocity-tracking evaluation of the exported bundle (fauna_evaluate.py); the harness is fixed in the image
    hp.update(eval_episodes=8 if smoke else (r.get("eval") or {}).get("episodes", 0), eval_seed=4242, eval_terrain="flat")
    if not smoke and (t.get("video") or r.get("import_checkpoint")):
        hp["video"] = "true"                          # one clip of the policy walking (fauna-lab's own recorder)
    if not smoke:
        hp["eval_extra_terrains"] = "uneven"          # the same 64 episodes on fauna-lab's uneven training terrain
    if r.get("import_checkpoint"):
        hp["eval_newton"] = "true"        # the examples are scored in Newton too: a second opinion on the physics engine
    return {k: str(v) for k, v in hp.items() if k not in ("presets", "rl_library")}


# the trainers whose jobs take other hyperparameters than Isaac Lab's train.py (the default above)
_TRAINER_HPS = {trainers.FAUNA_LAB: _fauna_lab_hps}


def _rl_spec(backend: TrainingBackend, t: dict[str, Any], stage: str, *, max_runtime_s: int,
             region: str | None = None) -> dict[str, Any]:
    """The RL job's request. In a GPU ``region`` the job runs with that region's role and image replica; its data stays in
    the home bucket (hyperparameters name it, the trainer reads and writes it across regions; an RL job has no input
    channel, and SageMaker requires those to be in the job's region)."""
    cfg = backend.config()
    rcfg = backend.region_config(region) if region else cfg
    if region and not rcfg.get("roleArn"):
        raise RuntimeError(f"region {region} has no training config (infrastructure/scripts/add_region.py {region})")
    bucket = cfg["bucket"]
    image = backend.rl_image_uri(region) if region else backend.rl_image_uri()
    if not image:
        raise RuntimeError("the RL training image is not built yet (infrastructure/scripts/build_images.sh with IMAGES=rl)"
                           + (f"; or not yet replicated to {region}" if region else ""))
    tid = t["trainingId"]
    return {
        "TrainingJobName": job_name(tid, stage),
        "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File",
                                   "MetricDefinitions": RL_METRIC_DEFINITIONS},
        "RoleArn": rcfg["roleArn"], "HyperParameters": _rl_hps(
            t, smoke=stage == "smoke", publish_s3=f"s3://{bucket}/{checkpoint_prefix(tid, stage)}{t['recipe']}/published/",
            bucket=bucket),
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/{training_s3_prefix(tid)}{stage}/output/"},
        # no CheckpointConfig: the job uploads its bundle itself (images/rl/trainer/rl_job.py says why)
        "ResourceConfig": {"InstanceType": t["instanceType"], "InstanceCount": 1, "VolumeSizeInGB": int(rcfg.get("volumeGb") or 100)},
        "StoppingCondition": {"MaxRuntimeInSeconds": int(max_runtime_s)},
        # Isaac Sim loads robot USD and RTX configuration from NVIDIA's asset server at run time (wiki: isaac-asset-server
        # dependency), so unlike the fine-tuning jobs this one needs internet access.
        "EnableNetworkIsolation": False, "ProfilerConfig": {"DisableProfiler": True},
        "Environment": {"PYTHONUNBUFFERED": "1", **solution_user_agent.job_environment()},
        "Tags": [{"Key": "project", "Value": "robots-sim"}, {"Key": "robots-sim:trainingId", "Value": tid},
                 {"Key": "robots-sim:stage", "Value": stage}, {"Key": "robots-sim:kind", "Value": "rl"}],
    } | ({"EnableManagedSpotTraining": True,
          "StoppingCondition": {"MaxRuntimeInSeconds": int(max_runtime_s), "MaxWaitTimeInSeconds": int(max_runtime_s) * 2}}
         if t.get("spot") and stage == "train" else {})


def _hps(t: dict[str, Any], *, smoke: bool) -> dict[str, str]:
    hp = {"policy": t["recipe"], "steps": SMOKE_STEPS if smoke else t["steps"], "batch_size": t["batchSize"],
          "chunk": t["chunk"], "save_freq": SMOKE_STEPS if smoke else t["saveFreq"], "log_freq": 50 if smoke else 200,
          "seed": t.get("seed", 1000), "downscale": 0, "force_res": 1,               # train at the resolution the cameras are served at
          "eval_stride": 60 if smoke else 10, "accept_licence": 1 if t.get("acceptLicence") else 0,
          "dataset_fingerprint": t["datasetId"]}
    if t.get("overrides"):                # extra trainer flags from the request's method knobs (validated: sft_overrides)
        hp["overrides"] = " ".join(t["overrides"])
    if t.get("datasetEpisodes"):
        # train on the first N episodes, evaluate on the same held-out ones for every N (a data-size sweep)
        held = set(t.get("heldoutEpisodes") or [])
        train = [i for i in range(int(t["datasetEpisodes"]) + len(held)) if i not in held][: int(t["datasetEpisodes"])]
        hp.update(episodes=json.dumps(train), heldout=" ".join(str(i) for i in sorted(held)))
    if smoke:
        hp["smoke"] = 1
    else:
        # every kept checkpoint is evaluated on the held-out episodes: the error against the step shows overfitting
        hp.update(keep_checkpoints=KEEP_CHECKPOINTS, mirror_published=1,
                  eval_ckpts=" ".join(kept_checkpoints(int(t["steps"]), int(t["saveFreq"]))))
    return {k: str(v) for k, v in hp.items()}


def _spec(backend: TrainingBackend, t: dict[str, Any], stage: str, *, max_runtime_s: int, attempt: int = 1,
          region: str | None = None) -> dict[str, Any]:
    if t["recipe"] == ct.RECIPE:
        return ct.spec(backend, t, stage, max_runtime_s=max_runtime_s, attempt=attempt)
    if is_rl(t["recipe"]):
        spec = _rl_spec(backend, t, stage, max_runtime_s=max_runtime_s, region=region)
        spec["TrainingJobName"] = job_name(t["trainingId"], stage, attempt)
        return spec
    cfg = backend.config()
    bucket = cfg["bucket"]
    trainer = RECIPES[t["recipe"]].get("trainer", "lerobot")
    image = backend.simvla_image_uri() if trainer == "simvla" else backend.image_uri()
    if not image:
        raise RuntimeError(f"the {trainer} training image is not built yet (infrastructure/scripts/build_images.sh "
                           f"with IMAGES={'simvla' if trainer == 'simvla' else 'train'})")
    tid = t["trainingId"]
    ds_uri = f"s3://{bucket}/datasets/{t['datasetId']}/dataset/"
    channels = [{"ChannelName": "train", "InputMode": "File", "DataSource": {"S3DataSource": {
        "S3DataType": "S3Prefix", "S3Uri": ds_uri, "S3DataDistributionType": "FullyReplicated"}}}]
    hub_uri = f"s3://{bucket}/{hub_s3_prefix(t['recipe'])}"
    if stage == "stage":
        ckpt, instance, isolate = hub_uri, HUB_STAGE_INSTANCE, False
        hps = {"hub_artifacts": json.dumps(RECIPES[t["recipe"]]["hub_artifacts"])}
    else:
        ckpt, instance, isolate = f"s3://{bucket}/{checkpoint_prefix(tid, stage)}", t["instanceType"], True
        if RECIPES[t["recipe"]]["hub_artifacts"]:      # SageMaker refuses an input channel with no objects
            channels.append({"ChannelName": "hub", "InputMode": "File", "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix", "S3Uri": hub_uri, "S3DataDistributionType": "FullyReplicated"}}})
        if t.get("initFrom"):                          # the checkpoint to fine-tune instead of the recipe's base
            channels.append({"ChannelName": "init", "InputMode": "File", "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/{t['initFrom']['s3Prefix']}",
                "S3DataDistributionType": "FullyReplicated"}}})
        hps = _hps(t, smoke=stage == "smoke")
        hps["image_digest"] = image.split("@", 1)[1]
    spec: dict[str, Any] = {
        "TrainingJobName": job_name(tid, stage, attempt),
        "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File",
                                   # SageMaker scrapes the trainer's [metrics] lines into CloudWatch (console charts)
                                   **({"MetricDefinitions": METRIC_DEFINITIONS} if stage != "stage" else {})},
        "RoleArn": cfg["roleArn"], "HyperParameters": hps, "InputDataConfig": channels,
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/{training_s3_prefix(tid)}{stage}/output/"},
        "CheckpointConfig": {"S3Uri": ckpt, "LocalPath": "/opt/ml/checkpoints"},
        "ResourceConfig": {"InstanceType": instance, "InstanceCount": 1,
                           "VolumeSizeInGB": 50 if stage == "stage" else int(cfg.get("volumeGb") or 100)},
        "StoppingCondition": {"MaxRuntimeInSeconds": int(max_runtime_s)},
        "EnableNetworkIsolation": isolate, "ProfilerConfig": {"DisableProfiler": True},
        "Environment": {"PYTHONUNBUFFERED": "1", **solution_user_agent.job_environment()},
        "Tags": [{"Key": "project", "Value": "robots-sim"}, {"Key": "robots-sim:trainingId", "Value": tid},
                 {"Key": "robots-sim:stage", "Value": stage}],
    }
    if stage == "stage":
        spec["AlgorithmSpecification"]["ContainerEntrypoint"] = ["python3", "/opt/ml/code/hub_stage.py"]
    if stage != "stage" and t.get("spot"):
        spec["EnableManagedSpotTraining"] = True
        spec["StoppingCondition"]["MaxWaitTimeInSeconds"] = int(max_runtime_s) * 2
    return spec


def _staged(backend: TrainingBackend, recipe: str) -> bool:
    if not RECIPES[recipe]["hub_artifacts"]:
        return True          # trained from scratch (ACT, Diffusion Policy): nothing to stage
    m = backend.read_json(f"{hub_s3_prefix(recipe)}_STAGED.json")
    if not m or not m.get("materialized"):
        return False
    want = [(a["repo"], a["revision"]) for a in RECIPES[recipe]["hub_artifacts"]]
    have = [(a.get("repo"), a.get("resolved_sha")) for a in m.get("artifacts") or []]
    return want == have


def _time_limit(t: dict[str, Any], stage: str, extra: dict[str, Any]) -> int:
    """A stage's SageMaker time limit on the training's (current) instance type; fills ``extra`` with what it derived."""
    if stage == "stage":
        return STAGE_MAX_S
    if stage == "smoke":
        return SMOKE_MAX_S
    if t["recipe"] == ct.RECIPE:
        extra["trainMaxRuntimeS"] = ct.MAX_RUNTIME_S
        return ct.MAX_RUNTIME_S
    if is_rl(t["recipe"]):
        r = RL_RECIPES[t["recipe"]]
        iter_s = r["iter_s"].get(INSTANCES[t["instanceType"]][0]) \
            or (t.get("smokeResult") or {}).get("iterationS") \
            or 3 * min(r["iter_s"].values(), default=1.5)          # an unmeasured GPU: a longer limit
        cap = rl_max_runtime_seconds(int(t["iterations"]), float(iter_s))
        if r.get("import_checkpoint"):
            cap = 30 * 60                 # start-up, one export, the upload (the evaluation's 40 min are added below)
        if (r.get("record") or {}).get("episodes"):
            # rendering the expert's demonstrations with two cameras (up to 5x attempts)
            cap += max(90 * 60, 60 * int(t.get("recordEpisodes") or 0))
        if r.get("reel") or r.get("eval"):
            cap += MEDIA_MAX_S                # the progression reel, the reference and the evaluation episodes
        extra["trainMaxRuntimeS"] = cap
        extra["estimatedHours"] = rl_estimate_hours(t["recipe"], t["instanceType"], int(t["iterations"]))
        return cap
    rates = RECIPES[t["recipe"]]["step_rate"]
    # the smoke's measured rate, else the registry's for this GPU, else the slowest measured one (a longer limit)
    rate = (t.get("smokeResult") or {}).get("stepRate") or rates.get(INSTANCES[t["instanceType"]][0]) \
        or min(rates.values(), default=1.0)
    cap = max_runtime_seconds(int(t["steps"]), float(rate))
    extra["trainMaxRuntimeS"] = cap
    extra["estimatedHours"] = estimate_hours(t["recipe"], t["instanceType"], int(t["steps"]), float(rate))
    return cap


def _busy_types(store: RunStore, but: str | None = None) -> set[str]:
    """Slots (``slot()``: an instance type, and its region when not the home one) an active robots-sim training job holds
    (the account's quota is one per type and region)."""
    items = list(store.list_items(TRAINING_ITEM))
    busy = {slot(i["instanceType"], i.get("region")) for i in items
            if i.get("status") in ("queued", "running") and i.get("trainingId") != but and i.get("instanceType")}
    # a demo clip being rendered for a finished training holds an instance of its own
    return busy | {(i.get("demo") or {}).get("instanceType") for i in items
                   if (i.get("demo") or {}).get("status") == "running" and i.get("trainingId") != but} - {None}


def _chain(backend: TrainingBackend, t: dict[str, Any], regions: bool = False) -> list[str]:
    """The training's instance type, then the recipe's next types that run the same job (design §5.11). With ``regions``
    (an RL job's smoke and train stages), the same types in each GPU region follow the home ones, as ``slot()`` values:
    a type that is busy or out of capacity at home moves the job to another region."""
    r = RL_RECIPES.get(t["recipe"]) or RECIPES.get(t["recipe"]) or {}
    allowed = _instance_types(backend, t["recipe"])
    first = t.get("preferredInstanceType") or t["instanceType"]
    after = fallback_types(allowed, first, min_gpu_memory_gb=int(r.get("min_gpu_memory_gb") or 0))
    if not t.get("allowFallback", True):
        after = []
    home = [first] + [i for i in after if i != first]
    if not (regions and is_rl(t["recipe"]) and t.get("allowFallback", True)):
        return home
    out = list(home)
    for region in backend.regions():
        theirs = backend.region_config(region).get("instanceTypes") or []
        if not theirs or not backend.rl_image_uri(region):      # not set up, or the image not replicated there yet
            continue
        out += [slot(i, region) for i in home if i in theirs]
    return out


def _chain_free(store: RunStore, backend: TrainingBackend, t: dict[str, Any]) -> bool:
    busy = _busy_types(store, but=t["trainingId"])
    return any(i not in busy for i in _chain(backend, t, regions=True))


CAPACITY_FALLBACK_S = int(os.environ.get("TRAINING_CAPACITY_FALLBACK_S", str(15 * 60)))


def _stuck_on_capacity(cur: dict[str, Any], desc: dict[str, Any], msg: str | None) -> bool:
    """Has this stage waited for an instance (SageMaker: Starting/Pending with a capacity message) for longer than
    ``CAPACITY_FALLBACK_S`` since it was submitted?"""
    if desc.get("SecondaryStatus") not in ("Starting", "Pending") or not capacity_error(msg):
        return False
    t0 = cur.get("startedAt")
    try:
        started = calendar.timegm(time.strptime(t0, "%Y-%m-%dT%H:%M:%SZ")) if t0 else None
    except ValueError:
        started = None
    return started is not None and time.time() - started > CAPACITY_FALLBACK_S
