"""Model training (design §5.10): fine-tune a policy on a dataset as SageMaker training jobs, then register the result
as a model a control stack can run.

``POST /v1/trainings`` checks the request (a finished dataset this recipe can train on, a robot the dataset fits and a
control stack runs the policy for, a free model name, the instance, the licence acknowledgement), records the training
job and starts its first stage. Stages (``robots_sim_contracts.training``): ``stage`` (base weights to S3; skipped when
already staged), ``smoke`` (200 steps, the gate) and ``train``. Each is one SageMaker training job with a deterministic
name, so advancing twice can never start two jobs: the EventBridge rule on SageMaker job state changes advances a
training job (``on_job_event``, called by the watcher Lambda), and so does reading an active one (``GET``), in case an
event was missed.

When ``train`` completes, ``model.yaml`` is written next to the published weights and the training item carries the
model's manifest: ``catalog`` lists it with the packaged models, and a run that picks it syncs that prefix as its model
package (``MODEL_PREFIX``).

Reinforcement-learning recipes (``RL_RECIPES``, Isaac Lab; design §5.11) use the same machinery without a dataset or
staged weights: ``smoke`` (a few iterations, the gate: it trains, the exported policy bundle loads) then ``train``, on the
``robots-sim/rl`` image. The job publishes the bundle (policy.pt, env.yaml, IO_descriptors.yaml, SUMMARY.json) where the
fine-tuning jobs publish their weights, and the model registered from it is a locomotion policy the simulator's robot
adapter loads (``sim.policy.bundle``), not one a control stack runs.

Table: partition ``training#<id>``, sort key ``#training``. S3: ``training/<id>/<stage>/{checkpoints,output}/``,
base weights under ``training/hub/<recipe>/``.
"""
from __future__ import annotations

import calendar
import json
import os
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any

from robots_sim_contracts import solution_user_agent
from robots_sim_contracts.dataset import DATASET_ITEM, DATASET_PREFIX, features_summary
from robots_sim_contracts.packages import model_fits
from robots_sim_contracts.training_metrics import METRIC_DEFINITIONS, RL_METRIC_DEFINITIONS
from robots_sim_contracts.pricing import hourly, training_cost
from robots_sim_contracts.training import (HUB_STAGE_INSTANCE, OverrideError, sft_overrides, INSTANCES, KEEP_CHECKPOINTS, MAX_BATCH, MAX_RL_ENVS,
                                           MAX_RL_ITERATIONS, MAX_STEPS, MEDIA_MAX_S, NAME_RE, RECIPES, RL_BUNDLE_FILES, FAUNA_BUNDLE_FILES,
                                           RL_RECIPES, MAX_SWEEP, capacity_error, expert_dataset_item, fallback_types,
                                           gpus, is_rl, rl_estimate_hours, rl_media, rl_overrides,
                                           rl_max_runtime_seconds, rl_model_doc, rl_result,
                                           rl_smoke_gate,
                                           SMOKE_STEPS, TRAINING_ITEM, TRAINING_PREFIX, checkpoint_prefix, dataset_fit,
                                           estimate_hours, held_out_result, hub_s3_prefix, job_name, kept_checkpoints,
                                           max_runtime_seconds,
                                           parse_job_name, published_prefix, smoke_gate, trained_model_doc,
                                           training_s3_prefix)

from . import catalog, fleet
from . import component_training as ct
from .router import ApiError, Request, Router
from .runs import TERMINAL, ArtifactStore, RunStore
from .serialization import to_json_safe

# trainings not finished (running or waiting for capacity): a waiting job holds no instance, so the cap only bounds
# the queue; SageMaker's per-type quotas (mostly 1 instance each here) bound what runs at once
MAX_ACTIVE = int(os.environ.get("MAX_ACTIVE_TRAININGS", "8"))
SFT_SWEEP_KEYS = {"steps", "batchSize", "datasetEpisodes"}   # what a fine-tuning sweep may vary
MAX_EVAL_EPISODES = 40
MAX_RECORD_EPISODES = 1000


def heldout_ids(n: int) -> list[int]:
    """The held-out episodes of an ``n``-episode dataset when a job trains on a subset (``datasetEpisodes``): the last
    10 % (1 to 20), the same for every subset size, so the members of a data-size sweep are evaluated alike."""
    k = max(1, min(20, round(0.1 * n)))
    return list(range(n - k, n))


def _evaluate_spec(payload: dict[str, Any]) -> dict[str, Any] | None:
    """``evaluate``: a robots-sim run of the model once the job succeeds (scene, task, episodes, seed, optional
    controller and params); checked again by the run API when it starts."""
    ev = payload.get("evaluate")
    if ev is None:
        return None
    if not isinstance(ev, dict) or not ev.get("scene") or not ev.get("task"):
        raise ApiError(400, "'evaluate' must be an object with scene and task (and episodes, seed, controller, params)")
    eps = ev.get("episodes", 20)
    if not isinstance(eps, int) or isinstance(eps, bool) or not 1 <= eps <= MAX_EVAL_EPISODES:
        raise ApiError(400, f"'evaluate.episodes' must be an integer in [1, {MAX_EVAL_EPISODES}]")
    if ev.get("params") is not None and not isinstance(ev["params"], dict):
        raise ApiError(400, "'evaluate.params' must be an object")
    replay = ev.get("replay", False)
    if not isinstance(replay, bool) or (replay and ev.get("controller") not in (None, "replay")):
        raise ApiError(400, "'evaluate.replay' must be a boolean (true: replay the job's own demonstrations, controller replay)")
    return {"scene": str(ev["scene"]), "task": str(ev["task"]), "episodes": eps, "seed": int(ev.get("seed", 42)),
            **({"replay": True} if replay else {}),
            **({"controller": str(ev["controller"])} if ev.get("controller") else {}),
            **({"params": {str(k): str(v) for k, v in ev["params"].items()}} if ev.get("params") else {})}


_EVALUATOR = None


def set_evaluator(fn) -> None:
    """``fn(training, evaluate) -> run``: how a finished job starts its evaluation run (the app and the watcher set it)."""
    global _EVALUATOR
    _EVALUATOR = fn


def run_evaluator(store, launcher, artifacts):
    """The evaluator the app and the watcher install: a robots-sim run of the job's model on the requested episodes."""
    from .runs import create_run

    def start(t: dict[str, Any], ev: dict[str, Any]) -> dict[str, Any]:
        if ev.get("replay"):
            # the replay check as a training metric (design §5.11): the expert's own demonstrations, open loop, on the
            # starts they were recorded from
            body = {"robot": t["robot"], "scene": ev["scene"], "task": ev["task"], "controller": "replay",
                    "episodes": ev["episodes"], "seed": ev["seed"], "name": f"replay of {t['expertDatasetId']}"[:120],
                    "params": {**(ev.get("params") or {}), "REPLAY_DATASET": t["expertDatasetId"]}}
            return create_run(store, launcher, artifacts, body, user=t.get("createdBy") or "training")
        model = t["model"]["name"]
        controller = ev.get("controller") or (t.get("controlStacks") or [None])[0]
        if not controller:
            raise ApiError(400, "evaluate.controller is required for a model no control stack runs (a firmware policy)")
        body = {"robot": t["robot"], "scene": ev["scene"], "task": ev["task"], "controller": controller, "model": model,
                "episodes": ev["episodes"], "seed": ev["seed"], "name": f"evaluation of {model}"[:120],
                **({"params": ev["params"]} if ev.get("params") else {})}
        return create_run(store, launcher, artifacts, body, user=t.get("createdBy") or "training")
    return start


def _evaluate(store: "RunStore", tid: str) -> None:
    t = _get(store, tid)
    ev = t.get("evaluate")
    if not ev or t.get("evaluationRunId") or _EVALUATOR is None:
        return
    if not ((ev.get("replay") and t.get("expertDatasetId") and t.get("status") == "succeeded")
            or (not ev.get("replay") and (t.get("model") or {}).get("name"))):
        return
    try:
        run = _EVALUATOR(t, ev)
        _set(store, tid, {"evaluationRunId": run["runId"]})
    except Exception as e:  # noqa: BLE001 - the model is registered either way; say why its run did not start
        _set(store, tid, {"evaluationError": (getattr(e, "message", None) or repr(e))[:500]})
DATASET_PREFIX_S3 = "datasets/"          # robots_sim_contracts.dataset.dataset_s3_prefix
SMOKE_MAX_S = 60 * 60
STAGE_MAX_S = 2 * 3600


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class TrainingNotFound(Exception):
    pass


# ----------------------------------------------------------------------------- backend (SageMaker + the bucket)


class TrainingBackend(ABC):
    """What the state machine needs from AWS. ``config`` = the training stack's SSM document (or {} when absent)."""

    mode = "stub"

    @abstractmethod
    def config(self) -> dict[str, Any]: ...

    @abstractmethod
    def image_uri(self) -> str | None: ...

    def rl_image_uri(self) -> str | None:
        """The Isaac Lab RL image (``robots-sim/rl``), digest-pinned; None until built."""
        return None

    def simvla_image_uri(self) -> str | None:
        """The SimVLA image (``robots-sim/simvla``, design §5.10), digest-pinned; None until built."""
        return None

    @abstractmethod
    def create_job(self, spec: dict[str, Any]) -> None:
        """Submit a training job; raise JobExists if one of that name exists already."""

    @abstractmethod
    def describe(self, name: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def stop(self, name: str) -> None: ...

    @abstractmethod
    def read_json(self, key: str) -> Any | None: ...

    @abstractmethod
    def put_text(self, key: str, text: str, content_type: str = "text/yaml") -> None: ...

    # -- observability (training_monitor.py); empty unless a live backend can answer --------------------------------
    def log_events(self, job: str, pattern: str | None = None, max_events: int = 5000) -> list[tuple[int, str]]:
        """(timestamp ms, message) of the job's CloudWatch log, oldest first; ``pattern``: a CloudWatch filter."""
        return []

    def log_tail(self, job: str, limit: int = 200) -> list[tuple[int, str]]:
        return []

    def metric_data(self, job: str, names: list[str], start: float, end: float, period: int = 60) -> dict[str, list]:
        """SageMaker host metrics of the job's instance: name -> [[epoch s, value], ...]."""
        return {}

    def list_objects(self, prefix: str) -> list[dict[str, Any]]:
        return []

    def presign(self, key: str, expires_s: int = 3600) -> str | None:
        """A time-limited GET link to an object in the bucket (demo media); None without a live bucket."""
        return None


class JobExists(Exception):
    pass


class StubTrainingBackend(TrainingBackend):
    def config(self) -> dict[str, Any]:
        return {}

    def image_uri(self) -> str | None:
        return None

    def create_job(self, spec: dict[str, Any]) -> None:
        raise RuntimeError("stub: no training stack on this deployment (deploy RobotsSimTraining)")

    def describe(self, name: str) -> dict[str, Any] | None:
        return None

    def stop(self, name: str) -> None:
        pass

    def read_json(self, key: str) -> Any | None:
        return None

    def put_text(self, key: str, text: str, content_type: str = "text/yaml") -> None:
        pass


class SageMakerBackend(TrainingBackend):
    """The live backend: the training stack's config from SSM (``TRAINING_CONFIG_PARAM``), SageMaker, the bucket."""

    def __init__(self, cfg: fleet.FleetConfig, bucket: str | None, sm: Any = None, s3: Any = None, ssm: Any = None) -> None:
        self._cfg, self.bucket = cfg, bucket
        self._sm, self._s3, self._ssm = sm, s3, ssm

    @property
    def mode(self) -> str:  # type: ignore[override]
        return "live" if self.config().get("roleArn") else "stub"

    def config(self) -> dict[str, Any]:
        return self._cfg.get() or {}

    def _client(self, name: str) -> Any:
        attr = f"_{name}"
        if getattr(self, attr) is None:
            import boto3  # lazy

            setattr(self, attr, boto3.client({"sm": "sagemaker"}.get(name, name)))
        return getattr(self, attr)

    def _image_param(self, key: str) -> str | None:
        param = self.config().get(key)
        if not param:
            return None
        try:
            v = self._client("ssm").get_parameter(Name=param)["Parameter"]["Value"]
        except Exception:  # noqa: BLE001 - not built yet
            return None
        return v if "@sha256:" in v else None

    def image_uri(self) -> str | None:
        return self._image_param("imageParam")

    def rl_image_uri(self) -> str | None:
        return self._image_param("rlImageParam")

    def simvla_image_uri(self) -> str | None:
        return self._image_param("simvlaImageParam")

    def create_job(self, spec: dict[str, Any]) -> None:
        sm = self._client("sm")
        try:
            sm.create_training_job(**spec)
        except sm.exceptions.ResourceInUse as e:
            raise JobExists(spec["TrainingJobName"]) from e
        except Exception as e:  # noqa: BLE001
            if "already exists" in str(e) or "ResourceInUse" in str(e):
                raise JobExists(spec["TrainingJobName"]) from e
            raise

    def describe(self, name: str) -> dict[str, Any] | None:
        sm = self._client("sm")
        try:
            return sm.describe_training_job(TrainingJobName=name)
        except Exception as e:  # noqa: BLE001
            if "ValidationException" in type(e).__name__ or "not found" in str(e).lower() or "Requested resource not found" in str(e):
                return None
            raise

    def stop(self, name: str) -> None:
        try:
            self._client("sm").stop_training_job(TrainingJobName=name)
        except Exception:  # noqa: BLE001 - already stopped or finished
            pass

    def read_json(self, key: str) -> Any | None:
        s3 = self._client("s3")
        try:
            return json.loads(s3.get_object(Bucket=self.bucket, Key=key)["Body"].read())
        except Exception:  # noqa: BLE001 - missing (NoSuchKey) or unreadable
            return None

    def put_text(self, key: str, text: str, content_type: str = "text/yaml") -> None:
        self._client("s3").put_object(Bucket=self.bucket, Key=key, Body=text.encode(), ContentType=content_type)

    LOG_GROUP = "/aws/sagemaker/TrainingJobs"

    def _logs(self) -> Any:
        if getattr(self, "_logs_client", None) is None:
            import boto3  # lazy

            self._logs_client = boto3.client("logs")
        return self._logs_client

    def log_events(self, job: str, pattern: str | None = None, max_events: int = 5000) -> list[tuple[int, str]]:
        logs, out, token = self._logs(), [], None
        kw: dict[str, Any] = {"logGroupName": self.LOG_GROUP, "logStreamNamePrefix": f"{job}/"}
        if pattern:
            kw["filterPattern"] = pattern
        try:
            for _ in range(50):                        # bounded: a Lambda has 29 s
                page = logs.filter_log_events(**kw, **({"nextToken": token} if token else {}))
                out += [(e["timestamp"], e["message"]) for e in page.get("events", [])]
                token = page.get("nextToken")
                if not token or len(out) >= max_events:
                    break
        except Exception as e:  # noqa: BLE001 - no log yet (the job is starting) or no access: nothing to show
            print(f"[trainings] logs of {job}: {e!r}", flush=True)
        return sorted(out)[:max_events]

    def log_tail(self, job: str, limit: int = 200) -> list[tuple[int, str]]:
        logs = self._logs()
        try:
            streams = logs.describe_log_streams(logGroupName=self.LOG_GROUP, logStreamNamePrefix=f"{job}/").get("logStreams", [])
            if not streams:
                return []
            page = logs.get_log_events(logGroupName=self.LOG_GROUP, logStreamName=streams[0]["logStreamName"],
                                       limit=min(10000, limit), startFromHead=False)
            return [(e["timestamp"], e["message"]) for e in page.get("events", [])]
        except Exception as e:  # noqa: BLE001
            print(f"[trainings] log tail of {job}: {e!r}", flush=True)
            return []

    def metric_data(self, job: str, names: list[str], start: float, end: float, period: int = 60) -> dict[str, list]:
        import datetime as dt

        if getattr(self, "_cw", None) is None:
            import boto3  # lazy

            self._cw = boto3.client("cloudwatch")
        queries = [{"Id": f"m{i}", "Label": n, "ReturnData": True, "MetricStat": {
            "Metric": {"Namespace": "/aws/sagemaker/TrainingJobs", "MetricName": n,
                       "Dimensions": [{"Name": "Host", "Value": f"{job}/algo-1"}]},
            "Period": period, "Stat": "Average"}} for i, n in enumerate(names)]
        try:
            r = self._cw.get_metric_data(MetricDataQueries=queries, ScanBy="TimestampAscending",
                                         StartTime=dt.datetime.fromtimestamp(start, dt.timezone.utc),
                                         EndTime=dt.datetime.fromtimestamp(end, dt.timezone.utc))
        except Exception as e:  # noqa: BLE001
            print(f"[trainings] metrics of {job}: {e!r}", flush=True)
            return {}
        return {m["Label"]: [[ts.timestamp(), round(v, 2)] for ts, v in zip(m["Timestamps"], m["Values"])]
                for m in r.get("MetricDataResults", [])}

    def presign(self, key: str, expires_s: int = 3600) -> str | None:
        if not self.bucket:
            return None
        try:
            return self._client("s3").generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key},
                                                              ExpiresIn=expires_s)
        except Exception as e:  # noqa: BLE001
            print(f"[trainings] presign {key}: {e!r}", flush=True)
            return None

    def list_objects(self, prefix: str) -> list[dict[str, Any]]:
        s3, out = self._client("s3"), []
        try:
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
                out += [{"key": o["Key"], "size": o["Size"], "modified": o["LastModified"].timestamp()}
                        for o in page.get("Contents", [])]
        except Exception as e:  # noqa: BLE001
            print(f"[trainings] list {prefix}: {e!r}", flush=True)
        return out


_default_backend: TrainingBackend | None = None


def default_backend() -> TrainingBackend:
    global _default_backend
    if _default_backend is None:
        param = os.environ.get("TRAINING_CONFIG_PARAM")
        _default_backend = SageMakerBackend(fleet.FleetConfig(param), os.environ.get("DATA_BUCKET")) if param \
            else StubTrainingBackend()
    return _default_backend


# ----------------------------------------------------------------------------- items


def _key(training_id: str) -> str:
    return TRAINING_PREFIX + training_id


def _get(store: RunStore, training_id: str) -> dict[str, Any]:
    item = next((i for i in store.get_run(_key(training_id)) if i.get("itemId") == TRAINING_ITEM), None)
    if item is None:
        raise TrainingNotFound(training_id)
    return to_json_safe(item)


def _set(store: RunStore, training_id: str, attrs: dict[str, Any]) -> None:
    store.update(_key(training_id), TRAINING_ITEM, {**attrs, "updatedAt": _now_iso()})


def _dataset(store: RunStore, dataset_id: str) -> dict[str, Any] | None:
    item = next((i for i in store.get_run(DATASET_PREFIX + dataset_id) if i.get("itemId") == DATASET_ITEM), None)
    return to_json_safe(item) if item else None


def trained_models(store: RunStore) -> list[dict[str, Any]]:
    """Catalog entries (``catalog.load_catalog`` shape) of every registered trained model."""
    out = []
    for t in store.list_items(TRAINING_ITEM):
        t = to_json_safe(t)
        if t.get("deleting") or not (t.get("status") == "succeeded" and t.get("model") or t.get("extraModels")):
            continue
        ours = [(t["model"], t.get("packagePrefix"))] if t.get("status") == "succeeded" and t.get("model") else []
        for doc, pre in ours + [(x["model"], x["packagePrefix"]) for x in t.get("extraModels") or []]:
            out.append({"name": doc["name"], "display_name": doc.get("display_name", doc["name"]),
                        "description": doc.get("description", ""), "doc": doc, "policy_type": doc.get("policy_type"),
                        "robots": list(doc.get("robots") or []), "size_bytes": t.get("modelBytes"),
                        "trained": True, "training_id": t["trainingId"], "package_prefix": pre})
    return out


# ----------------------------------------------------------------------------- validation


def _instance_types(backend: TrainingBackend, recipe: str) -> list[str]:
    allowed = backend.config().get("instanceTypes") or list(INSTANCES)
    if recipe == ct.RECIPE:
        return [i for i in ct.INSTANCE_TYPES if i in allowed] or list(ct.INSTANCE_TYPES)
    return [i for i in (RL_RECIPES.get(recipe) or RECIPES[recipe])["instance_types"] if i in allowed]


def recipes_view(backend: TrainingBackend) -> list[dict[str, Any]]:
    out = []
    for name, r in RECIPES.items():
        types = _instance_types(backend, name)
        out.append({"name": name, **{k: r[k] for k in ("display_name", "description", "policy_type", "base_model",
                                                         "licence", "requires_language", "max_action_dim", "max_cameras",
                                                         "defaults")},
                    "instanceTypes": [{"name": i, "gpu": INSTANCES[i][0], "gpuMemoryGb": INSTANCES[i][1],
                                       "stepRate": r["step_rate"].get(INSTANCES[i][0])} for i in types]})
    out.append({"name": ct.RECIPE, "kind": "component", "display_name": "Train with a recipe from a folder",
                "description": "rs train component --component <folder> --dataset <id>: your train() on the training image",
                "instanceTypes": [{"name": i, "gpu": INSTANCES[i][0], "gpuMemoryGb": INSTANCES[i][1]}
                                  for i in _instance_types(backend, ct.RECIPE)]})
    for name, r in RL_RECIPES.items():
        out.append({"name": name, "kind": "rl", **{k: r[k] for k in ("display_name", "description", "policy_type", "task",
                                                                       "rl_library", "robot", "licence", "defaults")},
                    "demo": r.get("demo"), "reference": r.get("reference"), "note": r.get("note"),
                    "armActions": list(r.get("arm_actions") or []), "overrides": sorted(r.get("overrides") or {}),
                    "records": bool(r.get("record")),
                    "instanceTypes": [{"name": i, "gpu": INSTANCES[i][0], "gpuMemoryGb": INSTANCES[i][1],
                                       "gpus": INSTANCES[i][2], "iterationS": r["iter_s"].get(INSTANCES[i][0]),
                                       "hourlyUsd": hourly(i),
                                       "estimatedHours": rl_estimate_hours(name, i, int(r["defaults"]["iterations"]))}
                                      for i in _instance_types(backend, name)]})
    return out


def _validate(store: RunStore, backend: TrainingBackend, payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ApiError(400, "body must be a JSON object")
    recipe = payload.get("recipe") or "smolvla_base"
    if recipe == ct.RECIPE:                    # a trainer from a folder (component of kind recipe)
        return ct.validate(store, backend, payload, dataset=lambda i: _dataset(store, i),
                           model_name=_model_name(store, payload), artifacts=_BackendText(backend))
    if recipe in RL_RECIPES:
        return _validate_rl(store, backend, recipe, payload)
    if recipe not in RECIPES:
        raise ApiError(400, f"'recipe' must be one of {sorted(RECIPES) + sorted(RL_RECIPES)}")
    r = RECIPES[recipe]
    ds = _dataset(store, str(payload.get("dataset") or ""))
    if ds is None:
        raise ApiError(400, "'dataset' must be the id of a dataset")
    why = dataset_fit(recipe, ds)
    if why:
        raise ApiError(400, f"dataset {ds.get('name')} cannot train {recipe}: {'; '.join(why)}")
    fits = list(ds.get("compatibleRobots") or ([ds["robot"]] if ds.get("robot") else []))
    robot = payload.get("robot") or (fits[0] if len(fits) == 1 else None)
    if not robot:
        raise ApiError(400, f"dataset {ds.get('name')} matches no robot's layout ({ds.get('robotFit') or 'no robot'}): "
                            "a model trained on it could not be simulated here")
    if robot not in fits:
        raise ApiError(400, f"dataset {ds.get('name')} does not match robot {robot!r} (it matches {fits})")
    robot_item = catalog.get("robots", robot)
    stacks = [c["name"] for c in catalog.load_catalog().get("controllers", [])
              if model_fits(c["doc"], {"policy_type": r["policy_type"], "robots": [robot]}, robot_item["doc"])]
    if not stacks:
        raise ApiError(400, f"no control stack runs {r['policy_type']} policies for robot {robot}")
    name = str(payload.get("modelName") or "").strip()
    if not NAME_RE.match(name):
        raise ApiError(400, "'modelName' must be 3-63 lower-case letters, digits or underscores, starting with a letter "
                            "(it becomes the model's package name)")
    if any(m["name"] == name for m in catalog.load_catalog().get("models", [])):
        raise ApiError(409, f"a model called {name!r} exists already")
    for t in store.list_items(TRAINING_ITEM):
        if t.get("modelName") == name and t.get("status") != "failed" and not t.get("deleting"):
            raise ApiError(409, f"training job {t.get('trainingId')} already produces a model called {name!r}")

    def _int(key: str, default: int, lo: int, hi: int) -> int:
        v = payload.get(key, default)
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            raise ApiError(400, f"'{key}' must be an integer in [{lo}, {hi}]")
        return v

    d = r["defaults"]
    steps = _int("steps", d["steps"], SMOKE_STEPS + 1, MAX_STEPS)
    batch = _int("batchSize", d["batch_size"], 1, MAX_BATCH)
    types = _instance_types(backend, recipe)
    instance = payload.get("instanceType") or (types[0] if types else None)
    if instance not in types:
        raise ApiError(400, f"'instanceType' must be one of {types}")
    if r["licence"]["requires_accept"] and payload.get("acceptLicence") is not True:
        raise ApiError(400, f"recipe {recipe}: licence class {r['licence']['class']} ({r['licence']['url']}); "
                            "read the terms and send acceptLicence: true to proceed")
    smoke = payload.get("smoke", True)
    if not isinstance(smoke, bool):
        raise ApiError(400, "'smoke' must be a boolean")
    subset: dict[str, Any] = {}
    if payload.get("datasetEpisodes") is not None:
        n = int((ds.get("summary") or {}).get("episodes") or 0)
        held = heldout_ids(n) if n > 1 else []
        k = _int("datasetEpisodes", 0, 1, max(1, n - len(held)))
        subset = {"datasetEpisodes": k, "heldoutEpisodes": held}
    init = _init_from(payload.get("initFrom"), recipe, r, robot)
    try:
        ov = sft_overrides(recipe, payload)
    except OverrideError as e:
        raise ApiError(400, str(e)) from e
    d = {**d, **({"chunk": ov["chunk"]} if ov["chunk"] else {})}
    return {**subset, **({"overrides": ov["flags"], "methodKnobs": ov["applied"]} if ov["applied"] else {}),
            **({"seed": ov["seed"]} if ov["seed"] is not None else {}), **({"evaluate": ev} if (ev := _evaluate_spec(payload)) else {}), **({"initFrom": init} if init else {}),
            "recipe": recipe, "policyType": r["policy_type"], "datasetId": ds["datasetId"], "datasetName": ds.get("name"),
            "robot": robot, "controlStacks": stacks, "modelName": name,
            "displayName": str(payload.get("displayName") or name)[:120], "steps": steps, "batchSize": batch,
            "chunk": d["chunk"], "saveFreq": min(d["save_freq"], steps), "instanceType": instance,
            "spot": bool(payload.get("spot", False)), "smoke": smoke, "acceptLicence": bool(payload.get("acceptLicence")),
            "licenceClass": r["licence"]["class"], "estimatedHours": estimate_hours(recipe, instance, steps)}


def init_capable(r: dict[str, Any]) -> bool:
    """A recipe that fine-tunes a pretrained policy (its base_policy artefact): it can start from another checkpoint
    of the same policy type instead (``initFrom``)."""
    return r.get("trainer", "lerobot") == "lerobot" and any(a.get("role") == "base_policy" for a in r.get("hub_artifacts") or [])


def _init_from(name: Any, recipe: str, r: dict[str, Any], robot: str) -> dict[str, Any] | None:
    """``initFrom``: a catalog model (packaged, trained or imported) whose checkpoint the job fine-tunes instead of the
    recipe's base (the ``init`` channel; the trainer points ``--policy.path`` at it)."""
    if name is None:
        return None
    if not isinstance(name, str) or not name:
        raise ApiError(400, "'initFrom' must name a model")
    if not init_capable(r):
        capable = sorted(k for k, v in RECIPES.items() if init_capable(v))
        raise ApiError(400, f"recipe {recipe} trains from scratch: 'initFrom' needs a fine-tuning recipe ({capable})")
    m = catalog.get("models", name)
    doc = m["doc"]
    if doc.get("policy_type") != r["policy_type"]:
        raise ApiError(400, f"model {name} is a {doc.get('policy_type')} policy; recipe {recipe} trains {r['policy_type']}")
    if robot not in (doc.get("robots") or []):
        raise ApiError(400, f"model {name} was trained for {doc.get('robots')}, not {robot}")
    prefix = str(m.get("package_prefix") or f"packages/models/{name}").rstrip("/")
    weights = str(doc.get("weights", "fetched")).strip("/")
    return {"model": name, "s3Prefix": f"{prefix}/{weights}/" if weights not in ("", ".") else f"{prefix}/"}


def _fauna_init(store: RunStore, name: Any, recipe: str, r: dict[str, Any]) -> dict[str, Any]:
    """``initFrom`` of a Sprout training: a catalog model that a Sprout training of the same fauna-lab config produced (or Fauna's
    example policy of it); the job starts from that checkpoint and trains ``iterations`` more."""
    if not isinstance(name, str) or not name:
        raise ApiError(400, "'initFrom' must name a model")
    if r.get("import_checkpoint"):
        raise ApiError(400, f"recipe {recipe} exports Fauna's example policy and trains nothing: 'initFrom' does not apply")
    doc = catalog.get("models", name)["doc"]
    tid = (doc.get("source") or {}).get("training")
    if doc.get("policy_type") != r["policy_type"] or not tid:
        raise ApiError(400, f"model {name} is not a Sprout policy that a training job produced")
    try:
        src = _get(store, str(tid))
    except TrainingNotFound as e:
        raise ApiError(400, f"'initFrom': the training job {tid} of model {name} is gone") from e
    sr = RL_RECIPES[src["recipe"]]
    if src.get("status") != "succeeded" or sr.get("fauna_config") != r.get("fauna_config"):
        raise ApiError(400, f"model {name} came from {src['recipe']} ({src.get('status')}); recipe {recipe} continues only a "
                            f"succeeded training of the same fauna-lab config ({r.get('fauna_config')})")
    return {"model": name, "trainingId": src["trainingId"], "recipe": src["recipe"],
            **({"checkpoint": sr["import_checkpoint"]} if sr.get("import_checkpoint") else {})}


class _BackendText:
    """``get_text`` over the training backend's S3 reads (the component resolver's interface)."""

    def __init__(self, backend: TrainingBackend) -> None:
        self.backend = backend

    def get_text(self, key: str) -> str | None:
        v = self.backend.read_json(key)
        return None if v is None else json.dumps(v)


def _model_name(store: RunStore, payload: dict[str, Any]) -> str:
    name = str(payload.get("modelName") or "").strip()
    if not NAME_RE.match(name):
        raise ApiError(400, "'modelName' must be 3-63 lower-case letters, digits or underscores, starting with a letter "
                            "(it becomes the model's package name)")
    if any(m["name"] == name for m in catalog.load_catalog().get("models", [])):
        raise ApiError(409, f"a model called {name!r} exists already")
    for t in store.list_items(TRAINING_ITEM):
        if t.get("modelName") == name and t.get("status") != "failed" and not t.get("deleting"):
            raise ApiError(409, f"training job {t.get('trainingId')} already produces a model called {name!r}")
    return name


def _capped_hours(hours: float | None, wall_min: int | None) -> float | None:
    """The estimate of an RL job, at most the wall-clock limit (plus the 20 minutes of start-up and export) when it has one."""
    if hours is None or not wall_min:
        return hours
    return min(hours, round((wall_min * 60 + 20 * 60) / 3600, 2))


def _validate_rl(store: RunStore, backend: TrainingBackend, recipe: str, payload: dict[str, Any]) -> dict[str, Any]:
    r = RL_RECIPES[recipe]
    name = _model_name(store, payload)

    def _int(key: str, default: int, lo: int, hi: int) -> int:
        v = payload.get(key, default)
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            raise ApiError(400, f"'{key}' must be an integer in [{lo}, {hi}]")
        return v

    d = r["defaults"]
    iterations = _int("iterations", d["iterations"], r["smoke"]["iterations"] + 1, MAX_RL_ITERATIONS)
    envs = _int("numEnvs", d["num_envs"], 16, MAX_RL_ENVS)
    seed = _int("seed", d["seed"], 0, 2**31 - 1)
    types = _instance_types(backend, recipe)
    instance = payload.get("instanceType") or (types[0] if types else None)
    if instance not in types:
        raise ApiError(400, f"'instanceType' must be one of {types}")
    if INSTANCES[instance][1] < r["min_gpu_memory_gb"]:
        raise ApiError(400, f"{instance} has {INSTANCES[instance][1]} GB of GPU memory; the recipe needs {r['min_gpu_memory_gb']}")
    if r["licence"]["requires_accept"] and payload.get("acceptLicence") is not True:
        raise ApiError(400, f"recipe {recipe}: licence class {r['licence']['class']} ({r['licence']['url']}); "
                            "read the terms and send acceptLicence: true to proceed")
    spot = payload.get("spot", False)
    if not isinstance(spot, bool):
        raise ApiError(400, "'spot' must be a boolean")
    resume = None
    if payload.get("resumeFrom"):
        # continue a finished job of the same recipe from its newest checkpoint (design §5.11)
        try:
            src = _get(store, str(payload["resumeFrom"]))
        except TrainingNotFound as e:
            raise ApiError(400, f"'resumeFrom': no training job {payload['resumeFrom']}") from e
        if src.get("recipe") != recipe or src.get("status") not in TERMINAL:
            raise ApiError(400, "'resumeFrom' must be a finished training job of the same recipe")
        # a Sprout training cut at its wall-clock limit trained fewer iterations than it was asked for
        trained = ((src.get("result") or {}).get("iterationsDone") if src.get("trainWallMin") else None) or src.get("iterations")
        resume = {"trainingId": src["trainingId"], "iterations": trained}
        if trained and iterations <= int(trained):
            raise ApiError(400, f"'iterations' is the total after resuming: more than the {trained} "
                                f"{src['trainingId']} already trained")
    wall = payload.get("trainWallMin")
    if wall is not None and (r.get("trainer") != "fauna_lab" or r.get("import_checkpoint") or isinstance(wall, bool)
                             or not isinstance(wall, int) or not 5 <= wall <= 720):
        raise ApiError(400, "'trainWallMin' (a Sprout training only) is an integer number of minutes in [5, 720]: the "
                            "training is cut at that wall-clock time and its newest checkpoint is exported")
    if r.get("trainer") == "fauna_lab" and spot and (r.get("import_checkpoint") or payload.get("resumeFrom") or payload.get("initFrom")):
        raise ApiError(400, "'spot' with 'resumeFrom' or 'initFrom' (a restart would resume from the wrong checkpoint), or on an "
                            "example policy (it trains nothing): drop one of them")
    init = None
    if payload.get("initFrom") is not None:
        if r.get("trainer") != "fauna_lab":
            raise ApiError(400, f"recipe {recipe} does not take 'initFrom' (Sprout recipes continue a model's checkpoint)")
        if resume:
            raise ApiError(400, "'initFrom' and 'resumeFrom' together: choose one (resumeFrom: the total of iterations; "
                                "initFrom: this many more, from a model)")
        init = _fauna_init(store, payload["initFrom"], recipe, r)
    smoke = payload.get("smoke", True)
    if not isinstance(smoke, bool):
        raise ApiError(400, "'smoke' must be a boolean")
    if r.get("scripted") or r.get("import_checkpoint"):
        smoke = False                    # a scripted expert / an imported checkpoint has nothing to train
    rec_eps = payload.get("recordEpisodes")
    if rec_eps is not None and (not r.get("record") or not isinstance(rec_eps, int) or isinstance(rec_eps, bool)
                                or not 1 <= rec_eps <= MAX_RECORD_EPISODES):
        raise ApiError(400, f"'recordEpisodes' (an expert recipe only) must be an integer in [1, {MAX_RECORD_EPISODES}]")
    try:
        overrides = rl_overrides(payload.get("hyperparameters"), recipe)
    except ValueError as e:
        raise ApiError(400, f"'hyperparameters': {e}") from e
    plugin = None
    if payload.get("component") is not None:
        # a plugin of fauna-lab's trainer (levels 3 to 5 of the search space): a pushed bundle of kind recipe, engine fauna_lab
        if r.get("trainer") != "fauna_lab" or r.get("import_checkpoint"):
            raise ApiError(400, f"recipe {recipe} takes no component (only a fauna-lab training does)")
        from .runs import resolve_component
        plugin = resolve_component(_BackendText(backend), payload["component"], str(r["robot"]))
        if plugin["kind"] != "recipe" or plugin.get("engine") != "fauna_lab":
            raise ApiError(400, f"component {plugin['name']!r} is not a fauna_lab recipe (kind recipe, engine fauna_lab)")
    arm = payload.get("armAction")
    if arm is not None and arm not in (r.get("arm_actions") or []):
        raise ApiError(400, f"'armAction' must be one of {r.get('arm_actions') or []} for recipe {recipe}")
    level = payload.get("randomisation")
    if level is not None and (isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 <= level <= 2):
        raise ApiError(400, "'randomisation' must be a level in [0, 2] (the task's robustness randomisation, design §5.7)")
    video = payload.get("video", False)
    if not isinstance(video, bool):
        raise ApiError(400, "'video' must be a boolean")
    if video and r.get("trainer") != "fauna_lab":
        raise ApiError(400, "'video' (one clip of the trained policy walking) is for the Sprout recipes; the other RL recipes "
                            "record their own reel")
    return {**({"evaluate": ev} if (ev := _evaluate_spec(payload)) else {}),
            **({"recordEpisodes": rec_eps} if rec_eps else {}),
            **({"randomisation": float(level)} if level else {}),
            **({"armAction": arm} if arm else {}),
            **({"component": plugin} if plugin else {}), **({"trainWallMin": wall} if wall else {}),
            **({"video": True} if video else {}),
            "recipe": recipe, "kind": "rl", "overrides": overrides, "numGpus": gpus(instance), "policyType": r["policy_type"], "datasetId": None, "datasetName": None,
            "robot": r["robot"], "controlStacks": [], "modelName": name, "task": r["task"],
            "displayName": str(payload.get("displayName") or name)[:120], "iterations": iterations, "steps": iterations,
            "numEnvs": envs, "seed": seed, "instanceType": instance, "spot": spot, "smoke": smoke,
            **({"resumeFrom": resume} if resume else {}), **({"initFrom": init} if init else {}),
            "acceptLicence": True, "licenceClass": r["licence"]["class"],
            "estimatedHours": _capped_hours(rl_estimate_hours(recipe, instance, iterations), wall),
            **({"expertDatasetId": time.strftime("%Y%m%d-%H%M%S-", time.gmtime()) + uuid.uuid4().hex[:6]}
               if r.get("record") else {})}


# ----------------------------------------------------------------------------- job specs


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
    if r.get("trainer") == "fauna_lab":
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


def _rl_spec(backend: TrainingBackend, t: dict[str, Any], stage: str, *, max_runtime_s: int) -> dict[str, Any]:
    cfg = backend.config()
    bucket = cfg["bucket"]
    image = backend.rl_image_uri()
    if not image:
        raise RuntimeError("the RL training image is not built yet (infrastructure/scripts/build_images.sh with IMAGES=rl)")
    tid = t["trainingId"]
    return {
        "TrainingJobName": job_name(tid, stage),
        "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File",
                                   "MetricDefinitions": RL_METRIC_DEFINITIONS},
        "RoleArn": cfg["roleArn"], "HyperParameters": _rl_hps(
            t, smoke=stage == "smoke", publish_s3=f"s3://{bucket}/{checkpoint_prefix(tid, stage)}{t['recipe']}/published/",
            bucket=bucket),
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/{training_s3_prefix(tid)}{stage}/output/"},
        # no CheckpointConfig: the job uploads its bundle itself (images/rl/trainer/rl_job.py says why)
        "ResourceConfig": {"InstanceType": t["instanceType"], "InstanceCount": 1, "VolumeSizeInGB": int(cfg.get("volumeGb") or 100)},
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


def _spec(backend: TrainingBackend, t: dict[str, Any], stage: str, *, max_runtime_s: int, attempt: int = 1) -> dict[str, Any]:
    if t["recipe"] == ct.RECIPE:
        return ct.spec(backend, t, stage, max_runtime_s=max_runtime_s, attempt=attempt)
    if is_rl(t["recipe"]):
        spec = _rl_spec(backend, t, stage, max_runtime_s=max_runtime_s)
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


# ----------------------------------------------------------------------------- state machine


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
    """Instance types an active robots-sim training job holds (the account's quota is one per type)."""
    items = list(store.list_items(TRAINING_ITEM))
    busy = {i.get("instanceType") for i in items
            if i.get("status") in ("queued", "running") and i.get("trainingId") != but and i.get("instanceType")}
    # a demo clip being rendered for a finished training holds an instance of its own
    return busy | {(i.get("demo") or {}).get("instanceType") for i in items
                   if (i.get("demo") or {}).get("status") == "running" and i.get("trainingId") != but} - {None}


def _chain(backend: TrainingBackend, t: dict[str, Any]) -> list[str]:
    """The training's instance type, then the recipe's next types that run the same job (design §5.11)."""
    r = RL_RECIPES.get(t["recipe"]) or RECIPES.get(t["recipe"]) or {}
    allowed = _instance_types(backend, t["recipe"])
    first = t.get("preferredInstanceType") or t["instanceType"]
    after = fallback_types(allowed, first, min_gpu_memory_gb=int(r.get("min_gpu_memory_gb") or 0))
    if not t.get("allowFallback", True):
        after = []
    return [first] + [i for i in after if i != first]


def _start(store: RunStore, backend: TrainingBackend, t: dict[str, Any], stage: str, *,
           skip: tuple[str, ...] = (), busy: set[str] | None = None, **extra: Any) -> dict[str, Any]:
    """Start a stage's SageMaker job. Smoke and train stages fall back along the recipe's instance types when one is
    out of capacity or quota (``ResourceLimitExceeded``, "insufficient capacity"), or busy with another robots-sim job;
    when none can start, the training waits (status ``waiting``) and ``start_waiting`` retries it (design §5.11)."""
    tid = t["trainingId"]
    stages = dict(t.get("stages") or {})
    prev = stages.get(stage) or {}
    attempts = list(prev.get("attempts") or [])
    # a new name for every try: the stage's job was stopped (moved), or earlier tries could not start
    attempt = max(int(prev.get("attempt") or 1) + 1 if prev.get("job") else 1, len(attempts) + 1)
    busy = _busy_types(store, but=tid) if busy is None else busy
    types = [t["instanceType"]] if stage == "stage" else \
        [i for i in _chain(backend, t) if i not in skip and i not in busy]
    for inst in types:
        tt = {**t, "instanceType": inst}
        ex = dict(extra)
        cap = _time_limit(tt, stage, ex)
        name = job_name(tid, stage, attempt)
        try:
            backend.create_job(_spec(backend, tt, stage, max_runtime_s=cap, attempt=attempt))
        except JobExists:
            pass                                      # started already (an event and a poll raced): nothing to do
        except Exception as e:  # noqa: BLE001 - reported on the item, never a 500
            # SageMaker sends several events per state change, so two advances can race. The loser may get another
            # error than "name exists" first (ResourceLimitExceeded: the winner's job holds the only instance of the
            # quota). The name is deterministic: if a job of that name exists, this stage has started.
            try:
                exists = backend.describe(name) is not None
            except Exception:  # noqa: BLE001
                exists = False
            if not exists:
                if stage != "stage" and capacity_error(str(e)):
                    attempts.append({"instanceType": inst, "job": name, "reason": str(e)[:300], "at": _now_iso()})
                    attempt += 1
                    continue
                stages[stage] = {"job": name, "status": "Failed", "failureReason": str(e)[:500], "endedAt": _now_iso(),
                                 "instanceType": inst, "attempts": attempts}
                _set(store, tid, {"status": "failed", "stage": stage, "stages": stages, "finishedAt": _now_iso(),
                                  "failureReason": f"could not start the {stage} job: {e}"[:2000], **ex})
                return _get(store, tid)
        stages[stage] = {"job": name, "status": "InProgress", "startedAt": _now_iso(),
                         "instanceType": HUB_STAGE_INSTANCE if stage == "stage" else inst,
                         "attempt": attempt, **({"attempts": attempts} if attempts else {})}
        moved = {"instanceType": inst, "preferredInstanceType": t.get("preferredInstanceType") or t["instanceType"]} \
            if inst != t["instanceType"] else {}
        _set(store, tid, {"status": "running", "stage": stage, "stages": stages, "waitingStage": None,
                          "waitingReason": None, **moved, **ex})
        return _get(store, tid)
    # no instance type could start now: wait for one (start_waiting, on every job event and list)
    stages[stage] = {**prev, "status": "Waiting", "attempts": attempts, "attempt": attempt - 1 if attempts else 0,
                     "job": None}
    why = "; ".join(f"{a['instanceType']}: {a['reason'][:120]}" for a in attempts[-3:]) or \
        f"every instance type it can use is busy ({sorted(busy & set(_chain(backend, t)))})"
    _set(store, tid, {"status": "waiting", "stage": stage, "stages": stages, "waitingStage": stage,
                      "waitingReason": why[:1000], **extra})
    return _get(store, tid)


def _job_failed(store: RunStore, t: dict[str, Any], stage: str, desc: dict[str, Any]) -> None:
    stages = dict(t.get("stages") or {})
    status = desc.get("TrainingJobStatus")
    stages[stage] = {**stages.get(stage, {}), "status": status, "secondaryStatus": desc.get("SecondaryStatus"),
                     "failureReason": desc.get("FailureReason"), "endedAt": _now_iso(),
                     "billableSeconds": desc.get("BillableTimeInSeconds")}
    cancelled = status == "Stopped" and t.get("stopRequested")
    reason = desc.get("FailureReason") or f"the {stage} job ended {status} ({desc.get('SecondaryStatus')})"
    _set(store, t["trainingId"], {"status": "cancelled" if cancelled else "failed", "stages": stages,
                                  "finishedAt": _now_iso(), "failureReason": None if cancelled else reason[:2000]})


def _completed(store: RunStore, backend: TrainingBackend, t: dict[str, Any], stage: str, desc: dict[str, Any]) -> None:
    tid = t["trainingId"]
    stages = dict(t.get("stages") or {})
    stages[stage] = {**stages.get(stage, {}), "status": "Completed", "endedAt": _now_iso(), "message": None,
                     "billableSeconds": desc.get("BillableTimeInSeconds"),
                     "trainingSeconds": desc.get("TrainingTimeInSeconds")}
    t = {**t, "stages": stages}
    if stage == "stage":
        _set(store, tid, {"stages": stages})
        _start(store, backend, t, "smoke" if t.get("smoke", True) else "train")
        return
    if t["recipe"] == ct.RECIPE:
        ct.completed(store, backend, t, stages, set_=_set, now=_now_iso)
        catalog.invalidate()
        return
    if is_rl(t["recipe"]):
        _rl_completed(store, backend, t, stage, stages)
        return
    summary_key = f"{checkpoint_prefix(tid, stage)}{t['recipe']}/SUMMARY.json"
    summary = backend.read_json(summary_key) or {}
    if stage == "smoke":
        ok, reasons, rate = smoke_gate(summary)
        result = {"passed": ok, "reasons": reasons, "stepRate": rate, "heldOut": held_out_result(summary),
                  "smoke": summary.get("smoke"), "reloadOk": (summary.get("reload_check") or {}).get("ok")}
        if not summary:
            result.update(passed=False, reasons=[f"no SUMMARY.json at {summary_key}"])
        if not result["passed"]:
            _set(store, tid, {"stages": stages, "smokeResult": result, "status": "failed", "finishedAt": _now_iso(),
                              "failureReason": "the smoke test failed: " + "; ".join(result["reasons"])})
            return
        _set(store, tid, {"stages": stages, "smokeResult": result})
        _start(store, backend, {**t, "smokeResult": result}, "train")
        return
    # train: register the model
    prefix = published_prefix(tid, t["recipe"])
    published = backend.read_json(prefix + "SUMMARY.json") or summary
    ds = _dataset(store, t["datasetId"]) or {"datasetId": t["datasetId"], "name": t.get("datasetName"), "summary": {}}
    if not (ds.get("summary") or {}).get("cameras") and ds.get("datasetPrefix"):
        # a fleet export from before its summary listed the features: read them from the dataset's meta/info.json
        info = backend.read_json(str(ds["datasetPrefix"]).rstrip("/") + "/meta/info.json") or {}
        ds = {**ds, "summary": {**(ds.get("summary") or {}), **features_summary(info.get("features") or {})}}
    doc = trained_model_doc(t, ds, published, step_s=_step_s(t, ds))
    # JSON is valid YAML (the images load it with yaml.safe_load); the Lambda runtime has no PyYAML
    header = (f"# Model package written by robots-sim when training job {tid} completed (design §5.10).\n"
              "# The weights are the training job's published checkpoint in pretrained_model/.\n")
    backend.put_text(prefix + "model.yaml", header + json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    _set(store, tid, {"stages": stages, "status": "succeeded", "finishedAt": _now_iso(), "model": doc,
                      "packagePrefix": prefix.rstrip("/"), "result": held_out_result(published)})
    catalog.invalidate()
    _evaluate(store, tid)


def _rl_completed(store: RunStore, backend: TrainingBackend, t: dict[str, Any], stage: str, stages: dict[str, Any]) -> None:
    """An RL job's stage finished: the smoke gate, or register the trained policy bundle as a model."""
    tid = t["trainingId"]
    prefix = f"{checkpoint_prefix(tid, stage)}{t['recipe']}/published/"
    summary_key = prefix + "SUMMARY.json"
    summary = backend.read_json(summary_key)
    if RL_RECIPES[t["recipe"]].get("scripted"):
        _scripted_completed(store, t, stages, summary, summary_key)
        return
    if summary is None:
        reasons = [f"no SUMMARY.json at {summary_key} (the job finished without publishing)"]
        ok, rate = False, None
    else:
        ok, reasons, rate = rl_smoke_gate(summary)       # the same checks hold for the full run: a model needs a bundle
    result = {"passed": ok, "reasons": reasons, "iterationS": rate, "result": rl_result(summary or {}),
              "bundleCheck": (summary or {}).get("bundle_check")}
    media = rl_media(summary or {})
    if media:
        result["media"] = {**media, "prefix": f"{checkpoint_prefix(tid, stage)}{t['recipe']}/"}
    if stage == "smoke":
        if not ok:
            _set(store, tid, {"stages": stages, "smokeResult": result, "status": "failed", "finishedAt": _now_iso(),
                              "failureReason": "the smoke test failed: " + "; ".join(reasons)})
            return
        _set(store, tid, {"stages": stages, "smokeResult": result})
        _start(store, backend, {**t, "smokeResult": result}, "train")
        return
    if not ok:
        _set(store, tid, {"stages": stages, "status": "failed", "finishedAt": _now_iso(),
                          "failureReason": "no usable policy: " + "; ".join(reasons)})
        return
    parity = (summary or {}).get("parity")
    if parity is not None:
        result["parity"] = parity_view(parity)
        if not parity.get("ok"):
            # NVIDIA's pretrained policy is still offered to the robot when it passed the same gate on its own
            ref_models = _reference_model(backend, t, summary, prefix)
            _set(store, tid, {"stages": stages, "status": "failed", "finishedAt": _now_iso(), "parity": result["parity"],
                              **({"media": result["media"]} if result.get("media") else {}),
                              **({"extraModels": ref_models} if ref_models else {}),
                              "failureReason": "the parity gate failed, so the policy is not registered: "
                                               + (result["parity"].get("why") or "see the parity result")
                                               + ("; Isaac Lab's pretrained policy passed it and is registered as "
                                                  f"{ref_models[0]['model']['name']}" if ref_models else "")})
            if ref_models:
                catalog.invalidate()
            return
    present = {o["key"].rsplit("/", 1)[-1] for o in backend.list_objects(prefix)}
    rr = RL_RECIPES[t["recipe"]]
    need = (list(FAUNA_BUNDLE_FILES) if rr.get("trainer") == "fauna_lab" else
            [f for f in RL_BUNDLE_FILES if f != "IO_descriptors.yaml" or (rr.get("robot") and not rr.get("record"))])
    missing = [f for f in need if f not in present]
    if missing:
        _set(store, tid, {"stages": stages, "status": "failed", "finishedAt": _now_iso(),
                          "failureReason": f"the policy bundle at {prefix} lacks {missing}"})
        return
    doc = rl_model_doc(t, summary, backend.read_json(prefix + "BUNDLE.json"))
    header = (f"# Model package written by robots-sim when RL training job {tid} completed (design §5.11).\n"
              "# The weights are the policy bundle in this folder (policy.pt + env.yaml + IO_descriptors.yaml, or a Fauna\n"
              "# deploy bundle: policy.onnx + settings.json + metadata.json).\n")
    backend.put_text(prefix + "model.yaml", header + json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    extra: dict[str, Any] = {}
    if t.get("expertDatasetId") and (summary.get("dataset") or {}).get("s3"):
        dsid = t["expertDatasetId"]
        ds_prefix = f"{DATASET_PREFIX_S3}{dsid}/dataset/"
        item = expert_dataset_item(t, summary, dsid, ds_prefix)
        now = _now_iso()
        store.put({"runId": DATASET_PREFIX + dsid, "itemId": DATASET_ITEM, **item, "createdAt": now, "updatedAt": now,
                   "finishedAt": now, "createdBy": t.get("createdBy"), "mode": "live"})
        extra["expertDataset"] = {"datasetId": dsid, "episodes": item["summary"]["episodes"],
                                  "successes": item["summary"]["successes"]}
    extra_models = _reference_model(backend, t, summary, prefix)
    if extra_models:
        extra["extraModels"] = extra_models
    if result.get("media"):
        result["media"] = _shipped_reference(store, t, result["media"])
    _set(store, tid, {"stages": stages, "status": "succeeded", "finishedAt": _now_iso(), "model": doc,
                      "packagePrefix": prefix.rstrip("/"), "result": result["result"],
                      **({"media": result["media"]} if result.get("media") else {}),
                      **({"parity": result["parity"]} if result.get("parity") else {}), **extra})
    catalog.invalidate()
    _evaluate(store, tid)


def _scripted_completed(store: RunStore, t: dict[str, Any], stages: dict[str, Any], summary: dict[str, Any] | None,
                        summary_key: str) -> None:
    """A scripted expert's job finished: register its demonstrations as a dataset (no model)."""
    tid = t["trainingId"]
    ds = (summary or {}).get("dataset") or {}
    if summary is None or not ds.get("ok") or not ds.get("s3") or not t.get("expertDatasetId"):
        why = (f"no SUMMARY.json at {summary_key}" if summary is None else
               ds.get("error") or f"the recorder wrote {ds.get('episodes', 0)} episodes ({ds.get('successes', 0)} successful)")
        _set(store, tid, {"stages": stages, "status": "failed", "finishedAt": _now_iso(),
                          "failureReason": f"no demonstrations: {why}"[:2000]})
        return
    dsid = t["expertDatasetId"]
    item = expert_dataset_item(t, summary, dsid, f"{DATASET_PREFIX_S3}{dsid}/dataset/")
    now = _now_iso()
    store.put({"runId": DATASET_PREFIX + dsid, "itemId": DATASET_ITEM, **item, "createdAt": now, "updatedAt": now,
               "finishedAt": now, "createdBy": t.get("createdBy"), "mode": "live"})
    _set(store, tid, {"stages": stages, "status": "succeeded", "finishedAt": _now_iso(),
                      "result": {"episodes": ds.get("episodes"), "successes": ds.get("successes"),
                                 "attempts": ds.get("attempts"), "recordS": ds.get("wall_s")},
                      "expertDataset": {"datasetId": dsid, "episodes": item["summary"]["episodes"],
                                        "successes": item["summary"]["successes"]}})
    _evaluate(store, tid)


def _reference_model(backend: TrainingBackend, t: dict[str, Any], summary: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    """Isaac Lab's pretrained policy of the same task as a second firmware model (design §5.11): registered when the job
    built a reference bundle that loads; named ``<model>_isaaclab``. [{"model": doc, "packagePrefix": ...}] or []."""
    ref = ((summary.get("media") or {}).get("reference") or {})
    if not (ref.get("available") and (ref.get("bundle") or {}).get("ok")):
        return []
    if "parity_reference" in summary and not (summary["parity_reference"] or {}).get("ok"):
        return []                       # it does not walk in the simulator's policy runner: not offered to the robot
    rprefix = prefix.rstrip("/").rsplit("/", 1)[0] + "/reference_bundle/"
    present = {o["key"].rsplit("/", 1)[-1] for o in backend.list_objects(rprefix)}
    if not {"policy.pt", "env.yaml", "BUNDLE.json"} <= present:
        return []
    r = RL_RECIPES[t["recipe"]]
    rt = {**t, "modelName": f"{t['modelName']}_isaaclab", "displayName": f"{r['display_name']}: Isaac Lab pretrained"}
    doc = rl_model_doc(rt, summary, backend.read_json(rprefix + "BUNDLE.json"))
    doc["description"] = (f"Isaac Lab's published pretrained policy for {r['task']} ({ref.get('checkpoint')}), packaged "
                          f"with the task contract of training job {t['trainingId']}: the reference to compare with.")
    doc["source"] = {**doc["source"], "pretrained": ref.get("checkpoint"), "training": t["trainingId"]}
    ev = ((summary.get("evaluation") or {}).get("reference") or {})
    doc["reported"] = {**doc["reported"], "result": (f"evaluation: mean return {ev['mean_return']:.1f} ± {ev.get('ci95') or 0:.1f}"
                                                     if ev.get("mean_return") is not None else "not evaluated")}
    doc["licence"] = "Isaac Lab pretrained checkpoint (BSD-3-Clause, NVIDIA); see the Isaac Lab model card"
    backend.put_text(rprefix + "model.yaml", "# Isaac Lab's pretrained policy, registered by robots-sim (design §5.11).\n"
                     + json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return [{"model": doc, "packagePrefix": rprefix.rstrip("/")}]


def parity_view(p: dict[str, Any]) -> dict[str, Any]:
    """The parity gate's result for the training page: per command segment, the tracking error of ours and the bundled
    policy, falls, and why it failed."""
    a, b = (p.get("bundled") or {}).get("segments") or [], (p.get("bundle") or {}).get("segments") or []
    segs = [{"cmd": x.get("cmd"), "bundled": x.get("err"), "ours": y.get("err")} for x, y in zip(a, b)]
    tol = p.get("tolerance_mps", 0.15)
    why = p.get("error") or (p.get("bundle") or {}).get("error")
    if not why and (p.get("bundle") or {}).get("fell"):
        why = "the trained policy fell"
    if not why:
        worse = [s for s in segs if s["ours"] is not None and s["bundled"] is not None and s["ours"] > s["bundled"] + tol]
        if worse:
            why = f"tracking error above the bundled policy + {tol} m/s on commands {[s['cmd'] for s in worse]}"
    terrain = None
    if p.get("terrain_bundle") is not None:
        def walk(r: dict[str, Any] | None) -> dict[str, Any] | None:
            if r is None:
                return None
            return {k: r.get(k) for k in ("reached", "reached_walks", "of", "fell", "max_x", "fell_at", "reached_t",
                                          "min_clearance", "error") if r.get(k) is not None}

        tb = p["terrain_bundle"]
        terrain = {"scene": p.get("scene"), "ours": walk(tb), "bundled": walk(p.get("terrain_bundled"))}
        if not why and tb.get("error"):
            why = tb["error"]
        elif not why and "terrain_ok" not in p:
            # an older gate also required the terrain crossing
            why = (f"the trained policy fell on the terrain at x={tb.get('fell_at')}" if tb.get("fell")
                   else None if tb.get("reached") else "the trained policy did not cross the terrain ("
                   + (f"{tb['reached_walks']} of {tb['of']} walks reached the far end; " if tb.get("of") else "")
                   + f"farthest x={tb.get('max_x')})")
    return {"ok": bool(p.get("ok")), "spec": p.get("spec"), "tolerance": tol, "segments": segs, "why": why,
            "wallS": p.get("wall_s"), **({"terrain": terrain} if terrain else {})}


def _step_s(t: dict[str, Any], ds: dict[str, Any]) -> float | None:
    """How far apart the model's actions are played: as for the published models trained on the same data, if any
    (so a fine-tune is run the way its reference models are), else one dataset frame."""
    hub = (ds.get("source") or {}).get("hub")
    try:
        models = catalog.load_catalog().get("models", [])
    except ApiError:                                  # no catalog reachable: one dataset frame
        return None
    for m in models:
        doc = m.get("doc") or {}
        if hub and hub in ((doc.get("training") or {}).get("datasets") or []) and t["robot"] in (doc.get("robots") or []):
            return (doc.get("inference") or {}).get("step_s")
    return None


def advance(store: RunStore, backend: TrainingBackend, training_id: str, desc: dict[str, Any] | None = None) -> dict[str, Any]:
    """Move an active training job on by what SageMaker reports for its current stage's job."""
    t = _get(store, training_id)
    if t.get("status") in TERMINAL or not t.get("stage") or t.get("status") == "waiting":
        return t
    stage = t["stage"]
    name = (t.get("stages") or {}).get(stage, {}).get("job") or job_name(training_id, stage)
    if desc is None or desc.get("TrainingJobName") != name:
        desc = backend.describe(name)
    if not desc:
        return t
    status = desc.get("TrainingJobStatus")
    if status in ("Completed", "Failed", "Stopped") and not desc.get("BillableTimeInSeconds"):
        desc = backend.describe(name) or desc         # an event carries no billing or timing: the job's own record does
    if status in ("Failed", "Stopped"):
        _job_failed(store, t, stage, desc)
    elif status == "Completed":
        _completed(store, backend, t, stage, desc)
    else:
        stages = dict(t.get("stages") or {})
        cur = stages.get(stage, {})
        transitions = desc.get("SecondaryStatusTransitions") or []
        msg = transitions[-1].get("StatusMessage") if transitions else None
        if stage != "stage" and _stuck_on_capacity(cur, desc, msg):
            return _move_stage(store, backend, t, stage, name, msg)
        if cur.get("secondaryStatus") != desc.get("SecondaryStatus") or cur.get("message") != msg:
            stages[stage] = {**cur, "secondaryStatus": desc.get("SecondaryStatus"), "message": msg}
            _set(store, training_id, {"stages": stages})
    return _get(store, training_id)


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


def _move_stage(store: RunStore, backend: TrainingBackend, t: dict[str, Any], stage: str, job: str,
                msg: str | None) -> dict[str, Any]:
    """Stop a stage's job that cannot get an instance and start the stage on the next instance type (design §5.11).
    With no other type to try, the job keeps waiting where it is."""
    cur = (t.get("stages") or {}).get(stage) or {}
    inst = cur.get("instanceType") or t["instanceType"]
    busy = _busy_types(store, but=t["trainingId"])
    if not [i for i in _chain(backend, t) if i != inst and i not in busy]:
        return t
    backend.stop(job)
    attempts = list(cur.get("attempts") or []) + [{"instanceType": inst, "job": job, "reason": (msg or "")[:300],
                                                    "at": _now_iso(), "stopped": True}]
    stages = {**(t.get("stages") or {}), stage: {**cur, "attempts": attempts}}
    t = {**t, "stages": stages}
    print(f"[trainings] {t['trainingId']} {stage}: no {inst} capacity after {CAPACITY_FALLBACK_S}s; moving", flush=True)
    return _start(store, backend, t, stage, skip=(inst,), busy=busy)


# ----------------------------------------------------------------------------- the demo clip, on demand

DEMO_MAX_RUNTIME_S = 40 * 60
DEMO_MAX_MOVES = 3                    # a demo job moved to another instance type this many times stays where it is
DEMO_MAX_ATTEMPTS_KEPT = 10


def _media_root(tid: str, recipe: str) -> str:
    return f"{checkpoint_prefix(tid, 'train')}{recipe}/media/"


def _demo_spec(backend: TrainingBackend, t: dict[str, Any], inst: str, attempt: int) -> dict[str, Any]:
    """The job that renders a clip for a finished Sprout training: the training's own hyperparameters (its plugin and overrides, so a
    checkpoint of its own algorithm loads) with ``demo=true``, its newest checkpoint in S3, and the media folder it leaves the clip in."""
    cfg = backend.config()
    bucket = cfg["bucket"]
    image = backend.rl_image_uri()
    if not image:
        raise RuntimeError("the RL training image is not built yet (infrastructure/scripts/build_images.sh with IMAGES=rl)")
    tid, recipe = t["trainingId"], t["recipe"]
    hps = _rl_hps({**t, "resumeFrom": None, "initFrom": None, "spot": False}, smoke=False, bucket=bucket,
                  publish_s3=f"s3://{bucket}/{checkpoint_prefix(tid, 'train')}{recipe}/published/")
    hps.update(demo="true", stage="demo", media="false",
               checkpoint_s3=f"s3://{bucket}/{checkpoint_prefix(tid, 'train')}{recipe}/logs/",
               media_s3=f"s3://{bucket}/{_media_root(tid, recipe)}")
    for k in ("resume_s3", "sync_every_s", "train_wall_s", "video"):
        hps.pop(k, None)
    return {
        "TrainingJobName": job_name(tid, "demo", attempt),
        "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File"},
        "RoleArn": cfg["roleArn"], "HyperParameters": hps,
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/{training_s3_prefix(tid)}demo/output/"},
        "ResourceConfig": {"InstanceType": inst, "InstanceCount": 1, "VolumeSizeInGB": int(cfg.get("volumeGb") or 100)},
        "StoppingCondition": {"MaxRuntimeInSeconds": DEMO_MAX_RUNTIME_S},
        "EnableNetworkIsolation": False, "ProfilerConfig": {"DisableProfiler": True},
        "Environment": {"PYTHONUNBUFFERED": "1", **solution_user_agent.job_environment()},
        "Tags": [{"Key": "project", "Value": "robots-sim"}, {"Key": "robots-sim:trainingId", "Value": tid},
                 {"Key": "robots-sim:stage", "Value": "demo"}, {"Key": "robots-sim:kind", "Value": "rl"}],
    }


def _create_demo_job(backend: TrainingBackend, t: dict[str, Any], inst: str, attempt: int) -> tuple[str, int, Exception | None]:
    """Create the demo job under the first free name from ``attempt`` on: a name that belongs to a finished job (an earlier try) is
    skipped, a name that belongs to a job still running means the same request already started it. Returns (name, attempt, error)."""
    for _ in range(100):
        name = job_name(t["trainingId"], "demo", attempt)
        try:
            backend.create_job(_demo_spec(backend, t, inst, attempt))
            return name, attempt, None
        except JobExists:
            d = backend.describe(name)
            if d and d.get("TrainingJobStatus") in ("Completed", "Failed", "Stopped"):
                attempt += 1
                continue
            return name, attempt, None
        except Exception as e:  # noqa: BLE001 - the caller decides: capacity, a race, or a real failure
            return name, attempt, e
    raise RuntimeError(f"no free name for the demo job of {t['trainingId']}")


def _start_demo(store: RunStore, backend: TrainingBackend, t: dict[str, Any], *, user: str | None = None,
                skip: tuple[str, ...] = ()) -> dict[str, Any]:
    """Start (or restart on another instance type) the demo job of a finished training; it waits when every type it can use is busy."""
    tid = t["trainingId"]
    prev = dict(t.get("demo") or {})
    attempts = list(prev.get("attempts") or [])
    attempt = max(int(prev.get("attempt") or 0) + 1 if prev.get("job") else 1, len(attempts) + 1)
    busy = _busy_types(store, but=tid)
    for inst in [i for i in _chain(backend, t) if i not in skip and i not in busy]:
        name, attempt, err = _create_demo_job(backend, t, inst, attempt)
        if err is not None:
            try:
                exists = backend.describe(name) is not None
            except Exception:  # noqa: BLE001
                exists = False
            if not exists:
                if capacity_error(str(err)):
                    attempts.append({"instanceType": inst, "job": name, "reason": str(err)[:300], "at": _now_iso()})
                    attempt += 1
                    continue
                _set(store, tid, {"demo": {**prev, "status": "failed", "job": name, "instanceType": inst, "attempt": attempt,
                                           "attempts": attempts[-DEMO_MAX_ATTEMPTS_KEPT:],
                                           "failureReason": f"could not start the demo job: {err}"[:500], "endedAt": _now_iso()}})
                return _get(store, tid)
        # startedAt is this job's: the capacity fallback measures how long THIS job has waited for an instance
        _set(store, tid, {"demo": {"status": "running", "job": name, "instanceType": inst, "attempt": attempt,
                                   "startedAt": _now_iso(), "requestedAt": prev.get("requestedAt") or _now_iso(),
                                   "requestedBy": user or prev.get("requestedBy"),
                                   **({"attempts": attempts[-DEMO_MAX_ATTEMPTS_KEPT:]} if attempts else {})}})
        return _get(store, tid)
    why = "; ".join(f"{a['instanceType']}: {a['reason'][:120]}" for a in attempts[-3:]) or \
        f"every instance type it can use is busy ({sorted(busy & set(_chain(backend, t)))})"
    _set(store, tid, {"demo": {**prev, "status": "waiting", "job": None, "attempts": attempts[-DEMO_MAX_ATTEMPTS_KEPT:],
                               "attempt": attempt - 1 if attempts else 0,
                               "waitingReason": why[:500], "requestedBy": user or prev.get("requestedBy"),
                               "requestedAt": prev.get("requestedAt") or _now_iso()}})
    return _get(store, tid)


def start_demo(store: RunStore, backend: TrainingBackend, training_id: str, *, user: str, force: bool = False) -> dict[str, Any]:
    """``POST /v1/trainings/{id}/demo``: render the demo clip of a finished Sprout training, the same result ``video: true`` gives at
    training time, but afterwards and for a training with a plugin. The training itself is not touched."""
    t = _get(store, training_id)
    r = RL_RECIPES.get(t["recipe"]) or {}
    if r.get("trainer") != "fauna_lab":
        raise ApiError(400, f"recipe {t['recipe']} records its own reel; a demo clip is for the Sprout recipes")
    if t.get("status") != "succeeded":
        raise ApiError(409, f"training job {training_id} is {t.get('status')}: a demo needs a finished, successful training")
    demo = t.get("demo") or {}
    if demo.get("status") in ("running", "waiting"):
        raise ApiError(409, f"a demo is already being recorded for {training_id} ({demo['status']})")
    if ((t.get("media") or {}).get("videos") or {}).get("final") and not force:
        raise ApiError(409, f"training job {training_id} has a demo clip already (send force: true to record it again)")
    if backend.mode != "live":
        raise ApiError(400, "recording a demo needs a live deployment")
    fresh = {k: v for k, v in demo.items() if k in ("attempt", "job")}          # a new request: no earlier attempts, no earlier clock
    return _public(_start_demo(store, backend, {**t, "demo": fresh or None}, user=user), backend)


def advance_demo(store: RunStore, backend: TrainingBackend, training_id: str,
                 desc: dict[str, Any] | None = None) -> dict[str, Any]:
    """Move a training's demo job on by what SageMaker reports. A failed demo never changes the training's own status."""
    t = _get(store, training_id)
    demo = t.get("demo") or {}
    if demo.get("status") == "waiting":
        return _start_demo(store, backend, t) if _chain_free(store, backend, t) else t
    if demo.get("status") != "running" or not demo.get("job"):
        return t
    name = demo["job"]
    if desc is None or desc.get("TrainingJobName") != name:
        desc = backend.describe(name)
    if not desc:
        return t
    status = desc.get("TrainingJobStatus")
    if status in ("Completed", "Failed", "Stopped") and not desc.get("BillableTimeInSeconds"):
        desc = backend.describe(name) or desc
    ended = {"endedAt": _now_iso(), "billableSeconds": desc.get("BillableTimeInSeconds")}
    if status in ("Failed", "Stopped"):
        reason = desc.get("FailureReason") or f"the demo job ended {status} ({desc.get('SecondaryStatus')})"
        _set(store, training_id, {"demo": {**demo, **ended, "status": "failed", "failureReason": reason[:500]}})
    elif status == "Completed":
        res = backend.read_json(_media_root(training_id, t["recipe"]) + "demo.json") or {}
        if res.get("ok") and res.get("video"):
            media = dict(t.get("media") or {})
            media.setdefault("reel", [])
            media.setdefault("errors", [])
            media.setdefault("reference", None)
            media["prefix"] = f"{checkpoint_prefix(training_id, 'train')}{t['recipe']}/"
            media["videos"] = {**(media.get("videos") or {}), "final": res["video"]}
            _set(store, training_id, {"media": media, "demo": {
                **demo, **ended, "status": "succeeded",
                **({"movedM": res["moved_m"]} if res.get("moved_m") is not None else {}),
                **({"note": "; ".join(res["errors"])[:500]} if res.get("errors") else {})}})
        else:
            why = "; ".join(res.get("errors") or []) or "the demo job wrote no result"
            _set(store, training_id, {"demo": {**demo, **ended, "status": "failed", "failureReason": why[:500]}})
    else:
        msg = ((desc.get("SecondaryStatusTransitions") or [{}])[-1] or {}).get("StatusMessage")
        if len(demo.get("attempts") or []) < DEMO_MAX_MOVES and _stuck_on_capacity(demo, desc, msg) and \
                [i for i in _chain(backend, t) if i != demo.get("instanceType") and i not in _busy_types(store, but=training_id)]:
            backend.stop(name)
            attempts = list(demo.get("attempts") or []) + [{"instanceType": demo.get("instanceType"), "job": name,
                                                            "reason": (msg or "")[:300], "at": _now_iso(), "stopped": True}]
            return _start_demo(store, backend, {**t, "demo": {**demo, "attempts": attempts}}, skip=(demo.get("instanceType"),))
        if demo.get("secondaryStatus") != desc.get("SecondaryStatus") or demo.get("message") != msg:
            _set(store, training_id, {"demo": {**demo, "secondaryStatus": desc.get("SecondaryStatus"), "message": msg}})
    return _get(store, training_id)


def _chain_free(store: RunStore, backend: TrainingBackend, t: dict[str, Any]) -> bool:
    busy = _busy_types(store, but=t["trainingId"])
    return any(i not in busy for i in _chain(backend, t))


def on_job_event(store: RunStore, backend: TrainingBackend, event: dict[str, Any]) -> dict[str, Any]:
    """EventBridge "SageMaker Training Job State Change" -> advance the training job the job belongs to."""
    detail = event.get("detail") or {}
    parsed = parse_job_name(detail.get("TrainingJobName", ""))
    if not parsed:
        return {"ignored": "not a robots-sim training job"}
    tid, stage = parsed
    if stage == "demo":                           # a clip rendered on demand: the training itself is finished and stays so
        try:
            d = advance_demo(store, backend, tid, detail if detail.get("TrainingJobStatus") else None).get("demo") or {}
        except TrainingNotFound:
            return {"ignored": "training job unknown (deleted?)", "trainingId": tid}
        started = start_waiting(store, backend)
        return {"trainingId": tid, "stage": "demo", "status": d.get("status"), **({"started": started} if started else {})}
    try:
        t = advance(store, backend, tid, detail if detail.get("TrainingJobStatus") else None)
    except TrainingNotFound:
        return {"ignored": "training job unknown (deleted?)", "trainingId": tid}
    started = start_waiting(store, backend) if t.get("status") in TERMINAL else []
    return {"trainingId": tid, "stage": t.get("stage"), "status": t.get("status"), **({"started": started} if started else {})}


# ----------------------------------------------------------------------------- operations


def estimate_training(t: dict[str, Any]) -> dict[str, Any] | None:
    """What a caller reserves before the job runs: the recipe's estimated hours (a component trainer, whose speed is
    unknown, at its time limit: an upper bound) plus the base-weights staging of a recipe not staged yet."""
    from robots_sim_contracts.pricing import training_estimate

    hours = t.get("estimatedHours")
    if hours is None and t.get("recipe") == ct.RECIPE:
        hours = ct.MAX_RUNTIME_S / 3600
    rates = [v for v in ((RECIPES.get(t.get("recipe") or "") or {}).get("step_rate") or {}).values() if v]
    if hours is None and rates and t.get("steps"):
        # no rate measured on this GPU: the recipe's slowest measured one (the newer GPUs are faster), an upper bound
        hours = estimate_hours(t["recipe"], t.get("instanceType") or "", int(t["steps"]), step_rate=min(rates))
    return training_estimate(instance_type=t.get("instanceType"), hours=hours,
                             stage_hours=0.25 if t.get("recipe") != ct.RECIPE and not is_rl(t.get("recipe") or "") else 0.0)


def create_training(store: RunStore, backend: TrainingBackend, payload: Any, *, user: str) -> dict[str, Any]:
    req = _validate(store, backend, payload)
    active = [x for x in store.list_items(TRAINING_ITEM) if x.get("status") not in TERMINAL]
    if len(active) >= MAX_ACTIVE:
        raise ApiError(429, f"{len(active)} training jobs are active (at most {MAX_ACTIVE}); try again when one has finished")
    tid = time.strftime("%Y%m%d-%H%M%S-", time.gmtime()) + uuid.uuid4().hex[:6]
    now = _now_iso()
    item = {"runId": _key(tid), "itemId": TRAINING_ITEM, "trainingId": tid, **req, "status": "queued", "stage": None,
            "stages": {}, "mode": backend.mode, "createdAt": now, "updatedAt": now, "createdBy": user,
            "prefix": training_s3_prefix(tid)}
    item["estimate"] = estimate_training(item)
    store.put(item)
    t = _get(store, tid)
    if backend.mode != "live":
        _set(store, tid, {"status": "failed", "finishedAt": now,
                          "failureReason": "stub: no training stack on this deployment (deploy RobotsSimTraining)"})
        return _public(_get(store, tid), backend)
    if req["recipe"] == ct.RECIPE:
        first = "train"
    elif is_rl(req["recipe"]):
        first = "smoke" if req["smoke"] else "train"
    else:
        first = "smoke" if _staged(backend, req["recipe"]) else "stage"
        if first == "smoke" and not req["smoke"]:
            first = "train"
    return _public(_start(store, backend, t, first), backend)


def create_sweep(store: RunStore, backend: TrainingBackend, payload: Any, *, user: str) -> dict[str, Any]:
    """A sweep (design §5.11): several RL training jobs of one recipe that differ only in their seed and/or the
    allowed hyperparameters. ``{recipe, modelName (a prefix), base: {...a training request...}, seeds: [..],
    grid: {"agent.algorithm.learning_rate": [3e-4, 1e-3], ...}}`` -> one training per combination, named
    ``<prefix>_<n>``. They wait (status ``waiting``) and start one at a time per instance type as the quota frees up
    (``start_waiting``); each is an ordinary training job with its own smoke test and model."""
    import itertools

    recipe = str((payload or {}).get("recipe") or "") if isinstance(payload, dict) else ""
    if recipe not in RL_RECIPES and recipe not in RECIPES:
        raise ApiError(400, "a sweep needs a 'recipe'")
    rl = is_rl(recipe)
    seeds = payload.get("seeds") or [None]
    grid = payload.get("grid") or {}
    if not rl:
        # a fine-tuning sweep varies the request's own settings (design §5.11): the trainer's seed is fixed
        if payload.get("seeds") or set(grid) - SFT_SWEEP_KEYS:
            raise ApiError(400, f"a fine-tuning sweep varies {sorted(SFT_SWEEP_KEYS)} only (no seeds)")
    if not isinstance(seeds, list) or not isinstance(grid, dict) or not all(isinstance(v, list) and v for v in grid.values()):
        raise ApiError(400, "'seeds' must be a list and 'grid' an object of non-empty lists")
    combos = [(seed, dict(zip(grid, vals))) for seed in seeds for vals in itertools.product(*grid.values())]
    if not 1 <= len(combos) <= MAX_SWEEP:
        raise ApiError(400, f"a sweep has {len(combos)} combinations; at most {MAX_SWEEP}")
    prefix = str(payload.get("modelName") or "").strip()
    base = {k: v for k, v in payload.items() if k not in ("seeds", "grid", "modelName")}
    reqs = []
    for n, (seed, hp) in enumerate(combos, 1):
        if rl:
            body = {**base, "modelName": f"{prefix}_{n}", "hyperparameters": {**(base.get("hyperparameters") or {}), **hp},
                    **({"seed": seed} if seed is not None else {})}
        else:
            body = {**base, "modelName": f"{prefix}_{n}", **hp}
        reqs.append(_validate(store, backend, body))          # all or nothing: every combination is valid first
    sweep = time.strftime("%Y%m%d-%H%M%S-", time.gmtime()) + uuid.uuid4().hex[:4]
    now = _now_iso()
    for n, req in enumerate(reqs, 1):
        tid = f"{sweep}-{n:02d}"
        store.put({"runId": _key(tid), "itemId": TRAINING_ITEM, "trainingId": tid, **req, "status": "waiting",
                   "stage": None, "stages": {}, "mode": backend.mode, "createdAt": now, "updatedAt": now,
                   "createdBy": user, "prefix": training_s3_prefix(tid), "sweepId": sweep, "sweepIndex": n})
    start_waiting(store, backend)
    return {"sweepId": sweep, "trainings": [_public(_get(store, f"{sweep}-{n:02d}"), backend) for n in range(1, len(reqs) + 1)]}


def start_waiting(store: RunStore, backend: TrainingBackend) -> list[str]:
    """Start waiting training jobs (oldest first) on an instance type no active job holds: the account's quota is one
    instance per type, so a second job of a type would fail with ResourceLimitExceeded. A waiting job tries its
    preferred type, then the recipe's fallbacks (design §5.11); it stays waiting if none is free."""
    if backend.mode != "live":
        return []
    items = [to_json_safe(i) for i in store.list_items(TRAINING_ITEM)]
    busy = {i.get("instanceType") for i in items if i.get("status") in ("queued", "running")}
    started = []
    for t in sorted((i for i in items if i.get("status") == "waiting"), key=lambda i: i["trainingId"]):
        if t.get("stopRequested"):
            continue
        if all(i in busy for i in _chain(backend, t)):
            continue
        stage = t.get("waitingStage") or ("smoke" if t.get("smoke", True) else "train")
        if not t.get("waitingStage") and not is_rl(t["recipe"]) and not _staged(backend, t["recipe"]):
            stage = "stage"                  # a fine-tuning job copies the base weights first (as create_training does)
        after = _start(store, backend, t, stage, busy=busy)
        if after.get("status") == "running":
            busy.add(after.get("instanceType"))
            started.append(t["trainingId"])
    for t in sorted((i for i in items if (i.get("demo") or {}).get("status") == "waiting"), key=lambda i: i["trainingId"]):
        if all(i in busy for i in _chain(backend, t)):
            continue
        after = _start_demo(store, backend, t)
        if (after.get("demo") or {}).get("status") == "running":
            busy.add(after["demo"].get("instanceType"))
            started.append(t["trainingId"])
    return started


SHIPPED_KEYS = ("episodes", "tracking_score", "fall_rate", "rms_lin", "rms_ang", "peak_current_a", "action_rate")


def _shipped_reference(store: RunStore, t: dict[str, Any], media: dict[str, Any]) -> dict[str, Any]:
    """A Sprout training's evaluation beside Fauna's shipped policy of the same family (the ``<recipe>_example`` training), when
    both were scored by the same harness (episodes, seed, terrain): the result page's reference column."""
    r = RL_RECIPES[t["recipe"]]
    ev = media.get("evaluation") or {}
    if r.get("trainer") != "fauna_lab" or r.get("import_checkpoint") or not (ev.get("ours") or {}).get("tracking_score"):
        return media
    shipped = [x for x in store.list_items(TRAINING_ITEM)
               if x.get("recipe") == f"{t['recipe']}_example" and x.get("status") == "succeeded"]
    if not shipped:
        return media
    src = max(shipped, key=lambda x: x.get("finishedAt", ""))
    sev = ((src.get("media") or {}).get("evaluation") or {})
    same = (sev.get("seed"), (sev.get("ours") or {}).get("episodes")) == (ev.get("seed"), (ev["ours"]).get("episodes"))
    if not same or (sev.get("harness") or {}) != (ev.get("harness") or {}):
        return media
    ref = {k: sev["ours"][k] for k in SHIPPED_KEYS if k in sev["ours"]}
    note = f"Fauna's shipped policy ({RL_RECIPES[src['recipe']].get('imported_iterations')} iterations), model {src.get('modelName')}"
    return {**media, "reference": {"kind": "shipped", "available": True, "note": note},
            "evaluation": {**ev, "reference": ref}}


def _media_urls(media: dict[str, Any] | None, backend: TrainingBackend) -> dict[str, Any] | None:
    """Presigned links to a job's demo media (reel, clips, reference), keyed like ``media.videos``."""
    if not media or not media.get("prefix"):
        return None
    pre = media["prefix"]
    vids = media.get("videos") or {}
    urls: dict[str, Any] = {}
    for k, v in vids.items():
        urls[k] = [backend.presign(pre + x) for x in v] if isinstance(v, list) else backend.presign(pre + v)
    urls["reel_clips"] = [backend.presign(pre + e["clip"]) if e.get("clip") else None for e in media.get("reel") or []]
    return urls


def _public(t: dict[str, Any], backend: TrainingBackend) -> dict[str, Any]:
    out = {k: v for k, v in t.items() if k not in ("runId", "itemId")}
    if not isinstance(out.get("controlStacks"), list):                 # recipe-component jobs written without it
        out["controlStacks"] = ["component"] if out.get("kind") == "component" else []
    if out.get("kind") == "component":
        out.setdefault("policyType", "component")
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "eu-west-2"
    for stage, s in (out.get("stages") or {}).items():
        job = s.get("job")
        if job:
            s["consoleUrl"] = f"https://{region}.console.aws.amazon.com/sagemaker/home?region={region}#/jobs/{job}"
            s["logsUrl"] = (f"https://{region}.console.aws.amazon.com/cloudwatch/home?region={region}#logsV2:log-groups/"
                            f"log-group/$252Faws$252Fsagemaker$252FTrainingJobs$3FlogStreamNameFilter$3D{job}")
    demo = t.get("demo") or {}
    out["cost"] = training_cost({**t, "stages": {**(t.get("stages") or {}), **({"demo": demo} if demo.get("instanceType") else {})}})
    for holder in (out, out.get("smokeResult") or {}):
        if holder.get("media"):
            holder["media"] = {**holder["media"], "urls": _media_urls(holder["media"], backend)}
    return out


def list_trainings(store: RunStore, backend: TrainingBackend, limit: int = 50) -> list[dict[str, Any]]:
    try:
        start_waiting(store, backend)              # a missed event must not leave a sweep waiting for ever
    except Exception as e:  # noqa: BLE001
        print(f"[trainings] start_waiting: {e!r}", flush=True)
    items = sorted((to_json_safe(i) for i in store.list_items(TRAINING_ITEM)), key=lambda i: i.get("createdAt", ""),
                   reverse=True)[:limit]
    return [_public(i, backend) for i in items]


def describe_training(store: RunStore, backend: TrainingBackend, training_id: str) -> dict[str, Any]:
    t = _get(store, training_id)
    if t.get("status") not in TERMINAL and backend.mode == "live":
        try:
            t = advance(store, backend, training_id)
        except Exception as e:  # noqa: BLE001 - reading must not fail because SageMaker could not be asked
            print(f"[trainings] advance {training_id}: {e!r}", flush=True)
    if (t.get("demo") or {}).get("status") in ("running", "waiting") and backend.mode == "live":
        try:
            t = advance_demo(store, backend, training_id)
        except Exception as e:  # noqa: BLE001
            print(f"[trainings] advance demo {training_id}: {e!r}", flush=True)
    return _public(t, backend)


def cancel_training(store: RunStore, backend: TrainingBackend, training_id: str, *, user: str) -> dict[str, Any]:
    t = _get(store, training_id)
    if t.get("status") in TERMINAL:
        raise ApiError(409, f"training job {training_id} has already {t.get('status')}")
    _set(store, training_id, {"stopRequested": True, "stopRequestedBy": user})
    job = (t.get("stages") or {}).get(t.get("stage") or "", {}).get("job")
    if job and t.get("status") != "waiting":
        backend.stop(job)
    else:
        _set(store, training_id, {"status": "cancelled", "finishedAt": _now_iso()})
    return _public(_get(store, training_id), backend)


def delete_training(store: RunStore, artifacts: ArtifactStore, training_id: str) -> dict[str, Any]:
    """Delete a finished training job: its checkpoints, outputs and the model it produced (the dataset is kept)."""
    t = _get(store, training_id)
    if t.get("status") not in TERMINAL:
        raise ApiError(409, "the training job is still active: cancel it first")
    objects = artifacts.delete_prefix(t.get("prefix") or training_s3_prefix(training_id))
    n = store.delete_run(_key(training_id))
    catalog.invalidate()
    return {"trainingId": training_id, "deleted": True, "objects": objects, "items": n,
            "model": (t.get("model") or {}).get("name")}


def _stage_of(t: dict[str, Any], stage: str | None) -> str:
    if stage:
        if stage not in ("stage", "smoke", "train"):
            raise ApiError(400, "'stage' must be stage, smoke or train")
        return stage
    return t.get("stage") or next((s for s in ("train", "smoke", "stage") if (t.get("stages") or {}).get(s)), "train")


def monitor_training(store: RunStore, backend: TrainingBackend, training_id: str, stage: str | None = None) -> dict[str, Any]:
    from .training_monitor import monitor

    t = _get(store, training_id)
    stage = _stage_of(t, stage)
    ds = (_dataset(store, t["datasetId"]) if t.get("datasetId") else None) or {}
    joints = list((ds.get("summary") or {}).get("action") or [])
    view = monitor(t, stage, backend, joints)
    p = view.get("progress")
    if p and stage == t.get("stage") and t.get("status") not in TERMINAL:
        # a snapshot on the item: the list shows progress without asking CloudWatch for every row
        _set(store, training_id, {"progress": {"stage": stage, **{k: p.get(k) for k in ("step", "total", "pct", "rate", "etaS")},
                                               "at": _now_iso()}})
    return view


def training_logs(store: RunStore, backend: TrainingBackend, training_id: str, stage: str | None, limit: int) -> dict[str, Any]:
    from .training_monitor import tail

    t = _get(store, training_id)
    stage = _stage_of(t, stage)
    job = ((t.get("stages") or {}).get(stage) or {}).get("job")
    lines = tail(backend, job, limit) if job else []
    return {"stage": stage, "job": job, "lines": lines, **({"logsUrl": _public(t, backend)["stages"][stage]["logsUrl"]}
                                                          if job else {})}


def register_routes(router: Router, store: RunStore, backend: TrainingBackend, artifacts: ArtifactStore,
                    prefix: str = "/v1") -> None:
    def _nf(fn):
        def wrapped(req: Request):
            try:
                return fn(req)
            except TrainingNotFound:
                raise ApiError(404, "training job not found")
        return wrapped

    router.add("GET", f"{prefix}/training/recipes", lambda req: {"items": recipes_view(backend), "mode": backend.mode})
    router.add("POST", f"{prefix}/trainings", lambda req: (202, create_training(store, backend, req.body, user=req.user)))
    router.add("POST", f"{prefix}/training-sweeps", lambda req: (202, create_sweep(store, backend, req.body, user=req.user)))
    router.add("GET", f"{prefix}/trainings",
               lambda req: {"items": list_trainings(store, backend, min(int(req.query.get("limit", 50)), 200))})
    router.add("GET", f"{prefix}/trainings/{{trainingId}}",
               _nf(lambda req: describe_training(store, backend, req.path_params["trainingId"])))
    router.add("GET", f"{prefix}/trainings/{{trainingId}}/monitor",
               _nf(lambda req: monitor_training(store, backend, req.path_params["trainingId"], req.query.get("stage"))))
    router.add("GET", f"{prefix}/trainings/{{trainingId}}/logs",
               _nf(lambda req: training_logs(store, backend, req.path_params["trainingId"], req.query.get("stage"),
                                             max(1, min(int(req.query.get("limit", 200)), 2000)))))
    router.add("POST", f"{prefix}/trainings/{{trainingId}}/cancel",
               _nf(lambda req: cancel_training(store, backend, req.path_params["trainingId"], user=req.user)))
    router.add("POST", f"{prefix}/trainings/{{trainingId}}/demo",
               _nf(lambda req: (202, start_demo(store, backend, req.path_params["trainingId"], user=req.user,
                                                force=bool((req.body or {}).get("force"))))))
    router.add("DELETE", f"{prefix}/trainings/{{trainingId}}",
               _nf(lambda req: delete_training(store, artifacts, req.path_params["trainingId"])))


__all__ = ["create_training", "advance", "on_job_event", "trained_models", "SageMakerBackend", "StubTrainingBackend",
           "TrainingBackend", "JobExists"]
