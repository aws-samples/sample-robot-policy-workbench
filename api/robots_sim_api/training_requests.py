"""The checks of a training request (``POST /v1/trainings``, trainings.py): recipe, dataset, instance, licence, and the RL
options each trainer supports (robots_sim_contracts.trainers).
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

from robots_sim_contracts import trainers
from robots_sim_contracts.packages import model_fits
from robots_sim_contracts.pricing import hourly
from robots_sim_contracts.training import (OverrideError, sft_overrides, INSTANCES, MAX_BATCH, MAX_RL_ENVS,
                                           MAX_RL_ITERATIONS, MAX_STEPS, NAME_RE, RECIPES, RL_RECIPES, gpus,
                                           rl_estimate_hours, rl_overrides, SMOKE_STEPS, TRAINING_ITEM, dataset_fit,
                                           estimate_hours)

from . import catalog
from . import component_training as ct
from .router import ApiError
from .runs import TERMINAL, RunStore
from .training_store import TrainingBackend, TrainingNotFound, _dataset, _get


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
                    # what the recipe's trainer supports (robots_sim_contracts.trainers), and the engine its plugins name
                    "trainer": trainers.trainer(r), "capabilities": sorted(trainers.capabilities(r)),
                    "pluginEngine": trainers.plugin_engine(r),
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


def _rl_init_from(store: RunStore, name: Any, recipe: str, r: dict[str, Any]) -> dict[str, Any]:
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
        if not trainers.supports(r, "resume"):
            raise ApiError(400, trainers.refusal(recipe, "resumeFrom"))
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
    if wall is not None and not trainers.supports(r, "wall_clock_cut"):
        raise ApiError(400, trainers.refusal(recipe, "trainWallMin"))
    if wall is not None and (isinstance(wall, bool) or not isinstance(wall, int) or not 5 <= wall <= 720):
        raise ApiError(400, "'trainWallMin' is an integer number of minutes in [5, 720]: the training is cut at that "
                            "wall-clock time and its newest checkpoint is exported")
    if spot and not trainers.supports(r, "spot"):
        raise ApiError(400, trainers.refusal(recipe, "spot"))
    if spot and (payload.get("resumeFrom") or payload.get("initFrom")) and not trainers.supports(r, "spot_with_resume"):
        raise ApiError(400, "'spot' with 'resumeFrom' or 'initFrom' (a restart would resume from the wrong checkpoint): "
                            "drop one of them")
    init = None
    if payload.get("initFrom") is not None:
        if not trainers.supports(r, "init_from"):
            raise ApiError(400, trainers.refusal(recipe, "initFrom"))
        if resume:
            raise ApiError(400, "'initFrom' and 'resumeFrom' together: choose one (resumeFrom: the total of iterations; "
                                "initFrom: this many more, from a model)")
        init = _rl_init_from(store, payload["initFrom"], recipe, r)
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
        # a plugin of the recipe's trainer (levels 3 to 5 of the search space): a pushed bundle of kind recipe whose engine is
        # the trainer's plugin engine
        if not trainers.supports(r, "plugins"):
            raise ApiError(400, trainers.refusal(recipe, "component"))
        from .runs import resolve_component
        plugin = resolve_component(_BackendText(backend), payload["component"], str(r["robot"]))
        engine = trainers.plugin_engine(r)
        if plugin["kind"] != "recipe" or plugin.get("engine") != engine:
            raise ApiError(400, f"component {plugin['name']!r} is not a {engine} recipe (kind recipe, engine {engine})")
    arm = payload.get("armAction")
    if arm is not None and arm not in (r.get("arm_actions") or []):
        raise ApiError(400, f"'armAction' must be one of {r.get('arm_actions') or []} for recipe {recipe}")
    level = payload.get("randomisation")
    if level is not None and (isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 <= level <= 2):
        raise ApiError(400, "'randomisation' must be a level in [0, 2] (the task's robustness randomisation, design §5.7)")
    video = payload.get("video", False)
    if not isinstance(video, bool):
        raise ApiError(400, "'video' must be a boolean")
    if video and not trainers.supports(r, "clip"):
        raise ApiError(400, trainers.refusal(recipe, "video"))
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
