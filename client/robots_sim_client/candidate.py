"""The candidate of an experiment: what is evaluated and, optionally, how it is trained first.

``experiment.yaml`` names it inline (``candidate: {controller, model, ...}``) or as a file of the project
(``candidate: candidate.yaml``), so the harness can be read-only while the candidate is the agent's to change:

    model: smolvla_pickorange_15k          # a catalog model, one imported from the Hub, or one trained earlier
    controller: smolvla                    # default: the first control stack that runs the trained model
    inference: {action_steps: 25, instruction: "Grab orange and place into plate"}   # run params ACTION_STEPS, INSTRUCTION
    params: {ENGINE_HOST: gpu}
    training:                              # optional: train first, then evaluate the trained model
      recipe: smolvla_base
      initFrom: smolvla_pickorange_15k     # fine-tune this checkpoint instead of the recipe's base
      dataset: {mix: [{dataset: <id>}, {dataset: <id>, episodes: 20}]}   # or a dataset id
      steps: 20000
      learningRate: 5.0e-5               # optional method knobs: learningRate, weightDecay, imageAugmentation,
      imageAugmentation: true            #   freezeVisionEncoder (SmolVLA), chunkSize (smolvla, act, diffusion), seed
      acceptLicence: true

An RL training (a reinforcement-learning recipe such as ``fauna_sprout_walk``) has no dataset. It names the recipe, a
compute size, overrides of the environment (``overrides``, paths relative to the
env cfg) and of the runner and algorithm (``agent``, paths relative to the runner cfg); every path is checked against the
recipe's allowlist (``GET /v1/training/recipes``):

    training:
      recipe: fauna_sprout_walk
      seed: 42
      iterations: 3000                     # numEnvs, instanceType, smoke: optional
      overrides: {rewards.foot_clearance.weight: 2.0, events.push_robot.params.velocity_range.x: [-0.5, 0.5]}
      agent: {algorithm.lam: 0.95, actor_critic.critic.mlp_hidden_dims: [512, 256, 128]}
      acceptLicence: true

A training is cached by the hash of its block (with the dataset resolved), a mixture by the hash of its sources: a
repeated configuration neither trains nor mixes again once it has succeeded (or while it runs). A failed one is not
kept: the next experiment with the same block tries again. The cache lives in the experiment store with the results.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

import yaml

from robots_sim_contracts import training as _training

from .api import Client, RsError

TRAINING_KEYS = {"recipe", "dataset", "initFrom", "steps", "batchSize", "datasetEpisodes", "instanceType", "acceptLicence",
                 "spot", "smoke",
                 # method knobs (validated by the platform per recipe: contracts training.sft_overrides)
                 "learningRate", "weightDecay", "imageAugmentation", "freezeVisionEncoder", "chunkSize", "seed"}
# an RL training (no dataset): compute and the allowlisted overrides of the environment and of the runner
RL_TRAINING_KEYS = {"recipe", "seed", "iterations", "numEnvs", "instanceType", "acceptLicence", "smoke", "overrides", "agent",
                    "component", "componentParams", "trainWallMin",   # component: a folder of the project (a plugin of fauna-lab's trainer)
                    "initFrom", "resumeFrom", "video"}                # continue a model / a training (a Sprout recipe); a clip of the walk
INFRA_MARKERS = ("capacity", "insufficient", "resourcelimitexceeded", "throttl", "internal error", "internalservererror")


class CandidateError(Exception):
    """The candidate is malformed (the agent's to fix)."""


def load_candidate(project: Path, spec: dict[str, Any]) -> dict[str, Any]:
    cand = spec["candidate"]
    if isinstance(cand, str):
        f = (project / cand).resolve()
        if not f.is_relative_to(project.resolve()) or not f.exists():
            raise CandidateError(f"candidate file {cand!r} not found in the project")
        cand = yaml.safe_load(f.read_text()) or {}
    if not isinstance(cand, dict):
        raise CandidateError("the candidate must be a mapping")
    if not (cand.get("controller") or cand.get("model") or cand.get("component") or cand.get("training")):
        raise CandidateError("the candidate needs a controller, a model, a component or a training block")
    t = cand.get("training")
    if isinstance(t, dict) and t.get("recipe") and _training.is_rl(str(t["recipe"])):
        _check_rl_training(t)
        if cand.get("component"):
            raise CandidateError("a candidate either trains a model or runs a component, not both")
    elif t is not None:
        if not isinstance(t, dict) or not t.get("recipe") or not t.get("dataset"):
            raise CandidateError("training: needs at least 'recipe' and 'dataset'")
        unknown = sorted(set(t) - TRAINING_KEYS)
        if unknown:
            raise CandidateError(f"training: unknown keys {unknown} (allowed: {sorted(TRAINING_KEYS)})")
        if cand.get("component"):
            raise CandidateError("a candidate either trains a model or runs a component, not both")
    inf = cand.get("inference") or {}
    if not isinstance(inf, dict) or set(inf) - {"action_steps", "instruction"}:
        raise CandidateError("inference: only action_steps and instruction")
    return cand


def rl_hyperparameters(t: dict[str, Any]) -> dict[str, Any]:
    """The request's ``hyperparameters`` of an RL block: environment paths under ``env.``, runner paths under ``agent.``."""
    return {**{f"env.{k}": v for k, v in (t.get("overrides") or {}).items()},
            **{f"agent.{k}": v for k, v in (t.get("agent") or {}).items()}}


def _check_rl_training(t: dict[str, Any]) -> None:
    unknown = sorted(set(t) - RL_TRAINING_KEYS)
    if unknown:
        raise CandidateError(f"training: unknown keys {unknown} for an RL recipe (allowed: {sorted(RL_TRAINING_KEYS)})")
    for key in ("overrides", "agent"):
        if t.get(key) is not None and not (isinstance(t[key], dict) and all(isinstance(k, str) for k in t[key])):
            raise CandidateError(f"training.{key} must be a mapping of paths to values")
    if t.get("component") is not None and not (isinstance(t["component"], str) and t["component"]):
        raise CandidateError("training.component must be a folder of the project (a plugin: component.yaml)")
    if t.get("componentParams") is not None and not (t.get("component") and isinstance(t["componentParams"], dict)):
        raise CandidateError("training.componentParams is a mapping, and needs training.component")
    for key in ("initFrom", "resumeFrom"):
        if t.get(key) is not None and not (isinstance(t[key], str) and t[key]):
            raise CandidateError(f"training.{key} must be a name (initFrom: a model) or an id (resumeFrom: a training)")
    if t.get("initFrom") and t.get("resumeFrom"):
        raise CandidateError("training: initFrom and resumeFrom together: choose one")
    if t.get("video") is not None and not isinstance(t["video"], bool):
        raise CandidateError("training.video must be true or false")
    for key in ("iterations", "numEnvs", "seed", "trainWallMin"):
        v = t.get(key)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < (0 if key == "seed" else 1)):
            raise CandidateError(f"training.{key} must be a positive integer")
    try:
        _training.rl_overrides(rl_hyperparameters(t), str(t["recipe"]))
    except ValueError as e:
        raise CandidateError(f"training: {e}") from e


def run_side(cand: dict[str, Any]) -> dict[str, Any]:
    """The candidate as a suite variant's fields (controller, model, component, params)."""
    out = {k: cand[k] for k in ("controller", "model", "component") if cand.get(k)}
    params = dict(cand.get("params") or {})
    inf = cand.get("inference") or {}
    if inf.get("action_steps") is not None:
        params["ACTION_STEPS"] = inf["action_steps"]
    if inf.get("instruction"):
        params["INSTRUCTION"] = inf["instruction"]
    if params:
        out["params"] = params
    return out


def _hash(body: Any) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9_]", "_", name.lower()).strip("_") or "exp"
    return s if s[0].isalpha() else "x" + s


def _item_name(client: Client, name: str, h: str, kind: str = "") -> str:
    """The name of a model or mixture an experiment creates: the project, the robots-sim user it runs as and the hash
    of what it is. Names are unique across users, so a project made again (a new user each time) never meets the name
    of an item an earlier project made, which its user cannot see (design §9). At most 63 characters."""
    user = getattr(client, "user", None)
    tag = f"_{hashlib.sha256(str(user).encode()).hexdigest()[:6]}" if user else ""
    return f"{_slug(name)[:40]}{tag}_{kind}{h}"


def _infra(reason: str) -> bool:
    r = reason.lower()
    return any(m in r for m in INFRA_MARKERS)


PENDING = "pending:"


class Prepared:
    """What preparing the candidate produced: the model to evaluate, what it cost, or why it failed."""

    def __init__(self, *, model: str | None = None, controller: str | None = None, usd: float = 0.0,
                 error: str | None = None, infra: bool = False, training_id: str | None = None,
                 dataset_id: str | None = None, pending: str | None = None) -> None:
        self.pending = pending                       # set while the training (or the mixing) is still running
        self.model, self.controller, self.usd = model, controller, usd
        self.error, self.infra, self.training_id, self.dataset_id = error, infra, training_id, dataset_id


def _settle(store, key: str, entry: dict[str, Any], item: dict[str, Any]) -> float:
    """The item's cost, counted once in the experiment's spend (the cache entry remembers it was counted)."""
    if entry.get("charged"):
        return 0.0
    usd = float((item.get("cost") or {}).get("usd") or 0.0)
    store.write(key, {**entry, "charged": True, "usd": usd})
    return usd


def _dataset(client: Client, store, name: str, ds: Any, log: Callable[[str], None], poll_s: float,
             timeout_s: float) -> tuple[str | None, float, str | None, bool]:
    """(dataset id, cost newly spent, error, infrastructure?) for ``training.dataset``: an id, or a mixture."""
    if isinstance(ds, str):
        return ds, 0.0, None, False
    if not isinstance(ds, dict) or not isinstance(ds.get("mix"), list):
        return None, 0.0, "training.dataset must be a dataset id or {mix: [{dataset, episodes?}]}", False
    h = _hash(ds["mix"])
    key = f"{name}/datasets/{h}.json"
    entry = store.read(key)
    if not entry:
        try:
            d = client.start_dataset(mix=ds["mix"], name=_item_name(client, name, h, "mix_"))
        except RsError as e:
            return None, 0.0, f"the mixture was refused: {e}", e.code >= 500
        entry = {"datasetId": d["datasetId"]}
        store.write(key, entry)
        log(f"mixing datasets into {d['datasetId']} {d.get('estimate') and '(estimate $%.2f)' % d['estimate']['usd'] or ''}")
    else:
        log(f"mixture {h}: dataset {entry['datasetId']} (cached)")
    try:
        d = client.wait_for(lambda: client.dataset(entry["datasetId"]), poll_s=poll_s, timeout_s=timeout_s)
    except TimeoutError:
        return None, 0.0, PENDING + f"mixture {entry['datasetId']}", False
    usd = _settle(store, key, entry, d)
    if d.get("status") != "succeeded":
        reason = str(d.get("failureReason") or d.get("status"))
        store.write(key, {})                                # not kept: the next experiment tries again
        return None, usd, f"the mixture failed: {reason}", _infra(reason)
    return entry["datasetId"], usd, None, False


def prepare(project: Path, spec: dict[str, Any], cand: dict[str, Any], client: Client, store,
            log: Callable[[str], None] = print, poll_s: float = 60, timeout_s: float | None = None,
            train_wait: float | None = None) -> Prepared:
    """Train the candidate's model when it has a training block (or reuse the cached training); else nothing to do.

    ``train_wait`` (seconds) is how long to wait for the training: when it is still running after that, the result
    has ``pending`` set instead of an error (0: start it, look once, return). None: wait for the experiment's budget."""
    t = cand.get("training")
    if not t:
        return Prepared(model=cand.get("model"), controller=cand.get("controller"))
    name = spec["name"]
    wait = float(train_wait if train_wait is not None else timeout_s or (spec.get("budget") or {}).get("train_wall_min", 600) * 60)
    if _training.is_rl(str(t["recipe"])):
        ds, spent = None, 0.0
        body = {k: v for k, v in t.items() if k not in ("overrides", "agent", "component", "componentParams")}
        if hp := rl_hyperparameters(t):
            body["hyperparameters"] = hp
        body["robot"] = spec["robot"]
        plugin = None
        if t.get("component"):
            try:
                plugin = client.component(str(project / t["component"]), t.get("componentParams") or None)
            except Exception as e:  # noqa: BLE001 - the plugin's folder is the agent's: its failure, with the reason
                return Prepared(error=f"the plugin {t['component']!r} was refused: {e}", usd=spent)
            body["component"] = plugin
    
    else:
        ds, spent, err, infra = _dataset(client, store, name, t["dataset"], log, poll_s, wait)
        if err and err.startswith(PENDING):
            return Prepared(pending=err[len(PENDING):], usd=spent)
        if err:
            return Prepared(error=err, infra=infra, usd=spent)
        body = {k: v for k, v in t.items() if k != "dataset"} | {"dataset": ds, "robot": spec["robot"]}
    # a training is the same when the plugin's content and parameters are: not its commit or where it was pushed from
    h = _hash({**body, "component": {"bundle": body["component"]["bundle"], "params": body["component"].get("params")}}
              if body.get("component") else body)
    key = f"{name}/trainings/{h}.json"
    entry = store.read(key)
    if not entry:
        body["modelName"] = _item_name(client, name, h)
        try:
            tr = client.start_training(**body)
        except RsError as e:
            return Prepared(error=f"the training was refused: {e}", infra=e.code >= 500, usd=spent, dataset_id=ds)
        entry = {"trainingId": tr["trainingId"], "modelName": body["modelName"]}
        store.write(key, entry)
        log(f"training {tr['trainingId']} ({t['recipe']}, model {body['modelName']}) "
            f"{tr.get('estimate') and '(estimate $%.2f)' % tr['estimate']['usd'] or ''}")
    else:
        log(f"training {h}: {entry['trainingId']} (cached)")

    def progress(d: dict) -> None:
        if d.get("stage") != progress.last:                      # type: ignore[attr-defined]
            progress.last = d.get("stage")                         # type: ignore[attr-defined]
            log(f"training {entry['trainingId']}: {d.get('status')} {d.get('stage') or ''}")
    progress.last = None                                           # type: ignore[attr-defined]
    try:
        tr = client.wait_for(lambda: client.training(entry["trainingId"]), poll_s=poll_s, timeout_s=wait, on_update=progress)
    except TimeoutError as e:
        if train_wait is not None:
            return Prepared(pending=f"training {entry['trainingId']} ({e})", usd=spent, dataset_id=ds,
                            training_id=entry["trainingId"])
        return Prepared(error=f"training {entry['trainingId']}: {e}", infra=True, usd=spent, dataset_id=ds,
                        training_id=entry["trainingId"])
    spent += _settle(store, key, entry, tr)
    if tr.get("status") != "succeeded":
        reason = str(tr.get("failureReason") or tr.get("status"))
        store.write(key, {})                                # not kept: the next experiment trains again
        return Prepared(error=f"training {entry['trainingId']} {tr.get('status')}: {reason}", infra=_infra(reason),
                        usd=spent, dataset_id=ds, training_id=entry["trainingId"])
    stacks = list(tr.get("controlStacks") or [])
    return Prepared(model=entry["modelName"], controller=cand.get("controller") or (stacks[0] if stacks else None),
                    usd=spent, dataset_id=ds, training_id=entry["trainingId"])
