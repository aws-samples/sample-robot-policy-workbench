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

import json
import os
import time
import uuid
from typing import Any

from robots_sim_contracts import trainers
from robots_sim_contracts.dataset import DATASET_ITEM, DATASET_PREFIX, features_summary
from robots_sim_contracts.training import (HUB_STAGE_INSTANCE, RECIPES, RL_BUNDLE_FILES, FAUNA_BUNDLE_FILES,
                                           RL_RECIPES, MAX_SWEEP, capacity_error, expert_dataset_item, is_rl,
                                           rl_media, rl_model_doc, rl_result, rl_smoke_gate, TRAINING_ITEM,
                                           checkpoint_prefix, estimate_hours, held_out_result, job_name,
                                           parse_job_name, published_prefix, smoke_gate, trained_model_doc,
                                           training_s3_prefix)

from . import isolation
from . import catalog
from . import component_training as ct
from .router import ApiError, Request, Router
from .runs import TERMINAL, ArtifactStore, RunStore
from .serialization import to_json_safe
# the parts of model training, one module each; their names stay importable from here (tests, the Lambda handler)
from .training_demo import (DEMO_MAX_ATTEMPTS_KEPT, DEMO_MAX_MOVES, DEMO_MAX_RUNTIME_S, _create_demo_job, _demo_spec,  # noqa: F401
                            _media_root, _start_demo, advance_demo, start_demo)
from .training_jobs import (CAPACITY_FALLBACK_S, SMOKE_MAX_S, STAGE_MAX_S, _busy_types, _chain, _chain_free, _hps,  # noqa: F401
                            _rl_hps, _rl_spec, _spec, _staged, _stuck_on_capacity, _time_limit)
from .training_requests import (MAX_EVAL_EPISODES, MAX_RECORD_EPISODES, SFT_SWEEP_KEYS, _BackendText, _capped_hours,  # noqa: F401
                                _evaluate_spec, _rl_init_from, _init_from, _instance_types, _model_name, _validate,
                                _validate_rl, heldout_ids, init_capable, recipes_view)
from .training_store import (DATASET_PREFIX_S3, JobExists, SageMakerBackend, StubTrainingBackend, TrainingBackend,  # noqa: F401
                             TrainingNotFound, _dataset, _get, _key, _now_iso, _set, default_backend)
from .training_views import SHIPPED_KEYS, _media_urls, _public, _shipped_reference  # noqa: F401

# trainings not finished (running or waiting for capacity): a waiting job holds no instance, so the cap only bounds
# the queue; SageMaker's per-type quotas (mostly 1 instance each here) bound what runs at once
MAX_ACTIVE = int(os.environ.get("MAX_ACTIVE_TRAININGS", "8"))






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






# ----------------------------------------------------------------------------- backend (SageMaker + the bucket)














# ----------------------------------------------------------------------------- items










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
                        "trained": True, "training_id": t["trainingId"], "package_prefix": pre, **isolation.inherit(t)})
    return out


# ----------------------------------------------------------------------------- validation






















# ----------------------------------------------------------------------------- job specs












# ----------------------------------------------------------------------------- state machine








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
    need = (list(FAUNA_BUNDLE_FILES) if trainers.bundle_format(rr) == "fauna_deploy" else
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
                   "finishedAt": now, **isolation.inherit(t), "mode": "live"})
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
               "finishedAt": now, **isolation.inherit(t), "mode": "live"})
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
            "stages": {}, "mode": backend.mode, "createdAt": now, "updatedAt": now, **isolation.stamp(user),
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
                   **isolation.stamp(user), "prefix": training_s3_prefix(tid), "sweepId": sweep, "sweepIndex": n})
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










def list_trainings(store: RunStore, backend: TrainingBackend, limit: int = 50, visible=None) -> list[dict[str, Any]]:
    try:
        start_waiting(store, backend)              # a missed event must not leave a sweep waiting for ever
    except Exception as e:  # noqa: BLE001
        print(f"[trainings] start_waiting: {e!r}", flush=True)
    items = sorted(isolation.keep((to_json_safe(i) for i in store.list_items(TRAINING_ITEM)), visible),
                   key=lambda i: i.get("createdAt", ""), reverse=True)[:limit]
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
               lambda req: {"items": list_trainings(store, backend, min(int(req.query.get("limit", 50)), 200),
                                                    visible=isolation.predicate(req, "training", "trainingId"))})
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
