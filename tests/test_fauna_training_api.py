"""A Sprout (fauna-lab) training through the API against a fake SageMaker: request, job hyperparameters, smoke gate,
registration of the deploy bundle as a model."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_training_rl import GOOD, InMemoryRunStore, RlSageMaker, FakeLauncher, ArtifactStore, build_app, catalog  # noqa: E402
from test_api import call  # noqa: E402

from robots_sim_api import trainings  # noqa: E402
from robots_sim_contracts.training import FAUNA_BUNDLE_FILES, checkpoint_prefix, job_name, published_prefix  # noqa: E402

REQ = {"recipe": "fauna_sprout_walk", "modelName": "sprout_v1", "iterations": 300, "numEnvs": 1024, "seed": 7,
       "acceptLicence": True, "hyperparameters": {"env.rewards.foot_clearance.weight": 2.0,
                                                  "env.events.push_robot.params.velocity_range.x": [-0.5, 0.5],
                                                  "agent.algorithm.lam": 0.9}}


@pytest.fixture()
def renv():
    catalog._CACHE.update(at=0.0, data=None)
    store, sm, launcher = InMemoryRunStore(), RlSageMaker(), FakeLauncher()
    return build_app(store, launcher, ArtifactStore(None), training=sm), store, sm


def _publish(sm, tid, stage, summary, files=FAUNA_BUNDLE_FILES):
    prefix = f"{checkpoint_prefix(tid, stage)}fauna_sprout_walk/published/"
    sm.objects[prefix + "SUMMARY.json"] = summary
    for f in files:
        sm.objects.setdefault(prefix + f, {"files": {"policy.onnx": "ab"}, "source_run": "run1"} if f == "BUNDLE.json" else "x")


def test_the_recipes_are_listed_with_their_overrides(renv):
    app, _, _ = renv
    _, rec = call(app, "GET", "/v1/training/recipes")
    r = next(x for x in rec["items"] if x["name"] == "fauna_sprout_walk")
    assert r["kind"] == "rl" and r["robot"] == "sprout" and r["policy_type"] == "fauna_bundle"
    assert "env.rewards.foot_clearance.weight" in r["overrides"] and "agent.algorithm.lam" in r["overrides"]


def test_request_validation(renv):
    app, _, _ = renv
    assert call(app, "POST", "/v1/trainings", {**REQ, "acceptLicence": False})[0] == 400
    assert call(app, "POST", "/v1/trainings", {**REQ, "spot": True})[0] == 400
    assert call(app, "POST", "/v1/trainings", {**REQ, "hyperparameters": {"env.rewards.nope.weight": 1.0}})[0] == 400
    code, body = call(app, "POST", "/v1/trainings", {**REQ, "hyperparameters": {"agent.algorithm.optimizer": "sgd"}})
    assert code == 400 and "optimizer" in str(body)


def test_smoke_then_train_then_the_bundle_is_a_model(renv):
    app, store, sm = renv
    code, t = call(app, "POST", "/v1/trainings", REQ)
    assert code == 202, t
    tid = t["trainingId"]
    hp = sm.jobs[job_name(tid, "smoke")]["spec"]["HyperParameters"]
    assert hp["trainer"] == "fauna_lab" and hp["fauna_config"] == "configs/walk.yaml" and hp["recipe"] == "fauna_sprout_walk"
    assert hp["max_iterations"] == "30" and hp["num_envs"] == "256" and hp["stage"] == "smoke" and hp["seed"] == "7"
    assert "robot_package_s3" not in hp and "presets" not in hp
    assert hp["overrides"] == ("agent.algorithm.lam=0.9 env.events.push_robot.params.velocity_range.x=[-0.5,0.5] "
                               "env.rewards.foot_clearance.weight=2.0")
    _publish(sm, tid, "smoke", {**GOOD, "bundle_check": {"ok": True}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    train = sm.jobs[job_name(tid, "train")]["spec"]["HyperParameters"]
    assert train["max_iterations"] == "300" and train["num_envs"] == "1024" and "sync_every_s" not in train
    _publish(sm, tid, "train", {**GOOD, "train": {**GOOD["train"], "last_iteration": [300, 300], "last_reward": 12.5}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "succeeded", d.get("failureReason")
    assert d["model"]["policy_type"] == "fauna_bundle" and d["model"]["interface"]["kind"] == "fauna_bundle"
    assert d["model"]["bundle"]["files"] == list(FAUNA_BUNDLE_FILES)
    y = yaml.safe_load(sm.objects[published_prefix(tid, "fauna_sprout_walk") + "model.yaml"])
    assert y["weights"] == "." and y["robots"] == ["sprout"] and "fauna-lab" in y["training"]["framework"]


def test_a_bundle_without_its_settings_registers_nothing(renv):
    app, store, sm = renv
    _, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_nosettings", "smoke": False})
    tid = t["trainingId"]
    _publish(sm, tid, "train", GOOD, files=("policy.onnx", "BUNDLE.json"))
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "failed" and "settings.json" in d["failureReason"]


# ----------------------------------------------------------------------------- Fauna's example policies (no training)

EXAMPLE = {"recipe": "fauna_sprout_walk_example", "modelName": "sprout_walk_example", "acceptLicence": True}


def test_an_example_policy_is_exported_without_training(renv):
    app, store, sm = renv
    code, t = call(app, "POST", "/v1/trainings", EXAMPLE)
    assert code == 202, t
    tid = t["trainingId"]
    assert t["stage"] == "train" and t["iterations"] == 20000          # no smoke stage: nothing to train
    spec = sm.jobs[job_name(tid, "train")]["spec"]
    hp = spec["HyperParameters"]
    assert hp["trainer"] == "fauna_lab" and hp["import_checkpoint"] == "assets/checkpoints/walk/model.pt"
    assert hp["fauna_config"] == "configs/walk.yaml" and hp["overrides"] == ""
    assert spec["StoppingCondition"]["MaxRuntimeInSeconds"] == 70 * 60       # not 20000 iterations' worth
    assert hp["eval_episodes"] == "64" and hp["eval_seed"] == "4242"
    prefix = f"{checkpoint_prefix(tid, 'train')}fauna_sprout_walk_example/published/"
    sm.objects[prefix + "SUMMARY.json"] = {"imported": "assets/checkpoints/walk/model.pt", "train_rc": 0, "exported": True,
                                           "bundle_check": {"ok": True}, "ok": True}
    for f in FAUNA_BUNDLE_FILES:
        sm.objects.setdefault(prefix + f, {"files": {"policy.onnx": "ab"}} if f == "BUNDLE.json" else "x")
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "succeeded", d.get("failureReason")
    assert d["model"]["policy_type"] == "fauna_bundle" and "Fauna Robotics ships" in d["model"]["description"]


def test_the_smoke_gate_does_not_ask_an_imported_policy_for_a_reward():
    from robots_sim_contracts.training import rl_smoke_gate
    ok, reasons, _ = rl_smoke_gate({"imported": "x", "train_rc": 0, "exported": True, "bundle_check": {"ok": True}})
    assert ok and not reasons
    ok, reasons, _ = rl_smoke_gate({"train_rc": 0, "exported": True, "bundle_check": {"ok": True}})
    assert not ok and any("no training iteration" in r for r in reasons)


# ----------------------------------------------------------------------------- a plugin (a component of engine fauna_lab)

BUNDLE = "c" * 32
MANIFEST = {"name": "sprout_value_huber", "kind": "recipe", "engine": "fauna_lab", "register": "sprout_value_huber.plugin:register",
            "robots": ["sprout"], "params": {"delta": 1.0}}


def test_a_plugin_reaches_the_job_and_a_bad_one_is_refused(renv):
    app, store, sm = renv
    body = {**REQ, "modelName": "sprout_plug", "component": {"bundle": BUNDLE, "params": {"delta": 0.5}},
            "hyperparameters": {"agent.algorithm.class_name": "HIMPPOHuber"}}
    assert call(app, "POST", "/v1/trainings", body)[0] == 400                      # the bundle was never pushed
    sm.objects[f"sources/{BUNDLE}/_manifest.json"] = {**MANIFEST, "kind": "policy", "entrypoint": "a.b:c", "engine": None}
    assert call(app, "POST", "/v1/trainings", body)[0] == 400                      # not a recipe
    sm.objects[f"sources/{BUNDLE}/_manifest.json"] = {**MANIFEST, "train": "x.y:train"}
    code, err = call(app, "POST", "/v1/trainings", body)
    assert code == 400 and "'train' entry" in str(err)
    sm.objects[f"sources/{BUNDLE}/_manifest.json"] = MANIFEST
    assert call(app, "POST", "/v1/trainings", {**body, "component": {"bundle": BUNDLE, "params": {"nope": 1}}})[0] == 400
    code, t = call(app, "POST", "/v1/trainings", body)
    assert code == 202, t
    hp = sm.jobs[job_name(t["trainingId"], "smoke")]["spec"]["HyperParameters"]
    assert hp["component_s3"] == f"s3://data/sources/{BUNDLE}/" and hp["component_register"] == "sprout_value_huber.plugin:register"
    assert hp["component_params"] == '{"delta":0.5}' and "algorithm.class_name" in hp["overrides"]


def test_the_examples_take_no_plugin(renv):
    app, _, sm = renv
    sm.objects[f"sources/{BUNDLE}/_manifest.json"] = MANIFEST
    code, _ = call(app, "POST", "/v1/trainings", {**EXAMPLE, "modelName": "x_example", "component": {"bundle": BUNDLE}})
    assert code == 400
