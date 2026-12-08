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
    assert call(app, "POST", "/v1/trainings", {**REQ, "spot": "yes"})[0] == 400
    assert call(app, "POST", "/v1/trainings", {**EXAMPLE, "spot": True})[0] == 400          # an example trains nothing
    assert call(app, "POST", "/v1/trainings", {**REQ, "resumeFrom": "20200101-000000-aaaaaa"})[0] == 400      # no such job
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
    sm.objects[f"sources/{BUNDLE}/_manifest.json"] = {**MANIFEST, "train": "x.y:train"}          # a whole trainer (level 5)
    code, t5 = call(app, "POST", "/v1/trainings", {**body, "modelName": "sprout_l5", "hyperparameters": {}})
    assert code == 202, t5
    hp5 = sm.jobs[job_name(t5["trainingId"], "smoke")]["spec"]["HyperParameters"]
    assert hp5["component_train"] == "x.y:train" and hp5["component_register"] == "sprout_value_huber.plugin:register"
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


def _finished(renv, **req):
    app, store, sm = renv
    code, t = call(app, "POST", "/v1/trainings", {**REQ, **req})
    assert code == 202, t
    tid = t["trainingId"]
    _publish(sm, tid, "smoke", {**GOOD, "bundle_check": {"ok": True}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    done = (req.get("iterations") or 300)
    _publish(sm, tid, "train", {**GOOD, "train": {**GOOD["train"], "last_iteration": [done, done], "last_reward": 1.0}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    return tid


def test_a_training_resumes_from_a_finished_one_of_the_same_recipe(renv):
    app, store, sm = renv
    first = _finished(renv)
    assert call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_v2", "resumeFrom": first})[0] == 400   # 300 is all of it
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_v2", "iterations": 500, "resumeFrom": first})
    assert code == 202, t
    tid = t["trainingId"]
    assert "resume_s3" not in sm.jobs[job_name(tid, "smoke")]["spec"]["HyperParameters"]       # the smoke stage starts fresh
    _publish(sm, tid, "smoke", {**GOOD, "bundle_check": {"ok": True}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    hp = sm.jobs[job_name(tid, "train")]["spec"]["HyperParameters"]
    assert hp["resume_s3"].endswith(f"{checkpoint_prefix(first, 'train')}fauna_sprout_walk/logs/") and hp["max_iterations"] == "500"


def test_the_job_turns_resume_on_and_counts_what_is_left():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "images" / "rl" / "trainer"))
    import fauna_job
    cfg = fauna_job.resume_config({"training": {"resume_train_params": {"resume_training": False, "checkpoint": "model_*"}}},
                                  Path("/w/logs/run/model_100.pt"))
    assert cfg["training"]["resume_train_params"] == {"resume_training": True, "checkpoint": "model_*",
                                                      "resume_path": "/w/logs/run/model_100.pt", "resume_curriculum": True}
    assert fauna_job.iterations_left(500, 100) == 399 and fauna_job.iterations_left(100, 100) == 1


def test_a_trained_policy_is_shown_beside_the_shipped_one_when_the_harness_matches():
    harness = {"steps": 1000, "terrain": "flat", "seed": 4242}
    ours = {"episodes": 64, "tracking_score": {"mean": 0.3, "ci95": 0.04}, "fall_rate": 0.0, "per_episode": [{"x": 1}]}
    shipped = {"recipe": "fauna_sprout_walk_example", "status": "succeeded", "finishedAt": "2026-12-08T10:00:00Z",
               "modelName": "sprout_walk_example",
               "media": {"evaluation": {"seed": 4242, "harness": harness,
                                         "ours": {"episodes": 64, "tracking_score": {"mean": 0.878, "ci95": 0.02}, "fall_rate": 0.0,
                                                  "per_episode": [{"x": 2}]}}}}
    store = type("S", (), {"list_items": staticmethod(lambda kind: [shipped])})()
    media = {"evaluation": {"seed": 4242, "harness": harness, "ours": ours}}
    t = {"recipe": "fauna_sprout_walk"}
    out = trainings._shipped_reference(store, t, media)
    assert out["evaluation"]["reference"] == {"episodes": 64, "tracking_score": {"mean": 0.878, "ci95": 0.02}, "fall_rate": 0.0}
    assert out["reference"]["kind"] == "shipped" and "20000 iterations" in out["reference"]["note"]
    other = {"evaluation": {"seed": 1, "harness": harness, "ours": ours}}                       # another seed: not comparable
    assert trainings._shipped_reference(store, t, other) is other
    assert trainings._shipped_reference(store, {"recipe": "fauna_sprout_walk_example"}, media) is media     # no reference to itself


def test_init_from_continues_a_model_with_more_iterations(renv):
    app, store, sm = renv
    first = _finished(renv)
    _, d = call(app, "GET", f"/v1/trainings/{first}")
    assert d["status"] == "succeeded"
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_more", "iterations": 100, "initFrom": "sprout_v1"})
    assert code == 202, t
    tid = t["trainingId"]
    assert "resume_s3" not in sm.jobs[job_name(tid, "smoke")]["spec"]["HyperParameters"]
    _publish(sm, tid, "smoke", {**GOOD, "bundle_check": {"ok": True}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    hp = sm.jobs[job_name(tid, "train")]["spec"]["HyperParameters"]
    assert hp["resume_s3"].endswith(f"{checkpoint_prefix(first, 'train')}fauna_sprout_walk/logs/")
    assert hp["resume_additional"] == "true" and hp["max_iterations"] == "100"          # 100 more, not 100 in total
    both = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_x", "iterations": 500, "initFrom": "sprout_v1", "resumeFrom": first})
    assert both[0] == 400 and "choose one" in str(both[1])
    assert call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_y", "initFrom": "no_such_model"})[0] in (400, 404)
    assert call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_z", "recipe": "fauna_sprout_compliant_walk",
                                               "initFrom": "sprout_v1"})[0] == 400       # another fauna-lab config


def test_the_job_starts_from_a_shipped_checkpoint_when_the_model_is_an_example(renv):
    app, store, sm = renv
    code, ex = call(app, "POST", "/v1/trainings", EXAMPLE)
    assert code == 202, ex
    eid = ex["trainingId"]
    prefix = f"{checkpoint_prefix(eid, 'train')}fauna_sprout_walk_example/published/"
    sm.objects[prefix + "SUMMARY.json"] = {"imported": "assets/checkpoints/walk/model.pt", "train_rc": 0, "exported": True,
                                           "bundle_check": {"ok": True}, "ok": True}
    for f in FAUNA_BUNDLE_FILES:
        sm.objects.setdefault(prefix + f, {"files": {"policy.onnx": "ab"}} if f == "BUNDLE.json" else "x")
    trainings.on_job_event(store, sm, sm.finish(job_name(eid, "train")))
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_from_shipped", "iterations": 50,
                                                  "initFrom": EXAMPLE["modelName"]})
    assert code == 202, t
    tid = t["trainingId"]
    _publish(sm, tid, "smoke", {**GOOD, "bundle_check": {"ok": True}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    hp = sm.jobs[job_name(tid, "train")]["spec"]["HyperParameters"]
    assert hp["init_checkpoint"] == "assets/checkpoints/walk/model.pt" and "resume_s3" not in hp and hp["resume_additional"] == "true"
    assert call(app, "POST", "/v1/trainings", {"recipe": "fauna_sprout_walk_example", "modelName": "sprout_ex2", "acceptLicence": True,
                                               "initFrom": EXAMPLE["modelName"]})[0] == 400      # an example trains nothing


def test_a_spot_training_syncs_its_checkpoints_and_resumes_from_its_own(renv):
    app, store, sm = renv
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_spot", "spot": True})
    assert code == 202, t
    tid = t["trainingId"]
    assert "resume_s3" not in sm.jobs[job_name(tid, "smoke")]["spec"]["HyperParameters"]       # the 30-iteration smoke is on-demand work
    _publish(sm, tid, "smoke", {**GOOD, "bundle_check": {"ok": True}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    spec = sm.jobs[job_name(tid, "train")]["spec"]
    hp = spec["HyperParameters"]
    assert spec["EnableManagedSpotTraining"] and hp["sync_every_s"] == "300" and hp["resume_optional"] == "true"
    assert hp["resume_s3"].endswith(f"{checkpoint_prefix(tid, 'train')}fauna_sprout_walk/logs/")
    first = _finished(renv, modelName="sprout_first")
    both = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_sp2", "iterations": 500, "spot": True, "resumeFrom": first})
    assert both[0] == 400


def test_a_clip_is_asked_for_by_the_request_and_always_for_an_example(renv):
    app, store, sm = renv
    assert call(app, "POST", "/v1/trainings", {**REQ, "video": "yes"})[0] == 400
    assert call(app, "POST", "/v1/trainings", {"recipe": "isaaclab_cartpole", "modelName": "cart_v", "acceptLicence": True,
                                                "video": True})[0] == 400                     # the other recipes record their own reel
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_clip", "video": True})
    assert code == 202, t
    tid = t["trainingId"]
    assert "video" not in sm.jobs[job_name(tid, "smoke")]["spec"]["HyperParameters"]          # the smoke stage records nothing
    _publish(sm, tid, "smoke", {**GOOD, "bundle_check": {"ok": True}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    assert sm.jobs[job_name(tid, "train")]["spec"]["HyperParameters"]["video"] == "true"
    code, ex = call(app, "POST", "/v1/trainings", EXAMPLE)
    assert code == 202 and sm.jobs[job_name(ex["trainingId"], "train")]["spec"]["HyperParameters"]["video"] == "true"
    code, plain = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "sprout_plain"})
    _publish(sm, plain["trainingId"], "smoke", {**GOOD, "bundle_check": {"ok": True}})
    trainings.on_job_event(store, sm, sm.finish(job_name(plain["trainingId"], "smoke")))
    assert "video" not in sm.jobs[job_name(plain["trainingId"], "train")]["spec"]["HyperParameters"]


def test_the_video_step_lists_its_clip_or_why_there_is_none(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "images" / "rl" / "trainer"))
    import fauna_job
    cfg = tmp_path / "config.yaml"
    cfg.write_text("inference:\n  num_envs: 1\n")
    calls = []

    def run(cmd, log, **kw):
        calls.append(cmd)
        folder = Path(yaml.safe_load((tmp_path / "video_config.yaml").read_text())["inference_video"]["folder"])
        (folder / "sub").mkdir(parents=True, exist_ok=True)
        (folder / "sub" / "walk-step-0.mp4").write_bytes(b"mp4")
        return 0
    monkeypatch.setattr(fauna_job.base, "run", run)
    monkeypatch.setattr(fauna_job.base, "OUT", tmp_path)
    summary: dict = {}
    fauna_job.record_video({"video_length": "100"}, summary, Path("/w/model_5.pt"), cfg, tmp_path, ["isaaclab.sh", "-p"])
    assert summary["media"]["videos"] == {"final": "media/clips/walk.mp4"} and (tmp_path / "media/clips/walk.mp4").read_bytes() == b"mp4"
    assert "--max-steps" in calls[0] and "120" in calls[0] and "--headless" in calls[0]
    vcfg = yaml.safe_load((tmp_path / "video_config.yaml").read_text())
    assert vcfg["inference_video"]["enabled"] and vcfg["inference_video"]["length"] == 100 and vcfg["inference"] == {"num_envs": 1}
    plugin: dict = {}
    fauna_job.record_video({"component_s3": "s3://b/x/"}, plugin, Path("/w/model_5.pt"), cfg, tmp_path, [])
    assert plugin["media"]["videos"] == {} and "plugin" in plugin["media"]["errors"][0] and len(calls) == 1


def test_the_job_checkpoints_often_enough_for_a_wall_clock_cut_to_keep_progress():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "images" / "rl" / "trainer"))
    import fauna_job
    assert fauna_job.with_checkpoint_interval({"algorithm.lam": 0.9}) == {"save_interval": 25, "algorithm.lam": 0.9}
    assert fauna_job.with_checkpoint_interval({"save_interval": 50})["save_interval"] == 50      # the candidate's choice stands
