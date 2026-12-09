"""A Sprout (fauna-lab) training through the API against a fake SageMaker: request, job hyperparameters, smoke gate,
registration of the deploy bundle as a model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_training_rl import GOOD, InMemoryRunStore, RlSageMaker, FakeLauncher, ArtifactStore, build_app, catalog  # noqa: E402
from test_api import call  # noqa: E402

from robots_sim_api import training_jobs, trainings  # noqa: E402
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
    # DynamoDB hands the shipped training's numbers back as Decimal; the harness must still match (it did not, live)
    from decimal import Decimal
    ddb = {**shipped, "media": {"evaluation": {**shipped["media"]["evaluation"], "seed": Decimal(4242),
                                               "harness": {"steps": Decimal(1000), "terrain": "flat", "seed": Decimal(4242),
                                                           "push_mps": Decimal("0.4")}}}}
    store = type("S", (), {"list_items": staticmethod(lambda kind: [ddb])})()
    media = {"evaluation": {"seed": 4242, "harness": {**harness, "push_mps": 0.4}, "ours": ours}}
    assert trainings._shipped_reference(store, t, media)["reference"]["kind"] == "shipped"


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


def _job_module(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "images" / "rl" / "trainer"))
    import fauna_job
    (tmp_path / "fauna" / "configs").mkdir(parents=True)
    (tmp_path / "fauna" / "configs" / "walk.yaml").write_text("inference:\n  num_envs: 1\n")
    monkeypatch.setattr(fauna_job, "FAUNA", tmp_path / "fauna")
    monkeypatch.setattr(fauna_job.base, "OUT", tmp_path / "out")
    monkeypatch.setattr(fauna_job.base, "WORK", tmp_path / "work")
    monkeypatch.setattr(fauna_job.base, "LAB", tmp_path / "lab")
    return fauna_job


PASS = {"verdict": "pass", "publishable": True, "visible": 1.0, "centroid_px": 74.0, "expected_px": 84.0}


def _fake_run(calls, work, ok=True, moved=None, check=PASS):
    def run(cmd, log, **kw):
        calls.append(cmd)
        lines = [f"[fauna_video] moved={moved:.2f} m in 520 control steps"] if moved is not None else []
        if check is not None:
            lines.append(f"[fauna_video] render_check={json.dumps(check)}")
        Path(log).parent.mkdir(parents=True, exist_ok=True)       # the log the job reads (base.OUT / "video.log")
        Path(log).write_text("\n".join(lines) + "\n")
        if ok:
            folder = Path(yaml.safe_load((work / "video_config.yaml").read_text())["inference_video"]["folder"])
            (folder / "sub").mkdir(parents=True, exist_ok=True)
            (folder / "sub" / "walk-step-0.mp4").write_bytes(b"mp4")
        return 0 if ok else 1
    return run


def test_the_video_step_lists_its_clip_or_why_there_is_none(tmp_path, monkeypatch):
    fauna_job = _job_module(tmp_path, monkeypatch)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("inference:\n  num_envs: 1\n")
    calls = []
    monkeypatch.setattr(fauna_job.base, "run", _fake_run(calls, tmp_path))
    summary: dict = {}
    pargs = ["--agent-overrides", "{}", "--component-dir", "/p", "--component-register", "m:register"]
    fauna_job.record_video({"video_length": "100"}, summary, Path("/w/model_5.pt"), cfg, tmp_path, ["isaaclab.sh", "-p"], pargs)
    assert summary["media"]["videos"] == {"final": "media/clips/walk.mp4"} and (tmp_path / "media/clips/walk.mp4").read_bytes() == b"mp4"
    cmd = calls[0]
    assert cmd[2].endswith("fauna_video.py") and "--max-steps" in cmd and "120" in cmd and "--headless" in cmd
    assert cmd[-6:] == pargs                                    # the plugin of the training is loaded, so its checkpoint loads
    vcfg = yaml.safe_load((tmp_path / "video_config.yaml").read_text())
    assert vcfg["inference_video"]["enabled"] and vcfg["inference_video"]["length"] == 100 and vcfg["inference"] == {"num_envs": 1, "device": "cuda:0"}
    # the distance the robot walked is read from the log; a clip of a robot that stood still is flagged, not hidden
    for name, dist in (("w1", 2.41), ("w2", 0.03)):
        work = tmp_path / name
        work.mkdir()
        monkeypatch.setattr(fauna_job.base, "OUT", work)
        monkeypatch.setattr(fauna_job.base, "run", _fake_run(calls, work, moved=dist))
        out: dict = {}
        fauna_job.record_video({}, out, Path("/w/model_5.pt"), cfg, work, ["isaaclab.sh", "-p"], [])
        assert out["media"]["movedM"] == dist and out["media"]["videos"] == {"final": "media/clips/walk.mp4"}
        assert (out["media"]["errors"] == []) == (dist > 1) and (dist > 1 or "standing still" in out["media"]["errors"][0])
    monkeypatch.setattr(fauna_job.base, "OUT", tmp_path)
    monkeypatch.setattr(fauna_job.base, "run", _fake_run(calls, tmp_path, ok=False))
    failed: dict = {}
    fauna_job.record_video({}, failed, Path("/w/model_5.pt"), cfg, tmp_path / "again", ["isaaclab.sh", "-p"], [])
    assert failed["media"]["videos"] == {} and "no clip" in failed["media"]["errors"][0]


def test_the_demo_job_renders_a_clip_for_a_finished_training_and_reports_it(tmp_path, monkeypatch):
    fauna_job = _job_module(tmp_path, monkeypatch)
    uploads, calls = [], []

    def fetch(uri, dest):
        (dest / "run").mkdir(parents=True, exist_ok=True)
        (dest / "run" / "model_700.pt").write_bytes(b"pt")
        return dest / "run" / "model_700.pt", 700
    monkeypatch.setattr(fauna_job.base, "fetch_resume", fetch)
    monkeypatch.setattr(fauna_job.base, "run", lambda cmd, log, **kw: _fake_run(calls, tmp_path / "work" / "fauna_sprout_walk")(cmd, log, **kw))
    monkeypatch.setattr(fauna_job.base, "upload_dir",
                        lambda src, uri, **kw: uploads.append((uri, sorted(p.name for p in Path(src).iterdir()))) or [])
    h = {"demo": "true", "recipe": "fauna_sprout_walk", "fauna_config": "configs/walk.yaml", "overrides": 'agent.algorithm.class_name="HIMPPOKL"',
         "checkpoint_s3": "s3://b/training/t/train/checkpoints/fauna_sprout_walk/logs/",
         "media_s3": "s3://b/training/t/train/checkpoints/fauna_sprout_walk/media/",
         "component_s3": "s3://b/sources/abc/", "component_register": "m:register"}
    monkeypatch.setattr(fauna_job, "_fetch_component", lambda uri, dest: dest)
    assert fauna_job.demo_main(h) == 0
    assert calls and calls[0][2].endswith("fauna_video.py") and "model_700.pt" in " ".join(calls[0])
    assert "--component-register" in calls[0] and '"algorithm.class_name"' in " ".join(calls[0])
    assert uploads[0] == ("s3://b/training/t/train/checkpoints/fauna_sprout_walk/media/clips/", ["walk.mp4"])
    assert uploads[1] == ("s3://b/training/t/train/checkpoints/fauna_sprout_walk/media/", ["demo.json"])

    uploads.clear()
    monkeypatch.setattr(fauna_job.base, "fetch_resume", lambda uri, dest: None)
    assert fauna_job.demo_main(h) == 1                       # nothing to play: reported through demo.json, nothing else is uploaded
    assert [u[1] for u in uploads] == [["demo.json"]]


def test_the_demo_job_plays_the_checkout_checkpoint_of_a_shipped_example(tmp_path, monkeypatch):
    fauna_job = _job_module(tmp_path, monkeypatch)
    (tmp_path / "fauna" / "assets" / "checkpoints" / "walk").mkdir(parents=True)
    (tmp_path / "fauna" / "assets" / "checkpoints" / "walk" / "model.pt").write_bytes(b"pt")
    calls = []
    monkeypatch.setattr(fauna_job.base, "run", lambda cmd, log, **kw: _fake_run(calls, tmp_path / "work" / "fauna_sprout_walk_example")(cmd, log, **kw))
    monkeypatch.setattr(fauna_job.base, "upload_dir", lambda *a, **k: [])
    h = {"demo": "true", "recipe": "fauna_sprout_walk_example", "fauna_config": "configs/walk.yaml",
         "import_checkpoint": "assets/checkpoints/walk/model.pt", "media_s3": "s3://b/x/media/"}
    assert fauna_job.demo_main(h) == 0 and str(tmp_path / "fauna" / "assets" / "checkpoints" / "walk" / "model.pt") in " ".join(calls[0])
    assert fauna_job.demo_main({**h, "import_checkpoint": "../../etc/passwd"}) == 1       # only files of the checkout


def test_the_job_checkpoints_often_enough_for_a_wall_clock_cut_to_keep_progress():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "images" / "rl" / "trainer"))
    import fauna_job
    assert fauna_job.with_checkpoint_interval({"algorithm.lam": 0.9}) == {"save_interval": 25, "algorithm.lam": 0.9}
    assert fauna_job.with_checkpoint_interval({"save_interval": 50})["save_interval"] == 50      # the candidate's choice stands


# ----------------------------------------------------------------------------- the demo clip on demand

def _demo_json(sm, tid, **body):
    sm.objects[f"{checkpoint_prefix(tid, 'train')}fauna_sprout_walk/media/demo.json"] = {"ok": True, "video": "media/clips/walk.mp4",
                                                                                            "errors": [], **body}


def test_a_demo_is_recorded_for_a_finished_training_and_attached_to_it(renv):
    app, store, sm = renv
    tid = _finished(renv)
    code, d = call(app, "POST", f"/v1/trainings/{tid}/demo", {})
    assert code == 202, d
    assert d["demo"]["status"] == "running" and d["status"] == "succeeded"                  # the training itself is untouched
    spec = sm.jobs[job_name(tid, "demo")]["spec"]
    hp = spec["HyperParameters"]
    assert hp["demo"] == "true" and hp["trainer"] == "fauna_lab" and hp["stage"] == "demo"
    assert hp["checkpoint_s3"].endswith(f"{checkpoint_prefix(tid, 'train')}fauna_sprout_walk/logs/")
    assert hp["media_s3"].endswith(f"{checkpoint_prefix(tid, 'train')}fauna_sprout_walk/media/")
    assert "resume_s3" not in hp and "video" not in hp
    assert call(app, "POST", f"/v1/trainings/{tid}/demo", {})[0] == 409                      # one at a time
    _demo_json(sm, tid, moved_m=2.41, renderCheck={"verdict": "pass", "publishable": True, "visible": 1.0})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "demo")))
    _, after = call(app, "GET", f"/v1/trainings/{tid}")
    assert after["status"] == "succeeded" and after["demo"]["status"] == "succeeded" and after["demo"]["movedM"] == 2.41
    assert after["media"]["renderCheck"]["verdict"] == "pass"                                # the clip's check, kept with it
    assert after["media"]["videos"]["final"] == "media/clips/walk.mp4" and after["media"]["prefix"].endswith("fauna_sprout_walk/")
    assert after["cost"]["stages"]["demo"]["billableSeconds"] == 100                         # the demo job's cost is in the training's
    assert call(app, "POST", f"/v1/trainings/{tid}/demo", {})[0] == 409                      # it has a clip now
    code, again = call(app, "POST", f"/v1/trainings/{tid}/demo", {"force": True})            # unless asked to record it again
    assert code == 202 and again["demo"]["status"] == "running" and job_name(tid, "demo", 2) in sm.jobs
    assert again["media"]["videos"]["final"] == "media/clips/walk.mp4"                      # the old clip stays until the new one is there


def test_a_demo_that_fails_leaves_the_training_succeeded_and_can_be_retried(renv):
    app, store, sm = renv
    tid = _finished(renv)
    assert call(app, "POST", f"/v1/trainings/{tid}/demo", {})[0] == 202
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "demo"), status="Failed", FailureReason="CUDA out of memory"))
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "succeeded" and d["demo"]["status"] == "failed" and "CUDA" in d["demo"]["failureReason"]
    assert call(app, "POST", f"/v1/trainings/{tid}/demo", {})[0] == 202                      # again, under a new job name
    assert job_name(tid, "demo", 2) in sm.jobs
    _demo_json(sm, tid, ok=False, video=None, errors=["no clip (the video run exited 1; see video.log)"])
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "demo", 2)))
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["demo"]["status"] == "failed" and "no clip" in d["demo"]["failureReason"] and not (d.get("media") or {}).get("videos", {}).get("final")


def test_a_demo_is_refused_when_it_does_not_apply(renv):
    app, store, sm = renv
    code, t = call(app, "POST", "/v1/trainings", REQ)                     # still training: nothing to play yet
    assert call(app, "POST", f"/v1/trainings/{t['trainingId']}/demo", {})[0] == 409
    assert call(app, "POST", "/v1/trainings/20200101-000000-aaaaaa/demo", {})[0] == 404
    code, cart = call(app, "POST", "/v1/trainings", {"recipe": "isaaclab_cartpole", "modelName": "cart_d", "acceptLicence": True})
    assert code == 202
    assert call(app, "POST", f"/v1/trainings/{cart['trainingId']}/demo", {})[0] == 400  # the other RL recipes record their own reel


def test_a_demo_job_holds_an_instance_and_carries_the_trainings_plugin(renv):
    app, store, sm = renv
    sm.objects[f"sources/{BUNDLE}/_manifest.json"] = MANIFEST
    body = {**REQ, "modelName": "sprout_plug_demo", "component": {"bundle": BUNDLE, "params": {"delta": 0.5}},
            "hyperparameters": {"agent.algorithm.class_name": "HIMPPOHuber"}}
    tid = _finished(renv, **{k: v for k, v in body.items() if k not in ("recipe", "acceptLicence")})
    assert call(app, "POST", f"/v1/trainings/{tid}/demo", {})[0] == 202
    hp = sm.jobs[job_name(tid, "demo")]["spec"]["HyperParameters"]
    assert hp["component_s3"] == f"s3://data/sources/{BUNDLE}/" and "HIMPPOHuber" in hp["overrides"]     # so its checkpoint loads
    inst = sm.jobs[job_name(tid, "demo")]["spec"]["ResourceConfig"]["InstanceType"]
    assert inst in trainings._busy_types(store)                                          # another job cannot take its instance
    assert inst not in trainings._busy_types(store, but=tid)


def test_the_demo_commands_walk_forward_turn_and_step_sideways_within_the_evaluations_ranges():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "images" / "rl" / "trainer"))
    import fauna_common as fc
    assert fc.demo_command(0) == (0.0, 0.0, 0.0)                                   # stands first
    assert fc.demo_command(60) == (0.4, 0.0, 0.0)                                  # then walks forward (after 1 s)
    assert fc.demo_command(int(4.5 * 50)) == (0.3, 0.0, 0.6)                       # walks and turns
    assert fc.demo_command(int(7.5 * 50)) == (0.2, 0.25, 0.0)                      # steps sideways
    assert fc.demo_command(499) == (0.4, 0.0, 0.0) and fc.demo_command(5000) == (0.4, 0.0, 0.0)
    assert sum(sec for sec, _ in fc.DEMO_SCHEDULE) == 10.0                         # one 500-step clip
    for _, (vx, vy, wz) in fc.DEMO_SCHEDULE:                                       # inside the evaluation's command ranges
        assert abs(vx) <= 0.4 and abs(vy) <= 0.3 and abs(wz) <= 0.8


def _pending(sm, name):
    sm.jobs[name].update(TrainingJobStatus="InProgress", SecondaryStatus="Pending", BillableTimeInSeconds=0,
                         SecondaryStatusTransitions=[{"StatusMessage": "Training job waiting for capacity"}])


def test_a_demo_recorded_again_has_its_own_clock_and_is_not_moved_at_once(renv):
    """A re-record kept the first request's start time, so its job looked 45 minutes old, was moved at once, and was moved again at
    every poll: 87 jobs in a minute."""
    app, store, sm = renv
    tid = _finished(renv)
    assert call(app, "POST", f"/v1/trainings/{tid}/demo", {})[0] == 202
    _demo_json(sm, tid)
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "demo")))
    trainings._set(store, tid, {"demo": {**trainings._get(store, tid)["demo"], "startedAt": "2020-01-01T00:00:00Z"}})   # long ago
    code, again = call(app, "POST", f"/v1/trainings/{tid}/demo", {"force": True})
    assert code == 202 and again["demo"]["startedAt"] > "2026-01-01" and not again["demo"].get("attempts")
    name = again["demo"]["job"]
    assert name == job_name(tid, "demo", 2)
    _pending(sm, name)
    for _ in range(5):                                                   # five polls of a job that has waited seconds
        after = trainings.advance_demo(store, sm, tid)
    assert after["demo"]["job"] == name and after["demo"]["status"] == "running" and not after["demo"].get("attempts")
    assert len([n for n in sm.jobs if n.startswith(f"rs-{tid}-demo")]) == 2         # no more jobs were started


def test_a_demo_waiting_too_long_for_an_instance_moves_a_few_times_and_then_stays(renv, monkeypatch):
    app, store, sm = renv
    monkeypatch.setattr(training_jobs, "CAPACITY_FALLBACK_S", 0)
    tid = _finished(renv)
    assert call(app, "POST", f"/v1/trainings/{tid}/demo", {})[0] == 202
    seen = []
    for _ in range(8):
        cur = trainings._get(store, tid)["demo"]
        if cur["status"] != "running":
            break
        seen.append(cur["job"])
        _pending(sm, cur["job"])
        trainings._set(store, tid, {"demo": {**cur, "startedAt": "2020-01-01T00:00:00Z"}})   # it has waited long enough
        trainings.advance_demo(store, sm, tid)
    final = trainings._get(store, tid)["demo"]
    assert len(set(seen)) == trainings.DEMO_MAX_MOVES + 1                                   # the first job and three moves
    assert seen[-3:] == [seen[-1]] * 3 and final["status"] == "running"                     # then it stays where it is, still running
    assert len([n for n in sm.jobs if n.startswith(f"rs-{tid}-demo")]) == trainings.DEMO_MAX_MOVES + 1


def test_a_demo_never_adopts_a_finished_job_of_the_same_name(renv):
    """After the runaway restarts the record's attempt counter was behind the real job names: the next request got the name of a
    stopped job, was told "already started", and failed at the first poll."""
    app, store, sm = renv
    tid = _finished(renv)
    for n in range(2, 6):                                           # stopped jobs left by earlier tries, names the record does not know
        sm.jobs[job_name(tid, "demo", n)] = {"spec": {}, "TrainingJobStatus": "Stopped", "SecondaryStatus": "Stopped"}
    trainings._set(store, tid, {"demo": {"status": "failed", "job": job_name(tid, "demo"), "attempt": 1, "instanceType": "ml.g5.4xlarge"}})
    code, d = call(app, "POST", f"/v1/trainings/{tid}/demo", {})
    assert code == 202 and d["demo"]["status"] == "running"
    assert d["demo"]["job"] == job_name(tid, "demo", 6) and d["demo"]["attempt"] == 6
    assert sm.jobs[d["demo"]["job"]]["spec"]["HyperParameters"]["demo"] == "true"       # a new job, really created


def test_the_demo_camera_is_pinned_where_the_robot_starts_and_every_frame_is_checked():
    """fauna-lab's recorder moves its camera with the robot, so a walking robot looked still in the clip; headless, the renderer's
    own camera must move too (dev/demo-video-recording.md). The pinned frame source measures the drawn robot every frame."""
    import types as _t

    import fauna_clip
    import numpy as np

    class T(list):
        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return list(self)

    views, moved = [], []

    class Vis:
        cfg = _t.SimpleNamespace(visualizer_type="kit")
        _controlled_camera_path = "/OmniverseKit_Persp"
        _rgb_render_product = "product"

        def set_camera_view(self, eye, look):
            views.append((eye, look))

        def render_rgb_array(self):
            return np.zeros((64, 64, 3), dtype=np.uint8)

    robot = _t.SimpleNamespace(data=_t.SimpleNamespace(root_pos_w=[T([8.0, -16.0, 0.76])]))
    base_env = _t.SimpleNamespace(scene={"robot": robot}, sim=_t.SimpleNamespace(visualizers=[Vis()]))
    rec = _t.SimpleNamespace(_frame_source=lambda: "followed")
    vec = _t.SimpleNamespace(env=_t.SimpleNamespace(recorder=rec, env=None, unwrapped=base_env), unwrapped=base_env)
    seg = np.zeros((720, 1280), dtype=np.int32)
    seg[300:500, 600:700] = 7                                       # the robot's pixels, where the renderer drew it
    labels = {"7": "/World/envs/env_0/Robot/pelvis/visuals", "1": "/World/ground"}
    attached = []
    check = fauna_clip.pin_camera(
        _t.SimpleNamespace(_env=vec), robot_root="/World/envs/env_0/Robot",
        move_renderer_camera=lambda eye, look, path: moved.append((eye, look, path)),
        segmentation=lambda product: attached.append(product) or "annotator",
        read_segmentation=lambda annotator: (seg, labels), intrinsics=lambda path: (18.0, 20.955))
    assert check is not None
    robot.data.root_pos_w = [T([9.5, -16.0, 0.7])]                # the robot walked on: the camera stays
    assert rec._frame_source().shape == (64, 64, 3) and rec._frame_source().shape == (64, 64, 3)
    eye, look = views[-1]
    assert eye == pytest.approx((7.0, -20.0, 0.76 + 1.6)) and look == pytest.approx((9.2, -16.0, 0.76 + 0.4))
    assert views[0] == views[-1] and moved[-1] == (eye, look, "/OmniverseKit_Persp")   # the renderer's camera moved too
    assert attached == ["product"]                                  # segmentation on the clip's own render product
    first, second = check.rows
    assert first["px"] is None and second["px"] == 200 * 100 and second["cx"] == pytest.approx(649.5)
    assert second["proj"] is not None and check.result()["frames"] == 2
    no_rec = _t.SimpleNamespace(_env=_t.SimpleNamespace(env=None, unwrapped=base_env))
    assert fauna_clip.pin_camera(no_rec, robot_root="/r", move_renderer_camera=print, segmentation=None,
                                 read_segmentation=print, intrinsics=lambda p: None) is None   # nothing to pin


def test_a_clip_whose_render_does_not_follow_the_physics_is_not_published(tmp_path, monkeypatch):
    """The CPU play config drew the robot in its first pose while the physics walked it 1.5 m; on the GPU the headless renderer drew
    no robot at all. The job renders on the GPU and publishes a clip only when the render check passes (or the policy itself stands)."""
    fauna_job = _job_module(tmp_path, monkeypatch)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("inference:\n  num_envs: 1\n  device: cpu\n")
    calls = []
    cases = (("frozen", {"verdict": "robot-drawn-frozen", "publishable": False}, False),
             ("absent", {"verdict": "robot-not-drawn", "publishable": False}, False),
             ("unchecked", None, False),
             ("stands", {"verdict": "robot-did-not-walk", "publishable": True}, True),
             ("walks", PASS, True))
    for name, check, attached in cases:
        work = tmp_path / name
        work.mkdir()
        monkeypatch.setattr(fauna_job.base, "OUT", work)
        monkeypatch.setattr(fauna_job.base, "run", _fake_run(calls, work, moved=1.49, check=check))
        out: dict = {}
        fauna_job.record_video({}, out, Path("/w/model_5.pt"), cfg, work, ["isaaclab.sh", "-p"], [])
        assert ("final" in out["media"]["videos"]) is attached, name
        assert (work / "media/clips/walk.mp4").exists() is attached, name        # a refused clip is not left to be uploaded
        assert out["media"]["renderCheck"]["verdict"] == (check or {"verdict": "no-render-check"})["verdict"]
        assert attached or "does not show the simulation" in out["media"]["errors"][-1]
        assert yaml.safe_load((work / "video_config.yaml").read_text())["inference"]["device"] == "cuda:0"