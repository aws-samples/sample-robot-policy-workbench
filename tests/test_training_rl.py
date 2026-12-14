"""RL training (design §5.11): the Isaac Lab recipes, the rsl_rl log parser, the smoke gate, the registered policy
bundle and the API's state machine against a fake SageMaker (no AWS). The job driver (images/rl) ran on SageMaker
(design §5.11a); here only what can run without Isaac Sim is tested."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
from fixture_packages import TREE  # noqa: E402
os.environ["PACKAGES_DIR"] = str(TREE)
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "api")]

from robots_sim_api import catalog, trainings  # noqa: E402
from robots_sim_api.app import build_app  # noqa: E402
from robots_sim_api.runs import ArtifactStore, InMemoryRunStore  # noqa: E402
from robots_sim_api.training_monitor import health, log_view  # noqa: E402
from robots_sim_contracts.training import (MEDIA_MAX_S, RL_BUNDLE_FILES, RL_RECIPES, checkpoint_prefix, job_name,  # noqa: E402
                                           published_prefix, rl_max_runtime_seconds, rl_model_doc, rl_smoke_gate)
from robots_sim_contracts.training_metrics import RslRlParser, parse_metrics_line  # noqa: E402

from test_api import FakeLauncher, call  # noqa: E402
from test_training import FakeSageMaker  # noqa: E402

BLOCK = """
################################################################################
                          Learning iteration {i}/{n}

                            Total steps: 9928704
                       Steps per second: 68882
                        Mean value loss: 0.3657
                    Mean surrogate loss: -0.0070
                            Mean reward: {r}
                    Mean episode length: 936.50
     Metrics/base_velocity/error_vel_xy: 1.3779
       Episode_Termination/body_contact: 0.1846
--------------------------------------------------------------------------------
                         Iteration time: 1.43s
                           Time elapsed: 0:02:28
"""
GOOD = {"train_rc": 0, "train": {"iterations_logged": 30, "last_iteration": [30, 30], "median_iteration_s": 0.9,
                                 "first_reward": 0.8, "last_reward": 4.1, "median_env_steps_per_s": 5e4},
        "exported": True, "bundle_check": {"ok": True, "obs_dim": 48, "action_dim": 12}, "train_wall_s": 70}


def _load_job():
    spec = importlib.util.spec_from_file_location("rl_job", ROOT / "images" / "rl" / "trainer" / "rl_job.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ----------------------------------------------------------------------------- contracts


def test_rsl_rl_parser_turns_a_block_into_one_point():
    p, pts = RslRlParser(), []
    for i in range(3):
        for line in BLOCK.format(i=i, n=3, r=10 * i).splitlines():
            pt = p.feed("\x1b[1m" + line + "\x1b[0m")           # Isaac Lab's log carries ANSI codes
            if pt:
                pts.append(pt)
    assert [x["step"] for x in pts] == [1, 2, 3] and pts[0]["total"] == 3
    x = pts[2]
    assert x["reward"] == 20 and x["loss"] == 0.3657 and x["ep_len"] == 936.5 and x["env_steps_per_s"] == 68882
    assert x["error_vel_xy"] == 1.3779 and x["body_contact"] == 0.1846 and x["iteration_s"] == 1.43
    assert x["rate"] == pytest.approx(0.6993, abs=1e-4)
    assert RslRlParser().feed("Iteration time: 1.0s") is None              # nothing before the first header


def test_metrics_lines_round_trip_for_the_monitor():
    from robots_sim_contracts.training_metrics import format_metrics_line

    pt = {"step": 5, "total": 50, "loss": 0.2, "reward": 3.5, "rate": 0.9}
    assert parse_metrics_line("2026 " + format_metrics_line(pt)) == pt
    # CloudWatch folds un-timestamped following lines into the event (seen on the first platform job)
    assert parse_metrics_line(format_metrics_line(pt) + "\n      Time elapsed: 0:00:20\n   ") == pt


def test_sagemaker_scrapes_every_rl_metric():
    import re

    from robots_sim_contracts.training_metrics import RL_METRIC_DEFINITIONS, format_metrics_line

    p = RslRlParser()
    pts = [x for x in (p.feed(line) for line in BLOCK.format(i=0, n=3, r=7.5).splitlines()) if x]
    line = format_metrics_line(pts[0])
    for d in RL_METRIC_DEFINITIONS:
        m = re.search(d["Regex"], line)
        assert m, d["Name"]
        assert float(m.group(1)) == pytest.approx(float(pts[0][d["Name"].split(":")[1]]))


def test_rl_recipes():
    spot = RL_RECIPES["isaaclab_spot_flat"]
    assert spot["task"] == "IsaacContrib-Velocity-Flat-Spot" and spot["presets"] == "physics=isaacsim_physx"
    assert spot["robot"] == "quadruped" and spot["policy_type"] == "isaaclab_locomotion"
    for name, r in RL_RECIPES.items():
        assert r["smoke"]["iterations"] < r["defaults"]["iterations"] and r["licence"]["requires_accept"], name
    assert rl_max_runtime_seconds(4000, 1.2) == 20 * 60 + 9600


def test_smoke_gate():
    assert rl_smoke_gate(GOOD) == (True, [], 0.9)
    ok, why, _ = rl_smoke_gate({**GOOD, "train_rc": 1, "exported": False})
    assert not ok and any("exited 1" in w for w in why) and any("not exported" in w for w in why)
    ok, why, _ = rl_smoke_gate({**GOOD, "bundle_check": {"ok": False, "error": "shape"}})
    assert not ok and "does not load" in why[0]
    ok, why, _ = rl_smoke_gate({**GOOD, "train": {**GOOD["train"], "last_reward": float("nan")}})
    assert not ok and "reward" in why[0]
    assert not rl_smoke_gate({})[0]


def test_model_doc_is_a_locomotion_bundle():
    t = {"trainingId": "t1", "recipe": "isaaclab_spot_flat", "modelName": "spot_v2", "iterations": 4000, "numEnvs": 4096,
         "seed": 42, "instanceType": "ml.g7e.2xlarge"}
    doc = rl_model_doc(t, GOOD, {"files": {"policy.pt": "ab"}, "source_run": "2026-11-18_11-38-55"})
    assert doc["policy_type"] == "isaaclab_locomotion" and doc["robots"] == ["quadruped"] and doc["weights"] == "."
    assert doc["bundle"]["sha256"] == {"policy.pt": "ab"} and "0.8 -> 4.1" in doc["reported"]["result"]
    assert rl_model_doc({**t, "recipe": "isaaclab_cartpole"}, GOOD, None)["robots"] == []


# ----------------------------------------------------------------------------- the job driver (no Isaac Sim)


def test_job_prunes_old_checkpoints_and_parses_the_train_log(tmp_path):
    job = _load_job()
    run = tmp_path / "rsl_rl" / "spot" / "2026"
    run.mkdir(parents=True)
    for i in (0, 50, 100, 150, 200):
        (run / f"model_{i}.pt").write_bytes(b"x")
    (run / "events.out").write_bytes(b"e")
    job.prune_once(tmp_path, 3)
    assert sorted(p.name for p in run.iterdir()) == ["events.out", "model_100.pt", "model_150.pt", "model_200.pt"]
    (run / "model_200.pt.sagemaker-uploaded").write_bytes(b"")     # SageMaker's marker must never be chosen
    assert job.newest_checkpoint(tmp_path).name == "model_200.pt"
    log = tmp_path / "train.log"
    log.write_text("".join(BLOCK.format(i=i, n=3, r=i) for i in range(3)))
    s = job.parse_train_log(log)
    assert s["last_iteration"] == (3, 3) and s["last_reward"] == 2.0 and s["median_iteration_s"] == 1.43


# ----------------------------------------------------------------------------- the API


class RlSageMaker(FakeSageMaker):
    def config(self):
        return {**super().config(), "rlImageParam": "/robots-sim/training/rl-image"}

    def rl_image_uri(self):
        return "1.dkr.ecr.eu-west-2.amazonaws.com/robots-sim/rl@sha256:" + "b" * 64

    def list_objects(self, prefix):
        return [{"key": k, "size": 1, "modified": 0.0} for k in self.objects if k.startswith(prefix)]


@pytest.fixture()
def renv():
    catalog._CACHE.update(at=0.0, data=None)
    store, sm, launcher = InMemoryRunStore(), RlSageMaker(), FakeLauncher()
    app = build_app(store, launcher, ArtifactStore(None), training=sm)
    app.launcher = launcher
    return app, store, sm


REQ = {"recipe": "isaaclab_spot_flat", "modelName": "spot_v2", "iterations": 4000, "acceptLicence": True}


def _publish(sm, tid, stage, summary, files=RL_BUNDLE_FILES):
    prefix = f"{checkpoint_prefix(tid, stage)}isaaclab_spot_flat/published/"
    sm.objects[prefix + "SUMMARY.json"] = summary
    for f in files:
        sm.objects.setdefault(prefix + f, {"files": {"policy.pt": "ab"}} if f == "BUNDLE.json" else "x")


def test_rl_training_end_to_end(renv):
    app, store, sm = renv
    code, rec = call(app, "GET", "/v1/training/recipes")
    spot = next(r for r in rec["items"] if r["name"] == "isaaclab_spot_flat")
    assert code == 200 and spot["kind"] == "rl" and spot["robot"] == "quadruped" and spot["defaults"]["iterations"] == 4000
    assert [i["name"] for i in spot["instanceTypes"]][0] == "ml.g7e.2xlarge"
    assert call(app, "POST", "/v1/trainings", {**REQ, "acceptLicence": False})[0] == 400
    assert call(app, "POST", "/v1/trainings", {**REQ, "spot": "yes"})[0] == 400
    assert call(app, "POST", "/v1/trainings", {**REQ, "iterations": 5})[0] == 400
    code, t = call(app, "POST", "/v1/trainings", REQ)
    assert code == 202, t
    tid = t["trainingId"]
    assert t["kind"] == "rl" and t["stage"] == "smoke" and t["datasetId"] is None and t["robot"] == "quadruped"
    spec = sm.jobs[job_name(tid, "smoke")]["spec"]
    assert spec["AlgorithmSpecification"]["TrainingImage"].endswith("robots-sim/rl@sha256:" + "b" * 64)
    assert spec["EnableNetworkIsolation"] is False and "InputDataConfig" not in spec
    hp = spec["HyperParameters"]
    assert hp["task"] == "IsaacContrib-Velocity-Flat-Spot" and hp["max_iterations"] == "30" and hp["num_envs"] == "256"
    assert hp["presets"] == "physics=isaacsim_physx" and hp["recipe"] == "isaaclab_spot_flat"
    assert "CheckpointConfig" not in spec           # SageMaker's checkpoint sync stalled the jobs; the job uploads itself
    assert hp["publish_s3"] == f"s3://data/{checkpoint_prefix(tid, 'smoke')}isaaclab_spot_flat/published/"
    # smoke passes -> train with the recipe's time limit and the real size
    _publish(sm, tid, "smoke", GOOD)
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    train = sm.jobs[job_name(tid, "train")]["spec"]
    assert train["HyperParameters"]["max_iterations"] == "4000" and train["HyperParameters"]["num_envs"] == "4096"
    # + the reel, the reference and the evaluation episodes (design §5.11)
    assert train["StoppingCondition"]["MaxRuntimeInSeconds"] == rl_max_runtime_seconds(4000, 1.2) + MEDIA_MAX_S
    # train completes -> the bundle is registered as a model
    _publish(sm, tid, "train", {**GOOD, "train": {**GOOD["train"], "last_iteration": [4000, 4000], "last_reward": 291.3}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    code, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "succeeded" and d["model"]["policy_type"] == "isaaclab_locomotion"
    assert d["result"]["lastReward"] == 291.3 and d["result"]["iterations"] == 4000
    model_yaml = yaml.safe_load(sm.objects[published_prefix(tid, "isaaclab_spot_flat") + "model.yaml"])
    assert model_yaml["weights"] == "." and model_yaml["robots"] == ["quadruped"]
    _, cat = call(app, "GET", "/v1/catalog")
    m = next(x for x in cat["models"] if x["name"] == "spot_v2")
    assert m["trained"] and m["policy_type"] == "isaaclab_locomotion" and m["control_stacks"] == []
    assert call(app, "POST", "/v1/trainings", REQ)[0] == 409                     # the name is taken


def test_failed_smoke_stops_before_the_train_job(renv):
    app, store, sm = renv
    _, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_bad"})
    tid = t["trainingId"]
    _publish(sm, tid, "smoke", {**GOOD, "bundle_check": {"ok": False, "error": "wrong width"}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "failed" and "wrong width" in d["failureReason"] and job_name(tid, "train") not in sm.jobs


def test_a_finished_job_without_a_bundle_registers_nothing(renv):
    app, store, sm = renv
    _, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_nobundle", "smoke": False})
    tid = t["trainingId"]
    assert t["stage"] == "train"
    _publish(sm, tid, "train", GOOD, files=("SUMMARY.json", "policy.pt"))
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "failed" and "lacks" in d["failureReason"] and "model" not in d or not d.get("model")
    sm.objects.clear()
    _, t2 = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_nosummary", "smoke": False})
    trainings.on_job_event(store, sm, sm.finish(job_name(t2["trainingId"], "train")))
    _, d2 = call(app, "GET", f"/v1/trainings/{t2['trainingId']}")
    assert d2["status"] == "failed" and "no SUMMARY.json" in d2["failureReason"]


# ----------------------------------------------------------------------------- the monitor reads RL logs


def _events(rewards):
    out = []
    for i, r in enumerate(rewards):
        out.append((1000 * i, "[metrics] " + json.dumps({"step": i + 1, "total": 100, "loss": 0.3, "reward": r, "rate": 0.9})))
    return out


def test_monitor_flags_a_flat_or_diverged_reward():
    flat = log_view(_events([5.0] * 25))
    codes = {h["code"] for h in health(None, flat, {}, [], None, None, 0)}
    assert "reward_flat" in codes and "loss_rising" not in codes
    rising = log_view(_events([float(i) for i in range(25)]))
    assert not {h["code"] for h in health(None, rising, {}, [], None, None, 0)} & {"reward_flat", "reward_not_finite"}
    bad = log_view(_events([1.0, float("nan")]))
    assert "reward_not_finite" in {h["code"] for h in health(None, bad, {}, [], None, None, 0)}


# ----------------------------------------------------------------------------- running a trained policy


QUAD = {"robot": "quadruped", "scene": "warehouse_demo", "task": "waypoint_nav", "controller": "nav2_waypoints", "episodes": 1}


def test_a_run_selects_the_robots_locomotion_policy(renv):
    app, store, sm = renv
    launcher = app.launcher
    # a packaged model
    code, run = call(app, "POST", "/v1/runs", {**QUAD, "model": "spot_fixture"})
    assert code == 202, run
    env = launcher.launched[-1][1]
    assert run["model"] == "spot_fixture" and env["MODEL"] == "spot_fixture"
    assert env["FIRMWARE_MODEL"] == "1" and "MODEL_PREFIX" not in env           # fetched from packages/models/
    # no model: the bundled policy, nothing set
    code, run = call(app, "POST", "/v1/runs", QUAD)
    assert code == 202 and run.get("model") is None
    assert "MODEL" not in launcher.launched[-1][1] and "FIRMWARE_MODEL" not in launcher.launched[-1][1]
    # a robot without firmware policies, and a model of another kind
    code, err = call(app, "POST", "/v1/runs", {**QUAD, "robot": "rover", "model": "spot_fixture"})
    assert code == 400 and "takes no policy" in err["error"]
    code, err = call(app, "POST", "/v1/runs", {**QUAD, "model": "smolvla_pickorange_15k"})
    assert code == 400 and "can run" in err["error"] and "spot_fixture" in err["error"]
    # a model trained here is fetched from where its job published it
    _, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_v3", "smoke": False})
    tid = t["trainingId"]
    _publish(sm, tid, "train", GOOD)
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    _, cat = call(app, "GET", "/v1/catalog")
    assert "spot_v3" in next(r for r in cat["robots"] if r["name"] == "quadruped")["firmware_models"]
    assert "spot_v3" not in next(r for r in cat["robots"] if r["name"] == "rover")["firmware_models"]
    code, run = call(app, "POST", "/v1/runs", {**QUAD, "model": "spot_v3"})
    assert code == 202, run
    env = launcher.launched[-1][1]
    assert env["MODEL"] == "spot_v3" and env["FIRMWARE_MODEL"] == "1"
    assert env["MODEL_PREFIX"] == published_prefix(tid, "isaaclab_spot_flat").rstrip("/")


# ----------------------------------------------------------------------------- an expert and its demonstrations


def test_expert_recipe_records_demonstrations_and_registers_a_dataset(renv):
    app, store, sm = renv
    body = {"recipe": "isaaclab_so101_lift", "modelName": "so101_lift_expert", "iterations": 1500, "acceptLicence": True}
    code, t = call(app, "POST", "/v1/trainings", body)
    assert code == 202, t
    tid, dsid = t["trainingId"], t["expertDatasetId"]
    hp = sm.jobs[job_name(tid, "smoke")]["spec"]["HyperParameters"]
    assert hp["task"] == "RobotsSim-Lift-Cube-SO101" and hp["record_episodes"] == "2" and "dataset_s3" not in hp
    assert hp["robot_yaml_s3"] == "s3://data/packages/robots/so101/robot.yaml"
    prefix = lambda stage: f"{checkpoint_prefix(tid, stage)}isaaclab_so101_lift/published/"  # noqa: E731
    # a smoke test whose recorder failed stops the job
    bad = {**GOOD, "dataset": {"ok": False, "error": "the recorder exited 1"}}
    ok, why, _ = rl_smoke_gate(bad)
    assert not ok and "not recorded" in why[0]
    for f in RL_BUNDLE_FILES:
        sm.objects[prefix("smoke") + f] = {"files": {}} if f == "BUNDLE.json" else "x"
    sm.objects[prefix("smoke") + "SUMMARY.json"] = {**GOOD, "dataset": {"ok": True, "episodes": 2}}
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    hp = sm.jobs[job_name(tid, "train")]["spec"]["HyperParameters"]
    assert hp["record_episodes"] == "60" and hp["dataset_s3"] == f"s3://data/datasets/{dsid}/dataset/"
    cams = [{"key": "observation.images.front", "shape": [480, 640, 3], "dtype": "video"},
            {"key": "observation.images.wrist", "shape": [480, 640, 3], "dtype": "video"}]
    names = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
    for f in RL_BUNDLE_FILES:
        sm.objects[prefix("train") + f] = {"files": {}} if f == "BUNDLE.json" else "x"
    sm.objects[prefix("train") + "SUMMARY.json"] = {**GOOD, "dataset": {
        "ok": True, "episodes": 60, "successes": 41, "frames": 10800, "fps": 30, "cameras": cams, "state": names,
        "action": names, "s3": f"s3://data/datasets/{dsid}/dataset/"}}
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "succeeded" and d["expertDataset"] == {"datasetId": dsid, "episodes": 60, "successes": 41}
    _, ds = call(app, "GET", f"/v1/datasets/{dsid}")
    assert ds["status"] == "succeeded" and ds["origin"] == "isaaclab_expert" and ds["robot"] == "so101"
    # the demonstrations train SmolVLA like any dataset
    from robots_sim_contracts.training import dataset_fit
    assert dataset_fit("smolvla", ds) == []
    code, ft = call(app, "POST", "/v1/trainings", {"dataset": dsid, "recipe": "smolvla", "modelName": "lift_from_expert"})
    assert code == 202, ft
    assert sm.jobs[job_name(ft["trainingId"], ft["stage"])]["spec"]["InputDataConfig"][0]["DataSource"]["S3DataSource"][
        "S3Uri"] == f"s3://data/datasets/{dsid}/dataset/"


# ----------------------------------------------------------------------------- multi-GPU, queueing


class MultiGpuSageMaker(RlSageMaker):
    def config(self):
        return {**super().config(), "instanceTypes": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g7e.12xlarge", "ml.g6.12xlarge"]}


def test_multi_gpu_and_hyperparameters(renv):
    app, store, _ = renv
    sm = MultiGpuSageMaker()
    from robots_sim_api.app import build_app
    app = build_app(store, FakeLauncher(), ArtifactStore(None), training=sm)
    body = {**REQ, "modelName": "spot_mgpu", "instanceType": "ml.g6.12xlarge", "smoke": False,
            "hyperparameters": {"agent.algorithm.learning_rate": 3e-4}}
    code, t = call(app, "POST", "/v1/trainings", body)
    assert code == 202, t
    hp = sm.jobs[job_name(t["trainingId"], "train")]["spec"]["HyperParameters"]
    assert hp["num_gpus"] == "4" and hp["overrides"] == "agent.algorithm.learning_rate=0.0003"
    for bad in ({"agent.algorithm.learning_rate": 1.0}, {"env.sim.dt": 0.1}, {"agent.algorithm.gamma": "x"}):
        code, err = call(app, "POST", "/v1/trainings", {**body, "modelName": "spot_bad", "hyperparameters": bad})
        assert code == 400 and "hyperparameters" in err["error"]


def test_jobs_run_one_per_instance_type_at_a_time(renv):
    _, store, _ = renv
    sm = MultiGpuSageMaker()
    from robots_sim_api.app import build_app
    app = build_app(store, FakeLauncher(), ArtifactStore(None), training=sm)
    ts = []
    for n, (seed, lr) in enumerate(((1, 3e-4), (1, 1e-3), (2, 3e-4), (2, 1e-3)), 1):
        code, t = call(app, "POST", "/v1/trainings", {
            "recipe": "isaaclab_spot_flat", "modelName": f"spot_q_{n}", "acceptLicence": True, "iterations": 500,
            "smoke": False, "seed": seed, "hyperparameters": {"agent.algorithm.learning_rate": lr}})
        assert code == 202, t
        ts.append(t)
    ts = [call(app, "GET", f"/v1/trainings/{t['trainingId']}")[1] for t in ts]
    # one job per instance type; the second takes the recipe's next single-GPU type (capacity fallback)
    assert [t["status"] for t in ts] == ["running", "running", "waiting", "waiting"]
    assert [t["instanceType"] for t in ts[:2]] == ["ml.g7e.2xlarge", "ml.g7e.4xlarge"]
    first = sm.jobs[job_name(ts[0]["trainingId"], "train")]["spec"]["HyperParameters"]
    assert first["seed"] == "1" and first["overrides"] == "agent.algorithm.learning_rate=0.0003"
    # the first fails: the next starts on the freed instance type
    trainings.on_job_event(store, sm, sm.finish(job_name(ts[0]["trainingId"], "train"), status="Failed"))
    # the next starts on the freed instance type (oldest first; ids made in the same second tie)
    waiting = [call(app, "GET", f"/v1/trainings/{t['trainingId']}")[1] for t in ts[2:]]
    started = [d for d in waiting if d["status"] == "running"]
    assert len(started) == 1 and started[0]["instanceType"] == "ml.g7e.2xlarge"
    assert sm.jobs[job_name(started[0]["trainingId"], "train")]["spec"]["HyperParameters"]["seed"] == "2"
    # a waiting one can be cancelled without a job
    left = next(d for d in waiting if d["status"] == "waiting")
    code, c = call(app, "POST", f"/v1/trainings/{left['trainingId']}/cancel")
    assert code == 200 and c["status"] == "cancelled"
    assert call(app, "POST", "/v1/training-sweeps", {"recipe": "isaaclab_spot_flat"})[0] == 404


def _load_recorder():
    sys.path.insert(0, str(ROOT / "images" / "dataset"))
    spec = importlib.util.spec_from_file_location("record_expert", ROOT / "images" / "rl" / "trainer" / "record_expert.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_recorder_labels_and_writes_episodes(tmp_path):
    """The recorder's episode logic without Isaac Sim: success labels, minimum length, and a LeRobot v3 dataset from it
    (a slip that nested the write under the frame-dump branch once made a job record nothing, for ever)."""
    import io

    import numpy as np
    from PIL import Image

    rec = _load_recorder()
    assert rec.held_mask([False, False, True, True, True]).tolist() == [False, False, True, True, True]
    assert rec.held_mask([True, True, False]).tolist() == [False, False, False]
    assert rec.held_mask([True, True]).tolist() == [True, True] and rec.held_mask([]).tolist() == []
    buf = io.BytesIO()
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(buf, format="JPEG")
    jpg = buf.getvalue()

    def episode(n, lifted_from):
        return {"t": [i / 30 for i in range(n)], "state": [[0.0] * 6] * n, "action": [[1.0] * 6] * n, "reward": [0.5] * n,
                "lifted": [i >= lifted_from for i in range(n)],
                "images": {"observation.images.front": [jpg] * n, "observation.images.wrist": [jpg] * n}}
    assert rec.episode_from_buffer(episode(5, 0), "Lift", 0) is None
    ok, bad = rec.episode_from_buffer(episode(40, 10), "Lift", 0), rec.episode_from_buffer(episode(40, 99), "Lift", 1)
    assert ok.meta["success"] and not bad.meta["success"] and ok.done[-1] and not ok.done[:-1].any()
    import yaml

    from robots_sim_contracts.dataset import dataset_spec
    from robots_sim_dataset.lerobot_v3 import LeRobotV3Writer

    spec = dataset_spec(yaml.safe_load((ROOT / "packages/robots/so101/robot.yaml").read_text()))
    w = LeRobotV3Writer(tmp_path / "ds", spec, fps=30, vcodec="h264")
    w.add_episode(ok)
    w.add_episode(bad)
    info = w.finalize({"robots_sim": {"source": "isaaclab_expert"}})
    assert info["total_episodes"] == 2 and info["total_frames"] == 80


# ----------------------------------------------------------------------------- demo media, reference, evaluation (design §5.11)


def test_reel_keeps_and_picks_the_checkpoints_closest_to_its_targets():
    from robots_sim_contracts.training import reel_keep, reel_pick, reel_targets

    assert reel_targets(4000) == [0, 400, 2000, 3999]
    assert reel_targets(1, [0, 1]) == [0]
    saved = list(range(0, 4000, 50)) + [3999]
    keep = reel_keep(saved, reel_targets(4000), newest=2)
    # per target the neighbours below and above (stable as training goes on), plus the newest two
    assert keep == {0, 400, 2000, 3950, 3999}
    assert reel_pick(sorted(keep), reel_targets(4000)) == [0, 400, 2000, 3999]
    assert reel_pick([0, 49], [0, 5, 49]) == [0, 49]                   # no repeats


def test_job_prunes_to_the_reel_and_the_newest(tmp_path):
    job = _load_job()
    run = tmp_path / "rsl_rl" / "cartpole" / "2026"
    run.mkdir(parents=True)
    for i in (0, 50, 100, 150, 200, 249):
        (run / f"model_{i}.pt").write_bytes(b"x")
    job.prune_once(tmp_path, 2, [0, 25, 125, 249])
    assert sorted(p.name for p in run.iterdir()) == ["model_0.pt", "model_100.pt", "model_150.pt", "model_200.pt",
                                                     "model_249.pt", "model_50.pt"]
    job.prune_once(tmp_path, 2, None)                                  # no reel: the newest two only
    assert sorted(p.name for p in run.iterdir()) == ["model_200.pt", "model_249.pt"]


def test_reel_stitch_burns_in_captions(tmp_path):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    job = _load_job()
    font = "/System/Library/Fonts/Supplemental/Arial.ttf"
    if Path(font).exists():
        job.FONT = font
    clips = []
    for i, color in enumerate(("red", "blue")):
        p = tmp_path / f"c{i}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={color}:s=320x240:d=1",
                        "-pix_fmt", "yuv420p", str(p)], check=True)
        clips.append((p, f"Iteration {i}: mean return 1.5 (it's) 50%"))
    job.stitch(clips, tmp_path / "reel.mp4")          # without drawtext (Homebrew's ffmpeg): no captions
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                            str(tmp_path / "reel.mp4")], capture_output=True, text=True)
    assert float(probe.stdout.strip()) == pytest.approx(2.0, abs=0.2)


def test_smoke_gate_checks_the_robot_the_task_spawns():
    good = {**GOOD, "evaluation": {"robot": {"usd": "/x/so101_follower.usd", "matches_package": True,
                                             "missing_camera_parents": []}}}
    assert rl_smoke_gate(good)[0]
    ok, why, _ = rl_smoke_gate({**GOOD, "evaluation": {"robot": {"usd": "/x/so101_new_calib.usda", "matches_package": False,
                                                                 "missing_camera_parents": ["gripper"]}}})
    assert not ok and any("no link ['gripper']" in w for w in why) and any("not the robot package" in w for w in why)


def test_rl_robot_spec_from_the_packages():
    import yaml

    from robots_sim_contracts.rl_robot import (arm_spec, gripper_effort, library_asset, missing_links, quat_xyzw,
                                               same_library_asset)

    doc = yaml.safe_load((ROOT / "packages/robots/so101/robot.yaml").read_text())
    s = arm_spec(doc)
    assert s["usd"] == "fetched/so101_follower.usd" and s["joints"][-1] == "gripper" and s["gripper_joint"] == "gripper"
    assert s["drive"] == {"stiffness": 17.8, "damping": 0.6, "effort": 10.0, "velocity": 10.0}
    assert s["articulation"]["self_collisions"] and s["articulation"]["fix_root_link"]
    wrist = next(c for c in s["cameras"] if c["name"] == "wrist")
    assert wrist["prim"] == "gripper/wrist_cam" and wrist["rot_xyzw"] == quat_xyzw([-0.404379, -0.912179, -0.0451242, 0.0486914])
    assert gripper_effort(s, 0.03) == pytest.approx(0.2, abs=1e-3) and gripper_effort(s, None) == 10.0
    assert missing_links(s, {"base", "gripper"}) == [] and missing_links(s, {"base"}) == ["gripper"]
    from robots_sim_contracts.rl_robot import camera_specs

    assert camera_specs(yaml.safe_load((ROOT / "packages/robots/quadruped/robot.yaml").read_text())) == []   # mount-style
    q = yaml.safe_load((ROOT / "packages/robots/quadruped/assets.yaml").read_text())
    lib = library_asset(q)
    assert lib == "Isaac/Robots/BostonDynamics/spot/spot.usd"
    # Isaac Lab's SPOT_CFG: f"{ISAAC_NUCLEUS_DIR}/Robots/BostonDynamics/spot/spot.usd"
    assert same_library_asset("https://omniverse-content-production.s3.amazonaws.com/Assets/Isaac/6.2/Isaac/Robots/"
                              "BostonDynamics/spot/spot.usd", lib)
    assert not same_library_asset("https://x/Isaac/Robots/Unitree/Go2/go2.usd", lib)


def test_rl_hyperparameters_carry_the_package_and_the_media(renv):
    app, store, sm = renv
    code, t = call(app, "POST", "/v1/trainings", REQ)
    assert code == 202, t
    hp = sm.jobs[job_name(t["trainingId"], "smoke")]["spec"]["HyperParameters"]
    assert hp["robot"] == "quadruped" and hp["robot_package_s3"] == "s3://data/packages/robots/quadruped/"
    assert hp["stage"] == "smoke" and hp["media"] == "true" and hp["reel"] == "0.0,0.1,0.5,1.0"
    assert hp["reference"] == "pretrained" and hp["eval_episodes"] == "64" and hp["eval_success"] == "timeout"


def test_capacity_fallback_and_waiting(renv):
    from robots_sim_api import trainings

    app, store, sm = renv
    original = sm.create_job

    def no_g7e_2x(spec):
        if spec["ResourceConfig"]["InstanceType"] == "ml.g7e.2xlarge":
            raise RuntimeError("ResourceLimitExceeded: The account-level service limit 'ml.g7e.2xlarge for training "
                               "job usage' is 1 Instances")
        original(spec)

    sm.create_job = no_g7e_2x
    code, t = call(app, "POST", "/v1/trainings", REQ)
    assert code == 202 and t["status"] == "running" and t["instanceType"] == "ml.g7e.4xlarge"
    s = t["stages"]["smoke"]
    assert s["job"] == job_name(t["trainingId"], "smoke", 2) and s["attempts"][0]["instanceType"] == "ml.g7e.2xlarge"
    assert t["preferredInstanceType"] == "ml.g7e.2xlarge"
    # a job stuck without capacity for longer than the limit moves to the next free type, under a new name
    sm.create_job = original
    tid = t["trainingId"]
    job = s["job"]
    sm.jobs[job].update(SecondaryStatus="Starting", SecondaryStatusTransitions=[
        {"Status": "Starting", "StatusMessage": "Insufficient capacity error from EC2 while launching instances, retrying!"}])
    item = trainings._get(store, tid)
    item["stages"]["smoke"]["startedAt"] = "2020-01-01T00:00:00Z"
    store.update(trainings._key(tid), trainings.TRAINING_ITEM, {"stages": item["stages"]})
    d = trainings.advance(store, sm, tid)
    assert job in sm.stopped and d["instanceType"] == "ml.g7e.2xlarge" and d["stages"]["smoke"]["attempt"] == 3
    assert d["stages"]["smoke"]["job"] == job_name(tid, "smoke", 3)
    # every type busy or out of quota: the training waits, and starts when a type frees up
    sm.create_job = lambda spec: (_ for _ in ()).throw(RuntimeError("ResourceLimitExceeded"))
    code, w = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_wait"})
    assert code == 202 and w["status"] == "waiting" and w["waitingStage"] == "smoke"
    assert call(app, "GET", f"/v1/trainings/{w['trainingId']}")[1]["status"] == "waiting"
    sm.create_job = original
    assert trainings.start_waiting(store, sm) == [w["trainingId"]]
    assert trainings._get(store, w["trainingId"])["status"] == "running"


class RegionalSageMaker(RlSageMaker):
    """A home region whose every instance type is out of capacity, and a GPU region with the same types."""
    REGION = "region-b-1"

    def __init__(self):
        super().__init__()
        self.where: dict[str, str | None] = {}
        self.home_full = True

    def regions(self):
        return [self.REGION]

    def region_config(self, region):
        return {"roleArn": f"arn:aws:iam::1:role/sm-{region}", "instanceTypes": ["ml.g7e.2xlarge", "ml.g7e.4xlarge"],
                "rlImageParam": "/robots-sim/training/rl-image"} if region == self.REGION else {}

    def rl_image_uri(self, region=None):
        return "1.dkr.ecr.eu-west-2.amazonaws.com/robots-sim/rl@sha256:" + "b" * 64 if not region else \
            f"1.dkr.ecr.{region}.amazonaws.com/robots-sim/rl@sha256:" + "b" * 64

    def create_job(self, spec, region=None):
        if region is None and self.home_full:
            raise RuntimeError("ResourceLimitExceeded: the account-level service limit is 1 Instances")
        super().create_job(spec)
        self.where[spec["TrainingJobName"]] = region

    def describe(self, name, region=None):
        if name in self.where and self.where[name] != region:
            return None                                   # a job lives in one region only
        return super().describe(name)

    def stop(self, name, region=None):
        assert self.where.get(name) == region
        super().stop(name)


def test_a_training_moves_to_a_gpu_region_when_the_home_types_are_full(monkeypatch):
    from robots_sim_api import trainings

    catalog._CACHE.update(at=0.0, data=None)
    store, sm, launcher = InMemoryRunStore(), RegionalSageMaker(), FakeLauncher()
    app = build_app(store, launcher, ArtifactStore(None), training=sm)
    code, t = call(app, "POST", "/v1/trainings", REQ)
    assert code == 202 and t["status"] == "running", t
    smoke = t["stages"]["smoke"]
    assert t["region"] == "region-b-1" and smoke["region"] == "region-b-1" and t["instanceType"] == "ml.g7e.2xlarge"
    assert [a["instanceType"] for a in smoke["attempts"]][:3] == ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge"]
    spec = sm.jobs[smoke["job"]]["spec"]
    assert spec["RoleArn"].endswith("sm-region-b-1")                       # the region's role and image replica
    assert "region-b-1.amazonaws.com/robots-sim/rl@" in spec["AlgorithmSpecification"]["TrainingImage"]
    assert spec["OutputDataConfig"]["S3OutputPath"].startswith("s3://data/")   # the data stays in the home bucket
    assert "InputDataConfig" not in spec and spec["HyperParameters"]["publish_s3"].startswith("s3://data/")
    assert "region-b-1.console.aws.amazon.com/sagemaker" in call(app, "GET", f"/v1/trainings/{t['trainingId']}")[1][
        "stages"]["smoke"]["consoleUrl"]
    # the region holds that type: a second training takes the region's other type (the quota is per type and region)
    code, u = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_v3"})
    assert code == 202 and u["instanceType"] == "ml.g7e.4xlarge" and u["region"] == "region-b-1"
    # events and polls find the job in its region; a cancel stops it there
    code, d = call(app, "GET", f"/v1/trainings/{t['trainingId']}")
    assert d["status"] == "running"
    assert call(app, "POST", f"/v1/trainings/{t['trainingId']}/cancel", {})[0] in (200, 202)
    assert smoke["job"] in sm.stopped
    # home frees up: a new training starts at home again and its region is cleared
    sm.home_full = False
    code, v = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_v4"})
    assert code == 202 and v["status"] == "running" and not v.get("region")
    assert sm.where[v["stages"]["smoke"]["job"]] is None


def test_cost_and_media_on_the_training_page(renv):
    from robots_sim_contracts.pricing import hourly, training_cost, usd

    app, store, sm = renv
    sm.presign = lambda key, expires_s=3600: f"https://signed/{key}"
    assert usd("ml.g7e.2xlarge", 3600) == 7.31 and usd("g4dn.2xlarge", 1800) == 0.44 and usd("ml.x.unknown", 60) is None
    assert hourly("g6.2xlarge") == pytest.approx(1.24095)
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "smoke": False})
    tid = t["trainingId"]
    summary = {**GOOD, "media": {"videos": {"reel": "media/reel.mp4", "final": "media/clips/final.mp4"},
                                 "reel": [{"iteration": 0, "clip": "media/clips/iter_000000.mp4"}, {"iteration": 3999}],
                                 "errors": [], "reference": {"kind": "pretrained", "available": False}},
               "evaluation": {"seed": 42, "episodes": 64, "ours": {"mean_return": 290.5, "ci95": 3.1, "episodes": 64,
                                                                   "success_rate": 0.98}, "reference": None}}
    _publish(sm, tid, "train", summary)
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    code, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "succeeded" and d["cost"]["usd"] == round(7.3066375 * 100 / 3600, 2)
    assert d["cost"]["stages"]["train"]["instanceType"] == "ml.g7e.2xlarge"
    pre = f"{checkpoint_prefix(tid, 'train')}isaaclab_spot_flat/"
    assert d["media"]["urls"]["reel"] == f"https://signed/{pre}media/reel.mp4"
    assert d["media"]["urls"]["reel_clips"] == [f"https://signed/{pre}media/clips/iter_000000.mp4", None]
    assert d["media"]["evaluation"]["ours"]["mean_return"] == 290.5
    assert "mean return 290.5 ± 3.1 over 64 episodes" in d["model"]["reported"]["result"]
    assert training_cost({"stages": {}}) is None


def test_run_page_shows_its_cost(renv):
    from robots_sim_api import runs as runs_mod

    _, store, _ = renv
    store.put({"runId": "r1", "itemId": runs_mod.HEADER, "status": "succeeded", "instanceType": "g4dn.2xlarge",
               "createdAt": "2026-11-19T10:00:00Z", "finishedAt": "2026-11-19T10:30:00Z"})
    d = runs_mod.describe_run(store, "r1")
    assert d["cost"]["usd"] == 0.44 and d["cost"]["seconds"] == 1800


def test_validator_checks_cameras_and_joints_against_the_robot_usd(tmp_path):
    import shutil

    pytest.importorskip("pxr")
    from robots_sim_contracts.validate import Report, validate_robot

    src = ROOT / "packages/robots/so101"
    if not (src / "fetched/so101_follower.usd").exists():
        pytest.skip("so101 USD not fetched (scripts/fetch_assets.py)")
    dst = tmp_path / "robots" / "so101"
    shutil.copytree(src, dst)
    rep = Report()
    validate_robot(rep, tmp_path, "so101")
    assert not rep.errors, rep.findings
    doc = yaml.safe_load((dst / "robot.yaml").read_text())
    doc["sensors"]["cameras"][1]["parent"] = "moving_jaw_so101_v1"       # Isaac Lab's asset's link name, not LeIsaac's
    doc["base"]["joints"][5] = "jaw_joint"
    (dst / "robot.yaml").write_text(yaml.safe_dump(doc))
    rep = Report()
    validate_robot(rep, tmp_path, "so101")
    errs = " ".join(f.message for f in rep.errors)
    assert "parent 'moving_jaw_so101_v1' is not a link" in errs and "['jaw_joint'] are not joints" in errs


@pytest.mark.parametrize("resumed", [False, True])
def test_media_phase_with_a_stubbed_isaac_lab(tmp_path, monkeypatch, resumed):
    """The reel, the reference and the evaluation wiring (rl_job.media_phase) without Isaac Sim: play writes a clip and
    an exported policy where Isaac Lab does, the evaluator writes its JSON (the first platform job hit a path bug here)."""
    job = _load_job()
    run_dir = tmp_path / "logs" / "rsl_rl" / "cartpole" / "2026"
    run_dir.mkdir(parents=True)
    for i in (0, 50, 100, 149):
        (run_dir / f"model_{i}.pt").write_bytes(b"x")
    lab = tmp_path / "lab"
    monkeypatch.setattr(job, "LAB", lab)
    monkeypatch.setattr(job, "OUT", tmp_path / "out")
    monkeypatch.setattr(job, "WORK", tmp_path / "work")
    (tmp_path / "out").mkdir()

    def fake_run(cmd, log, **kw):
        if any(str(c).endswith("play.py") for c in cmd):
            ck = cmd[cmd.index("--checkpoint") + 1]
            d = lab / ".pretrained_checkpoints" / "rsl_rl" if ck == "pretrained" else Path(ck).parent
            if ck == "pretrained":
                assert "--video" not in cmd, "the published checkpoint is looked up without video (render backend 'none')"
                (d / "Isaac-Cartpole_physx_none_rsl_rl.pt").parent.mkdir(parents=True, exist_ok=True)
                (d / "Isaac-Cartpole_physx_none_rsl_rl.pt").write_bytes(b"ckpt")
            if "--video" in cmd:
                (d / "videos" / "play").mkdir(parents=True, exist_ok=True)
                (d / "videos" / "play" / f"clip_{Path(ck).stem}.mp4").write_bytes(b"mp4")
            (d / "exported").mkdir(parents=True, exist_ok=True)
            (d / "exported" / "policy.pt").write_bytes(b"jit")
            return 0
        out = Path(cmd[cmd.index("--out") + 1])
        names = [c.split("=", 1)[0] for c in cmd if "=" in c and not c.startswith("physics")]
        out.write_text(json.dumps({"seed": 42, "episodes": 64, "success": "timeout", "robot": {"usd": "x"},
                                   "policies": {n: {"episodes": 64, "mean_return": -1.0 if n == "reference" else float(k), "ci95": 0.5,
                                                    "success_rate": 0.5} for k, n in enumerate(names)}}))
        return 0

    stitched = []
    monkeypatch.setattr(job, "run", fake_run)
    monkeypatch.setattr(job, "stitch", lambda segs, out: (stitched.extend(segs), out.write_bytes(b"reel")))
    media = tmp_path / "recipe" / "media"
    media.mkdir(parents=True)
    h = {"max_iterations": "150", "reel": "0,0.1,0.5,1", "reference": "pretrained", "eval_episodes": "64",
         "eval_success": "timeout", "seed": "42", "video_length": "300"}
    summary: dict = {"resumed_from": {"iteration": 0}} if resumed else {}
    job.media_phase(h, run_dir, "Isaac-Cartpole", "rsl_rl", ["isaaclab.sh", "-p"], ["physics=isaacsim_physx"], media,
                    summary, smoke=False)
    m = summary["media"]
    assert m["errors"] == [], m["errors"]
    assert [e["iteration"] for e in m["reel"]] == [0, 50, 149]          # targets 0, 15, 74, 149: closest saved, no repeats
    assert all((media.parent / e["clip"]).is_file() for e in m["reel"])
    assert m["videos"]["final"] == "media/clips/final.mp4" and (media / "clips" / "final.mp4").is_file()
    assert m["videos"]["reference"] == "media/clips/reference.mp4" and m["reference"]["available"]
    assert m["videos"]["reel"] == "media/reel.mp4" and len(stitched) == len(m["reel"]) + 1
    assert all(p.is_file() for p, _ in stitched)
    ev = summary["evaluation"]
    assert ev["ours"]["mean_return"] is not None and ev["reference"]["mean_return"] is not None
    assert all(e["eval"] for e in m["reel"])
    # a reference below the first reel point is flagged, unless the job resumed (its first point is already trained)
    assert bool(m["reference"].get("unreliable")) is (not resumed)


def test_robot_check_reads_the_spawned_usd(monkeypatch):
    """rl_evaluate.robot_check on the real so101 package USD (the first platform run flagged a good robot because it
    looked prims up under a patterned env path)."""
    import types

    pytest.importorskip("pxr")
    usd = ROOT / "packages/robots/so101/fetched/so101_follower.usd"
    if not usd.exists():
        pytest.skip("so101 USD not fetched")
    spec = importlib.util.spec_from_file_location("rl_evaluate", ROOT / "images" / "rl" / "trainer" / "rl_evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    monkeypatch.setenv("ROBOTS_SIM_PACKAGES", str(ROOT / "packages"))
    base = types.SimpleNamespace(cfg=types.SimpleNamespace(scene=types.SimpleNamespace(
        robot=types.SimpleNamespace(spawn=types.SimpleNamespace(usd_path=str(usd))))))
    res = ev.robot_check(base, types.SimpleNamespace(library_asset="", robot="so101"))
    assert res["missing_camera_parents"] == [] and res["matches_package"] and res["camera_parents"] == ["base", "gripper"]
    other = types.SimpleNamespace(cfg=types.SimpleNamespace(scene=types.SimpleNamespace(
        robot=types.SimpleNamespace(spawn=types.SimpleNamespace(usd_path="/x/so101_new_calib.usda")))))
    assert ev.robot_check(other, types.SimpleNamespace(library_asset="", robot="so101"))["matches_package"] is False


def test_yaml_patch_dumps_tensors_and_arrays():
    np = pytest.importorskip("numpy")
    import yaml

    sys.path.insert(0, str(ROOT / "images" / "rl" / "trainer"))
    import robots_sim_yaml_patch  # noqa: F401

    # the safe dumper (Isaac Lab's dump_yaml) failed on tensors; the full one pickles objects, so it never raised
    assert yaml.safe_dump({"gears": np.array([1.5, 2.0])}).split() == ["gears:", "-", "1.5", "-", "2.0"]
    with pytest.raises(yaml.representer.RepresenterError):
        yaml.safe_dump({"o": object()})


def test_rl_evaluate_loop_variables_do_not_shadow_the_policy_name():
    """The first termination counter reused ``name`` and stored every policy under the last termination's key."""
    import ast

    src = (ROOT / "images" / "rl" / "trainer" / "rl_evaluate.py").read_text()
    tree = ast.parse(src)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    loops = [n.target.id for n in ast.walk(main) if isinstance(n, ast.For) and isinstance(n.target, ast.Name)]
    assert loops.count("name") == 0 and "term" in loops


def test_so101_reward_terms_have_no_var_keyword_signature():
    """Isaac Lab's manager matches a reward term's params against its signature (ManagerBase._resolve_common_term_cfg:
    a ``**kwargs`` parameter counts as a mandatory one and the check fails; the first held-cube job hung on it)."""
    import ast

    src = (ROOT / "images/rl/rl_envs/robots_sim_rl_envs/so101_lift/mdp.py").read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef):
            assert node.args.kwarg is None and node.args.vararg is None, node.name


def test_documented_equivalent_assets():
    from robots_sim_contracts.rl_robot import equivalent_asset, same_library_asset

    base = "https://x/Assets/Isaac/6.2/Isaac/IsaacLab/Robots/Unitree/H1/"
    lib = "Isaac/Robots/Unitree/H1/h1.usd"
    assert same_library_asset(base + "h1.usd", lib) and equivalent_asset(base + "h1.usd", lib) is None
    assert same_library_asset(base + "h1_minimal.usd", lib) and equivalent_asset(base + "h1_minimal.usd", lib) == "h1_minimal.usd"
    assert not same_library_asset("https://x/Isaac/Robots/Unitree/G1/g1.usd", lib)
    assert not same_library_asset(base + "h1_minimal.usd", "Isaac/Robots/Unitree/Go2/go2.usd")


def test_expert_recording_filters_successes_only_in_the_train_stage():
    from robots_sim_api.trainings import _rl_hps

    t = {"recipe": "isaaclab_so101_lift", "iterations": 1500, "numEnvs": 4096, "seed": 42, "expertDatasetId": "d1"}
    assert _rl_hps(t, smoke=True, publish_s3="s3://b/p/", bucket="b")["record_only_success"] == "false"
    assert _rl_hps(t, smoke=False, publish_s3="s3://b/p/", bucket="b")["record_only_success"] == "true"


def test_reel_captions_have_no_percent_sign():
    """A '%' in a caption broke ffmpeg's drawtext ("Stray %") on the job and the reel lost all its captions."""
    job = _load_job()
    seen = []
    job.subprocess = type("S", (), {"run": staticmethod(lambda cmd, **k: seen.append(cmd) or type("R", (), {
        "returncode": 0, "stderr": ""})())})
    job.stitch([(Path("a.mp4"), "Iteration 1 / 10   success 100%")], Path("o.mp4"))
    graph = seen[0][seen[0].index("-filter_complex") + 1]
    assert "%" not in graph and "100 percent" in graph


def test_parity_gate_blocks_registration(renv):
    app, store, sm = renv
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "smoke": False})
    tid = t["trainingId"]
    assert sm.jobs[job_name(tid, "train")]["spec"]["HyperParameters"]["parity"] == "true"
    seg = lambda e: {"cmd": [0.5, 0, 0], "err": e}  # noqa: E731
    bad = {**GOOD, "parity": {"ok": False, "tolerance_mps": 0.15, "spec": "spot",
                              "bundled": {"segments": [seg(0.05)]}, "bundle": {"segments": [seg(0.4)], "fell": False}}}
    _publish(sm, tid, "train", bad)
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "failed" and "parity gate failed" in d["failureReason"] and "[[0.5, 0, 0]]" in d["failureReason"]
    assert not d.get("model") and d["parity"]["segments"] == [{"cmd": [0.5, 0, 0], "bundled": 0.05, "ours": 0.4}]
    code, t2 = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_ok", "smoke": False})
    good = {**GOOD, "parity": {"ok": True, "bundled": {"segments": [seg(0.05)]}, "bundle": {"segments": [seg(0.06)]}}}
    _publish(sm, t2["trainingId"], "train", good)
    trainings.on_job_event(store, sm, sm.finish(job_name(t2["trainingId"], "train")))
    _, d2 = call(app, "GET", f"/v1/trainings/{t2['trainingId']}")
    assert d2["status"] == "succeeded" and d2["parity"]["ok"]
    cart = trainings._rl_hps({"recipe": "isaaclab_cartpole", "iterations": 10, "numEnvs": 16, "seed": 1}, smoke=False,
                             publish_s3="s3://b/p/", bucket="b")
    assert cart["parity"] == "false"


def test_rough_terrain_recipe_crosses_its_scene_in_the_parity_gate():
    """the Go2 rough recipe fetches the terrain scene and its parity gate walks it; the view says why it failed."""
    hp = trainings._rl_hps({"recipe": "isaaclab_go2_rough", "iterations": 10, "numEnvs": 16, "seed": 1}, smoke=False,
                           publish_s3="s3://b/p/", bucket="b")
    assert hp["parity"] == "true" and hp["parity_scene"] == "rough_terrain_course"
    assert hp["extra_packages_s3"] == "s3://b/packages/scenes/rough_terrain_course/" and hp["robot"] == "go2"
    view = trainings.parity_view({"ok": False, "scene": "rough_terrain_course", "bundled": {"segments": []},
                                  "bundle": {"segments": []},
                                  "terrain_bundle": {"reached": False, "fell": True, "fell_at": [-0.9, 0.1], "max_x": -0.9},
                                  "terrain_bundled": {"reached": False, "fell": True, "fell_at": [-5.2, 0.0]}})
    assert view["why"] == "the trained policy fell on the terrain at x=[-0.9, 0.1]"
    assert view["terrain"]["bundled"]["fell_at"] == [-5.2, 0.0] and view["terrain"]["scene"] == "rough_terrain_course"
    ok = trainings.parity_view({"ok": True, "bundled": {"segments": []}, "bundle": {"segments": []},
                                "terrain_bundle": {"reached": True, "fell": False, "reached_t": 52.0}})
    assert ok["why"] is None and ok["terrain"]["ours"]["reached"]
    # since the terrain walks are measured, not gated (terrain_ok present), a walk that stalled is no failure reason
    measured = trainings.parity_view({"ok": True, "terrain_ok": False, "bundled": {"segments": []},
                                      "bundle": {"segments": []},
                                      "terrain_bundle": {"reached": False, "reached_walks": 1, "of": 3, "max_x": 7.05}})
    assert measured["ok"] and measured["why"] is None and measured["terrain"]["ours"]["reached_walks"] == 1


def test_isaaclab_reference_registered_as_a_second_model(renv):
    app, store, sm = renv
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_ref", "smoke": False})
    tid = t["trainingId"]
    summ = {**GOOD, "parity": {"ok": True, "bundled": {"segments": []}, "bundle": {"segments": []}},
            "media": {"videos": {}, "reel": [], "errors": [], "reference": {
                "kind": "pretrained", "available": True, "checkpoint": "IsaacContrib-Velocity-Flat-Spot_physx_none_rsl_rl.pt",
                "bundle": {"ok": True}}},
            "evaluation": {"seed": 42, "reference": {"mean_return": 120.0, "ci95": 2.0}}}
    _publish(sm, tid, "train", summ)
    rpre = f"{checkpoint_prefix(tid, 'train')}isaaclab_spot_flat/reference_bundle/"
    for f in ("policy.pt", "env.yaml", "IO_descriptors.yaml", "agent.yaml"):
        sm.objects[rpre + f] = "x"
    sm.objects[rpre + "BUNDLE.json"] = {"files": {"policy.pt": "cd"}, "source_run": "pretrained"}
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    names = {m["name"]: m for m in trainings.trained_models(store)}
    assert {"spot_ref", "spot_ref_isaaclab"} <= set(names)
    ref = names["spot_ref_isaaclab"]
    assert ref["package_prefix"] == rpre.rstrip("/") and ref["doc"]["bundle"]["sha256"] == {"policy.pt": "cd"}
    assert "120.0" in ref["doc"]["reported"]["result"] and rpre + "model.yaml" in sm.objects


def test_isaaclab_reference_that_fails_parity_is_not_registered(renv):
    """NVIDIA's pretrained policy passes the same parity gate as ours before a robot's firmware is offered it."""
    app, store, sm = renv
    tid = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_noref", "smoke": False})[1]["trainingId"]
    summ = {**GOOD, "parity": {"ok": True, "bundled": {"segments": []}, "bundle": {"segments": []}},
            "parity_reference": {"ok": False, "bundle": {"fell": True}},
            "media": {"videos": {}, "reel": [], "errors": [], "reference": {
                "kind": "pretrained", "available": True, "checkpoint": "x.pt", "bundle": {"ok": True}}}}
    _publish(sm, tid, "train", summ)
    rpre = f"{checkpoint_prefix(tid, 'train')}isaaclab_spot_flat/reference_bundle/"
    for f in ("policy.pt", "env.yaml", "BUNDLE.json"):
        sm.objects[rpre + f] = {"files": {}} if f == "BUNDLE.json" else "x"
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    names = {m["name"] for m in trainings.trained_models(store)}
    assert "spot_noref" in names and "spot_noref_isaaclab" not in names


def test_isaaclab_reference_that_passes_is_registered_when_ours_fails(renv):
    """our rough policy did not cross the terrain, NVIDIA's did: the job fails, the reference is still offered."""
    app, store, sm = renv
    tid = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_weak", "smoke": False})[1]["trainingId"]
    summ = {**GOOD, "parity": {"ok": False, "bundled": {"segments": []}, "bundle": {"segments": []},
                               "terrain_bundle": {"reached": False, "fell": False, "max_x": -1.0}},
            "parity_reference": {"ok": True, "bundle": {"fell": False}},
            "media": {"videos": {}, "reel": [], "errors": [], "reference": {
                "kind": "pretrained", "available": True, "checkpoint": "x.pt", "bundle": {"ok": True}}}}
    _publish(sm, tid, "train", summ)
    rpre = f"{checkpoint_prefix(tid, 'train')}isaaclab_spot_flat/reference_bundle/"
    for f in ("policy.pt", "env.yaml", "BUNDLE.json"):
        sm.objects[rpre + f] = {"files": {}} if f == "BUNDLE.json" else "x"
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "failed" and "registered as spot_weak_isaaclab" in d["failureReason"]
    names = {m["name"] for m in trainings.trained_models(store)}
    assert "spot_weak_isaaclab" in names and "spot_weak" not in names


def test_lift_scene_package_matches_its_usd_and_the_task():
    """The values the Isaac Lab lift task reads from scene.yaml are the ones the robots-sim scene authors."""
    pxr = pytest.importorskip("pxr")
    Usd, UsdGeom = pxr.Usd, pxr.UsdGeom
    d = ROOT / "packages/scenes/so101_table_lift"
    doc = yaml.safe_load((d / "scene.yaml").read_text())
    cube = next(o for o in doc["objects"] if o["name"] == "Cube")
    st = Usd.Stage.Open(str(d / "scene.usda"))
    prim = st.GetPrimAtPath(cube["prim"])
    assert prim.IsValid() and UsdGeom.Cube(prim).GetSizeAttr().Get() == pytest.approx(cube["size_m"])
    assert prim.GetAttribute("physics:mass").Get() == pytest.approx(cube["mass"])
    assert tuple(prim.GetAttribute("xformOp:translate").Get()) == pytest.approx(tuple(cube["pose"]["xyz"]))
    task = yaml.safe_load((ROOT / "packages/tasks/lift_cube/task.yaml").read_text())
    assert task["success"]["goal"] == "lift" and task["instances"]["spawn"] in doc["spawns"]
    assert "scenes/so101_table_lift" in RL_RECIPES["isaaclab_so101_lift"]["packages"]


def test_lift_goal_scoring():
    from robots_sim_contracts.scoring import score_manipulation

    inst = {"success_spec": {"goal": "lift", "items": ["Cube"], "lift_m": 0.04, "hold_s": 1.0}, "timeout_s": 20}
    ev = [{"type": "episode_start", "t": 0.0}] + [
        {"type": "objects", "t": t / 10, "objects": {"Cube": [0.2, 0.0, 0.0125 + (0.06 if t >= 30 else 0.0)]}}
        for t in range(0, 45)] + [{"type": "episode_end", "t": 4.5}]
    v = score_manipulation(ev, inst)
    assert v["success"] and v["durationS"] == 4.0                            # lifted at 3.0 s, held 1 s
    short = [e for e in ev if e["type"] != "objects" or e["t"] < 3.5] + [{"type": "objects", "t": 3.6, "objects": {"Cube": [0.2, 0, 0.0125]}}]
    v2 = score_manipulation(short, inst)
    assert not v2["success"] and "not held" in v2["failureReason"]


def test_resume_plan_and_fetch(tmp_path, monkeypatch):
    job = _load_job()
    keys = ["t/logs/rsl_rl/x/2026-a/model_0.pt", "t/logs/rsl_rl/x/2026-a/model_400.pt", "t/logs/rsl_rl/x/2026-a/params/env.yaml",
            "t/logs/rsl_rl/x/2026-b/model_450.pt", "t/logs/rsl_rl/x/2026-b/model_1200.pt", "t/logs/rsl_rl/x/2026-b/params/agent.yaml"]
    assert job.resume_plan(keys) == ("t/logs/rsl_rl/x/2026-b/", 1200)
    assert job.resume_plan(["t/logs/events"]) is None

    class S3:
        def get_paginator(self, _):
            return type("P", (), {"paginate": lambda self, **k: [{"Contents": [{"Key": x} for x in keys]}]})()

        def download_file(self, bucket, key, out):
            Path(out).write_text(key)
    import boto3
    monkeypatch.setattr(boto3, "client", lambda name: S3())
    got = job.fetch_resume("s3://b/t/logs/", tmp_path)
    assert got == (tmp_path / "rsl_rl/x/2026-b/model_1200.pt", 1200)
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert files == ["rsl_rl/x/2026-b/model_1200.pt", "rsl_rl/x/2026-b/params/agent.yaml"]   # only the newest checkpoint


def test_spot_and_extending_a_finished_job(renv):
    """Checkpoints synced while training; Spot resumes from its own, an extension from the finished job's."""
    app, store, sm = renv
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_spot", "smoke": False, "spot": True})
    tid = t["trainingId"]
    spec = sm.jobs[job_name(tid, "train")]["spec"]
    hp = spec["HyperParameters"]
    assert spec["EnableManagedSpotTraining"] and spec["StoppingCondition"]["MaxWaitTimeInSeconds"] > 0
    assert hp["sync_every_s"] == "300" and hp["resume_s3"].endswith(f"{checkpoint_prefix(tid, 'train')}isaaclab_spot_flat/logs/")
    _publish(sm, tid, "train", {**GOOD, "parity": {"ok": True}})
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    code, t2 = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_more", "smoke": False, "iterations": 6000,
                                                    "resumeFrom": tid})
    assert code == 202, t2
    hp2 = sm.jobs[job_name(t2["trainingId"], "train")]["spec"]["HyperParameters"]
    assert hp2["resume_s3"].endswith(f"{checkpoint_prefix(tid, 'train')}isaaclab_spot_flat/logs/") and hp2["max_iterations"] == "6000"
    assert "EnableManagedSpotTraining" not in sm.jobs[job_name(t2["trainingId"], "train")]["spec"]
    assert call(app, "POST", "/v1/trainings", {**REQ, "modelName": "x_bad", "recipe": "isaaclab_cartpole", "resumeFrom": tid})[0] == 400
    # iterations is the total after resuming: no more than the source trained is nothing to do
    src_its = call(app, "GET", f"/v1/trainings/{tid}")[1]["iterations"]
    code, e = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "x_same", "smoke": False, "iterations": src_its,
                                                  "resumeFrom": tid})
    assert code == 400 and "total" in str(e)


def test_spot_savings_from_billable_vs_training_seconds():
    from robots_sim_contracts.pricing import hourly, training_cost

    t = {"instanceType": "ml.g7e.2xlarge", "spot": True,
         "stages": {"train": {"instanceType": "ml.g7e.2xlarge", "billableSeconds": 202, "trainingSeconds": 646}}}
    c = training_cost(t)
    h = hourly("ml.g7e.2xlarge")
    assert c["usd"] == round(202 * h / 3600, 2)
    assert c["stages"]["train"]["spotSavingsPct"] == 69
    assert c["spotSavingsUsd"] == round((646 - 202) * h / 3600, 2)
    assert "spotSavingsUsd" not in training_cost({**t, "spot": False})


def test_scripted_expert_records_without_training_and_registers_only_a_dataset(renv):
    """the scripted lift expert's job has no smoke and no PPO stage; it records and registers the dataset."""
    app, store, sm = renv
    body = {"recipe": "isaaclab_so101_lift_scripted", "modelName": "so101_scripted_demos", "acceptLicence": True}
    code, t = call(app, "POST", "/v1/trainings", body)
    assert code == 202, t
    tid, dsid = t["trainingId"], t["expertDatasetId"]
    assert t["stage"] == "train" and job_name(tid, "smoke") not in sm.jobs
    hp = sm.jobs[job_name(tid, "train")]["spec"]["HyperParameters"]
    assert hp["scripted"] == "lift" and hp["record_episodes"] == "60" and hp["dataset_s3"] == f"s3://data/datasets/{dsid}/dataset/"
    assert hp["media"] == "false" and hp["parity"] == "false"
    names = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
    cams = [{"key": "observation.images.front", "shape": [480, 640, 3], "dtype": "video"}]
    pre = f"{checkpoint_prefix(tid, 'train')}isaaclab_so101_lift_scripted/published/"
    sm.objects[pre + "SUMMARY.json"] = {"ok": True, "scripted": "lift", "dataset": {
        "ok": True, "episodes": 60, "successes": 60, "attempts": 70, "frames": 10800, "fps": 30, "cameras": cams,
        "state": names, "action": names, "s3": f"s3://data/datasets/{dsid}/dataset/"}}
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    d = call(app, "GET", f"/v1/trainings/{tid}")[1]
    assert d["status"] == "succeeded", d.get("failureReason")
    assert d["expertDataset"]["datasetId"] == dsid and not d.get("model")
    assert "so101_scripted_demos" not in {m["name"] for m in trainings.trained_models(store)}
    ds = call(app, "GET", f"/v1/datasets/{dsid}")[1]
    assert ds["status"] == "succeeded"


def test_scripted_lift_grasps_every_cube_position_kinematically():
    """The controller on the package USD with ideal tracking: every cube in the task's noise range is reached with the
    fingers down, closed on, and lifted above the task's height; joints stay in their limits; speed is bounded."""
    pytest.importorskip("pxr")
    usd = ROOT / "packages/robots/so101/fetched/so101_follower.usd"
    if not usd.exists():
        pytest.skip("so101 USD not fetched")
    import math

    import numpy as np

    sys.path.insert(0, str(ROOT / "images" / "rl" / "trainer"))
    from arm_kinematics import ArmChain, _pose_row, axis, point
    from scripted_lift import LIFT, PINCH, ScriptedLift

    ch = ArmChain.from_usd(usd)
    root = _pose_row((0, 0, -0.03008), (math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)))
    start = np.array([0.0, -0.6, 0.8, 0.6, 0.0, 0.0])
    xs, ys = np.meshgrid(np.linspace(0.18, 0.28, 5), np.linspace(-0.05, 0.05, 5))
    cubes = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.0125)], 1)
    n = len(cubes)
    ctl = ScriptedLift(ch, ch.joints[:5], start, 0.5, dt=1 / 30)
    q = np.tile(start, (n, 1))
    R = np.broadcast_to(root, (n, 4, 4))
    grasp_err = np.full(n, np.nan)
    for _ in range(180):
        before = q[:, :5].copy()
        arm, grip = ctl.act(q, R, cubes)
        q[:, :5] = start[:5] + 0.5 * arm
        assert np.abs(q[:, :5] - before).max() <= ctl.max_step + 1e-9
        closing = (ctl.phase >= 2) & np.isnan(grasp_err)
        M = ch.fk(q, R)["gripper"]
        grasp_err[closing] = np.linalg.norm(point(M, PINCH)[closing] - cubes[closing], axis=1)
        assert (axis(M, 2)[closing][:, 2] > 0.9).all()           # fingers pointing down at the grasp
    assert (ctl.phase == LIFT).all()
    assert np.nanmax(grasp_err) < 0.015, grasp_err.round(3)
    lifted = point(ch.fk(q, R)["gripper"], PINCH)[:, 2] - cubes[:, 2]
    assert (lifted > 0.04).all(), lifted.round(3)
    lim = ch.limits[:5]
    assert ((q[:, :5] >= lim[:, 0] - 1e-9) & (q[:, :5] <= lim[:, 1] + 1e-9)).all()


def test_transfer_report_joins_isaac_lab_evaluation_and_fleet_runs(renv):
    """the training page's transfer section: per policy, Isaac Lab's evaluation, parity, and robots-sim suites."""
    from robots_sim_api.runs import HEADER

    app, store, sm = renv
    _, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_tr", "smoke": False})
    tid = t["trainingId"]
    summ = {**GOOD, "parity": {"ok": True, "bundled": {"segments": []}, "bundle": {"segments": []}},
            "evaluation": {"seed": 42, "ours": {"mean_return": 30.0, "ci95": 1.0}, "reference": {"mean_return": 29.0}}}
    _publish(sm, tid, "train", summ)
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    body = {"robot": "quadruped", "scene": "warehouse_demo", "task": "waypoint_nav", "controller": "nav2_waypoints",
            "episodes": 2, "seed": 42, "variants": [{"label": "bundled"}, {"label": "ours", "model": "spot_tr"}]}
    s = call(app, "POST", "/v1/suites", body)[1]
    for r, ok in zip(s["runs"], (True, False)):
        store.update(r["runId"], HEADER, {"status": "succeeded"})
        for i in range(2):
            store.update(r["runId"], f"ep-{i + 1:03d}", {"status": "succeeded", "verdict": {"success": ok or i == 0, "falls": 0}})
    code, tr = call(app, "GET", f"/v1/trainings/{tid}/transfer")
    assert code == 200, tr
    by = {p["label"]: p for p in tr["policies"]}
    assert by["ours"]["isaacLab"]["mean_return"] == 30.0 and by["ours"]["parity"]
    assert by["ours"]["total"] == {"runs": 1, "episodes": 2, "successes": 1, "successRate": 0.5, "falls": 0}
    assert by["bundled (NVIDIA)"]["total"]["successes"] == 2 and by["ours"]["robotsSim"][0]["suiteId"] == s["suiteId"]
    assert call(app, "GET", "/v1/models-transfer")[1]["models"]["spot_tr"]["episodes"] == 2
    assert call(app, "GET", "/v1/trainings/nope/transfer")[0] == 404


def test_an_expert_job_can_record_more_demonstrations(renv):
    app, store, sm = renv
    body = {"recipe": "isaaclab_so101_lift_scripted", "modelName": "big_demos", "acceptLicence": True, "recordEpisodes": 560}
    code, t = call(app, "POST", "/v1/trainings", body)
    assert code == 202, t
    hp = sm.jobs[job_name(t["trainingId"], "train")]["spec"]["HyperParameters"]
    assert hp["record_episodes"] == "560" and int(hp["record_timeout_s"]) >= 560 * 60
    assert call(app, "POST", "/v1/trainings", {**body, "modelName": "x_r", "recordEpisodes": 5000})[0] == 400
    assert call(app, "POST", "/v1/trainings", {**REQ, "modelName": "x_c", "recordEpisodes": 10})[0] == 400   # not an expert


def test_an_rl_job_takes_the_tasks_randomisation_level(renv):
    """the Isaac Lab task applies the task's randomisation at the job's level (ROBOTS_SIM_RANDOMISATION)."""
    app, store, sm = renv
    body = {"recipe": "isaaclab_so101_lift_scripted", "modelName": "rand_demos", "acceptLicence": True, "randomisation": 1}
    code, t = call(app, "POST", "/v1/trainings", body)
    assert code == 202, t
    assert sm.jobs[job_name(t["trainingId"], "train")]["spec"]["HyperParameters"]["randomisation"] == "1"
    assert sm.jobs[job_name(t["trainingId"], "train")]["spec"]["HyperParameters"]["randomisation_task"] == "lift_cube"
    code, t = call(app, "POST", "/v1/trainings", {**body, "modelName": "rand_none", "randomisation": 0})
    assert "randomisation" not in sm.jobs[job_name(t["trainingId"], "train")]["spec"]["HyperParameters"]
    assert call(app, "POST", "/v1/trainings", {**body, "modelName": "rand_bad", "randomisation": 3})[0] == 400


def test_an_expert_job_replays_its_own_demonstrations_when_it_finishes(renv):
    """the replay check as a training metric: evaluate.replay starts a replay run of the job's dataset."""
    app, store, sm = renv
    ev = {"scene": "so101_table_lift", "task": "lift_cube", "episodes": 20, "seed": 42, "replay": True}
    body = {"recipe": "isaaclab_so101_lift_scripted", "modelName": "replayed_demos", "acceptLicence": True, "evaluate": ev}
    code, t = call(app, "POST", "/v1/trainings", body)
    assert code == 202, t
    tid, dsid = t["trainingId"], t["expertDatasetId"]
    names = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
    pre = f"{checkpoint_prefix(tid, 'train')}isaaclab_so101_lift_scripted/published/"
    sm.objects[pre + "SUMMARY.json"] = {"ok": True, "scripted": "lift", "dataset": {
        "ok": True, "episodes": 60, "successes": 60, "attempts": 70, "frames": 10800, "fps": 30,
        "cameras": [{"key": "observation.images.front", "shape": [480, 640, 3], "dtype": "video"}],
        "state": names, "action": names, "s3": f"s3://data/datasets/{dsid}/dataset/"}}
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    d = call(app, "GET", f"/v1/trainings/{tid}")[1]
    assert d["status"] == "succeeded" and d.get("evaluationRunId"), d.get("evaluationError")
    env = app.launcher.launched[-1][1]
    assert env["CONTROLLER"] == "replay" and env["REPLAY_DATASET"] == dsid and "MODEL" not in env
    bad = {**body, "modelName": "x_bad", "evaluate": {**ev, "controller": "smolvla"}}
    assert call(app, "POST", "/v1/trainings", bad)[0] == 400


def test_the_so101_lift_expert_takes_an_arm_action_mode(renv):
    """relative, speed-limited arm actions per job (the expert cannot strike the cube up)."""
    app, store, sm = renv
    body = {"recipe": "isaaclab_so101_lift", "modelName": "lift_rel", "acceptLicence": True, "armAction": "relative",
            "smoke": False}
    code, t = call(app, "POST", "/v1/trainings", body)
    assert code == 202, t
    assert sm.jobs[job_name(t["trainingId"], "train")]["spec"]["HyperParameters"]["arm_action"] == "relative"
    assert call(app, "POST", "/v1/trainings", {**body, "modelName": "lift_bad", "armAction": "fast"})[0] == 400
    assert call(app, "POST", "/v1/trainings", {**REQ, "modelName": "spot_rel", "armAction": "relative"})[0] == 400


def test_a_lift_on_shut_jaws_is_not_a_demonstration():
    """the recorder keeps a lift only if the cube kept the jaws apart while it was up."""
    import ast

    src = (ROOT / "images/rl/trainer/record_expert.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "held_in_jaws")
    ns: dict = {}
    exec(ast.get_source_segment(src, fn), ns)  # noqa: S102
    held = ns["held_in_jaws"]
    assert held({"grip": [1.7, 1.7, 0.16, 0.16, 0.16], "lifted": [False, False, True, True, True]}, 0.05)
    assert not held({"grip": [0.0, 0.0, 0.0, 0.0], "lifted": [False, True, True, True]}, 0.05)
    assert not held({"grip": [0.2, 0.2], "lifted": [False, False]}, 0.05)
    hp = trainings._rl_hps({"recipe": "isaaclab_so101_lift", "iterations": 10, "numEnvs": 16, "seed": 1}, smoke=False,
                           publish_s3="s3://b/p/", bucket="b")
    assert float(hp["record_min_grip_rad"]) == 0.05 and hp["gripper_joint"] == "gripper"
