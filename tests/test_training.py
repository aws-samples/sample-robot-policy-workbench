"""Model training (design §5.10): recipes vs the vendored trainer registry, the smoke gate, the trained model's
manifest, and the API's training state machine against a fake SageMaker (no AWS).

The trainer itself (images/train) was run end to end on CPU with LeRobot 0.6.1 for both recipes (design §5.10,
"Verified"); these tests pin the contracts between it, the API and the control stack.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
from fixture_packages import TREE  # noqa: E402
os.environ["PACKAGES_DIR"] = str(TREE)
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "api")]
TRAINER = ROOT / "images" / "train" / "trainer"

from robots_sim_api import catalog  # noqa: E402
from robots_sim_api.app import build_app  # noqa: E402
from robots_sim_api.runs import ArtifactStore, InMemoryRunStore  # noqa: E402
from robots_sim_api.trainings import JobExists, TrainingBackend  # noqa: E402
from robots_sim_contracts.dataset import DATASET_ITEM, DATASET_PREFIX  # noqa: E402
from robots_sim_contracts.training import (RECIPES, checkpoint_prefix, dataset_fit, job_name, max_runtime_seconds,  # noqa: E402
                                           parse_job_name, published_prefix, smoke_gate, trained_model_doc)

from test_api import FakeLauncher, call  # noqa: E402

NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
CAMS = [{"key": "observation.images.front", "shape": [480, 640, 3], "dtype": "video"},
        {"key": "observation.images.wrist", "shape": [480, 640, 3], "dtype": "video"}]
DATASET = {"datasetId": "ds1", "name": "leisaac-pick-orange", "status": "succeeded", "origin": "huggingface",
           "source": {"hub": "LightwheelAI/leisaac-pick-orange", "commit": "f" * 40}, "robot": "so101",
           "compatibleRobots": ["so101"], "tasks": ["Grab orange and place into plate"], "fps": 30,
           "summary": {"episodes": 60, "frames": 36293, "tasks": 1, "taskNames": ["Grab orange and place into plate"],
                       "fps": 30, "cameras": CAMS, "state": NAMES, "action": NAMES}}
GOOD_SMOKE = {"train_exitcode": 0, "step_rate": 4.5, "evals": {"eval_last.json": {"joints_mae": 30.0, "joints_hold": 20.0,
                                                                                  "beats_hold": "1/6"}},
              "smoke": {"weights_moved_fraction": 0.79, "bf16_trainable_params": 0}, "reload_check": {"ok": True}}


# ----------------------------------------------------------------------------- recipes = the trainer's registry


@pytest.mark.parametrize("name", sorted(n for n, r in RECIPES.items() if r.get("trainer", "lerobot") == "lerobot"))
def test_recipes_agree_with_the_trainer_registry(name):
    r, y = RECIPES[name], yaml.safe_load((TRAINER / "policies" / f"{name}.yaml").read_text())
    assert y["name"] == name and y["lerobot_type"] == r["policy_type"]
    assert [{k: a[k] for k in ("repo", "revision", "role", "gated")} for a in y["hub_artifacts"]] == r["hub_artifacts"]
    assert y["licence"]["class"] == r["licence"]["class"] and y["licence"]["requires_accept"] == r["licence"]["requires_accept"]
    assert {k: y["defaults"][k] for k in ("steps", "batch_size", "chunk", "save_freq")} == r["defaults"]
    assert y["hardware"]["step_rate"] == r["step_rate"] and y["hardware"]["instance_types"] == r["instance_types"]
    assert y["max_action_dim"] == r["max_action_dim"] and y["requires_language"] == r["requires_language"]
    assert y["hardware"]["min_gpu_memory_gb"] == r["min_gpu_memory_gb"]


def test_both_recipes_pin_the_control_images_backbone():
    """A model's backbone is loaded by name from the control image's cache: the trainer must use the same commit."""
    import re

    pin = re.search(r'"HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "([0-9a-f]{40})"',
                    (ROOT / "images" / "control" / "fetch_models.py").read_text()).group(1)
    for r in RECIPES.values():
        if r["policy_type"] != "smolvla":
            assert r["hub_artifacts"] == []          # ACT, Diffusion, SimVLA: nothing staged
            continue
        assert any(a["repo"].startswith("HuggingFaceTB/SmolVLM2") and a["revision"] == pin for a in r["hub_artifacts"])


def test_the_control_stack_runs_every_recipes_policy_type():
    """a model a recipe trains is runnable: a control stack lists its policy type (LeRobot types: the LeRobot
    stack; a model behind a server: the policy-server stack)."""
    doc = yaml.safe_load((ROOT / "packages" / "controllers" / "smolvla" / "controller.yaml").read_text())
    server = yaml.safe_load((ROOT / "packages" / "controllers" / "policy_server" / "controller.yaml").read_text())
    for r in RECIPES.values():
        stack = server if r.get("server") else doc
        assert r["policy_type"] in stack["models"]["policy_types"]
    assert "diffusers==" in (ROOT / "images" / "control" / "Dockerfile").read_text()     # Diffusion Policy's dependency


def test_trainer_and_control_image_run_the_same_lerobot():
    assert '"lerobot[smolvla]==0.6.1"' in (ROOT / "images" / "control" / "Dockerfile").read_text()
    assert "lerobot==0.6.1" in (TRAINER / "sagemaker" / "constraints.txt").read_text()


def _render(policy: str, env: dict) -> list[str]:
    r = subprocess.run([sys.executable, str(TRAINER / "render_flags.py"), "--policy", policy, "--mode", "fresh"],
                       capture_output=True, text=True, env={**os.environ, **env}, cwd=TRAINER)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def test_the_base_recipe_maps_the_datasets_cameras_onto_the_base_slots(tmp_path):
    (tmp_path / "meta").mkdir()
    feats = {"action": {"dtype": "float32", "shape": [6]}, "observation.state": {"dtype": "float32", "shape": [6]},
             "observation.images.front": {"dtype": "video"}, "observation.images.wrist": {"dtype": "video"}}
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"features": feats}))
    out = subprocess.run([sys.executable, str(TRAINER / "dataset_env.py"), str(tmp_path)], capture_output=True, text=True).stdout
    rename = next(line for line in out.splitlines() if "CAMERA_RENAME_MAP" in line).split("=", 1)[1].strip("'")
    assert json.loads(rename) == {"observation.images.front": "observation.images.camera1",
                                  "observation.images.wrist": "observation.images.camera2"}
    env = {k: "x" for k in ("REPO_ID", "DS_ROOT", "TRAIN_EPS", "DEVICE", "BATCH", "STEPS", "SAVE_FREQ", "LOG_FREQ",
                            "NUM_WORKERS", "SEED", "LR_OUT", "JOB_NAME", "CHUNK")}
    base = _render("smolvla_base", {**env, "CAMERA_RENAME_MAP": rename})
    assert "--policy.path=lerobot/smolvla_base" in base and f"--rename_map={rename}" in base
    assert not any(t.startswith("--policy.chunk_size") for t in base)       # the pretrained expert's chunk
    scratch = _render("smolvla", env)
    assert "--policy.type=smolvla" in scratch and "--policy.load_vlm_weights=true" in scratch
    assert not any(t.startswith("--rename_map") for t in scratch)


def test_init_from_replaces_the_recipes_base_and_only_there():
    env = {k: "x" for k in ("REPO_ID", "DS_ROOT", "TRAIN_EPS", "DEVICE", "BATCH", "STEPS", "SAVE_FREQ", "LOG_FREQ",
                            "NUM_WORKERS", "SEED", "LR_OUT", "JOB_NAME", "CHUNK", "CAMERA_RENAME_MAP")}
    base = _render("smolvla_base", {**env, "INIT_POLICY_PATH": "/opt/ml/input/data/init"})
    assert "--policy.path=/opt/ml/input/data/init" in base and not any("lerobot/smolvla_base" in t for t in base)
    r = subprocess.run([sys.executable, str(TRAINER / "render_flags.py"), "--policy", "smolvla", "--mode", "fresh"],
                       capture_output=True, text=True, env={**os.environ, **env, "INIT_POLICY_PATH": "/x"}, cwd=TRAINER)
    assert r.returncode != 0 and "from scratch" in r.stderr
    assert 'INIT_POLICY_PATH="$ML/input/data/init"' in (TRAINER / "sagemaker" / "train_entrypoint.sh").read_text()


def test_init_from_keeps_the_cameras_the_init_checkpoint_already_takes(tmp_path):
    (tmp_path / "meta").mkdir()
    feats = {"action": {"dtype": "float32", "shape": [6]}, "observation.state": {"dtype": "float32", "shape": [6]},
             "observation.images.front": {"dtype": "video"}, "observation.images.wrist": {"dtype": "video"}}
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"features": feats}))
    init = tmp_path / "init"
    init.mkdir()

    def rename(cfg_feats):
        (init / "config.json").write_text(json.dumps({"input_features": cfg_feats}))
        out = subprocess.run([sys.executable, str(TRAINER / "dataset_env.py"), str(tmp_path)], capture_output=True,
                             text=True, env={**os.environ, "INIT_POLICY_PATH": str(init)}).stdout
        return json.loads(next(x for x in out.splitlines() if "CAMERA_RENAME_MAP" in x).split("=", 1)[1].strip("'"))

    # smolvla_pickorange_15k takes the dataset's own keys: nothing to rename (the base's camera1..3 would miss them)
    assert rename({"observation.state": {"type": "STATE"}, "observation.images.front": {"type": "VISUAL"},
                   "observation.images.wrist": {"type": "VISUAL"}}) == {}
    assert rename({"observation.images.camera1": {"type": "VISUAL"}, "observation.images.camera2": {"type": "VISUAL"}}) \
        == {"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}


def test_the_entrypoint_mirrors_the_published_model_for_the_platform():
    s = (TRAINER / "sagemaker" / "train_entrypoint.sh").read_text()
    assert 'hp mirror_published 0' in s and '$OUT_DIR/published/pretrained_model' in s
    assert published_prefix("t1", "smolvla_base") == "training/t1/train/checkpoints/smolvla_base/published/"


# ----------------------------------------------------------------------------- contract helpers


def test_job_names_are_deterministic_and_parse_back():
    n = job_name("20261113-120000-abcdef", "smoke")
    assert n == "rs-20261113-120000-abcdef-smoke" and len(n) <= 63
    assert parse_job_name(n) == ("20261113-120000-abcdef", "smoke") and parse_job_name("other-job") is None
    assert max_runtime_seconds(20000, 4.0) == 35 * 60 + 15000


def test_smoke_gate():
    assert smoke_gate(GOOD_SMOKE) == (True, [], 4.5)
    bad = {**GOOD_SMOKE, "smoke": {"weights_moved_fraction": 0.1, "bf16_trainable_params": 12},
           "reload_check": {"ok": False, "error": "boom"}, "evals": {}}
    ok, reasons, _ = smoke_gate(bad)
    assert not ok and len(reasons) == 4 and any("bf16" in r for r in reasons) and any("reload" in r for r in reasons)


def test_dataset_fit():
    assert dataset_fit("smolvla_base", DATASET) == []
    assert "no task string" in dataset_fit("smolvla", {**DATASET, "tasks": [], "summary": {**DATASET["summary"], "tasks": 0}})[0]
    wide = {**DATASET, "summary": {**DATASET["summary"], "action": [f"a{i}" for i in range(40)]}}
    assert "pads actions to 32" in dataset_fit("smolvla", wide)[0]
    four = {**DATASET, "summary": {**DATASET["summary"], "cameras": CAMS * 2}}
    assert "camera slots" in dataset_fit("smolvla_base", four)[0] and dataset_fit("smolvla", four) == []
    assert "not succeeded" in dataset_fit("smolvla", {**DATASET, "status": "running"})[0]


def test_trained_model_doc_is_what_the_control_stack_loads():
    t = {"trainingId": "t1", "recipe": "smolvla_base", "modelName": "pick_orange_ft", "robot": "so101", "steps": 20000,
         "batchSize": 16, "chunk": 50, "instanceType": "ml.g6e.4xlarge"}
    doc = trained_model_doc(t, DATASET, GOOD_SMOKE, step_s=1 / 60)
    assert doc["policy_type"] == "smolvla" and doc["robots"] == ["so101"] and doc["weights"] == "pretrained_model"
    assert doc["interface"]["cameras"] == {"front": "observation.images.front", "wrist": "observation.images.wrist"}
    assert doc["interface"]["prompt"] == "Grab orange and place into plate"       # byte-identical training prompt
    assert doc["interface"]["image_shape"] == [3, 480, 640] and doc["inference"] == {"action_steps": 50, "step_s": 1 / 60}
    assert doc["training"]["datasets"] == ["LightwheelAI/leisaac-pick-orange"] and "1.5x" in doc["reported"]["result"]
    assert doc["licence"].startswith("unknown")
    from robots_sim_contracts.packages import load_doc, model_fits

    ctl = load_doc(ROOT / "packages" / "controllers" / "smolvla" / "controller.yaml")
    assert model_fits(ctl, doc, {"name": "so101"})


# ----------------------------------------------------------------------------- API state machine


class FakeSageMaker(TrainingBackend):
    mode = "live"

    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.objects: dict[str, object] = {}
        self.stopped: list[str] = []

    def config(self):
        return {"roleArn": "arn:aws:iam::1:role/sm", "bucket": "data", "instanceTypes": ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge"]}

    def image_uri(self):
        return "1.dkr.ecr.eu-west-2.amazonaws.com/robots-sim/train@sha256:" + "a" * 64

    def create_job(self, spec):
        if spec["TrainingJobName"] in self.jobs:
            raise JobExists(spec["TrainingJobName"])
        self.jobs[spec["TrainingJobName"]] = {"spec": spec, "TrainingJobName": spec["TrainingJobName"],
                                              "TrainingJobStatus": "InProgress", "SecondaryStatus": "Starting"}

    def describe(self, name):
        return self.jobs.get(name)

    def stop(self, name):
        self.stopped.append(name)

    def read_json(self, key):
        return self.objects.get(key)

    def put_text(self, key, text, content_type="text/yaml"):
        self.objects[key] = text

    def finish(self, name, status="Completed", **extra):
        self.jobs[name].update(TrainingJobStatus=status, SecondaryStatus=status, BillableTimeInSeconds=100, **extra)
        return {"source": "aws.sagemaker", "detail-type": "SageMaker Training Job State Change",
                "detail": {k: v for k, v in self.jobs[name].items() if k != "spec"}}


@pytest.fixture()
def tenv():
    catalog._CACHE.update(at=0.0, data=None)
    store, sm, launcher = InMemoryRunStore(), FakeSageMaker(), FakeLauncher()
    app = build_app(store, launcher, ArtifactStore(None), training=sm)
    store.put({"runId": DATASET_PREFIX + "ds1", "itemId": DATASET_ITEM, **DATASET})
    app.launcher = launcher                      # the tests read the env of the runs it launched
    return app, store, sm


REQ = {"dataset": "ds1", "recipe": "smolvla_base", "modelName": "pick_orange_ft", "steps": 20000, "acceptLicence": True}


def test_training_end_to_end(tenv):
    from robots_sim_api import trainings

    app, store, sm = tenv
    code, rec = call(app, "GET", "/v1/training/recipes")
    assert code == 200 and {r["name"] for r in rec["items"] if r.get("kind") not in ("rl", "component")} == set(RECIPES) and rec["mode"] == "live"
    code, t = call(app, "POST", "/v1/trainings", REQ)
    assert code == 202, t
    tid = t["trainingId"]
    assert t["status"] == "running" and t["stage"] == "stage" and t["robot"] == "so101" and t["controlStacks"] == ["smolvla"]
    spec = sm.jobs[job_name(tid, "stage")]["spec"]
    assert spec["EnableNetworkIsolation"] is False and spec["ResourceConfig"]["InstanceType"] == "ml.m5.4xlarge"
    assert spec["AlgorithmSpecification"]["ContainerEntrypoint"][-1].endswith("hub_stage.py")
    assert spec["CheckpointConfig"]["S3Uri"] == "s3://data/training/hub/smolvla_base/"
    rec_types = [i["name"] for i in next(r for r in rec["items"] if r["name"] == "smolvla_base")["instanceTypes"]]
    assert rec_types == ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g5.4xlarge"]   # the recipe's, as deployed
    # stage completes -> smoke (an event and a poll racing start nothing twice)
    ev = sm.finish(job_name(tid, "stage"))
    ev["detail"].pop("BillableTimeInSeconds")             # EventBridge events carry no billing: the API describes the job
    trainings.on_job_event(store, sm, ev)
    trainings.on_job_event(store, sm, ev)
    assert trainings._get(store, tid)["stages"]["stage"]["billableSeconds"] == 100
    smoke = sm.jobs[job_name(tid, "smoke")]["spec"]
    assert smoke["EnableNetworkIsolation"] is True and smoke["HyperParameters"]["smoke"] == "1"
    assert smoke["HyperParameters"]["steps"] == "200" and smoke["HyperParameters"]["force_res"] == "1"
    assert [c["ChannelName"] for c in smoke["InputDataConfig"]] == ["train", "hub"]
    assert smoke["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"] == "s3://data/datasets/ds1/dataset/"
    assert smoke["AlgorithmSpecification"]["TrainingImage"].endswith("@sha256:" + "a" * 64)
    # smoke passes -> train, its time limit from the smoke's step rate
    sm.objects[f"{checkpoint_prefix(tid, 'smoke')}smolvla_base/SUMMARY.json"] = GOOD_SMOKE
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    train = sm.jobs[job_name(tid, "train")]["spec"]
    assert train["StoppingCondition"]["MaxRuntimeInSeconds"] == max_runtime_seconds(20000, 4.5)
    assert train["HyperParameters"]["mirror_published"] == "1" and train["HyperParameters"]["keep_checkpoints"] == "3"
    assert train["HyperParameters"]["accept_licence"] == "1" and "EnableManagedSpotTraining" not in train
    assert train["ResourceConfig"]["InstanceType"] == "ml.g7e.2xlarge"          # the default (first offered) type
    code, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["stage"] == "train" and d["smokeResult"]["passed"] and d["stages"]["smoke"]["status"] == "Completed"
    assert "consoleUrl" in d["stages"]["train"]
    # train completes -> the model is registered and runs with the stack
    pub = published_prefix(tid, "smolvla_base")
    sm.objects[pub + "SUMMARY.json"] = {**GOOD_SMOKE, "evals": {"eval_last.json": {"joints_mae": 7.0, "joints_hold": 20.0,
                                                                                    "beats_hold": "6/6"}}}
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    code, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "succeeded" and d["model"]["name"] == "pick_orange_ft" and d["result"]["ratio"] == 0.35
    model_yaml = yaml.safe_load(sm.objects[pub + "model.yaml"])            # JSON written by the API is YAML
    assert model_yaml["weights"] == "pretrained_model" and model_yaml["inference"]["step_s"] == pytest.approx(1 / 60)
    _, cat = call(app, "GET", "/v1/catalog")
    m = next(x for x in cat["models"] if x["name"] == "pick_orange_ft")
    assert m["trained"] and m["control_stacks"] == ["smolvla"] and "package_prefix" not in m
    assert "pick_orange_ft" in next(c for c in cat["controllers"] if c["name"] == "smolvla")["models"]
    run = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "controller": "smolvla",
           "episodes": 1, "model": "pick_orange_ft"}
    code, r = call(app, "POST", "/v1/runs", run)
    assert code == 202, r
    launcher_env = app.launcher.launched[-1][1]
    assert launcher_env["MODEL"] == "pick_orange_ft" and launcher_env["MODEL_PREFIX"] == pub.rstrip("/")
    # the name is taken now; delete removes the model with the training job
    assert call(app, "POST", "/v1/trainings", REQ)[0] == 409
    code, gone = call(app, "DELETE", f"/v1/trainings/{tid}")
    assert code == 200 and gone["model"] == "pick_orange_ft"
    _, cat = call(app, "GET", "/v1/catalog")
    assert "pick_orange_ft" not in {x["name"] for x in cat["models"]}


def test_a_job_on_a_gpu_without_a_measured_rate_still_reserves_an_estimate(tenv):
    app, _, _ = tenv
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "rate_unknown", "instanceType": "ml.g7e.2xlarge"})
    assert code == 202, t
    assert t["estimatedHours"] is None and t["estimate"]["usd"] > 0          # SmolVLA has a rate on L40S only


def test_a_fine_tune_can_start_from_a_catalog_model(tenv):
    from robots_sim_api import trainings

    app, store, sm = tenv
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "initFrom": "smolvla_pickorange_15k", "modelName": "orange_more"})
    assert code == 202, t
    assert t["initFrom"] == {"model": "smolvla_pickorange_15k", "s3Prefix": "packages/models/smolvla_pickorange_15k/fetched/"}
    tid = t["trainingId"]
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "stage")))
    chans = {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"] for c in
             sm.jobs[job_name(tid, "smoke")]["spec"]["InputDataConfig"]}
    assert chans["init"] == "s3://data/packages/models/smolvla_pickorange_15k/fetched/" and "hub" in chans
    for body, words in (({"initFrom": "nope"}, "unknown model"), ({"recipe": "smolvla", "initFrom": "smolvla_pickorange_15k"},
                                                                "from scratch"),
                        ({"recipe": "act", "initFrom": "smolvla_pickorange_15k", "acceptLicence": False}, "from scratch")):
        code, err = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "orange_x", **body})
        assert code in (400, 404) and words in err["error"], (body, err)


def test_staged_weights_skip_the_staging_job_and_a_failed_smoke_stops(tenv):
    from robots_sim_api import trainings

    app, store, sm = tenv
    sm.objects["training/hub/smolvla/_STAGED.json"] = {
        "materialized": True, "artifacts": [{"repo": a["repo"], "resolved_sha": a["revision"]} for a in RECIPES["smolvla"]["hub_artifacts"]]}
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "recipe": "smolvla", "modelName": "scratch_one", "spot": True,
                                                   "acceptLicence": False})
    assert code == 202 and t["stage"] == "smoke", t
    tid = t["trainingId"]
    assert sm.jobs[job_name(tid, "smoke")]["spec"]["EnableManagedSpotTraining"] is True
    sm.objects[f"{checkpoint_prefix(tid, 'smoke')}smolvla/SUMMARY.json"] = {**GOOD_SMOKE, "smoke": {"bf16_trainable_params": 3}}
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    code, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "failed" and "bf16" in d["failureReason"] and job_name(tid, "train") not in sm.jobs


def test_racing_advances_do_not_fail_a_started_stage(tenv):
    """SageMaker emits several events per job; two watcher invocations can both start the next stage. The loser may
    get ResourceLimitExceeded (the winner's job holds the only instance) instead of "name exists": still not a failure
    (seen on a deployed run)."""
    from robots_sim_api import trainings

    app, store, sm = tenv
    _, t = call(app, "POST", "/v1/trainings", REQ)
    tid = t["trainingId"]
    ev = sm.finish(job_name(tid, "stage"))
    original = sm.create_job

    def quota_after_first(spec):
        if spec["TrainingJobName"] in sm.jobs:
            raise RuntimeError("ResourceLimitExceeded: The account-level service limit 'ml.g7e.2xlarge for training job usage' is 1")
        original(spec)

    sm.create_job = quota_after_first
    item = trainings._get(store, tid)                 # both invocations read the item before either advanced it
    trainings._completed(store, sm, item, "stage", ev["detail"])
    trainings._completed(store, sm, item, "stage", ev["detail"])
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "running" and d["stage"] == "smoke" and not d.get("failureReason")
    # no instance type can start (quota or capacity on every one): the training waits instead of failing (design §5.11)
    sm.objects[f"{checkpoint_prefix(tid, 'smoke')}smolvla_base/SUMMARY.json"] = GOOD_SMOKE
    sm.create_job = lambda spec: (_ for _ in ()).throw(RuntimeError("ResourceLimitExceeded"))
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "waiting" and d["waitingStage"] == "train" and "ResourceLimitExceeded" in d["waitingReason"]
    # a real failure to start (not capacity) is still reported
    sm.create_job = lambda spec: (_ for _ in ()).throw(RuntimeError("AccessDenied: the role cannot pass itself"))
    trainings.start_waiting(store, sm)
    _, d = call(app, "GET", f"/v1/trainings/{tid}")
    assert d["status"] == "failed" and "could not start the train job" in d["failureReason"]


def test_a_failed_job_and_cancel(tenv):
    from robots_sim_api import trainings

    app, store, sm = tenv
    _, t = call(app, "POST", "/v1/trainings", REQ)
    trainings.on_job_event(store, sm, sm.finish(job_name(t["trainingId"], "stage"), "Failed", FailureReason="no capacity"))
    _, d = call(app, "GET", f"/v1/trainings/{t['trainingId']}")
    assert d["status"] == "failed" and d["failureReason"] == "no capacity"
    _, t2 = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "second_one"})
    assert call(app, "DELETE", f"/v1/trainings/{t2['trainingId']}")[0] == 409          # active: cancel first
    code, c = call(app, "POST", f"/v1/trainings/{t2['trainingId']}/cancel")
    assert code == 200 and sm.stopped == [job_name(t2["trainingId"], "stage")]
    _, d = call(app, "GET", f"/v1/trainings/{t2['trainingId']}")                      # the poll sees it stopped
    assert d["status"] == "running"
    sm.finish(job_name(t2["trainingId"], "stage"), "Stopped")
    _, d = call(app, "GET", f"/v1/trainings/{t2['trainingId']}")
    assert d["status"] == "cancelled" and not d.get("failureReason")


def test_training_validation(tenv):
    app, store, sm = tenv
    assert call(app, "POST", "/v1/trainings", {**REQ, "acceptLicence": False})[1]["error"].startswith("recipe smolvla_base")
    for bad in ({"recipe": "pi0"}, {"dataset": "nope"}, {"modelName": "Bad Name"}, {"steps": 100}, {"batchSize": 0},
                {"instanceType": "ml.p5.48xlarge"}, {"robot": "rover"}):
        code, err = call(app, "POST", "/v1/trainings", {**REQ, **bad})
        assert code == 400, (bad, err)
    assert call(app, "POST", "/v1/trainings", {**REQ, "modelName": "smolvla_pickorange_15k"})[0] == 409
    store.put({"runId": DATASET_PREFIX + "ds2", "itemId": DATASET_ITEM, **DATASET, "datasetId": "ds2",
               "compatibleRobots": [], "robot": None, "robotFit": {"so101": ["cameras ..."]}})
    code, err = call(app, "POST", "/v1/trainings", {**REQ, "dataset": "ds2"})
    assert code == 400 and "matches no robot" in err["error"]
    assert not sm.jobs


def test_stub_mode_records_and_fails_clearly(tenv):
    from robots_sim_api.trainings import StubTrainingBackend

    _app, store, _sm = tenv
    stub = build_app(store, FakeLauncher(), ArtifactStore(None), training=StubTrainingBackend())
    code, t = call(stub, "POST", "/v1/trainings", REQ)
    assert code == 202 and t["status"] == "failed" and "stub" in t["failureReason"]
    assert call(stub, "GET", "/v1/me")[1]["training"] == "stub"


def test_deleting_a_training_job_deletes_its_prefix_in_s3(monkeypatch):
    """The prefix guard once allowed runs/ and datasets/ only, so deleting a training job silently left its
    checkpoints (6.8 GB) in S3 (seen on the deployed stack)."""
    import boto3

    deleted = []

    class S3:
        def get_paginator(self, _name):
            class P:
                def paginate(self, Bucket, Prefix):
                    return [{"Contents": [{"Key": Prefix + "train/checkpoints/a"}, {"Key": Prefix + "smoke/b"}]}]
            return P()

        def delete_objects(self, Bucket, Delete):
            deleted.extend(o["Key"] for o in Delete["Objects"])
            return {}

    monkeypatch.setattr(boto3, "client", lambda name, **kw: S3())
    store = ArtifactStore("bucket")
    assert store.delete_prefix("training/t1/") == 2 and deleted == ["training/t1/train/checkpoints/a", "training/t1/smoke/b"]
    assert store.delete_prefix("runs/r1/") == 2
    for bad in ("training/hub/", "training/", "training/t1/x/", "packages/models/", "datasets//"):
        with pytest.raises(ValueError):
            store.delete_prefix(bad)
    assert ArtifactStore(None).delete_prefix("training/t1/") == 0


def test_a_fine_tuning_sweep_varies_steps(tenv):
    app, store, sm = tenv
    code, sw = call(app, "POST", "/v1/training-sweeps", {**REQ, "modelName": "sft_sweep", "grid": {"steps": [1000, 2000]}})
    assert code == 202, sw
    assert [t["steps"] for t in sw["trainings"]] == [1000, 2000] and [t["modelName"] for t in sw["trainings"]] == ["sft_sweep_1", "sft_sweep_2"]
    assert call(app, "POST", "/v1/training-sweeps", {**REQ, "modelName": "x", "seeds": [1, 2]})[0] == 400
    assert call(app, "POST", "/v1/training-sweeps", {**REQ, "modelName": "x", "grid": {"lr": [1]}})[0] == 400


def test_data_size_sweep_trains_on_subsets_with_one_held_out_set_and_evaluates_each_model(tenv):
    """a fine-tuning sweep over datasetEpisodes; each member trains on the first N episodes, is evaluated open loop
    on the same held-out episodes, and starts its robots-sim run when it succeeds (``evaluate``)."""
    from robots_sim_api import trainings

    app, store, sm = tenv
    ev = {"scene": "leisaac_kitchen_orange", "task": "pick_orange", "episodes": 5, "seed": 7}
    code, sw = call(app, "POST", "/v1/training-sweeps", {**REQ, "modelName": "data_size", "smoke": False, "evaluate": ev,
                                                         "grid": {"datasetEpisodes": [10, 50]}})
    assert code == 202, sw
    assert [t["datasetEpisodes"] for t in sw["trainings"]] == [10, 50]
    assert sw["trainings"][0]["heldoutEpisodes"] == list(range(54, 60))       # the last 10 %, for every member
    tid = sw["trainings"][0]["trainingId"]
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "stage")))
    hp = sm.jobs[job_name(tid, "train")]["spec"]["HyperParameters"]
    assert json.loads(hp["episodes"]) == list(range(10)) and hp["heldout"] == " ".join(str(i) for i in range(54, 60))
    pub = published_prefix(tid, "smolvla_base")
    sm.objects[pub + "SUMMARY.json"] = {**GOOD_SMOKE, "evals": {"eval_last.json": {"joints_mae": 7.0, "joints_hold": 20.0,
                                                                                    "beats_hold": "6/6"}}}
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    d = call(app, "GET", f"/v1/trainings/{tid}")[1]
    assert d["status"] == "succeeded" and d.get("evaluationRunId"), d.get("evaluationError")
    run = call(app, "GET", f"/v1/runs/{d['evaluationRunId']}")[1]
    assert run["model"] == "data_size_1" and run["metrics"]["total"] == 5 and run["seed"] == 7 and run["controller"] == "smolvla"
    # validation
    assert call(app, "POST", "/v1/trainings", {**REQ, "modelName": "x_big", "datasetEpisodes": 59})[0] == 400
    assert call(app, "POST", "/v1/trainings", {**REQ, "modelName": "x_ev", "evaluate": {"scene": "s"}})[0] == 400


@pytest.mark.parametrize("recipe", ["act", "diffusion"])
def test_a_from_scratch_recipe_skips_staging_and_has_no_hub_channel(tenv, recipe):
    """ACT and Diffusion Policy train from scratch: the job starts at the smoke stage, without a hub channel."""
    app, store, sm = tenv
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "recipe": recipe, "modelName": f"{recipe}_lift", "steps": 20000})
    assert code == 202, t
    tid = t["trainingId"]
    assert job_name(tid, "stage") not in sm.jobs
    spec = sm.jobs[job_name(tid, "smoke")]["spec"]
    assert [c["ChannelName"] for c in spec["InputDataConfig"]] == ["train"]
    assert spec["HyperParameters"]["policy"] == recipe and t["controlStacks"] == ["smolvla"]


class _SimvlaSageMaker(FakeSageMaker):
    def simvla_image_uri(self):
        return "1.dkr.ecr.eu-west-2.amazonaws.com/robots-sim/simvla@sha256:" + "b" * 64


def test_a_simvla_model_trains_in_its_own_image_and_runs_behind_the_fleets_server(tenv):
    """SimVLA (design §5.9, §5.10) trains in robots-sim/simvla; its model names the server image, runs with the
    policy-server stack, and a run of it asks the runner for that server (POLICY_SERVER)."""
    from robots_sim_api import trainings

    app, store, _ = tenv
    sm = _SimvlaSageMaker()
    app2 = build_app(store, app.launcher, ArtifactStore(None), training=sm)
    code, t = call(app2, "POST", "/v1/trainings", {**REQ, "recipe": "simvla", "modelName": "lift_simvla", "steps": 20000})
    assert code == 202, t
    tid = t["trainingId"]
    assert t["stage"] == "smoke" and t["controlStacks"] == ["policy_server"]
    smoke = sm.jobs[job_name(tid, "smoke")]["spec"]
    assert smoke["AlgorithmSpecification"]["TrainingImage"].endswith("@sha256:" + "b" * 64)
    assert [c["ChannelName"] for c in smoke["InputDataConfig"]] == ["train"]
    sm.objects[f"{checkpoint_prefix(tid, 'smoke')}simvla/SUMMARY.json"] = GOOD_SMOKE
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "smoke")))
    pub = published_prefix(tid, "simvla")
    sm.objects[pub + "SUMMARY.json"] = GOOD_SMOKE
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    doc = yaml.safe_load(sm.objects[pub + "model.yaml"])
    assert doc["policy_type"] == "openpi_server" and doc["server"] == {"image": "simvla"}
    assert doc["interface"]["cameras"] == {"front": "observation/images/front", "wrist": "observation/images/wrist"}
    assert doc["interface"]["state"]["key"] == "observation/state" and doc["training"]["framework"].startswith("SimVLA")
    run = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "controller": "policy_server",
           "episodes": 1, "model": "lift_simvla"}
    code, r = call(app2, "POST", "/v1/runs", run)
    assert code == 202, r
    env = app.launcher.launched[-1][1]
    assert env["POLICY_SERVER"] == "simvla" and env["MODEL"] == "lift_simvla" and env["MODEL_PREFIX"] == pub.rstrip("/")


RECIPE_MANIFEST = {"name": "bc_state", "kind": "recipe", "entrypoint": "bc.train:train", "policy": "bc.policy:make_policy",
                   "robots": ["so101"], "params": {"epochs": 5}}


def test_a_recipe_component_trains_and_its_model_runs(tenv):
    from robots_sim_api import trainings

    app, store, sm = tenv
    bundle = "b" * 32
    sm.objects[f"sources/{bundle}/_manifest.json"] = RECIPE_MANIFEST
    req = {"recipe": "component", "component": {"bundle": bundle, "params": {"epochs": 7}}, "dataset": "ds1",
           "modelName": "bc_from_folder"}
    code, t = call(app, "POST", "/v1/trainings", req)
    assert code == 202, t
    tid = t["trainingId"]
    assert t["status"] == "running" and t["stage"] == "train"
    spec = sm.jobs[job_name(tid, "train")]["spec"]
    chans = {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"] for c in spec["InputDataConfig"]}
    assert chans == {"train": "s3://data/datasets/ds1/dataset/", "code": f"s3://data/sources/{bundle}/"}
    assert spec["HyperParameters"]["entry"] == "bc.train:train" and '"epochs": 7' in spec["HyperParameters"]["params"]
    assert spec["AlgorithmSpecification"]["ContainerEntrypoint"][:2] == ["python3", "-c"]
    pub = published_prefix(tid, "component")
    sm.objects[pub + "SUMMARY.json"] = {"ok": True, "metrics": {"loss": 0.1}, "seconds": 30}
    trainings.on_job_event(store, sm, sm.finish(job_name(tid, "train")))
    code, t = call(app, "GET", f"/v1/trainings/{tid}")
    assert t["status"] == "succeeded" and t["model"]["policy_type"] == "component"
    assert t["kind"] == "component" and t["controlStacks"] == ["component"] and t["result"] == {"loss": 0.1}
    # a record written without controlStacks (older jobs) reads the same
    store.update(trainings._key(tid), trainings.TRAINING_ITEM, {"controlStacks": None})
    assert call(app, "GET", f"/v1/trainings/{tid}")[1]["controlStacks"] == ["component"]
    assert t["model"]["component"] == {"bundle": bundle, "name": "bc_state", "policy": "bc.policy:make_policy", "git": {}}
    # the model runs on the component stack, built from the recipe's policy entrypoint, with its files
    app.launcher.launched.clear()
    from robots_sim_api.runs import ArtifactStore as AS

    class Bucket(AS):
        def __init__(self):
            super().__init__(None)

        def get_text(self, key):
            import json as _j
            v = sm.objects.get(key)
            return None if v is None else _j.dumps(v)
    import robots_sim_api.runs as runs_mod
    req_run = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "model": "bc_from_folder",
               "episodes": 1, "seed": 1}
    catalog.invalidate()
    payload = runs_mod._validate(dict(req_run), Bucket())
    assert payload["controller"] == "component" and payload["model"] == "bc_from_folder"
    assert payload["component"]["entry"] == "bc.policy:make_policy" and payload["component"]["kind"] == "policy"
    code, err = call(app, "POST", "/v1/trainings", {**req, "modelName": "x_other", "component": {"bundle": "c" * 32}})
    assert code == 400



def test_method_knobs_become_trainer_flags_and_are_checked_per_recipe(tenv):
    app, store, sm = tenv
    code, t = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "knobs_a", "learningRate": 5e-5, "weightDecay": 1e-4,
                                                  "imageAugmentation": True, "freezeVisionEncoder": False, "seed": 7})
    assert code == 202, t
    assert t["overrides"] == ["--policy.optimizer_lr=5e-05", "--policy.optimizer_weight_decay=0.0001",
                              "--dataset.image_transforms.enable=true", "--policy.freeze_vision_encoder=false"]
    assert t["methodKnobs"]["seed"] == 7
    from robots_sim_api import trainings

    trainings.on_job_event(store, sm, sm.finish(job_name(t["trainingId"], "stage")))
    hp = sm.jobs[job_name(t["trainingId"], "smoke")]["spec"]["HyperParameters"]
    assert hp["overrides"] == " ".join(t["overrides"]) and hp["seed"] == "7"
    # a recipe that trains its own chunk takes chunkSize; the base recipe keeps the pretrained one
    sm.objects["training/hub/smolvla/_STAGED.json"] = {
        "materialized": True, "artifacts": [{"repo": a["repo"], "resolved_sha": a["revision"]} for a in RECIPES["smolvla"]["hub_artifacts"]]}
    code, t2 = call(app, "POST", "/v1/trainings", {**REQ, "recipe": "smolvla", "modelName": "knobs_b", "chunkSize": 25,
                                                   "acceptLicence": False})
    assert code == 202 and t2["chunk"] == 25, t2
    for body, words in (({"chunkSize": 25}, "pretrained chunk"), ({"learningRate": 1.0}, "learningRate"),
                        ({"imageAugmentation": "yes"}, "true or false"), ({"seed": -1}, "seed"),
                        ({"recipe": "act", "freezeVisionEncoder": True, "acceptLicence": False}, "SmolVLA recipes")):
        code, err = call(app, "POST", "/v1/trainings", {**REQ, "modelName": "knobs_x", **body})
        assert code == 400 and words in err["error"], (body, err)
