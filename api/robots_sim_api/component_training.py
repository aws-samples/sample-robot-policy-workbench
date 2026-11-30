"""Training from a folder: a component of kind ``recipe`` (design §5.13) as a SageMaker job, and its model.

``POST /v1/trainings {"recipe": "component", "component": {"bundle", "params", "git"}, "dataset", "modelName",
"instanceType"?}``. The job runs on the training image (PyTorch, LeRobot): the bundle is its ``code`` channel, the
dataset its ``train`` channel; a bootstrap calls ``train(dataset, out, params)`` from the folder and publishes ``out``
with a SUMMARY.json. The model registered from it names the same bundle and its ``policy`` entrypoint, so a run of the
model (control stack ``component``) builds the policy from the folder with ``params["model_dir"]`` = the trained files.
"""
from __future__ import annotations

import base64
import json
from typing import Any

from robots_sim_contracts.training import INSTANCES, checkpoint_prefix, job_name, published_prefix, training_s3_prefix

from .router import ApiError

RECIPE = "component"
INSTANCE_TYPES = ("ml.g6.4xlarge", "ml.g5.2xlarge", "ml.g5.4xlarge", "ml.g7e.2xlarge")
MAX_RUNTIME_S = 4 * 3600

# run by the training image's Python: the folder from the code channel, its pinned requirements (network on), the
# trainer, the published model and its summary under /opt/ml/checkpoints (synced to S3 by SageMaker)
BOOTSTRAP = r'''
import importlib, json, os, subprocess, sys, time, traceback
from pathlib import Path
hp = json.load(open("/opt/ml/input/config/hyperparameters.json"))
code, data = Path("/opt/ml/input/data/code"), Path("/opt/ml/input/data/train")
out = Path("/opt/ml/checkpoints/component/published"); out.mkdir(parents=True, exist_ok=True)
summary = {"ok": False, "started": time.time()}
try:
    if (code / "requirements.txt").exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", "/opt/ml/code/deps",
                        "-r", str(code / "requirements.txt")], check=True)
        sys.path.insert(0, "/opt/ml/code/deps")
    sys.path.insert(0, str(code))
    mod, _, fn = hp["entry"].partition(":")
    params = json.loads(hp.get("params") or "{}")
    print(f"[component] {hp['entry']} on {data} -> {out}", flush=True)
    metrics = getattr(importlib.import_module(mod), fn)(dataset=data, out=out, params=params) or {}
    summary.update(ok=True, metrics=metrics)
except Exception as e:
    traceback.print_exc()
    summary.update(error=repr(e)[:2000])
summary["seconds"] = round(time.time() - summary.pop("started"), 1)
(out / "SUMMARY.json").write_text(json.dumps(summary, default=str))
print("[component] summary", json.dumps(summary, default=str)[:2000], flush=True)
sys.exit(0 if summary["ok"] else 1)
'''


# hyperparameter values are single-line strings too: the bootstrap travels base64-encoded
LOADER = ("import base64, json; exec(base64.b64decode("
          "json.load(open('/opt/ml/input/config/hyperparameters.json'))['bootstrap']))")
BOOTSTRAP_B64 = base64.b64encode(BOOTSTRAP.encode()).decode()
assert len(LOADER) <= 256 and len(BOOTSTRAP_B64) <= 2500


def validate(store, backend, payload: dict[str, Any], *, dataset, model_name, artifacts) -> dict[str, Any]:
    from .runs import resolve_component

    comp = payload.get("component")
    ds = dataset(str(payload.get("dataset") or ""))
    if ds is None or ds.get("status") != "succeeded":
        raise ApiError(400, "'dataset' must be the id of a finished dataset")
    robot = str(payload.get("robot") or ds.get("robot") or "")
    resolved = resolve_component(artifacts, comp, robot)
    if resolved["kind"] != "recipe":
        raise ApiError(400, f"component {resolved['name']!r} is a {resolved['kind']}: training needs a component of kind recipe")
    allowed = [i for i in INSTANCE_TYPES if i in (backend.config().get("instanceTypes") or list(INSTANCES))] or list(INSTANCE_TYPES)
    inst = payload.get("instanceType") or allowed[0]
    if inst not in INSTANCE_TYPES:
        raise ApiError(400, f"'instanceType' must be one of {list(INSTANCE_TYPES)}")
    return {"recipe": RECIPE, "kind": "component", "component": resolved, "datasetId": ds["datasetId"],
            "datasetName": ds.get("name"), "robot": robot, "controlStacks": ["component"], "policyType": "component",
            "modelName": model_name, "instanceType": inst, "smoke": False,
            "displayName": str(payload.get("displayName") or model_name)[:120]}


def spec(backend, t: dict[str, Any], stage: str, *, max_runtime_s: int, attempt: int = 1) -> dict[str, Any]:
    cfg = backend.config()
    bucket, tid, c = cfg["bucket"], t["trainingId"], t["component"]
    image = backend.image_uri()
    if not image:
        raise RuntimeError("the training image is not built yet (infrastructure/scripts/build_images.sh IMAGES=train)")

    def channel(name: str, uri: str) -> dict[str, Any]:
        return {"ChannelName": name, "InputMode": "File", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": uri, "S3DataDistributionType": "FullyReplicated"}}}
    return {
        "TrainingJobName": job_name(tid, stage, attempt),
        "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File",
                                   # an entrypoint element is at most 256 characters on one line: the bootstrap
                                   # travels as a hyperparameter (2500 characters) and the entrypoint runs it
                                   "ContainerEntrypoint": ["python3", "-c", LOADER]},
        "RoleArn": cfg["roleArn"],
        "HyperParameters": {"entry": c["entry"], "params": json.dumps(c.get("params") or {}), "robot": t["robot"],
                            "bootstrap": BOOTSTRAP_B64},
        "InputDataConfig": [channel("train", f"s3://{bucket}/datasets/{t['datasetId']}/dataset/"),
                            channel("code", f"s3://{bucket}/sources/{c['bundle']}/")],
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/{training_s3_prefix(tid)}{stage}/output/"},
        "CheckpointConfig": {"S3Uri": f"s3://{bucket}/{checkpoint_prefix(tid, stage)}", "LocalPath": "/opt/ml/checkpoints"},
        "ResourceConfig": {"InstanceType": t["instanceType"], "InstanceCount": 1, "VolumeSizeInGB": 50},
        "StoppingCondition": {"MaxRuntimeInSeconds": int(min(max_runtime_s, MAX_RUNTIME_S))},
        "EnableNetworkIsolation": False, "ProfilerConfig": {"DisableProfiler": True},
        "Environment": {"PYTHONUNBUFFERED": "1"},
        "Tags": [{"Key": "project", "Value": "robots-sim"}, {"Key": "robots-sim:trainingId", "Value": tid},
                 {"Key": "robots-sim:stage", "Value": stage}],
    }


def model_doc(t: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    c = t["component"]
    return {"name": t["modelName"], "display_name": t.get("displayName") or t["modelName"],
            "description": f"Trained by component {c['name']} ({c['bundle'][:8]}) on dataset {t.get('datasetName')} "
                           f"(training job {t['trainingId']}).",
            "policy_type": "component", "robots": [t["robot"]], "tasks": [],
            "component": {"bundle": c["bundle"], "name": c["name"], "policy": c.get("policy"), "git": c.get("git") or {}},
            "source": {"training": t["trainingId"], "recipe": RECIPE, "revision": None, "url": None, "hub": None},
            "training": {"dataset_id": t["datasetId"], "metrics": summary.get("metrics") or {},
                         "seconds": summary.get("seconds")}}


def completed(store, backend, t: dict[str, Any], stages: dict[str, Any], *, set_, now) -> None:
    prefix = published_prefix(t["trainingId"], RECIPE)
    summary = backend.read_json(prefix + "SUMMARY.json") or {}
    if not summary.get("ok"):
        set_(store, t["trainingId"], {"stages": stages, "status": "failed", "finishedAt": now(),
                                      "failureReason": f"the component's train() failed: {summary.get('error') or 'no SUMMARY.json'}"[:2000]})
        return
    doc = model_doc(t, summary)
    backend.put_text(prefix + "model.yaml", json.dumps(doc, indent=1) + "\n")
    set_(store, t["trainingId"], {"stages": stages, "status": "succeeded", "finishedAt": now(), "model": doc,
                                  "packagePrefix": prefix.rstrip("/"), "result": summary.get("metrics") or {}})
