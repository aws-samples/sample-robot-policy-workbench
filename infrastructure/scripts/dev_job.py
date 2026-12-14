#!/usr/bin/env python3
"""Dev bench: run scripts from a local folder inside the deployed RL image as a SageMaker job, without rebuilding the image.

The files go to ``s3://<bucket>/dev/<run>/code/`` as the job's ``code`` input channel (``/opt/ml/input/data/code`` in the
container) and the job's entry point is overridden to run one of them with the image's Isaac Lab Python. The script gets its
hyperparameters in ``/opt/ml/input/config/hyperparameters.json``, among them ``out_s3`` (``s3://<bucket>/dev/<run>/out``), where it
writes its results as it goes; the training role may read and write ``dev/*``. The image's own code (``/opt/ml/code``,
fauna-lab, Isaac Lab) is all there to import.

    export AWS_PROFILE=<profile> ROBOTS_SIM_REGION=<region>   # default: the profile's region
    python infrastructure/scripts/dev_job.py run --code mydir --entry probe.py [--hp key=value ...] [--instance-type ml.g7e.4xlarge]
                                                 [--wait] [--fetch DIR] [--hold-s 1800 --remote-debug]
    python infrastructure/scripts/dev_job.py fetch <run> DIR
    python infrastructure/scripts/dev_job.py shell <job name>    # with --remote-debug: a shell in the running container

``--remote-debug`` sets ``RemoteDebugConfig``: ``aws ssm start-session --target sagemaker-training-job:<job>_algo-1`` then opens a
shell in the container (Session Manager plugin needed locally); ``--hold-s`` keeps the job alive after the script ends.
infrastructure/scripts/render_probe.py is built on this module.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

CONFIG_PARAM = "/robots-sim/training/config"
PREFIX = "dev"                                         # the training role reads and writes dev/* (training_stack.py)
PYTHON = "/opt/isaaclab-venv/bin/python"
CODE_DIR = "/opt/ml/input/data/code"
TERMINAL = ("Completed", "Failed", "Stopped")


def region() -> str:
    """The region the job runs in: ``ROBOTS_SIM_REGION``, else the AWS SDK's default region (profile or ``AWS_REGION``). A region
    other than the platform's home one is set up first by add_region.py."""
    import boto3

    r = os.environ.get("ROBOTS_SIM_REGION") or boto3.Session().region_name
    if not r:
        raise SystemExit("no region: set ROBOTS_SIM_REGION or the profile's region")
    return r


def clients():
    import boto3

    s = boto3.Session(region_name=region())
    return s.client("sagemaker"), s.client("s3"), s.client("ssm")


def training_config(ssm) -> dict:
    return json.loads(ssm.get_parameter(Name=CONFIG_PARAM)["Parameter"]["Value"])


def new_run(kind: str = "dev") -> tuple[str, str]:
    """(run id, job name)."""
    run = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    return run, f"rs-{kind}-{run}"


def out_s3(bucket: str, run: str) -> str:
    return f"s3://{bucket}/{PREFIX}/{run}/out"


def job_spec(*, name: str, image: str, role: str, bucket: str, run: str, entry: str, instance: str, hp: dict, max_s: int,
             remote_debug: bool = False, kind: str = "dev") -> dict:
    """The CreateTrainingJob request: the RL image, its entry point overridden to ``entry`` of the code channel."""
    return {
        "TrainingJobName": name,
        "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File",
                                   "ContainerEntrypoint": [PYTHON, f"{CODE_DIR}/{entry}"]},
        "RoleArn": role,
        "HyperParameters": {k: str(v) for k, v in {"out_s3": out_s3(bucket, run), **hp}.items()},
        "InputDataConfig": [{"ChannelName": "code", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/{PREFIX}/{run}/code/", "S3DataDistributionType": "FullyReplicated"}}}],
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/{PREFIX}/{run}/output/"},
        "ResourceConfig": {"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": 100},
        "StoppingCondition": {"MaxRuntimeInSeconds": max_s},
        "EnableNetworkIsolation": False,
        "Environment": {"PYTHONUNBUFFERED": "1"},
        "Tags": [{"Key": "project", "Value": "robots-sim"}, {"Key": "robots-sim:kind", "Value": kind}],
    } | ({"RemoteDebugConfig": {"EnableRemoteDebug": True}} if remote_debug else {})


def upload(s3, bucket: str, run: str, files: dict[str, bytes | Path]) -> None:
    """Put ``files`` (name in the code channel -> local path or bytes) under the run's code prefix."""
    for name, src in files.items():
        key = f"{PREFIX}/{run}/code/{name}"
        if isinstance(src, Path):
            s3.upload_file(str(src), bucket, key)
        else:
            s3.put_object(Bucket=bucket, Key=key, Body=src)


def folder_files(folder: Path) -> dict[str, Path]:
    """Every file of ``folder`` (caches and hidden files left out), by its path relative to it."""
    return {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and not any(x.startswith(".") for x in p.relative_to(folder).parts)}


def start(*, entry: str, files: dict[str, bytes | Path], hp: dict, instance: str, max_s: int, image: str | None = None,
          remote_debug: bool = False, kind: str = "dev", dry_run: bool = False) -> dict:
    """Upload the files and create the job. Returns {run, job, bucket, out_s3, spec}."""
    sm, s3, ssm = clients()
    cfg = training_config(ssm)
    bucket = cfg["bucket"]
    run, name = new_run(kind)
    image = image or ssm.get_parameter(Name=cfg["rlImageParam"])["Parameter"]["Value"]
    if entry not in files:
        raise SystemExit(f"the entry {entry!r} is not among the uploaded files {sorted(files)}")
    spec = job_spec(name=name, image=image, role=cfg["roleArn"], bucket=bucket, run=run, entry=entry, instance=instance,
                    hp=hp, max_s=max_s, remote_debug=remote_debug, kind=kind)
    info = {"run": run, "job": name, "bucket": bucket, "out_s3": out_s3(bucket, run), "spec": spec}
    if dry_run:
        return info
    upload(s3, bucket, run, files)
    sm.create_training_job(**spec)
    print(f"run {run}: job {name} on {instance}; logs: CloudWatch /aws/sagemaker/TrainingJobs, stream {name}/algo-1-*; "
          f"results {info['out_s3']}/", flush=True)
    return info


def wait(job: str, on_poll=None, every_s: int = 30) -> dict:
    """Poll the job until it ends; ``on_poll(describe)`` is called on every poll. Returns the last describe."""
    sm, _, _ = clients()
    while True:
        d = sm.describe_training_job(TrainingJobName=job)
        if on_poll is not None:
            on_poll(d)
        if d["TrainingJobStatus"] in TERMINAL:
            print(f"job {d['TrainingJobStatus']} ({d.get('FailureReason', '')}) billable {d.get('BillableTimeInSeconds')} s",
                  flush=True)
            return d
        time.sleep(every_s)


def read_json(bucket: str, key: str) -> dict | None:
    _, s3, _ = clients()
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    except Exception:  # noqa: BLE001 - not written yet
        return None


def fetch(bucket: str, run: str, dest: Path) -> int:
    """Download the run's results (``dev/<run>/out/``) to ``dest``."""
    _, s3, _ = clients()
    pref = f"{PREFIX}/{run}/out/"
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=pref):
        for o in page.get("Contents", []):
            p = dest / o["Key"][len(pref):]
            p.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, o["Key"], str(p))
            n += 1
    print(f"fetched {n} files to {dest}")
    return n


def _hp(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        k, sep, v = p.partition("=")
        if not sep or not k:
            raise SystemExit(f"--hp takes key=value, got {p!r}")
        out[k] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a script of a local folder on the RL image")
    r.add_argument("--code", required=True, type=Path, help="the folder to upload as the code channel")
    r.add_argument("--entry", required=True, help="the script to run, relative to --code")
    r.add_argument("--hp", action="append", default=[], help="a hyperparameter key=value for the script (repeatable)")
    r.add_argument("--instance-type", default="ml.g7e.4xlarge")
    r.add_argument("--max-runtime-s", type=int, default=3600)
    r.add_argument("--hold-s", type=int, default=0, help="the script may read hold_s to stay alive at its end")
    r.add_argument("--remote-debug", action="store_true")
    r.add_argument("--image", help="image URI (default: the deployed RL image)")
    r.add_argument("--wait", action="store_true")
    r.add_argument("--fetch", type=Path)
    r.add_argument("--dry-run", action="store_true")
    f = sub.add_parser("fetch", help="download a run's results")
    f.add_argument("run")
    f.add_argument("dest", type=Path)
    s = sub.add_parser("shell", help="a shell in a running job started with --remote-debug")
    s.add_argument("job", help="the job name (rs-dev-<run>, rs-probe-<run>)")
    a = ap.parse_args()

    if a.cmd == "fetch":
        _, _, ssm = clients()
        fetch(training_config(ssm)["bucket"], a.run, a.dest)
        return 0
    if a.cmd == "shell":
        target = f"sagemaker-training-job:{a.job}_algo-1"
        cmd = ["aws", "ssm", "start-session", "--target", target, "--region", region()]
        print(" ".join(shlex.quote(c) for c in cmd), flush=True)
        return subprocess.call(cmd)
    hp = {**_hp(a.hp), **({"hold_s": a.hold_s} if a.hold_s else {})}
    info = start(entry=a.entry, files=folder_files(a.code), hp=hp, instance=a.instance_type,
                 max_s=a.max_runtime_s + a.hold_s, image=a.image, remote_debug=a.remote_debug, dry_run=a.dry_run)
    if a.dry_run:
        print(json.dumps(info["spec"], indent=1))
        return 0
    if not (a.wait or a.fetch):
        return 0
    d = wait(info["job"])
    if a.fetch:
        fetch(info["bucket"], info["run"], a.fetch)
    return 0 if d["TrainingJobStatus"] == "Completed" else 1


if __name__ == "__main__":
    sys.exit(main())
