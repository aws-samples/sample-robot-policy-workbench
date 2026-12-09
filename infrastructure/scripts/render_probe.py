#!/usr/bin/env python3
"""Run the render probe (dev tool, dev/demo-video-recording.md): a matrix of capture variants of the Sprout demo clip in one
SageMaker job on the deployed RL image, each checked frame by frame (physics, Fabric, USD, segmentation of the rendered frame).

The probe scripts and the variant list go to S3 as the job's ``code`` channel and the job's entry point is overridden to run them,
so changing the probe needs no image rebuild.

    export AWS_PROFILE=robots ROBOTS_SIM_REGION=eu-west-2
    python infrastructure/scripts/render_probe.py --wait                       # the default matrix
    python infrastructure/scripts/render_probe.py --only base-gpu,viz-gpu --wait
    python infrastructure/scripts/render_probe.py --variants my.json --instance-type ml.g7e.4xlarge --wait --fetch /tmp/probe
    python infrastructure/scripts/render_probe.py --show <run-id> [--fetch DIR]  # a run's summary (and its files)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TRAINER = REPO / "images" / "rl" / "trainer"
CONFIG_PARAM = "/robots-sim/training/config"
PREFIX = "training/_probe"          # the training role may read and write training/*

SPECTATOR = "--/rtx/scenePartitioning/showAllPartitionsByDefault=true"
NO_FABRIC_XFORMS = "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false"

DEFAULT_VARIANTS = [
    {"id": "base-cpu", "capture": "kit", "device": "cpu"},
    {"id": "base-gpu", "capture": "kit", "device": "cuda:0"},
    {"id": "viz-gpu", "capture": "kit", "device": "cuda:0", "args": ["--viz", "kit", "--video"]},
    {"id": "viz-cpu", "capture": "kit", "device": "cpu", "args": ["--viz", "kit", "--video"]},
    {"id": "spect-gpu", "capture": "kit", "device": "cuda:0", "args": [f"--kit_args={SPECTATOR}"]},
    {"id": "nopart-gpu", "capture": "kit", "device": "cuda:0", "env": {"ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION": "0"}},
    {"id": "nofabxf-gpu", "capture": "kit", "device": "cuda:0", "args": [f"--kit_args={NO_FABRIC_XFORMS}"]},
    {"id": "nofabxf-cpu", "capture": "kit", "device": "cpu", "args": [f"--kit_args={NO_FABRIC_XFORMS}"]},
    {"id": "flush-gpu", "capture": "kit", "device": "cuda:0", "args": ["--viz", "kit", "--video", "--flush", "--rtx-sensors"]},
    {"id": "usd-cpu", "capture": "kit", "device": "cpu", "disable_fabric": True},
    {"id": "sensor-gpu", "capture": "sensor", "device": "cuda:0"},
    {"id": "sensor-cpu", "capture": "sensor", "device": "cpu"},
    {"id": "newton-gpu", "capture": "newton_gl", "device": "cuda:0"},
]


def clients():
    import boto3

    region = os.environ.get("ROBOTS_SIM_REGION") or "eu-west-2"
    s = boto3.Session(region_name=region)
    return s.client("sagemaker"), s.client("s3"), s.client("ssm")


def training_config(ssm) -> dict:
    return json.loads(ssm.get_parameter(Name=CONFIG_PARAM)["Parameter"]["Value"])


def job_spec(*, name: str, image: str, role: str, bucket: str, run: str, instance: str, hp: dict, max_s: int) -> dict:
    """The CreateTrainingJob request: the RL image, the entry point overridden to the matrix runner in the code channel."""
    return {
        "TrainingJobName": name,
        "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File",
                                   "ContainerEntrypoint": ["/opt/isaaclab-venv/bin/python",
                                                           "/opt/ml/input/data/code/fauna_render_probe_matrix.py"]},
        "RoleArn": role,
        "HyperParameters": {k: str(v) for k, v in hp.items()},
        "InputDataConfig": [{"ChannelName": "code", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/{PREFIX}/{run}/code/", "S3DataDistributionType": "FullyReplicated"}}}],
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/{PREFIX}/{run}/output/"},
        "ResourceConfig": {"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": 100},
        "StoppingCondition": {"MaxRuntimeInSeconds": max_s},
        "EnableNetworkIsolation": False,
        "Environment": {"PYTHONUNBUFFERED": "1"},
        "Tags": [{"Key": "project", "Value": "robots-sim"}, {"Key": "robots-sim:kind", "Value": "render-probe"}],
    }


def pick_variants(args) -> list[dict]:
    variants = json.loads(Path(args.variants).read_text()) if args.variants else DEFAULT_VARIANTS
    if args.only:
        want = [x for x in args.only.split(",") if x]
        known = {v["id"] for v in variants}
        missing = [x for x in want if x not in known]
        if missing:
            sys.exit(f"unknown variant(s) {missing}; known: {sorted(known)}")
        variants = [v for v in variants if v["id"] in want]
    return variants


def print_summary(s: dict) -> None:
    print(f"started {s.get('started')} ended {s.get('ended')} steps {s.get('steps')}")
    print(f"{'variant':16s} {'rc':8s} {'verdict':22s} {'phys m':>7s} {'fab body':>8s} {'fab mesh':>8s} {'usd':>6s} {'visible':>7s} "
          f"{'centroid/expected px':>20s} {'err px':>7s}  partitions")
    for vid, e in (s.get("variants") or {}).items():
        ce = f"{e.get('centroid_px')}/{e.get('expected_px')}"
        print(f"{vid:16s} {e.get('rc')!s:8s} {e.get('verdict')!s:22s} {e.get('moved_m')!s:>7s} {e.get('fabric_body_moved_m')!s:>8s} "
              f"{e.get('fabric_mesh_moved_m')!s:>8s} {e.get('usd_body_moved_m')!s:>6s} {e.get('visible')!s:>7s} {ce:>20s} "
              f"{e.get('track_err_px')!s:>7s}  {e.get('partitions')}")


def read_summary(s3, bucket: str, run: str) -> dict | None:
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=f"{PREFIX}/{run}/out/summary.json")["Body"].read())
    except Exception:  # noqa: BLE001 - not written yet
        return None


def fetch(s3, bucket: str, run: str, dest: Path) -> None:
    pref = f"{PREFIX}/{run}/out/"
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=pref):
        for o in page.get("Contents", []):
            p = dest / o["Key"][len(pref):]
            p.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, o["Key"], str(p))
            n += 1
    print(f"fetched {n} files to {dest}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variants", help="a JSON list of variants (default: the built-in matrix)")
    ap.add_argument("--only", help="comma-separated variant ids")
    ap.add_argument("--instance-type", default="ml.g5.4xlarge")
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--checkpoint", default="assets/checkpoints/walk/model.pt", help="a file of the fauna-lab checkout")
    ap.add_argument("--timeout-s", type=int, default=900, help="per variant")
    ap.add_argument("--hold-s", type=int, default=0)
    ap.add_argument("--image", help="RL image URI (default: the deployed one)")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--fetch", help="download the results to this directory when done")
    ap.add_argument("--show", help="print the summary of an earlier run id")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sm, s3, ssm = clients()
    cfg = training_config(ssm)
    bucket = cfg["bucket"]
    if args.show:
        s = read_summary(s3, bucket, args.show)
        if s is None:
            sys.exit(f"no summary for {args.show}")
        print_summary(s)
        if args.fetch:
            fetch(s3, bucket, args.show, Path(args.fetch))
        return 0

    variants = pick_variants(args)
    run = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    name = f"rs-probe-{run}"
    image = args.image or ssm.get_parameter(Name=cfg["rlImageParam"])["Parameter"]["Value"]
    hp = {"out_s3": f"s3://{bucket}/{PREFIX}/{run}/out", "parallel": args.parallel, "steps": args.steps,
          "checkpoint": args.checkpoint, "timeout_s": args.timeout_s, "hold_s": args.hold_s}
    n_rounds = -(-len(variants) // max(1, args.parallel))
    max_s = min(6 * 3600, 900 + n_rounds * args.timeout_s + args.hold_s)
    spec = job_spec(name=name, image=image, role=cfg["roleArn"], bucket=bucket, run=run, instance=args.instance_type, hp=hp,
                    max_s=max_s)
    print(f"run {run}: {len(variants)} variants {[v['id'] for v in variants]} on {args.instance_type}, job {name}")
    if args.dry_run:
        print(json.dumps(spec, indent=1))
        return 0
    for f in ("fauna_render_probe.py", "fauna_render_probe_matrix.py", "fauna_render_check.py"):
        s3.upload_file(str(TRAINER / f), bucket, f"{PREFIX}/{run}/code/{f}")
    s3.put_object(Bucket=bucket, Key=f"{PREFIX}/{run}/code/variants.json", Body=json.dumps(variants, indent=1).encode())
    sm.create_training_job(**spec)
    print(f"logs: CloudWatch /aws/sagemaker/TrainingJobs, stream {name}/algo-1-*; results s3://{bucket}/{PREFIX}/{run}/out/")
    if not args.wait:
        print(f"later: python {Path(__file__).name} --show {run}")
        return 0
    seen = 0
    while True:
        d = sm.describe_training_job(TrainingJobName=name)
        st = d["TrainingJobStatus"]
        s = read_summary(s3, bucket, run)
        done = len((s or {}).get("variants") or {})
        if done != seen:
            seen = done
            print(f"{time.strftime('%H:%M:%S')} {st} {d.get('SecondaryStatus')}: {done}/{len(variants)} variants done")
        if st in ("Completed", "Failed", "Stopped"):
            break
        time.sleep(30)
    print(f"job {st} ({d.get('FailureReason', '')}) billable {d.get('BillableTimeInSeconds')} s")
    s = read_summary(s3, bucket, run)
    if s:
        print_summary(s)
    if args.fetch:
        fetch(s3, bucket, run, Path(args.fetch))
    return 0 if st == "Completed" else 1


if __name__ == "__main__":
    sys.exit(main())
