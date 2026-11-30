#!/usr/bin/env python3
"""Write ``meta/replay.json`` again for a dataset recorded in robots-sim (design §5.11).

    make_replay.py <dataset-id> [--bucket B] [--stack RobotsSimPlatform] [--object Cube]

Reads the dataset's frame table and episode table from S3 (the parquet files only, no videos), takes each
episode's actions and its recorded start (``source/start``: ``cube_xyz``) and uploads the replay file next to the
dataset. The bucket defaults to the platform stack's ``DataBucket…`` output. Needs pyarrow and boto3.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import boto3
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "contracts"))
from robots_sim_contracts.replay import replay_doc, replay_key  # noqa: E402


def data_bucket(stack: str, region: str) -> str:
    outs = boto3.client("cloudformation", region_name=region).describe_stacks(StackName=stack)["Stacks"][0]["Outputs"]
    return next(o["OutputValue"] for o in outs if o["OutputKey"].startswith("DataBucket"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--bucket", help="the data bucket (default: the platform stack's output)")
    ap.add_argument("--stack", default="RobotsSimPlatform")
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION", "eu-west-2"))
    ap.add_argument("--object", default="Cube", help="the scene object the recorded cube is in robots-sim")
    a = ap.parse_args()
    a.bucket = a.bucket or data_bucket(a.stack, a.region)
    s3 = boto3.client("s3", region_name=a.region)
    root = f"datasets/{a.dataset}/dataset/"

    def table(key: str):
        return pq.read_table(io.BytesIO(s3.get_object(Bucket=a.bucket, Key=root + key)["Body"].read()))

    info = json.loads(s3.get_object(Bucket=a.bucket, Key=root + "meta/info.json")["Body"].read())
    joints = (info["features"]["action"].get("names") or [])
    eps = table("meta/episodes/chunk-000/file-000.parquet").to_pylist()
    data = table("data/chunk-000/file-000.parquet")
    actions: dict[int, list] = defaultdict(list)
    for e, f, act in zip(data["episode_index"].to_pylist(), data["frame_index"].to_pylist(), data["action"].to_pylist()):
        actions[int(e)].append((int(f), act))
    out = []
    for ep in eps:
        i = int(ep["episode_index"])
        start = json.loads(ep.get("source/start") or "{}")
        if not start.get("cube_xyz"):
            print(f"episode {i}: no recorded start (the recorder did not store it)", file=sys.stderr)
            return 1
        out.append({"index": i, "start": {"objects": {a.object: start["cube_xyz"]}},
                    "action": [row for _, row in sorted(actions[i])]})
    doc = replay_doc(float(info["fps"]), list(joints), out)
    s3.put_object(Bucket=a.bucket, Key=replay_key(a.dataset), Body=json.dumps(doc).encode(), ContentType="application/json")
    print(f"wrote s3://{a.bucket}/{replay_key(a.dataset)}: {len(out)} episodes at {doc['fps']:g} fps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
