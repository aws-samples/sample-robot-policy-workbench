"""Put the videos of finished datasets back on exact frame times, in place (lerobot_v3.on_grid_bsf).

Exports made before the converter retimed its concatenation drift by a few 1/30000 s ticks late in long video files,
which LeRobot's 0.1 ms tolerance rejects (FrameTimestampError when training). Run in the account as a one-off task of
the dataset image (its role reads and writes datasets/*):

    python -m robots_sim_dataset.repair <datasetId> [<datasetId> ...]      DATA_BUCKET from the environment

A video already on its grid is left alone; one that is not is retimed (a stream copy) and uploaded over itself.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import boto3

from .lerobot_v3 import retime


def on_grid(path: Path) -> bool:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts", "-of", "csv=p=0",
                        str(path)], capture_output=True, text=True, check=True)
    return all(int(x) % 1000 == 0 for x in r.stdout.split())


def repair(s3, bucket: str, dataset_id: str) -> dict:
    prefix = f"datasets/{dataset_id}/dataset/"
    info = json.loads(s3.get_object(Bucket=bucket, Key=prefix + "meta/info.json")["Body"].read())
    fps = int(info.get("fps") or 30)
    keys = [o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix + "videos/")
            for o in page.get("Contents", []) if o["Key"].endswith(".mp4")]
    fixed = []
    with tempfile.TemporaryDirectory() as d:
        for k in keys:
            src, out = Path(d) / "in.mp4", Path(d) / "out.mp4"
            s3.download_file(bucket, k, str(src))
            if not on_grid(src):
                retime(src, out, fps)
                if not on_grid(out):
                    raise RuntimeError(f"{k}: still off its frame grid after retiming")
                s3.upload_file(str(out), bucket, k, ExtraArgs={"ContentType": "video/mp4"})
                fixed.append(k[len(prefix):])
            src.unlink(missing_ok=True)
            out.unlink(missing_ok=True)
    return {"datasetId": dataset_id, "videos": len(keys), "retimed": fixed}


def main(argv: list[str]) -> int:
    s3, bucket = boto3.client("s3"), os.environ["DATA_BUCKET"]
    for ds in argv:
        print(json.dumps(repair(s3, bucket, ds)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
