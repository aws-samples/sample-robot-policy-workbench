#!/usr/bin/env python3
"""Mirror ``local: false`` package assets (model weights) from their pinned URLs into the data bucket.

Runs inside the AWS account (CodeBuild project ``robots-sim-mirror``, started by publish_packages.py), so large
files never pass through the machine that publishes. Standard library + boto3 only.

    mirror_assets.py --bucket <data-bucket> --request s3://<data-bucket>/builds/mirror-request.json

The request is ``{"assets": [{"key": "packages/models/<m>/fetched/model.safetensors", "url": ..., "sha256": ...}]}``.
For each asset:
  * already mirrored: the object's ``sha256`` metadata is the pinned hash  -> nothing to do;
  * in the bucket without that metadata (uploaded before mirroring existed): hashed in place, in-region; if it
    matches, the metadata is added (a self-copy) -> no download;
  * otherwise downloaded from the URL to local disk, checked against the pinned SHA-256, uploaded with it.
A mismatch fails the job and nothing is written for that asset. Prints a JSON summary as its last line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.exceptions import ClientError

COPY_MAX = 5 * 2**30            # CopyObject's single-request limit (bigger objects are re-downloaded instead)


def log(msg: str) -> None:
    print(f"[mirror {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def head(s3, bucket: str, key: str) -> dict | None:
    try:
        return s3.head_object(Bucket=bucket, Key=key)
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return None
        raise


def sha256_of_object(s3, bucket: str, key: str) -> str:
    h = hashlib.sha256()
    body = s3.get_object(Bucket=bucket, Key=key)["Body"]
    for block in iter(lambda: body.read(8 << 20), b""):
        h.update(block)
    return h.hexdigest()


def download(url: str, path: str, want: str) -> int:
    h, n, last = hashlib.sha256(), 0, time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "robots-sim-mirror"})
    with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:  # noqa: S310 - pinned URL + hash
        for block in iter(lambda: r.read(8 << 20), b""):
            f.write(block)
            h.update(block)
            n += len(block)
            if time.time() - last > 30:
                log(f"  {n / 1e9:.2f} GB")
                last = time.time()
    if h.hexdigest() != want:
        raise ValueError(f"{url}: sha256 {h.hexdigest()} does not match the pinned {want}")
    return n


def mirror(s3, bucket: str, a: dict) -> str:
    key, want = a["key"], a["sha256"]
    h = head(s3, bucket, key)
    if h is not None and (h.get("Metadata") or {}).get("sha256") == want:
        return "present"
    if h is not None and h["ContentLength"] <= COPY_MAX:
        log(f"{key}: in the bucket without a recorded hash; hashing it in place")
        if sha256_of_object(s3, bucket, key) == want:
            s3.copy_object(Bucket=bucket, Key=key, CopySource={"Bucket": bucket, "Key": key},
                           Metadata={"sha256": want, "source": a["url"][:1000]}, MetadataDirective="REPLACE",
                           ContentType=h.get("ContentType") or "application/octet-stream")
            return "verified"
        log(f"{key}: content differs from the pinned file; replacing it")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "asset")
        log(f"{key}: downloading {a['url']}")
        n = download(a["url"], path, want)
        s3.upload_file(path, bucket, key, ExtraArgs={"Metadata": {"sha256": want, "source": a["url"][:1000]},
                                                    "ContentType": "application/octet-stream"},
                       Config=TransferConfig(multipart_chunksize=64 << 20, max_concurrency=8))
        log(f"{key}: mirrored ({n / 1e9:.2f} GB)")
    return "mirrored"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--request", required=True, help="s3://bucket/key or a local path of the request JSON")
    a = ap.parse_args()
    s3 = boto3.client("s3")
    if a.request.startswith("s3://"):
        b, _, k = a.request[5:].partition("/")
        req = json.loads(s3.get_object(Bucket=b, Key=k)["Body"].read())
    else:
        with open(a.request) as f:
            req = json.load(f)
    result, failed = {}, []
    for asset in req["assets"]:
        if not asset.get("key", "").startswith("packages/"):
            failed.append(f"{asset.get('key')}: only package keys are mirrored")
            continue
        try:
            result[asset["key"]] = mirror(s3, a.bucket, asset)
        except Exception as e:  # noqa: BLE001 - report every asset, fail at the end
            failed.append(f"{asset['key']}: {e}")
            log(f"FAILED {asset['key']}: {e!r}")
    counts = {s: sum(1 for v in result.values() if v == s) for s in ("present", "verified", "mirrored")}
    print(json.dumps({"ok": not failed, **counts, "failed": failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
