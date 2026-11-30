"""Init container: fetch the packages from S3 into the task's shared packages volume and prepare the trace volume.

Runs first in every simulation task (the sim, robot-side bridge and runner containers depend on it completing
successfully), so robot, scene and task data are never baked into an image. The control stack is not among them:
it fetches its own packages, model included (robots_sim_contracts.fetch), so it shares no volume with the
simulation side (design §3.8).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import boto3

from robots_sim_contracts.fetch import fetch_run_packages, sync_prefix

# what the simulator, the robot-side bridge and the runner read (no model: only the control stack loads it)
SIM_KINDS = ("robots", "scenes", "tasks", "controllers")


def main() -> int:
    bucket = os.environ["DATA_BUCKET"]
    packages = Path(os.environ.get("PACKAGES_DIR", "/packages"))
    prefix = os.environ.get("PACKAGES_PREFIX", "packages").rstrip("/")
    s3 = boto3.client("s3")
    env = dict(os.environ)
    if all(env.get(v) for v in ("ROBOT", "SCENE", "TASK", "CONTROLLER")):
        # a run needs its own packages only; the rest of the catalog stays in S3
        # a model the robot's own firmware runs (a locomotion policy, FIRMWARE_MODEL=1) is the simulator's; a model of a
        # control stack (a VLA's ~1 GB checkpoint) is not
        kinds = (*SIM_KINDS, "models") if env.get("FIRMWARE_MODEL") == "1" else SIM_KINDS
        n = sum(fetch_run_packages(s3, bucket, packages, env, kinds, prefix).values())
    else:
        n = sync_prefix(s3, bucket, prefix, packages)
    # the trace volume is root-owned; the sim (uid 1234) writes into it
    d = os.environ.get("TRACE_DIR", "/trace")
    Path(d).mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o777)
    for p in [packages, *packages.rglob("*")]:
        os.chmod(p, 0o755 if p.is_dir() else 0o644)
    print(f"[init] fetched {n} package files from s3://{bucket}/ into {packages}", flush=True)
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
