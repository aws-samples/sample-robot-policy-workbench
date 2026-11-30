"""Fetch a run's packages from S3 into a local directory.

Used by the simulation task's init container (robot, scene, task and control-stack packages for the simulator,
the robot-side bridge and the runner) and by the control stack itself (robot, scene, control stack and model): the
control stack needs no shared volume, so it runs the same way next to a simulator, a remote robot or on an edge
device (design §3.8).

    python -m robots_sim_contracts.fetch      DATA_BUCKET, PACKAGES_DIR, [PACKAGES_PREFIX], ROBOT, SCENE, CONTROLLER,
                                              [TASK], [MODEL, MODEL_PREFIX], [FETCH_KINDS=robots,scenes,controllers,models]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# package kind -> the run's environment variable naming the package
RUN_PACKAGES = {"robots": "ROBOT", "scenes": "SCENE", "tasks": "TASK", "controllers": "CONTROLLER", "models": "MODEL"}
CONTROL_KINDS = ("robots", "scenes", "controllers", "models")


def sync_prefix(s3: Any, bucket: str, prefix: str, dest: Path, only: tuple[str, ...] = ()) -> int:
    """Copy every object under ``prefix/`` to ``dest`` (keys relative to the prefix; ``only``: just these relative
    keys); the number of files."""
    prefix = prefix.rstrip("/")
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix + "/"):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix) + 1:]
            if not rel or rel.endswith("/") or (only and rel not in only):
                continue
            out = (dest / rel).resolve()
            if not out.is_relative_to(dest.resolve()):     # a key with '..' must never write outside dest
                raise ValueError(f"refusing to write {obj['Key']!r} outside {dest}")
            out.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, obj["Key"], str(out))
            n += 1
    return n


def fetch_run_packages(s3: Any, bucket: str, dest: Path, env: dict[str, str], kinds: tuple[str, ...] | list[str],
                       prefix: str = "packages") -> dict[str, int]:
    """The run's own package of each kind (a robot package can carry hundreds of MB of copied library assets, a
    model's checkpoint ~1 GB): files fetched per package. A trained model (design §5.10) is fetched from where its
    training job published it (``MODEL_PREFIX``)."""
    prefix = prefix.rstrip("/")
    out: dict[str, int] = {}
    for kind in kinds:
        name = env.get(RUN_PACKAGES[kind])
        if not name:
            continue
        src = (env.get("MODEL_PREFIX") if kind == "models" else None) or f"{prefix}/{kind}/{name}"
        # a model behind the run's policy server (design §5.9): the server holds the weights, the stack needs model.yaml
        only = ("model.yaml",) if kind == "models" and env.get("POLICY_SERVER_URL") else ()
        out[f"{kind}/{name}"] = sync_prefix(s3, bucket, src, dest / kind / name, only)
    return out


def main() -> int:
    import boto3

    env = dict(os.environ)
    dest = Path(env.get("PACKAGES_DIR", "/packages"))
    kinds = [k.strip() for k in env.get("FETCH_KINDS", ",".join(CONTROL_KINDS)).split(",") if k.strip()]
    unknown = sorted(set(kinds) - set(RUN_PACKAGES))
    if unknown:
        raise SystemExit(f"fetch: unknown package kinds {unknown}")
    got = fetch_run_packages(boto3.client("s3"), env["DATA_BUCKET"], dest, env, kinds, env.get("PACKAGES_PREFIX", "packages"))
    print(f"[fetch] {', '.join(f'{k}: {n} files' for k, n in got.items()) or 'nothing to fetch'} into {dest}", flush=True)
    missing = [k for k, n in got.items() if not n]
    if missing:
        print(f"[fetch] no files for {missing} under s3://{env['DATA_BUCKET']}/", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
