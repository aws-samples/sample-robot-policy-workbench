"""A run's component: fetch the bundle the API validated, import its entrypoint, build the policy.

``COMPONENT_BUNDLE`` is the bundle hash, ``COMPONENT_ENTRY`` ``module:function``, ``COMPONENT_PARAMS`` a JSON object of
the run's values over the component's defaults. The bundle is the folder's files from
``s3://$DATA_BUCKET/sources/<hash>/``; it is checked against its hash before anything in it is imported.
"""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from robots_sim_contracts.component import (MANIFEST, ComponentError, bundle_files, bundle_hash, check_loaded,
                                            source_prefix)


def fetch(bundle: str, dest: Path, s3=None, bucket: str | None = None) -> Path:
    prefix = source_prefix(bundle)
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")
    bucket = bucket or os.environ["DATA_BUCKET"]
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents", []):
            rel = o["Key"][len(prefix):]
            if not rel or rel.startswith("_"):                   # _provenance.json is for people, not for the run
                continue
            target = (dest / rel).resolve()
            if dest.resolve() not in target.parents:
                raise ComponentError(f"bundle file {rel!r} escapes the component folder")
            target.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, o["Key"], str(target))
    got = bundle_hash(dest, bundle_files(dest))
    if not got.startswith(bundle) and not bundle.startswith(got):
        raise ComponentError(f"bundle {bundle} does not match its files ({got})")
    return dest


def deps_key(req_text: str) -> str:
    """The cache key of a requirements file: its pinned lines, this Python and this CPU (wheels differ per both)."""
    lines = sorted(x.strip() for x in req_text.splitlines() if x.strip() and not x.strip().startswith("#"))
    tag = f"{sys.version_info.major}.{sys.version_info.minor}-{platform.machine()}"
    return hashlib.sha256(("\n".join(lines) + "|" + tag).encode()).hexdigest()[:32]


def install_requirements(root: Path, s3=None, bucket: str | None = None, run=subprocess.run) -> Path | None:
    """The component's pinned ``requirements.txt`` installed into ``<root>/.deps`` (put first on ``sys.path``).

    Installed wheels are cached as one archive per requirements hash in ``s3://$DATA_BUCKET/cache/deps/``, so a repeated
    run, and every later commit that leaves the requirements alone, installs nothing."""
    req = root / "requirements.txt"
    if not req.exists() or not req.read_text().strip():
        return None
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")
    bucket = bucket or os.environ["DATA_BUCKET"]
    key, target = f"cache/deps/{deps_key(req.read_text())}.tar.gz", root / ".deps"
    target.mkdir(exist_ok=True)
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tar:
            tar.extractall(target, filter="data")          # no absolute paths, links out of the folder or devices
        print(f"[component] requirements from cache {key}", flush=True)
    except s3.exceptions.NoSuchKey:
        run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--target", str(target), "-r", str(req)], check=True)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            tar.add(target, arcname=".")
        s3.put_object(Bucket=bucket, Key=key, Body=buf.getvalue())
        print(f"[component] requirements installed and cached as {key}", flush=True)
    sys.path.insert(0, str(target))
    return target


def load_factory(root: Path, entry: str):
    """``module:function`` from the folder ``root``; a module of the same name imported from elsewhere is replaced."""
    module, _, func = entry.partition(":")
    if str(root) in sys.path:
        sys.path.remove(str(root))
    sys.path.insert(0, str(root))
    top = module.split(".")[0]
    for name in [m for m in sys.modules if m == top or m.startswith(top + ".")]:
        f = getattr(sys.modules[name], "__file__", None) or ""
        if not f or not Path(f).resolve().is_relative_to(Path(root).resolve()):
            del sys.modules[name]
    importlib.invalidate_caches()
    return getattr(importlib.import_module(module), func)


def make_policy(robot_info: dict[str, Any], instruction: str) -> Any:
    """The component's policy for this run's robot and instruction."""
    bundle, entry = os.environ["COMPONENT_BUNDLE"], os.environ["COMPONENT_ENTRY"]
    root = fetch(bundle, Path(tempfile.mkdtemp(prefix="component-")))
    import yaml

    check_loaded(yaml.safe_load((root / MANIFEST).read_text()), robot=robot_info["name"], entry=entry,
                 runtime=os.environ.get("COMPONENT_RUNTIME", "policy"))
    install_requirements(root)
    params = json.loads(os.environ.get("COMPONENT_PARAMS") or "{}")
    if os.environ.get("MODEL"):                 # a model a recipe component trained: its files, fetched with the packages
        params["model_dir"] = str(Path(os.environ.get("PACKAGES_DIR", "/packages")) / "models" / os.environ["MODEL"])
    return load_factory(root, entry)(robot=robot_info, params=params, instruction=instruction)
