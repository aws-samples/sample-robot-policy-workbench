#!/usr/bin/env python3
"""Publish the robot / scene / task / controller packages to S3 and write the catalog the API serves.

    publish_packages.py --bucket <data-bucket> [--prefix packages] [--packages ./packages] [--dry-run] [--skip-validation]

First downloads the external assets packages declare in assets.yaml (pinned URL + SHA-256, into each package's
git-ignored fetched/ folder; cached in ~/.cache/robots-sim/assets), so they are uploaded with the package. Assets
marked ``local: false`` (model weights) are not downloaded here: the CodeBuild project ``robots-sim-mirror`` copies
any the bucket lacks from their pinned URLs, inside the AWS account (infrastructure/scripts/mirror_assets.py);
publishing waits for it and fails if one is still missing or does not match its SHA-256.
Uploads every package file under s3://bucket/<prefix>/<kind>/<name>/..., renders a PNG preview of each scene's
occupancy map with its named locations, and writes <prefix>/catalog.json (full manifests + robot -> control stacks).
Images sync packages from the same prefix at start, so publishing a package never rebuilds an image. The packages
are validated first (scripts/validate_packages.py); errors stop the publish. Each scene and robot whose USD stage
is in the package also gets a 3D preview: <kind>/<name>/preview.glb (needs usd-core, see
infrastructure/cdk/requirements.txt; robots_sim_contracts/usd_preview.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "contracts"))

from robots_sim_contracts.assets import asset_key, library_assets, library_file, remote_assets  # noqa: E402
from robots_sim_contracts.packages import KINDS  # noqa: E402
from robots_sim_contracts.packages import full_catalog  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_assets import fetch_all  # noqa: E402
from robots_sim_contracts.raster import map_preview  # noqa: E402
from robots_sim_contracts.validate import format_report, validate_all  # noqa: E402

SKIP = {"__pycache__", ".DS_Store"}
PREVIEW_CACHE = Path.home() / ".cache" / "robots-sim" / "previews"


def model_source(kind: str, pkg_dir: Path, doc: dict) -> tuple[Path | None, str | None]:
    """The USD stage a package's 3D preview is made from, or why there is none. Package files only."""
    if kind == "scenes":
        stage = pkg_dir / doc["stage"]
        return (stage, None) if stage.exists() else (None, f"stage {doc['stage']} is not in the package")
    usd = (doc.get("sim") or {}).get("usd")
    local = pkg_dir / str(usd) if usd else None
    if local is not None and "://" not in str(usd) and local.exists():
        return local, None
    # a robot whose USD comes from the Isaac Sim asset library at run time: its packaged copy (assets.yaml library
    # asset): the one matching sim.usd, else (a legged robot, whose USD comes with its policy spec) the first one
    libs = library_assets(pkg_dir)
    match = [a for a in libs if usd and a["library"] == str(usd)] or ([] if usd else libs)
    for a in match:
        if library_file(pkg_dir, a).exists():
            return library_file(pkg_dir, a), None
    where = f"sim.usd ({usd}) is loaded from the Isaac Sim asset library" if usd else \
        "the robot's model comes with its Isaac Sim locomotion policy (asset library)"
    return None, (f"no 3D preview: {where} at run time and is not in the package; add it to assets.yaml as a "
                  "library asset (docs/extending.md#external-assets-assetsyaml)")


def make_preview(pkg_dir: Path, stage: Path) -> bytes | None:
    """GLB preview of a package stage (contracts/robots_sim_contracts/usd_preview.py), cached by the package's
    file hashes. None (with a message) if usd-core is not installed in this interpreter."""
    try:
        from robots_sim_contracts import usd_preview
        import pxr  # noqa: F401
    except ImportError:
        print(f"  3D preview of {pkg_dir.name} skipped: usd-core is not installed (pip install -r "
              "infrastructure/cdk/requirements.txt)", file=sys.stderr)
        return None
    h = hashlib.sha256(str(stage.relative_to(pkg_dir)).encode())
    for f in sorted(pkg_dir.rglob("*")):
        if f.is_file() and not (set(f.parts) & SKIP):
            h.update(f.relative_to(pkg_dir).as_posix().encode() + f.stat().st_size.to_bytes(8, "little"))
            h.update(hashlib.sha256(f.read_bytes()).digest())
    cached = PREVIEW_CACHE / f"{h.hexdigest()[:24]}.glb"
    if cached.exists():
        return cached.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "preview.glb"
        rep = usd_preview.convert(stage, out)
        print(f"  3D preview {pkg_dir.parent.name}/{pkg_dir.name}: {rep['prims']} prims, {rep['triangles']} triangles "
              f"(from {rep['triangles_in']}), {rep['bytes'] / 1e6:.1f} MB")
        PREVIEW_CACHE.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(out.read_bytes())
    return cached.read_bytes()


MIRROR_PROJECT = "robots-sim-mirror"


def remote_plan(pkg: Path, prefix: str) -> list[dict]:
    """Every local: false asset of every package, with its key in the bucket."""
    out = []
    for kind in KINDS:
        for d in sorted((pkg / kind).glob("*/assets.yaml")):
            for a in remote_assets(d.parent):
                out.append({"key": f"{prefix}/{kind}/{d.parent.name}/{asset_key(a)}", "url": a["url"],
                            "sha256": a["sha256"], "kind": kind, "package": d.parent.name, "size": a.get("size")})
    return out


def mirrored(s3, bucket: str, plan: list[dict]) -> tuple[dict[str, int], list[dict]]:
    """(key -> size of the assets already mirrored and verified, the assets still to mirror)."""
    from botocore.exceptions import ClientError

    ok, todo = {}, []
    for a in plan:
        try:
            h = s3.head_object(Bucket=bucket, Key=a["key"])
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") not in ("404", "NoSuchKey", "NotFound"):
                raise
            h = None
        if h is not None and (h.get("Metadata") or {}).get("sha256") == a["sha256"]:
            ok[a["key"]] = h["ContentLength"]
        else:
            todo.append(a)
    return ok, todo


def run_mirror(session, bucket: str, todo: list[dict]) -> None:
    """Have the in-account CodeBuild project mirror ``todo`` into the bucket; wait for it."""
    s3, cb = session.client("s3"), session.client("codebuild")
    s3.put_object(Bucket=bucket, Key="builds/mirror_assets.py", ContentType="text/x-python",
                  Body=(ROOT / "infrastructure" / "scripts" / "mirror_assets.py").read_bytes())
    s3.put_object(Bucket=bucket, Key="builds/mirror-request.json", ContentType="application/json",
                  Body=json.dumps({"assets": [{k: a[k] for k in ("key", "url", "sha256")} for a in todo]}).encode())
    total = sum(a.get("size") or 0 for a in todo)
    build = cb.start_build(projectName=MIRROR_PROJECT)["build"]["id"]
    print(f"mirroring {len(todo)} asset(s) ({total / 1e9:.2f} GB) in the AWS account: CodeBuild {build}", flush=True)
    last = None
    while True:
        b = cb.batch_get_builds(ids=[build])["builds"][0]
        if b["currentPhase"] != last:
            print(f"  {time.strftime('%H:%M:%S')} {b['currentPhase']}", flush=True)
            last = b["currentPhase"]
        if b["buildStatus"] != "IN_PROGRESS":
            break
        time.sleep(15)
    if b["buildStatus"] != "SUCCEEDED":
        logs = (b.get("logs") or {}).get("deepLink", "")
        raise SystemExit(f"asset mirror {b['buildStatus']}: see {logs or 'the robots-sim-mirror CodeBuild logs'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", default="packages")
    ap.add_argument("--packages", default=str(ROOT / "packages"))
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION", "eu-west-2"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-validation", action="store_true", help="publish even if scripts/validate_packages.py fails")
    ap.add_argument("--profile", help="AWS profile (default: the environment's)")
    a = ap.parse_args()
    pkg = Path(a.packages)
    fetch_all(pkg)
    rep = validate_all(pkg, controllers_src=ROOT / "images" / "control" / "robots_sim_control" / "controllers")
    if not rep.ok or rep.findings:
        print(format_report(rep))
    if not rep.ok and not a.skip_validation:
        print("not publishing: fix the errors above (or pass --skip-validation)", file=sys.stderr)
        return 1
    cat = full_catalog(pkg)
    plan = remote_plan(pkg, a.prefix)
    remote_keys = {x["key"] for x in plan}
    # (key, bytes or a file to stream, content type): package files are read one at a time when uploaded, so
    # model checkpoints (~1 GB each) never sit in memory together
    uploads: list[tuple[str, bytes | Path, str]] = []
    for f in sorted(pkg.rglob("*")):
        if f.is_file() and not (set(f.parts) & SKIP) and f"{a.prefix}/{f.relative_to(pkg).as_posix()}" not in remote_keys:
            ctype = {".json": "application/json", ".yaml": "text/yaml", ".usda": "text/plain", ".png": "image/png"}.get(f.suffix,
                                                                                                                       "application/octet-stream")
            uploads.append((f"{a.prefix}/{f.relative_to(pkg).as_posix()}", f, ctype))
    for s in cat["scenes"]:
        if s["doc"].get("kind") == "manipulation":
            continue                                    # no occupancy map to preview
        key = f"{a.prefix}/scenes/{s['name']}/preview.png"
        uploads.append((key, map_preview(pkg / "scenes" / s["name"], s["doc"]), "image/png"))
        s["preview_key"] = key
    for kind in ("robots", "scenes"):                   # 3D previews (GLB) from the packages' own USD
        for item in cat[kind]:
            pkg_dir = pkg / kind / item["name"]
            stage, note = model_source(kind, pkg_dir, item["doc"])
            glb = make_preview(pkg_dir, stage) if stage else None
            if glb:
                key = f"{a.prefix}/{kind}/{item['name']}/preview.glb"
                uploads.append((key, glb, "model/gltf-binary"))
                item.update(model_key=key, model_bytes=len(glb))
            else:
                item["model_note"] = note or "no 3D preview was generated (usd-core missing at publish time)"
    cat["publishedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cat["prefix"] = a.prefix
    if a.dry_run:
        for x in plan:
            print(f"{x.get('size') or 0:>11} {x['key']}  (mirrored in AWS from {x['url'].split('/resolve/')[0]})")
        uploads.append((f"{a.prefix}/catalog.json", json.dumps(cat, indent=1).encode(), "application/json"))
        for k, b, _ in uploads:
            print(f"{(b.stat().st_size if isinstance(b, Path) else len(b)):>11} {k}")
        out = Path("/tmp/robots-sim-preview")
        out.mkdir(exist_ok=True)
        for k, b, t in uploads:
            if t == "image/png" and not isinstance(b, Path):
                (out / k.replace("/", "_")).write_bytes(b)
        return 0
    import boto3

    session = boto3.Session(profile_name=a.profile, region_name=a.region)
    s3 = session.client("s3")
    # large assets first, in the account: the catalog must never list a model whose weights are not there
    ok, todo = mirrored(s3, a.bucket, plan)
    if todo:
        run_mirror(session, a.bucket, todo)
        ok, todo = mirrored(s3, a.bucket, plan)
        if todo:
            raise SystemExit(f"not publishing: {len(todo)} asset(s) still missing after the mirror: "
                             + ", ".join(x["key"] for x in todo[:5]))
    print(f"{len(ok)} mirrored asset(s) verified in s3://{a.bucket}/ ({sum(ok.values()) / 1e9:.2f} GB, never downloaded here)")
    for item in cat.get("models") or []:            # checkpoint size = local small files + mirrored weights
        item["size_bytes"] = (item.get("size_bytes") or 0) + sum(
            n for k, n in ok.items() if k.startswith(f"{a.prefix}/models/{item['name']}/"))
    uploads.append((f"{a.prefix}/catalog.json", json.dumps(cat, indent=1).encode(), "application/json"))
    # skip objects already there with the same content (single-part uploads to an SSE-S3 bucket: ETag = MD5), so
    # large fetched assets are uploaded once
    existing = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=a.bucket, Prefix=f"{a.prefix}/"):
        existing.update({o["Key"]: o["ETag"].strip('"') for o in page.get("Contents", [])})
    from boto3.s3.transfer import TransferConfig

    # single-part up to 4.5 GB (S3 allows 5 GB), so a file's ETag stays its MD5 and unchanged checkpoints are skipped
    single = TransferConfig(multipart_threshold=int(4.5 * 2**30), max_concurrency=4)
    sent, sent_bytes = 0, 0
    for k, b, t in uploads:
        if isinstance(b, Path):
            h = hashlib.md5()  # noqa: S324 - comparing with S3's ETag, not security
            with open(b, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 22), b""):
                    h.update(block)
            md5, size = h.hexdigest(), b.stat().st_size
        else:
            md5, size = hashlib.md5(b).hexdigest(), len(b)  # noqa: S324
        if existing.get(k) == md5 and not k.endswith("catalog.json"):
            continue
        if isinstance(b, Path):
            if size > 100 * 2**20:
                print(f"uploading {k} ({size / 1e9:.2f} GB)", flush=True)
            s3.upload_file(str(b), a.bucket, k, ExtraArgs={"ContentType": t}, Config=single)
        else:
            s3.put_object(Bucket=a.bucket, Key=k, Body=b, ContentType=t)
        sent, sent_bytes = sent + 1, sent_bytes + size
    print(f"uploaded {sent} new or changed objects of {len(uploads)} ({sent_bytes / 1e9:.2f} GB)")
    print(f"published {len(uploads)} objects to s3://{a.bucket}/{a.prefix}/ "
          f"({len(cat['robots'])} robots, {len(cat['scenes'])} scenes, {len(cat['tasks'])} tasks, {len(cat['controllers'])} control stacks, "
          f"{len(cat.get('models') or [])} models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
