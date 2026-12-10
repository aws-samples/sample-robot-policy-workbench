"""Component uploads through the API (design §5.13): a client with no AWS credentials pushes a component folder.

    POST /v1/components/uploads                  {bundle, files: [{path, size, sha256}], manifest, git}
         -> {bundle, exists: true} or {bundle, exists: false, uploads: [{path, url, headers}]}
    POST /v1/components/uploads/{bundle}/complete -> the bundle's listing entry

The API never reads the files. It recomputes the bundle hash from the declared SHA-256 of each file, checks the
manifest, and hands out presigned PUTs that S3 accepts only for content with the declared checksum. ``complete`` checks
the checksum S3 recorded for every file, then writes the provenance and, last, ``_manifest.json``, which marks a
complete bundle (``list_components`` and runs ignore a prefix without it).
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from . import isolation
from .router import ApiError, Router
from .runs import ArtifactStore

HEX64 = re.compile(r"^[0-9a-f]{64}$")
BUNDLE = re.compile(r"^[0-9a-f]{32}$")
PENDING = "_pending.json"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _files(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    from robots_sim_contracts import component as cmp

    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise ApiError(400, "'files' must list the component's files: [{path, size, sha256}]")
    out: dict[str, dict[str, Any]] = {}
    total = 0
    for f in files:
        if not isinstance(f, dict):
            raise ApiError(400, "each file is {path, size, sha256}")
        rel, size, sha = str(f.get("path") or ""), f.get("size"), str(f.get("sha256") or "")
        why = cmp.check_upload_path(rel)
        if why:
            raise ApiError(400, why)
        if not isinstance(size, int) or size < 0 or size > cmp.MAX_FILE_BYTES:
            raise ApiError(400, f"{rel}: size must be 0 to {cmp.MAX_FILE_BYTES} bytes")
        if not HEX64.match(sha):
            raise ApiError(400, f"{rel}: sha256 must be 64 lowercase hex digits")
        if rel in out:
            raise ApiError(400, f"{rel}: listed twice")
        out[rel] = {"size": size, "sha256": sha}
        total += size
    if len(out) > cmp.MAX_FILES or total > cmp.MAX_BYTES:
        raise ApiError(400, f"{len(out)} files, {total / 1e6:.1f} MB: a component is at most {cmp.MAX_FILES} files "
                            f"and {cmp.MAX_BYTES / 1e6:.0f} MB")
    if cmp.MANIFEST not in out:
        raise ApiError(400, f"a component has a {cmp.MANIFEST}")
    return out


def begin_upload(artifacts: ArtifactStore, payload: dict[str, Any], *, user: str) -> dict[str, Any]:
    from robots_sim_contracts import component as cmp

    payload = payload or {}
    bundle = str(payload.get("bundle") or "")
    if not BUNDLE.match(bundle):
        raise ApiError(400, "'bundle' must be the component's 32-digit hash")
    files = _files(payload)
    if cmp.digest_hash({k: v["sha256"] for k, v in files.items()}) != bundle:
        raise ApiError(400, "'bundle' does not match the files' hashes")
    manifest = payload.get("manifest")
    if not isinstance(manifest, dict):
        raise ApiError(400, "'manifest' must be the parsed component.yaml")
    problems = cmp.check_manifest(manifest)
    if problems:
        raise ApiError(400, f"{cmp.MANIFEST}: {'; '.join(problems)}")
    prefix = cmp.source_prefix(bundle)
    if artifacts.get_text(prefix + cmp.MANIFEST_JSON) is not None:
        _add_user(artifacts, prefix, user)
        return {"bundle": bundle, "exists": True}
    git = payload.get("git") if isinstance(payload.get("git"), dict) else {}
    artifacts.put_json(prefix + PENDING, {"files": files, "manifest": manifest, "git": git, "user": user,
                                          "startedAt": _now()})
    uploads = []
    for rel, f in sorted(files.items()):
        put = artifacts.presign_put(prefix + rel, f["sha256"]) or {"url": None, "headers": {}}
        uploads.append({"path": rel, **put})
    return {"bundle": bundle, "exists": False, "uploads": uploads}


def _add_user(artifacts: ArtifactStore, prefix: str, user: str) -> None:
    """An isolated client that pushed content already in the bundle store may use it too: it holds the same files."""
    if not isolation.is_isolated():
        return
    prov = json.loads(artifacts.get_text(prefix + "_provenance.json") or "{}")
    if prov.get("scope") == isolation.ISOLATED and user != prov.get("pushedBy") and user not in (prov.get("users") or []):
        artifacts.put_json(prefix + "_provenance.json", {**prov, "users": [*(prov.get("users") or []), user]})


def complete_upload(artifacts: ArtifactStore, bundle: str, *, user: str) -> dict[str, Any]:
    from robots_sim_contracts import component as cmp

    if not BUNDLE.match(bundle):
        raise ApiError(400, "not a bundle hash")
    prefix = cmp.source_prefix(bundle)
    if artifacts.get_text(prefix + cmp.MANIFEST_JSON) is not None:
        return {"bundle": bundle, "exists": True}
    pending = json.loads(artifacts.get_text(prefix + PENDING) or "null")
    if not isinstance(pending, dict):
        raise ApiError(404, f"no upload of bundle {bundle} was started")
    missing, wrong = [], []
    for rel, f in sorted(pending["files"].items()):
        got = artifacts.checksum(prefix + rel)
        if got is None:
            missing.append(rel)
        elif got != (f["sha256"], f["size"]):
            wrong.append(rel)
    if missing or wrong:
        raise ApiError(409, f"bundle {bundle} is incomplete: missing {missing[:10]}, checksum or size differs "
                            f"{wrong[:10]}")
    artifacts.put_json(prefix + "_provenance.json", {"git": pending.get("git") or {}, "pushedAt": _now(),
                                                     "pushedBy": user, **({"scope": isolation.ISOLATED}
                                                                          if isolation.is_isolated() else {})})
    artifacts.put_json(prefix + cmp.MANIFEST_JSON, pending["manifest"])     # last: it marks a complete bundle
    artifacts.delete_key(prefix + PENDING)
    return {"bundle": bundle, "exists": False, "name": pending["manifest"].get("name")}


def register_routes(router: Router, artifacts: ArtifactStore, prefix: str = "/v1") -> None:
    router.add("POST", f"{prefix}/components/uploads",
               lambda req: begin_upload(artifacts, req.body, user=req.user))
    router.add("POST", f"{prefix}/components/uploads/{{bundle}}/complete",
               lambda req: complete_upload(artifacts, req.path_params["bundle"], user=req.user))
