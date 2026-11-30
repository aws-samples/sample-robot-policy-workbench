"""Component sources: a local folder, or a folder of a git repository at a ref, pushed as a bundle.

    ./my_policy                                  a folder (provenance: the repository and commit it is in, if any)
    git+https://host/org/repo.git#path=dir@ref   a folder of a repository at a branch, tag or commit

``push`` validates the folder, uploads it through the API (``POST /v1/components/uploads``: presigned PUTs that S3
accepts only for the declared checksums) unless that bundle exists, and returns what a run names: ``{"bundle", "git"}``.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from robots_sim_contracts import component as cmp

GIT_SPEC = re.compile(r"^git\+(?P<url>[^#@]+)(?:#path=(?P<path>[^@]*))?(?:@(?P<ref>.+))?$")


def is_source(spec: str) -> bool:
    return spec.startswith("git+") or Path(spec).is_dir() and (Path(spec) / cmp.MANIFEST).exists()


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def provenance(folder: Path) -> dict[str, Any]:
    """The repository, commit and path a local folder is in (``dirty`` when it differs from the commit)."""
    try:
        top = Path(_git("rev-parse", "--show-toplevel", cwd=folder))
        dirty = bool(_git("status", "--porcelain", "--", ".", cwd=folder))
        try:
            url = _git("remote", "get-url", "origin", cwd=folder)
        except subprocess.CalledProcessError:
            url = ""
        return {"url": url, "commit": _git("rev-parse", "HEAD", cwd=folder),
                "path": str(folder.resolve().relative_to(top.resolve())), "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {}


def checkout(spec: str, into: Path) -> tuple[Path, dict[str, Any]]:
    """Clone a ``git+`` spec at its ref into ``into``; returns the component folder and its provenance."""
    m = GIT_SPEC.match(spec)
    if not m:
        raise cmp.ComponentError(f"{spec!r}: expected git+<url>#path=<dir>@<ref>")
    url, path, ref = m["url"], (m["path"] or "").strip("/"), m["ref"]
    if ".." in Path(path).parts:
        raise cmp.ComponentError("path must stay inside the repository")
    _git("clone", "--quiet", url, str(into))
    if ref:
        _git("checkout", "--quiet", ref, cwd=into)
    commit = _git("rev-parse", "HEAD", cwd=into)
    return into / path, {"url": url, "commit": commit, "path": path, "dirty": False}


def push(spec: str, uploader: Any) -> dict[str, Any]:
    """``uploader`` has ``begin(body) -> dict``, ``put(url, headers, data)`` and ``complete(bundle) -> dict`` (the
    API's upload routes; ``Client`` provides them)."""
    if spec.startswith("git+"):
        with tempfile.TemporaryDirectory(prefix="rs-src-") as tmp:
            folder, git = checkout(spec, Path(tmp) / "repo")
            return _push_folder(folder, git, uploader)
    folder = Path(spec)
    return _push_folder(folder, provenance(folder), uploader)


def _push_folder(folder: Path, git: dict[str, Any], uploader: Any) -> dict[str, Any]:
    doc = cmp.validate(folder)
    files = cmp.bundle_files(folder)
    digests = {str(rel): hashlib.sha256((folder / rel).read_bytes()).hexdigest() for rel in files}
    bundle = cmp.digest_hash(digests)
    r = uploader.begin({"bundle": bundle, "manifest": doc, "git": git,
                        "files": [{"path": rel, "size": (folder / rel).stat().st_size, "sha256": d}
                                  for rel, d in digests.items()]})
    if not r.get("exists"):
        for u in r.get("uploads") or []:
            uploader.put(u["url"], u.get("headers") or {}, (folder / u["path"]).read_bytes())
        uploader.complete(bundle)
    return {"bundle": bundle, "name": doc["name"], "git": git, "uploaded": not r.get("exists"),
            "runtime": doc.get("runtime", "policy")}
