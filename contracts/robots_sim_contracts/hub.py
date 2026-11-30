"""Hugging Face Hub datasets: what the importer mirrors (design §5.8, "Imported datasets").

An **imported dataset** is a public LeRobot dataset on the Hugging Face Hub, mirrored into the data bucket at one
commit: the same ``datasets/<id>/dataset/`` tree as an export from runs, so the rest of the platform (download,
training) does not care where a dataset came from. The API resolves the request with this module before it starts
the job (a missing repository, a gated one, an unsupported format or one too large fails at once); the job uses it
again to list and verify every file.

Dependency-free (standard library only), like the rest of this package.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

HUB = "https://huggingface.co"
SUPPORTED_FORMATS = ("v2.1", "v3.0")          # v2.1 is converted to v3.0 on import (metadata only, no re-encoding)
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
REV_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./-]{0,127}$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
URL_RE = re.compile(r"^https?://(?:www\.)?huggingface\.co/datasets/([^/?#]+/[^/?#]+)(?:/(?:tree|blob|resolve)/([^?#]+?))?/?(?:[?#].*)?$")
# what a LeRobot dataset is made of; everything else in the repository (scripts, images of the card) is left out
DATASET_DIRS = ("meta/", "data/", "videos/", "images/")
CARD_FILES = ("README.md",)                   # kept for attribution: the dataset card names the licence and authors


class HubError(ValueError):
    """The request can't be mirrored: ``status`` is the HTTP status the API answers with."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def parse_repo(text: str, revision: str | None = None) -> tuple[str, str]:
    """``owner/name`` or a ``https://huggingface.co/datasets/owner/name[/tree/<rev>]`` URL -> (repo, revision)."""
    s = str(text or "").strip()
    m = URL_RE.match(s)
    if m:
        s, url_rev = m.group(1), m.group(2)
        revision = revision or (urllib.parse.unquote(url_rev).split("/")[0] if url_rev else None)
    if not REPO_RE.match(s) or ".." in s:
        raise HubError(f"{text!r} is not a Hugging Face dataset id (owner/name) or URL")
    rev = str(revision or "main").strip()
    if not REV_RE.match(rev) or ".." in rev:
        raise HubError(f"{revision!r} is not a valid branch, tag or commit")
    return s, rev


def file_url(repo: str, commit: str, path: str) -> str:
    return f"{HUB}/datasets/{repo}/resolve/{commit}/{urllib.parse.quote(path)}"


def tree_url(repo: str, commit: str) -> str:
    return f"{HUB}/datasets/{repo}/tree/{commit}"


class HubClient:
    """The few Hub API calls the importer needs. ``token`` is not used yet: gated and private datasets are refused."""

    def __init__(self, timeout_s: float = 20.0, opener: Any = None) -> None:
        self.timeout_s = timeout_s
        self._open = opener or urllib.request.urlopen

    def _get(self, url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "robots-sim-dataset-importer"})
        try:
            with self._open(req, timeout=self.timeout_s) as r:    # noqa: S310 - https://huggingface.co only
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise HubError("the Hugging Face Hub refused access: the dataset is private or gated "
                               "(gated datasets are not supported yet)", 400) from e
            if e.code == 404:
                raise HubError("not found on the Hugging Face Hub (check the dataset id and revision)", 404) from e
            raise HubError(f"Hugging Face Hub error {e.code} for {url}", 502) from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise HubError(f"could not reach the Hugging Face Hub: {e}", 502) from e

    def dataset_info(self, repo: str, revision: str) -> dict[str, Any]:
        """The repository at ``revision``: commit sha, gating, card data and every file (size, LFS sha256, blob id)."""
        url = f"{HUB}/api/datasets/{repo}/revision/{urllib.parse.quote(revision, safe='')}?blobs=true"
        info = json.loads(self._get(url))
        if info.get("private") or info.get("gated") not in (None, False, "false"):
            raise HubError(f"{repo} is private or gated on the Hugging Face Hub: only public datasets can be imported yet")
        if not SHA_RE.match(str(info.get("sha") or "")):
            raise HubError(f"{repo}@{revision}: the Hub returned no commit", 502)
        return info

    def read_file(self, repo: str, commit: str, path: str) -> bytes:
        return self._get(file_url(repo, commit, path))

    def model_info(self, repo: str, revision: str) -> dict[str, Any]:
        """A model repository at ``revision`` (robots_sim_contracts.hub_model)."""
        from .hub_model import check_info, model_info_url

        info = json.loads(self._get(model_info_url(repo, revision)))
        check_info(repo, revision, info)
        return info

    def read_model_file(self, repo: str, commit: str, path: str) -> bytes:
        from .hub_model import file_url as model_file_url

        return self._get(model_file_url(repo, commit, path))


def dataset_files(info: dict[str, Any]) -> list[dict[str, Any]]:
    """The files a LeRobot dataset consists of (plus its card), each ``{path, size, sha256 | blob}``."""
    out = []
    for s in info.get("siblings") or []:
        path = str(s.get("rfilename") or "")
        if not path or ".." in path.split("/") or path.startswith("/"):
            continue
        if not (path.startswith(DATASET_DIRS) or path in CARD_FILES):
            continue
        lfs = s.get("lfs") or {}
        out.append({"path": path, "size": int(lfs.get("size") or s.get("size") or 0),
                    "sha256": lfs.get("sha256"), "blob": None if lfs else s.get("blobId")})
    return sorted(out, key=lambda f: f["path"])


def licence_of(info: dict[str, Any]) -> str | None:
    card = info.get("cardData") or {}
    lic = card.get("license")
    if isinstance(lic, list):
        lic = ", ".join(str(x) for x in lic)
    if lic:
        return str(lic)
    tag = next((t for t in info.get("tags") or [] if str(t).startswith("license:")), None)
    return tag.split(":", 1)[1] if tag else None


def camera_keys(features: dict[str, Any]) -> list[str]:
    return sorted(k for k, v in features.items() if isinstance(v, dict) and v.get("dtype") in ("video", "image"))


def robot_fit(features: dict[str, Any], robot_spec: dict[str, Any] | None) -> list[str]:
    """Why a dataset's features do not match what a robot exports (``catalog.dataset_summary``); [] = it matches.

    A match means a policy trained on the dataset gets, from this robot in simulation, the same inputs (state and
    camera keys) and produces the same action layout: the condition for evaluating it here."""
    if not robot_spec:
        return ["the robot exports no dataset layout"]
    why = []
    for key, names in (("observation.state", robot_spec["state"]), ("action", robot_spec["action"])):
        f = features.get(key)
        if not isinstance(f, dict):
            why.append(f"no {key}")
            continue
        got = list(f.get("names") or [])
        if isinstance(f.get("names"), dict):                       # older layouts: {"motors": [...]}
            got = [n for v in f["names"].values() for n in v]
        if got and got != list(names):
            why.append(f"{key} is {got}, the robot's is {list(names)}")
        elif not got and (f.get("shape") or [None])[0] != len(names):
            why.append(f"{key} has {f.get('shape')} values, the robot has {len(names)}")
    missing = [c for c in robot_spec["cameras"] if c not in features]
    if missing:
        have = camera_keys(features)
        why.append(f"cameras {have}, the robot's are {list(robot_spec['cameras'])}")
    return why
