"""LeRobot checkpoints on the Hugging Face Hub as model packages (``POST /v1/models``, ``scripts/add_hf_model.py``).

An **imported model** is a public LeRobot policy checkpoint mirrored into the data bucket at one commit, under
``models/hub/<name>/``: ``model.yaml`` plus ``fetched/<file>`` for every file LeRobot loads (config, weights,
pre/post-processors and their statistics). That is the layout of a model package, so a run fetches it like a trained
model (``MODEL_PREFIX``). Every file is checked as it is mirrored: large files against the Hub's LFS SHA-256, small
ones against their git blob id.

Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
from typing import Any

from .hub import HUB, REPO_RE, REV_RE, SHA_RE, HubError

LOADED = (".json", ".safetensors")                    # what LeRobot's from_pretrained + processors read
SKIP = {"train_config.json"}                           # training-only
PREFIX = "models/hub"
MODEL_ITEM = "MODEL"
MODEL_KEY_PREFIX = "model#"
MAX_BYTES = 20 * 2**30
URL_RE = re.compile(r"^https?://(?:www\.)?huggingface\.co/([^/?#]+/[^/?#]+)(?:/(?:tree|blob|resolve)/([^?#]+?))?/?(?:[?#].*)?$")


def parse_model_repo(text: str, revision: str | None = None) -> tuple[str, str]:
    """``owner/name`` or a ``https://huggingface.co/owner/name[/tree/<rev>]`` URL -> (repo, revision)."""
    s = str(text or "").strip()
    m = URL_RE.match(s)
    if m and not m.group(1).startswith(("datasets/", "spaces/")):
        s, url_rev = m.group(1), m.group(2)
        revision = revision or (urllib.parse.unquote(url_rev).split("/")[0] if url_rev else None)
    if not REPO_RE.match(s) or ".." in s:
        raise HubError(f"{text!r} is not a Hugging Face model id (owner/name) or URL")
    rev = str(revision or "main").strip()
    if not REV_RE.match(rev) or ".." in rev:
        raise HubError(f"{revision!r} is not a valid branch, tag or commit")
    return s, rev


def model_info_url(repo: str, revision: str) -> str:
    return f"{HUB}/api/models/{repo}/revision/{urllib.parse.quote(revision, safe='')}?blobs=true"


def file_url(repo: str, commit: str, path: str) -> str:
    return f"{HUB}/{repo}/resolve/{commit}/{urllib.parse.quote(path)}"


def check_info(repo: str, revision: str, info: dict[str, Any]) -> None:
    if info.get("private") or info.get("gated") not in (None, False, "false"):
        raise HubError(f"{repo} is private or gated on the Hugging Face Hub: only public models can be imported")
    if not SHA_RE.match(str(info.get("sha") or "")):
        raise HubError(f"{repo}@{revision}: the Hub returned no commit", 502)


def model_files(repo: str, info: dict[str, Any]) -> list[dict[str, Any]]:
    """The top-level files LeRobot loads: ``{name, url, size, sha256 | blob}`` (LFS files carry a SHA-256)."""
    out = []
    for s in sorted(info.get("siblings") or [], key=lambda x: x["rfilename"]):
        f = s["rfilename"]
        if "/" in f or not f.endswith(LOADED) or f in SKIP:
            continue
        lfs = s.get("lfs") or {}
        out.append({"name": f, "url": file_url(repo, info["sha"], f), "size": int(lfs.get("size") or s.get("size") or 0),
                    **({"sha256": lfs["sha256"]} if lfs.get("sha256") else {"blob": s.get("blobId")})})
    return out


def git_blob_id(data: bytes) -> str:
    """The id git gives a file's content (what the Hub lists as ``blobId`` for a file not in LFS)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def verify(f: dict[str, Any], data_sha256: str, data_blob: str | None) -> None:
    if f.get("sha256") and f["sha256"] != data_sha256:
        raise ValueError(f"{f['name']}: sha256 {data_sha256} is not the Hub's {f['sha256']}")
    if not f.get("sha256") and f.get("blob") and data_blob is not None and f["blob"] != data_blob:
        raise ValueError(f"{f['name']}: git blob {data_blob} is not the Hub's {f['blob']}")


def licence_of(info: dict[str, Any]) -> str | None:
    card = info.get("cardData") or {}
    lic = card.get("license")
    return lic if isinstance(lic, str) else None


def model_doc(*, repo: str, commit: str, info: dict[str, Any], config: dict[str, Any], name: str, robots: list[str],
              tasks: list[str] | None = None, branch: str | None = None, display_name: str | None = None) -> dict[str, Any]:
    """``model.yaml`` of the checkpoint: policy type, interface and inference settings from its config.json; source,
    licence and training data from the Hub."""
    card = info.get("cardData") or {}
    feats = config.get("input_features") or {}
    cams = {k.rsplit(".", 1)[-1]: k for k, v in feats.items() if v.get("type") == "VISUAL"}
    state = feats.get("observation.state") or {}
    action = (config.get("output_features") or {}).get("action", {})
    datasets = card.get("datasets") or []
    base = card.get("base_model")
    return {
        "name": name,
        "display_name": display_name or f"{repo.split('/')[-1]} ({branch or commit[:8]})",
        "description": f"LeRobot {config.get('type')} policy {repo} at {commit[:10]}.",
        "policy_type": config.get("type"),
        "robots": list(robots),
        "tasks": list(tasks or []),
        "source": {"hub": repo, "branch": branch, "revision": commit, "url": f"{HUB}/{repo}/tree/{commit}"},
        "licence": licence_of(info),
        "weights": "fetched",
        "interface": {
            "cameras": cams,                               # robot camera -> model input (rename the keys if needed)
            "state": {"dim": (state.get("shape") or [None])[0], "units": "motor"},
            "action": {"dim": (action.get("shape") or [None])[0], "units": "motor"},
            "image_shape": next((v.get("shape") for v in feats.values() if v.get("type") == "VISUAL"), None),
        },
        "inference": {"action_steps": config.get("n_action_steps"), "step_s": 1 / 60},
        "training": {"base_model": base if isinstance(base, str) else (base or [None])[0],
                     "datasets": datasets if isinstance(datasets, list) else [datasets]},
        "reported": {"result": "not reported here (see the model card)", "setting": "", "source": f"{HUB}/{repo}"},
    }


def read_config(raw: bytes, repo: str, commit: str) -> dict[str, Any]:
    try:
        cfg = json.loads(raw)
    except ValueError as e:
        raise HubError(f"{repo}@{commit[:10]}: config.json is not JSON ({e})") from e
    if not isinstance(cfg, dict) or not cfg.get("type"):
        raise HubError(f"{repo}@{commit[:10]}: config.json names no policy type: not a LeRobot policy checkpoint")
    return cfg
