#!/usr/bin/env python3
"""Create a model package from a Hugging Face checkpoint (a LeRobot policy), pinned to one commit.

    python3 scripts/add_hf_model.py wsagi/SmolVLA-PickOrange --branch ckpt-30k --name smolvla_pickorange_30k \\
        --robot so101 --task pick_orange

Writes ``packages/models/<name>/``:
  * ``assets.yaml``  every file the policy loads (config, weights, pre/post-processors and their statistics), as
                     ``https://huggingface.co/<repo>/resolve/<commit>/<file>`` URLs with their SHA-256 (from the Hub
                     for large files, computed for small ones). Files over 10 MB (the weights) are ``local: false``:
                     publishing has a job in the AWS account mirror them into the data bucket, so they are never
                     downloaded to this machine; the small files are fetched locally for validation.
  * ``model.yaml``   policy type, interface (cameras, state and action size) and inference settings read from the
                     checkpoint's config.json; source, licence and training data from the Hub. Fill in the
                     ``reported`` and ``description`` fields from the model card, then run scripts/validate_packages.py.

Needs network access to huggingface.co; uses only the standard library.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOADED = (".json", ".safetensors")                    # what LeRobot's from_pretrained + processors read
LOCAL_MAX = 10 * 2**20                                 # larger files are mirrored in AWS only (local: false)
SKIP = {"train_config.json"}                           # training-only


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 - https://huggingface.co only
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("repo")
    ap.add_argument("--branch", default="main", help="branch or tag (resolved to its commit)")
    ap.add_argument("--revision", help="a commit SHA (overrides --branch)")
    ap.add_argument("--name", required=True, help="package name: lower-case letters, digits, underscores")
    ap.add_argument("--robot", action="append", required=True, help="robot package(s) the model was trained for")
    ap.add_argument("--task", action="append", default=[], help="task package(s) it was trained for (informational)")
    ap.add_argument("--display-name")
    ap.add_argument("--force", action="store_true", help="overwrite an existing package")
    a = ap.parse_args()
    out = ROOT / "packages" / "models" / a.name
    if out.exists() and not a.force:
        print(f"{out} exists (use --force)", file=sys.stderr)
        return 1
    api = "https://huggingface.co/api/models/" + a.repo
    rev = a.revision or json.loads(get(f"{api}/revision/{a.branch}"))["sha"]
    info = json.loads(get(f"{api}/revision/{rev}?blobs=true"))
    card = info.get("cardData") or {}
    assets, cfg = [], None             # the files are listed here (not hub_model.model_files): small ones are hashed
    for s in sorted(info.get("siblings") or [], key=lambda x: x["rfilename"]):
        f = s["rfilename"]
        if "/" in f or not f.endswith(LOADED) or f in SKIP:
            continue
        url = f"https://huggingface.co/{a.repo}/resolve/{rev}/{f}"
        sha = (s.get("lfs") or {}).get("sha256")
        if not sha or f == "config.json":
            data = get(url)
            sha = hashlib.sha256(data).hexdigest()
            if f == "config.json":
                cfg = json.loads(data)
        assets.append({"name": f, "url": url, "sha256": sha, "dest": "fetched/", "size": s.get("size"),
                       "licence": card.get("license") or "see the model card"})
    if cfg is None:
        print(f"{a.repo}@{rev}: no config.json (not a LeRobot policy checkpoint)", file=sys.stderr)
        return 1
    sys.path.insert(0, str(ROOT / "contracts"))
    from robots_sim_contracts.hub_model import model_doc

    doc = model_doc(repo=a.repo, commit=rev, info=info, config=cfg, name=a.name, robots=a.robot, tasks=a.task,
                    branch=None if a.revision else a.branch, display_name=a.display_name)
    # what the model card says, for whoever reviews the package before publishing it
    doc["description"] += " TODO: summarise the model card."
    doc["reported"] = {"result": "TODO (model card)", "setting": "TODO", "source": f"https://huggingface.co/{a.repo}"}
    out.mkdir(parents=True, exist_ok=True)
    import yaml  # PyYAML: in the project venvs

    header = (f"# Model package: {a.name}. Created by scripts/add_hf_model.py from {a.repo}@{rev}.\n"
              "# Every file is pinned by commit and SHA-256 (assets.yaml); publishing fetches them into fetched/.\n")
    (out / "model.yaml").write_text(header + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=110))
    (out / "assets.yaml").write_text(
        f"# Files of {a.repo} at commit {rev} that LeRobot loads (scripts/add_hf_model.py)\n"
        + yaml.safe_dump({"assets": [{k: v for k, v in x.items() if k != "size"}
                                     | ({"local": False, "size": x["size"]} if (x["size"] or 0) > LOCAL_MAX else {})
                                     for x in assets]}, sort_keys=False, width=200))
    total = sum(x["size"] or 0 for x in assets)
    print(f"wrote {out}: {len(assets)} files, {total / 1e9:.2f} GB, policy {cfg.get('type')}, cameras {doc['interface']['cameras']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
