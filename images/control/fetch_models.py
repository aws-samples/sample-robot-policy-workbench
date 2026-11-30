"""Image build step: download what every VLA policy of a kind shares, at pinned revisions, into the image.

Runs under /opt/vla/bin/python with HF_HOME=/opt/models/hf. At run time the control container is offline from the
Hugging Face Hub (HF_HUB_OFFLINE=1), so every run uses exactly these files.

  * HuggingFaceTB/SmolVLM2-500M-...   -> HF cache (every SmolVLA policy builds its vision-language backbone and
                                         tokenizer from it)

The policies themselves (fine-tuned weights, processors) are model packages (packages/models/), synced into each
run, so a new model needs no image build.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

MODELS = [
    # (repo, pinned commit, local_dir or None for the HF cache)
    ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "7b375e1b73b11138ff12fe22c8f2822d8fe03467", None),
]


def retry(fn, what: str, tries: int = 6):
    """The Hub sometimes refuses or rate-limits build hosts for a while: back off and retry."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - any Hub/network error is retried, the last one is raised
            if i == tries - 1:
                raise
            wait = 20 * 2 ** i
            print(f"{what}: {e!r}; retrying in {wait} s", flush=True)
            time.sleep(wait)


def main() -> int:
    for repo, sha, local_dir in MODELS:
        if local_dir:
            retry(lambda: snapshot_download(repo, revision=sha, local_dir=local_dir), repo)
        else:
            # the library loads this one by name at "main" (offline at run time): cache the pinned commit and point
            # the cache's "main" ref at it, so upstream moving main never changes what the image runs
            path = Path(retry(lambda: snapshot_download(repo, revision=sha), repo))
            ref = path.parents[1] / "refs" / "main"          # <cache>/models--org--name/{snapshots/<sha>,refs/main}
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(sha)
            head = retry(lambda: HfApi().model_info(repo, revision="main").sha, repo)
            if head != sha:
                print(f"{repo}: upstream main is now {head[:10]}; the image keeps the pinned {sha[:10]}", flush=True)
        print(f"fetched {repo}@{sha[:10]} -> {local_dir or 'HF cache'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
