#!/usr/bin/env python3
"""Download the external assets packages declare in assets.yaml (into each package's git-ignored fetched/ folder).

    scripts/fetch_assets.py                     # every package under ./packages
    scripts/fetch_assets.py --packages DIR

Files are verified against their pinned SHA-256 and cached in ~/.cache/robots-sim/assets, so re-running is cheap.
publish_packages.py runs the same step before uploading. Assets marked ``local: false`` (model weights) are skipped:
they are mirrored into the data bucket inside the AWS account at publish, and only runs read them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "contracts"))

from robots_sim_contracts.assets import fetch  # noqa: E402
from robots_sim_contracts.packages import KINDS  # noqa: E402

CACHE = Path.home() / ".cache" / "robots-sim" / "assets"


def fetch_all(packages: Path, log=print) -> int:
    n = 0
    for kind in KINDS:
        for d in sorted((packages / kind).glob("*/assets.yaml")):
            n += fetch(d.parent, CACHE, log=log)
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--packages", default=str(ROOT / "packages"))
    a = ap.parse_args()
    n = fetch_all(Path(a.packages))
    print(f"{n} asset(s) installed; everything declared is present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
