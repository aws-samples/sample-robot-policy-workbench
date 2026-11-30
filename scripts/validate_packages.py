#!/usr/bin/env python3
"""Check robot / scene / task / control-stack packages before publishing them (no AWS, no GPU needed).

    scripts/validate_packages.py                    # every package under ./packages
    scripts/validate_packages.py --packages DIR     # another packages directory

Prints every ERROR (a run would fail or be scored wrongly) and WARN, which control stacks each robot is offered,
and which scene x task pairs can generate episodes. Exits 1 on any error. publish_packages.py runs the same checks
and refuses to publish on errors.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "contracts"))

from robots_sim_contracts.validate import format_report, validate_all  # noqa: E402

CONTROLLERS_SRC = ROOT / "images" / "control" / "robots_sim_control" / "controllers"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--packages", default=str(ROOT / "packages"))
    a = ap.parse_args()
    rep = validate_all(Path(a.packages), controllers_src=CONTROLLERS_SRC)
    print(format_report(rep))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
