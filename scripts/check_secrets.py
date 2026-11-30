#!/usr/bin/env python3
"""Secret scan of the tracked files against the reviewed baseline (.secrets.baseline): fails on any finding the baseline
does not hold, by file and secret hash, so moved lines are not findings. Needs detect-secrets.

    python scripts/check_secrets.py            # exit 1 lists new findings
    python scripts/check_secrets.py --update   # after reviewing them: rewrite the baseline
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / ".secrets.baseline"
SKIP = ("web/package-lock.json", ".secrets.baseline")


def scan() -> dict:
    files = [f for f in subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                                       check=True).stdout.split() if f not in SKIP]
    out = subprocess.run(["detect-secrets", "scan", *files], cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def keys(doc: dict) -> set[tuple[str, str]]:
    return {(f, s["hashed_secret"]) for f, found in doc.get("results", {}).items() for s in found}


def main() -> int:
    now = scan()
    if "--update" in sys.argv:
        BASELINE.write_text(json.dumps(now, indent=2) + "\n")
        print(f"baseline rewritten: {len(keys(now))} reviewed findings")
        return 0
    new = sorted(keys(now) - keys(json.loads(BASELINE.read_text())))
    for f, h in new:
        lines = [s["line_number"] for s in now["results"][f] if s["hashed_secret"] == h]
        print(f"new secret-like string: {f}:{lines[0]} ({h[:12]})")
    print("secret scan: clean" if not new else f"{len(new)} new findings")
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
