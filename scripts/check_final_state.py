#!/usr/bin/env python3
"""The published documents describe the system as it is: no dates of when something was built or measured, no
work-package labels, no history ("was rejected", "before this change"). Run before publishing; exit 1 lists the lines.

Exempt: binary files, data timestamps in tests (ISO instants), and provenance stamps
that are facts about a third-party artefact (a licence checked, a revision pinned: ``verified_on``, ``checked``, ``pinned``).
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = [
    (r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* 20[12]\d\b", "a month and year"),
    (r"\b[0-3]?\d (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* 20[12]\d\b", "a date"),
    (r"(?<![T\d-])20[12]\d-[01]\d-[0-3]\d(?![T\d])", "a date"),
    (r"\b(C1[0-9]|C[1-9]|W1[0-6]|W[1-9])\b(?![-.\w])", "a work-package label"),
    (r"\b(was rejected|found and fixed|used to be|before this change|before the fix|used to overwrite)\b", "history"),
    (r"\b(Phase [0-9]|phase [0-9](?=[);])|M[0-9]\.[0-9]+(?=[):/]))", "a development-plan label"),
    (r"\b(dev-plan|rl_spike|spike)\b", "a development-plan reference"),
]
EXEMPT_FILES = re.compile(r"^(scripts/check_final_state\.py|web/package-lock\.json|.*\.(png|jpg|pt|usd[az]?|pgm|glb|onnx|mcap|drawio|tsbuildinfo))$")
# forward-looking plans are organised in phases: the development-plan label check does not apply to them
PLANS = re.compile(r"^docs/[a-z-]*-plan\.md$")
EXEMPT_LINE = re.compile(r"verified_on|checked \d|pinned \d|revision:|\"createdAt\"|startedAt|finishedAt|source_run|"
                         r"leaderboard of|arXiv|license|licence|PRICES_CHECKED|Price List|list price|INFO 20|log_dir|run 20\d\d-|\d_\d\d-\d\d-\d\d")


def main() -> int:
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    hits = []
    for f in files:
        if EXEMPT_FILES.match(f):
            continue
        try:
            lines = (ROOT / f).read_text().splitlines()
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        for i, line in enumerate(lines, 1):
            if EXEMPT_LINE.search(line):
                continue
            for pat, why in PATTERNS:
                if why == "a development-plan label" and PLANS.match(f):
                    continue
                if m := re.search(pat, line):
                    hits.append(f"{f}:{i}: {why}: {m.group(0)!r}")
                    break
    print("\n".join(hits) or "final-state check: clean")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
