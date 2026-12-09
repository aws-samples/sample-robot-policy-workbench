#!/usr/bin/env python3
"""A scripted search over one value of a demo project's ``src/candidate.yaml``, driven as an autoresearch agent drives a project
(no AI Researcher): change the file, commit, run the evaluation command, read ``metrics.json``; then confirm the best commit on
sealed seeds.

    RS_SEALED_SECRET=... python examples/autoresearch/search_demo.py sprout-walk-open training.overrides.rewards.foot_clearance.weight 1.0 2.0
    python examples/autoresearch/search_demo.py sprout-walk-open training.seed 44 45 --dry     # the plan only, nothing runs

The demo folder (``integrations/demos/<demo>``) is copied into a fresh git repository under /tmp. The first value of each path
that does not exist yet is created. Every experiment trains once and costs about what the demo's README says; a repeat of a scored
commit comes from the cache. ``--dry`` prints the commits it would make and exits.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEMOS = HERE.parents[1] / "integrations" / "demos"
GIT = ["git", "-c", "user.name=search", "-c", "user.email=search@example.invalid"]


def sh(*cmd: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def set_path(doc: dict, dotted: str, value) -> None:
    """``doc['a']['b']['c'] = value`` for ``a.b.c``; a path part may itself contain dots only through the mapping's own keys, so
    each existing key is matched longest first (``rewards.foot_clearance.weight`` under ``overrides``)."""
    node, rest = doc, dotted
    while True:
        keys = sorted((k for k in node if isinstance(k, str) and (rest == k or rest.startswith(k + "."))), key=len, reverse=True)
        if not keys:
            break
        k = keys[0]
        if rest == k:
            node[k] = value
            return
        node, rest = node[k], rest[len(k) + 1:]
        if not isinstance(node, dict):
            raise SystemExit(f"{dotted}: {k} is not a mapping")
    node[rest] = value                                        # a new key, with the rest of the path as its (dotted) name


def parse(v: str):
    return yaml.safe_load(v)


def main(argv: list[str]) -> int:
    dry = "--dry" in argv
    argv = [a for a in argv if a != "--dry"]
    if len(argv) < 3:
        print(__doc__)
        return 2
    demo, path, values = argv[0], argv[1], argv[2:]
    src_demo = DEMOS / demo
    if not (src_demo / "src" / "candidate.yaml").is_file():
        print(f"no demo {demo!r} under {DEMOS}")
        return 2
    work = Path(tempfile.mkdtemp(prefix=f"search-{demo}-")) / demo
    shutil.copytree(src_demo, work)
    sh("git", "init", "-q", cwd=work)
    sh(*GIT, "add", ".", cwd=work)
    sh(*GIT, "commit", "-qm", "start", cwd=work)
    src = work / "src"
    results = []
    for v in values:
        cand = src / "candidate.yaml"
        doc = yaml.safe_load(cand.read_text())
        set_path(doc, path, parse(v))
        cand.write_text(yaml.safe_dump(doc, sort_keys=False))
        sh(*GIT, "commit", "-qam", f"{path}={v}", cwd=work)
        if dry:
            print(json.dumps({"commit": f"{path}={v}", "candidate": doc}), flush=True)
            continue
        p = sh("bash", "evaluate.sh", cwd=src)
        mf = src / "metrics.json"
        m = json.loads(mf.read_text()) if mf.is_file() else {}
        results.append({"value": v, "commit": m.get("commit"), "exit": p.returncode, **{k: m.get(k) for k in (
            "metric", "baseline_metric", "gain", "status", "cost_usd", "wall_s", "cached")}})
        print(json.dumps(results[-1]), flush=True)
    if dry:
        return 0
    scored = [r for r in results if r["exit"] == 0 and r["metric"] is not None]
    if not scored:
        print("no scored experiment")
        return 1
    best = max(scored, key=lambda r: (r["metric"], r["gain"] or 0))
    sh("git", "checkout", "-q", best["commit"], cwd=work)
    p = sh("rs", "experiment", "run", ".", "--out", "metrics.json", "--sealed", cwd=src)
    m = json.loads((src / "metrics.json").read_text()) if (src / "metrics.json").is_file() else {}
    print(json.dumps({"best": best["value"], "development": best["metric"], "sealed": m.get("metric"),
                      "sealed_ci95": m.get("ci95"), "sealed_gain": m.get("gain"), "exit": p.returncode,
                      "search_cost_usd": round(sum(r["cost_usd"] or 0 for r in results) + (m.get("cost_usd") or 0), 2)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
