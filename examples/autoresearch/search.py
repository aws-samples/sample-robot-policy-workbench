#!/usr/bin/env python3
"""A scripted search over a component's parameter, driven exactly as an autoresearch agent drives a project: change a
modifiable file, commit, run the evaluation command, read metrics.json; then confirm the best commit on sealed seeds.

    RS_SEALED_SECRET=... python examples/autoresearch/search.py rover_order order given nearest

The project is copied into a fresh git repository under /tmp (the candidate folder from examples/components). Every
experiment's metrics.json is kept; a repeat of a scored commit comes from the cache.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPONENTS = HERE.parent / "components"


def sh(*cmd: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def main() -> int:
    project, param, values = sys.argv[1], sys.argv[2], sys.argv[3:]
    work = Path(tempfile.mkdtemp(prefix=f"search-{project}-")) / project
    shutil.copytree(HERE / project, work)
    shutil.copytree(COMPONENTS / "greedy_waypoints", work / "src")
    git = ["git", "-c", "user.name=search", "-c", "user.email=search@example.invalid"]
    sh("git", "init", "-q", cwd=work)
    sh(*git, "add", ".", cwd=work)
    sh(*git, "commit", "-qm", "start", cwd=work)
    results = []
    for v in values:
        comp = work / "src" / "component.yaml"
        comp.write_text(re.sub(rf"{param}: [A-Za-z0-9_.-]+", f"{param}: {v}", comp.read_text()))
        sh(*git, "commit", "-qam", f"{param}={v}", cwd=work)
        p = sh("rs", "experiment", "run", ".", cwd=work)
        m = json.loads((work / "metrics.json").read_text())
        results.append({"value": v, "commit": m.get("commit"), "exit": p.returncode, **{k: m.get(k) for k in (
            "metric", "baseline_metric", "gain", "status", "cost_usd", "wall_s", "cached")}})
        print(json.dumps(results[-1]), flush=True)
    scored = [r for r in results if r["exit"] == 0 and r["metric"] is not None]
    if not scored:
        print("no scored experiment")
        return 1
    best = max(scored, key=lambda r: (r["metric"], r["gain"] or 0))
    sh("git", "checkout", "-q", best["commit"], cwd=work)
    p = sh("rs", "experiment", "run", ".", "--sealed", cwd=work)
    m = json.loads((work / "metrics.json").read_text())
    print(json.dumps({"best": best["value"], "development": best["metric"], "sealed": m.get("metric"),
                      "sealed_ci95": m.get("ci95"), "sealed_gain": m.get("gain"), "exit": p.returncode,
                      "search_cost_usd": round(sum(r["cost_usd"] or 0 for r in results) + (m.get("cost_usd") or 0), 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
