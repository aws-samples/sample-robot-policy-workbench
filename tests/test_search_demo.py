"""``examples/autoresearch/search_demo.py``: the scripted search over a demo project's candidate, with a fake ``rs`` and ``evaluate.sh``."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "examples" / "autoresearch" / "search_demo.py"
sys.path.insert(0, str(SCRIPT.parent))
import search_demo  # noqa: E402


def test_a_dotted_path_edits_an_existing_key_or_adds_one():
    doc = {"training": {"seed": 43, "overrides": {"rewards.foot_clearance.weight": 1.0}, "agent": {}}}
    search_demo.set_path(doc, "training.seed", 44)
    search_demo.set_path(doc, "training.overrides.rewards.foot_clearance.weight", 2.5)
    search_demo.set_path(doc, "training.agent.algorithm.lam", 0.9)
    search_demo.set_path(doc, "training.component", "components/x")
    assert doc == {"training": {"seed": 44, "overrides": {"rewards.foot_clearance.weight": 2.5},
                                "agent": {"algorithm.lam": 0.9}, "component": "components/x"}}


def test_the_dry_plan_prints_one_candidate_per_value():
    out = subprocess.run([sys.executable, str(SCRIPT), "sprout-walk-tune", "training.seed", "44", "45", "--dry"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    plans = [json.loads(line) for line in out]
    assert [p["candidate"]["training"]["seed"] for p in plans] == [44, 45] and plans[0]["commit"] == "training.seed=44"


def test_a_search_runs_the_evaluation_per_value_and_confirms_the_best(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    # evaluate.sh is the demo's own; the fake `rs` it calls writes a metrics.json whose score is the seed / 100
    (fake / "rs").write_text(
        "#!/usr/bin/env python3\nimport json, subprocess, sys, yaml\n"
        "seed = yaml.safe_load(open('candidate.yaml'))['training']['seed']\n"
        "commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()\n"
        "sealed = '--sealed' in sys.argv\n"
        "json.dump({'metric': seed / 100 + (0.001 if sealed else 0), 'baseline_metric': 0.3, 'gain': seed / 100 - 0.3, 'status': 'ok',\n"
        "           'commit': commit, 'cost_usd': 9.0}, open('metrics.json', 'w'))\n")
    (fake / "rs").chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"}
    p = subprocess.run([sys.executable, str(SCRIPT), "sprout-walk-tune", "training.seed", "44", "46", "45"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    lines = [json.loads(line) for line in p.stdout.strip().splitlines()]
    assert [r["value"] for r in lines[:3]] == ["44", "46", "45"] and all(r["exit"] == 0 for r in lines[:3])
    last = lines[-1]
    assert last["best"] == "46" and last["development"] == 0.46 and last["sealed"] == 0.461 and last["search_cost_usd"] == 36.0
