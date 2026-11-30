#!/usr/bin/env python3
"""The rs SDK in a notebook or a script: the calls behind the rs commands, as functions that return data.

    AWS_PROFILE=<profile> python examples/sdk_walkthrough.py         # about 15 min and $1 on a warm fleet

Each step prints what it got. Cells of a notebook would be the blocks between the comments.
"""
from __future__ import annotations

import json
from pathlib import Path

from robots_sim_client import Client
from robots_sim_client.local import run_local

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "examples" / "components" / "hold_pose"

# 1. the laptop tier: the component against the platform's seeded episodes, in MuJoCo, in seconds
local = run_local(POLICY, ROOT / "packages", episodes=3, log=lambda *_: None)
print("local:", local["successes"], "/", local["total"], [e["wall_s"] for e in local["episodes"]], "s wall per episode")

with Client() as c:       # signs in with your AWS credentials (a throw-away user, removed on exit)
    # 2. what the platform offers
    cat = c.get("/v1/catalog")
    print("robots:", [r["name"] for r in cat["robots"]], "| SO-101 stacks:",
          next(r["control_stacks"] for r in cat["robots"] if r["name"] == "so101"))

    # 3. push the folder and compare it with a catalog model on the same seeded starts
    comp = c.component(str(POLICY))
    print("pushed", comp["bundle"][:8], "from commit", (comp["git"].get("commit") or "")[:10])
    s = c.start_suite(scene="so101_table_lift", task="lift_cube", robot="so101", episodes=3, seed=42, name="sdk walkthrough",
                      variants=[{"label": "mine", "component": comp},
                                {"label": "smolvla", "controller": "smolvla", "model": "lift_smolvla_scripted"}])
    done = c.wait_suite(s["suiteId"], on_update=lambda x: print(" ", x["status"],
                        {r["label"]: (r.get("metrics") or {}).get("done") for r in x["runs"]}, flush=True))

    # 4. the results are data: a table, the paired test, the cost
    for r in done["runs"]:
        m = r["metrics"]
        print(f"{r['label']:<10} {m['successes']}/{m['total']} lifted, interval {m['successRateCI95']}")
    print("paired:", json.dumps(done["pairs"][0]), "| cost $", done["costUsd"])
