#!/usr/bin/env python3
"""Install the locomotion policies the legged robots can run, after deploying: robots-sim ships no policy weights.

    install_policies.py                      # Spot: the isaaclab_spot_flat recipe, about 90 min and $11
    install_policies.py --robot go2 h1       # the Go2 and H1 recipes too
    install_policies.py --iterations 1500 --no-wait

Each robot's recipe is a SageMaker job (design §5.11) that trains the policy, evaluates it, checks it in Isaac Sim's
policy runner and registers two firmware models the robot can run: ``<robot>_flat`` (trained here) and
``<robot>_flat_isaaclab`` (Isaac Lab's published pretrained checkpoint of the same task, fetched by the job). A run then
names one as its model (``rs run quadruped ... --model quadruped_flat``); without a model a legged robot runs the policy
Isaac Sim bundles. Uses your AWS credentials, like rs; the training licence (NVIDIA Isaac Sim) is accepted for you.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / p) for p in ("client", "contracts")]
from robots_sim_client import Client, RsError  # noqa: E402

RECIPES = {"quadruped": "isaaclab_spot_flat", "go2": "isaaclab_go2_flat", "h1": "isaaclab_h1_flat"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", nargs="+", default=["quadruped"], choices=sorted(RECIPES))
    ap.add_argument("--iterations", type=int, help="PPO iterations (default: the recipe's)")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--stack", default="RobotsSimPlatform")
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION", "eu-west-2"))
    a = ap.parse_args()
    with Client(a.stack, a.region) as c:
        have = {m["name"] for m in c.get("/v1/catalog/models")["items"]}
        jobs = {}
        for robot in a.robot:
            name = f"{robot}_flat"
            if name in have:
                print(f"{robot}: {name} is installed already")
                continue
            body = {"recipe": RECIPES[robot], "modelName": name, "acceptLicence": True,
                    **({"iterations": a.iterations} if a.iterations else {})}
            try:
                t = c.start_training(**body)
            except RsError as e:
                print(f"{robot}: {e}", file=sys.stderr)
                return 1
            jobs[robot] = t["trainingId"]
            print(f"{robot}: training job {t['trainingId']} ({RECIPES[robot]}) started")
        if a.no_wait:
            return 0
        failed = False
        for robot, tid in jobs.items():
            t = c.wait_for(lambda tid=tid: c.training(tid), timeout_s=8 * 3600, poll_s=120,
                           on_update=lambda d, r=robot: print(time.strftime("%H:%M:%S"), r, d.get("status"),
                                                               d.get("stage") or "", flush=True))
            names = [m["model"]["name"] for m in t.get("extraModels") or []]
            if t.get("status") == "succeeded":
                print(f"{robot}: installed {[t['model']['name'], *names]} (cost ${(t.get('cost') or {}).get('usd')})")
            else:
                failed = True
                print(f"{robot}: {t.get('status')}: {t.get('failureReason')}", file=sys.stderr)
        return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
