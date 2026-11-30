#!/usr/bin/env python3
"""Make a deployable policy bundle from one Isaac Lab training run.

    python scripts/make_policy_bundle.py <run dir> <out dir>

<run dir> is logs/rsl_rl/<experiment>/<timestamp>. The implementation is robots_sim_contracts.policy_bundle (also used by
the RL training job); see there for what the bundle holds and how Isaac Lab 3.0's env.yaml is adapted.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "contracts"))
from robots_sim_contracts.policy_bundle import Tagged, _Loader, make_bundle, normalise_env  # noqa: E402,F401

if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(make_bundle(Path(sys.argv[1]), Path(sys.argv[2])), indent=1))
