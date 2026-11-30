"""Serve a LeRobot model package over the openpi WebSocket protocol (design §5.9): the reference server of the
policy-server stack, and a way to put any LeRobot checkpoint behind a server.

    /opt/vla/bin/python -m robots_sim_control.serve_policy --model-dir /packages/models/<name> [--port 8000]

Observation keys: ``observation/state`` (the robot's joints in motor units), ``observation/images/<camera>`` (uint8
HxWx3 RGB per robot camera of the model's interface), ``prompt``. Reply: ``actions`` (steps x joints, motor units).
The model package ``remote_lerobot_so101`` maps the SO-101 onto exactly these keys.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

STATE_KEY, PROMPT_KEY = "observation/state", "prompt"


def image_key(camera: str) -> str:
    return f"observation/images/{camera}"


def make_infer(policy):
    """``infer(obs) -> {"actions": ...}`` for a policy with the LeRobot stack's ``infer(frames, task)``."""

    def infer(obs: dict) -> dict:
        state = np.asarray(obs[STATE_KEY], dtype=np.float64)
        images = {cam: np.asarray(obs[image_key(cam)], dtype=np.uint8) for cam in policy.cameras}
        task = str(obs.get(PROMPT_KEY) or "")
        # one observation per request: a policy with an observation history gets it repeated (the arm holds still
        # while the stack waits for the chunk)
        chunk = policy.infer([(state, images)] * int(getattr(policy, "history", 1)), task)
        return {"actions": np.asarray(chunk, dtype=np.float32)}

    return infer


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs a GPU and LeRobot
    from robots_sim_contracts.packages import Model, load_doc

    from .controllers.smolvla import LeRobotPolicy
    from .openpi_wire import serve

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    doc = load_doc(a.model_dir / "model.yaml")
    policy = LeRobotPolicy(Model(name=doc["name"], dir=a.model_dir, doc=doc))
    meta = {"model": doc["name"], "policy_type": policy.type, "cameras": list(policy.cameras),
            "action_steps": policy.steps, "keys": {"state": STATE_KEY, "images": [image_key(c) for c in policy.cameras],
                                                   "prompt": PROMPT_KEY, "actions": "actions"}}
    print(f"[serve_policy] {doc['name']} ({policy.type}) on ws://{a.host}:{a.port}", flush=True)
    serve(make_infer(policy), host=a.host, port=a.port, metadata=meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
