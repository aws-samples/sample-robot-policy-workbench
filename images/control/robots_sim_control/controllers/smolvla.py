"""A LeRobot checkpoint as a chunk model (SmolVLA, ACT, Diffusion Policy; design §5.9), for the policy runner.

``LeRobotPolicy`` loads the run's model package (``MODEL``): its checkpoint is in the package (fetched from a pinned
source at publish time, synced into the run with the other packages); the shared vision-language backbone is in the
image. ``infer(frames, task)`` answers one observation with a chunk of actions in the robot's motor units; the
policy runner (``policy_runner.py``) plays it one action per control step.

Runs in the control image's /opt/vla environment (PyTorch + LeRobot).
"""
from __future__ import annotations

import os
from pathlib import Path

from robots_sim_contracts.packages import PackageError, load_model


def resolve_model(ctl_doc: dict, packages: Path):
    """The run's model package: ``MODEL`` (the run's choice), else the stack's default. It must be a policy type
    this stack runs, and its checkpoint must be in the package (a policy server's model has no checkpoint)."""
    name = os.environ.get("MODEL") or (ctl_doc.get("models") or {}).get("default")
    if not name:
        raise PackageError("no model: the run names none and the control stack has no models.default")
    model = load_model(name, packages)
    types = (ctl_doc.get("models") or {}).get("policy_types") or []
    if model.policy_type not in types:
        raise PackageError(f"model {name} is a {model.policy_type} policy; this stack runs {types}")
    if not model.doc.get("server") and not (model.weights_dir / "config.json").exists():
        raise PackageError(f"model {name}: no checkpoint in {model.weights_dir} (publish the package: its assets "
                           "are fetched into fetched/ before upload)")
    return model


from ..lerobot_model import LeRobotPolicy  # noqa: E402 - the policy runner imports it from here

__all__ = ["LeRobotPolicy", "resolve_model"]
