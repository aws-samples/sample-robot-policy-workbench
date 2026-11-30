"""The control stack for learned policies on an arm: strands-robots' ``Robot.run`` over the robot's contract.

One loop serves every arm policy. The run's model package (or, for the replay stack, the run's dataset) names the
policy; ``policies.py`` makes it a strands-robots ``Policy``; ``body.ContractBody`` and ``body.SimClock`` make the
robot a ``Body`` on the simulator's clock; ``Robot.run`` does the rest: pacing in simulated time, holds, the limits
check on every write, the units conversion, the requirements check before the first step, the e-stop.

    controller.yaml entrypoints ``smolvla`` (LeRobot checkpoints), ``policy_server`` (a model behind a server) and
    ``replay`` (a dataset's recorded actions) and ``component`` (a policy from a folder, component_source.py) all
    start this module; ``CONTROLLER`` says which.

The stack never claims success: the runner ends the episode on the ground-truth success test or at the timeout.
Runs in the control image's ``/opt/vla`` environment (PyTorch, LeRobot, strands-robots).
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from robots_sim_contracts.description import urdf_from_robot
from robots_sim_contracts.packages import PackageError, load_controller

from ..body import ContractBody, SimClock
from ..policies import ChunkPolicy, RecordedPolicy, stop_condition
from .arm import ArmIO
from .base import EPISODE_DIR, Episode, log

HOLD_MARGIN_S = 0.5


def resolve_model(ctl_doc: dict, packages: Path):
    from .smolvla import resolve_model as resolve

    return resolve(ctl_doc, packages)


def chunk_model(model):
    """The chunk model a package names: a checkpoint in this process, or a server."""
    if model.policy_type == "openpi_server":
        from ..remote_policy import RemotePolicy

        return RemotePolicy(model)
    from .smolvla import LeRobotPolicy

    return LeRobotPolicy(model)


def load_doc(dataset_id: str) -> dict:
    import boto3
    from robots_sim_contracts.replay import replay_key

    body = boto3.client("s3").get_object(Bucket=os.environ["DATA_BUCKET"], Key=replay_key(dataset_id))["Body"].read()
    return json.loads(body)


def recorded_policy(io: ArmIO, ep: Episode) -> tuple[RecordedPolicy, float]:
    """The run's dataset episode as a policy (``REPLAY_DATASET``; the runner placed the objects at its start)."""
    from robots_sim_contracts.replay import episode_actions

    dataset = os.environ.get("REPLAY_DATASET", "")
    if "replay_episode" not in ep.inst:
        raise PackageError("the run has no REPLAY_DATASET (the runner did not place a recorded episode)")
    doc = load_doc(dataset)
    actions = np.asarray(episode_actions(doc, int(ep.inst["replay_episode"])), dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != len(io.joints):
        raise PackageError(f"replay actions are {actions.shape}, the arm has {len(io.joints)} joints")
    rad = io.units.to_rad(actions) if doc.get("units", "motor") == "motor" else actions
    hold = float((ep.inst.get("success_spec") or {}).get("hold_s") or 0.0) + HOLD_MARGIN_S
    log(f"replaying dataset {dataset} episode {ep.inst['replay_episode']}: {len(rad)} actions at {doc['fps']:g} Hz")
    return RecordedPolicy(rad, float(doc["fps"]), hold), float(doc["fps"])


def seed_inference(inst: dict) -> int | None:
    """Seed the sampling of a stochastic policy (flow matching, diffusion) from the episode, so a repeated episode with
    the same observations gets the same actions. Returns the seed, or None without PyTorch."""
    seed = (int(inst.get("seed") or 0) * 1000 + int(inst.get("index") or 0)) % (2 ** 31)
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return None
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def main() -> int:
    from strands_robots import Robot

    ep = Episode(ready=False)      # ready once the policy is loaded (the episode clock starts then)
    packages = Path(os.environ.get("PACKAGES_DIR", "/packages"))
    name = os.environ.get("CONTROLLER", "smolvla")
    ctl = load_controller(name, packages)
    io = ArmIO.from_env()
    policy, model_name = None, None
    try:
        if name == "replay":
            policy, hz = recorded_policy(io, ep)
            task = ep.instruction
        elif name == "component":
            from .. import component_source

            task = ep.instruction
            model_name = os.environ.get("COMPONENT_BUNDLE")
            policy = component_source.make_policy({"name": io.robot.name, "joints": list(io.joints),
                                                   "cameras": list(io.cameras), "doc": io.robot.doc}, task)
            hz = float(getattr(policy, "hz", None) or 30.0)
        else:
            model = resolve_model(ctl.doc, packages)
            model_name = model.name
            backend = chunk_model(model)
            if hasattr(backend, "bind"):
                backend.bind(io.units)           # a server's model speaks the robot's units or radians
            policy = ChunkPolicy(backend, io.units, len(io.joints), float(os.environ.get("POLICY_DELAY_S") or 0))
            log(f"inference seed {seed_inference(ep.inst)}")
            hz = policy.hz
            task = ep.instruction if backend.prompt == "task" else str(backend.prompt)
        if not io.wait_ready():
            ep.claim("failed", reason="no joint states or camera frames from the robot")
            return 0
        physics_dt = float(io.robot.doc["sim"]["physics_dt"])
        body = ContractBody(io, 1.0 / hz, physics_dt)
        urdf = Path(tempfile.mkdtemp(prefix="robots-sim-description-")) / f"{io.robot.name}.urdf"
        urdf.write_text(urdf_from_robot(io.robot.doc))
        robot = Robot(urdf, driver=body, clock=SimClock(io))
        stop_when = stop_condition(policy)
        ep.ready()
        log(f"task: {task!r}; {len(io.joints)} joints, cameras {io.cameras}; {hz:g} Hz, {body.points} trajectory "
            f"points per step")
        t0 = time.time()
        res = robot.run(policy, instruction=task, hz=hz, stop_event=io.stop_event, stop_when=stop_when, units="rad")
        log(f"run ended: {res.stopped_by} after {res.steps} steps ({res.holds} holds, {res.deadline_misses} deadline "
            f"misses, worst {res.worst_late_s:.2f} s late), {time.time() - t0:.0f} s wall")
        ep.claim("stopped", steps=res.steps, stopped_by=res.stopped_by, holds=res.holds,
                 deadline_misses=res.deadline_misses, sim_seconds=round(res.seconds, 2), fault=res.fault)
    except Exception as e:  # noqa: BLE001 - report, then exit non-zero
        log(f"FAILED: {e!r}")
        ep.claim("failed", reason=repr(e)[:300])
        raise
    finally:
        trace = getattr(policy, "trace", [])
        (EPISODE_DIR / "agent_trace.json").write_text(json.dumps({"controller": name, "model": model_name,
                                                                  "chunks": trace}, indent=1))
        io.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
