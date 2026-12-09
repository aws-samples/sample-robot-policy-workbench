"""What a training job, a run or a dataset export cost (design §1.1 F20): one price table for every job kind.

On-demand list prices in eu-west-2 (USD per hour), read from the AWS Price List API on 19 Nov 2026
(``aws pricing get-products``: AmazonSageMaker component Training, AmazonEC2 Linux shared tenancy, AmazonECS Fargate).
They are list prices: no Savings Plans, credits or Spot discounts, no tax. Review them monthly (``PRICES_CHECKED``);
an instance type without a price gives ``None``, never a guess.

Each figure says what it covers, so a page can label it honestly:
  * a SageMaker training stage: billable seconds x the instance's hourly price (SageMaker bills exactly that);
  * a fleet run: the simulation instance's hourly price x the run's wall time, plus the control task (Fargate, or its
    GPU host) and a policy server's GPU host over the same time (an estimate: the instances may start a little later
    than the run and stay up a few minutes after it, until the fleet scales in);
  * a MuJoCo run: the engine's Fargate task x the run's wall time;
  * a dataset export: the Fargate task size x its wall time.

Every call that starts work also gets an **estimate** before it runs (``run_estimate``, ``dataset_estimate``,
``training_estimate``), so a caller with a budget (an AI Researcher, docs/autoresearch-integration-plan.md §5.3) can
reserve it. A run's estimate assumes every episode runs to its timeout: an upper bound.

Dependency-free, like the rest of this package.
"""
from __future__ import annotations

from typing import Any

REGION = "eu-west-2"
PRICES_CHECKED = "2026-11-19"

# SageMaker training, per instance-hour
SAGEMAKER_TRAINING = {
    "ml.g7e.2xlarge": 7.3066375, "ml.g7e.4xlarge": 8.6863125, "ml.g7e.8xlarge": 11.4456625, "ml.g7e.12xlarge": 18.00215, "ml.g7e.24xlarge": 36.0043,
    "ml.g5.2xlarge": 1.92, "ml.g5.4xlarge": 2.58, "ml.g5.8xlarge": 3.88, "ml.g6.4xlarge": 2.10, "ml.g6.12xlarge": 7.302, "ml.g5.12xlarge": 9.0,
    "ml.m5.4xlarge": 1.066,
}
# EC2 on-demand (the fleet's simulation and control GPU hosts), per instance-hour
EC2 = {
    "g4dn.xlarge": 0.615, "g4dn.2xlarge": 0.88, "g4dn.4xlarge": 1.409, "g5.xlarge": 1.277, "g5.2xlarge": 1.53849,
    "g6.xlarge": 1.0216, "g6.2xlarge": 1.24095,
}
# Fargate (x86), per vCPU-hour and per GB-hour
FARGATE = {"vcpu_h": 0.04656, "gb_h": 0.00511, "arm_vcpu_h": 0.03725, "arm_gb_h": 0.00409}
DATASET_TASK = {"vcpu": 4, "gb": 16}            # fleet_stack.py: DatasetTask (cpu 4096, memory 16384)
MUJOCO_TASK = {"vcpu": 2, "gb": 8}              # fleet_stack.py: MujocoEngineTask (cpu 2048, memory 8192)
MUJOCO_VLA_TASK = {"vcpu": 8, "gb": 16}         # the same task for a LeRobot model inferring on the CPU (RunTask override)


def hourly(instance_type: str | None) -> float | None:
    if not instance_type:
        return None
    return SAGEMAKER_TRAINING.get(instance_type) if instance_type.startswith("ml.") else EC2.get(instance_type)


def usd(instance_type: str | None, seconds: float | None) -> float | None:
    """Cost of ``seconds`` on one instance, rounded to cents; None if the price or the time is unknown."""
    rate = hourly(instance_type)
    if rate is None or seconds is None:
        return None
    return round(rate * max(0.0, float(seconds)) / 3600.0, 2)


def fargate_usd(vcpu: float, gb: float, seconds: float | None, *, arm: bool = False) -> float | None:
    if seconds is None:
        return None
    v, g = (FARGATE["arm_vcpu_h"], FARGATE["arm_gb_h"]) if arm else (FARGATE["vcpu_h"], FARGATE["gb_h"])
    return round((vcpu * v + gb * g) * max(0.0, float(seconds)) / 3600.0, 2)


def _basis(what: str) -> dict[str, Any]:
    return {"basis": what, "currency": "USD", "region": REGION, "pricesChecked": PRICES_CHECKED}


def training_cost(training: dict[str, Any]) -> dict[str, Any] | None:
    """Per-stage and total cost of a training job from its stages' billable seconds (only finished stages are billed
    in the record; a running stage shows its elapsed estimate under ``runningUsd``)."""
    stages = training.get("stages") or {}
    per: dict[str, Any] = {}
    total, unknown, saved = 0.0, False, 0.0
    for name, s in stages.items():
        inst = s.get("instanceType") or (training.get("hubInstanceType") if name == "stage" else None) \
            or ("ml.m5.4xlarge" if name == "stage" else training.get("instanceType"))
        secs = s.get("billableSeconds")
        cost = usd(inst, secs)
        attempts = [a for a in s.get("attempts") or [] if a.get("billableSeconds")]
        extra = sum(usd(a.get("instanceType"), a.get("billableSeconds")) or 0.0 for a in attempts)
        if cost is None and secs is not None:
            unknown = True
        per[name] = {"instanceType": inst, "billableSeconds": secs, "usd": None if cost is None else round(cost + extra, 2),
                     "hourlyUsd": hourly(inst)}
        # managed Spot: SageMaker bills fewer seconds than the job trained (savings = 1 - billable / training)
        tsecs = s.get("trainingSeconds")
        if training.get("spot") and cost is not None and tsecs and secs is not None and tsecs > secs:
            per[name].update(trainingSeconds=tsecs, onDemandUsd=round((usd(inst, tsecs) or 0.0) + extra, 2),
                             spotSavingsPct=round(100 * (1 - secs / tsecs)))
            saved += (usd(inst, tsecs) or 0.0) - cost
        total += (cost or 0.0) + extra
    if not per:
        return None
    return {**_basis("SageMaker billable seconds x on-demand instance price"), "stages": per,
            "usd": round(total, 2), "partial": unknown, **({"spotSavingsUsd": round(saved, 2)} if saved > 0 else {})}


CONTROL_GPU = "g4dn.xlarge"                     # fleet_stack.py: the control GPU capacity (GPU control tasks, policy servers)
POLICY_SERVER_GPU = CONTROL_GPU


def control_usd(control: dict[str, Any] | None, seconds: float | None) -> float | None:
    """The control task over ``seconds``: ``control`` is ``{"family": cpu | arm64 | gpu, "vcpu", "memory_mib"}``."""
    if not control or seconds is None:
        return None
    if control.get("family") == "gpu":
        return usd(CONTROL_GPU, seconds)
    return fargate_usd(float(control.get("vcpu") or 4), float(control.get("memory_mib") or 8192) / 1024, seconds,
                       arm=control.get("family") == "arm64")


def run_cost(header: dict[str, Any], *, seconds: float | None, control: dict[str, Any] | None = None,
             policy_server: bool = False) -> dict[str, Any] | None:
    params = header.get("params") or {}
    if params.get("ENGINE") == "mujoco" and params.get("ENGINE_HOST") == "gpu":
        # the engine's GPU task takes most of a control GPU instance: the instance's price
        cost = usd(CONTROL_GPU, seconds)
        if cost is None:
            return None
        return {**_basis(f"MuJoCo engine on the control GPU capacity: {CONTROL_GPU} on-demand price x run wall time"),
                "instanceType": CONTROL_GPU, "seconds": round(seconds or 0), "hourlyUsd": hourly(CONTROL_GPU), "usd": cost}
    if params.get("ENGINE") == "mujoco":
        size = MUJOCO_VLA_TASK if header.get("model") and not header.get("component") else MUJOCO_TASK
        cost = fargate_usd(size["vcpu"], size["gb"], seconds)
        if cost is None:
            return None
        return {**_basis(f"MuJoCo engine: Fargate {size['vcpu']} vCPU / {size['gb']} GB x run wall time"),
                "seconds": round(seconds or 0), "usd": cost}
    inst = header.get("instanceType")
    cost = usd(inst, seconds)
    if cost is None:
        return None
    parts = {"simulation": cost}
    ctl = control_usd(control, seconds)
    if ctl is not None:
        parts["control"] = ctl
    if policy_server:
        parts["policyServer"] = usd(POLICY_SERVER_GPU, seconds) or 0.0
    what = " + ".join(["simulation instance"] + (["control task"] if "control" in parts else [])
                      + (["policy server"] if policy_server else []))
    return {**_basis(f"{what}: on-demand price x run wall time (estimate)"), "instanceType": inst,
            "seconds": round(seconds or 0), "hourlyUsd": hourly(inst), "parts": parts,
            "usd": round(sum(parts.values()), 2)}


ISAAC_STARTUP_S, MUJOCO_STARTUP_S = 900.0, 120.0     # launch to first episode: GPU instance and image pull; Fargate start
MUJOCO_GPU_STARTUP_S = 600.0                          # the MuJoCo engine on a GPU control instance (cold: ~5 min)
ISAAC_RTF = {"manipulation": 0.38, "navigation": 0.4}  # slowest measured real-time factors, g4dn.2xlarge (design §3.8)
EPISODE_OVERHEAD_S = 20.0                             # reset, settle and scoring between episodes


def run_estimate(*, episodes: int, timeout_s: float, kind: str, engine: str = "isaac", instance_type: str | None = None,
                 control: dict[str, Any] | None = None, policy_server: bool = False,
                 mujoco_rtf: float = 1.0, vla: bool = False, engine_host: str | None = None) -> dict[str, Any] | None:
    """An upper estimate of a run before it starts: every episode runs to its timeout."""
    if engine == "mujoco":
        # a GPU instance may have to launch and pull the control image (measured 5 min cold, 40 s warm)
        start = MUJOCO_GPU_STARTUP_S if engine_host == "gpu" else MUJOCO_STARTUP_S
        secs = start + episodes * (timeout_s / max(mujoco_rtf, 1e-3) + EPISODE_OVERHEAD_S)
        params = {"ENGINE": "mujoco", **({"ENGINE_HOST": engine_host} if engine_host else {})}
        out = run_cost({"params": params, "model": "vla" if vla else None}, seconds=secs)
    else:
        secs = ISAAC_STARTUP_S + episodes * (timeout_s / ISAAC_RTF.get(kind, 0.5) + EPISODE_OVERHEAD_S)
        out = run_cost({"instanceType": instance_type}, seconds=secs, control=control, policy_server=policy_server)
    if out is None:
        return None
    return {**out, "basis": f"upper estimate, every episode to its {timeout_s:g} s timeout; {out['basis']}"}


DATASET_STARTUP_S, DATASET_EPISODE_S, HUB_BYTES_PER_S = 120.0, 5.0, 50e6     # measured: 121 episodes in 9 min


def dataset_estimate(*, episodes: int | None = None, hub_bytes: int | None = None) -> dict[str, Any] | None:
    secs = DATASET_STARTUP_S + (episodes or 0) * DATASET_EPISODE_S + (hub_bytes or 0) / HUB_BYTES_PER_S
    out = dataset_cost(secs)
    return None if out is None else {**out, "basis": f"estimate; {out['basis']}"}


def training_estimate(*, instance_type: str | None, hours: float | None, stage_hours: float = 0.0) -> dict[str, Any] | None:
    """A training job before it runs: its estimated hours on the instance, plus the base-weights staging stage."""
    if hours is None:
        return None
    train = usd(instance_type, hours * 3600)
    if train is None:
        return None
    stage = usd("ml.m5.4xlarge", stage_hours * 3600) or 0.0
    return {**_basis("estimate: estimated hours x on-demand instance price"), "instanceType": instance_type,
            "hours": round(hours, 2), "usd": round(train + stage, 2)}


def dataset_cost(seconds: float | None) -> dict[str, Any] | None:
    cost = fargate_usd(DATASET_TASK["vcpu"], DATASET_TASK["gb"], seconds)
    if cost is None:
        return None
    return {**_basis(f"Fargate {DATASET_TASK['vcpu']} vCPU / {DATASET_TASK['gb']} GB x wall time"),
            "seconds": round(seconds or 0), "usd": cost}
