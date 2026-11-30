"""Where a control stack runs (design §3.8): the control host families and a stack's choice among them.

A control stack's package says what it needs (``controller.yaml``)::

    host:
      family: cpu | gpu        # default: gpu for a stack that needs one (requires: [gpu], runtime: vla), else cpu
      memory_mib: 4096         # what the stack needs at most (checked against the family)
      gpu_memory_gb: 2         # gpu family only

and the runner starts one control task of that family per run, next to (not inside) the simulation task:

    cpu     ECS on Fargate, 4 vCPU / 8 GiB, the CPU-only control image (no PyTorch)
    gpu     ECS on its own GPU capacity provider (g4dn.xlarge first: 1 T4 with 16 GB), the full control image
    arm64   ECS on Fargate Graviton, 4 vCPU / 8 GiB, the CPU-only control image built for arm64 (the image an
            edge device runs, design §3.8); never a stack's default, chosen per run (param CONTROL_HOST)

Dependency-free: the fleet stack, the runner, the validator and the API all read these numbers from here.
"""
from __future__ import annotations

from typing import Any

FAMILIES: dict[str, dict[str, Any]] = {
    "cpu": {"label": "CPU (Fargate)", "image": "control-cpu", "arch": "amd64", "vcpu": 4, "memory_mib": 8192,
            "gpu_memory_gb": 0, "runtimes": ["default", "policy"]},
    "gpu": {"label": "GPU (g4dn.xlarge)", "image": "control", "arch": "amd64", "vcpu": 4, "memory_mib": 14336,
            "gpu_memory_gb": 16, "runtimes": ["default", "policy", "vla"]},
    "arm64": {"label": "CPU arm64 (Fargate Graviton)", "image": "control-cpu", "arch": "arm64", "vcpu": 4,
              "memory_mib": 8192, "gpu_memory_gb": 0, "runtimes": ["default", "policy"]},
}
TASK_FAMILY = "robots-sim-control-{family}"        # the ECS task definition family of each host family


def needs_gpu(doc: dict[str, Any]) -> bool:
    return "gpu" in (doc.get("requires") or []) or doc.get("runtime") == "vla"


def control_host(doc: dict[str, Any], family: str | None = None) -> dict[str, Any]:
    """The host a control stack (its ``controller.yaml``) runs on: {family, memory_mib, gpu_memory_gb, ...family};
    ``family`` overrides the stack's own choice (a run's CONTROL_HOST)."""
    host = dict(doc.get("host") or {})
    family = str(family or host.get("family") or ("gpu" if needs_gpu(doc) else "cpu"))
    if family not in FAMILIES:
        raise ValueError(f"host.family {family!r}: must be one of {sorted(FAMILIES)}")
    f = FAMILIES[family]
    return {"family": family, "label": f["label"], "arch": f["arch"], "taskFamily": TASK_FAMILY.format(family=family),
            "memory_mib": int(host.get("memory_mib") or 0), "gpu_memory_gb": float(host.get("gpu_memory_gb") or 0)}


def host_problems(doc: dict[str, Any], family: str | None = None) -> list[str]:
    """What is wrong with a stack's host choice, or with running it on ``family`` instead (empty: it fits)."""
    try:
        h = control_host(doc, family)
    except (TypeError, ValueError) as e:
        return [str(e)]
    f = FAMILIES[h["family"]]
    out = []
    if needs_gpu(doc) and not f["gpu_memory_gb"]:
        out.append(f"the stack needs a GPU (requires: [gpu] or runtime: vla) but host.family is {h['family']!r}")
    if str(doc.get("runtime", "default")) not in f["runtimes"]:
        out.append(f"runtime {doc.get('runtime')!r} is not in the {h['family']} control image ({f['runtimes']})")
    if h["memory_mib"] > f["memory_mib"]:
        out.append(f"host.memory_mib {h['memory_mib']} exceeds the {h['family']} family's {f['memory_mib']} MiB")
    if h["gpu_memory_gb"] > f["gpu_memory_gb"]:
        out.append(f"host.gpu_memory_gb {h['gpu_memory_gb']:g} exceeds the {h['family']} family's "
                   f"{f['gpu_memory_gb']} GB")
    return out
