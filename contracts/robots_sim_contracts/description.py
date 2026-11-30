"""A robot package as a strands-robots ``Description``: the URDF the library reads its joints and limits from.

``strands_robots.Robot`` takes a registry name or a model file. A robot package has no model file the library can read
(its asset is a USD for Isaac Sim), so the package's own facts are written as a minimal URDF: one revolute joint per
entry of ``base.joints``, in order, with the limits of ``base.motor_units`` (``joint_deg``) or of
``base.joint_limits_deg``, else a full turn. Links carry no geometry: the library needs names, order and limits, and
the simulator owns the body.
"""
from __future__ import annotations

import math
from typing import Any


def joint_limits_rad(doc: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Each arm joint's (lower, upper) in radians."""
    base = doc["base"]
    deg: dict[str, Any] = {}
    for j, v in (base.get("motor_units") or {}).items():
        deg[j] = v["joint_deg"]
    for j, v in (base.get("joint_limits_deg") or {}).items():
        deg[j] = v
    out = {}
    for j in base["joints"]:
        lo, hi = deg.get(j, (-180.0, 180.0))
        out[j] = (math.radians(float(lo)), math.radians(float(hi)))
    return out


def urdf_from_robot(doc: dict[str, Any]) -> str:
    """The URDF text of a fixed-base arm package (``base.type: arm``)."""
    base = doc["base"]
    if base.get("type") != "arm":
        raise ValueError(f"robot {doc.get('name')}: a strands-robots Description is written for arms; "
                         f"{base.get('type')} bases are driven by control stacks")
    joints = list(base["joints"])
    limits = joint_limits_rad(doc)
    drive = base.get("drive") or {}
    effort, velocity = float(drive.get("max_effort", 10.0)), float(drive.get("max_velocity", 10.0))
    parts = [f'<robot name="{doc["name"]}">', '  <link name="base"/>']
    for i, j in enumerate(joints):
        parent = "base" if i == 0 else f"link_{joints[i - 1]}"
        parts.append(f'  <link name="link_{j}"/>')
        lo, hi = limits[j]
        parts.append(
            f'  <joint name="{j}" type="revolute"><parent link="{parent}"/><child link="link_{j}"/>'
            f'<axis xyz="0 0 1"/><limit lower="{lo:.6f}" upper="{hi:.6f}" effort="{effort}" velocity="{velocity}"/></joint>')
    parts.append("</robot>")
    return "\n".join(parts) + "\n"
