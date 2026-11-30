"""Contract audits.

* runtime: given the live ROS graph as seen from the control container (topic and service names), check that
  every topic the robot package says it provides is there, and that nothing matches the deny patterns
  (ground truth / simulator control must not be reachable from the controller's graph).
* static: scan a controller's source for imports and strings that would let it bypass the contract.
"""
from __future__ import annotations

import re
from pathlib import Path

from .packages import Robot

FORBIDDEN_SOURCE = [
    (r"\bimport\s+(omni|isaacsim|pxr|carb)\b|\bfrom\s+(omni|isaacsim|pxr|carb)\b", "simulator API import"),
    (r"simulation_interfaces", "simulator control interface"),
    (r"events\.jsonl|/trace\b|TRACE_DIR", "ground-truth trace access"),
    (r"ROS_DOMAIN_ID\s*=|domain_id\s*=", "switching ROS domain"),
    (r"boto3\.client\(\s*['\"](dynamodb|ecs)['\"]", "orchestration back-channel"),
]


def switched_off_topics(robot: Robot, sensors_off: set[str] | None = None) -> set[str]:
    """The topics of the sensors a run switches off (run parameter SENSORS_OFF): not expected on the graph."""
    if sensors_off is None:
        import os

        sensors_off = {x.strip() for x in os.environ.get("SENSORS_OFF", "").split(",") if x.strip()}
    s = robot.doc.get("sensors") or {}
    out = set()
    for key in ("lidar", "lidar3d"):
        if s.get(key) and s[key].get("name", key) in sensors_off:
            out.add(s[key].get("topic"))
    return out


def runtime_audit(robot: Robot, topics: list[str], services: list[str], sensors_off: set[str] | None = None) -> dict:
    present = set(topics)
    off = switched_off_topics(robot, sensors_off)
    missing = [t["name"] for t in robot.provided_topics() if t["name"] not in present and t["name"] not in off]
    deny = [re.compile(p) for p in robot.contract.get("controller", {}).get("deny_patterns", [])]
    leaked = sorted({n for n in list(topics) + list(services) for d in deny if d.search(n)})
    missing_srv = [s["name"] for s in robot.services() if s["name"] not in set(services)]
    return {"ok": not missing and not leaked and not missing_srv, "missing_topics": missing,
            "missing_services": missing_srv, "forbidden_visible": leaked}


def static_audit(source_dir: Path) -> dict:
    findings = []
    for f in sorted(Path(source_dir).rglob("*.py")):
        text = f.read_text(errors="replace")
        for pattern, why in FORBIDDEN_SOURCE:
            for m in re.finditer(pattern, text):
                line = text.count("\n", 0, m.start()) + 1
                findings.append({"file": str(f.name), "line": line, "match": m.group(0), "why": why})
    return {"ok": not findings, "findings": findings}
