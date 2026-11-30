"""Runtime configuration of the simulator container, from environment variables (set by ECS / compose)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class SimConfig:
    packages_dir: Path
    robot: str
    scene: str
    robot_domain: int          # plane 1: robot I/O graph (the control container joins this one)
    sim_control_domain: int    # plane 2: simulation_interfaces services (runner only)
    trace_dir: Path            # plane 3: ground truth, mounted by sim + runner only
    health_port: int
    rtf: float                 # target real-time factor (1.0 = paced to wall clock)
    spawn: str | None          # scene spawn name for the initial pose
    observer_hz: float
    log_every_s: float

    @staticmethod
    def from_env() -> "SimConfig":
        return SimConfig(
            packages_dir=Path(os.environ.get("PACKAGES_DIR", "/packages")),
            robot=os.environ.get("ROBOT", "rover"),
            scene=os.environ.get("SCENE", "warehouse_demo"),
            robot_domain=int(os.environ.get("ROS_DOMAIN_ID", "0")),
            sim_control_domain=int(os.environ.get("SIM_CONTROL_DOMAIN_ID", "77")),
            trace_dir=Path(os.environ.get("TRACE_DIR", "/trace")),
            health_port=int(os.environ.get("SIM_HEALTH_PORT", "8081")),
            rtf=_f("SIM_RTF", 1.0),
            spawn=os.environ.get("SPAWN") or None,
            observer_hz=_f("OBSERVER_HZ", 10.0),
            log_every_s=_f("SIM_LOG_EVERY_S", 15.0),
        )
