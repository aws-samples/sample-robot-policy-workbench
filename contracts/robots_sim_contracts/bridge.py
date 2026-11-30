"""Plane 1 across hosts: the zenoh-bridge-ros2dds configuration of a robot's contract (design §3.8).

A robot's ROS 2 graph and its control stack's are separate DDS graphs (each on its own host's loopback, or on two
domains of one host). One bridge sits next to each and they connect over Zenoh (TCP). The bridges route exactly
the robot I/O contract (``contract.yaml: robot_io``) and nothing else:

    side "robot"    (next to the simulator's robot driver, or a real robot's)
        publishers       provides   (/clock, /odom, /tf, joint states, sensors: robot -> control)
        subscribers      consumes   (/cmd_vel, joint trajectories: control -> robot)
        service_servers  services   (/<ns>/estop, /<ns>/estop_reset)
    side "control"  (next to the control stack): the mirror image
        publishers       consumes,  subscribers  provides,  service_clients  services

Anything outside the contract (ground truth, simulator control, Nav2 internals, an agent's own topics) cannot cross:
the allow-list is the contract, enforced by the network path itself. Discovery stays on each side's loopback
(``ros_automatic_discovery_range: LOCALHOST``) and Zenoh scouting is off, so a bridge only ever talks to the peer it is configured for;
a per-run user and password (``transport.auth.usrpwd``) keep any other run's control stack from joining.

``bridge_config`` is dependency-free (plain dicts, written as JSON = valid JSON5). ``python -m
robots_sim_contracts.bridge`` is the launcher (robot side: its own container next to the simulator; control side: a
child process of the control supervisor), configured by the environment:

    BRIDGE_SIDE       robot | control
    ROBOT             the robot package whose contract.yaml is the allow-list (in PACKAGES_DIR)
    ROS_DOMAIN_ID     the DDS domain of this side's graph
    BRIDGE_LISTEN     e.g. tcp/0.0.0.0:7447 (robot side)       BRIDGE_CONNECT   e.g. tcp/10.0.1.7:7447 (comma-separated)
    BRIDGE_USER / BRIDGE_PASSWORD   per-run credentials (both sides; the listening side accepts only these)
    BRIDGE_BIN        the zenoh-bridge-ros2dds binary (default: on PATH)
    BRIDGE_DISCOVERY_RANGE   LOCALHOST (default) | SUBNET (default with DDS_PROFILE=lan: a robot driver on the LAN)
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

SIDES = ("robot", "control")
DISCOVERY_RANGES = ("LOCALHOST", "SUBNET", "SYSTEM_DEFAULT")
DEFAULT_PORT = 7447
BRIDGE_BIN = "zenoh-bridge-ros2dds"
# the bridge's own default ROS distro is iron, whose discovery-info type differs: say which one the graph runs
ROS_DISTRO = "jazzy"


def _exact(names: list[str]) -> list[str]:
    """Bridge allow entries are regular expressions matching the whole interface name."""
    return [re.escape(n) for n in sorted(set(names))]


def contract_interfaces(contract: dict[str, Any]) -> dict[str, list[str]]:
    io = contract.get("robot_io") or {}
    return {k: [x["name"] for x in io.get(k) or []] for k in ("provides", "consumes", "services")}


def allow_list(contract: dict[str, Any], side: str) -> dict[str, list[str]]:
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}")
    io = contract_interfaces(contract)
    robot = side == "robot"
    return {
        "publishers": _exact(io["provides"] if robot else io["consumes"]),
        "subscribers": _exact(io["consumes"] if robot else io["provides"]),
        "service_servers": _exact(io["services"]) if robot else [],
        "service_clients": [] if robot else _exact(io["services"]),
        "action_servers": [],
        "action_clients": [],
    }


def bridge_config(contract: dict[str, Any], side: str, *, domain: int, listen: str | None = None,
                  connect: list[str] | None = None, user: str | None = None, password: str | None = None,
                  dictionary_file: str | None = None, namespace: str = "/",
                  discovery_range: str = "LOCALHOST") -> dict[str, Any]:
    """The bridge's whole configuration for one side.

    The robot side normally listens (``listen="tcp/0.0.0.0:7447"``) and the control side connects
    (``connect=["tcp/<robot host>:7447"]``); either can instead connect to a Zenoh router (remote robots, edge).
    ``discovery_range`` is where the bridge looks for ROS nodes: ``LOCALHOST`` (this host: the simulator, or a
    robot whose driver runs next to the bridge) or ``SUBNET`` (a robot driver elsewhere on the robot's LAN)."""
    if discovery_range not in DISCOVERY_RANGES:
        raise ValueError(f"discovery_range must be one of {DISCOVERY_RANGES}")
    cfg: dict[str, Any] = {
        "plugins": {"ros2dds": {
            "nodename": f"robots_sim_bridge_{side}",
            "namespace": namespace,
            "domain": int(domain),
            # discovery on this host only (ROS 2 Iron+: supersedes ros_localhost_only); our CycloneDDS profile also pins
            # every participant, the bridge's included, to loopback
            "ros_automatic_discovery_range": discovery_range,
            "allow": allow_list(contract, side),
            # the cameras dominate: never let them hold back commands and clocks on a congested link
            "pub_priorities": [r".*/image_raw/compressed=6", r"/clock=2:express", r"/cmd_vel=1:express",
                               r".*/joint_trajectory=1:express", r".*/joint_states=3"],
            "reliable_routes_blocking": False,
        }},
        "mode": "router" if listen else "client",
        "scouting": {"multicast": {"enabled": False}, "gossip": {"enabled": False}},
        # a control side may start before its robot (or outlive a robot-side restart): keep retrying, never exit
        "connect": {"endpoints": list(connect or []), "timeout_ms": -1, "exit_on_failure": False,
                    "retry": {"period_init_ms": 500, "period_max_ms": 4000, "period_increase_factor": 2}},
        "listen": {"endpoints": [listen] if listen else []},
        # camera frames (640 x 480 JPEG at quality 95: up to about 300 kB, several 64 kB fragments) at the lowest
        # priority: Zenoh's default of 2 batches per priority queue and 50 ms for a fragmented message dropped every
        # frame of an SO-101 wrist camera close to the textured table on a Fargate control task (28 of 30 episodes
        # of a SimVLA run), while the smaller front frames got through. 16 batches (the maximum) give
        # the queue room for a few whole frames; the receiver's buffer is sized for them too
        "transport": {"link": {
            "tx": {"queue": {"size": {"control": 2, "real_time": 2, "interactive_high": 2, "interactive_low": 2,
                                      "data_high": 2, "data": 4, "data_low": 16, "background": 2},
                             "congestion_control": {"drop": {"wait_before_drop": 1000,
                                                             "max_wait_before_drop_fragments": 200000}}}},
            "rx": {"buffer_size": 4 * 1024 * 1024}}},
    }
    if user and password:
        auth: dict[str, Any] = {"user": user, "password": password}
        if dictionary_file:                 # the listening side checks peers against it
            auth["dictionary_file"] = dictionary_file
        cfg["transport"]["auth"] = {"usrpwd": auth}
    return cfg


def write_bridge_files(contract: dict[str, Any], side: str, env: dict[str, str], work: Path) -> Path:
    """Write one side's configuration (and, for a listening side with credentials, its peers dictionary) into
    ``work`` (mode 0600: they hold the run's bridge password) and return the configuration's path."""
    work.mkdir(parents=True, exist_ok=True)
    listen = env.get("BRIDGE_LISTEN") or None
    connect = [e.strip() for e in (env.get("BRIDGE_CONNECT") or "").split(",") if e.strip()]
    if not listen and not connect:
        raise ValueError("bridge: set BRIDGE_LISTEN (robot side, normally) or BRIDGE_CONNECT")
    user, password = env.get("BRIDGE_USER") or None, env.get("BRIDGE_PASSWORD") or None
    if bool(user) != bool(password):
        raise ValueError("bridge: BRIDGE_USER and BRIDGE_PASSWORD go together")
    if user and ":" in user:
        raise ValueError("bridge: BRIDGE_USER must not contain ':'")
    dictionary = None
    if listen and user:
        dictionary = work / f"bridge-{side}.users"
        _write_private(dictionary, f"{user}:{password}\n")
    cfg = bridge_config(contract, side, domain=int(env.get("ROS_DOMAIN_ID") or 0), listen=listen, connect=connect,
                        user=user, password=password, dictionary_file=str(dictionary) if dictionary else None,
                        discovery_range=discovery_range(env))
    path = work / f"bridge-{side}.json5"
    _write_private(path, json.dumps(cfg, indent=1))
    return path


def discovery_range(env: dict[str, str]) -> str:
    """BRIDGE_DISCOVERY_RANGE, else SUBNET with the LAN DDS profile (DDS_PROFILE=lan), else LOCALHOST."""
    v = (env.get("BRIDGE_DISCOVERY_RANGE") or ("SUBNET" if env.get("DDS_PROFILE") == "lan" else "LOCALHOST")).upper()
    if v not in DISCOVERY_RANGES:
        raise ValueError(f"bridge: BRIDGE_DISCOVERY_RANGE must be one of {DISCOVERY_RANGES}")
    return v


def _write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def bridge_env(env: dict[str, str]) -> dict[str, str]:
    """The bridge's environment. Its start-up dump of the whole Zenoh configuration (target zenoh_bridge_ros2dds,
    INFO) includes the bridge password: always held back, whatever RUST_LOG asks for."""
    log = ",".join(x for x in [env.get("RUST_LOG") or "info", "zenoh_bridge_ros2dds=warn"] if x)
    return {**env, "ROS_DISTRO": env.get("ROS_DISTRO") or ROS_DISTRO, "RUST_LOG": log, "NO_COLOR": "1"}


def main() -> int:
    from .packages import load_robot

    env = dict(os.environ)
    side = env.get("BRIDGE_SIDE", "robot")
    if side not in SIDES:
        raise SystemExit(f"bridge: BRIDGE_SIDE must be one of {SIDES}")
    robot = load_robot(env["ROBOT"], Path(env.get("PACKAGES_DIR", "/packages")))
    path = write_bridge_files(robot.contract, side, env, Path(env.get("BRIDGE_WORK_DIR", "/tmp/robots-sim-bridge")))
    a = allow_list(robot.contract, side)
    print(f"[bridge] {side} side of {robot.name}: domain {env.get('ROS_DOMAIN_ID') or 0}, "
          f"listen={env.get('BRIDGE_LISTEN') or '-'} connect={env.get('BRIDGE_CONNECT') or '-'} "
          f"auth={'on' if env.get('BRIDGE_USER') else 'off'}; routes {len(a['publishers'])} out, "
          f"{len(a['subscribers'])} in, {len(a['service_servers']) + len(a['service_clients'])} services", flush=True)
    binary = env.get("BRIDGE_BIN") or BRIDGE_BIN
    os.execvpe(binary, [binary, "-c", str(path)], bridge_env(env))
    return 1        # not reached


if __name__ == "__main__":
    sys.exit(main())
