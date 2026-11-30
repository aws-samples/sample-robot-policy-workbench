"""The launch timeline of a run: what has to happen before (and while) episodes run, each step with its status,
what it is doing right now, when it started and finished, and how long it usually takes.

    1 capacity   a GPU instance for the task (ECS managed scaling starts one when none is free)
    2 images     the container images on that instance (cached after the first run on it)
    3 packages   the init container fetches the robot, scene, task and control-stack packages
    4 simulator  Isaac Sim boots: Kit, the scene, the robot and sensors, ROS 2, physics, first frames
    5 control    the control stack in its own task (CPU: Fargate; GPU: its own instance, design §3.8): image,
                 packages, ROS 2, the bridge to the robot, Nav2 (lifecycle nodes, localisation) or the arm's joint states
    6 audit      the robot contract: live ROS graph and controller code (fail-closed)
    7 episodes   reset -> control stack starts (a VLA loads its model) -> running -> scoring + upload, per episode

Pure: built from facts other parts record — the run header (API, runner: phase timestamps, ``ecsTimes`` from the
task's own metadata, live ``simStatus`` / ``controlStatus`` / ``episodeStatus``) and, while the task has not
started yet, a live ECS DescribeTasks / DescribeClusters. Recomputed on every read; nothing here is stored.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Any

TERMINAL = {"succeeded", "failed", "cancelled"}

TYPICAL = {
    "capacity": "seconds with an idle GPU instance; ≈5 min to start one",
    "images": "seconds when cached on the instance; a few minutes on a fresh one (≈12 GB)",
    "packages": "a few seconds to a minute",
    "simulator": "≈1–2 min; about a minute more on a fresh instance (RTX shader compilation)",
    "control": "≈1–2 min on Fargate, in parallel with the simulator; a GPU stack ≈5–8 min more when its instance "
               "has to start",
    "audit": "a few seconds",
    "episodes": "the task's simulated time per episode, divided by the real-time factor",
}


def iso(v: Any) -> str | None:
    """Normalise ECS / metadata timestamps (datetime, or ISO with nanoseconds / offsets) to ``YYYY-MM-DDTHH:MM:SSZ``."""
    if v is None or v == "":
        return None
    if isinstance(v, datetime):
        return v.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    s = str(v).strip()
    if s.startswith("0001-"):                                 # Go's zero time in ECS task metadata: "not yet"
        return None
    head = s[:19]
    try:
        dt = datetime.strptime(head, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None
    rest = s[19:].split(".", 1)[-1] if s[19:20] == "." else s[19:]
    for sign in ("+", "-"):
        if sign in rest:                                      # an explicit offset: convert to UTC
            off = rest[rest.index(sign):].replace(":", "")
            try:
                dt = datetime.strptime(head + off, "%Y-%m-%dT%H:%M:%S%z").astimezone(timezone.utc).replace(tzinfo=None)
            except ValueError:
                pass
            break
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _secs(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return (datetime.strptime(b, fmt) - datetime.strptime(a, fmt)).total_seconds()


def _since(ts: str | None, now: float) -> float | None:
    if not ts:
        return None
    return now - datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def _mins(s: float | None) -> str:
    if s is None:
        return ""
    s = max(0, int(s))
    return f"{s // 60} min {s % 60:02d} s" if s >= 60 else f"{s} s"


def _step(sid: str, label: str, start: str | None, end: str | None, detail: str | None = None) -> dict[str, Any]:
    return {"id": sid, "label": label, "status": "done" if end else ("active" if start else "pending"),
            "startedAt": start, "finishedAt": end, "detail": detail, "typical": TYPICAL[sid]}


_ICE = re.compile(r"sufficient (\S+) capacity in the Availability Zone you requested \((\S+)\)")


def launch_failure(message: str) -> str:
    """A failed Auto Scaling launch in a few words (EC2's reason)."""
    m = _ICE.search(message or "")
    if m:
        return f"no {m.group(1)} capacity in {m.group(2)}"
    for code in ("InsufficientInstanceCapacity", "VcpuLimitExceeded", "InstanceLimitExceeded", "Unsupported",
                 "InvalidParameter"):
        if code in (message or ""):
            return {"VcpuLimitExceeded": "the account's GPU vCPU quota is reached",
                    "InstanceLimitExceeded": "the account's instance limit is reached"}.get(code, code)
    return (message or "launch failed")[:160]


def _launching_stage(i: dict) -> str:
    if i.get("state", "").startswith("Pending"):
        return "EC2 is starting it"
    if not i.get("registered"):
        return "booting: NVIDIA driver, ECS agent, pre-pulling the simulator image"
    return "registered with ECS; placing the task on it"


def capacity_detail(ecs: dict | None, fleet: dict | None, waited: float | None, capacity_wait_s: float,
                    since: str | None = None, now: float | None = None) -> str:
    """What the fleet is doing to get this run a GPU instance."""
    fleet = fleet or {}
    types = [t for t in fleet.get("instanceTypes") or []]
    insts = fleet.get("instances") or []
    if (ecs or {}).get("lastStatus") not in (None, "PROVISIONING"):
        return "Placed on a GPU instance; preparing the task (network interface, volumes)."
    parts = []
    launching = sorted((i for i in insts if not i.get("busy") and (i.get("state", "").startswith("Pending")
                                                                  or not i.get("registered"))),
                       key=lambda i: i.get("launchedAt") or "", reverse=True)
    idle = [i for i in insts if i.get("registered") and not i.get("busy") and not i.get("state", "").startswith("Pending")]
    if idle:
        i = idle[0]
        parts.append(f"A {i.get('type')} in {i.get('az')} ({i.get('id')}) is free: ECS is placing the task on it.")
    elif launching:
        i = launching[0]
        age = _since(i.get("launchedAt"), time.time() if now is None else now)
        parts.append(f"Launching a {i.get('type')} in {i.get('az')} ({i.get('id')}"
                     + (f", started {_mins(age)} ago" if age is not None else "") + f"): {_launching_stage(i)}.")
    elif insts and all(i.get("busy") for i in insts if i.get("registered")) and any(i.get("registered") for i in insts):
        parts.append(f"All {sum(1 for i in insts if i.get('registered'))} GPU instances are running other simulations "
                     "(one per instance); ECS is asking for another" + (f" ({types[0]} first)" if types else "") + ".")
    elif types:
        parts.append(f"Requesting a GPU instance: {types[0]} first"
                     + (f"; if EC2 has none, {', '.join(types[1:])}" if len(types) > 1 else "") + ".")
    else:
        parts.append("Waiting for a GPU instance for this run.")
    failed = [a for a in fleet.get("activities") or [] if a.get("status") == "Failed" and (not since or (a.get("at") or "") >= since)]
    if failed:
        reasons = list(dict.fromkeys(launch_failure(a.get("message") or a.get("description") or "") for a in failed))
        parts.append(f"Earlier launch attempt{'s' if len(failed) > 1 else ''} failed: {'; '.join(reasons[:3])}"
                     " (Auto Scaling retries, in another zone or with the next instance type).")
    if waited is not None and waited > capacity_wait_s:
        parts.append("This is taking long: EC2 may have no capacity for these instance types in the region right now, "
                     "or the account's GPU quota is reached. ECS keeps trying.")
    return " ".join(parts)


def sim_detail(st: dict | None) -> str:
    if not st:
        return "Starting the simulator container"
    d = st.get("detail") or "Starting Isaac Sim"
    if st.get("stageS") and st.get("stage") not in ("ready", None):
        d += f" — {_mins(st['stageS'])} in this stage"
    if st.get("stage") == "warmup" and st.get("simTime"):
        d += f"; simulated time {float(st['simTime']):.1f} s at {float(st.get('rtf') or 0):.2f}× real time"
    return d


def control_detail(st: dict | None, arm: bool, sim_ready: bool, host: dict | None = None) -> str:
    task = (st or {}).get("task") or {}
    if task and task.get("lastStatus") != "RUNNING" and not (st or {}).get("reachable"):
        where = (host or {}).get("label") or task.get("family") or "its own host"
        state = {"PROVISIONING": f"waiting for a {where} host" + (" (an instance starts if none is free)"
                                                                     if task.get("family") == "gpu" else ""),
                 "PENDING": "downloading the control image" if task.get("pullStartedAt") else "starting",
                 "ACTIVATING": "attaching its network interface"}.get(task.get("lastStatus") or "", "launching")
        if task.get("stoppedReason"):
            return f"The control task stopped: {task['stoppedReason']}"
        return f"Starting the control task on {where}: {state}"
    if not st or not st.get("reachable"):
        return "Starting the control container (ROS 2" + ("" if arm else ", Nav2") + ")"
    if st.get("error"):
        return f"Control stack error: {st['error']}"
    if arm:
        d = ("Receiving the arm's joint states" if st.get("jointStates") else
             "Waiting for the arm's joint states (they start when the simulator is playing)")
    elif not st.get("nav2Running"):
        d = "Launching Nav2"
    elif st.get("nodesTotal") and st.get("nodesActive", 0) < st["nodesTotal"]:
        d = (f"Nav2: {st['nodesActive']} of {st['nodesTotal']} nodes active; waiting for "
             f"{', '.join(st.get('inactive') or [])}")
        if not sim_ready:
            d += " (map, odometry and lidar come from the simulator)"
    elif not st.get("localised"):
        d = "Nav2 active; localising the robot on the map (AMCL needs lidar scans from the simulator)"
    else:
        d = "Nav2 active and the robot localised"
    if not sim_ready:
        d += ". The control stack is checked once the simulator is ready."
    return d


EPISODE_PHASE = {
    "reset": "resetting the world (robot{objects} back to {where})",
    "controller_starting": "starting the control stack ({controller}){vla}",
    "running": "running: {sim} of {timeout} s simulated",
    "stopping": "stopping ({reason})",
    "uploading": "scoring from ground truth and uploading the artefacts",
}


def episode_detail(header: dict, st: dict | None, metrics: dict, arm: bool) -> str:
    done, total = int(metrics.get("done") or 0), int(metrics.get("total") or 0)
    if not st:
        return f"{done} of {total} episodes done"
    if st.get("interactive"):
        if st.get("phase") == "running":
            return f"Chat session running ({_mins(st.get('simS'))} simulated)"
        prefix = "Chat session: "
    else:
        prefix = f"Episode {st.get('index')} of {st.get('total')}: "
    text = EPISODE_PHASE.get(st.get("phase") or "", st.get("phase") or "").format(
        objects=" and the objects" if arm else "", where="their start poses" if arm else "its start pose",
        controller=header.get("controller", ""),
        vla=" — a learned policy loads its model first (≈20 s)" if arm else "",
        sim=_mins(st.get("simS")), timeout=st.get("timeoutS"), reason=st.get("endReason") or "")
    return prefix + text + (f". {done} of {total} done." if total > 1 else "")


def launch_progress(header: dict, metrics: dict | None = None, *, ecs: dict | None = None, fleet: dict | None = None,
                    arm: bool = False, now: float | None = None, capacity_wait_s: float = 25 * 60) -> dict[str, Any]:
    now = time.time() if now is None else now
    metrics = metrics or {}
    status = header.get("status")
    times = header.get("ecsTimes") or {}
    ecs = ecs or {}
    containers = {**(ecs.get("containers") or {}), **(times.get("containers") or {})}
    init = containers.get("init") or {}
    created = iso(header.get("queuedAt") or header.get("createdAt"))
    pull_start = iso(times.get("pullStartedAt") or ecs.get("pullStartedAt"))
    pull_stop = iso(times.get("pullStoppedAt") or ecs.get("pullStoppedAt"))
    runner_start = iso(header.get("startedAt")) if header.get("phase") != "queued" else None
    init_end = iso(init.get("finishedAt")) or runner_start
    sim_ready, ctl_ready = iso(header.get("simReadyAt")), iso(header.get("controlReadyAt"))
    # runs from runners older than the timeline have no controlUpAt: the control stack was up by the contract check
    ctl_up = iso(header.get("controlUpAt")) or ctl_ready
    ep_start = iso(header.get("episodesStartedAt")) or ctl_ready
    finished = iso(header.get("finishedAt")) if status in TERMINAL else None
    started_by_runner = bool(runner_start)

    capacity_end = pull_start or (iso(ecs.get("connectivityAt")) if ecs.get("lastStatus") not in (None, "PROVISIONING")
                                  else None) or runner_start
    params = header.get("params") or {}
    if params.get("ENGINE") == "mujoco":
        steps = _mujoco_steps(header, metrics, ecs, fleet, created, capacity_end, pull_start, pull_stop, runner_start,
                              finished, now, capacity_wait_s, gpu=params.get("ENGINE_HOST") == "gpu")
        return _finish_steps(steps, header, status, finished, now, unknown={"images": not (pull_start and pull_stop)})
    steps = [
        _step("capacity", "GPU instance" + (f": {header['instanceType']}" if header.get("instanceType") else "")
              + (f" ({header['instanceAz']})" if header.get("instanceType") and header.get("instanceAz") else ""),
              created, capacity_end,
              None if capacity_end else capacity_detail(ecs, fleet, _since(created, now), capacity_wait_s, created, now)),
        _step("images", "Container images", pull_start or (capacity_end if started_by_runner else None),
              pull_stop or runner_start,
              "Downloading the simulator (Isaac Sim, ≈11 GB) and runner images onto the instance; "
              "an instance that ran before has them cached"),
        # the init container starts as soon as its own (small) image is pulled, while the simulator's still downloads
        _step("packages", "Robot, scene and task packages",
              iso(init.get("startedAt")) or pull_stop or (runner_start if started_by_runner else None),
              init_end, f"Fetching {header.get('robot')}, {header.get('scene')}, {header.get('task')} and "
                        f"{header.get('controller')} from S3"),
        _step("simulator", "Simulator (Isaac Sim)", runner_start, sim_ready, sim_detail(header.get("simStatus"))),
        _step("control", "Control stack" + (f": {header['controlHost']['label']}" if (header.get("controlHost") or {}).get("label") else "")
              + (f" ({header['controlLink']['controlAz']})" if (header.get("controlLink") or {}).get("controlAz") else ""),
              runner_start, ctl_up,
              control_detail(header.get("controlStatus"), arm, bool(sim_ready), header.get("controlHost"))),
        _step("audit", "Robot contract check", ctl_up, ctl_ready,
              "Checking the live ROS graph and the controller code against the robot contract: every contract topic "
              "present, nothing that exposes ground truth or simulator control"),
        _step("episodes", "Chat session" if header.get("interactive") else "Episodes", ep_start,
              finished if status == "succeeded" else None,
              episode_detail(header, header.get("episodeStatus"), metrics, arm)),
    ]
    if init.get("exitCode") not in (None, 0):
        steps[2].update(status="failed", detail=f"The init container exited with {init['exitCode']}")
    # steps whose times were inferred (runs from older runners: no ecsTimes, no controlUpAt) have no known duration
    unknown = {"images": not (pull_start and pull_stop),
               "packages": not ((iso(init.get("startedAt")) or pull_stop) and iso(init.get("finishedAt"))),
               "audit": not header.get("controlUpAt"), "control": not header.get("controlUpAt")}
    return _finish_steps(steps, header, status, finished, now, unknown)


def _finish_steps(steps: list[dict], header: dict, status: str | None, finished: str | None, now: float,
                  unknown: dict[str, bool]) -> dict[str, Any]:
    """Durations, the failed or stopped step, the current step: the end of every launch timeline."""
    created = iso(header.get("queuedAt") or header.get("createdAt"))
    for s in steps:                                         # durations of finished steps; elapsed of the active one
        if s["status"] == "done" and unknown.get(s["id"]):
            s["durationS"] = None
        elif s["status"] == "done":
            s["durationS"] = _secs(s["startedAt"], s["finishedAt"])
        elif s["status"] == "active":
            s["elapsedS"] = _since(s["startedAt"], now)
    if status in TERMINAL and status != "succeeded":
        reason = header.get("failureReason") or ("Cancelled" if status == "cancelled" else "The run failed")
        broken = next((s for s in steps if s["status"] in ("active", "pending", "failed")), None)
        if broken is not None:
            if broken["status"] != "failed":
                broken["status"] = "failed" if status == "failed" else "stopped"
                broken["detail"] = reason
            broken.pop("elapsedS", None)
            broken["finishedAt"] = finished
            for s in steps[steps.index(broken) + 1:]:
                s.update(status="skipped", detail=None)
                s.pop("elapsedS", None)
    current = next((s for s in steps if s["status"] in ("active", "failed", "stopped")), None)
    instance = {k: header[k] for k in ("instanceType", "instanceId", "instanceAz") if header.get(k)}
    return {"steps": steps, "instance": instance, "elapsedS": _since(created, now) if status not in TERMINAL else _secs(created, finished),
            "current": {k: current[k] for k in ("id", "label", "status", "detail", "elapsedS") if k in current}
            if current else None}


def _mujoco_steps(header: dict, metrics: dict, ecs: dict, fleet: dict | None, created, capacity_end, pull_start,
                  pull_stop, runner_start, finished, now: float, capacity_wait_s: float, *, gpu: bool) -> list[dict]:
    """A MuJoCo run (one engine task, design §5.13): where it runs, its image, the packages, the episodes."""
    status = header.get("status")
    ep_start = iso(header.get("episodesStartedAt")) or (runner_start if header.get("phase") == "episodes" else None)
    host = ("GPU instance" + (f": {header['instanceType']}" if header.get("instanceType") else "")) if gpu else "Fargate task"
    image = ("the control image (CUDA PyTorch, LeRobot, MuJoCo; ≈15 GB) onto the GPU instance; an instance that ran "
             "before has it cached") if gpu else "the MuJoCo engine image (control-mujoco, ≈6 GB) into the Fargate task"
    what = ", ".join(x for x in (header.get("robot"), header.get("scene"), header.get("task")) if x)
    return [
        _step("capacity", host, created, capacity_end,
              None if capacity_end else (capacity_detail(ecs, fleet, _since(created, now), capacity_wait_s, created, now)
                                         if gpu else "Waiting for Fargate to place the task")),
        _step("images", "Engine image", pull_start or capacity_end, pull_stop or runner_start, f"Downloading {image}"),
        _step("packages", "Packages, component and model", runner_start, ep_start,
              f"Fetching {what}, the policy and its weights from S3; loading the scene in MuJoCo"),
        _step("episodes", "Episodes (MuJoCo)", ep_start, finished if status == "succeeded" else None,
              f"{metrics.get('done') or 0} of {metrics.get('total') or header.get('episodes')} episodes scored"
              if ep_start else None),
    ]
