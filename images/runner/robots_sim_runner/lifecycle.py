"""Runner: the episode lifecycle of one run (design §6). Privileged — it alone sees plane 2 and plane 3.

  wait for the simulator (plane-1 driver up, robot ready) and the control stack (Nav2 active, localised)
  contract audit of the control container's live graph -> a violation fails the run (fail-closed)
  for each episode without a verdict:
      plane 2: SetEntityState(robot, start pose)          (articulation-aware teleport + controller/policy reset;
                                                           an arm: joints back to their initial positions)
               SetEntityState(object, pose) per object    (manipulation: the episode's randomised object poses)
      plane 3: open the episode segment in the ground-truth trace
      control: start the episode (AMCL pose, recordings, control stack with the instruction)
      watch:   controller claim | timeout (simulated time) | controller exit | fall | ground-truth success
               (the last only for tasks with success.end_on_success, e.g. LeIsaac's PickOrange terminates on it)
      control: stop; plane 3: close the segment; score from ground truth; upload; report
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

from robots_sim_contracts.dataset import scoring_instance
from robots_sim_contracts.instances import make_instances
from robots_sim_contracts.packages import PackageError, load_robot, load_scene, load_task
from robots_sim_contracts.raster import trajectory_plot
from robots_sim_contracts.replay import apply_replay, replay_key
from robots_sim_contracts.scoring import first_success, score_episode

from .control_task import ControlTask, ControlTaskStopped, own_network, tcp_rtt_ms
from .reporter import HEADER, Reporter, now_iso

SIM = os.environ.get("SIM_HEALTH_URL", "http://127.0.0.1:8081/healthz")
# the control stack's API (design §3.8): in its own task (phase 2: its address is known once that task runs) or, on
# a dev box, wherever CONTROL_URL says; every request carries the run's token
CTL = os.environ.get("CONTROL_URL", "http://127.0.0.1:8082").rstrip("/")
CONTROL_TOKEN = os.environ.get("CONTROL_TOKEN", "")
TRACE = Path(os.environ.get("TRACE_DIR", "/trace"))
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", "/artifacts"))
PACKAGES = Path(os.environ.get("PACKAGES_DIR", "/packages"))
SIM_READY_TIMEOUT_S = float(os.environ.get("SIM_READY_TIMEOUT_S", "2400"))
CONTROL_READY_TIMEOUT_S = float(os.environ.get("CONTROL_READY_TIMEOUT_S", "600"))
TIMEOUT_SCALE = float(os.environ.get("EPISODE_TIMEOUT_SCALE", "1.0"))
CONTROLLER_READY_TIMEOUT_S = float(os.environ.get("CONTROLLER_READY_TIMEOUT_S", "300"))
STOP_TIMEOUT_S = float(os.environ.get("CONTROL_STOP_TIMEOUT_S", "900"))
# a control task on the GPU family may first need an instance (scale from zero) and an 8.6 GB image
CONTROL_TASK_TIMEOUT_S = float(os.environ.get("CONTROL_TASK_TIMEOUT_S", "1800"))


def set_control_url(url: str) -> None:
    global CTL
    CTL = url.rstrip("/")
stop_requested = {"flag": False}


def task_metadata() -> dict | None:
    """This task's ECS task metadata (v4); None outside ECS."""
    uri = os.environ.get("ECS_CONTAINER_METADATA_URI_V4")
    if not uri:
        return None
    try:
        with urllib.request.urlopen(f"{uri}/task", timeout=5) as r:  # noqa: S310 - link-local ECS metadata endpoint
            return json.loads(r.read())
    except (OSError, ValueError):
        return None


def task_timings(meta: dict | None) -> dict | None:
    """When this task's images were pulled and its containers started / finished (ECS task metadata), so the run
    keeps a record of its launch: instance -> image pull -> packages (init) -> sim, control, runner."""
    if not meta:
        return None
    out = {k: meta.get(v) for k, v in (("pullStartedAt", "PullStartedAt"), ("pullStoppedAt", "PullStoppedAt"))
           if meta.get(v)}
    out["containers"] = {c.get("Name"): {k: c.get(v) for k, v in (("startedAt", "StartedAt"), ("finishedAt", "FinishedAt"),
                                                                   ("exitCode", "ExitCode")) if c.get(v) is not None}
                         for c in meta.get("Containers") or [] if c.get("Name")}
    return out


def sim_status(h: dict, elapsed: float) -> dict:
    """What the operator sees of the simulator's start-up (from its /healthz)."""
    return {"stage": h.get("stage"), "detail": h.get("stage_detail") or ("Waiting for the simulator process"
                                                                          if not h.get("stage") else None),
            "stageS": h.get("stage_s"), "simTime": h.get("sim_time"), "rtf": h.get("rtf"), "images": h.get("images"),
            "scans": h.get("scans"), "elapsedS": round(elapsed), "at": now_iso()}


def control_status(h: dict, elapsed: float) -> dict:
    """What the operator sees of the control stack's start-up (from the supervisor's /healthz)."""
    active = h.get("lifecycle_active") or {}
    reachable = bool(h) and "robot" in h          # the supervisor answers (else: still starting, or a refused connection)
    return {"nav2Running": h.get("nav2_running"), "nodesActive": sum(1 for v in active.values() if v),
            "nodesTotal": len(active), "inactive": [k for k, v in active.items() if not v][:12],
            "localised": h.get("localised"), "jointStates": h.get("joint_states"),
            "error": h.get("error") if reachable else None,
            "liveView": h.get("live_view"), "bridge": h.get("bridge"), "reachable": reachable,
            "elapsedS": round(elapsed), "at": now_iso()}


def own_task_arn() -> str | None:
    """This task's ARN from the ECS task metadata endpoint (v4); None outside ECS (docker compose)."""
    if os.environ.get("ECS_TASK_ARN"):
        return os.environ["ECS_TASK_ARN"]
    uri = os.environ.get("ECS_CONTAINER_METADATA_URI_V4")
    if not uri:
        return None
    try:
        with urllib.request.urlopen(f"{uri}/task", timeout=5) as r:  # noqa: S310 - link-local ECS metadata endpoint
            return json.loads(r.read()).get("TaskARN")
    except (OSError, ValueError):
        return None


def log(msg: str) -> None:
    print(f"[runner {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def http(method: str, url: str, body: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    if CONTROL_TOKEN and CTL and url.startswith(CTL + "/"):
        headers["Authorization"] = f"Bearer {CONTROL_TOKEN}"
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - the task's own endpoints
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
        return 0, {"error": repr(e)}


def wait_ready(name: str, url: str, timeout: float, report=None, every_s: float = 5.0, check=None) -> dict:
    """Poll a /healthz until ready; ``report(health, elapsed_s)`` every ``every_s`` (live progress for the operator);
    ``check()`` each round may raise to give up (e.g. the control task stopped)."""
    t0, last_log, last_report = time.time(), 0.0, 0.0
    while time.time() - t0 < timeout and not stop_requested["flag"]:
        if check is not None:
            check()
        code, h = http("GET", url, timeout=10)
        if report is not None and (time.time() - last_report >= every_s or (code == 200 and h.get("ready"))):
            try:
                report(h if code else {}, time.time() - t0)
            except Exception as e:  # noqa: BLE001 - progress is best effort
                log(f"progress report failed: {e!r}")
            last_report = time.time()
        if code == 200 and h.get("ready"):
            log(f"{name} ready after {time.time() - t0:.0f}s: {json.dumps(h)[:300]}")
            return h
        if code == 401:          # retrying cannot help: the run's CONTROL_TOKEN does not match
            raise RuntimeError(f"{name} refused the run's credentials (401)")
        if h.get("error") and code == 503:
            raise RuntimeError(f"{name} reported an error: {h['error']}")
        if time.time() - last_log > 60:
            log(f"waiting for {name} ({time.time() - t0:.0f}s): {code} {json.dumps(h)[:300]}")
            last_log = time.time()
        time.sleep(5)
    if stop_requested["flag"]:
        raise RuntimeError(f"the task was stopped while waiting for the {name}")
    raise TimeoutError(f"{name} did not become ready within {timeout:.0f}s")


def sim_time() -> float | None:
    code, h = http("GET", SIM, timeout=5)
    return h.get("sim_time") if code in (200, 503) else None


def set_marker(episode: str | None, randomisation: dict | None = None) -> None:
    """The ground-truth episode marker (plane 3): the observer segments the trace by it, and the simulator applies the
    episode's randomisation (lights, cameras) from it. The control stack cannot read it."""
    tmp = TRACE / ".episode.json"
    tmp.write_text(json.dumps({"episode": episode, "at": time.time(),
                               **({"randomisation": randomisation} if randomisation else {})}))
    os.replace(tmp, TRACE / "episode.json")


def read_trace(offset: int) -> list[dict]:
    path = TRACE / "events.jsonl"
    if not path.exists():
        return []
    with open(path, "rb") as f:
        f.seek(offset)
        return [json.loads(line) for line in f.read().decode().splitlines() if line.strip()]


def wait_stable(path: Path, timeout: float = 30.0) -> bool:
    """Wait for a file the simulator finishes after the episode's segment closed (it renames it when complete)."""
    end = time.time() + timeout
    while time.time() < end:
        if path.exists():
            return True
        time.sleep(1.0)
    log(f"{path.name}: not written within {timeout:.0f}s (no director footage for this episode)")
    return False


def trace_size() -> int:
    p = TRACE / "events.jsonl"
    return p.stat().st_size if p.exists() else 0


class Run:
    def __init__(self) -> None:
        self.run_id = os.environ["RUN_ID"]
        self.rep = Reporter(self.run_id)
        self.prefix = f"runs/{self.run_id}"
        self.task = load_task(os.environ["TASK"], PACKAGES)
        self.scene = load_scene(os.environ["SCENE"], PACKAGES)
        self.controller = os.environ["CONTROLLER"]
        try:
            self.robot = load_robot(os.environ["ROBOT"], PACKAGES) if os.environ.get("ROBOT") else None
        except PackageError:
            self.robot = None
        self.instances = self.rep.get_json(f"{self.prefix}/instances.json") or make_instances(
            self.task, self.scene, seed=int(os.environ.get("SEED", "0")), count=int(os.environ.get("EPISODES", "1")))
        if os.environ.get("REPLAY_DATASET"):
            # replay a dataset's episodes (design §5.11): the objects start where each recorded episode started
            doc = self.rep.get_json(replay_key(os.environ["REPLAY_DATASET"]))
            if not doc:
                raise RuntimeError(f"dataset {os.environ['REPLAY_DATASET']} has no meta/replay.json (make_replay.py)")
            self.instances = apply_replay(self.instances, doc)
        self.done = {k for k, v in self.rep.episodes().items() if v.get("verdict")}
        self._last_snap: str | None = None
        self.control = ControlTask.from_env(self.run_id)      # None: the control stack is at CONTROL_URL
        self.server: ControlTask | None = None                # the run's policy server task (POLICY_SERVER)
        self.control_rtt_ms: float | None = None
        self._episodes_started = False

    # ------------------------------------------------------------------ the control task (design §3.8)
    def start_control_task(self, meta: dict | None) -> None:
        """Start the run's control task on the host family its control stack asks for (controller.yaml: host), or
        the run's CONTROL_HOST (API-validated, e.g. arm64)."""
        from robots_sim_contracts.hosts import control_host, host_problems
        from robots_sim_contracts.packages import load_controller

        doc = load_controller(self.controller, PACKAGES).doc
        override = os.environ.get("CONTROL_HOST") or None
        if self.controller == "component" and os.environ.get("COMPONENT_RUNTIME") == "vla":
            # a component that runs in the PyTorch environment: the GPU control host (component.yaml: runtime: vla)
            doc, override = {**doc, "runtime": "vla", "requires": ["gpu"]}, override or "gpu"
        problems = host_problems(doc, override)
        if problems:
            raise ControlTaskStopped(f"control stack {self.controller!r} cannot run on {override or 'its host'}: "
                                     + "; ".join(problems))
        host = control_host(doc, override)
        ip, az = own_network(meta)
        if not ip:
            raise ControlTaskStopped("no task IP in the ECS task metadata: a control task could not reach the robot bridge")
        set_control_url("")                    # unknown until the control task runs
        if os.environ.get("POLICY_SERVER"):
            os.environ["POLICY_SERVER_URL"] = self.start_policy_server(ip, az)
        arn = self.control.launch(host["family"], dict(os.environ), sim_ip=ip, az=az)
        self.sim_az = az
        log(f"control task {arn.rsplit('/', 1)[-1]} launched: {host['label']} ({host['taskFamily']}); "
            f"robot bridge at {ip}:7447 ({az})")
        self.rep.append(HEADER, "taskArns", [arn])      # cancel, delete and log clean-up cover it
        self.rep.header(controlHost={"family": host["family"], "label": host["label"]},
                        controlTask=self.control.status())

    def start_policy_server(self, ip: str, az: str | None) -> str:
        """The run's model needs a server (design §5.9): start it once on the control GPU capacity, wait for its
        address and return ``ws://<ip>:<port>`` for the control stack. A restarted control task reuses it."""
        if self.server is not None and self.server.arn and not self.server.stopped_reason() and self.server.url():
            return self.server.url()
        name = os.environ["POLICY_SERVER"]
        self.server = ControlTask(self.control.cfg, self.run_id)
        family = f"policy-{name}"
        if family not in (self.control.cfg.get("families") or {}):
            # an image the fleet does not define a task for: made from the server template (design §5.9)
            cmd = json.loads(os.environ["POLICY_SERVER_COMMAND"]) if os.environ.get("POLICY_SERVER_COMMAND") else None
            family = self.server.image_family(name, cmd)
            log(f"policy server image {name}: task definition {self.server.cfg['families'][family]['taskDefinition']}")
        arn = self.server.launch(family, dict(os.environ), sim_ip=ip, az=az)
        log(f"policy server task {arn.rsplit('/', 1)[-1]} launched ({family})")
        self.rep.append(HEADER, "taskArns", [arn])
        t0 = time.time()
        url = self.server.wait_url(CONTROL_TASK_TIMEOUT_S, stop_requested, report=lambda: self.rep.header(
            policyServer={**self.server.status(), "waitedS": round(time.time() - t0)}))
        self.rep.header(policyServer={**self.server.status(), "url": url})
        log(f"policy server running at {url}")
        return url

    def await_control_ready(self, meta: dict | None) -> None:
        """Wait for the control task and its stack. A control stack that is up but not ready (Nav2's lifecycle bring-up
        stalled in 2 of ~20 runs, design §5.5) gets one fresh control task before the run fails: the first attempt waits
        half the time, the second all of it."""
        rep = self.rep
        attempts = 2 if self.control is not None else 1
        for attempt in range(1, attempts + 1):
            if self.control is not None and not CTL:       # CTL is empty until a (new) control task runs
                t0 = time.time()
                set_control_url(self.control.wait_url(
                    CONTROL_TASK_TIMEOUT_S, stop_requested,
                    report=lambda: rep.header(controlStatus=self.control_progress(time.time() - t0))))
            if self.control is not None:
                log(f"control task running at {CTL}")
            try:
                wait_ready("control stack", f"{CTL}/healthz",
                           CONTROL_READY_TIMEOUT_S if attempt == attempts else CONTROL_READY_TIMEOUT_S / 2,
                           check=self.control_check,
                           report=lambda h, el: rep.header(controlStatus={**control_status(h, el), **(
                               {"task": self.control.status()} if self.control is not None else {})}))
                return
            except TimeoutError as e:
                if attempt == attempts or stop_requested["flag"]:
                    raise
                log(f"{e}; stopping the control task and starting a new one (attempt {attempt + 1} of {attempts})")
                self.control.stop("control stack not ready: restarting it once")
                rep.header(controlRestarts=attempt)
                self.start_control_task(meta)

    def control_check(self) -> None:
        """Raise if the control task has stopped (a dead control stack would otherwise look like a slow one)."""
        if self.control is None:
            return
        self.control.describe()
        if self.control.stopped_reason():
            raise ControlTaskStopped(f"control task stopped: {self.control.stopped_reason()}")

    def control_progress(self, elapsed: float) -> dict:
        """controlStatus while the simulator boots: the control task's state, then the supervisor's health."""
        if self.control is not None:
            self.control.describe()
            if not CTL and self.control.ip and self.control.task.get("lastStatus") == "RUNNING":
                set_control_url(self.control.url())
        h = http("GET", f"{CTL}/healthz", timeout=8)[1] if CTL else {}
        st = control_status(h, elapsed)
        if self.control is not None:
            st["task"] = self.control.status()
        return st

    def control_link(self) -> None:
        """Measure the runner -> control round trip (the robot bridge is in this task: the same network path)."""
        if self.control is None or not self.control.ip:
            return
        self.control_rtt_ms = tcp_rtt_ms(self.control.ip, int(self.control.cfg.get("port", 8082)))
        caz = self.control.task.get("availabilityZone")
        link = {"family": self.control.family, "controlAz": caz, "simAz": getattr(self, "sim_az", None),
                "sameAz": bool(caz) and caz == getattr(self, "sim_az", None), "rttMs": self.control_rtt_ms}
        log(f"control link: {json.dumps(link)}")
        self.rep.header(controlLink=link, controlTask=self.control.status())

    def snapshot(self, status: dict) -> None:
        """The control stack uploads the robot camera's latest frame itself (runs/<id>/live/front.jpg); stamp the
        run when a new one is there, so the run page reloads it."""
        at = status.get("live_at")
        if not at or at == self._last_snap:
            return
        self._last_snap = at
        try:
            self.rep.header(snapshotAt=at)
        except Exception as e:  # noqa: BLE001 - the live view is best effort
            log(f"snapshot stamp failed: {e!r}")

    def ep_status(self, eid: str, inst: dict, phase: str, **extra) -> None:
        """The current episode's phase for the operator: reset -> controller_starting -> running -> stopping ->
        uploading (best effort: never fails the episode)."""
        try:
            st = {"episode": eid, "index": int(inst["index"]) + 1, "total": len(self.instances), "phase": phase,
                  "timeoutS": round(float(inst["timeout_s"]) * TIMEOUT_SCALE), "at": now_iso(),
                  "interactive": bool(inst.get("interactive"))}
            st.update({("simS" if k == "sim_s" else "endReason"): (round(v, 1) if isinstance(v, float) else v)
                       for k, v in extra.items()})
            self.rep.header(episodeStatus=st)
        except Exception as e:  # noqa: BLE001
            log(f"episode status report failed: {e!r}")

    def snapshot_robot_package(self) -> None:
        """The robot package this run uses, next to its artefacts: the LeRobot export (§5.8) reads the dataset
        layout, joint units and rest pose from it, not from whatever the package has become since."""
        if self.robot is None:
            return
        for name in ("robot.yaml", "contract.yaml"):
            try:
                self.rep.upload(self.robot.dir / name, f"{self.prefix}/package/{name}", "application/yaml")
            except Exception as e:  # noqa: BLE001 - best effort: the export falls back to the published package
                log(f"robot package snapshot {name} failed: {e!r}")

    def scoring_instance(self, inst: dict) -> dict:
        """The instance plus what scoring needs from the robot package (an arm's rest pose)."""
        return scoring_instance(inst, self.robot.doc if self.robot is not None else None)

    def reset_world(self, plane2, inst: dict) -> None:
        s = inst["start"]
        plane2.teleport(s["x"], s["y"], s["yaw"])
        if inst.get("kind") == "manipulation":
            for o in inst["objects"]:
                plane2.set_entity(o["name"], o["xyz"], o["quat_wxyz"])
            t0, w0 = sim_time() or 0.0, time.time()     # let the objects settle with the arm holding still
            while (sim_time() or 0.0) - t0 < float(inst.get("settle_s", 0.5)) and not stop_requested["flag"] \
                    and time.time() - w0 < 60:
                time.sleep(0.1)

    def episode(self, plane2, inst: dict) -> dict:
        eid = f"ep-{inst['index'] + 1:03d}"
        timeout = float(inst["timeout_s"]) * TIMEOUT_SCALE
        log(f"=== {eid}: {inst['instruction']}")
        self.rep.update(eid, status="running", startedAt=now_iso(), phase="reset")
        self.rep.header(phase="episode", currentEpisode=eid,
                        **({} if self._episodes_started else {"episodesStartedAt": now_iso()}))
        self._episodes_started = True
        self.ep_status(eid, inst, "reset")
        self.reset_world(plane2, inst)
        score_inst = self.scoring_instance(inst)
        end_on_success = inst.get("kind") == "manipulation" and bool(inst["success_spec"].get("end_on_success"))
        offset = trace_size()
        set_marker(eid, inst.get("randomisation"))
        # the episode's randomisation values are the simulator's business, not the control stack's
        ctl_inst = {k: v for k, v in inst.items() if k != "randomisation"}
        code, r = http("POST", f"{CTL}/episode/start", {"episode_id": eid, "instance": ctl_inst, "controller": self.controller}, timeout=60)
        if code != 200:
            raise RuntimeError(f"control stack refused the episode: {code} {r}")
        self.rep.update(eid, phase="running", localised=bool(r.get("localised")))
        self.ep_status(eid, inst, "controller_starting")
        chat = bool(inst.get("interactive"))
        if chat:
            self.rep.header(chatReady=True, chatEpisode=eid)
        # the episode's clock starts once the control stack is ready (a VLA loads its model first)
        w_ready = time.time()
        while not stop_requested["flag"] and time.time() - w_ready < CONTROLLER_READY_TIMEOUT_S:
            _, st = http("GET", f"{CTL}/episode/status", timeout=10)
            if st.get("ready") or st.get("claim") or st.get("running") is False:
                break
            time.sleep(1.0)
        if time.time() - w_ready > 2:
            log(f"{eid}: control stack ready after {time.time() - w_ready:.0f} s")
        t0 = sim_time() or 0.0
        w0, t_last = time.time(), t0
        self.ep_status(eid, inst, "running", sim_s=0.0)
        last_status = time.time()
        end_reason, claim = "timeout", None
        seq, last_user = 0, time.time()
        idle = float(inst.get("idle_timeout_s") or 0)
        while not stop_requested["flag"]:
            time.sleep(1.0)
            self.control_check()
            if chat:
                for m in self.rep.pending_messages():
                    http("POST", f"{CTL}/episode/message", {"id": m["itemId"], "text": m["text"]}, timeout=10)
                    self.rep.update(m["itemId"], status="delivered")
                    last_user = time.time()
                _, tr = http("GET", f"{CTL}/episode/transcript?after={seq}", timeout=10)
                for e in tr.get("entries", []):
                    seq = max(seq, int(e.get("seq", 0)))
                    if e.get("role") == "user":
                        continue           # the operator's own message is already in the table
                    self.rep.add_chat(e["role"], int(e.get("seq", 0)),
                                      **{k: e[k] for k in ("text", "tool", "args", "status") if k in e})
                if idle and time.time() - last_user > idle:
                    end_reason = "operator idle"
                    break
            t = sim_time()
            if t is not None:
                t_last = t
            if t is not None and time.time() - last_status >= 5.0:
                self.ep_status(eid, inst, "running", sim_s=t - t0)
                last_status = time.time()
            _, st = http("GET", f"{CTL}/episode/status", timeout=10)
            self.snapshot(st)
            if st.get("claim"):
                end_reason, claim = "claim", st["claim"]
                break
            if st.get("running") is False:
                end_reason = f"controller exited ({st.get('exit_code')})"
                break
            if t is not None and t - t0 >= timeout:
                break
            trace = read_trace(offset)
            falls = [e for e in trace if e.get("type") == "incident" and e.get("kind") in ("fall", "tipped")]
            if falls:
                end_reason = "robot fell"
                break
            if end_on_success and first_success([e for e in trace if e.get("type") == "objects" and e.get("episode") == eid],
                                                inst["success_spec"], score_inst.get("rest_pose_deg") or {},
                                                float(score_inst.get("rest_tolerance_deg", 30))):
                end_reason = "success"
                break
        self.ep_status(eid, inst, "stopping", end_reason=end_reason)
        # the episode's real-time factor (simulated / wall time while the controller ran): with the control stack on
        # another host, the measure of what the split costs (design §3.8)
        rtf = round((t_last - t0) / max(time.time() - w0, 1e-6), 3)
        # the control stack stops the controller and finalises its recordings (a dataset run's bags: up to a minute)
        stop_code, stopped = http("POST", f"{CTL}/episode/stop", {}, timeout=STOP_TIMEOUT_S)
        control_errors: dict = {}
        if stop_code != 200:
            control_errors["stop"] = f"{stop_code} {json.dumps(stopped)[:300]}"
            log(f"{eid}: control stack stop failed: {control_errors['stop']}")
        if chat:
            self.rep.header(chatReady=False)
            self.rep.add_chat("system", 999999, text=f"session ended ({end_reason})")
        claim = claim or stopped.get("claim")
        set_marker(None)
        time.sleep(1.0)                                 # let the observer write episode_end
        events = [e for e in read_trace(offset) if e.get("episode") == eid]
        verdict = score_episode(events, score_inst, claim=claim)
        verdict.update(endReason=end_reason, controller=self.controller, rtf=rtf,
                       **({"controlHost": self.control.family} if self.control is not None else {}),
                       **({"model": os.environ["MODEL"]} if os.environ.get("MODEL") else {}))
        if chat:
            from robots_sim_contracts.scoring import visited_locations

            verdict["visited"] = visited_locations([e for e in events if e.get("type") == "pose"],
                                                   self.scene.doc["locations"], float(inst["success_spec"]["waypoint_tolerance_m"]))
        progress = (f"{verdict['itemsInContainer']}/{verdict['itemsTotal']} items in place, peak {verdict['itemsPeak']}"
                    if verdict.get("mode") == "manipulation" else f"{verdict['waypointsReached']}/{verdict['waypointsTotal']}")
        log(f"{eid}: {'SUCCESS' if verdict['success'] else 'FAIL'} {verdict['failureReason'] or ''} "
            f"({progress}, {verdict['episodeSimS']} s sim, end={end_reason})")
        self.ep_status(eid, inst, "uploading", end_reason=end_reason)
        # the episode's ground-truth segment is closed: now the control stack uploads its own recordings
        up_code, uploaded = http("POST", f"{CTL}/episode/upload", {"episode_id": eid}, timeout=STOP_TIMEOUT_S)
        if up_code != 200:
            control_errors["upload"] = f"{up_code} {json.dumps(uploaded)[:300]}"
        elif uploaded.get("upload_errors"):
            control_errors.update(uploaded["upload_errors"])
        if control_errors:
            log(f"{eid}: control stack recordings incomplete: {control_errors}")
        return self.publish(eid, inst, events, verdict, uploaded.get("artifacts") or {}, control_errors)

    def publish(self, eid: str, inst: dict, events: list[dict], verdict: dict, control_keys: dict,
                control_errors: dict | None = None) -> dict:
        """Upload the runner's own artefacts (ground-truth trace, verdict, trajectory plot) next to the control
        stack's recordings, which it uploaded itself (``control_keys``: their S3 keys; ``control_errors``: what
        it could not stop or upload, kept on the episode)."""
        out = ARTIFACTS / eid
        out.mkdir(parents=True, exist_ok=True)
        (out / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        (out / "verdict.json").write_text(json.dumps(verdict, indent=1))
        poses = [e for e in events if e.get("type") == "pose"]
        reached = {w["name"] for w in verdict["waypoints"] if w.get("t") is not None}
        incidents = [e for e in events if e.get("type") == "incident"]
        uploads = {"trace": (out / "trace.jsonl", "application/x-ndjson"), "verdict": (out / "verdict.json", "application/json")}
        if not self.scene.is_manipulation:          # a table-top scene has no map to draw a trajectory on
            try:
                (out / "trajectory.png").write_bytes(trajectory_plot(self.scene.dir, self.scene.doc, poses, inst["waypoints"],
                                                                     reached, start=inst["start"], incidents=incidents))
                uploads["trajectory"] = (out / "trajectory.png", "image/png")
            except Exception as e:  # noqa: BLE001
                log(f"trajectory plot failed: {e!r}")
        director = TRACE / "director" / f"{eid}.mp4"     # the simulator's overhead demo view (design §1.1 F20)
        if self.scene.doc.get("director_camera") and wait_stable(director):
            uploads["director"] = (director, "video/mp4")
        keys: dict[str, str] = {}
        for k, (p, t) in uploads.items():
            key = self.rep.upload(p, f"{self.prefix}/{eid}/{p.name}", t)
            if key:
                keys[k] = key
        own = f"{self.prefix}/{eid}/"            # only keys of this run's episode are recorded
        keys.update({k: v for k, v in control_keys.items() if isinstance(v, str) and v.startswith(own)})
        self.rep.update(eid, status="succeeded" if verdict["success"] else "failed", verdict=verdict, artifacts=keys,
                        finishedAt=now_iso(), phase="done", failureReason=verdict["failureReason"],
                        **({"recordingErrors": control_errors} if control_errors else {}))
        return verdict

    def run(self) -> int:
        rep = self.rep
        meta = task_metadata()
        arn = own_task_arn()        # the API already stored it at RunTask; never overwrite it with nothing
        timings = task_timings(meta)
        rep.header(status="running", phase="provisioning", startedAt=now_iso(), **({"ecsTaskArn": arn} if arn else {}),
                   **({"ecsTimes": timings} if timings else {}))
        self.snapshot_robot_package()
        stage = "control task"
        try:
            if self.control is not None:
                self.start_control_task(meta)        # first: a GPU control host may have to scale from zero
            stage = "simulator start"
            rep.header(phase="sim_starting")
            # the control stack starts in parallel with the simulator (Nav2 comes up while Isaac Sim boots): report both
            sim_h = wait_ready("simulator", SIM, SIM_READY_TIMEOUT_S, check=self.control_check,
                               report=lambda h, el: rep.header(simStatus=sim_status(h, el),
                                                               controlStatus=self.control_progress(el)))
            rep.header(phase="sim_ready", simReadyAt=now_iso(), sim={k: sim_h.get(k) for k in ("robot", "scene", "rtf")})
            stage = "control stack start"
            self.await_control_ready(meta)
            self.control_link()
            rep.header(phase="audit", controlUpAt=now_iso())
            stage = "contract audit"
            _, audit = http("GET", f"{CTL}/audit", timeout=30)
            rep.header(audit={"ok": audit.get("ok"), "runtime": audit.get("runtime"), "static": audit.get("static")})
            if not audit.get("ok"):
                raise RuntimeError(f"robot contract audit failed: {json.dumps(audit.get('runtime'))[:500]} "
                                   f"static={json.dumps(audit.get('static'))[:300]}")
            rep.header(phase="control_ready", controlReadyAt=now_iso())
            from .plane2 import SimControlClient

            stage = "simulator control"
            plane2 = SimControlClient(int(os.environ.get("SIM_CONTROL_DOMAIN_ID", "77")))
            if not plane2.playing():
                raise RuntimeError("simulator is not playing")
            stage = "episodes"
            for inst in self.instances:
                eid = f"ep-{inst['index'] + 1:03d}"
                if eid in self.done:
                    log(f"{eid} already scored; skipping")
                    continue
                if stop_requested["flag"]:
                    break
                self.episode(plane2, inst)
            plane2.close()
            status = "cancelled" if stop_requested["flag"] else "succeeded"
            rep.header(status=status, phase="done" if status == "succeeded" else "cancelled", finishedAt=now_iso(),
                       currentEpisode=None)
            log(f"run {status}")
            return 0
        except Exception as e:  # noqa: BLE001 - every failure ends as a reported, terminal state
            if stop_requested["flag"]:
                try:
                    cancelled = rep.header_status() == "cancelled"
                except Exception:  # noqa: BLE001
                    cancelled = False
                if cancelled:         # the API cancelled the run: that is its outcome, not this wait's timeout
                    log(f"run cancelled ({stage}: {e})")
                    return 0
            if isinstance(e, ControlTaskStopped):     # whenever it happens: the control task is infrastructure
                stage = "control task"
            reason = f"{stage}: {e}"
            log("FAILED " + reason + "\n" + traceback.format_exc())
            infra = stage in ("control task", "simulator start", "control stack start", "simulator control")
            for eid, item in rep.episodes().items():
                if item.get("status") in ("queued", "running") and not item.get("verdict"):
                    rep.update(eid, status="failed", failureReason=f"run failed before scoring ({reason[:200]})",
                               infrastructureFailure=infra)
            rep.header(status="failed", phase="error", failureReason=reason[:2000], finishedAt=now_iso(),
                       infrastructureFailure=infra)
            return 1
        finally:
            if self.server is not None:
                self.server.stop(f"run {self.run_id} ended")
            if self.control is not None:
                self.control.stop(f"run {self.run_id} ended")
                try:
                    self.control.describe(force=True)
                    rep.header(controlTask=self.control.status())
                except Exception as e:  # noqa: BLE001
                    log(f"control task status: {e!r}")


def main() -> int:
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.update(flag=True))
    TRACE.mkdir(parents=True, exist_ok=True)
    set_marker(None)
    return Run().run()


if __name__ == "__main__":
    sys.exit(main())
