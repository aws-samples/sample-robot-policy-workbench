"""The run's control stack as its own ECS task (design §3.8), started and stopped by the runner.

The runner starts one control task per run, of the host family its control stack asks for (``controller.yaml:
host``; robots_sim_contracts.hosts): ``cpu`` on Fargate in the simulation task's own subnet (same AZ), ``gpu`` on the
control GPU capacity provider (any private subnet: GPU capacity first, AZ affinity second). The control task gets
the run's environment, the robot-side bridge's address (this task's IP) and the run's secrets; its API answers on
its own IP. The runner stops it when the run ends; the stopped-task watcher stops it if the simulation task dies.

Configured by ``CONTROL_TASKS`` (JSON, written by the fleet stack into the simulation task definition):

    {"cluster": "...", "securityGroups": ["sg-..."], "subnets": {"eu-west-2a": "subnet-...", ...},
     "families": {"cpu": {"taskDefinition": "robots-sim-control-cpu", "capacityProvider": "FARGATE"},
                  "gpu": {"taskDefinition": "robots-sim-control-gpu", "capacityProvider": "robots-sim-control-gpu"}},
     "container": "control", "port": 8082, "bridgePort": 7447}

A family may set its own ``container``, ``port`` and ``forward`` (the variables it gets) and ``server: true``: the
run's policy server (design §5.9; ``policy-<image>``, e.g. ``policy-simvla``), started by the same class before the
control task, which then gets its address as POLICY_SERVER_URL.

Without it (docker compose, a dev box) the control stack is wherever CONTROL_URL says.
"""
from __future__ import annotations

import json
import os
import socket
import time
from typing import Any

# the run's environment the control stack reads (everything else it needs is in its task definition)
FORWARD = ("RUN_ID", "ROBOT", "SCENE", "CONTROLLER", "MODEL", "MODEL_PREFIX", "RECORD_VIDEO", "RECORD_DATASET",
           "KVS_CHANNEL", "AGENT_MODEL_ID", "AGENT_MAX_TOOL_CALLS", "CONTROL_TOKEN", "BRIDGE_PASSWORD", "REPLAY_DATASET",
           "POLICY_SERVER_URL",      # a model behind a policy server (controllers/policy_server.py)
           "POLICY_DELAY_S", "COMPONENT_BUNDLE", "COMPONENT_ENTRY", "COMPONENT_PARAMS", "COMPONENT_RUNTIME", "COMPONENT_KIND",   # a component's folder
           "SENSORS_OFF",            # sensors a run switches off (an ablation: Nav2 then does without them)
           "ACTION_STEPS", "INSTRUCTION")   # a LeRobot model's inference settings (lerobot_model.py)


def own_network(meta: dict | None) -> tuple[str | None, str | None]:
    """(IPv4 address, availability zone) of this task, from its ECS task metadata (v4)."""
    if not meta:
        return None, None
    ip = None
    for c in meta.get("Containers") or []:
        for n in c.get("Networks") or []:
            if n.get("IPv4Addresses"):
                ip = n["IPv4Addresses"][0]
                break
        if ip:
            break
    return ip, meta.get("AvailabilityZone")


def task_ip(task: dict) -> str | None:
    for a in task.get("attachments") or []:
        if a.get("type") == "ElasticNetworkInterface":
            for d in a.get("details") or []:
                if d.get("name") == "privateIPv4Address":
                    return d.get("value")
    return None


def task_az(task: dict) -> str | None:
    return task.get("availabilityZone")


class ControlTaskStopped(RuntimeError):
    """The run's control task stopped (or could not start): an infrastructure failure of the run."""


class ControlTask:
    """One control task: launch, find, watch, stop. ``ecs`` is a boto3 ECS client (injectable for tests)."""

    DESCRIBE_EVERY_S = 5.0
    MAX_DESCRIBE_ERRORS = 12          # consecutive failed DescribeTasks (≈1 min) before the task counts as lost

    def __init__(self, cfg: dict[str, Any], run_id: str, ecs: Any = None) -> None:
        self.cfg, self.run_id = cfg, run_id
        self._ecs = ecs
        self.arn: str | None = None
        self.family: str | None = None
        self.task: dict = {}
        self._described = 0.0
        self._errors = 0
        self.launched_at: float | None = None

    @classmethod
    def from_env(cls, run_id: str, ecs: Any = None) -> "ControlTask | None":
        raw = os.environ.get("CONTROL_TASKS", "").strip()
        return cls(json.loads(raw), run_id, ecs) if raw else None

    @property
    def ecs(self) -> Any:
        if self._ecs is None:
            import boto3

            self._ecs = boto3.client("ecs")
        return self._ecs

    def image_family(self, image: str, command: list[str] | None = None) -> str:
        """A policy server of any image in this account's ECR (``robots-sim/<name>[:tag]``): a task definition made
        from the fleet's server template with that image (registered once per image and command), added to the
        families. Needs no deploy of the fleet."""
        import hashlib
        import re

        tpl = self.cfg.get("serverTemplate")
        if not tpl:
            raise ControlTaskStopped("the fleet has no policy-server template (serverTemplate)")
        if not re.fullmatch(r"robots-sim/[a-z0-9._/-]+(:[A-Za-z0-9._-]+)?", image):
            raise ControlTaskStopped(f"policy server image {image!r}: expected robots-sim/<name>[:tag] in this account")
        key = f"policy-image-{hashlib.sha256(json.dumps([image, command]).encode()).hexdigest()[:12]}"
        if key in self.cfg["families"]:
            return key
        td = self.ecs.describe_task_definition(taskDefinition=tpl["taskDefinition"])["taskDefinition"]
        registry = td["containerDefinitions"][0]["image"].split("/", 1)[0]
        containers = []
        for c in td["containerDefinitions"]:
            c = dict(c)
            if c["name"] == tpl.get("container", "server"):
                same_repo = c["image"].split("/", 1)[1].split(":")[0] == image.split(":")[0]
                c["image"] = f"{registry}/{image}" + ("" if ":" in image else ":latest")
                if command:
                    c["entryPoint"], c["command"] = list(command), []
                elif not same_repo:                # another build of the template's server keeps its entrypoint
                    c.pop("entryPoint", None)      # the image's own entrypoint
                    c["command"] = []
            containers.append(c)
        keep = ("taskRoleArn", "executionRoleArn", "networkMode", "volumes", "placementConstraints",
                "requiresCompatibilities", "cpu", "memory")
        family = f"robots-sim-policy-{key[len('policy-'):]}"
        self.ecs.register_task_definition(family=family, containerDefinitions=containers,
                                          **{k: td[k] for k in keep if td.get(k) is not None})
        self.cfg["families"][key] = {**{k: v for k, v in tpl.items() if k != "taskDefinition"}, "taskDefinition": family}
        return key

    def fargate(self, family: str) -> bool:
        return self.cfg["families"][family].get("capacityProvider") == "FARGATE"

    def subnets(self, family: str, az: str | None) -> list[str]:
        by_az: dict[str, str] = self.cfg.get("subnets") or {}
        if self.fargate(family) and az in by_az:     # Fargate places anywhere: next to the simulator
            return [by_az[az]]
        return list(by_az.values())

    def launch(self, family: str, env: dict[str, str], *, sim_ip: str, az: str | None) -> str:
        fam = self.cfg["families"][family]
        environment = {k: env[k] for k in fam.get("forward") or FORWARD if env.get(k)}
        if env.get("FIRMWARE_MODEL") == "1":          # the robot's firmware runs that model, not this control stack
            environment.pop("MODEL", None)
            environment.pop("MODEL_PREFIX", None)
        if not fam.get("server"):                     # a policy server does not join the robot's graph
            environment["BRIDGE_CONNECT"] = f"tcp/{sim_ip}:{self.cfg.get('bridgePort', 7447)}"
        preferred = self.subnets(family, az)
        attempts = [preferred] + ([list((self.cfg.get("subnets") or {}).values())]
                                  if self.fargate(family) and len(preferred) == 1 and len(self.cfg.get("subnets") or {}) > 1
                                  else [])
        error = None
        for subnets in attempts:          # cpu: next to the simulator; if that AZ has no Fargate capacity, any AZ
            try:
                resp = self._run_task(family, fam, environment, subnets)
            except Exception as e:  # noqa: BLE001 - a throttle or capacity error: try the next placement
                error = f"{e!r}"[:300]
                continue
            if resp.get("tasks") and not resp.get("failures"):
                self.task, self.family, self.launched_at = resp["tasks"][0], family, time.time()
                self.arn = self.task["taskArn"]
                return self.arn
            f = (resp.get("failures") or [{}])[0]
            error = f"{f.get('reason')} {f.get('detail', '')}".strip()
        raise ControlTaskStopped(f"control task ({family}) could not start: {error}")

    def _run_task(self, family: str, fam: dict, environment: dict[str, str], subnets: list[str]) -> dict:
        return self.ecs.run_task(
            cluster=self.cfg["cluster"], taskDefinition=fam["taskDefinition"], count=1,
            capacityProviderStrategy=[{"capacityProvider": fam["capacityProvider"], "weight": 1}],
            networkConfiguration={"awsvpcConfiguration": {"subnets": subnets,
                                                          "securityGroups": self.cfg["securityGroups"],
                                                          "assignPublicIp": "DISABLED"}},
            overrides={"containerOverrides": [{"name": fam.get("container") or self.cfg.get("container", "control"),
                                               "environment": [{"name": k, "value": v} for k, v in environment.items()]}]},
            # the run's tasks share the startedBy tag: cancel, delete and the watcher find this one with the others
            startedBy=f"run:{self.run_id}"[:36], tags=[{"key": "robots-sim:runId", "value": self.run_id},
                                                      {"key": "robots-sim:role", "value": f"control-{family}"}],
            propagateTags="TASK_DEFINITION", enableExecuteCommand=False)

    def describe(self, force: bool = False) -> dict:
        """The task's latest state (DescribeTasks at most every DESCRIBE_EVERY_S). A failed call keeps the last
        known state: one throttled request must not fail a run; MAX_DESCRIBE_ERRORS in a row do."""
        if self.arn and (force or time.time() - self._described >= self.DESCRIBE_EVERY_S):
            self._described = time.time()
            try:
                r = self.ecs.describe_tasks(cluster=self.cfg["cluster"], tasks=[self.arn])
            except Exception as e:  # noqa: BLE001
                self._errors += 1
                if self._errors >= self.MAX_DESCRIBE_ERRORS:
                    raise ControlTaskStopped(f"control task unobservable: {self._errors} DescribeTasks failures "
                                             f"in a row ({e!r})"[:500]) from e
                return self.task
            self._errors = 0
            if r.get("tasks"):
                self.task = r["tasks"][0]
            elif r.get("failures"):                  # MISSING: ECS forgot it, so it stopped long ago
                self.task = {**self.task, "lastStatus": "STOPPED", "stoppedReason": "task not found"}
        return self.task

    @property
    def ip(self) -> str | None:
        return task_ip(self.task)

    def url(self) -> str | None:
        fam = (self.cfg.get("families") or {}).get(self.family or "", {})
        scheme = "ws" if fam.get("server") else "http"
        return f"{scheme}://{self.ip}:{fam.get('port') or self.cfg.get('port', 8082)}" if self.ip else None

    def stopped_reason(self) -> str | None:
        """Why the task stopped (None while it has not)."""
        t = self.task
        if t.get("lastStatus") != "STOPPED" and t.get("desiredStatus") != "STOPPED":
            return None
        exits = {c.get("name"): c.get("exitCode") for c in t.get("containers") or []}
        reasons = "; ".join(f"{c.get('name')}: {c['reason']}" for c in t.get("containers") or [] if c.get("reason"))
        return f"{t.get('stoppedReason') or t.get('stopCode') or 'stopping'} (exit codes {exits})" + \
            (f"; {reasons}" if reasons else "")

    def status(self) -> dict:
        """What the run page shows of the control task."""
        t = self.task
        return {"arn": self.arn, "family": self.family, "lastStatus": t.get("lastStatus"), "az": task_az(t),
                "ip": self.ip, "launchedAt": _iso(self.launched_at), "startedAt": _iso_any(t.get("startedAt")),
                "pullStartedAt": _iso_any(t.get("pullStartedAt")), "pullStoppedAt": _iso_any(t.get("pullStoppedAt")),
                "stoppedReason": self.stopped_reason()}

    def wait_url(self, timeout: float, stop_flag: dict | None = None, report=None) -> str:
        """Block until the task has an IP (and is not stopping); ``report()`` while waiting."""
        t0 = time.time()
        while time.time() - t0 < timeout and not (stop_flag or {}).get("flag"):
            self.describe(force=True)
            if self.stopped_reason():
                raise ControlTaskStopped(f"control task stopped: {self.stopped_reason()}")
            if self.ip and self.task.get("lastStatus") == "RUNNING":
                return self.url()
            if report is not None:
                try:
                    report()
                except Exception:  # noqa: BLE001 - progress is best effort
                    pass
            time.sleep(self.DESCRIBE_EVERY_S)
        raise ControlTaskStopped(f"control task not running within {timeout:.0f}s "
                                 f"(last status {self.task.get('lastStatus')})")

    def stop(self, reason: str) -> None:
        if not self.arn:
            return
        try:
            self.ecs.stop_task(cluster=self.cfg["cluster"], task=self.arn, reason=reason[:255])
        except Exception:  # noqa: BLE001 - best effort: the watcher stops it too
            pass


def tcp_rtt_ms(host: str, port: int, samples: int = 5, timeout: float = 2.0) -> float | None:
    """Median TCP connect time to host:port (≈ one network round trip), or None if unreachable."""
    out = []
    for _ in range(samples):
        t0 = time.perf_counter()
        try:
            with socket.create_connection((host, port), timeout=timeout):
                out.append((time.perf_counter() - t0) * 1000)
        except OSError:
            pass
    return round(sorted(out)[len(out) // 2], 3) if out else None


def _iso(t: float | None) -> str | None:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)) if t else None


def _iso_any(v: Any) -> str | None:
    """boto3 returns datetimes; tests pass strings."""
    if v is None:
        return None
    if isinstance(v, str):
        return v
    try:
        from datetime import timezone

        return v.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (AttributeError, ValueError):
        return str(v)
