"""Simulation runs: one robot + scene + task + control stack, N episodes, executed by one simulation task.

A run is one ECS task with the init, sim, bridge and runner containers (design §6), plus the control task its runner
starts on the control stack's host family (design §3.8): the simulator boots once and the runner resets it between
episodes. The API writes the run header and one row per episode (with its task instance:
start pose, waypoints, instruction), uploads the instances for the runner, and launches the task. The runner owns
every update after that; metrics are aggregated on read. Nothing here blocks on a simulation.

Table: partition key ``runId``, sort key ``itemId`` (``"#run"`` = header, ``ep-001``… = episodes).

Modes, chosen by environment:
  * **stub** (no fleet config): the run is recorded and immediately marked ``failed`` with ``mode: "stub"`` —
    fail-closed, never a fake result.
  * **live**: ``ecs:RunTask`` on the fleet cluster (its capacity-provider strategy scales the GPU fleet from zero;
    the task waits in PROVISIONING meanwhile). The fleet config comes from the SSM parameter the fleet stack
    writes (``FLEET_CONFIG_PARAM``), or from explicit ``FLEET_CLUSTER``/``FLEET_TASK_DEF``/… variables.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any

from robots_sim_contracts.instances import make_instances
from robots_sim_contracts.packages import firmware_policy_types
from robots_sim_contracts.pricing import run_cost, run_estimate
from robots_sim_contracts.stats import aggregate

from . import isolation
from . import catalog, fleet, progress
from .router import ApiError, Request, Router
from .serialization import to_ddb

HEADER = "#run"
CHAT = "chat#"          # itemId prefix of chat messages (operator, agent, tool calls), sorted by time


def is_episode(item: dict) -> bool:
    i = item.get("itemId", "")
    return i != HEADER and not i.startswith(CHAT)
TERMINAL = {"succeeded", "failed", "cancelled"}
MAX_EPISODES = int(os.environ.get("MAX_EPISODES_PER_RUN", "40"))   # a 30-episode patrol suite (design §1.1 F18)
CAPACITY_WAIT_S = int(os.environ.get("CAPACITY_WAIT_S", str(25 * 60)))
INFRA_FAILURE_MARKERS = ("Capacity is unavailable", "stopped before reporting", "RunTask fail", "CannotPullContainer",
                         "OutOfMemory", "stub:", "Host EC2", "ResourceInitializationError", "simulator did not become ready")
ALLOWED_PARAMS = {"AGENT_MODEL_ID": str, "AGENT_MAX_TOOL_CALLS": int, "SIM_RTF": float, "EPISODE_TIMEOUT_SCALE": float,
                  # the control task's host family instead of the stack's own (design §3.8), e.g. "arm64"
                  "CONTROL_HOST": str,
                  # the simulator logs the base command, joint targets and velocities every log line (stall diagnosis)
                  "SIM_DEBUG": lambda v: _flag(v),
                  # replay this dataset's episodes (control stack "replay", design §5.11): objects at the recorded starts
                  "REPLAY_DATASET": lambda v: _dataset_id(v),
                  # robustness randomisation level of a manipulation task (randomisation.py): 0 none, 1 as declared
                  "RANDOMISATION": lambda v: _level(v),
                  # the policy server of a model that names it by url_env (controllers/policy_server.py, design §5.9)
                  "POLICY_SERVER_URL": lambda v: _ws_url(v),
                  # sensors of the robot package the run switches off, comma-separated names (an ablation)
                  "SENSORS_OFF": lambda v: _names(v),
                  # an arm's simulation steps only when the policy has acted (identical episodes at any inference latency)
                  "LOCKSTEP": lambda v: _flag(v),
                  # test aid: the control stack waits this many wall seconds before each action (policy_runner)
                  "POLICY_DELAY_S": lambda v: _delay(v),
                  # run the model's policy server from another image of this account (robots-sim/<name>[:tag])
                  "POLICY_SERVER_IMAGE": lambda v: _image(v),
                  # the physics engine of the run: isaac (default) or mujoco (an arm policy: a component, a trained
                  # model, or a LeRobot checkpoint; a lift task, or a place task whose scene has a MuJoCo version)
                  "ENGINE": lambda v: _engine(v),
                  # where a MuJoCo run runs: gpu (the control GPU capacity: inference and camera rendering on a T4; the
                  # default for a LeRobot checkpoint and for a recording) or cpu (Fargate: no GPU at all; SmolVLA
                  # infers in about 5 s)
                  "ENGINE_HOST": lambda v: _engine_host(v),
                  # a LeRobot model's inference settings (lerobot_model.py): actions executed from each predicted chunk
                  # (at most the model's chunk), and the language instruction instead of the task's
                  "ACTION_STEPS": lambda v: _action_steps(v),
                  "INSTRUCTION": lambda v: _instruction(v),
                  # MuJoCo engine: end an episode that has not succeeded when neither the arm nor an item has moved for
                  # this many simulated seconds (a stuck policy no longer runs to the timeout)
                  "STALL_STOP_S": lambda v: _stall(v),
                  # MuJoCo engine: randomise lights, colours and camera poses per episode, seeded (0 none, 1 about +-30 %
                  # light, +-1 cm / 1.5 degrees camera pose)
                  "VISUAL_RANDOMISATION": lambda v: _unit(v)}


def _stall(v) -> str:
    x = float(v)
    if not 3 <= x <= 120:
        raise ValueError("3 to 120 seconds")
    return str(x)


def _unit(v) -> str:
    x = float(v)
    if not 0 <= x <= 2:
        raise ValueError("0 to 2")
    return str(x)


def _action_steps(v) -> str:
    if isinstance(v, bool) or int(v) != float(v) or not 1 <= int(v) <= 200:
        raise ValueError("an integer in [1, 200]")
    return str(int(v))


def _instruction(v) -> str:
    s = " ".join(str(v).split())
    if not 1 <= len(s) <= 300:
        raise ValueError("1 to 300 characters")
    return s


def _engine_host(v) -> str:
    s = str(v).lower()
    if s not in ("cpu", "gpu"):
        raise ValueError("cpu or gpu")
    return s


def _ws_url(v) -> str:
    s = str(v)
    if not re.fullmatch(r"wss?://[A-Za-z0-9.\-]+(:\d{1,5})?(/[A-Za-z0-9._~/\-]*)?", s) or len(s) > 200:
        raise ValueError("a ws:// or wss:// URL (host, optional port and path)")
    return s


def _engine(v) -> str:
    s = str(v).lower()
    if s not in ("isaac", "mujoco"):
        raise ValueError("isaac or mujoco")
    return s


def _image(v) -> str:
    s = str(v)
    if not re.fullmatch(r"robots-sim/[a-z0-9._/-]+(:[A-Za-z0-9._-]+)?", s) or len(s) > 120:
        raise ValueError("an image of this account's ECR: robots-sim/<name>[:tag]")
    return s


def _delay(v) -> str:
    x = float(v)
    if not 0 <= x <= 10:
        raise ValueError("0 to 10 seconds")
    return str(x)


def _names(v) -> str:
    s = str(v).strip()
    if not re.fullmatch(r"[a-z0-9_]+(,[a-z0-9_]+)*", s):
        raise ValueError("comma-separated sensor names (letters, digits, _)")
    return s


def _level(v) -> str:
    f = float(v)
    if not 0 <= f <= 2:
        raise ValueError("a level in [0, 2]")
    return f"{f:g}"


def _dataset_id(v) -> str:
    from robots_sim_contracts.replay import DATASET_ID

    if not DATASET_ID.match(str(v)):
        raise ValueError("a dataset id (YYYYMMDD-HHMMSS-xxxxxx)")
    return str(v)


def _flag(v) -> str:
    s = str(v).lower()
    if s not in ("0", "1", "true", "false"):
        raise ValueError("must be 0 or 1")
    return "1" if s in ("1", "true") else "0"

# the simulation task's containers; the control stack is its own task, started by the runner (design §3.8)
CONTAINERS = ("init", "sim", "bridge", "runner")
CONTROL_CONTAINER = "control"
# -> the containers that get it (the runner hands both to the control task it starts)
RUN_SECRETS = {"CONTROL_TOKEN": {"control", "runner"}, "BRIDGE_PASSWORD": {"bridge", "control", "runner"}}


def run_secrets() -> dict[str, str]:
    """Fresh per-task credentials (design §3.8): the bearer token of the control stack's API (runner -> control) and
    the plane-1 bridge's password (control-side bridge -> robot-side bridge). Never stored on the run."""
    import secrets

    return {"CONTROL_TOKEN": secrets.token_urlsafe(32), "BRIDGE_PASSWORD": secrets.token_urlsafe(32)}


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return float(time.mktime(time.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone)
    except (ValueError, TypeError):
        return None


def is_infrastructure_failure(item: dict[str, Any]) -> bool:
    if item.get("verdict"):
        return False         # scored: the watcher flags only episodes without a verdict (a retry may have scored it since)
    if item.get("infrastructureFailure") is True:
        return True
    return any(m in str(item.get("failureReason") or "") for m in INFRA_FAILURE_MARKERS)


class RunNotFound(Exception):
    pass


# ----------------------------------------------------------------------------- store


class RunStore(ABC):
    @abstractmethod
    def put(self, item: dict[str, Any]) -> None: ...

    @abstractmethod
    def get_run(self, run_id: str) -> list[dict[str, Any]]:
        """All items of a run (header + episodes); empty list if unknown."""

    def list_headers(self) -> list[dict[str, Any]]:
        return self.list_items(HEADER)

    @abstractmethod
    def list_items(self, item_id: str) -> list[dict[str, Any]]:
        """Every item with this sort key across partitions (run headers, datasets)."""

    @abstractmethod
    def update(self, run_id: str, item_id: str, attrs: dict[str, Any]) -> None: ...

    @abstractmethod
    def delete_run(self, run_id: str) -> int:
        """Delete every item of a run (header, episodes, chat); return how many were deleted."""


class InMemoryRunStore(RunStore):
    def __init__(self) -> None:
        self._items: dict[tuple[str, str], dict[str, Any]] = {}

    def put(self, item: dict[str, Any]) -> None:
        self._items[(item["runId"], item["itemId"])] = json.loads(json.dumps(item))

    def get_run(self, run_id: str) -> list[dict[str, Any]]:
        return [dict(v) for (r, _i), v in sorted(self._items.items()) if r == run_id]

    def list_items(self, item_id: str) -> list[dict[str, Any]]:
        return [dict(v) for (_r, i), v in self._items.items() if i == item_id]

    def update(self, run_id: str, item_id: str, attrs: dict[str, Any]) -> None:
        self._items[(run_id, item_id)] = {**self._items.get((run_id, item_id), {"runId": run_id, "itemId": item_id}), **attrs}

    def delete_run(self, run_id: str) -> int:
        keys = [k for k in self._items if k[0] == run_id]
        for k in keys:
            del self._items[k]
        return len(keys)


class DynamoRunStore(RunStore):
    def __init__(self, table_name: str | None = None) -> None:
        import boto3  # lazy

        self._table = boto3.resource("dynamodb").Table(table_name or os.environ["RUNS_TABLE"])

    def put(self, item: dict[str, Any]) -> None:
        self._table.put_item(Item=to_ddb(item))

    def get_run(self, run_id: str) -> list[dict[str, Any]]:
        from boto3.dynamodb.conditions import Key  # lazy

        items, kwargs = [], {"KeyConditionExpression": Key("runId").eq(run_id)}
        while True:
            page = self._table.query(**kwargs)
            items.extend(page.get("Items", []))
            if "LastEvaluatedKey" not in page:
                return items
            kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]

    def list_items(self, item_id: str) -> list[dict[str, Any]]:
        from boto3.dynamodb.conditions import Attr  # lazy

        items, kwargs = [], {"FilterExpression": Attr("itemId").eq(item_id)}
        while True:
            page = self._table.scan(**kwargs)
            items.extend(page.get("Items", []))
            if "LastEvaluatedKey" not in page:
                return items
            kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]

    def update(self, run_id: str, item_id: str, attrs: dict[str, Any]) -> None:
        names = {f"#k{i}": k for i, k in enumerate(attrs)}
        values = {f":v{i}": to_ddb(v) for i, v in enumerate(attrs.values())}
        self._table.update_item(Key={"runId": run_id, "itemId": item_id},
                                UpdateExpression="SET " + ", ".join(f"#k{i} = :v{i}" for i in range(len(attrs))),
                                ExpressionAttributeNames=names, ExpressionAttributeValues=values)

    def delete_run(self, run_id: str) -> int:
        items = self.get_run(run_id)
        with self._table.batch_writer() as batch:          # 25 per request, unprocessed items retried
            for it in items:
                batch.delete_item(Key={"runId": it["runId"], "itemId": it["itemId"]})
        return len(items)


def default_store() -> RunStore:
    return DynamoRunStore() if os.environ.get("RUNS_TABLE") else InMemoryRunStore()


# ----------------------------------------------------------------------------- launcher


class Launcher(ABC):
    mode = "stub"

    @abstractmethod
    def launch(self, run_id: str, env: dict[str, str]) -> dict[str, Any]:
        """Start the run's ECS task; return {"ecsTaskArn": ...} or {"error": ...}."""

    def cancel(self, ecs_task_arn: str, reason: str) -> None:  # noqa: B027 - optional
        pass

    def task_alive(self, ecs_task_arn: str) -> bool:
        """True while the task exists and has not reached STOPPED (it may still write to the run)."""
        return False

    def live_tasks(self, run_id: str) -> list[str]:
        """ARNs of the run's tasks that have not stopped (found by the startedBy tag RunTask sets)."""
        return []

    def describe_task(self, ecs_task_arn: str) -> dict[str, Any] | None:
        """Launch facts of a task (status, image pull, containers) for the launch timeline; None if unknown."""
        return None

    def describe_fleet(self) -> dict[str, Any] | None:
        """The GPU fleet right now, for a run waiting for an instance: the instance types in launch priority,
        its instances (type, zone, lifecycle state, registered with ECS, busy) and recent scaling activities
        (launches, failed launches with EC2's reason). None if unknown."""
        return None

    def describe_instance(self, container_instance_arn: str) -> dict[str, Any] | None:
        """{instanceType, instanceId, az} of the container instance a task was placed on; None if unknown."""
        return None


def started_by(run_id: str) -> str:
    """The startedBy tag of a run's tasks (ECS allows 36 characters; run ids are 22)."""
    return f"run:{run_id}"[:36]


def alive_tasks(launcher: "Launcher", run_id: str, header: dict[str, Any]) -> list[str]:
    """Every task of the run that may still write to it: by its startedBy tag, plus the stored ARN if alive. A
    lookup error counts as alive (the deletion then completes on the STOPPED event, or after the grace period)."""
    try:
        arns = list(launcher.live_tasks(run_id))
    except Exception:  # noqa: BLE001
        arns = [header["ecsTaskArn"]] if header.get("ecsTaskArn") else ["unknown"]
    arn = header.get("ecsTaskArn")
    if arn and arn not in arns and launcher.task_alive(arn):
        arns.append(arn)
    return arns


class StubLauncher(Launcher):
    def launch(self, run_id: str, env: dict[str, str]) -> dict[str, Any]:
        return {"error": "stub: no simulation fleet configured on this deployment (deploy the RobotsSimFleet stack)"}


class EcsLauncher(Launcher):
    mode = "live"

    FLEET_CACHE_S = 10.0             # a page polls every few seconds; Auto Scaling's Describe* APIs are throttled low

    def __init__(self, cluster: str, task_def: str, subnets: list[str], security_groups: list[str],
                 containers: list[str] | tuple[str, ...] = CONTAINERS, client: Any = None, asg_name: str | None = None,
                 instance_types: list[str] | None = None, autoscaling: Any = None,
                 mujoco: dict[str, Any] | None = None) -> None:
        self._client, self._asg_client = client, autoscaling
        self.mujoco = mujoco          # the MuJoCo engine's Fargate task (fleet config "mujoco"), for ENGINE=mujoco runs
        self.cluster, self.task_def, self.subnets, self.sgs = cluster, task_def, subnets, security_groups
        self.containers = tuple(containers)
        self.asg_name, self.instance_types = asg_name, list(instance_types or [])
        self._fleet: tuple[float, dict | None] = (float("-inf"), None)

    @property
    def _asg(self) -> Any:
        if self._asg_client is None:
            import boto3  # lazy

            self._asg_client = boto3.client("autoscaling")
        return self._asg_client

    @property
    def _ecs(self) -> Any:
        if self._client is None:
            import boto3  # lazy

            self._client = boto3.client("ecs")
        return self._client

    def launch(self, run_id: str, env: dict[str, str]) -> dict[str, Any]:
        def environment(container: str) -> list[dict[str, str]]:
            # the run's secrets only to the containers that use them (not the init container, not the simulator)
            return [{"name": k, "value": v} for k, v in env.items()
                    if k not in RUN_SECRETS or container in RUN_SECRETS[k]]

        if env.get("ENGINE") == "mujoco":
            return self._launch_engine(run_id, env)
        try:
            resp = self._ecs.run_task(
                cluster=self.cluster, taskDefinition=self.task_def, count=1,
                # no launchType: the cluster's default capacity-provider strategy places the task and scales the fleet.
                # No assignPublicIp: EC2-hosted awsvpc tasks don't support it (private subnets + NAT instead).
                networkConfiguration={"awsvpcConfiguration": {"subnets": self.subnets, "securityGroups": self.sgs}},
                overrides={"containerOverrides": [{"name": c, "environment": environment(c)} for c in self.containers]},
                startedBy=started_by(run_id),
                tags=[{"key": "robots-sim:runId", "value": run_id}],
                propagateTags="TASK_DEFINITION", enableExecuteCommand=False,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced on the run item, never a 500
            return {"error": f"RunTask failed: {exc}"}
        if resp.get("failures"):
            f = resp["failures"][0]
            return {"error": f"RunTask failure: {f.get('reason')} {f.get('detail', '')}".strip()}
        return {"ecsTaskArn": resp["tasks"][0]["taskArn"]}

    def _launch_engine(self, run_id: str, env: dict[str, str]) -> dict[str, Any]:
        m = self.mujoco
        if not m:
            return {"error": "RunTask failed: this fleet has no MuJoCo engine (deploy the fleet stack)"}
        keep = {k: v for k, v in env.items() if k not in RUN_SECRETS}
        container = [{"name": m.get("container", "engine"), "environment": [{"name": k, "value": v} for k, v in keep.items()]}]
        if env.get("ENGINE_HOST") == "gpu" and m.get("gpuTaskDefinition"):
            # a LeRobot checkpoint infers on the control GPU capacity; MuJoCo simulates and renders on the CPU
            where = {"taskDefinition": m["gpuTaskDefinition"],
                     "capacityProviderStrategy": [{"capacityProvider": m["gpuCapacityProvider"], "weight": 1}],
                     "networkConfiguration": {"awsvpcConfiguration": {"subnets": m["subnets"],
                                                                      "securityGroups": m["securityGroups"]}},
                     "overrides": {"containerOverrides": container}}
        else:
            # Fargate; a checkpoint inferring on the CPU gets a larger task than a component (fleet config "mujoco")
            size = engine_size(env, m)
            where = {"taskDefinition": m["taskDefinition"],
                     "capacityProviderStrategy": [{"capacityProvider": "FARGATE", "weight": 1}],
                     "networkConfiguration": {"awsvpcConfiguration": {"subnets": m["subnets"],
                                                                      "securityGroups": m["securityGroups"],
                                                                      "assignPublicIp": "DISABLED"}},
                     "overrides": {"cpu": str(size["cpu"]), "memory": str(size["memory"]), "containerOverrides": container}}
        try:
            resp = self._ecs.run_task(
                cluster=self.cluster, count=1, **where,
                startedBy=started_by(run_id), tags=[{"key": "robots-sim:runId", "value": run_id}],
                propagateTags="TASK_DEFINITION", enableExecuteCommand=False)
        except Exception as exc:  # noqa: BLE001
            return {"error": f"RunTask failed: {exc}"}
        if resp.get("failures"):
            f = resp["failures"][0]
            return {"error": f"RunTask failure: {f.get('reason')} {f.get('detail', '')}".strip()}
        return {"ecsTaskArn": resp["tasks"][0]["taskArn"]}

    def cancel(self, ecs_task_arn: str, reason: str) -> None:
        try:
            self._ecs.stop_task(cluster=self.cluster, task=ecs_task_arn, reason=reason[:255])
        except Exception:  # noqa: BLE001
            pass

    def live_tasks(self, run_id: str) -> list[str]:
        arns: list[str] = []
        kwargs = {"cluster": self.cluster, "startedBy": started_by(run_id), "desiredStatus": "RUNNING"}
        while True:                       # desiredStatus RUNNING covers PROVISIONING / PENDING / RUNNING tasks
            r = self._ecs.list_tasks(**kwargs)
            arns += r.get("taskArns", [])
            if not r.get("nextToken"):
                break
            kwargs["nextToken"] = r["nextToken"]
        return arns

    def describe_task(self, ecs_task_arn: str) -> dict[str, Any] | None:
        try:
            tasks = self._ecs.describe_tasks(cluster=self.cluster, tasks=[ecs_task_arn]).get("tasks") or []
        except Exception:  # noqa: BLE001 - the timeline is informative; never fail a read on it
            return None
        if not tasks:
            return None
        t = tasks[0]
        return {"lastStatus": t.get("lastStatus"), "desiredStatus": t.get("desiredStatus"),
                **{k: progress.iso(t.get(k)) for k in ("createdAt", "connectivityAt", "pullStartedAt", "pullStoppedAt",
                                                       "startedAt", "stoppedAt") if t.get(k)},
                "containerInstanceArn": t.get("containerInstanceArn"),
                "stoppedReason": t.get("stoppedReason"),
                "containers": {c["name"]: {k: c.get(k) for k in ("lastStatus", "exitCode", "reason") if c.get(k) is not None}
                               for c in t.get("containers") or [] if c.get("name")}}

    def _container_instances(self) -> list[dict[str, Any]]:
        arns = self._ecs.list_container_instances(cluster=self.cluster).get("containerInstanceArns") or []
        if not arns:
            return []
        return self._ecs.describe_container_instances(cluster=self.cluster, containerInstances=arns).get("containerInstances") or []

    @staticmethod
    def _attr(ci: dict[str, Any], name: str) -> str | None:
        return next((a.get("value") for a in ci.get("attributes") or [] if a.get("name") == name), None)

    def describe_fleet(self) -> dict[str, Any] | None:
        at, cached = self._fleet
        if time.monotonic() - at < self.FLEET_CACHE_S:
            return cached
        out: dict[str, Any] = {"instanceTypes": self.instance_types, "instances": [], "activities": []}
        try:
            registered = {ci.get("ec2InstanceId"): ci for ci in self._container_instances()}
            if self.asg_name:
                g = (self._asg.describe_auto_scaling_groups(AutoScalingGroupNames=[self.asg_name])
                     .get("AutoScalingGroups") or [{}])[0]
                acts = self._asg.describe_scaling_activities(AutoScalingGroupName=self.asg_name, MaxRecords=10)
                launched = {}
                for a in acts.get("Activities") or []:
                    desc = a.get("Description") or ""
                    if desc.startswith("Launching a new EC2 instance: "):
                        launched.setdefault(desc.rsplit(" ", 1)[-1], progress.iso(a.get("StartTime")))
                    out["activities"].append({"at": progress.iso(a.get("StartTime")), "status": a.get("StatusCode"),
                                              "description": desc[:400], "message": (a.get("StatusMessage") or "")[:400]})
                for i in g.get("Instances") or []:
                    ci = registered.get(i.get("InstanceId"))
                    out["instances"].append({
                        "id": i.get("InstanceId"), "type": i.get("InstanceType"), "az": i.get("AvailabilityZone"),
                        "state": i.get("LifecycleState"), "registered": ci is not None,
                        "busy": bool(ci and (ci.get("runningTasksCount") or ci.get("pendingTasksCount"))),
                        "launchedAt": launched.get(i.get("InstanceId"))})
            else:                         # no Auto Scaling group in the config: the registered instances only
                out["instances"] = [{"id": i, "type": self._attr(ci, "ecs.instance-type"),
                                     "az": self._attr(ci, "ecs.availability-zone"), "state": "InService",
                                     "registered": True, "busy": bool(ci.get("runningTasksCount") or ci.get("pendingTasksCount"))}
                                    for i, ci in registered.items()]
        except Exception as exc:  # noqa: BLE001 - informative only
            print(f"[fleet] describe_fleet failed: {exc!r}", flush=True)
            out = None
        self._fleet = (time.monotonic(), out)
        return out

    def describe_instance(self, container_instance_arn: str) -> dict[str, Any] | None:
        try:
            cis = self._ecs.describe_container_instances(cluster=self.cluster,
                                                         containerInstances=[container_instance_arn]).get("containerInstances")
        except Exception:  # noqa: BLE001
            return None
        if not cis:
            return None
        ci = cis[0]
        return {"instanceType": self._attr(ci, "ecs.instance-type"), "instanceId": ci.get("ec2InstanceId"),
                "az": self._attr(ci, "ecs.availability-zone")}

    def task_alive(self, ecs_task_arn: str) -> bool:
        try:
            r = self._ecs.describe_tasks(cluster=self.cluster, tasks=[ecs_task_arn])
        except Exception:  # noqa: BLE001 - unknown: assume it may still write (deletion completes on STOPPED)
            return True
        tasks = r.get("tasks") or []
        return bool(tasks) and tasks[0].get("lastStatus") != "STOPPED"


def launcher_from_config(cfg: dict[str, Any], client: Any = None) -> EcsLauncher:
    """The fleet stack's config document (SSM parameter) -> an ECS launcher."""
    missing = [k for k in ("cluster", "taskDefinition", "subnets", "securityGroups") if not cfg.get(k)]
    if missing:
        raise ValueError(f"fleet config is missing {missing}")
    return EcsLauncher(cfg["cluster"], cfg["taskDefinition"], list(cfg["subnets"]), list(cfg["securityGroups"]),
                       cfg.get("containers") or CONTAINERS, client=client, asg_name=cfg.get("asgName"),
                       instance_types=cfg.get("instanceTypes"), mujoco=cfg.get("mujoco"))


class SsmFleetLauncher(Launcher):
    """Reads the fleet config from SSM when first needed (the fleet stack writes it; the platform deploys first).

    A found config is cached for ``ttl_s``; an absent one is re-checked after ``retry_s``, so a fleet deployed after
    the API needs no API redeploy. Without a config the deployment is in stub mode (fail-closed).
    """

    def __init__(self, param: str, loader: Any = None, ttl_s: float = 300.0, retry_s: float = 60.0) -> None:
        self.param, self._loader = param, loader or fleet.load_ssm
        self.ttl_s, self.retry_s = ttl_s, retry_s
        self._inner: Launcher | None = None
        self._checked_at = float("-inf")

    def _resolve(self) -> Launcher:
        now = time.monotonic()
        live = isinstance(self._inner, EcsLauncher)
        if self._inner is None or now - self._checked_at > (self.ttl_s if live else self.retry_s):
            try:
                cfg = self._loader(self.param)
                self._inner = launcher_from_config(cfg) if cfg else StubLauncher()
            except Exception as exc:  # noqa: BLE001 - keep the last good launcher on a transient error
                print(f"[fleet] could not read {self.param}: {exc}", flush=True)
                if self._inner is None:
                    self._inner = StubLauncher()
            self._checked_at = now
        return self._inner

    @property
    def mode(self) -> str:  # type: ignore[override]
        return self._resolve().mode

    def launch(self, run_id: str, env: dict[str, str]) -> dict[str, Any]:
        return self._resolve().launch(run_id, env)

    def cancel(self, ecs_task_arn: str, reason: str) -> None:
        self._resolve().cancel(ecs_task_arn, reason)

    def task_alive(self, ecs_task_arn: str) -> bool:
        return self._resolve().task_alive(ecs_task_arn)

    def live_tasks(self, run_id: str) -> list[str]:
        return self._resolve().live_tasks(run_id)

    def describe_task(self, ecs_task_arn: str) -> dict[str, Any] | None:
        return self._resolve().describe_task(ecs_task_arn)

    def describe_fleet(self) -> dict[str, Any] | None:
        return self._resolve().describe_fleet()

    def describe_instance(self, container_instance_arn: str) -> dict[str, Any] | None:
        return self._resolve().describe_instance(container_instance_arn)


def default_launcher() -> Launcher:
    """Explicit FLEET_* env vars win; otherwise the fleet stack's SSM parameter (FLEET_CONFIG_PARAM); else stub."""
    cluster, task_def = os.environ.get("FLEET_CLUSTER"), os.environ.get("FLEET_TASK_DEF")
    if cluster and task_def:
        split = lambda v: [x for x in os.environ.get(v, "").split(",") if x]  # noqa: E731
        return EcsLauncher(cluster, task_def, split("FLEET_SUBNETS"), split("FLEET_SECURITY_GROUPS"))
    if os.environ.get("FLEET_CONFIG_PARAM"):
        return SsmFleetLauncher(os.environ["FLEET_CONFIG_PARAM"])
    return StubLauncher()


class ArtifactStore:
    """Where the API puts the run's instances and the runner puts artefacts (S3, or nowhere in tests)."""

    def __init__(self, bucket: str | None) -> None:
        self.bucket = bucket

    def put_json(self, key: str, data: Any) -> None:
        if not self.bucket:
            return
        import boto3  # lazy

        boto3.client("s3").put_object(Bucket=self.bucket, Key=key, Body=json.dumps(data).encode(), ContentType="application/json")

    def get_text(self, key: str) -> str | None:
        """An object's text, or None when it does not exist (or there is no bucket)."""
        if not self.bucket:
            return None
        import boto3  # lazy

        s3 = boto3.client("s3")
        try:
            return s3.get_object(Bucket=self.bucket, Key=key)["Body"].read().decode()
        except s3.exceptions.NoSuchKey:
            return None

    def list_dirs(self, prefix: str, limit: int = 200) -> list[str]:
        """The immediate "folders" under ``prefix`` (S3 common prefixes), without the prefix and the slash."""
        if not self.bucket:
            return []
        import boto3  # lazy

        out: list[str] = []
        for page in boto3.client("s3").get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix,
                                                                                 Delimiter="/"):
            out += [p["Prefix"][len(prefix):].rstrip("/") for p in page.get("CommonPrefixes", [])]
            if len(out) >= limit:
                break
        return out[:limit]

    def presign(self, key: str, expires_s: int = 3600) -> str | None:
        if not self.bucket:
            return None
        return catalog._presign(self.bucket, key, expires_s)

    def presign_put(self, key: str, sha256_hex: str, expires_s: int = 900) -> dict[str, Any] | None:
        """A presigned PUT that S3 accepts only for content with this SHA-256: the URL and the header to send."""
        if not self.bucket:
            return None
        import base64

        import boto3  # lazy
        from botocore.config import Config

        b64 = base64.b64encode(bytes.fromhex(sha256_hex)).decode()
        s3 = boto3.client("s3", config=Config(signature_version="s3v4"))
        url = s3.generate_presigned_url("put_object", ExpiresIn=expires_s,
                                        Params={"Bucket": self.bucket, "Key": key, "ChecksumSHA256": b64})
        return {"url": url, "headers": {"x-amz-checksum-sha256": b64}}

    def checksum(self, key: str) -> tuple[str, int] | None:
        """The SHA-256 (hex) S3 verified on upload and the size, or None when the object is missing."""
        if not self.bucket:
            return None
        import base64

        import boto3  # lazy

        s3 = boto3.client("s3")
        try:
            h = s3.head_object(Bucket=self.bucket, Key=key, ChecksumMode="ENABLED")
        except s3.exceptions.ClientError:
            return None
        b64 = h.get("ChecksumSHA256") or ""
        return (base64.b64decode(b64).hex() if b64 and "-" not in b64 else "", int(h.get("ContentLength") or 0))

    def delete_key(self, key: str) -> None:
        if not self.bucket:
            return
        import boto3  # lazy

        boto3.client("s3").delete_object(Bucket=self.bucket, Key=key)

    def delete_prefix(self, prefix: str) -> int:
        """Delete every object under ``prefix``: a run's ``runs/<id>/``, a dataset's ``datasets/<id>/`` or a training
        job's ``training/<id>/`` (never the shared ``training/hub/`` of staged base weights)."""
        parts = prefix.split("/")
        if not self.bucket:
            return 0
        if len(parts) != 3 or parts[0] not in ("runs", "datasets", "training") or not parts[1] or parts[2] \
                or (parts[0], parts[1]) == ("training", "hub"):
            # loud, not a silent 0: a refused prefix once left a deleted training job's 6.8 GB behind
            raise ValueError(f"refusing to delete {prefix!r}: not one run's, dataset's or training job's own prefix")
        import boto3  # lazy

        s3, n = boto3.client("s3"), 0
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            for i in range(0, len(keys), 1000):
                r = s3.delete_objects(Bucket=self.bucket, Delete={"Objects": keys[i:i + 1000], "Quiet": True})
                if r.get("Errors"):
                    raise RuntimeError(f"S3 delete failed for {len(r['Errors'])} objects: {r['Errors'][0]}")
                n += len(keys[i:i + 1000])
        return n


class TaskLogs:
    """The CloudWatch log streams of a run's ECS tasks (``<container>/<container>/<task id>`` in the fleet's group)."""

    def __init__(self, group: str | None = None, containers: list[str] | None = None, client: Any = None) -> None:
        self.group, self.containers, self._client = group, containers, client

    def _config(self) -> tuple[str | None, list[str]]:
        cfg = fleet.default().get() or {}
        group = self.group or cfg.get("logGroup")
        containers = self.containers or ["init", *[c for c in (cfg.get("containers") or CONTAINERS) if c != "init"]]
        control = cfg.get("controlContainer", CONTROL_CONTAINER)       # the run's control tasks log there too
        return group, list(dict.fromkeys([*containers, control]))

    def delete(self, task_arns: list[str]) -> int:
        group, containers = self._config()
        if not group or not task_arns:
            return 0
        if self._client is None:
            import boto3  # lazy

            self._client = boto3.client("logs")
        n = 0
        for arn in task_arns:
            task_id = arn.rsplit("/", 1)[-1]
            for c in containers:
                try:
                    self._client.delete_log_stream(logGroupName=group, logStreamName=f"{c}/{c}/{task_id}")
                    n += 1
                except self._client.exceptions.ResourceNotFoundException:
                    pass
        return n


# ----------------------------------------------------------------------------- domain


# policy-server images the fleet can run as a run's server task (fleet_stack POLICY_SERVERS)
POLICY_SERVER_IMAGES = {"simvla"}
SERVER_IMAGE_RE = re.compile(r"robots-sim/[a-z0-9._/-]+(:[A-Za-z0-9._-]+)?")


def _learner_model(name: Any, robot: dict[str, Any]) -> str:
    """A catalog model a LeRobot control stack runs, for a privileged component that relabels its states."""
    model = catalog.get("models", str(name))
    doc = model.get("doc") or {}
    types = {t for c in catalog.load_catalog().get("controllers", [])
             for t in ((c.get("doc") or {}).get("models") or {}).get("policy_types") or []}
    if doc.get("server") or doc.get("policy_type") not in types:
        raise ApiError(400, f"model {name!r} is not a LeRobot checkpoint the engine can run next to a component")
    if robot["name"] not in (model.get("robots") or []):
        raise ApiError(400, f"model {name!r} was not trained for robot {robot['name']!r}")
    return str(name)


def _validate_model(name: Any, controller: dict[str, Any], robot: dict[str, Any]) -> str | None:
    """The run's model: the one asked for, else the stack's default; None for a stack that runs no models."""
    if controller["name"] == "component" and not name:
        return None                       # a component brings its own code; a model is optional (a recipe's output)
    accepted = controller.get("models") or []
    policy_types = ((controller.get("doc") or {}).get("models") or {}).get("policy_types") or []
    if not policy_types:
        if not name:
            return None
        # not a model of the control stack: one of the robot's simulated firmware (a locomotion policy, design 5.11)
        if not firmware_policy_types(robot.get("doc") or {}):
            raise ApiError(400, f"control stack {controller['name']!r} does not run models, and robot {robot['name']!r} "
                                "takes no policy of its own")
        model = catalog.get("models", str(name))
        if name not in (robot.get("firmware_models") or []):
            raise ApiError(400, f"model {name!r} ({model.get('policy_type')}) is not a policy robot {robot['name']!r} can "
                                f"run: choose one of {robot.get('firmware_models') or []}, or none for its bundled policy")
        return str(name)
    name = name or controller.get("default_model")
    if not isinstance(name, str) or not name:
        raise ApiError(400, f"'model' is required for control stack {controller['name']!r}")
    model = catalog.get("models", name)
    if name not in accepted:
        raise ApiError(400, f"model {name!r} is a {model.get('policy_type')} policy; control stack "
                            f"{controller['name']!r} runs {policy_types}: choose one of {accepted}")
    if robot["name"] not in (model.get("robots") or []):
        raise ApiError(400, f"model {name!r} was trained for {model.get('robots')}, not robot {robot['name']!r}")
    return name


def resolve_component(artifacts: "ArtifactStore", spec: Any, robot: str) -> dict[str, Any]:
    """The run's component (``{"bundle": hash, "params": {...}, "git": {...}}``): its manifest is read from the bundle
    in the data bucket and checked, so a run that names a bad or foreign bundle is refused before anything starts."""
    from robots_sim_contracts import component as cmp

    if not isinstance(spec, dict) or not isinstance(spec.get("bundle"), str):
        raise ApiError(400, "'component' must be an object with 'bundle' (the hash `rs push` printed)")
    try:
        prefix = cmp.source_prefix(spec["bundle"])
        text = artifacts.get_text(prefix + cmp.MANIFEST_JSON)
        if text is None:
            raise ApiError(400, f"component bundle {spec['bundle']!r} not found: push the folder first (rs push)")
        doc = json.loads(text)
        if not isinstance(doc, dict):
            raise ApiError(400, f"component bundle {spec['bundle']!r} has no valid manifest")
        problems = cmp.check_manifest(doc)
        if problems:
            raise ApiError(400, f"component {spec['bundle']}: {'; '.join(problems)}")
        cmp.check_robot(doc, robot)
    except cmp.ComponentError as e:
        raise ApiError(400, str(e)) from e
    given = spec.get("params") or {}
    if not isinstance(given, dict) or set(given) - set(doc.get("params") or {}):
        raise ApiError(400, f"component params must be among {sorted(doc.get('params') or {})}")
    git = spec.get("git") if isinstance(spec.get("git"), dict) else {}
    return {"bundle": spec["bundle"], "name": doc["name"], "entry": doc.get("entrypoint"), "kind": doc.get("kind", "policy"),
            **({k: doc[k] for k in ("engine", "register", "train") if doc.get(k)}),
            "runtime": cmp.runtime_of(doc), "params": {**(doc.get("params") or {}), **given},
            **({"privileged": True} if doc.get("privileged") else {}),
            **({"policy": doc["policy"]} if doc.get("policy") else {}),
            "git": {k: str(git[k])[:200] for k in ("url", "commit", "path", "dirty") if k in git}}


def list_components(artifacts: "ArtifactStore", robot: str | None = None, req: Any = None) -> list[dict[str, Any]]:
    """The pushed component bundles (``sources/<hash>/``) with their manifest and provenance, newest commit info first."""
    from robots_sim_contracts import component as cmp

    out = []
    for bundle in artifacts.list_dirs("sources/"):
        try:
            doc = json.loads(artifacts.get_text(f"sources/{bundle}/{cmp.MANIFEST_JSON}") or "null")
            prov = json.loads(artifacts.get_text(f"sources/{bundle}/_provenance.json") or "{}")
        except ValueError:
            continue
        if not isinstance(doc, dict) or (robot and robot not in (doc.get("robots") or [])):
            continue
        if not isolation.bundle_visible(prov, req, bundle):
            continue
        out.append({"bundle": bundle, "name": doc.get("name"), "kind": doc.get("kind", "policy"),
                    "robots": doc.get("robots") or [], "params": doc.get("params") or {},
                    "runtime": doc.get("runtime", "policy"), "git": prov.get("git") or {},
                    "pushedAt": prov.get("pushedAt")})
    return sorted(out, key=lambda c: c.get("pushedAt") or "", reverse=True)


def _validate(payload: dict[str, Any], artifacts: "ArtifactStore | None" = None) -> dict[str, Any]:
    component = None
    if payload.get("component") is not None:
        if payload.get("controller") not in (None, "component"):
            raise ApiError(400, "a run with a 'component' uses the control stack 'component'")
        component = resolve_component(artifacts or ArtifactStore(None), payload["component"], str(payload.get("robot")))
        if payload.get("model") and not (component.get("privileged") and
                                         (payload.get("params") or {}).get("ENGINE") == "mujoco"):
            raise ApiError(400, "a component brings its own model: do not give 'model' (only a privileged component on "
                                "the MuJoCo engine may name one: the learner it relabels)")
        if component["kind"] == "recipe":
            raise ApiError(400, f"component {component['name']!r} is a recipe: train it (rs train component), then run "
                                "the model it registers")
        if component["kind"] == "policy" and not _is_arm(str(payload.get("robot"))):
            raise ApiError(400, f"component {component['name']!r} is a policy (an arm's joint targets); a mobile robot "
                                "takes a component of kind controller")
        payload = {**payload, "controller": "component"}
    elif payload.get("model") and payload.get("controller") in (None, "component"):
        # a model trained by a recipe component: its folder's policy entrypoint, with the model's files
        mdoc = (catalog.get("models", str(payload["model"])).get("doc") or {})
        if mdoc.get("policy_type") == "component":
            ref = mdoc.get("component") or {}
            component = resolve_component(artifacts or ArtifactStore(None), {"bundle": ref.get("bundle"),
                                          "git": ref.get("git")}, str(payload.get("robot")))
            component.update(kind="policy", entry=ref.get("policy") or component.get("policy"),
                             runtime=str((mdoc.get("inference") or {}).get("runtime") or "policy"))
            payload = {**payload, "controller": "component"}
    for k in ("robot", "scene", "task", "controller"):
        if not isinstance(payload.get(k), str) or not payload[k]:
            raise ApiError(400, f"'{k}' is required")
    robot = catalog.get("robots", payload["robot"])
    pol = ((robot.get("doc") or {}).get("sim") or {}).get("policy") or {}
    if pol.get("runner") == "fauna_bundle" and not pol.get("adapter_available"):
        # the robot is in the catalogue (with its models and recipes) before the simulator can run its policy bundles
        raise ApiError(400, f"robot {payload['robot']!r} is in the catalogue, but the simulator does not run its policy "
                            "bundles yet: runs on it are not available. Its models and training recipes are.")
    scene = catalog.get("scenes", payload["scene"])
    task = catalog.get("tasks", payload["task"])
    catalog.get("controllers", payload["controller"])
    scene_kind, task_kind = scene["doc"].get("kind", "navigation"), task["doc"].get("kind", "navigation")
    if scene_kind != task_kind:
        raise ApiError(400, f"task {payload['task']!r} is a {task_kind} task; scene {payload['scene']!r} is a {scene_kind} scene")
    if payload["controller"] not in robot.get("control_stacks", []):
        raise ApiError(400, f"control stack {payload['controller']!r} is not available for robot {payload['robot']!r}; "
                            f"choose one of {robot.get('control_stacks', [])}")
    if not set(robot.get("profiles", [])) & set(task.get("compatible_profiles", [])):
        raise ApiError(400, f"task {payload['task']!r} needs one of {task['compatible_profiles']}; robot has {robot['profiles']}")
    controller = catalog.get("controllers", payload["controller"])
    if component is not None and payload.get("model"):
        model = _learner_model(payload["model"], robot)      # a privileged component relabelling a learner (DAgger)
    else:
        model = _validate_model(payload.get("model"), controller, robot)
    if task["doc"].get("requires_llm") and not controller.get("uses_llm"):
        raise ApiError(400, f"task {payload['task']!r} is a conversation: choose a control stack that uses a language model")
    episodes = payload.get("episodes", 1)
    if task["doc"].get("interactive"):
        episodes = 1
    if not isinstance(episodes, int) or isinstance(episodes, bool) or not 1 <= episodes <= MAX_EPISODES:
        raise ApiError(400, f"'episodes' must be an integer in [1, {MAX_EPISODES}]")
    seed = payload.get("seed")
    if seed is None:
        seed = random.randint(0, 999_999)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ApiError(400, "'seed' must be a non-negative integer")
    params = payload.get("params") or {}
    if not isinstance(params, dict):
        raise ApiError(400, "'params' must be an object")
    bad = sorted(set(params) - set(ALLOWED_PARAMS))
    if bad:
        raise ApiError(400, f"unsupported params: {bad}; allowed: {sorted(ALLOWED_PARAMS)}")
    for k, v in params.items():
        try:
            params[k] = ALLOWED_PARAMS[k](v)
        except (TypeError, ValueError) as exc:
            raise ApiError(400, f"param {k}: {exc}") from exc
    if payload.get("controller") == "replay" and "REPLAY_DATASET" not in params:
        raise ApiError(400, "control stack replay needs params.REPLAY_DATASET (the dataset whose episodes it plays)")
    if params.get("ENGINE") == "mujoco":
        from robots_sim_contracts.mujoco_world import supports

        why = supports(robot.get("doc") or {}, task.get("doc") or {}, scene.get("doc") or {})
        mdoc = (catalog.get("models", model).get("doc") or {}) if model else {}
        lerobot = bool(mdoc) and not mdoc.get("server") and (bool(component) or
            mdoc.get("policy_type") in (((controller.get("doc") or {}).get("models") or {}).get("policy_types") or []))
        if why or not ((component and component.get("kind") == "policy") or lerobot):
            why = why or ("it runs an arm policy: a component, a model one trained, or a LeRobot checkpoint of a "
                          "model-running stack (not a model behind a policy server)")
            raise ApiError(400, f"param ENGINE=mujoco: {why}")
        if lerobot or payload.get("recordDataset"):
            # a checkpoint infers, and a recording renders the cameras at the dataset's rate, on the GPU host unless
            # asked otherwise (software rendering on Fargate takes minutes per recorded episode)
            params.setdefault("ENGINE_HOST", "gpu")
    elif "ENGINE_HOST" in params:
        raise ApiError(400, "param ENGINE_HOST applies to a MuJoCo run (params.ENGINE=mujoco)")
    if params.get("ENGINE") != "mujoco" and component and component.get("privileged"):
        raise ApiError(400, f"component {component['name']!r} is privileged (it reads the world's true object poses): "
                            "it runs only on the MuJoCo engine (params.ENGINE=mujoco)")
    if "CONTROL_HOST" in params:              # run the stack on another host family (e.g. arm64), if it fits there
        from robots_sim_contracts.hosts import host_problems

        problems = host_problems(controller.get("doc") or {}, family=params["CONTROL_HOST"])
        if problems:
            raise ApiError(400, f"param CONTROL_HOST: {'; '.join(problems)}")
    # a model behind a policy server (design §5.9): the runner starts it for the run, from a server task the fleet
    # defines (POLICY_SERVER_IMAGES) or from any robots-sim/<name>[:tag] image in the account (the server template)
    sdoc = ((catalog.get("models", model).get("doc") or {}).get("server") or {}) if model else {}
    server = params.get("POLICY_SERVER_IMAGE") or sdoc.get("image")
    if server and str(server) not in POLICY_SERVER_IMAGES and not SERVER_IMAGE_RE.fullmatch(str(server)):
        raise ApiError(400, f"model {model!r} needs policy server {server!r}: one of {sorted(POLICY_SERVER_IMAGES)} or "
                            "an image robots-sim/<name>[:tag] in this account's ECR")
    server_cmd = sdoc.get("command") if server and not params.get("POLICY_SERVER_IMAGE") else None
    return {"robot": payload["robot"], "scene": payload["scene"], "task": payload["task"], "policyServer": server,
            "component": component, "policyServerCommand": server_cmd,
            "controller": payload["controller"], "model": model, "episodes": episodes, "seed": seed, "params": params,
            "recordVideo": bool(payload.get("recordVideo", True)), "liveView": bool(payload.get("liveView", True)),
            "recordDataset": bool(payload.get("recordDataset", False)),
            "name": str(payload.get("name") or "")[:120], "firstMessage": str(payload.get("message") or "")[:MAX_CHAT_CHARS]}


def engine_size(env: dict[str, Any], mujoco: dict[str, Any] | None = None) -> dict[str, int]:
    """The MuJoCo engine task's CPU units and memory (MiB): a LeRobot model inferring on the CPU gets the larger size."""
    from robots_sim_contracts.pricing import MUJOCO_TASK, MUJOCO_VLA_TASK

    m = mujoco or {}
    if env.get("MODEL") and not env.get("COMPONENT_BUNDLE"):
        return {"cpu": int(m.get("vlaCpu") or MUJOCO_VLA_TASK["vcpu"] * 1024),
                "memory": int(m.get("vlaMemory") or MUJOCO_VLA_TASK["gb"] * 1024)}
    return {"cpu": int(m.get("cpu") or MUJOCO_TASK["vcpu"] * 1024), "memory": int(m.get("memory") or MUJOCO_TASK["gb"] * 1024)}


def control_of(header: dict[str, Any]) -> dict[str, Any] | None:
    """The control task's host (family, vCPU, memory) for its cost: as the runner recorded it, else as the run's stack,
    component and CONTROL_HOST choose it. None for a MuJoCo run (the engine's own task runs the policy)."""
    from robots_sim_contracts import hosts

    params = header.get("params") or {}
    if params.get("ENGINE") == "mujoco":
        return None
    family = (header.get("controlHost") or {}).get("family")
    try:
        if family is None:
            comp = header.get("component") or {}
            doc = {"runtime": comp["runtime"]} if comp.get("runtime") else \
                (catalog.get("controllers", header.get("controller") or "").get("doc") or {})
            family = hosts.control_host(doc, params.get("CONTROL_HOST"))["family"]
        f = hosts.FAMILIES[family]
    except (ApiError, KeyError, ValueError):
        return None
    return {"family": family, "vcpu": f["vcpu"], "memory_mib": f["memory_mib"]}


# simulated seconds per wall second of a MuJoCo run whose LeRobot model infers on the CPU (a conservative upper bound,
# so the estimate stays an upper bound; measured: docs/demos.md), and on the GPU host
MUJOCO_VLA_RTF = 0.1
MUJOCO_VLA_GPU_RTF = 0.8         # measured 1.58 (SmolVLA on a T4, EGL cameras: 76 s per 120 s episode)


def estimate_run(header: dict[str, Any], instances: list[dict[str, Any]], launcher: Launcher | None) -> dict | None:
    """The upper estimate a caller reserves before the run starts (every episode to its timeout)."""
    params = header.get("params") or {}
    fleet = list(getattr(launcher, "instance_types", None) or []) or ["g4dn.2xlarge"]
    timeout = max((float(i.get("timeout_s") or 0) for i in instances), default=0.0)
    timeout *= float(params.get("EPISODE_TIMEOUT_SCALE") or 1.0)
    return run_estimate(episodes=len(instances), timeout_s=timeout, kind=str(instances[0].get("kind") or "navigation")
                        if instances else "navigation", engine=str(params.get("ENGINE") or "isaac"),
                        instance_type=fleet[0], control=control_of(header), policy_server=bool(header.get("policyServer")),
                        vla=bool(header.get("model")),
                        mujoco_rtf=(MUJOCO_VLA_GPU_RTF if params.get("ENGINE_HOST") == "gpu" else MUJOCO_VLA_RTF)
                        if header.get("model") else 1.0,
                        engine_host=params.get("ENGINE_HOST"))


def create_run(store: RunStore, launcher: Launcher, artifacts: ArtifactStore, payload: dict[str, Any], *,
               user: str = "anonymous") -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ApiError(400, "body must be a JSON object")
    req = _validate(payload, artifacts)
    instances = make_instances(catalog.task_obj(req["task"]), catalog.scene_obj(req["scene"]), seed=req["seed"],
                               count=req["episodes"], level=float((req.get("params") or {}).get("RANDOMISATION") or 0))
    run_id = time.strftime("%Y%m%d-%H%M%S-", time.gmtime()) + uuid.uuid4().hex[:6]
    now = _now_iso()
    header = {"runId": run_id, "itemId": HEADER, "createdAt": now, "updatedAt": now, **isolation.stamp(user),
              **{k: req[k] for k in ("robot", "scene", "task", "controller", "model", "episodes", "seed", "params",
                                     "recordVideo", "liveView", "recordDataset", "name")},
              **({"policyServer": req["policyServer"]} if req.get("policyServer") else {}),
              **({"policyServerCommand": req["policyServerCommand"]} if req.get("policyServerCommand") else {}),
              **({"component": req["component"]} if req.get("component") else {}),
              "mode": launcher.mode, "status": "queued", "phase": "queued", "prefix": f"runs/{run_id}/",
              "interactive": bool(catalog.get("tasks", req["task"])["doc"].get("interactive"))}
    header["estimate"] = estimate_run(header, instances, launcher)
    store.put(header)
    for inst in instances:
        eid = f"ep-{inst['index'] + 1:03d}"
        store.put({"runId": run_id, "itemId": eid, "episodeId": eid, "status": "queued", "createdAt": now, "updatedAt": now,
                   "instance": {k: inst[k] for k in ("start", "waypoints", "instruction", "timeout_s", "index", "seed",
                                                     "kind", "objects") if k in inst}})
    artifacts.put_json(f"runs/{run_id}/instances.json", instances)
    if header["interactive"] and req["firstMessage"].strip():
        post_chat(store, run_id, {"text": req["firstMessage"]}, user=user)
    return _launch(store, launcher, header)


def _free_live_slot(store: RunStore) -> str | None:
    """A KVS WebRTC slot channel no active run holds (one publisher per SINGLE_MASTER channel), or None."""
    from .live_view import slot_channels  # local: live_view imports the router only

    slots = [s.strip() for s in os.environ.get("KVS_SLOT_CHANNELS", "").split(",") if s.strip()] or slot_channels()
    if not slots:
        return None
    busy = {h.get("liveChannel") for h in store.list_headers() if h.get("status") not in TERMINAL}
    return next((s for s in slots if s not in busy), None)


def _firmware_model(header: dict[str, Any]) -> bool:
    """Is the run's model one its robot's simulated firmware runs (as opposed to one its control stack loads)?"""
    name = header.get("model")
    if not name:
        return False
    try:
        return name in (catalog.get("robots", header["robot"]).get("firmware_models") or []) and \
            not (catalog.get("controllers", header["controller"])["doc"].get("models") or {}).get("policy_types")
    except ApiError:
        return False


def _model_prefix(name: str | None) -> str | None:
    """A trained model's package lives where its training job published it (design §5.10), not under packages/."""
    if not name:
        return None
    try:
        return catalog.get("models", name).get("package_prefix")
    except ApiError:
        return None


def _launch(store: RunStore, launcher: Launcher, header: dict[str, Any]) -> dict[str, Any]:
    run_id = header["runId"]
    env = {"RUN_ID": run_id, "ROBOT": header["robot"], "SCENE": header["scene"], "TASK": header["task"],
           "CONTROLLER": header["controller"], "EPISODES": str(header["episodes"]), "SEED": str(header["seed"]),
           **({"MODEL": header["model"]} if header.get("model") else {}),
           **({"MODEL_PREFIX": p} if (p := _model_prefix(header.get("model"))) else {}),
           **({"FIRMWARE_MODEL": "1"} if _firmware_model(header) else {}),
           **({"POLICY_SERVER": header["policyServer"]} if header.get("policyServer") else {}),
           **({"POLICY_SERVER_COMMAND": json.dumps(list(header["policyServerCommand"]))}
              if header.get("policyServerCommand") else {}),
           **({"COMPONENT_BUNDLE": c["bundle"], "COMPONENT_ENTRY": c["entry"], "COMPONENT_RUNTIME": c["runtime"],
              "COMPONENT_KIND": c.get("kind", "policy"), **({"COMPONENT_PRIVILEGED": "1"} if c.get("privileged") else {}),
              "COMPONENT_PARAMS": json.dumps(c["params"])} if (c := header.get("component")) else {}),
           "RECORD_VIDEO": "1" if header.get("recordVideo", True) else "0",
           # bag everything the LeRobot export reads (an arm's cameras are left out of the bag otherwise)
           "RECORD_DATASET": "1" if header.get("recordDataset") else "0",
           **{k: str(v) for k, v in (header.get("params") or {}).items()}}
    slot = _free_live_slot(store) if launcher.mode == "live" and header.get("liveView", True) else None
    if slot:
        env["KVS_CHANNEL"] = slot
    res = launcher.launch(run_id, {**env, **run_secrets()})
    now = _now_iso()
    if "ecsTaskArn" in res:
        attrs: dict[str, Any] = {"status": "queued", "phase": "queued", "ecsTaskArn": res["ecsTaskArn"], "queuedAt": now,
                                 # every attempt's task, so deleting the run also deletes the logs of retries
                                 "taskArns": [*(header.get("taskArns") or []), res["ecsTaskArn"]],
                                 "updatedAt": now, "failureReason": None, "infrastructureFailure": False,
                                 "liveChannel": slot, "launchPending": None}
    elif launcher.mode == "live" and "RESOURCE:" in str(res.get("error")) \
            and int(header.get("capacityRelaunches", 0)) < CAPACITY_LAUNCHES:
        # every fleet instance is busy and ECS refused at once: the run waits, and the watcher launches it when a task
        # stops (start_pending), as it relaunches a task that fails to place later
        attrs = {"status": "queued", "phase": "capacity_wait", "launchPending": True, "updatedAt": now,
                 "queuedAt": header.get("queuedAt") or now, "capacityRelaunches": int(header.get("capacityRelaunches", 0)),
                 "note": f"Every fleet instance is busy ({res['error'][:160]}); the run starts when one frees up."}
    else:
        attrs = {"status": "failed", "phase": "error", "failureReason": res.get("error", "launch failed"), "finishedAt": now,
                 "updatedAt": now, "infrastructureFailure": True,
                 "note": "Stub mode: no simulation fleet on this deployment; nothing ran." if launcher.mode == "stub" else None}
        for ep in store.get_run(run_id):
            if is_episode(ep) and ep.get("status") not in TERMINAL:
                store.update(run_id, ep["itemId"], {"status": "failed", "failureReason": "run could not be launched",
                                                    "infrastructureFailure": True, "updatedAt": now})
    store.update(run_id, HEADER, attrs)
    return describe_run(store, run_id)


CAPACITY_LAUNCHES = int(os.environ.get("CAPACITY_RELAUNCHES", "12"))


def start_pending(store: RunStore, launcher: Launcher, limit: int = 1) -> list[str]:
    """Launch the oldest runs that wait for a free fleet instance (``launchPending``), ``limit`` at a time: called by
    the watcher whenever a run's task stops, so a run refused for capacity starts once capacity is back."""
    pending = sorted((h for h in store.list_headers() if h.get("launchPending") and h.get("status") == "queued"
                      and not h.get("deleting")), key=lambda h: h.get("queuedAt") or h.get("createdAt") or "")
    started = []
    for h in pending[:limit]:
        n = int(h.get("capacityRelaunches", 0)) + 1
        store.update(h["runId"], HEADER, {"capacityRelaunches": n})
        _launch(store, launcher, {**h, "capacityRelaunches": n})
        started.append(h["runId"])
    return started


def _is_arm(robot: str | None) -> bool:
    try:
        return catalog.get("robots", robot or "")["doc"]["base"]["type"] == "arm"
    except (ApiError, KeyError, TypeError):
        return False


def launch_timeline(header: dict[str, Any], metrics: dict[str, Any], launcher: "Launcher | None",
                    store: "RunStore | None" = None) -> dict[str, Any]:
    """The run's launch steps (``progress.launch_progress``). While the task has not started its containers yet,
    the live ECS facts (image pull) come from DescribeTasks and, while it waits for an instance, the fleet's
    (Auto Scaling instances and activities); later, from the run. The instance a task lands on is recorded on the
    run the first time it is seen, so a finished run still shows it."""
    ecs = fleet_now = None
    active = launcher is not None and header.get("status") not in TERMINAL and header.get("ecsTaskArn")
    if active and (header.get("phase") in (None, "queued", "capacity_wait") or not header.get("instanceType")):
        ecs = launcher.describe_task(header["ecsTaskArn"])
        if (not ecs or ecs.get("lastStatus") == "PROVISIONING") and header.get("phase") in (None, "queued", "capacity_wait"):
            fleet_now = launcher.describe_fleet()
        if ecs and ecs.get("containerInstanceArn") and not header.get("instanceType"):
            inst = launcher.describe_instance(ecs["containerInstanceArn"])
            if inst and inst.get("instanceType"):
                header = {**header, **{k: v for k, v in (("instanceType", inst["instanceType"]),
                                                         ("instanceId", inst.get("instanceId")),
                                                         ("instanceAz", inst.get("az"))) if v}}
                if store is not None:
                    store.update(header["runId"], HEADER, {k: header[k] for k in ("instanceType", "instanceId", "instanceAz")
                                                           if k in header})
    return progress.launch_progress(header, metrics, ecs=ecs, fleet=fleet_now, arm=_is_arm(header.get("robot")),
                                    capacity_wait_s=CAPACITY_WAIT_S)


def describe_run(store: RunStore, run_id: str, launcher: "Launcher | None" = None) -> dict[str, Any]:
    items = store.get_run(run_id)
    if not items:
        raise RunNotFound(run_id)
    header = next((i for i in items if i.get("itemId") == HEADER), {"runId": run_id, "itemId": HEADER})
    episodes = sorted((i for i in items if is_episode(i)), key=lambda r: r.get("itemId", ""))
    out = dict(header)
    if header.get("status") == "queued":
        t0 = _parse_iso(header.get("queuedAt") or header.get("createdAt"))
        out["queuedForS"] = round(time.time() - t0) if t0 else None
        if t0 and time.time() - t0 > CAPACITY_WAIT_S:
            out["phase"] = "capacity_wait"
            out["note"] = "No GPU instance available yet (EC2 capacity or quota). ECS keeps trying; retry if the run fails."
    verdicts = [e.get("verdict") for e in episodes if e.get("status") in ("succeeded", "failed") and e.get("verdict")]
    m = aggregate(verdicts)
    m.update(total=len(episodes), done=sum(1 for e in episodes if e.get("status") in TERMINAL),
             running=sum(1 for e in episodes if e.get("status") == "running"),
             infrastructureFailures=sum(1 for e in episodes if e.get("status") == "failed" and is_infrastructure_failure(e)))
    out["metrics"] = m
    out["launch"] = launch_timeline(header, m, launcher, store if launcher is not None else None)
    for k in ("instanceType", "instanceId", "instanceAz"):           # recorded just now, on first sight
        if out["launch"].get("instance", {}).get(k) and not out.get(k):
            out[k] = out["launch"]["instance"][k]
    t0 = _parse_iso(header.get("createdAt"))
    t1 = _parse_iso(header.get("finishedAt")) if header.get("status") in TERMINAL else time.time()
    # design §1.1 F20; a run nobody watched while it ran has no instance recorded: the fleet's type when it has one
    fleet = list(getattr(launcher, "instance_types", None) or [])
    basis = out if out.get("instanceType") or len(fleet) != 1 else {**out, "instanceType": fleet[0]}
    out["cost"] = run_cost(basis, seconds=(t1 - t0) if t0 and t1 else None, control=control_of(header),
                           policy_server=bool(header.get("policyServer")))
    out["episodes"] = episodes
    return out


COMPARE_KEYS = ("scene", "task", "seed")


def compare(store: RunStore, run_a: str, run_b: str) -> dict[str, Any]:
    """Two runs on the same episodes (scene, task, seed: the instances are generated from them): what differs (robot,
    control stack, model...) and whether one is better (design §5.11; robots_sim_contracts.stats.compare_runs)."""
    from robots_sim_contracts.stats import compare_runs

    a, b = describe_run(store, run_a), describe_run(store, run_b)
    mismatch = [k for k in COMPARE_KEYS if a.get(k) != b.get(k)]
    if mismatch:
        raise ApiError(400, f"runs {run_a} and {run_b} differ in {mismatch}: they did not run the same episodes")

    def eps(r: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"index": (e.get("instance") or {}).get("index"), "verdict": e.get("verdict")} for e in r["episodes"]
                if e.get("status") in ("succeeded", "failed") and e.get("verdict")]
    res = compare_runs(eps(a), eps(b))
    side = lambda r: {k: r.get(k) for k in ("runId", "name", "robot", "controller", "model", "status", "episodes")}  # noqa: E731
    return {"a": {**side(a), **res["a"]}, "b": {**side(b), **res["b"]},
            "same": {k: a.get(k) for k in COMPARE_KEYS},
            "differs": [k for k in ("robot", "controller", "model", "params", "component") if a.get(k) != b.get(k)],
            **{k: v for k, v in res.items() if k not in ("a", "b")}}


def list_runs(store: RunStore, limit: int = 50, visible=None) -> list[dict[str, Any]]:
    """The newest runs (``visible``: the caller's filter, isolation.predicate, applied before the limit)."""
    headers = sorted(isolation.keep(store.list_headers(), visible), key=lambda h: h.get("createdAt", ""), reverse=True)[:limit]
    out = []
    for h in headers:
        try:
            d = describe_run(store, h["runId"])
        except RunNotFound:
            continue
        d.pop("episodes", None)
        d["launch"] = {k: d["launch"].get(k) for k in ("current", "elapsedS")}      # the list shows the current step
        out.append(d)
    return out


def cancel_run(store: RunStore, launcher: Launcher, run_id: str) -> dict[str, Any]:
    items = store.get_run(run_id)
    if not items:
        raise RunNotFound(run_id)
    now = _now_iso()
    header = next(i for i in items if i["itemId"] == HEADER)
    if header.get("status") not in TERMINAL and header.get("ecsTaskArn"):
        launcher.cancel(header["ecsTaskArn"], f"cancelled by API {now}")
        # its control task (the runner stops it on SIGTERM; this is for a runner that cannot any more)
        try:
            for arn in launcher.live_tasks(run_id):
                if arn != header["ecsTaskArn"]:
                    launcher.cancel(arn, f"run cancelled by API {now}")
        except Exception:  # noqa: BLE001 - best effort: the watcher and the control task's idle exit stop it too
            pass
    for e in items:
        if is_episode(e) and e.get("status") not in TERMINAL:
            store.update(run_id, e["itemId"], {"status": "cancelled", "updatedAt": now, "failureReason": "cancelled"})
    if header.get("status") not in TERMINAL:
        store.update(run_id, HEADER, {"status": "cancelled", "phase": "cancelled", "finishedAt": now, "updatedAt": now})
    return describe_run(store, run_id)


def retry_run(store: RunStore, launcher: Launcher, run_id: str) -> dict[str, Any]:
    """Re-launch a failed/cancelled run for the episodes that have no verdict yet (the runner skips scored ones)."""
    items = store.get_run(run_id)
    if not items:
        raise RunNotFound(run_id)
    header = next(i for i in items if i["itemId"] == HEADER)
    if header.get("deleting"):
        raise ApiError(409, "run is being deleted")
    if header.get("status") not in TERMINAL:
        raise ApiError(409, "run is still active")
    pending = [e for e in items if is_episode(e) and not e.get("verdict")]
    if not pending:
        raise ApiError(409, "every episode already has a verdict")
    now = _now_iso()
    for e in pending:
        store.update(run_id, e["itemId"], {"status": "queued", "updatedAt": now, "failureReason": None,
                                           "infrastructureFailure": None})
    store.update(run_id, HEADER, {"retries": int(header.get("retries", 0)) + 1, "updatedAt": now})
    return _launch(store, launcher, header)


DELETE_FORCE_AFTER_S = int(os.environ.get("DELETE_FORCE_AFTER_S", str(15 * 60)))


def purge_run(store: RunStore, artifacts: ArtifactStore, logs: "TaskLogs | None", run_id: str,
              header: dict[str, Any] | None = None) -> dict[str, Any]:
    """Delete everything a run left behind: its artefacts in S3 (instances, traces, verdicts, video, bags, live
    snapshot), its tasks' log streams, and its DynamoDB items (header, episodes, chat). The header goes last, so a
    failure part-way leaves a run that can be deleted again."""
    header = header or next((i for i in store.get_run(run_id) if i.get("itemId") == HEADER), {})
    task_arns = list(dict.fromkeys([*(header.get("taskArns") or []), *([header["ecsTaskArn"]] if header.get("ecsTaskArn") else [])]))
    objects = artifacts.delete_prefix(header.get("prefix") or f"runs/{run_id}/")
    streams = logs.delete(task_arns) if logs else 0
    items = store.delete_run(run_id)
    return {"runId": run_id, "deleted": True, "objects": objects, "logStreams": streams, "items": items}


def delete_run(store: RunStore, launcher: Launcher, artifacts: ArtifactStore, logs: "TaskLogs | None",
               run_id: str, *, user: str = "anonymous") -> tuple[int, dict[str, Any]]:
    """Delete a run and all its resources.

    A finished run (or one whose task is gone) is purged now -> 200. A run whose task may still write (it is
    queued or running) is stopped and marked ``deleting``; the stopped-task watcher purges it once ECS reports the
    task STOPPED -> 202. Calling again after DELETE_FORCE_AFTER_S purges regardless (lost event, stuck task).
    """
    items = store.get_run(run_id)
    if not items:
        raise RunNotFound(run_id)
    header = next((i for i in items if i.get("itemId") == HEADER), {"runId": run_id, "itemId": HEADER})
    t0 = _parse_iso(header.get("deleteRequestedAt"))
    forced = t0 is not None and time.time() - t0 > DELETE_FORCE_AFTER_S
    alive = [] if forced else alive_tasks(launcher, run_id, header)
    if alive:
        now = _now_iso()
        if not header.get("deleting"):
            for arn in alive:
                if arn != "unknown":
                    launcher.cancel(arn, f"run deleted by {user} {now}")
            known = [a for a in alive if a != "unknown"]
            store.update(run_id, HEADER, {"deleting": True, "deleteRequestedAt": now, "deleteRequestedBy": user,
                                          "updatedAt": now,
                                          "taskArns": list(dict.fromkeys([*(header.get("taskArns") or []), *known]))})
        return 202, {"runId": run_id, "deleting": True,
                     "note": "Stopping the run's task; its data is deleted as soon as the task has stopped."}
    return 200, purge_run(store, artifacts, logs, run_id, header)


def episode_artifacts(store: RunStore, artifacts: ArtifactStore, run_id: str, episode_id: str) -> dict[str, Any]:
    items = store.get_run(run_id)
    if not items:
        raise RunNotFound(run_id)
    item = next((i for i in items if i["itemId"] == episode_id), None)
    if item is None:
        raise ApiError(404, "episode not found")
    keys = item.get("artifacts") or {}
    return {"runId": run_id, "episodeId": episode_id, "keys": keys,
            "urls": {k: artifacts.presign(v) for k, v in keys.items() if isinstance(v, str) and not v.endswith("/")}}


def live_status(store: RunStore, artifacts: ArtifactStore, run_id: str) -> dict[str, Any]:
    """What the UI needs to show a run live: the KVS slot (if any) and the latest robot-camera snapshot."""
    items = store.get_run(run_id)
    if not items:
        raise RunNotFound(run_id)
    header = next(i for i in items if i["itemId"] == HEADER)
    active = header.get("status") not in TERMINAL
    running = next((i for i in items if is_episode(i) and i.get("status") == "running"), None)
    snap_key = f"runs/{run_id}/live/front.jpg"
    return {"runId": run_id, "active": active, "phase": header.get("phase"),
            "episodeId": running["itemId"] if running else None,
            "liveChannel": header.get("liveChannel") if active else None,
            "snapshotUrl": artifacts.presign(snap_key, 300) if active and header.get("snapshotAt") else None,
            "snapshotAt": header.get("snapshotAt")}


MAX_CHAT_CHARS = 2000
_last_ms = [0]


def _chat_ms() -> int:
    """Strictly increasing per process, so two messages in one millisecond keep their order."""
    ms = max(int(time.time() * 1000), _last_ms[0] + 1)
    _last_ms[0] = ms
    return ms


def post_chat(store: RunStore, run_id: str, payload: dict[str, Any], *, user: str) -> dict[str, Any]:
    """Queue an operator message for the run's agent; the runner delivers it to the control stack."""
    items = store.get_run(run_id)
    if not items:
        raise RunNotFound(run_id)
    header = next(i for i in items if i["itemId"] == HEADER)
    if not header.get("interactive"):
        raise ApiError(409, "this run is not a chat session")
    if header.get("status") in TERMINAL:
        raise ApiError(409, f"the session has ended ({header.get('status')})")
    text = str((payload or {}).get("text") or "").strip()
    if not text or len(text) > MAX_CHAT_CHARS:
        raise ApiError(400, f"'text' must be 1..{MAX_CHAT_CHARS} characters")
    item = {"runId": run_id, "itemId": f"{CHAT}{_chat_ms():013d}#{uuid.uuid4().hex[:6]}", "role": "user", "text": text,
            "status": "pending", "createdAt": _now_iso(), "createdBy": user}
    store.put(item)
    return item


def list_chat(store: RunStore, run_id: str, after: str | None = None) -> dict[str, Any]:
    items = store.get_run(run_id)
    if not items:
        raise RunNotFound(run_id)
    header = next(i for i in items if i["itemId"] == HEADER)
    msgs = sorted((i for i in items if i["itemId"].startswith(CHAT) and (not after or i["itemId"] > after)),
                  key=lambda i: i["itemId"])
    return {"runId": run_id, "active": header.get("status") not in TERMINAL, "phase": header.get("phase"),
            "agentReady": header.get("chatReady", False), "messages": msgs}


# ----------------------------------------------------------------------------- routes


def register_routes(router: Router, store: RunStore, launcher: Launcher, artifacts: ArtifactStore, prefix: str = "/v1",
                    logs: "TaskLogs | None" = None) -> None:
    def _nf(fn):
        def wrapped(req: Request):
            try:
                return fn(req)
            except RunNotFound:
                raise ApiError(404, "run not found")
        return wrapped

    router.add("POST", f"{prefix}/runs", lambda req: (202, create_run(store, launcher, artifacts, req.body, user=req.user)))
    router.add("GET", f"{prefix}/components",
               lambda req: {"items": list_components(artifacts, req.query.get("robot") or None, req=req)})
    router.add("GET", f"{prefix}/runs", lambda req: {"items": list_runs(store, min(int(req.query.get("limit", 50)), 200),
                                                                         visible=isolation.predicate(req, "run", "runId"))})
    router.add("GET", f"{prefix}/runs/{{runId}}", _nf(lambda req: describe_run(store, req.path_params["runId"], launcher)))
    def _compare(req: Request) -> dict[str, Any]:
        ids = [x for x in str(req.query.get("runs", "")).split(",") if x]
        if len(ids) != 2:
            raise ApiError(400, "'runs' must name two run ids: ?runs=<a>,<b>")
        try:
            return compare(store, ids[0], ids[1])
        except RunNotFound as e:
            raise ApiError(404, f"run {e} not found") from e
    router.add("GET", f"{prefix}/compare", _compare)
    router.add("POST", f"{prefix}/runs/{{runId}}/cancel", _nf(lambda req: cancel_run(store, launcher, req.path_params["runId"])))
    router.add("DELETE", f"{prefix}/runs/{{runId}}",
               _nf(lambda req: delete_run(store, launcher, artifacts, logs, req.path_params["runId"], user=req.user)))
    router.add("POST", f"{prefix}/runs/{{runId}}/retry", _nf(lambda req: retry_run(store, launcher, req.path_params["runId"])))
    router.add("GET", f"{prefix}/runs/{{runId}}/live", _nf(lambda req: live_status(store, artifacts, req.path_params["runId"])))
    router.add("GET", f"{prefix}/runs/{{runId}}/chat",
               _nf(lambda req: list_chat(store, req.path_params["runId"], req.query.get("after"))))
    router.add("POST", f"{prefix}/runs/{{runId}}/chat",
               _nf(lambda req: (202, post_chat(store, req.path_params["runId"], req.body, user=req.user))))
    router.add("GET", f"{prefix}/runs/{{runId}}/episodes/{{episodeId}}/artifacts",
               _nf(lambda req: episode_artifacts(store, artifacts, req.path_params["runId"], req.path_params["episodeId"])))
