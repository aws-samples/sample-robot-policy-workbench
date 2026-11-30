"""The control stack as its own task (design §3.8): host families, the runner's control-task launcher, the
watcher stopping a run's control task, the launch timeline's control step."""
from __future__ import annotations

from pathlib import Path

import pytest

from robots_sim_contracts.hosts import FAMILIES, control_host, host_problems
from robots_sim_contracts.packages import load_controller
from robots_sim_runner.control_task import ControlTask, own_network, task_ip

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "packages"


# ---------------------------------------------------------------------------------------------- host families
@pytest.mark.parametrize("name, family", [("nav2_waypoints", "cpu"), ("fm_agent", "cpu"), ("smolvla", "gpu")])
def test_reference_stacks_hosts(name, family):
    doc = load_controller(name, PKG).doc
    h = control_host(doc)
    assert h["family"] == family and h["taskFamily"] == f"robots-sim-control-{family}"
    assert host_problems(doc) == []


def test_host_defaults_and_problems():
    assert control_host({})["family"] == "cpu"
    assert control_host({"runtime": "vla"})["family"] == "gpu"
    assert control_host({"requires": ["gpu"]})["family"] == "gpu"
    assert "needs a GPU" in host_problems({"runtime": "vla", "host": {"family": "cpu"}})[0]
    assert any("memory_mib" in p for p in host_problems({"host": {"family": "cpu", "memory_mib": 999999}}))
    assert any("gpu_memory_gb" in p for p in host_problems({"host": {"family": "gpu", "gpu_memory_gb": 80}}))
    assert "must be one of" in host_problems({"host": {"family": "tpu"}})[0]
    assert FAMILIES["cpu"]["gpu_memory_gb"] == 0 and "vla" not in FAMILIES["cpu"]["runtimes"]


# ---------------------------------------------------------------------------------------------- the launcher
CFG = {"cluster": "arn:cluster", "securityGroups": ["sg-ctl"],
       "subnets": {"eu-west-2a": "subnet-a", "eu-west-2b": "subnet-b"},
       "families": {"cpu": {"taskDefinition": "robots-sim-control-cpu", "capacityProvider": "FARGATE"},
                    "gpu": {"taskDefinition": "robots-sim-control-gpu", "capacityProvider": "robots-sim-control-gpu"}},
       "container": "control", "port": 8082, "bridgePort": 7447}


class FakeEcs:
    def __init__(self):
        self.runs, self.stops, self.status = [], [], "PROVISIONING"

    def run_task(self, **kw):
        self.runs.append(kw)
        return {"tasks": [{"taskArn": "arn:task/ctl1", "lastStatus": "PROVISIONING"}]}

    def describe_tasks(self, cluster, tasks):
        t = {"taskArn": tasks[0], "lastStatus": self.status, "availabilityZone": "eu-west-2a"}
        if self.status in ("RUNNING", "STOPPED"):
            t["attachments"] = [{"type": "ElasticNetworkInterface",
                                 "details": [{"name": "privateIPv4Address", "value": "10.0.5.9"}]}]
        if self.status == "STOPPED":
            t.update(desiredStatus="STOPPED", stoppedReason="Essential container in task exited",
                     containers=[{"name": "control", "exitCode": 1}])
        return {"tasks": [t]}

    def stop_task(self, **kw):
        self.stops.append(kw)


ENV = {"RUN_ID": "r1", "ROBOT": "rover", "SCENE": "s", "CONTROLLER": "nav2_waypoints", "CONTROL_TOKEN": "tok",
       "BRIDGE_PASSWORD": "pw", "TASK": "not-forwarded", "RUNS_TABLE": "not-forwarded", "MODEL": ""}


@pytest.mark.parametrize("family, subnets", [("cpu", ["subnet-a"]), ("gpu", ["subnet-a", "subnet-b"])])
def test_launch(family, subnets):
    ecs = FakeEcs()
    ct = ControlTask(CFG, "r1", ecs)
    assert ct.launch(family, ENV, sim_ip="10.0.1.2", az="eu-west-2a") == "arn:task/ctl1"
    kw = ecs.runs[0]
    assert kw["taskDefinition"] == f"robots-sim-control-{family}"
    assert kw["capacityProviderStrategy"] == [{"capacityProvider": CFG["families"][family]["capacityProvider"], "weight": 1}]
    assert kw["networkConfiguration"]["awsvpcConfiguration"]["subnets"] == subnets   # cpu: next to the simulator
    assert kw["networkConfiguration"]["awsvpcConfiguration"]["securityGroups"] == ["sg-ctl"]
    assert kw["startedBy"] == "run:r1"                                    # found with the run's other tasks
    env = {e["name"]: e["value"] for e in kw["overrides"]["containerOverrides"][0]["environment"]}
    assert env["BRIDGE_CONNECT"] == "tcp/10.0.1.2:7447" and env["CONTROL_TOKEN"] == "tok" and env["BRIDGE_PASSWORD"] == "pw"
    assert "TASK" not in env and "RUNS_TABLE" not in env and "MODEL" not in env


def test_a_policy_server_family_runs_its_own_container_and_gets_no_bridge(monkeypatch):
    """The run's policy server starts like a control task, with its container, port and variables."""
    cfg = {**CFG, "families": {**CFG["families"], "policy-simvla": {
        "taskDefinition": "robots-sim-policy-simvla", "capacityProvider": "robots-sim-control-gpu", "container": "server",
        "port": 8000, "server": True, "forward": ["RUN_ID", "MODEL", "MODEL_PREFIX"]}}}
    ecs = FakeEcs()
    monkeypatch.setattr(ControlTask, "DESCRIBE_EVERY_S", 0.0)
    ct = ControlTask(cfg, "r1", ecs)
    ct.launch("policy-simvla", {**ENV, "MODEL": "lift_simvla", "MODEL_PREFIX": "training/t/published"},
              sim_ip="10.0.1.2", az="eu-west-2a")
    kw = ecs.runs[0]
    over = kw["overrides"]["containerOverrides"][0]
    env = {e["name"]: e["value"] for e in over["environment"]}
    assert over["name"] == "server" and kw["taskDefinition"] == "robots-sim-policy-simvla"
    assert env == {"RUN_ID": "r1", "MODEL": "lift_simvla", "MODEL_PREFIX": "training/t/published"}   # no bridge, no token
    ecs.status = "RUNNING"
    assert ct.wait_url(5) == "ws://10.0.5.9:8000"


def test_wait_url_and_stop(monkeypatch):
    ecs = FakeEcs()
    ct = ControlTask(CFG, "r1", ecs)
    monkeypatch.setattr(ControlTask, "DESCRIBE_EVERY_S", 0.0)
    ct.launch("cpu", ENV, sim_ip="10.0.1.2", az="eu-west-2a")
    seen = []

    def report():
        seen.append(ct.task["lastStatus"])
        ecs.status = "RUNNING"

    assert ct.wait_url(5, report=report) == "http://10.0.5.9:8082"
    assert seen == ["PROVISIONING"] and ct.status()["az"] == "eu-west-2a" and ct.status()["ip"] == "10.0.5.9"
    ct.stop("done")
    assert ecs.stops[0]["task"] == "arn:task/ctl1"


def test_stopped_control_task_fails_fast(monkeypatch):
    ecs = FakeEcs()
    ecs.status = "STOPPED"
    ct = ControlTask(CFG, "r1", ecs)
    monkeypatch.setattr(ControlTask, "DESCRIBE_EVERY_S", 0.0)
    ct.launch("gpu", ENV, sim_ip="10.0.1.2", az="eu-west-2a")
    with pytest.raises(RuntimeError, match="Essential container"):
        ct.wait_url(5)


def test_cpu_launch_falls_back_to_any_az():
    class OneAzFull(FakeEcs):
        def run_task(self, **kw):
            self.runs.append(kw)
            if kw["networkConfiguration"]["awsvpcConfiguration"]["subnets"] == ["subnet-a"]:
                return {"tasks": [], "failures": [{"reason": "Capacity is unavailable at this time"}]}
            return {"tasks": [{"taskArn": "arn:task/ctl2"}]}

    ecs = OneAzFull()
    assert ControlTask(CFG, "r1", ecs).launch("cpu", ENV, sim_ip="10.0.1.2", az="eu-west-2a") == "arn:task/ctl2"
    assert [r["networkConfiguration"]["awsvpcConfiguration"]["subnets"] for r in ecs.runs] == \
        [["subnet-a"], ["subnet-a", "subnet-b"]]


def test_describe_errors_are_tolerated_then_fatal(monkeypatch):
    from robots_sim_runner.control_task import ControlTaskStopped

    class Flaky(FakeEcs):
        def describe_tasks(self, cluster, tasks):
            raise ConnectionError("throttled")

    monkeypatch.setattr(ControlTask, "DESCRIBE_EVERY_S", 0.0)
    ct = ControlTask(CFG, "r1", Flaky())
    ct.launch("cpu", ENV, sim_ip="10.0.1.2", az="eu-west-2a")
    for _ in range(ControlTask.MAX_DESCRIBE_ERRORS - 1):
        assert ct.describe()["taskArn"] == "arn:task/ctl1"           # the last known state
    with pytest.raises(ControlTaskStopped, match="unobservable"):
        ct.describe()


def test_launch_failure_is_reported():
    class Full(FakeEcs):
        def run_task(self, **kw):
            return {"tasks": [], "failures": [{"reason": "RESOURCE:GPU"}]}

    with pytest.raises(RuntimeError, match="RESOURCE:GPU"):
        ControlTask(CFG, "r1", Full()).launch("gpu", ENV, sim_ip="10.0.1.2", az=None)


def test_own_network_from_task_metadata():
    meta = {"AvailabilityZone": "eu-west-2b",
            "Containers": [{"Name": "init"}, {"Name": "runner", "Networks": [{"IPv4Addresses": ["10.0.3.4"]}]}]}
    assert own_network(meta) == ("10.0.3.4", "eu-west-2b")
    assert own_network(None) == (None, None)
    assert task_ip({}) is None


# ---------------------------------------------------------------------------------------------- watcher + timeline
def test_watcher_stops_the_control_task_of_a_dead_run():
    from robots_sim_api.runs import HEADER, InMemoryRunStore, Launcher
    from robots_sim_api.watcher import handle_stopped

    class L(Launcher):
        def __init__(self):
            self.cancelled = []

        def launch(self, run_id, env):
            return {}

        def live_tasks(self, run_id):
            return ["arn:run-task", "arn:control-task"]

        def cancel(self, arn, reason):
            self.cancelled.append(arn)

    store, launcher = InMemoryRunStore(), L()
    store.put({"runId": "r1", "itemId": HEADER, "status": "running", "ecsTaskArn": "arn:run-task"})
    ev = {"detail": {"lastStatus": "STOPPED", "taskArn": "arn:run-task", "stoppedReason": "Host EC2 terminated",
                     "overrides": {"containerOverrides": [{"environment": [{"name": "RUN_ID", "value": "r1"}]}]}}}
    out = handle_stopped(ev, store, None, None, launcher)
    assert out["marked"] == "failed" and launcher.cancelled == ["arn:control-task"]
    # the control task's own STOPPED event never fails the run
    store.put({"runId": "r2", "itemId": HEADER, "status": "running", "ecsTaskArn": "arn:run2"})
    ev2 = {"detail": {"lastStatus": "STOPPED", "taskArn": "arn:ctl2",
                      "overrides": {"containerOverrides": [{"environment": [{"name": "RUN_ID", "value": "r2"}]}]}}}
    assert "ignored" in handle_stopped(ev2, store, None, None, launcher)


def test_timeline_control_step_shows_the_control_task():
    from robots_sim_api.progress import control_detail

    st = {"reachable": False, "task": {"family": "gpu", "lastStatus": "PROVISIONING"}}
    d = control_detail(st, True, False, {"label": "GPU (g4dn.xlarge)"})
    assert "GPU (g4dn.xlarge)" in d and "instance starts" in d
    st["task"].update(lastStatus="PENDING", pullStartedAt="2026-11-13T10:00:00Z")
    assert "downloading the control image" in control_detail(st, True, False, None)
    assert "joint states" in control_detail({"reachable": True, "jointStates": 3, "task": {"lastStatus": "RUNNING"}},
                                            True, True)


def test_a_server_image_without_a_family_gets_one_from_the_template():
    from robots_sim_runner.control_task import ControlTask, ControlTaskStopped

    class ECS:
        def __init__(self):
            self.registered = []

        def describe_task_definition(self, taskDefinition):
            assert taskDefinition == "robots-sim-policy-simvla"
            return {"taskDefinition": {"containerDefinitions": [
                {"name": "server", "image": "1.dkr.ecr.eu-west-2.amazonaws.com/robots-sim/simvla:latest",
                 "entryPoint": ["python3", "-m", "robots_sim_simvla.serve"], "command": []}],
                "taskRoleArn": "r", "executionRoleArn": "e", "networkMode": "awsvpc"}}

        def register_task_definition(self, **kw):
            self.registered.append(kw)

    cfg = {"families": {}, "serverTemplate": {"taskDefinition": "robots-sim-policy-simvla", "container": "server",
                                              "capacityProvider": "cp", "server": True, "port": 8000}}
    ecs = ECS()
    t = ControlTask(cfg, "run1", ecs)
    fam = t.image_family("robots-sim/my-server:v2", ["python3", "-m", "my.serve"])
    reg = ecs.registered[0]
    c = reg["containerDefinitions"][0]
    assert c["image"] == "1.dkr.ecr.eu-west-2.amazonaws.com/robots-sim/my-server:v2" and c["entryPoint"] == ["python3", "-m", "my.serve"]
    assert reg["family"].startswith("robots-sim-policy-image-") and reg["taskRoleArn"] == "r"
    assert cfg["families"][fam]["taskDefinition"] == reg["family"] and cfg["families"][fam]["server"]
    assert t.image_family("robots-sim/my-server:v2", ["python3", "-m", "my.serve"]) == fam and len(ecs.registered) == 1
    try:
        t.image_family("docker.io/evil/x", None)
        raise AssertionError("an image outside the account was accepted")
    except ControlTaskStopped:
        pass
