"""API tests against the in-memory store, a fake launcher and the local packages (no AWS)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from fixture_packages import TREE  # noqa: E402
os.environ["PACKAGES_DIR"] = str(TREE)

from robots_sim_api import catalog  # noqa: E402
from robots_sim_api.app import build_app  # noqa: E402
from robots_sim_api.runs import ArtifactStore, HEADER, InMemoryRunStore, Launcher, StubLauncher  # noqa: E402


class FakeLauncher(Launcher):
    mode = "live"

    def __init__(self):
        self.launched, self.cancelled = [], []

    def launch(self, run_id, env):
        self.launched.append((run_id, env))
        return {"ecsTaskArn": f"arn:aws:ecs:eu-west-2:1:task/c/{len(self.launched)}"}

    def cancel(self, arn, reason):
        self.cancelled.append(arn)


def call(app, method, path, body=None, email="user@example.com", groups=None):
    from urllib.parse import parse_qsl

    raw, _, qs = path.partition("?")      # API Gateway passes the query string separately from rawPath
    claims = {"cognito:username": email, **({"cognito:groups": groups} if groups is not None else {})}
    ev = {"requestContext": {"http": {"method": method}, "authorizer": {"jwt": {"claims": claims}}},
          "rawPath": raw, "queryStringParameters": dict(parse_qsl(qs)) or None,
          "body": json.dumps(body) if body is not None else None}
    res = app.dispatch(ev)
    return res["statusCode"], (json.loads(res["body"]) if res["body"] else None)


@pytest.fixture()
def env():
    catalog._CACHE.update(at=0.0, data=None)
    store, launcher = InMemoryRunStore(), FakeLauncher()
    return build_app(store, launcher, ArtifactStore(None)), store, launcher


RUN = {"robot": "rover", "scene": "warehouse_demo", "task": "waypoint_nav", "controller": "nav2_waypoints", "episodes": 3, "seed": 5}


def test_catalog(env):
    app, *_ = env
    code, body = call(app, "GET", "/v1/catalog")
    assert code == 200
    rover = next(r for r in body["robots"] if r["name"] == "rover")
    assert rover["control_stacks"] == ["component", "fm_agent", "nav2_waypoints"]
    assert "/scan" in rover["topics"] and rover["sensors"]
    scene = next(s for s in body["scenes"] if s["name"] == "warehouse_demo")
    assert "dock" in scene["location_poses"]
    kitchen = next(s for s in body["scenes"] if s["name"] == "leisaac_kitchen_orange")
    assert kitchen["kind"] == "manipulation" and {o["name"] for o in kitchen["objects"]} >= {"Orange001", "Plate"}
    arm = next(r for r in body["robots"] if r["name"] == "so101")
    assert arm["control_stacks"] == ["component", "policy_server", "replay", "smolvla"] and any("wrist" in s["type"] for s in arm["sensors"])


def test_manipulation_run_and_kind_mismatch(env):
    app, _store, launcher = env
    pick = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "controller": "smolvla",
            "episodes": 2, "seed": 1}
    code, run = call(app, "POST", "/v1/runs", pick)
    assert code == 202, run
    inst = run["episodes"][0]["instance"]
    assert inst["kind"] == "manipulation" and len(inst["objects"]) == 4 and inst["instruction"] == "Grab orange and place into plate"
    assert launcher.launched[0][1]["ROBOT"] == "so101"
    code, err = call(app, "POST", "/v1/runs", {**pick, "scene": "warehouse_demo"})
    assert code == 400 and "manipulation" in err["error"]


def test_create_describe_cancel_run(env):
    app, store, launcher = env
    code, run = call(app, "POST", "/v1/runs", RUN)
    assert code == 202, run
    assert run["status"] == "queued" and run["createdBy"] == "user@example.com"
    assert [e["itemId"] for e in run["episodes"]] == ["ep-001", "ep-002", "ep-003"]
    assert run["episodes"][0]["instance"]["waypoints"]
    rid, envv = launcher.launched[0]
    assert envv["ROBOT"] == "rover" and envv["EPISODES"] == "3" and envv["RUN_ID"] == rid
    # the runner reports a verdict for one episode
    store.update(rid, "ep-001", {"status": "succeeded", "verdict": {"success": True, "durationS": 42.0}})
    code, d = call(app, "GET", f"/v1/runs/{rid}")
    assert d["metrics"]["successes"] == 1 and d["metrics"]["done"] == 1
    code, listing = call(app, "GET", "/v1/runs")
    assert listing["items"][0]["runId"] == rid and "episodes" not in listing["items"][0]
    code, c = call(app, "POST", f"/v1/runs/{rid}/cancel")
    assert c["status"] == "cancelled" and launcher.cancelled
    assert {e["status"] for e in c["episodes"]} == {"succeeded", "cancelled"}
    # retry re-launches only the episodes without a verdict
    code, r = call(app, "POST", f"/v1/runs/{rid}/retry")
    assert code == 200 and len(launcher.launched) == 2
    assert [e["status"] for e in r["episodes"]] == ["succeeded", "queued", "queued"]


def test_automation_users_change_only_what_they_created(env):
    """Members of the automation group (an AI Researcher's user) may cancel, retry or delete only their own runs;
    API Gateway passes the groups claim as the string "[automation]"."""
    app, _store, _launcher = env
    _, mine = call(app, "POST", "/v1/runs", RUN, email="ar-demo", groups="[automation]")
    _, theirs = call(app, "POST", "/v1/runs", RUN, email="alice")
    code, err = call(app, "POST", f"/v1/runs/{theirs['runId']}/cancel", email="ar-demo", groups="[automation]")
    assert code == 403 and "created by alice" in err["error"]
    assert call(app, "DELETE", f"/v1/runs/{theirs['runId']}", email="ar-demo", groups="[automation]")[0] == 403
    assert call(app, "POST", f"/v1/runs/{mine['runId']}/cancel", email="ar-demo", groups="[automation]")[0] == 200
    assert call(app, "GET", f"/v1/runs/{theirs['runId']}", email="ar-demo", groups="[automation]")[0] == 200  # reads stay
    assert call(app, "POST", f"/v1/runs/{theirs['runId']}/cancel", email="bob")[0] == 200      # people keep shared rights
    for path in ("/v1/datasets/nope", "/v1/trainings/nope"):                                    # missing: the handler's 404
        assert call(app, "DELETE", path, email="ar-demo", groups=["automation"])[0] == 404


def test_every_call_that_spends_has_an_estimate_and_lists_its_cost(env):
    """A caller with a budget (an AI Researcher) reserves a run's estimate before it starts and settles its cost when it
    finishes: GET /v1/costs lists only the caller's own calls."""
    from robots_sim_api.runs import HEADER

    app, store, _launcher = env
    code, run = call(app, "POST", "/v1/runs", RUN, email="ar-demo")
    assert code == 202
    est = run["estimate"]
    # an upper estimate: 3 navigation episodes of the task's timeout at the slowest measured real-time factor, plus
    # start-up, on the simulation instance and the control task (Fargate for nav2_waypoints)
    assert est["usd"] > 0 and set(est["parts"]) == {"simulation", "control"} and "upper estimate" in est["basis"]
    call(app, "POST", "/v1/runs", RUN, email="alice")
    _, costs = call(app, "GET", "/v1/costs", email="ar-demo")
    assert [i["id"] for i in costs["items"]] == [run["runId"]]                  # only the caller's own calls
    item = costs["items"][0]
    assert item["kind"] == "run" and not item["final"] and item["estimateUsd"] == est["usd"]
    assert costs["finalUsd"] == 0 and costs["activeUsd"] > 0
    # while it runs, the reservation is its estimate, not its cost so far (near zero at the start)
    store.update(run["runId"], HEADER, {"instanceType": "g4dn.2xlarge"})       # its cost so far is now known
    _, costs = call(app, "GET", "/v1/costs", email="ar-demo")
    assert costs["items"][0]["costUsd"] is not None and costs["items"][0]["costUsd"] < est["usd"]
    assert costs["activeUsd"] == est["usd"]
    store.update(run["runId"], HEADER, {"status": "succeeded", "finishedAt": "2099-01-01T00:00:00Z",
                                        "instanceType": "g4dn.2xlarge"})
    _, costs = call(app, "GET", "/v1/costs", email="ar-demo")
    done = costs["items"][0]
    assert done["final"] and done["costUsd"] is not None and costs["finalUsd"] == done["costUsd"]
    assert call(app, "GET", "/v1/costs?since=2100-01-01", email="ar-demo")[1]["items"] == []


def test_validation(env):
    app, *_ = env
    assert call(app, "POST", "/v1/runs", {**RUN, "controller": "nope"})[0] == 400
    assert call(app, "POST", "/v1/runs", {**RUN, "episodes": 0})[0] == 400
    assert call(app, "POST", "/v1/runs", {**RUN, "params": {"EVIL": 1}})[0] == 400
    assert call(app, "POST", "/v1/runs", {**RUN, "robot": "spaceship"})[0] == 400
    assert call(app, "GET", "/v1/runs/missing")[0] == 404


def test_stub_mode_fails_closed():
    catalog._CACHE.update(at=0.0, data=None)
    store = InMemoryRunStore()
    app = build_app(store, StubLauncher(), ArtifactStore(None))
    code, run = call(app, "POST", "/v1/runs", RUN)
    assert code == 202 and run["status"] == "failed" and run["mode"] == "stub"
    assert all(e["status"] == "failed" for e in run["episodes"])


def test_watcher_marks_dead_task_failed(env, monkeypatch):
    app, store, launcher = env
    _, run = call(app, "POST", "/v1/runs", RUN)
    from robots_sim_api import watcher

    monkeypatch.setattr(watcher, "default_store", lambda: store)
    ev = {"detail": {"lastStatus": "STOPPED", "taskArn": run["ecsTaskArn"], "stoppedReason": "Essential container exited",
                     "overrides": {"containerOverrides": [{"name": "runner", "environment": [{"name": "RUN_ID", "value": run["runId"]}]}]},
                     "containers": [{"name": "sim", "exitCode": 137, "reason": "OutOfMemoryError"}]}}
    out = watcher.on_task_stopped(ev)
    assert out["marked"] == "failed"
    hdr = next(i for i in store.get_run(run["runId"]) if i["itemId"] == HEADER)
    assert hdr["infrastructureFailure"] and "OutOfMemoryError" in hdr["failureReason"]


CHAT = {"robot": "quadruped", "scene": "warehouse_demo", "task": "operator_chat", "controller": "fm_agent",
        "episodes": 5, "message": "Go to the loading bay and tell me what you see."}


def test_chat_session_flow(env):
    app, store, launcher = env
    # a conversation needs a language-model control stack
    assert call(app, "POST", "/v1/runs", {**CHAT, "controller": "nav2_waypoints"})[0] == 400
    code, run = call(app, "POST", "/v1/runs", CHAT)
    assert code == 202 and run["interactive"] is True
    assert len(run["episodes"]) == 1                    # a session is always one episode
    rid = run["runId"]
    code, chat = call(app, "GET", f"/v1/runs/{rid}/chat")
    assert [m["role"] for m in chat["messages"]] == ["user"] and chat["messages"][0]["status"] == "pending"
    code, m = call(app, "POST", f"/v1/runs/{rid}/chat", {"text": "Now go back to the dock."})
    assert code == 202 and m["createdBy"] == "user@example.com"
    assert call(app, "POST", f"/v1/runs/{rid}/chat", {"text": ""})[0] == 400
    # the runner writes the agent's side
    store.put({"runId": rid, "itemId": "chat#9999999999999#a00001", "role": "agent", "text": "On my way."})
    code, chat = call(app, "GET", f"/v1/runs/{rid}/chat?after={m['itemId']}")
    assert [x["role"] for x in chat["messages"]] == ["agent"]
    # chat items never show up as episodes
    code, d = call(app, "GET", f"/v1/runs/{rid}")
    assert [e["itemId"] for e in d["episodes"]] == ["ep-001"]
    call(app, "POST", f"/v1/runs/{rid}/cancel")
    assert call(app, "POST", f"/v1/runs/{rid}/chat", {"text": "hello?"})[0] == 409


def test_chat_rejected_on_task_runs(env):
    app, *_ = env
    _, run = call(app, "POST", "/v1/runs", RUN)
    assert call(app, "POST", f"/v1/runs/{run['runId']}/chat", {"text": "hi"})[0] == 409


# ----------------------------------------------------------------------------- fleet launcher (SSM config -> RunTask)


class FakeEcs:
    def __init__(self):
        self.calls = []

    def run_task(self, **kw):
        self.calls.append(kw)
        return {"tasks": [{"taskArn": "arn:aws:ecs:eu-west-2:1:task/robots-sim/abc"}], "failures": []}


FLEET_CFG = {"cluster": "arn:aws:ecs:eu-west-2:1:cluster/robots-sim", "taskDefinition": "robots-sim-run",
             "subnets": ["subnet-a", "subnet-b"], "securityGroups": ["sg-1"], "containers": ["sim", "control", "runner"]}


def test_ecs_launcher_request_shape():
    from robots_sim_api.runs import launcher_from_config

    ecs = FakeEcs()
    res = launcher_from_config(FLEET_CFG, client=ecs).launch("r1", {"RUN_ID": "r1", "ROBOT": "rover"})
    assert res == {"ecsTaskArn": "arn:aws:ecs:eu-west-2:1:task/robots-sim/abc"}
    kw = ecs.calls[0]
    assert kw["cluster"] == FLEET_CFG["cluster"] and kw["taskDefinition"] == "robots-sim-run"
    assert "launchType" not in kw and "capacityProviderStrategy" not in kw       # the cluster default places it
    assert kw["networkConfiguration"] == {"awsvpcConfiguration": {"subnets": ["subnet-a", "subnet-b"], "securityGroups": ["sg-1"]}}
    assert [c["name"] for c in kw["overrides"]["containerOverrides"]] == ["sim", "control", "runner"]
    assert {"name": "RUN_ID", "value": "r1"} in kw["overrides"]["containerOverrides"][0]["environment"]


def test_ssm_fleet_launcher_goes_live_when_the_param_appears(monkeypatch):
    from robots_sim_api import runs

    state = {"cfg": None, "reads": 0}

    def loader(_param):
        state["reads"] += 1
        return state["cfg"]

    monkeypatch.setattr(runs, "launcher_from_config", lambda cfg: runs.EcsLauncher(
        cfg["cluster"], cfg["taskDefinition"], cfg["subnets"], cfg["securityGroups"], client=FakeEcs()))
    lz = runs.SsmFleetLauncher("/robots-sim/fleet/config", loader=loader, retry_s=0.0)
    assert lz.mode == "stub"
    assert "stub" in lz.launch("r", {})["error"]
    state["cfg"] = FLEET_CFG
    assert lz.mode == "live"
    assert lz.launch("r", {"RUN_ID": "r"})["ecsTaskArn"].endswith("/abc")
    reads = state["reads"]
    lz.mode  # cached while live (ttl 300 s)
    assert state["reads"] == reads


def test_ssm_fleet_launcher_keeps_last_good_config_on_error():
    from robots_sim_api import runs

    calls = {"n": 0}

    def loader(_param):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("throttled")
        return FLEET_CFG

    lz = runs.SsmFleetLauncher("/p", loader=loader, ttl_s=0.0)
    lz._resolve()
    assert lz.mode == "live"          # second read failed: still live


def test_default_launcher_selection(monkeypatch):
    from robots_sim_api import runs

    for k in ("FLEET_CLUSTER", "FLEET_TASK_DEF", "FLEET_CONFIG_PARAM"):
        monkeypatch.delenv(k, raising=False)
    assert isinstance(runs.default_launcher(), StubLauncher)
    monkeypatch.setenv("FLEET_CONFIG_PARAM", "/robots-sim/fleet/config")
    assert isinstance(runs.default_launcher(), runs.SsmFleetLauncher)


# ----------------------------------------------------------------------------- live view (KVS WebRTC slots)


def _fleet_with_slots(monkeypatch, n=2):
    from robots_sim_api import fleet

    cfg = {"liveView": {"viewerRoleArn": "arn:aws:iam::1:role/viewer",
                        "channels": {f"robots-sim-live-{i}": f"arn:aws:kinesisvideo:eu-west-2:1:channel/robots-sim-live-{i}/1"
                                     for i in range(n)}}}
    fc = fleet.FleetConfig("/robots-sim/fleet/config", loader=lambda _p: cfg)
    monkeypatch.setattr(fleet, "default", lambda: fc)
    for k in ("LIVE_VIEW_CHANNEL_ARNS", "LIVE_VIEW_VIEWER_ROLE_ARN", "KVS_SLOT_CHANNELS"):
        monkeypatch.delenv(k, raising=False)
    return cfg


def test_live_slots_are_allocated_from_the_fleet_config_and_released(env, monkeypatch):
    app, store, launcher = env
    _fleet_with_slots(monkeypatch, 2)
    runs = [call(app, "POST", "/v1/runs", RUN)[1] for _ in range(3)]
    assert [r.get("liveChannel") for r in runs] == ["robots-sim-live-0", "robots-sim-live-1", None]
    assert launcher.launched[0][1]["KVS_CHANNEL"] == "robots-sim-live-0"
    assert "KVS_CHANNEL" not in launcher.launched[2][1]
    store.update(runs[0]["runId"], HEADER, {"status": "succeeded"})          # a finished run frees its slot
    assert call(app, "POST", "/v1/runs", RUN)[1]["liveChannel"] == "robots-sim-live-0"


def test_live_view_opt_out_gets_no_slot(env, monkeypatch):
    app, _store, launcher = env
    _fleet_with_slots(monkeypatch, 1)
    run = call(app, "POST", "/v1/runs", {**RUN, "liveView": False})[1]
    assert run.get("liveChannel") is None and "KVS_CHANNEL" not in launcher.launched[0][1]


def test_live_view_credentials_fail_closed_without_config(env, monkeypatch):
    from robots_sim_api import fleet

    app, *_ = env
    monkeypatch.setattr(fleet, "default", lambda: fleet.FleetConfig(None))
    for k in ("LIVE_VIEW_CHANNEL_ARNS", "LIVE_VIEW_VIEWER_ROLE_ARN"):
        monkeypatch.delenv(k, raising=False)
    assert call(app, "GET", "/v1/live-view/robots-sim-live-0/credentials")[0] == 503


def test_live_view_credentials_reject_unknown_channel(env, monkeypatch):
    app, *_ = env
    _fleet_with_slots(monkeypatch, 1)
    assert call(app, "GET", "/v1/live-view/someone-elses-channel/credentials")[0] == 400


def test_fleet_config_cache():
    from robots_sim_api import fleet

    reads = {"n": 0}

    def loader(_p):
        reads["n"] += 1
        return {"liveView": {"channels": {"a": "arn"}}}

    fc = fleet.FleetConfig("/p", loader=loader)
    assert fc.live_view()["channels"] == {"a": "arn"}
    fc.get()
    assert reads["n"] == 1


# ----------------------------------------------------------------------------- deleting runs


class RecordingArtifacts(ArtifactStore):
    def __init__(self):
        super().__init__(None)
        self.deleted = []

    def delete_prefix(self, prefix):
        self.deleted.append(prefix)
        return 7


class RecordingLogs:
    def __init__(self):
        self.deleted = []

    def delete(self, task_arns):
        self.deleted.append(list(task_arns))
        return 4 * len(task_arns)


@pytest.fixture()
def denv():
    catalog._CACHE.update(at=0.0, data=None)
    store, launcher, arts, logs = InMemoryRunStore(), FakeLauncher(), RecordingArtifacts(), RecordingLogs()
    launcher.alive = set()
    launcher.task_alive = lambda arn: arn in launcher.alive
    # tasks found by their startedBy tag: the FakeLauncher's N-th task belongs to the N-th launched run
    launcher.live_tasks = lambda rid: [f"arn:aws:ecs:eu-west-2:1:task/c/{i + 1}" for i, (r, _env) in enumerate(launcher.launched)
                                       if r == rid and f"arn:aws:ecs:eu-west-2:1:task/c/{i + 1}" in launcher.alive]
    return build_app(store, launcher, arts, logs), store, launcher, arts, logs


def _finish(store, run_id, status="succeeded"):
    store.update(run_id, HEADER, {"status": status})


def test_delete_finished_run_removes_everything(denv):
    app, store, launcher, arts, logs = denv
    run = call(app, "POST", "/v1/runs", RUN)[1]
    rid = run["runId"]
    call(app, "POST", f"/v1/runs/{rid}/chat", {"text": "hi"})     # not a chat run: rejected, nothing stored
    _finish(store, rid)
    code, body = call(app, "DELETE", f"/v1/runs/{rid}")
    assert code == 200 and body["deleted"] and body["items"] == 4 and body["objects"] == 7
    assert arts.deleted == [f"runs/{rid}/"]
    assert logs.deleted == [[run["ecsTaskArn"]]]
    assert store.get_run(rid) == []
    assert call(app, "GET", f"/v1/runs/{rid}")[0] == 404
    assert call(app, "DELETE", f"/v1/runs/{rid}")[0] == 404
    assert launcher.cancelled == []


def test_delete_active_run_stops_the_task_then_the_watcher_purges(denv):
    from robots_sim_api.watcher import handle_stopped

    app, store, launcher, arts, logs = denv
    run = call(app, "POST", "/v1/runs", RUN)[1]
    rid, arn = run["runId"], run["ecsTaskArn"]
    launcher.alive.add(arn)
    code, body = call(app, "DELETE", f"/v1/runs/{rid}")
    assert code == 202 and body["deleting"]
    assert launcher.cancelled == [arn]
    assert call(app, "GET", f"/v1/runs/{rid}")[1]["deleting"] is True
    assert call(app, "DELETE", f"/v1/runs/{rid}")[0] == 202 and launcher.cancelled == [arn]    # no second StopTask
    assert arts.deleted == [] and store.get_run(rid)                                           # nothing deleted yet
    # a stopped event of another task of the same run does not purge
    other = {"detail": {"lastStatus": "STOPPED", "taskArn": "arn:other",
                        "overrides": {"containerOverrides": [{"environment": [{"name": "RUN_ID", "value": rid}]}]}}}
    assert "purged" not in handle_stopped(other, store, arts, logs, launcher)     # the run's task is still alive
    launcher.alive.discard(arn)
    event = {"detail": {**other["detail"], "taskArn": arn}}
    out = handle_stopped(event, store, arts, logs, launcher)
    assert out["purged"]["deleted"] and store.get_run(rid) == [] and arts.deleted == [f"runs/{rid}/"]


def test_delete_active_run_whose_task_is_gone_purges_now(denv):
    app, store, _launcher, arts, _logs = denv
    rid = call(app, "POST", "/v1/runs", RUN)[1]["runId"]          # queued, task not alive (e.g. already stopped)
    assert call(app, "DELETE", f"/v1/runs/{rid}")[0] == 200 and store.get_run(rid) == []


def test_delete_is_forced_after_the_grace_period(denv, monkeypatch):
    from robots_sim_api import runs

    app, store, launcher, _arts, _logs = denv
    run = call(app, "POST", "/v1/runs", RUN)[1]
    launcher.alive.add(run["ecsTaskArn"])
    assert call(app, "DELETE", f"/v1/runs/{run['runId']}")[0] == 202
    store.update(run["runId"], HEADER, {"deleteRequestedAt": "2000-01-01T00:00:00Z"})      # the event never came
    monkeypatch.setattr(runs, "DELETE_FORCE_AFTER_S", 60)
    assert call(app, "DELETE", f"/v1/runs/{run['runId']}")[0] == 200 and store.get_run(run["runId"]) == []


def test_a_run_refused_for_capacity_waits_and_starts_when_a_task_stops(denv):
    """RunTask refusing at once (every instance busy) leaves the run queued; the watcher starts it later."""
    from robots_sim_api.runs import describe_run, start_pending

    app, store, launcher, _arts, _logs = denv
    real = launcher.launch
    launcher.launch = lambda rid, env: {"error": "RunTask failure: RESOURCE:CPU Insufficient CPU available"}
    code, run = call(app, "POST", "/v1/runs", RUN)
    rid = run["runId"]
    h = next(i for i in store.get_run(rid) if i["itemId"] == HEADER)
    assert run["status"] == "queued" and h["launchPending"] and not h.get("ecsTaskArn")
    assert all(e["status"] != "failed" for e in store.get_run(rid) if e["itemId"] != HEADER)
    assert start_pending(store, launcher) == [rid]                       # still busy: stays pending
    assert next(i for i in store.get_run(rid) if i["itemId"] == HEADER)["launchPending"]
    launcher.launch = real
    assert start_pending(store, launcher) == [rid]
    h = next(i for i in store.get_run(rid) if i["itemId"] == HEADER)
    assert h["ecsTaskArn"] and not h.get("launchPending") and describe_run(store, rid)["status"] == "queued"
    assert start_pending(store, launcher) == []


def test_a_retried_run_scores_its_episodes_again(denv):
    """An episode that failed for infrastructure and was then scored by a retry counts as scored (the suite compares it)."""
    from robots_sim_api.runs import describe_run

    app, store, launcher, _arts, _logs = denv
    rid = call(app, "POST", "/v1/runs", RUN)[1]["runId"]
    _finish(store, rid, "failed")
    eps = [e["itemId"] for e in store.get_run(rid) if e["itemId"] != HEADER]
    for e in eps:
        store.update(rid, e, {"status": "failed", "infrastructureFailure": True, "failureReason": "RunTask failed"})
    assert describe_run(store, rid, launcher)["metrics"]["infrastructureFailures"] == len(eps)
    call(app, "POST", f"/v1/runs/{rid}/retry")
    assert not any(e.get("infrastructureFailure") for e in store.get_run(rid) if e["itemId"] != HEADER)
    for e in eps:                              # scored this time (and a stale infrastructure flag)
        store.update(rid, e, {"status": "failed", "infrastructureFailure": True, "verdict": {"success": False}})
    _finish(store, rid, "succeeded")
    assert describe_run(store, rid, launcher)["metrics"]["infrastructureFailures"] == 0


def test_retry_refused_while_deleting_and_task_arns_accumulate(denv):
    app, store, launcher, _arts, logs = denv
    run = call(app, "POST", "/v1/runs", RUN)[1]
    rid = run["runId"]
    _finish(store, rid, "failed")
    for e in store.get_run(rid):
        if e["itemId"] != HEADER:
            store.update(rid, e["itemId"], {"status": "failed"})
    retried = call(app, "POST", f"/v1/runs/{rid}/retry")[1]
    assert retried["taskArns"] == [run["ecsTaskArn"], retried["ecsTaskArn"]]
    launcher.alive.add(retried["ecsTaskArn"])
    assert call(app, "DELETE", f"/v1/runs/{rid}")[0] == 202
    _finish(store, rid, "cancelled")
    assert call(app, "POST", f"/v1/runs/{rid}/retry")[0] == 409
    launcher.alive.clear()
    assert call(app, "DELETE", f"/v1/runs/{rid}")[0] == 200
    assert logs.deleted == [[run["ecsTaskArn"], retried["ecsTaskArn"]]]             # every attempt's log streams


def test_delete_prefix_only_ever_touches_one_run():
    a = ArtifactStore("bucket")
    for bad in ("runs/", "packages/", "runs", "", "runs/x"):
        with pytest.raises(ValueError):           # refused loudly (a silent 0 once hid a training job's leftovers)
            a.delete_prefix(bad)


def test_task_logs_stream_names():
    from robots_sim_api.runs import TaskLogs

    class Client:
        class exceptions:
            class ResourceNotFoundException(Exception):
                pass

        def __init__(self):
            self.calls = []

        def delete_log_stream(self, logGroupName, logStreamName):
            self.calls.append((logGroupName, logStreamName))
            if logStreamName.startswith("init/"):
                raise self.exceptions.ResourceNotFoundException()

    c = Client()
    n = TaskLogs("/robots-sim/runs", ["init", "sim", "control", "runner"], client=c).delete(
        ["arn:aws:ecs:eu-west-2:1:task/robots-sim/abc123"])
    assert n == 3
    assert ("/robots-sim/runs", "sim/sim/abc123") in c.calls and ("/robots-sim/runs", "runner/runner/abc123") in c.calls


def test_delete_finds_the_live_task_even_if_the_stored_arn_was_lost(denv):
    """A header whose ecsTaskArn is null: deletion still finds the live task by its tag."""
    app, store, launcher, arts, _logs = denv
    run = call(app, "POST", "/v1/runs", RUN)[1]
    rid, arn = run["runId"], run["ecsTaskArn"]
    launcher.alive.add(arn)
    store.update(rid, HEADER, {"ecsTaskArn": None, "status": "running"})
    code, body = call(app, "DELETE", f"/v1/runs/{rid}")
    assert code == 202 and launcher.cancelled == [arn] and arts.deleted == []


def test_model_endpoint(env, monkeypatch):
    app, *_ = env
    data = catalog.load_catalog()
    so101 = next(r for r in data["robots"] if r["name"] == "so101")
    rover = next(r for r in data["robots"] if r["name"] == "rover")
    monkeypatch.setitem(so101, "model_key", "packages/robots/so101/preview.glb")
    monkeypatch.setitem(rover, "model_note", "no 3D preview: sim.usd is loaded from the Isaac Sim asset library")
    monkeypatch.setenv("PACKAGES_BUCKET", "bucket")
    monkeypatch.setattr(catalog, "_presign", lambda b, k, e: f"https://{b}.s3/{k}?sig")
    code, body = call(app, "GET", "/v1/catalog/robots/so101/model")
    assert code == 200 and body["url"].endswith("so101/preview.glb?sig")
    code, body = call(app, "GET", "/v1/catalog/robots/rover/model")
    assert code == 404 and "asset library" in body["error"]
    code, _ = call(app, "GET", "/v1/catalog/tasks/pick_orange/model")
    assert code == 404
    code, body = call(app, "GET", "/v1/catalog/robots")
    assert next(r for r in body["items"] if r["name"] == "so101")["has_model"] is True


# ----------------------------------------------------------------------------- LeRobot datasets


class FakeDatasetLauncher:
    mode = "live"

    def __init__(self):
        self.launched, self.cancelled = [], []

    def launch(self, dataset_id, env):
        self.launched.append((dataset_id, env))
        return {"ecsTaskArn": f"arn:aws:ecs:eu-west-2:1:task/c/ds{len(self.launched)}"}

    def cancel(self, arn, reason):
        self.cancelled.append(arn)


PICK = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "controller": "smolvla",
        "episodes": 2, "seed": 1, "recordDataset": True}


@pytest.fixture()
def dsenv():
    catalog._CACHE.update(at=0.0, data=None)
    store, launcher, dsl = InMemoryRunStore(), FakeLauncher(), FakeDatasetLauncher()
    return build_app(store, launcher, ArtifactStore(None), dataset_launcher=dsl), store, launcher, dsl


def _score(store, run_id, verdicts=(True, False)):
    for i, ok in enumerate(verdicts):
        store.update(run_id, f"ep-{i + 1:03d}", {"status": "succeeded" if ok else "failed", "verdict": {"success": ok}})
    store.update(run_id, HEADER, {"status": "succeeded"})


def test_record_dataset_reaches_the_control_container(dsenv):
    app, _store, launcher, _ = dsenv
    _, run = call(app, "POST", "/v1/runs", PICK)
    assert run["recordDataset"] is True and launcher.launched[-1][1]["RECORD_DATASET"] == "1"
    call(app, "POST", "/v1/runs", {**PICK, "recordDataset": False})
    assert launcher.launched[-1][1]["RECORD_DATASET"] == "0"
    code, body = call(app, "GET", "/v1/catalog/robots")
    so101 = next(r for r in body["items"] if r["name"] == "so101")
    assert so101["dataset"]["robot_type"] == "so101_follower" and so101["dataset"]["needs_record_dataset"]
    assert next(r for r in body["items"] if r["name"] == "rover")["dataset"]["needs_record_dataset"] is False


def test_dataset_create_list_describe_delete(dsenv):
    app, store, _launcher, dsl = dsenv
    _, r1 = call(app, "POST", "/v1/runs", PICK)
    _, r2 = call(app, "POST", "/v1/runs", PICK)
    body = {"runs": [r1["runId"], r2["runId"]], "name": "pick orange v1!", "onlySuccess": True}
    code, err = call(app, "POST", "/v1/datasets", body)
    assert code == 409 and "still queued" in err["error"]             # runs must have finished
    _score(store, r1["runId"])
    _score(store, r2["runId"])
    code, ds = call(app, "POST", "/v1/datasets", body)
    assert code == 202, ds
    assert ds["status"] == "queued" and ds["robot"] == "so101" and ds["name"] == "pick_orange_v1"
    assert ds["fps"] == 30 and ds["onlySuccess"] and ds["scoredEpisodes"] == 4 and ds["prefix"].startswith("datasets/")
    did, env = dsl.launched[0]
    assert env == {"DATASET_ID": did} and ds["datasetId"] == did and ds["ecsTaskArn"].endswith("/ds1")
    # dataset items never show up as runs
    _, runs = call(app, "GET", "/v1/runs")
    assert {r["runId"] for r in runs["items"]} == {r1["runId"], r2["runId"]}
    _, listing = call(app, "GET", "/v1/datasets")
    assert [d["datasetId"] for d in listing["items"]] == [did]
    from robots_sim_contracts.dataset import DATASET_ITEM, DATASET_PREFIX

    store.update(DATASET_PREFIX + did, DATASET_ITEM, {"status": "succeeded", "datasetPrefix": f"datasets/{did}/dataset/",
                                                      "archiveKey": f"datasets/{did}/pick_orange_v1.tar",
                                                      "summary": {"episodes": 2, "frames": 900}})
    code, d = call(app, "GET", f"/v1/datasets/{did}")
    assert code == 200 and d["summary"]["episodes"] == 2 and "runId" not in d
    assert call(app, "GET", "/v1/datasets/nope")[0] == 404
    code, gone = call(app, "DELETE", f"/v1/datasets/{did}")
    assert code == 200 and gone["deleted"] and not dsl.cancelled          # finished: nothing to stop
    assert call(app, "GET", f"/v1/datasets/{did}")[0] == 404


def test_every_dataset_origin_has_one_shape(dsenv):
    """The web app reads runs, tasks, scenes, controllers, compatibleRobots and robotFit unconditionally: an RL expert's
    demonstrations (no runs; robotFit written as the robot's name by older jobs) are listed in the same shape."""
    from robots_sim_contracts.dataset import DATASET_ITEM, DATASET_PREFIX
    from robots_sim_contracts.training import expert_dataset_item

    app, store, _launcher, _dsl = dsenv
    store.update(DATASET_PREFIX + "old", DATASET_ITEM, {
        "datasetId": "old", "name": "x_demos", "status": "succeeded", "origin": "isaaclab_expert", "robot": "so101",
        "robotFit": "so101", "tasks": ["Lift the red cube"], "createdAt": "2026-11-23T09:54:44Z",
        "source": {"training": "t1", "recipe": "isaaclab_so101_lift", "model": "x"}})
    training = {"trainingId": "t2", "recipe": "isaaclab_so101_lift", "modelName": "y", "robot": "so101"}
    new = expert_dataset_item(training, {"dataset": {"episodes": 3, "fps": 30}}, "new", "datasets/new/dataset/")
    assert new["runs"] == [] and new["robotFit"] == {} and new["scenes"] == [] and new["controllers"] == []
    store.update(DATASET_PREFIX + "new", DATASET_ITEM, {**new, "createdAt": "2026-11-23T10:00:00Z"})
    _, listing = call(app, "GET", "/v1/datasets")
    for d in [*listing["items"], call(app, "GET", "/v1/datasets/old")[1]]:
        assert d["runs"] == [] and d["robotFit"] == {} and d["scenes"] == [] and d["controllers"] == []
        assert d["compatibleRobots"] == [] or d["compatibleRobots"] == ["so101"]
        assert d["tasks"] in ([], ["Lift the red cube"])


def test_dataset_validation(dsenv):
    app, store, _launcher, dsl = dsenv
    _, arm_plain = call(app, "POST", "/v1/runs", {**PICK, "recordDataset": False})
    _, arm = call(app, "POST", "/v1/runs", PICK)
    _, rover = call(app, "POST", "/v1/runs", RUN)
    for r in (arm_plain, arm):
        _score(store, r["runId"])
    _score(store, rover["runId"], verdicts=())
    assert call(app, "POST", "/v1/datasets", {"runs": []})[0] == 400
    assert call(app, "POST", "/v1/datasets", {"runs": ["missing"]})[0] == 400
    code, err = call(app, "POST", "/v1/datasets", {"runs": [arm["runId"], rover["runId"]]})
    assert code == 400 and "one embodiment" in err["error"]
    code, err = call(app, "POST", "/v1/datasets", {"runs": [arm_plain["runId"]]})
    assert code == 400 and "recordDataset" in err["error"]
    code, err = call(app, "POST", "/v1/datasets", {"runs": [rover["runId"]]})
    assert code == 400 and "no scored episode" in err["error"]           # a mobile robot needs no recordDataset
    assert call(app, "POST", "/v1/datasets", {"runs": [arm["runId"]], "fps": 0})[0] == 400
    assert call(app, "POST", "/v1/datasets", {"runs": [arm["runId"]], "vcodec": "vp9"})[0] == 400
    assert not dsl.launched


def test_dataset_stub_and_dead_task(dsenv, monkeypatch):
    from robots_sim_api import datasets, watcher
    from robots_sim_contracts.dataset import DATASET_ITEM, DATASET_PREFIX

    app, store, _launcher, dsl = dsenv
    _, arm = call(app, "POST", "/v1/runs", PICK)
    _score(store, arm["runId"])
    stub = build_app(store, FakeLauncher(), ArtifactStore(None), dataset_launcher=datasets.StubDatasetLauncher())
    code, ds = call(stub, "POST", "/v1/datasets", {"runs": [arm["runId"]]})
    assert code == 202 and ds["status"] == "failed" and "stub" in ds["failureReason"]
    _, ds = call(app, "POST", "/v1/datasets", {"runs": [arm["runId"]]})
    monkeypatch.setattr(watcher, "default_store", lambda: store)
    ev = {"detail": {"lastStatus": "STOPPED", "taskArn": ds["ecsTaskArn"], "stoppedReason": "OutOfMemory",
                     "overrides": {"containerOverrides": [{"name": "dataset", "environment": [
                         {"name": "DATASET_ID", "value": ds["datasetId"]}]}]},
                     "containers": [{"name": "dataset", "exitCode": 137}]}}
    assert watcher.on_task_stopped(ev)["marked"] == "failed"
    item = store.get_run(DATASET_PREFIX + ds["datasetId"])[0]
    assert item["itemId"] == DATASET_ITEM and item["status"] == "failed" and "OutOfMemory" in item["failureReason"]
    # deleted while converting: stop the job, purge once it has stopped
    _, ds2 = call(app, "POST", "/v1/datasets", {"runs": [arm["runId"]]})
    code, r = call(app, "DELETE", f"/v1/datasets/{ds2['datasetId']}")
    assert code == 202 and r["deleting"] and dsl.cancelled == [ds2["ecsTaskArn"]]
    assert call(app, "DELETE", f"/v1/datasets/{ds2['datasetId']}")[0] == 202 and len(dsl.cancelled) == 1
    ev["detail"]["taskArn"] = ds2["ecsTaskArn"]
    ev["detail"]["overrides"]["containerOverrides"][0]["environment"][0]["value"] = ds2["datasetId"]
    assert watcher.on_task_stopped(ev)["purged"]["deleted"]
    assert call(app, "GET", f"/v1/datasets/{ds2['datasetId']}")[0] == 404


def test_dataset_conversions_are_capped(dsenv, monkeypatch):
    from robots_sim_api import datasets

    app, store, _launcher, dsl = dsenv
    _, arm = call(app, "POST", "/v1/runs", PICK)
    _score(store, arm["runId"])
    monkeypatch.setattr(datasets, "MAX_ACTIVE", 2)
    assert [call(app, "POST", "/v1/datasets", {"runs": [arm["runId"]]})[0] for _ in range(3)] == [202, 202, 429]
    assert len(dsl.launched) == 2


def test_ecs_dataset_launcher_runs_on_fargate():
    from robots_sim_api.datasets import EcsDatasetLauncher

    ecs = FakeEcs()
    cfg = {"cluster": "arn:c", "taskDefinition": "robots-sim-dataset", "subnets": ["s"], "securityGroups": ["g"],
           "container": "dataset", "capacityProvider": "FARGATE"}
    assert EcsDatasetLauncher(cfg, client=ecs).launch("d1", {"DATASET_ID": "d1"})["ecsTaskArn"]
    kw = ecs.calls[0]
    assert kw["capacityProviderStrategy"] == [{"capacityProvider": "FARGATE", "weight": 1}]
    assert kw["networkConfiguration"]["awsvpcConfiguration"]["assignPublicIp"] == "DISABLED"
    assert kw["overrides"]["containerOverrides"] == [{"name": "dataset", "environment": [{"name": "DATASET_ID", "value": "d1"}]}]
    assert kw["startedBy"] == "dataset:d1"


# ----------------------------------------------------------------------------- launch timeline


class ProvisioningLauncher(FakeLauncher):
    def describe_task(self, arn):
        return {"lastStatus": "PROVISIONING", "containers": {}}

    def describe_fleet(self):
        return {"instanceTypes": ["g4dn.2xlarge", "g6.2xlarge"], "instances": [], "activities": []}


class PlacedLauncher(FakeLauncher):
    def describe_task(self, arn):
        return {"lastStatus": "PENDING", "containerInstanceArn": "arn:ci/1", "pullStartedAt": "2026-11-12T10:05:00Z"}

    def describe_instance(self, arn):
        return {"instanceType": "g4dn.2xlarge", "instanceId": "i-0abc", "az": "eu-west-2a"}


def test_run_detail_carries_the_launch_timeline():
    catalog._CACHE.update(at=0.0, data=None)
    store, launcher = InMemoryRunStore(), ProvisioningLauncher()
    app = build_app(store, launcher, ArtifactStore(None))
    _, run = call(app, "POST", "/v1/runs", RUN)
    code, d = call(app, "GET", f"/v1/runs/{run['runId']}")
    assert code == 200 and [s["id"] for s in d["launch"]["steps"]] == [
        "capacity", "images", "packages", "simulator", "control", "audit", "episodes"]
    assert d["launch"]["current"]["id"] == "capacity" and "g4dn.2xlarge first" in d["launch"]["current"]["detail"]
    _, listing = call(app, "GET", "/v1/runs")
    assert set(listing["items"][0]["launch"]) == {"current", "elapsedS"}
    # once the runner reports, the timeline follows it (no ECS call needed)
    store.update(run["runId"], HEADER, {"status": "running", "phase": "sim_starting", "startedAt": run["createdAt"],
                                        "simStatus": {"stage": "stage", "detail": "Loading the scene (Warehouse)"}})
    _, d = call(app, "GET", f"/v1/runs/{run['runId']}")
    assert d["launch"]["current"]["id"] == "simulator" and "Loading the scene" in d["launch"]["current"]["detail"]


def test_the_instance_a_run_lands_on_is_recorded():
    catalog._CACHE.update(at=0.0, data=None)
    store = InMemoryRunStore()
    app = build_app(store, PlacedLauncher(), ArtifactStore(None))
    _, run = call(app, "POST", "/v1/runs", RUN)
    _, d = call(app, "GET", f"/v1/runs/{run['runId']}")
    assert d["launch"]["steps"][0]["label"] == "GPU instance: g4dn.2xlarge (eu-west-2a)" and d["instanceType"] == "g4dn.2xlarge"
    hdr = next(i for i in store.get_run(run["runId"]) if i["itemId"] == HEADER)
    assert (hdr["instanceType"], hdr["instanceId"], hdr["instanceAz"]) == ("g4dn.2xlarge", "i-0abc", "eu-west-2a")


class _FakeAsg:
    def describe_auto_scaling_groups(self, **kw):
        return {"AutoScalingGroups": [{"Instances": [
            {"InstanceId": "i-new", "InstanceType": "g4dn.2xlarge", "AvailabilityZone": "eu-west-2a", "LifecycleState": "InService"},
            {"InstanceId": "i-old", "InstanceType": "g4dn.2xlarge", "AvailabilityZone": "eu-west-2a", "LifecycleState": "InService"}]}]}

    def describe_scaling_activities(self, **kw):
        from datetime import datetime, timezone

        return {"Activities": [{"StartTime": datetime(2026, 11, 12, 17, 28, tzinfo=timezone.utc), "StatusCode": "WaitingForInstanceWarmup",
                                "Description": "Launching a new EC2 instance: i-new"}]}


class _FakeEcsFleet(FakeEcs):
    def __init__(self):
        super().__init__()
        self.describes = 0

    def list_container_instances(self, **kw):
        return {"containerInstanceArns": ["arn:ci/old"]}

    def describe_container_instances(self, **kw):
        self.describes += 1
        return {"containerInstances": [{"ec2InstanceId": "i-old", "runningTasksCount": 1, "attributes": [
            {"name": "ecs.instance-type", "value": "g4dn.2xlarge"}, {"name": "ecs.availability-zone", "value": "eu-west-2a"}]}]}


def test_ecs_launcher_describes_the_fleet_and_caches_it():
    from robots_sim_api.runs import launcher_from_config

    ecs = _FakeEcsFleet()
    lz = launcher_from_config({**FLEET_CFG, "asgName": "asg", "instanceTypes": ["g4dn.2xlarge", "g6.2xlarge"]}, client=ecs)
    lz._asg_client = _FakeAsg()
    f = lz.describe_fleet()
    assert f["instanceTypes"] == ["g4dn.2xlarge", "g6.2xlarge"]
    new = next(i for i in f["instances"] if i["id"] == "i-new")
    old = next(i for i in f["instances"] if i["id"] == "i-old")
    assert not new["registered"] and new["launchedAt"] == "2026-11-12T17:28:00Z" and old["registered"] and old["busy"]
    lz.describe_fleet()
    assert ecs.describes == 1                                              # cached for a few seconds
    assert lz.describe_instance("arn:ci/old") == {"instanceType": "g4dn.2xlarge", "instanceId": "i-old", "az": "eu-west-2a"}


# ----------------------------------------------------------------------------- datasets imported from the Hugging Face Hub

SO101_FEATURES = {
    "action": {"dtype": "float32", "shape": [6], "names": ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
                                                          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]},
    "observation.images.front": {"dtype": "video", "shape": [480, 640, 3], "info": {"video.codec": "av1"}},
    "observation.images.wrist": {"dtype": "video", "shape": [480, 640, 3], "info": {"video.codec": "av1"}},
}
SO101_FEATURES["observation.state"] = dict(SO101_FEATURES["action"])


class FakeHub:
    def __init__(self):
        self.repos = {}

    def add(self, repo, *, version="v2.1", features=SO101_FEATURES, size=698_000_000, gated=False, sha=None):
        self.repos[repo] = {"version": version, "features": features, "size": size, "gated": gated,
                            "sha": sha or (str(len(self.repos) + 1) * 40)[:40]}

    def dataset_info(self, repo, revision):
        from robots_sim_contracts.hub import HubError

        r = self.repos.get(repo)
        if r is None:
            raise HubError("not found on the Hugging Face Hub (check the dataset id and revision)", 404)
        if r["gated"]:
            raise HubError(f"{repo} is private or gated on the Hugging Face Hub: only public datasets can be imported yet")
        return {"sha": r["sha"], "cardData": {"license": "apache-2.0"},
                "siblings": [{"rfilename": "meta/info.json", "size": 2000, "blobId": "b"},
                             {"rfilename": "videos/x.mp4", "size": r["size"], "lfs": {"sha256": "s", "size": r["size"]}}]}

    def read_file(self, repo, commit, path):
        r = self.repos[repo]
        return json.dumps({"codebase_version": r["version"], "robot_type": "so101_follower", "fps": 30,
                           "total_episodes": 60, "total_frames": 36293, "features": r["features"]}).encode()


@pytest.fixture()
def hubenv():
    catalog._CACHE.update(at=0.0, data=None)
    store, dsl, hub = InMemoryRunStore(), FakeDatasetLauncher(), FakeHub()
    app = build_app(store, FakeLauncher(), ArtifactStore(None), dataset_launcher=dsl, hub=hub)
    return app, store, dsl, hub


def test_import_from_the_hub(hubenv):
    app, store, dsl, hub = hubenv
    hub.add("LightwheelAI/leisaac-pick-orange")
    code, ds = call(app, "POST", "/v1/datasets", {"hub": "https://huggingface.co/datasets/LightwheelAI/leisaac-pick-orange"})
    assert code == 202, ds
    assert ds["origin"] == "huggingface" and ds["status"] == "queued" and ds["name"] == "leisaac-pick-orange"
    assert ds["source"]["hub"] == "LightwheelAI/leisaac-pick-orange" and ds["source"]["revision"] == "main"
    assert ds["source"]["commit"] == "1" * 40 and ds["source"]["licence"] == "apache-2.0"
    assert ds["robot"] == "so101" and ds["compatibleRobots"] == ["so101"] and ds["format"] == "v2.1"
    assert ds["expected"]["episodes"] == 60 and ds["vcodec"] == "av1" and ds["runs"] == []
    assert "rover" in ds["robotFit"]                               # the reasons the other robots do not match
    assert dsl.launched == [(ds["datasetId"], {"DATASET_ID": ds["datasetId"]})]
    # one mirror per commit
    code, err = call(app, "POST", "/v1/datasets", {"hub": "LightwheelAI/leisaac-pick-orange", "revision": "main"})
    assert code == 409 and ds["datasetId"] in err["error"]
    # a failed import does not block a retry
    from robots_sim_contracts.dataset import DATASET_ITEM, DATASET_PREFIX

    store.update(DATASET_PREFIX + ds["datasetId"], DATASET_ITEM, {"status": "failed"})
    assert call(app, "POST", "/v1/datasets", {"hub": "LightwheelAI/leisaac-pick-orange"})[0] == 202


def test_import_validation(hubenv):
    app, _store, dsl, hub = hubenv
    other = {**SO101_FEATURES, "observation.images.up": SO101_FEATURES["observation.images.front"]}
    del other["observation.images.front"]
    hub.add("lerobot/svla_so101_pickplace", version="v3.0", features=other)
    hub.add("old/v16", version="v1.6")
    hub.add("big/one", size=200 * 2**30)
    hub.add("gated/one", gated=True)
    code, ds = call(app, "POST", "/v1/datasets", {"hub": "lerobot/svla_so101_pickplace", "name": "pick place!"})
    assert code == 202 and ds["robot"] is None and ds["compatibleRobots"] == [] and ds["name"] == "pick_place"
    assert "cameras" in ds["robotFit"]["so101"][0]                  # importable, but no robot here has its cameras
    assert call(app, "POST", "/v1/datasets", {"hub": "not a repo"})[0] == 400
    assert call(app, "POST", "/v1/datasets", {"hub": "nobody/nothing"})[0] == 404
    code, err = call(app, "POST", "/v1/datasets", {"hub": "old/v16"})
    assert code == 400 and "v1.6" in err["error"]
    code, err = call(app, "POST", "/v1/datasets", {"hub": "big/one"})
    assert code == 400 and "GiB" in err["error"]
    code, err = call(app, "POST", "/v1/datasets", {"hub": "gated/one"})
    assert code == 400 and "gated" in err["error"]
    code, err = call(app, "POST", "/v1/datasets", {"hub": "old/v16", "runs": ["r1"]})
    assert code == 400 and "not both" in err["error"]
    assert len(dsl.launched) == 1


def _finished_dataset(store, did, *, name, episodes, robot="so101", fps=30, status="succeeded"):
    from robots_sim_contracts.dataset import DATASET_ITEM, DATASET_PREFIX

    store.put({"runId": DATASET_PREFIX + did, "itemId": DATASET_ITEM, "datasetId": did, "name": name, "status": status,
               "robot": robot, "compatibleRobots": [robot], "fps": fps, "tasks": ["Grab orange and place into plate"],
               "datasetPrefix": f"datasets/{did}/dataset/", "summary": {"episodes": episodes}})


def test_datasets_mix_into_one(hubenv):
    app, store, dsl, _ = hubenv
    _finished_dataset(store, "a", name="mujoco_expert", episodes=20)
    _finished_dataset(store, "b", name="leisaac", episodes=60)
    code, ds = call(app, "POST", "/v1/datasets", {"mix": [{"dataset": "a"}, {"dataset": "b", "episodes": 10}]})
    assert code == 202, ds
    assert ds["origin"] == "mix" and ds["robot"] == "so101" and ds["expected"]["episodes"] == 30
    assert [(s["datasetId"], s["episodes"], s["datasetPrefix"]) for s in ds["sources"]] == [
        ("a", None, "datasets/a/dataset/"), ("b", 10, "datasets/b/dataset/")]
    assert ds["name"] == "mix_mujoco_expert_leisaac" and dsl.launched[-1][1] == {"DATASET_ID": ds["datasetId"]}
    assert ds["estimate"]["usd"] > 0


def test_mix_validation(hubenv):
    app, store, dsl, _ = hubenv
    _finished_dataset(store, "a", name="a", episodes=20)
    _finished_dataset(store, "rov", name="r", episodes=5, robot="rover")
    _finished_dataset(store, "slow", name="s", episodes=5, fps=15)
    _finished_dataset(store, "wip", name="w", episodes=5, status="running")
    for body, code, words in (({"mix": []}, 400, "1 to"), ({"mix": [{"dataset": "nope"}]}, 400, "not found"),
                              ({"mix": [{"dataset": "a", "episodes": 21}]}, 400, "[1, 20]"),
                              ({"mix": [{"dataset": "a"}, {"dataset": "rov"}]}, 400, "fits no robot"),
                              ({"mix": [{"dataset": "a"}, {"dataset": "slow"}]}, 400, "frame rates"),
                              ({"mix": [{"dataset": "wip"}]}, 409, "running"),
                              ({"mix": [{"dataset": "a"}], "runs": ["r1"]}, 400, "one of them")):
        got, err = call(app, "POST", "/v1/datasets", body)
        assert got == code and words in err["error"], (body, err)
    assert not dsl.launched


def test_each_launch_gets_fresh_control_and_bridge_secrets(env):
    """The control API token and the plane-1 bridge password (design §3.8): per task, never on the run item."""
    app, store, launcher = env
    code, run = call(app, "POST", "/v1/runs", RUN)
    assert code == 202
    code, run2 = call(app, "POST", "/v1/runs", RUN)
    assert code == 202
    e1, e2 = launcher.launched[0][1], launcher.launched[1][1]
    for k in ("CONTROL_TOKEN", "BRIDGE_PASSWORD"):
        assert len(e1[k]) >= 32 and e1[k] != e2[k]
    assert e1["CONTROL_TOKEN"] != e1["BRIDGE_PASSWORD"]
    stored = json.dumps([store.get_run(run["runId"]), store.get_run(run2["runId"])], default=str)
    assert e1["CONTROL_TOKEN"] not in stored and e1["BRIDGE_PASSWORD"] not in stored


def test_secrets_reach_only_the_containers_that_use_them():
    from robots_sim_api.runs import EcsLauncher

    class Ecs:
        def run_task(self, **kw):
            self.kw = kw
            return {"tasks": [{"taskArn": "arn:task/1"}]}

    ecs = Ecs()
    EcsLauncher("c", "td", ["s"], ["g"], client=ecs).launch("r1", {"RUN_ID": "r1", "CONTROL_TOKEN": "t",
                                                                    "BRIDGE_PASSWORD": "p"})
    env = {o["name"]: {e["name"] for e in o["environment"]} for o in ecs.kw["overrides"]["containerOverrides"]}
    assert set(env) == {"init", "sim", "bridge", "runner"}        # the control stack is its own task (§3.8)
    assert all("RUN_ID" in v for v in env.values())
    # the runner hands both to the control task it starts
    assert {c for c, v in env.items() if "CONTROL_TOKEN" in v} == {"runner"}
    assert {c for c, v in env.items() if "BRIDGE_PASSWORD" in v} == {"bridge", "runner"}


def test_a_task_ecs_could_not_place_is_launched_again(denv, monkeypatch):
    """Two GPU instances, a suite of three runs: the third waits for one to free up instead of failing (TaskFailedToStart
    RESOURCE:GPU), up to CAPACITY_RELAUNCHES times; other stop reasons still fail the run."""
    from robots_sim_api import watcher

    app, store, launcher, arts, logs = denv
    run = call(app, "POST", "/v1/runs", RUN)[1]
    rid, arn = run["runId"], run["ecsTaskArn"]
    env = {"overrides": {"containerOverrides": [{"environment": [{"name": "RUN_ID", "value": rid}]}]}}
    ev = {"detail": {"lastStatus": "STOPPED", "taskArn": arn, "stopCode": "TaskFailedToStart",
                     "stoppedReason": "RESOURCE:GPU", **env}}
    out = watcher.handle_stopped(ev, store, arts, logs, launcher)
    assert out["relaunched"] == rid and out["attempt"] == 1
    d = call(app, "GET", f"/v1/runs/{rid}")[1]
    assert d["status"] == "queued" and d["ecsTaskArn"] != arn and arn in d["taskArns"]
    monkeypatch.setattr(watcher, "CAPACITY_RELAUNCHES", 1)
    ev2 = {"detail": {**ev["detail"], "taskArn": d["ecsTaskArn"]}}
    assert watcher.handle_stopped(ev2, store, arts, logs, launcher)["marked"] == "failed"     # limit reached
    assert not watcher.placement_failure({"stopCode": "EssentialContainerExited", "stoppedReason": "RESOURCE:GPU"})


def test_sim_debug_param(denv):
    app, *_ = denv
    assert call(app, "POST", "/v1/runs", {**RUN, "params": {"SIM_DEBUG": "1"}})[0] == 202
    assert call(app, "POST", "/v1/runs", {**RUN, "params": {"SIM_DEBUG": "yes"}})[0] == 400


def test_lockstep_and_delay_params(env):
    app, _store, launcher = env
    pick = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "controller": "smolvla",
            "episodes": 1, "seed": 1, "params": {"LOCKSTEP": "true", "POLICY_DELAY_S": "2.5"}}
    code, run = call(app, "POST", "/v1/runs", pick)
    assert code == 202, run
    env_ = launcher.launched[0][1]
    assert env_["LOCKSTEP"] == "1" and env_["POLICY_DELAY_S"] == "2.5"
    assert call(app, "POST", "/v1/runs", {**pick, "params": {"POLICY_DELAY_S": "99"}})[0] == 400


def test_a_policy_server_image_param(env):
    app, _store, launcher = env
    body = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "controller": "smolvla",
            "episodes": 1, "seed": 1, "params": {"POLICY_SERVER_IMAGE": "robots-sim/my-server:v2"}}
    code, run = call(app, "POST", "/v1/runs", body)
    assert code == 202, run
    assert launcher.launched[0][1]["POLICY_SERVER"] == "robots-sim/my-server:v2"
    assert call(app, "POST", "/v1/runs", {**body, "params": {"POLICY_SERVER_IMAGE": "docker.io/x/y"}})[0] == 400
