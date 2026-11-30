"""The run launch timeline (api/robots_sim_api/progress.py) and the runner's progress reports (no AWS)."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from fixture_packages import TREE  # noqa: E402
os.environ.setdefault("PACKAGES_DIR", str(TREE))

from robots_sim_api.progress import iso, launch_progress  # noqa: E402

T0 = datetime(2026, 11, 12, 10, 0, 0, tzinfo=timezone.utc).timestamp()


def at(s: float) -> str:
    return datetime.fromtimestamp(T0 + s, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


BASE = {"runId": "r", "status": "queued", "phase": "queued", "createdAt": at(0), "queuedAt": at(0), "robot": "rover",
        "scene": "warehouse_demo", "task": "waypoint_nav", "controller": "nav2_waypoints", "ecsTaskArn": "arn:t"}


def steps(lp):
    return {s["id"]: s for s in lp["steps"]}


def test_iso_normalises_ecs_and_metadata_timestamps():
    assert iso("2026-11-12T16:42:15.123456789Z") == "2026-11-12T16:42:15Z"
    assert iso("2026-11-12T17:42:15+01:00") == "2026-11-12T16:42:15Z"
    assert iso(datetime(2026, 11, 12, 16, 42, 15, 500, tzinfo=timezone.utc)) == "2026-11-12T16:42:15Z"
    assert iso("0001-01-01T00:00:00Z") is None and iso(None) is None and iso("garbage") is None


TYPES = ["g4dn.2xlarge", "g6.2xlarge", "g5.2xlarge", "g4dn.4xlarge"]
ICE = ("Could not launch On-Demand Instances. InsufficientInstanceCapacity - We currently do not have sufficient "
       "g4dn.2xlarge capacity in the Availability Zone you requested (eu-west-2b). Our system will be working on it.")


def test_waiting_for_an_instance_says_which_and_why():
    fleet = {"instanceTypes": TYPES, "instances": [], "activities": []}
    lp = launch_progress(BASE, ecs={"lastStatus": "PROVISIONING"}, fleet=fleet, now=T0 + 90)
    s = steps(lp)
    assert s["capacity"]["status"] == "active" and s["capacity"]["elapsedS"] == 90
    assert s["capacity"]["detail"] == ("Requesting a GPU instance: g4dn.2xlarge first; if EC2 has none, g6.2xlarge, "
                                       "g5.2xlarge, g4dn.4xlarge.")
    assert all(s[k]["status"] == "pending" for k in ("images", "packages", "simulator", "control", "audit", "episodes"))
    assert lp["current"]["id"] == "capacity"
    # a launch failed in one zone, the next one is booting in another
    fleet = {"instanceTypes": TYPES, "activities": [
        {"at": at(10), "status": "Failed", "description": "Launching a new EC2 instance.  Status Reason: ...", "message": ICE},
        {"at": at(-600), "status": "Failed", "message": ICE.replace("eu-west-2b", "eu-west-2c")}],   # before this run
        "instances": [{"id": "i-0abc", "type": "g4dn.2xlarge", "az": "eu-west-2a", "state": "InService",
                       "registered": False, "busy": False, "launchedAt": at(20)}]}
    d = steps(launch_progress(BASE, ecs={"lastStatus": "PROVISIONING"}, fleet=fleet, now=T0 + 140))["capacity"]["detail"]
    assert d.startswith("Launching a g4dn.2xlarge in eu-west-2a (i-0abc, started 2 min 00 s ago): booting: NVIDIA driver")
    assert "Earlier launch attempt failed: no g4dn.2xlarge capacity in eu-west-2b" in d and "eu-west-2c" not in d
    pending = {**fleet, "instances": [{**fleet["instances"][0], "state": "Pending"}], "activities": []}
    assert "EC2 is starting it" in steps(launch_progress(BASE, fleet=pending, now=T0 + 30))["capacity"]["detail"]
    busy = {"instanceTypes": TYPES, "activities": [], "instances": [
        {"id": f"i-{n}", "type": "g4dn.2xlarge", "az": "eu-west-2a", "state": "InService", "registered": True, "busy": True}
        for n in (1, 2)]}
    assert "All 2 GPU instances are running other simulations" in steps(launch_progress(BASE, fleet=busy, now=T0 + 30))["capacity"]["detail"]
    free = {**busy, "instances": [{**busy["instances"][0], "busy": False}, busy["instances"][1]]}
    assert "A g4dn.2xlarge in eu-west-2a (i-1) is free" in steps(launch_progress(BASE, fleet=free, now=T0 + 30))["capacity"]["detail"]
    late = launch_progress(BASE, ecs={"lastStatus": "PROVISIONING"}, fleet={"instanceTypes": TYPES}, now=T0 + 3600)
    assert "taking long" in steps(late)["capacity"]["detail"]
    placed = launch_progress({**BASE, "status": "running", "phase": "sim_starting", "startedAt": at(400),
                              "instanceType": "g4dn.2xlarge", "instanceId": "i-0abc", "instanceAz": "eu-west-2a"}, now=T0 + 500)
    assert placed["steps"][0]["label"] == "GPU instance: g4dn.2xlarge (eu-west-2a)" and placed["instance"]["instanceId"] == "i-0abc"


def test_image_pull_then_packages():
    s = steps(launch_progress(BASE, ecs={"lastStatus": "PENDING", "pullStartedAt": at(300)}, now=T0 + 330))
    assert s["capacity"]["status"] == "done" and s["capacity"]["durationS"] == 300
    assert s["images"]["status"] == "active" and s["images"]["elapsedS"] == 30
    s = steps(launch_progress(BASE, ecs={"lastStatus": "PENDING", "pullStartedAt": at(300), "pullStoppedAt": at(400),
                                         "containers": {"init": {"lastStatus": "RUNNING"}}}, now=T0 + 410))
    assert s["images"]["durationS"] == 100 and s["packages"]["status"] == "active" and "rover" in s["packages"]["detail"]
    s = steps(launch_progress(BASE, ecs={"lastStatus": "STOPPED", "pullStartedAt": at(300), "pullStoppedAt": at(400),
                                         "containers": {"init": {"exitCode": 1}}}, now=T0 + 410))
    assert s["packages"]["status"] == "failed" and "exited with 1" in s["packages"]["detail"]


RUNNING = {**BASE, "status": "running", "phase": "sim_starting", "startedAt": at(420),
           "ecsTimes": {"pullStartedAt": "2026-11-12T10:05:00.5Z", "pullStoppedAt": at(400),
                        "containers": {"init": {"startedAt": at(401), "finishedAt": at(418), "exitCode": 0}}}}


def test_simulator_and_control_stack_in_parallel():
    h = {**RUNNING, "simStatus": {"stage": "warmup", "detail": "Rendering the first camera frames", "stageS": 40,
                                  "simTime": 1.5, "rtf": 0.4},
         "controlStatus": {"reachable": True, "nav2Running": True, "nodesActive": 5, "nodesTotal": 7,
                           "inactive": ["amcl", "bt_navigator"]}}
    lp = launch_progress(h, now=T0 + 500)
    s = steps(lp)
    assert [s[k]["status"] for k in ("capacity", "images", "packages")] == ["done"] * 3
    assert s["packages"]["durationS"] == 17                       # init container start..finish (task metadata)
    overlap = {**RUNNING, "ecsTimes": {**RUNNING["ecsTimes"], "pullStoppedAt": at(450)}}     # sim image still pulling
    assert steps(launch_progress(overlap, now=T0 + 500))["packages"]["durationS"] == 17
    assert s["simulator"]["status"] == "active" and "first camera frames" in s["simulator"]["detail"]
    assert "0.40× real time" in s["simulator"]["detail"] and "— 40 s in this stage" in s["simulator"]["detail"]
    assert s["control"]["status"] == "active" and "5 of 7" in s["control"]["detail"] and "amcl" in s["control"]["detail"]
    assert lp["current"]["id"] == "simulator"
    arm = steps(launch_progress({**h, "controlStatus": {"reachable": True, "jointStates": 0}}, arm=True, now=T0 + 500))
    assert "joint states" in arm["control"]["detail"]


def test_episodes_and_a_successful_finish():
    h = {**RUNNING, "phase": "episode", "simReadyAt": at(520), "controlUpAt": at(530), "controlReadyAt": at(535),
         "episodesStartedAt": at(536),
         "episodeStatus": {"episode": "ep-002", "index": 2, "total": 3, "phase": "running", "simS": 42.0, "timeoutS": 360}}
    s = steps(launch_progress(h, {"done": 1, "total": 3}, now=T0 + 700))
    assert s["simulator"]["durationS"] == 100 and s["audit"]["durationS"] == 5
    assert s["episodes"]["status"] == "active" and s["episodes"]["detail"].startswith("Episode 2 of 3: running: 42 s of 360")
    load = steps(launch_progress({**h, "episodeStatus": {**h["episodeStatus"], "phase": "controller_starting"}},
                                 {"done": 1, "total": 3}, arm=True, now=T0 + 700))
    assert "loads its model" in load["episodes"]["detail"]
    done = launch_progress({**h, "status": "succeeded", "phase": "done", "finishedAt": at(900)}, now=T0 + 1000)
    assert all(x["status"] == "done" for x in done["steps"]) and done["current"] is None and done["elapsedS"] == 900


def test_runs_from_older_runners_still_complete_their_steps():
    h = {**BASE, "status": "running", "phase": "episode", "startedAt": at(200), "simReadyAt": at(800),
         "controlReadyAt": at(830)}
    s = steps(launch_progress(h, {"done": 1, "total": 3}, now=T0 + 900))
    assert [s[k]["status"] for k in ("capacity", "images", "packages", "simulator", "control", "audit")] == ["done"] * 6
    assert s["episodes"]["status"] == "active" and s["simulator"]["durationS"] == 600
    assert all(s[k]["durationS"] is None for k in ("images", "packages", "control", "audit"))     # not recorded


def test_a_failure_marks_its_step_and_skips_the_rest():
    h = {**RUNNING, "status": "failed", "phase": "error", "finishedAt": at(900),
         "failureReason": "simulator start: simulator did not become ready within 2400s"}
    lp = launch_progress(h, now=T0 + 1000)
    s = steps(lp)
    assert s["simulator"]["status"] == "failed" and "did not become ready" in s["simulator"]["detail"]
    assert s["control"]["status"] == "skipped" and s["episodes"]["status"] == "skipped"
    assert lp["current"]["id"] == "simulator"
    cancelled = steps(launch_progress({**BASE, "status": "cancelled", "finishedAt": at(60)}, now=T0 + 100))
    assert cancelled["capacity"]["status"] == "stopped" and cancelled["images"]["status"] == "skipped"


def test_runner_progress_helpers():
    from robots_sim_runner.lifecycle import control_status, sim_status, task_timings

    meta = {"PullStartedAt": "2026-11-12T10:05:00.123Z", "PullStoppedAt": "2026-11-12T10:06:40Z",
            "Containers": [{"Name": "init", "StartedAt": "2026-11-12T10:06:41Z", "FinishedAt": "2026-11-12T10:06:58Z",
                            "ExitCode": 0}, {"Name": "runner", "StartedAt": "2026-11-12T10:07:00Z"}]}
    t = task_timings(meta)
    assert t["containers"]["init"]["exitCode"] == 0 and "finishedAt" not in t["containers"]["runner"]
    assert task_timings(None) is None
    s = sim_status({"stage": "stage", "stage_detail": "Loading the scene", "stage_s": 3.2, "sim_time": 0}, 61.4)
    assert s["detail"] == "Loading the scene" and s["elapsedS"] == 61
    assert sim_status({}, 5)["detail"] == "Waiting for the simulator process"
    c = control_status({"robot": "rover", "nav2_running": True, "lifecycle_active": {"amcl": False, "map_server": True},
                        "localised": False}, 30)
    assert c["reachable"] and c["nodesActive"] == 1 and c["inactive"] == ["amcl"]
    refused = control_status({"error": "URLError(refused)"}, 3)       # not up yet: not an error of the stack
    assert not refused["reachable"] and refused["error"] is None
