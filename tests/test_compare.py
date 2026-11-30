"""Comparing two runs on the same episodes (design §5.11)."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from fixture_packages import TREE  # noqa: E402
os.environ["PACKAGES_DIR"] = str(TREE)
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "api")]

from robots_sim_contracts.stats import _binom_two_sided, compare_runs, episodes_needed, fisher_exact  # noqa: E402

from test_api import FakeLauncher, call  # noqa: E402


def ep(i, ok, d=60.0, falls=0):
    return {"index": i, "verdict": {"success": ok, "durationS": d, "falls": falls, "collisions": 0}}


def test_exact_tests_match_reference_values():
    assert _binom_two_sided(0, 6) == pytest.approx(2 / 64)          # 6 discordant pairs all one way
    assert _binom_two_sided(3, 6) == 1.0
    assert fisher_exact(8, 2, 1, 9) == pytest.approx(0.005477, abs=1e-5)   # scipy.stats.fisher_exact([[8,2],[1,9]])
    assert fisher_exact(5, 0, 5, 0) == 1.0
    assert episodes_needed(0.9, 0.6) == 32 and episodes_needed(0.5, 0.5) is None


def test_paired_comparison():
    a = [ep(i, True) for i in range(10)]
    b = [ep(i, i < 2) for i in range(10)]                 # B fails 8 episodes A succeeds in
    r = compare_runs(a, b)
    assert r["paired"] == 10 and r["discordant"] == {"onlyA": 8, "onlyB": 0}
    assert r["pMcNemar"] == pytest.approx(2 / 256, abs=1e-4) and r["verdict"] == "A better"
    same = compare_runs([ep(i, True) for i in range(5)], [ep(i, True, d=70) for i in range(5)])
    assert same["verdict"] == "no difference" and same["meanDurationBothS"] == {"a": 60.0, "b": 70.0}
    assert same["a"]["successRateCI95"][0] == pytest.approx(0.566, abs=1e-3)


def test_compare_api(tmp_path):
    from robots_sim_api import catalog
    from robots_sim_api.app import build_app
    from robots_sim_api.runs import ArtifactStore, InMemoryRunStore

    catalog._CACHE.update(at=0.0, data=None)
    store = InMemoryRunStore()
    app = build_app(store, FakeLauncher(), ArtifactStore(None))
    q = {"robot": "quadruped", "scene": "warehouse_demo", "task": "waypoint_nav", "controller": "nav2_waypoints",
         "episodes": 3, "seed": 42}
    _, r1 = call(app, "POST", "/v1/runs", q)
    _, r2 = call(app, "POST", "/v1/runs", {**q, "model": "spot_fixture"})
    _, r3 = call(app, "POST", "/v1/runs", {**q, "seed": 7})
    for rid, oks in ((r1["runId"], [True, True, True]), (r2["runId"], [True, False, True])):
        for i, ok in enumerate(oks):
            store.update(rid, f"ep-{i + 1:03d}", {"status": "succeeded" if ok else "failed",
                                                  "verdict": {"success": ok, "durationS": 50.0 + i, "falls": int(not ok)}})
    code, c = call(app, "GET", f"/v1/compare?runs={r1['runId']},{r2['runId']}")
    assert code == 200, c
    assert c["paired"] == 3 and c["differs"] == ["model"] and c["b"]["model"] == "spot_fixture"
    assert c["a"]["successes"] == 3 and c["b"]["falls"] == 1 and c["verdict"] == "no difference"
    code, err = call(app, "GET", f"/v1/compare?runs={r1['runId']},{r3['runId']}")
    assert code == 400 and "seed" in err["error"]
    assert call(app, "GET", "/v1/compare?runs=x")[0] == 400
    assert call(app, "GET", f"/v1/compare?runs={r1['runId']},nope")[0] == 404


def test_suite_runs_every_variant_on_the_same_episodes():
    """One request, one run per variant (same scene, task, seed, episodes), every pair compared once done."""
    from robots_sim_api import catalog
    from robots_sim_api.app import build_app
    from robots_sim_api.runs import HEADER, ArtifactStore, InMemoryRunStore

    catalog._CACHE.update(at=0.0, data=None)
    store = InMemoryRunStore()
    app = build_app(store, FakeLauncher(), ArtifactStore(None))
    body = {"name": "patrol", "robot": "quadruped", "scene": "warehouse_demo", "task": "waypoint_nav",
            "controller": "nav2_waypoints", "episodes": 30, "seed": 42,
            "variants": [{"label": "bundled"}, {"label": "ours", "model": "spot_fixture"}]}
    code, s = call(app, "POST", "/v1/suites", body)
    assert code == 202, s
    assert [r["label"] for r in s["runs"]] == ["bundled", "ours"] and s["episodes"] == 30 and s["pairs"] == []
    ids = [r["runId"] for r in s["runs"]]
    headers = [next(i for i in store.get_run(rid) if i["itemId"] == HEADER) for rid in ids]
    assert {h["seed"] for h in headers} == {42} and headers[1]["model"] == "spot_fixture"
    assert {h["suiteId"] for h in headers} == {s["suiteId"]}
    for rid, ok in zip(ids, (True, False)):
        store.update(rid, HEADER, {"status": "succeeded"})
        for i in range(30):
            store.update(rid, f"ep-{i + 1:03d}", {"status": "succeeded", "verdict": {"success": ok or i % 2 == 0, "falls": 0}})
    _, d = call(app, "GET", f"/v1/suites/{s['suiteId']}")
    assert d["status"] == "done" and len(d["pairs"]) == 1
    p = d["pairs"][0]
    assert (p["a"], p["b"]) == ("bundled", "ours") and p["paired"] == 30 and p["verdict"] == "A better"
    assert d["runs"][0]["metrics"]["successes"] == 30 and d["runs"][1]["metrics"]["successes"] == 15
    assert call(app, "GET", "/v1/suites")[1]["items"][0]["suiteId"] == s["suiteId"]
    # variants may only change the robot, control stack, model or params; one variant is allowed (an experiment whose
    # baseline is cached runs only its candidate), none is not
    assert call(app, "POST", "/v1/suites", {**body, "variants": [{"seed": 1}, {"label": "x"}]})[0] == 400
    assert call(app, "POST", "/v1/suites", {**body, "variants": []})[0] == 400


def test_suite_does_not_compare_a_run_that_never_ran():
    """A run whose every episode failed for infrastructure (never placed on the fleet) has no verdicts: it is not paired."""
    from robots_sim_api import catalog
    from robots_sim_api.app import build_app
    from robots_sim_api.runs import HEADER, ArtifactStore, InMemoryRunStore

    catalog._CACHE.update(at=0.0, data=None)
    store = InMemoryRunStore()
    app = build_app(store, FakeLauncher(), ArtifactStore(None))
    body = {"robot": "quadruped", "scene": "warehouse_demo", "task": "waypoint_nav", "controller": "nav2_waypoints",
            "episodes": 3, "seed": 42, "variants": [{"label": "a"}, {"label": "b", "model": "spot_fixture"}]}
    s = call(app, "POST", "/v1/suites", body)[1]
    a, b = (r["runId"] for r in s["runs"])
    store.update(a, HEADER, {"status": "succeeded"})
    for i in range(3):
        store.update(a, f"ep-{i + 1:03d}", {"status": "succeeded", "verdict": {"success": True, "falls": 0}})
    store.update(b, HEADER, {"status": "failed"})
    for i in range(3):
        store.update(b, f"ep-{i + 1:03d}", {"status": "failed", "infrastructureFailure": True,
                                             "failureReason": "run stopped before this episode was scored"})
    d = call(app, "GET", f"/v1/suites/{s['suiteId']}")[1]
    assert d["status"] == "done" and d["pairs"] == []
