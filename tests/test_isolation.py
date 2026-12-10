"""Isolation of automated clients (api isolation.py, design §9): two AI Researcher projects (users in the group ``automation``)
never see, change or name each other's items; what people create stays visible to every project, and people see everything."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_api import RUN, FakeLauncher, call  # noqa: E402

from robots_sim_api import catalog, datasets, hub_models, isolation, trainings  # noqa: E402
from robots_sim_api.app import build_app  # noqa: E402
from robots_sim_api.runs import ArtifactStore, InMemoryRunStore  # noqa: E402
from robots_sim_contracts.dataset import DATASET_ITEM  # noqa: E402
from robots_sim_contracts.training import TRAINING_ITEM  # noqa: E402

A, B, P = "ar-project-a-111111", "ar-project-b-222222", "alice"
AUTO = "[automation]"


@pytest.fixture()
def env():
    catalog._CACHE.update(at=0.0, data=None)
    store, launcher = InMemoryRunStore(), FakeLauncher()
    return build_app(store, launcher, ArtifactStore(None)), store


def as_(who):
    return {"email": who, **({"groups": AUTO} if who.startswith("ar-") else {})}


def _training(store, tid, who, model=None, scope=None):
    item = {"runId": trainings._key(tid), "itemId": TRAINING_ITEM, "trainingId": tid, "recipe": "isaaclab_cartpole",
            "kind": "rl", "status": "succeeded", "createdAt": f"2026-12-09T0{len(tid) % 9}:00:00Z", "createdBy": who,
            **({"scope": scope} if scope else {}),
            **({"model": {"name": model, "policy_type": "isaaclab_locomotion", "robots": []}, "packagePrefix": f"p/{model}"}
               if model else {})}
    store.put(item)


def _dataset(store, dsid, who, scope=None):
    store.put({"runId": datasets._key(dsid), "itemId": DATASET_ITEM, "datasetId": dsid, "status": "succeeded",
               "createdAt": "2026-12-09T00:00:00Z", "createdBy": who, **({"scope": scope} if scope else {})})


def test_an_item_records_whether_its_creator_is_isolated(env):
    app, _ = env
    _, mine = call(app, "POST", "/v1/runs", RUN, **as_(A))
    _, theirs = call(app, "POST", "/v1/runs", RUN, **as_(P))
    assert mine["createdBy"] == A and mine["scope"] == "isolated"
    assert theirs["createdBy"] == P and "scope" not in theirs
    assert isolation.inherit({"createdBy": A, "scope": "isolated"}) == {"createdBy": A, "scope": "isolated"}
    assert isolation.inherit({"createdBy": P}) == {"createdBy": P}


def test_projects_do_not_see_each_others_runs(env):
    app, _ = env
    _, a = call(app, "POST", "/v1/runs", RUN, **as_(A))
    _, b = call(app, "POST", "/v1/runs", RUN, **as_(B))
    _, p = call(app, "POST", "/v1/runs", RUN, **as_(P))
    ids = {r["runId"] for r in call(app, "GET", "/v1/runs", **as_(A))[1]["items"]}
    assert ids == {a["runId"], p["runId"]}                                   # its own and a person's, not project B's
    assert {r["runId"] for r in call(app, "GET", "/v1/runs", **as_(P))[1]["items"]} == {a["runId"], b["runId"], p["runId"]}
    for path in (f"/v1/runs/{b['runId']}", f"/v1/runs/{b['runId']}/chat", f"/v1/runs/{b['runId']}/live"):
        code, err = call(app, "GET", path, **as_(A))
        assert code == 404 and err["error"] == "run not found"              # as if it did not exist
    assert call(app, "POST", f"/v1/runs/{b['runId']}/cancel", **as_(A))[0] == 404
    assert call(app, "GET", f"/v1/compare?runs={a['runId']},{b['runId']}", **as_(A))[0] == 404
    assert call(app, "GET", f"/v1/runs/{p['runId']}", **as_(A))[0] == 200
    assert call(app, "GET", f"/v1/runs/{b['runId']}", **as_(B))[0] == 200


def test_projects_do_not_see_each_others_trainings_datasets_or_models(env):
    app, store = env
    _training(store, "20261209-000000-aaaaaa", A, model="a_model", scope="isolated")
    _training(store, "20261209-000000-bbbbbb", B, model="b_model", scope="isolated")
    _training(store, "20261209-000000-cccccc", P, model="baseline_ref")
    _dataset(store, "ds-b", B, scope="isolated")
    _dataset(store, "ds-p", P)
    catalog._CACHE.update(at=0.0, data=None)
    ids = {t["trainingId"] for t in call(app, "GET", "/v1/trainings", **as_(A))[1]["items"]}
    assert ids == {"20261209-000000-aaaaaa", "20261209-000000-cccccc"}
    code, err = call(app, "GET", "/v1/trainings/20261209-000000-bbbbbb", **as_(A))
    assert code == 404 and "not found" in err["error"]
    for path in ("/monitor", "/logs", "/transfer"):
        assert call(app, "GET", f"/v1/trainings/20261209-000000-bbbbbb{path}", **as_(A))[0] == 404
    assert call(app, "POST", "/v1/trainings/20261209-000000-bbbbbb/demo", {}, **as_(A))[0] == 404
    assert call(app, "POST", "/v1/trainings/20261209-000000-bbbbbb/cancel", {}, **as_(A))[0] == 404
    assert {d["datasetId"] for d in call(app, "GET", "/v1/datasets", **as_(A))[1]["items"]} == {"ds-p"}
    assert call(app, "GET", "/v1/datasets/ds-b", **as_(A))[0] == 404
    models = {m["name"] for m in call(app, "GET", "/v1/catalog/models", **as_(A))[1]["items"]}
    assert "a_model" in models and "baseline_ref" in models and "b_model" not in models
    assert "b_model" not in {m["name"] for m in call(app, "GET", "/v1/catalog", **as_(A))[1]["models"]}
    assert "b_model" in {m["name"] for m in call(app, "GET", "/v1/catalog/models", **as_(P))[1]["items"]}


@pytest.mark.parametrize("body", [
    {"recipe": "isaaclab_cartpole", "modelName": "x1", "resumeFrom": "20261209-000000-bbbbbb"},
    {"recipe": "smolvla_base", "modelName": "x2", "dataset": "ds-b"},
    {"recipe": "smolvla_base", "modelName": "x3", "initFrom": "b_model", "dataset": "ds-p"},
])
def test_a_request_cannot_name_another_projects_item(env, body):
    app, store = env
    _training(store, "20261209-000000-bbbbbb", B, model="b_model", scope="isolated")
    _dataset(store, "ds-b", B, scope="isolated")
    _dataset(store, "ds-p", P)
    catalog._CACHE.update(at=0.0, data=None)
    code, err = call(app, "POST", "/v1/trainings", {**body, "acceptLicence": True}, **as_(A))
    assert code in (400, 404) and ("not found" in err["error"] or "unknown model" in err["error"])
    assert not any(t.get("modelName", "").startswith("x") for t in store.list_items(TRAINING_ITEM))


def test_a_run_cannot_use_another_projects_model_or_dataset(env):
    app, store = env
    _training(store, "20261209-000000-bbbbbb", B, model="b_model", scope="isolated")
    catalog._CACHE.update(at=0.0, data=None)
    code, err = call(app, "POST", "/v1/runs", {**RUN, "model": "b_model"}, **as_(A))
    assert code == 400 and "unknown model 'b_model'" in err["error"]
    _, b_run = call(app, "POST", "/v1/runs", RUN, **as_(B))
    code, err = call(app, "POST", "/v1/datasets", {"runs": [b_run["runId"]], "name": "mine"}, **as_(A))
    assert code == 404 and err["error"] == f"run {b_run['runId']} not found"


def test_component_bundles_are_seen_by_whoever_pushed_their_content():
    req_a = type("R", (), {"groups": ["automation"], "user": A})()
    req_b = type("R", (), {"groups": ["automation"], "user": B})()
    person = type("R", (), {"groups": [], "user": P})()
    theirs = {"pushedBy": B, "scope": "isolated"}
    assert not isolation.bundle_visible(theirs, req_a) and isolation.bundle_visible(theirs, req_b)
    assert isolation.bundle_visible(theirs, person)
    assert isolation.bundle_visible({**theirs, "users": [A]}, req_a)          # A pushed the same content
    assert isolation.bundle_visible({"pushedBy": P}, req_a)                    # a person's bundle
    assert isolation.bundle_visible(None, req_a)


def test_people_are_not_restricted(env):
    app, store = env
    _training(store, "20261209-000000-bbbbbb", B, model="b_model", scope="isolated")
    assert call(app, "GET", "/v1/trainings/20261209-000000-bbbbbb", **as_(P))[0] == 200
    assert hub_models.MODEL_ITEM                                                # imported models follow the same rule (catalog)


def test_an_agent_keeps_everything_its_baselines_were_made_from(env):
    """A person's baseline may be built from an agent's work: trained on another project's dataset, started from a model that
    project imported, with a plugin it pushed. Every project keeps full access to those."""
    app, store = env
    _dataset(store, "ds-b", B, scope="isolated")
    store.put({"runId": hub_models._key("b_import"), "itemId": hub_models.MODEL_ITEM, "name": "b_import", "status": "succeeded",
               "createdBy": B, "scope": "isolated", "model": {"name": "b_import", "robots": []}, "packagePrefix": "p/b"})
    _training(store, "20261209-000000-bbbbbb", B, model="b_model", scope="isolated")
    base = "20261209-000000-cccccc"
    _training(store, base, P, model="baseline_ref")
    trainings._set(store, base, {"datasetId": "ds-b", "initFrom": {"model": "b_import"},
                                 "component": {"bundle": "f" * 32}})
    catalog._CACHE.update(at=0.0, data=None)
    assert call(app, "GET", "/v1/datasets/ds-b", **as_(A))[0] == 200                     # the baseline's dataset
    assert "ds-b" in {d["datasetId"] for d in call(app, "GET", "/v1/datasets", **as_(A))[1]["items"]}
    assert call(app, "GET", "/v1/models/b_import", **as_(A))[0] == 200                   # the model it started from
    assert "b_import" in {m["name"] for m in call(app, "GET", "/v1/catalog/models", **as_(A))[1]["items"]}
    req_a = type("R", (), {"groups": ["automation"], "user": A})()
    assert isolation.bundle_visible({"pushedBy": B, "scope": "isolated"}, req_a, "f" * 32)  # the plugin it used
    assert call(app, "GET", "/v1/trainings/20261209-000000-bbbbbb", **as_(A))[0] == 404  # the rest of B's work stays hidden


def test_a_person_evaluating_a_projects_model_does_not_publish_it(env):
    """People check the agents' work: a person's run of project A's model must not make that model visible to project B."""
    app, store = env
    _training(store, "20261209-000000-aaaaaa", A, model="a_model", scope="isolated")
    catalog._CACHE.update(at=0.0, data=None)
    assert call(app, "POST", "/v1/runs", {**RUN, "model": "a_model"}, **as_(P))[0] in (202, 400)
    assert "a_model" not in {m["name"] for m in call(app, "GET", "/v1/catalog/models", **as_(B))[1]["items"]}
    assert call(app, "GET", "/v1/trainings/20261209-000000-aaaaaa", **as_(B))[0] == 404


def test_people_see_every_projects_ongoing_work(env):
    app, store = env
    _training(store, "20261209-000000-aaaaaa", A, model="a_model", scope="isolated")
    _training(store, "20261209-000000-bbbbbb", B, model="b_model", scope="isolated")
    _, run = call(app, "POST", "/v1/runs", RUN, **as_(B))
    items = call(app, "GET", "/v1/trainings", **as_(P))[1]["items"]
    assert {t["trainingId"] for t in items} == {"20261209-000000-aaaaaa", "20261209-000000-bbbbbb"}
    assert call(app, "GET", f"/v1/runs/{run['runId']}", **as_(P))[0] == 200


def test_control_stacks_and_robots_list_only_the_models_the_caller_may_see(env):
    app, store = env
    _training(store, "20261209-000000-bbbbbb", B, model="b_model", scope="isolated")
    _training(store, "20261209-000000-cccccc", P, model="baseline_ref")
    catalog._CACHE.update(at=0.0, data=None)
    from robots_sim_api import app as app_mod

    req_a = type("R", (), {"groups": ["automation"], "user": A})()
    items = [{"name": "ctl", "models": ["b_model", "baseline_ref", "packaged"]}, {"name": "other"}]
    out = app_mod._visible_catalog("controllers", items, req_a)
    assert out[0]["models"] == ["baseline_ref"] and out[1] == {"name": "other"}   # 'packaged' is not in this fixture catalog
    robots = app_mod._visible_catalog("robots", [{"name": "r", "firmware_models": ["b_model"]}], req_a)
    assert robots[0]["firmware_models"] == []
    person = type("R", (), {"groups": [], "user": P})()
    assert app_mod._visible_catalog("controllers", items, person) is items
