"""Model packages: a control stack that runs trained policies, swapped per run (no GPU, no Hub access)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "packages"
from fixture_packages import TREE  # noqa: E402
os.environ.setdefault("PACKAGES_DIR", str(TREE))

from robots_sim_contracts.assets import declared_assets  # noqa: E402
from robots_sim_contracts.packages import compatible_models, full_catalog, load_controller, load_model, model_fits  # noqa: E402
from robots_sim_contracts.validate import Report, validate_all, validate_model  # noqa: E402

MODELS = ["smolvla_pickorange_15k", "smolvla_pickorange_30k", "smolvla_pickorange_mp_v2", "smolvla_pickorange_mimic"]


def test_reference_models_are_pinned_smolvla_checkpoints_for_the_so101():
    for name in MODELS:
        m = load_model(name, PKG)
        assert m.policy_type == "smolvla" and m.doc["robots"] == ["so101"] and m.doc["tasks"] == ["pick_orange"]
        rev = m.doc["source"]["revision"]
        assert len(rev) == 40                                     # a commit, never a moving branch
        files = {Path(a["url"]).name for a in declared_assets(m.dir)}
        assert {"config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"} <= files
        assert all(f"/resolve/{rev}/" in a["url"] for a in declared_assets(m.dir))
        assert m.doc["interface"]["cameras"] == {"front": "observation.images.front", "wrist": "observation.images.wrist"}
        assert m.doc["interface"]["state"] == {"dim": 6, "units": "motor"}


def test_the_smolvla_stack_runs_every_reference_model():
    ctl = load_controller("smolvla", PKG).doc
    docs = [load_model(n, PKG).doc for n in MODELS]
    assert sorted(compatible_models(ctl, docs)) == sorted(MODELS) and ctl["models"]["default"] == "smolvla_pickorange_15k"
    assert not model_fits(load_controller("nav2_waypoints", PKG).doc, docs[0])
    assert not model_fits(ctl, docs[0], {"name": "rover"})          # trained for the SO-101 only
    cat = full_catalog(PKG)
    smol = next(c for c in cat["controllers"] if c["name"] == "smolvla")
    assert sorted(smol["models"]) == sorted(MODELS) and smol["robots"] == ["so101"]
    assert next(m for m in cat["models"] if m["name"] == MODELS[1])["control_stacks"] == ["smolvla"]


def _copy(tmp: Path) -> Path:
    root = tmp / "packages"
    shutil.copytree(PKG, root, ignore=shutil.ignore_patterns("fetched"))
    return root


def test_validator_checks_models_against_robot_and_checkpoint(tmp_path):
    root = _copy(tmp_path)
    y = root / "models" / "smolvla_pickorange_30k" / "model.yaml"
    y.write_text(y.read_text().replace("    wrist: observation.images.wrist", "    top: observation.images.wrist")
                 .replace("    dim: 6\n    units: motor\n  action", "    dim: 7\n    units: motor\n  action"))
    rep = Report()
    validate_model(rep, root, "smolvla_pickorange_30k")
    msgs = " | ".join(f.message for f in rep.errors)
    assert "uses ['top']" in msgs and "state.dim 7" in msgs
    # once fetched, the checkpoint's own config must agree
    fetched = root / "models" / "smolvla_pickorange_15k" / "fetched"
    fetched.mkdir()
    (fetched / "config.json").write_text(json.dumps({"type": "act", "input_features": {
        "observation.state": {"shape": [6]}, "observation.images.front": {"shape": [3, 480, 640]}}}))
    rep = Report()
    validate_model(rep, root, "smolvla_pickorange_15k")
    msgs = " | ".join(f.message for f in rep.errors)
    assert "checkpoint is a 'act' policy" in msgs and "observation.images.wrist, which is not an input" in msgs


def test_a_stack_default_must_fit(tmp_path):
    root = _copy(tmp_path)
    c = root / "controllers" / "smolvla" / "controller.yaml"
    c.write_text(c.read_text().replace("default: smolvla_pickorange_15k", "default: no_such_model"))
    rep = validate_all(root, ROOT / "images" / "control" / "robots_sim_control" / "controllers")
    assert any("models.default 'no_such_model' is not a model package" in f.message for f in rep.errors)


# ----------------------------------------------------------------------------- API: the run's model


@pytest.fixture()
def app():
    from robots_sim_api import catalog
    from robots_sim_api.app import build_app
    from robots_sim_api.runs import ArtifactStore, InMemoryRunStore
    from test_api import FakeLauncher

    catalog._CACHE.update(at=0.0, data=None)
    launcher = FakeLauncher()
    return build_app(InMemoryRunStore(), launcher, ArtifactStore(None)), launcher


PICK = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "controller": "smolvla",
        "episodes": 2, "seed": 1}


def test_a_run_swaps_the_model_and_defaults_to_the_stacks(app):
    from test_api import call

    api, launcher = app
    code, run = call(api, "POST", "/v1/runs", {**PICK, "model": "smolvla_pickorange_30k"})
    assert code == 202 and run["model"] == "smolvla_pickorange_30k"
    assert launcher.launched[-1][1]["MODEL"] == "smolvla_pickorange_30k"
    code, run = call(api, "POST", "/v1/runs", PICK)
    assert code == 202 and run["model"] == "smolvla_pickorange_15k" and launcher.launched[-1][1]["MODEL"] == "smolvla_pickorange_15k"
    code, err = call(api, "POST", "/v1/runs", {**PICK, "model": "nope"})
    assert code == 400 and "unknown model" in err["error"]
    rover = {"robot": "rover", "scene": "warehouse_demo", "task": "waypoint_nav", "controller": "nav2_waypoints", "episodes": 1}
    code, err = call(api, "POST", "/v1/runs", {**rover, "model": "smolvla_pickorange_15k"})
    assert code == 400 and "does not run models" in err["error"]
    code, run = call(api, "POST", "/v1/runs", rover)
    assert code == 202 and run.get("model") is None and "MODEL" not in launcher.launched[-1][1]
    code, body = call(api, "GET", "/v1/catalog/models")
    assert code == 200 and {m["name"] for m in body["items"]} == set(MODELS) | {"spot_fixture", "remote_lerobot_so101"}
    m = next(x for x in body["items"] if x["name"] == "smolvla_pickorange_15k")
    assert m["reported"]["result"].startswith("8/15") and m["control_stacks"] == ["smolvla"]
