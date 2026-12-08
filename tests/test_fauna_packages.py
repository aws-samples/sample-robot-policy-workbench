"""Validation of a Sprout robot (runner: fauna_bundle) and of a Fauna bundle as a model package."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "contracts")]
pytest.importorskip("onnxruntime")
import test_fauna_runtime as tfr  # noqa: E402
from robots_sim_contracts import validate as V  # noqa: E402

ROBOT = {
    "name": "sprout", "namespace": "sprout", "profiles": ["core", "base_legged", "sensors"],
    "sim": {"policy": {"runner": "fauna_bundle", "engine": "physx", "fauna": {"robot_generation": "sprout"},
                       "models": {"policy_types": ["fauna_bundle"]}},
            "base_link_prim": "base_link", "spawn_z": 0.7, "physics_dt": 0.005, "render_dt": 0.02},
    "base": {"type": "legged", "max_linear": 0.5, "max_angular": 1.0, "cmd_timeout_s": 0.5},
    "odometry": {"rate_hz": 50}, "footprint": {"radius": 0.4}, "sensors": {}, "safety": {"fall_height": 0.3},
}


def _root(tmp_path: Path, robot: dict | None = None, **bundle_kw) -> Path:
    root = tmp_path / "packages"
    (root / "robots" / "sprout").mkdir(parents=True)
    (root / "robots" / "sprout" / "robot.yaml").write_text(yaml.safe_dump(robot or ROBOT))
    (root / "robots" / "sprout" / "contract.yaml").write_text(yaml.safe_dump({"robot_io": {"provides": [], "consumes": []}}))
    d = tfr._bundle(tmp_path, **bundle_kw)
    (root / "models").mkdir()
    shutil.move(str(d), str(root / "models" / "sprout_test"))
    (root / "models" / "sprout_test" / "model.yaml").write_text(yaml.safe_dump({
        "name": "sprout_test", "policy_type": "fauna_bundle", "robots": ["sprout"], "weights": ".", "interface": {}}))
    return root


def _errors(root: Path) -> list[str]:
    rep = V.Report()
    V.validate_model(rep, root, "sprout_test")
    return [f.message for f in rep.errors]


def test_a_valid_bundle_for_a_sprout_robot_has_no_errors(tmp_path):
    assert _errors(_root(tmp_path)) == []


def test_a_bundle_problem_is_an_error_naming_the_reason(tmp_path):
    errs = _errors(_root(tmp_path, settings_over={"control_dt": 0.01}))
    assert any("fauna bundle" in e and "control_dt" in e for e in errs)


def test_the_robot_must_list_the_policy_type(tmp_path):
    robot = yaml.safe_load(yaml.safe_dump(ROBOT))
    robot["sim"]["policy"]["models"] = {"policy_types": ["isaaclab_locomotion"]}
    assert any("does not list fauna_bundle" in e for e in _errors(_root(tmp_path, robot)))


def test_robot_checks_physics_step_generation_and_policy_type():
    rep = V.Report()
    V._check_fauna_robot(rep, "robots/sprout", ROBOT)
    assert not rep.errors
    bad = yaml.safe_load(yaml.safe_dump(ROBOT))
    bad["sim"]["physics_dt"] = 0.006
    bad["sim"]["policy"]["fauna"] = {}
    bad["sim"]["policy"]["models"] = {}
    rep = V.Report()
    V._check_fauna_robot(rep, "robots/sprout", bad)
    msgs = " | ".join(f.message for f in rep.errors)
    assert "policy_types must list fauna_bundle" in msgs and "robot_generation is missing" in msgs and "whole number" in msgs
