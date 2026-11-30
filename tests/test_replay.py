"""Replaying a dataset in robots-sim (design §5.11): the shared format, the runner's placement, the API."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "contracts"))

from robots_sim_contracts.instances import make_instances  # noqa: E402
from robots_sim_contracts.packages import load_controller, load_scene, load_task  # noqa: E402
from robots_sim_contracts.replay import apply_replay, episode_actions, replay_doc, replay_key  # noqa: E402


def _doc():
    return replay_doc(30, ["a", "b"], [
        {"start": {"objects": {"Cube": [0.2341, 0.0195, 0.0125]}}, "action": [[1, 2], [3, 4]]},
        {"index": 1, "start": {"objects": {"Cube": [0.27, -0.01, 0.0125]}}, "action": [[5, 6]]},
    ])


def test_runner_places_objects_at_the_recorded_starts():
    task, scene = load_task("lift_cube", ROOT / "packages"), load_scene("so101_table_lift", ROOT / "packages")
    insts = make_instances(task, scene, seed=42, count=3)
    out = apply_replay(insts, _doc())
    assert [i["replay_episode"] for i in out] == [0, 1, 0]                 # more episodes than recordings: wraps
    assert out[0]["objects"][0]["xyz"] == [0.2341, 0.0195, 0.0125]
    assert out[1]["objects"][0]["xyz"] == [0.27, -0.01, 0.0125]
    assert "replay_episode" not in insts[0]                                # the originals are untouched
    assert episode_actions(_doc(), 1) == [[5.0, 6.0]]
    with pytest.raises(KeyError):
        episode_actions(_doc(), 7)


def test_replay_key_takes_only_dataset_ids():
    assert replay_key("20261121-064154-f4c162") == "datasets/20261121-064154-f4c162/dataset/meta/replay.json"
    for bad in ("../x", "20261121-064154-f4c162/../../training", ""):
        with pytest.raises(ValueError):
            replay_key(bad)


def test_replay_stack_package_and_code():
    ctl = load_controller("replay", ROOT / "packages")
    assert ctl.doc["entrypoint"] == "robots_sim_control.controllers.policy_runner"
    src = (ROOT / "images/control/robots_sim_control/controllers/policy_runner.py").read_text()
    ast.parse(src)
    assert "simulation_interfaces" not in src and "TRACE_DIR" not in src     # no ground truth, no simulator control


def test_api_requires_the_dataset_for_the_replay_stack():
    from robots_sim_api import runs

    assert runs.ALLOWED_PARAMS["REPLAY_DATASET"]("20261121-064154-f4c162") == "20261121-064154-f4c162"
    with pytest.raises(ValueError):
        runs.ALLOWED_PARAMS["REPLAY_DATASET"]("../../packages")
    src = (ROOT / "api/robots_sim_api/runs.py").read_text()
    assert 'payload.get("controller") == "replay" and "REPLAY_DATASET" not in params' in src
