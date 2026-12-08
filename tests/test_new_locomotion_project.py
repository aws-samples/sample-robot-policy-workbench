"""``rs new autoresearch <folder> --template locomotion``: a Sprout walking-policy project that loads."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "client")]
from robots_sim_client import cli, experiment as X  # noqa: E402
from robots_sim_client.candidate import load_candidate  # noqa: E402


def test_the_scaffold_is_a_valid_engine_fauna_project(tmp_path):
    dest = tmp_path / "my-sprout-project"
    assert cli.cmd_new(None, argparse.Namespace(folder=str(dest), kind="autoresearch", template="locomotion")) == 0
    spec = X.load_spec(dest / "src")
    assert spec["name"] == "my-sprout-project" and spec["engine"] == "fauna" and spec["limits"]["train_wall_min"] == 75
    cand = load_candidate(dest / "src", spec)
    assert cand["training"]["recipe"] == "fauna_sprout_walk" and cand["training"]["seed"] == 43
    assert os.access(dest / "src" / "evaluate.sh", os.X_OK) and (dest / "auto-research.json").is_file()
    assert "{{name}}" not in (dest / "src" / "experiment.yaml").read_text()


def test_the_default_template_is_still_the_component_project(tmp_path):
    dest = tmp_path / "comp"
    assert cli.cmd_new(None, argparse.Namespace(folder=str(dest), kind="autoresearch", template="")) == 0
    assert (dest / "src" / "component.yaml").is_file()
