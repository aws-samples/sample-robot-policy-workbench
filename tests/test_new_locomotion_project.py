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


def test_the_sprout_demo_projects_load():
    from robots_sim_client.candidate import load_candidate
    from robots_sim_contracts.component import validate
    for name, recipe in (("sprout-walk-tune", "fauna_sprout_walk"), ("sprout-walk-open", "fauna_sprout_walk"),
                         ("sprout-compliant-walk-current-budget", "fauna_sprout_compliant_walk")):
        src = ROOT / "integrations" / "demos" / name / "src"
        spec = X.load_spec(src)
        assert spec["name"] == name and spec["engine"] == "fauna" and spec["limits"]["train_wall_min"] == 75
        assert load_candidate(src, spec)["training"]["recipe"] == recipe
        assert os.access(src / "evaluate.sh", os.X_OK)
        for comp in sorted((src / "components").glob("*")) if (src / "components").is_dir() else []:
            assert validate(comp)["engine"] == "fauna_lab", comp


def test_the_plugins_in_the_demo_projects_are_the_examples():
    """A demo project carries its own copy of the example plugins (a project is uploaded as a folder); they must not drift."""
    import filecmp
    examples = ROOT / "examples" / "components"
    for demo in (ROOT / "integrations" / "demos").glob("sprout-*/src/components/*"):
        original = examples / demo.name
        assert original.is_dir(), f"{demo}: no example of that name"
        diff = filecmp.dircmp(original, demo, ignore=["__pycache__"])
        stack, bad = [diff], []
        while stack:
            d = stack.pop()
            bad += d.left_only + d.right_only + d.diff_files
            stack += list(d.subdirs.values())
        assert not bad, f"{demo} differs from {original}: {bad}"
