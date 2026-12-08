"""infrastructure/scripts/install_policies.py: what each robot installs."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("install_policies", ROOT / "infrastructure" / "scripts" / "install_policies.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_sprout_installs_fauna_examples_and_optionally_the_reference():
    m = _load()
    assert [(r, n) for r, n, _ in m.installs("sprout")] == [
        ("fauna_sprout_walk_example", "sprout_walk_example"), ("fauna_sprout_compliant_walk_example", "sprout_compliant_walk_example")]
    ref = m.installs("sprout", reference=True)[-1]
    assert ref == ("fauna_sprout_walk", "sprout_walk_ref", {"iterations": 700, "numEnvs": 4096, "seed": 42})


def test_the_isaac_lab_legged_robots_are_unchanged():
    m = _load()
    assert m.installs("quadruped") == [("isaaclab_spot_flat", "quadruped_flat", {})]
    assert m.installs("go2", iterations=1500) == [("isaaclab_go2_flat", "go2_flat", {"iterations": 1500})]
