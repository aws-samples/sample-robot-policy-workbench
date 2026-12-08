"""A run on the Sprout is refused with a clear reason until the simulator can run its bundles."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "api"), str(Path(__file__).resolve().parent)]
from robots_sim_api import catalog, runs  # noqa: E402
from robots_sim_api.runs import ApiError  # noqa: E402


def _robot(available: bool) -> dict:
    return {"name": "sprout", "doc": {"sim": {"policy": {"runner": "fauna_bundle", "adapter_available": available}}},
            "control_stacks": [], "profiles": ["core", "base_legged"]}


def test_runs_on_sprout_are_refused_until_the_adapter_is_deployed(monkeypatch):
    monkeypatch.setattr(catalog, "get", lambda kind, name: _robot(False) if kind == "robots" else {"doc": {}, "name": name})
    with pytest.raises(ApiError) as e:
        runs._validate({"robot": "sprout", "scene": "s", "task": "t", "controller": "c"})
    assert e.value.status == 400 and "does not run its policy bundles yet" in str(e.value.message if hasattr(e.value, "message") else e.value)


def test_the_guard_lifts_with_the_flag(monkeypatch):
    monkeypatch.setattr(catalog, "get", lambda kind, name: _robot(True) if kind == "robots" else {"doc": {}, "name": name, "compatible_profiles": []})
    with pytest.raises(ApiError) as e:            # past the guard, the next check (no control stack) refuses it
        runs._validate({"robot": "sprout", "scene": "s", "task": "t", "controller": "c"})
    assert "bundles yet" not in str(e.value.args) and "bundles yet" not in str(getattr(e.value, "message", ""))
