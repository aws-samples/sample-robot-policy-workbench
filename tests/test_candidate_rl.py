"""The RL training block of a candidate (client/robots_sim_client/candidate.py): validation, request body, cache."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "client")]
from robots_sim_client import candidate as C  # noqa: E402


def _project(tmp_path: Path, cand: dict) -> tuple[Path, dict]:
    (tmp_path / "candidate.yaml").write_text(yaml.safe_dump(cand))
    return tmp_path, {"name": "sprout-walk", "robot": "sprout", "candidate": "candidate.yaml"}


RL = {"recipe": "fauna_sprout_walk", "seed": 7, "iterations": 500, "acceptLicence": True,
      "overrides": {"rewards.foot_clearance.weight": 2.0, "events.push_robot.params.velocity_range.x": [-0.5, 0.5]},
      "agent": {"algorithm.lam": 0.9, "actor_critic.critic.mlp_hidden_dims": [256, 128]}}


def test_an_rl_block_needs_no_dataset_and_is_validated_against_the_allowlist(tmp_path):
    proj, spec = _project(tmp_path, {"training": RL})
    assert C.load_candidate(proj, spec)["training"]["recipe"] == "fauna_sprout_walk"
    assert C.rl_hyperparameters(RL) == {
        "env.rewards.foot_clearance.weight": 2.0, "env.events.push_robot.params.velocity_range.x": [-0.5, 0.5],
        "agent.algorithm.lam": 0.9, "agent.actor_critic.critic.mlp_hidden_dims": [256, 128]}


@pytest.mark.parametrize("patch,needle", [
    ({"overrides": {"rewards.nope.weight": 1.0}}, "cannot be set"),
    ({"overrides": {"rewards.alive.weight": 9999}}, "alive"),
    ({"agent": {"algorithm.optimizer": "sgd"}}, "optimizer"),
    ({"dataset": "abc"}, "unknown keys"),
    ({"initFrom": ""}, "must be a name"),
    ({"resumeFrom": 5}, "must be a name"),
    ({"initFrom": "m", "resumeFrom": "t"}, "choose one"),
    ({"video": "yes"}, "true or false"),
    ({"spot": True}, "unknown keys"),
    ({"iterations": 0}, "positive integer"),
    ({"seed": True}, "positive integer"),
    ({"overrides": [1]}, "mapping"),
])
def test_bad_rl_blocks_are_the_agents_to_fix(tmp_path, patch, needle):
    proj, spec = _project(tmp_path, {"training": {**RL, **patch}})
    with pytest.raises(C.CandidateError, match=needle):
        C.load_candidate(proj, spec)


def test_an_rl_block_may_continue_a_model_or_ask_for_a_clip(tmp_path):
    proj, spec = _project(tmp_path, {"training": {**RL, "initFrom": "sprout_walk_ref", "video": True}})
    t = C.load_candidate(proj, spec)["training"]
    assert t["initFrom"] == "sprout_walk_ref" and t["video"] is True
    proj, spec = _project(tmp_path, {"training": {**RL, "resumeFrom": "20261208-000000-abcdef"}})
    assert C.load_candidate(proj, spec)["training"]["resumeFrom"] == "20261208-000000-abcdef"


def test_a_component_and_a_training_cannot_be_mixed(tmp_path):
    proj, spec = _project(tmp_path, {"component": "x", "training": RL})
    with pytest.raises(C.CandidateError, match="not both"):
        C.load_candidate(proj, spec)


def test_finetune_blocks_still_need_a_dataset(tmp_path):
    proj, spec = _project(tmp_path, {"training": {"recipe": "smolvla_base"}})
    with pytest.raises(C.CandidateError, match="needs at least"):
        C.load_candidate(proj, spec)


class _Store:
    def __init__(self): self.d = {}
    def read(self, k): return self.d.get(k)
    def write(self, k, v): self.d[k] = v


class _Client:
    def __init__(self): self.started = []
    def start_training(self, **body):
        self.started.append(body)
        return {"trainingId": "t1", "estimate": {"usd": 12.3}}
    def training(self, tid):
        return {"status": "succeeded", "cost": {"usd": 11.0}, "controlStacks": []}
    def wait_for(self, fn, **kw): return fn()


def test_prepare_starts_the_rl_training_once_and_caches_it(tmp_path):
    proj, spec = _project(tmp_path, {"training": RL})
    cand = C.load_candidate(proj, spec)
    store, client = _Store(), _Client()
    p = C.prepare(proj, spec, cand, client, store, log=lambda *_: None)
    assert p.error is None and p.model.startswith("sprout_walk_") and p.usd == 11.0
    body = client.started[0]
    assert body["recipe"] == "fauna_sprout_walk" and body["iterations"] == 500 and body["seed"] == 7
    assert body["hyperparameters"]["agent.algorithm.lam"] == 0.9 and "dataset" not in body
    assert "overrides" not in body and "agent" not in body
    again = C.prepare(proj, spec, cand, client, store, log=lambda *_: None)
    assert len(client.started) == 1 and again.model == p.model and again.usd == 0.0     # cached, not charged twice
    cand2 = C.load_candidate(*_project(tmp_path, {"training": {**RL, "seed": 8}}))
    C.prepare(proj, spec, cand2, client, store, log=lambda *_: None)
    assert len(client.started) == 2                                                    # another block trains again
