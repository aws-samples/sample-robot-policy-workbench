"""The Sprout RL recipes and their override allowlist (contracts/robots_sim_contracts/fauna_recipes.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "contracts"))
from robots_sim_contracts import training as T  # noqa: E402
from robots_sim_contracts.fauna_recipes import FAUNA_RECIPES, split_overrides  # noqa: E402


def test_recipes_are_registered_as_rl_recipes_for_a_bundle_policy():
    for name, r in FAUNA_RECIPES.items():
        assert T.is_rl(name) and T.RL_RECIPES[name] is r
        assert r["policy_type"] == "fauna_bundle" and r["robot"] == "sprout" and r["trainer"] == "fauna_lab"
        assert r["licence"]["requires_accept"]
        assert bool(r["iter_s"]) == ("import_checkpoint" not in r)             # the speed is measured; an example trains nothing
        assert set(r["instance_types"]) <= set(T.INSTANCES)
        assert r["fauna_config"].startswith("configs/") and r["defaults"]["num_envs"] > 0


def test_overrides_accept_numbers_bools_lists_and_enums_and_come_out_compact():
    out = T.rl_overrides({
        "env.rewards.foot_clearance.weight": 2,
        "env.events.push_robot.params.velocity_range.x": [-0.5, 0.5],
        "agent.algorithm.symmetry": True,
        "agent.algorithm.optimizer": "adamw",
        "agent.actor_critic.critic.mlp_hidden_dims": [512, 256, 128],
        "agent.num_steps_per_env": 64}, "fauna_sprout_walk")
    assert out == ["agent.actor_critic.critic.mlp_hidden_dims=[512,256,128]", "agent.algorithm.optimizer=\"adamw\"",
                   "agent.algorithm.symmetry=true", "agent.num_steps_per_env=64",
                   "env.events.push_robot.params.velocity_range.x=[-0.5,0.5]", "env.rewards.foot_clearance.weight=2.0"]
    assert all(" " not in o for o in out)                    # the job splits its override string on spaces
    env, agent = split_overrides(out)
    assert env["rewards.foot_clearance.weight"] == 2.0 and agent["algorithm.symmetry"] is True
    assert agent["actor_critic.critic.mlp_hidden_dims"] == [512, 256, 128]


@pytest.mark.parametrize("bad", [
    {"env.rewards.foot_clearance.weight": 1000},                  # out of range
    {"env.rewards.foot_clearance.weight": True},                  # a bool is not a number
    {"env.rewards.nope.weight": 1.0},                             # not allowlisted
    {"env.terminations.base_contact": 1.0},                       # terminations are not offered
    {"agent.algorithm.optimizer": "sgd"},
    {"agent.algorithm.symmetry": 1},
    {"agent.num_steps_per_env": 12.5},
    {"env.events.push_robot.interval_range_s": [5, 1]},           # unordered
    {"agent.actor_critic.actor.mlp_hidden_dims": [512]},          # too short
    {"agent.actor_critic.actor.mlp_hidden_dims": [512, 99999]},
    {"scene.num_envs": 10},                                       # harness-owned
])
def test_bad_overrides_are_refused(bad):
    with pytest.raises(ValueError):
        T.rl_overrides(bad, "fauna_sprout_walk")


def test_all_problems_are_reported_together():
    with pytest.raises(ValueError) as e:
        T.rl_overrides({"env.rewards.alive.weight": 9999, "agent.algorithm.optimizer": "sgd"}, "fauna_sprout_walk")
    assert "alive" in str(e.value) and "optimizer" in str(e.value)


def test_compliant_recipe_has_its_own_terms_and_not_the_curriculum_driven_one():
    ok = T.rl_overrides({"env.rewards.constellation.weight": 3.0, "agent.actor_critic.action_lim": 15}, "fauna_sprout_compliant_walk")
    assert len(ok) == 2
    with pytest.raises(ValueError):
        T.rl_overrides({"env.rewards.prevent_leaning_back.weight": -1.0}, "fauna_sprout_compliant_walk")
    with pytest.raises(ValueError):
        T.rl_overrides({"env.rewards.constellation.weight": 3.0}, "fauna_sprout_walk")      # a compliant-only term


def test_stock_recipes_still_take_numbers_only():
    assert T.rl_overrides({"agent.algorithm.learning_rate": 1e-3}, "isaaclab_go2_flat") == ["agent.algorithm.learning_rate=0.001"]
    with pytest.raises(ValueError):
        T.rl_overrides({"agent.algorithm.learning_rate": True}, "isaaclab_go2_flat")
