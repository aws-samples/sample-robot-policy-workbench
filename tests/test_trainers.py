"""The trainer interface (robots_sim_contracts.trainers): every RL option is accepted for a recipe whose trainer declares it and
refused otherwise, with one message, and the API's views carry the capabilities."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_training_rl import InMemoryRunStore, RlSageMaker, build_app  # noqa: E402
from test_api import call  # noqa: E402

from robots_sim_contracts import trainers  # noqa: E402
from robots_sim_contracts.training import RL_RECIPES  # noqa: E402

ISAAC = "isaaclab_cartpole"
SPROUT = "fauna_sprout_walk"
EXAMPLE = "fauna_sprout_walk_example"


def test_every_rl_recipe_names_a_known_trainer_and_its_job_module():
    for name, r in RL_RECIPES.items():
        t = trainers.trainer(r)
        assert t in trainers.TRAINERS, name
        assert (Path(__file__).resolve().parents[1] / "images" / "rl" / "trainer" / f"{trainers.TRAINERS[t]['job']}.py").is_file()
        assert trainers.capabilities(r) <= set(trainers.CAPABILITIES)


def test_capabilities_of_the_two_trainers_and_of_a_shipped_checkpoint():
    assert trainers.capabilities(RL_RECIPES[ISAAC]) == {"resume", "spot", "spot_with_resume", "reel"}
    assert trainers.capabilities(RL_RECIPES[SPROUT]) == {"resume", "spot", "init_from", "wall_clock_cut", "plugins", "clip",
                                                         "demo", "shipped_reference"}
    example = trainers.capabilities(RL_RECIPES[EXAMPLE])          # it trains nothing: no Spot, cut, plugin or reference
    assert example == {"resume", "clip", "demo"}
    assert trainers.plugin_engine(RL_RECIPES[SPROUT]) == "fauna_lab" and trainers.plugin_engine(RL_RECIPES[ISAAC]) is None
    assert trainers.plugin_engine(RL_RECIPES[EXAMPLE]) is None
    with pytest.raises(KeyError):
        trainers.supports(RL_RECIPES[ISAAC], "teleport")
    with pytest.raises(KeyError):
        trainers.trainer({"trainer": "nope"})


# a request field, a value that is valid where supported, and the capability it needs
OPTIONS = [("trainWallMin", 30, "wall_clock_cut"), ("initFrom", "some_model", "init_from"), ("video", True, "clip"),
           ("spot", True, "spot"), ("component", {"bundle": "0" * 32}, "plugins")]


@pytest.mark.parametrize("recipe", [ISAAC, SPROUT, EXAMPLE])
@pytest.mark.parametrize("field,value,cap", OPTIONS)
def test_an_option_is_refused_with_one_message_where_the_trainer_lacks_it(recipe, field, value, cap):
    app = build_app(InMemoryRunStore(), RlSageMaker())
    body = {"recipe": recipe, "modelName": f"m_{field.lower()}", "acceptLicence": True, field: value}
    code, out = call(app, "POST", "/v1/trainings", body)
    if trainers.supports(RL_RECIPES[recipe], cap):
        # supported: it may still be refused for its value (no such model, no such bundle), but never as unsupported
        assert trainers.refusal(recipe, field) not in str(out)
    else:
        assert code == 400 and trainers.refusal(recipe, field) in str(out), out


def test_the_recipes_view_and_a_training_carry_the_capabilities():
    app = build_app(InMemoryRunStore(), RlSageMaker())
    code, rec = call(app, "GET", "/v1/training/recipes")
    by = {r["name"]: r for r in rec["items"] if r.get("kind") == "rl"}
    assert by[SPROUT]["trainer"] == "fauna_lab" and "demo" in by[SPROUT]["capabilities"]
    assert by[SPROUT]["pluginEngine"] == "fauna_lab" and by[ISAAC]["pluginEngine"] is None
    assert "demo" not in by[ISAAC]["capabilities"] and "reel" in by[ISAAC]["capabilities"]
    code, t = call(app, "POST", "/v1/trainings", {"recipe": ISAAC, "modelName": "cart_caps", "acceptLicence": True})
    assert code in (200, 201, 202) and t["capabilities"] == sorted(trainers.capabilities(RL_RECIPES[ISAAC]))
