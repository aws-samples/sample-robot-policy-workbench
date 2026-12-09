"""The trainers of the RL recipes and what each supports (design §5.11).

An RL recipe names its trainer (``trainer`` in ``RL_RECIPES``; Isaac Lab's own train.py when absent). The API, the job
driver and the web page ask a recipe what it supports through :func:`supports`, never which trainer it has, so an option
added to one trainer is refused with the same message everywhere for the others, and a new trainer only declares its
capabilities here.

Capabilities (request field in parentheses):

- ``resume``: continue a finished training of the same recipe from its newest checkpoint (``resumeFrom``)
- ``spot``: train on Spot capacity, a restart resuming from the job's own checkpoints (``spot``)
- ``spot_with_resume``: Spot together with ``resumeFrom`` or ``initFrom``
- ``init_from``: start from a catalogue model's checkpoint and train this many more iterations (``initFrom``)
- ``wall_clock_cut``: cut the training at a wall-clock limit and export its newest checkpoint (``trainWallMin``)
- ``plugins``: a pushed component adds code to the trainer (``component``); its manifest names the trainer's plugin engine
- ``clip``: one clip of the trained policy at training time (``video``)
- ``demo``: a clip recorded afterwards for a finished training (``POST /v1/trainings/{id}/demo``, Record Demo)
- ``shipped_reference``: the vendor's shipped policy of the same family is shown beside the trained one
- ``reel``: the progression reel and the reference clip of Isaac Lab's pretrained checkpoint, recorded by the job itself

A recipe that exports a shipped checkpoint (``import_checkpoint``) trains nothing, so it loses what only applies to a training.
"""
from __future__ import annotations

from typing import Any

CAPABILITIES = ("resume", "spot", "spot_with_resume", "init_from", "wall_clock_cut", "plugins", "clip", "demo",
                "shipped_reference", "reel")

# what a request field needs, and how a refusal names it
FIELDS = {"resumeFrom": "resume", "spot": "spot", "initFrom": "init_from", "trainWallMin": "wall_clock_cut",
          "component": "plugins", "video": "clip"}

ISAACLAB, FAUNA_LAB = "isaaclab", "fauna_lab"

TRAINERS: dict[str, dict[str, Any]] = {
    ISAACLAB: {
        "display": "Isaac Lab's train.py (rsl_rl, skrl, ...)",
        "capabilities": {"resume", "spot", "spot_with_resume", "reel"},
        "plugin_engine": None,
        "bundle": "policy_bundle",                    # policy.pt, env.yaml, IO_descriptors.yaml, SUMMARY.json
        "overrides": "ranges",                        # a fixed set of numeric keys, each in a range (RL_OVERRIDES)
        "job": "rl_job",                              # images/rl/trainer: the module whose main() runs the job
    },
    FAUNA_LAB: {
        "display": "fauna-lab's trainers for the Sprout (Fauna Robotics)",
        "capabilities": {"resume", "spot", "init_from", "wall_clock_cut", "plugins", "clip", "demo", "shipped_reference"},
        "plugin_engine": "fauna_lab",
        "bundle": "fauna_deploy",                     # policy.onnx, settings.json, metadata.json, BUNDLE.json
        "overrides": "paths",                         # env./agent. config paths, checked against the configs
        "job": "fauna_job",
    },
}

# what a recipe that exports a shipped checkpoint keeps nothing of: there is no training to resume, cut, extend or plug into
TRAINING_ONLY = {"spot", "init_from", "wall_clock_cut", "plugins", "shipped_reference"}


def trainer(recipe: dict[str, Any] | None) -> str:
    """The trainer of an RL recipe."""
    name = (recipe or {}).get("trainer") or ISAACLAB
    if name not in TRAINERS:
        raise KeyError(f"unknown trainer {name!r}; known: {sorted(TRAINERS)}")
    return name


def capabilities(recipe: dict[str, Any] | None) -> set[str]:
    """What an RL recipe supports (see the module docstring)."""
    caps = set(TRAINERS[trainer(recipe)]["capabilities"])
    if (recipe or {}).get("import_checkpoint"):
        caps -= TRAINING_ONLY
    return caps


def supports(recipe: dict[str, Any] | None, capability: str) -> bool:
    if capability not in CAPABILITIES:
        raise KeyError(f"unknown capability {capability!r}; known: {CAPABILITIES}")
    return capability in capabilities(recipe)


def plugin_engine(recipe: dict[str, Any] | None) -> str | None:
    """The plugin engine a component for this recipe must name (``engine:`` in its manifest), or None."""
    return TRAINERS[trainer(recipe)]["plugin_engine"] if supports(recipe, "plugins") else None


def bundle_format(recipe: dict[str, Any] | None) -> str:
    return TRAINERS[trainer(recipe)]["bundle"]


def override_style(recipe: dict[str, Any] | None) -> str:
    return TRAINERS[trainer(recipe)]["overrides"]


def refusal(recipe_name: str, field: str) -> str:
    """The message for a request field the recipe does not support."""
    what = {"resumeFrom": "continue a finished training", "spot": "train on Spot capacity",
            "initFrom": "continue a catalogue model's checkpoint", "trainWallMin": "a wall-clock limit",
            "component": "a plugin of its trainer", "video": "a clip at training time; its job records its own reel"}[field]
    return f"recipe {recipe_name} does not take '{field}' ({what})"
