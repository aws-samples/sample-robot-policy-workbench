"""Plugins of fauna-lab's trainer: the code a research candidate adds to a Sprout training (levels 3 and 4 of the search space).

A plugin is a pushed component (``kind: recipe``, ``engine: fauna_lab``; contracts ``component.py``) with a
``register: package.module:function`` entry. The training job fetches its bundle and ``fauna_train.py`` calls
``function(api, params)`` before fauna-lab builds its runner, with an :class:`PluginAPI` that the platform owns:

    def register(api, params):
        api.register_ppo("HIMPPOHuber", HIMPPOHuber)          # a new RL algorithm, named from agent.algorithm.class_name
        api.register_actor_critic("MyCritic", MyCritic)         # a new actor-critic (a new value function, for one), named
                                                                # from agent.actor_critic.class_name
        api.set_rollout_engine(factory)                         # a replacement rollout, return and update loop
        api.set_training_hook(factory)                          # per-iteration hooks (curricula, schedules)
        api.set_symmetry_manager(cls)                           # mirror flips for new observation terms
        api.patch_env_cfg(lambda cfg: ...)                      # change the built environment cfg: reward, observation,
                                                                # event and curriculum terms

Going through this object, not fauna-lab's module globals, means every change is printed as a ``[plugin]`` line and recorded
in the job's summary, and a release of fauna-lab that renames a registry changes this file, not every candidate.
What a plugin cannot change is fixed elsewhere: the exported bundle must pass the deploy-bundle checks (the actor reads only
the observations the robot computes), and the evaluation runs in a separate process on the exported graph alone.
"""
from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

NAME = __import__("re").compile(r"^[A-Za-z][A-Za-z0-9_]{1,63}$")


class PluginError(RuntimeError):
    pass


class PluginAPI:
    def __init__(self, runner_module: Any, log: Callable[[str], None] = print) -> None:
        self._rm = runner_module
        self._log = log
        self.env_patches: list[Callable[[Any], None]] = []
        self.registered: list[dict[str, str]] = []

    def _note(self, what: str, name: str) -> None:
        self.registered.append({"what": what, "name": name})
        self._log(f"[plugin] {what}: {name}")

    @property
    def ppos(self) -> dict[str, type]:
        return dict(self._rm.PPOS)

    @property
    def actor_critics(self) -> dict[str, type]:
        return dict(self._rm.ACTOR_CRITICS)

    def register_ppo(self, name: str, cls: type) -> None:
        if not NAME.match(name):
            raise PluginError(f"algorithm name {name!r}: letters, digits and _")
        if name in self._rm.PPOS:
            raise PluginError(f"algorithm {name!r} exists already (fauna-lab's, or registered earlier)")
        self._rm.PPOS[name] = cls
        self._note("algorithm", name)

    def register_actor_critic(self, name: str, cls: type) -> None:
        if not NAME.match(name):
            raise PluginError(f"actor-critic name {name!r}: letters, digits and _")
        if name in self._rm.ACTOR_CRITICS:
            raise PluginError(f"actor-critic {name!r} exists already (fauna-lab's, or registered earlier)")
        self._rm.ACTOR_CRITICS[name] = cls
        self._note("actor-critic", name)

    def set_rollout_engine(self, factory: Callable[[Any], Any]) -> None:
        self._rm.ROLLOUT_ENGINE_FACTORY = factory
        self._note("rollout engine", getattr(factory, "__name__", "factory"))

    def set_training_hook(self, factory: Callable[[Any], Any]) -> None:
        self._rm.TRAINING_HOOK_FACTORY = factory
        self._note("training hook", getattr(factory, "__name__", "factory"))

    def set_symmetry_manager(self, cls: type) -> None:
        self._rm.SYMMETRY_MANAGER_CLASS = cls
        self._note("symmetry manager", getattr(cls, "__name__", "class"))

    def patch_env_cfg(self, fn: Callable[[Any], None]) -> None:
        self.env_patches.append(fn)
        self._note("environment patch", getattr(fn, "__name__", "function"))

    def apply_env_patches(self, env_cfg: Any) -> None:
        for fn in self.env_patches:
            fn(env_cfg)


def load_plugin(folder: Path, register: str, params: dict[str, Any], api: PluginAPI) -> None:
    """Import the plugin's module from ``folder`` (its pinned requirements first, when it has some) and call its register."""
    folder = Path(folder)
    req = folder / "requirements.txt"
    if req.is_file() and req.read_text().strip():
        deps = folder.parent / "plugin_deps"
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(deps), "-r", str(req)], check=True)
        sys.path.insert(0, str(deps))
    sys.path.insert(0, str(folder))
    mod, _, fn = register.partition(":")
    try:
        getattr(importlib.import_module(mod), fn)(api, params)
    except PluginError:
        raise
    except Exception as e:  # noqa: BLE001 - the plugin's error, reported with its traceback by the caller
        raise PluginError(f"{register} failed: {e!r}") from e
    api._log(f"[plugin] {register} done: {json.dumps(api.registered)}")
