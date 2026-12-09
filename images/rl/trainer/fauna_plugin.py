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
        api.set_exporter(cls)                                   # the PolicyWrapper that exports an actor of a new structure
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
import re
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
        self.exporter: type | None = None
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

    def set_exporter(self, cls: type) -> None:
        """The class that exports the actor as the bundle graph (a ``PolicyWrapper`` subclass: it also implements the motor envelope
        and the current limit). Needed when an actor-critic registered here changes what the wrapper reads from the actor."""
        if not isinstance(cls, type):
            raise PluginError("set_exporter: a class (a PolicyWrapper subclass)")
        self.exporter = cls
        self._note("exporter", cls.__name__)

    def set_symmetry_manager(self, cls: type) -> None:
        self._rm.SYMMETRY_MANAGER_CLASS = cls
        self._note("symmetry manager", getattr(cls, "__name__", "class"))

    def patch_env_cfg(self, fn: Callable[[Any], None]) -> None:
        self.env_patches.append(fn)
        self._note("environment patch", getattr(fn, "__name__", "function"))

    def apply_env_patches(self, env_cfg: Any) -> None:
        for fn in self.env_patches:
            fn(env_cfg)


def entry_point(folder: Path, entry: str) -> Callable[..., Any]:
    """The function ``entry`` (``package.module:function``) of the plugin's folder, with its pinned requirements installed first
    when it has some."""
    folder = Path(folder)
    req = folder / "requirements.txt"
    if req.is_file() and req.read_text().strip():
        deps = folder.parent / "plugin_deps"
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(deps), "-r", str(req)], check=True)
        if str(deps) not in sys.path:
            sys.path.insert(0, str(deps))
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    mod, _, fn = entry.partition(":")
    try:
        return getattr(importlib.import_module(mod), fn)
    except Exception as e:  # noqa: BLE001 - the plugin's error, reported with its traceback by the caller
        raise PluginError(f"{entry} failed to load: {e!r}") from e


def load_plugin(folder: Path, register: str, params: dict[str, Any], api: PluginAPI) -> None:
    """Import the plugin's module from ``folder`` (its pinned requirements first, when it has some) and call its register."""
    fn = entry_point(folder, register)
    try:
        fn(api, params)
    except PluginError:
        raise
    except Exception as e:  # noqa: BLE001 - the plugin's error, reported with its traceback by the caller
        raise PluginError(f"{register} failed: {e!r}") from e
    api._log(f"[plugin] {register} done: {json.dumps(api.registered)}")


BEST_CHECKPOINT = "BEST_CHECKPOINT"


class Pipeline:
    """What a plugin's ``train(ctx, params)`` (level 5) gets as ``ctx``: fauna-lab's own launcher to run as it likes, and the place
    to leave its result.

    ``ctx.launcher(**changes)`` builds a launcher for the experiment config with ``changes`` applied (a mapping merged into
    ``training``, e.g. ``{"seed": 7, "num_iterations": 100}``); ``launcher.launch_training_session()`` trains it, as many times as the
    pipeline wants (stages, seeds). ``ctx.exp_cfg`` is the config, ``ctx.log_dir`` where checkpoints are written, ``ctx.api`` the
    :class:`PluginAPI`. To choose the policy that is exported, write the path of a ``model_<n>.pt`` under ``ctx.log_dir`` with
    :meth:`choose`; without it the newest checkpoint is exported.
    """

    def __init__(self, exp_cfg: dict, make_launcher: Callable[[dict], Any], log_dir: Path, api: PluginAPI | None) -> None:
        self.exp_cfg, self._make, self.log_dir, self.api = exp_cfg, make_launcher, Path(log_dir), api
        self.terminated: set[int] = set()

    def launcher(self, **changes: Any) -> Any:
        import copy
        cfg = copy.deepcopy(self.exp_cfg)
        cfg["training"].update(changes)
        return self._make(cfg)

    def done(self, launcher: Any) -> None:
        """Terminate a launcher whose training is finished (Isaac Sim holds one environment at a time: do this before building the
        next stage's launcher)."""
        if id(launcher) not in self.terminated:
            self.terminated.add(id(launcher))
            launcher.terminate()

    def newest_checkpoint(self) -> Path | None:
        """The newest ``model_<n>.pt`` under ``log_dir``."""
        pts = [p for p in self.log_dir.glob("**/model_*.pt") if re.fullmatch(r"model_\d+\.pt", p.name)]
        return max(pts, key=lambda p: (p.stat().st_mtime, int(re.sub(r"\D", "", p.stem))), default=None)

    def choose(self, checkpoint: str | Path) -> None:
        p, root = Path(checkpoint).resolve(), self.log_dir.resolve()   # the job's log_dir is a symlink to its work folder
        if root not in p.parents or not re.fullmatch(r"model_\d+\.pt", p.name) or not p.is_file():
            raise PluginError(f"choose({checkpoint}): a model_<n>.pt under {self.log_dir}")
        (self.log_dir / BEST_CHECKPOINT).write_text(str(p.relative_to(root)))
        print(f"[plugin] chosen checkpoint: {p.name}", flush=True)


def chosen_checkpoint(logs: Path) -> Path | None:
    """The checkpoint a pipeline chose (``BEST_CHECKPOINT`` in ``logs``), or None."""
    mark = Path(logs) / BEST_CHECKPOINT
    if not mark.is_file():
        return None
    p = (Path(logs) / mark.read_text().strip()).resolve()
    return p if p.is_file() and Path(logs).resolve() in p.parents else None
