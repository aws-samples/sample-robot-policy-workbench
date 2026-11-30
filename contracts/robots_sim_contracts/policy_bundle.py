"""Make a deployable policy bundle from one Isaac Lab training run (design §5.11).

CLI: ``python scripts/make_policy_bundle.py <run dir> <out dir>``; the RL training job (images/rl) calls
``make_bundle`` to publish the bundle next to its SUMMARY.json. Needs PyYAML (present in the Isaac Lab image and on dev
machines; the API Lambda never imports this module).

<run dir> is logs/rsl_rl/<experiment>/<timestamp> (exported/policy.pt, params/env.yaml, io_descriptors/IO_descriptors.yaml).
Writes <out dir>/{policy.pt, env.yaml, IO_descriptors.yaml, agent.yaml, BUNDLE.json}; BUNDLE.json records
the SHA-256 of every file. policy.onnx is left out on purpose: the runner prefers ONNX when a bundle ships both, and the bundle pins policy.pt.
All files must come from the same run (design: the four artifacts are one contract).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import yaml

PARTS = {"policy.pt": "exported/policy.pt",
         "env.yaml": "params/env.yaml", "IO_descriptors.yaml": "io_descriptors/IO_descriptors.yaml",
         "agent.yaml": "params/agent.yaml"}
REQUIRED = ("policy.pt", "env.yaml", "IO_descriptors.yaml")
RUN_FILES = REQUIRED          # what the simulator needs to run a bundle


NAMESPACE_BY_ENGINE = {"physx": ("physxArticulation", "physxRigidBody"), "newton": ("newton", "newton")}


class Tagged:
    """A ``!!python/...`` node of Isaac Lab's env.yaml (tuples, slices...), kept as data and written back with its tag:
    nothing is constructed, so loading is safe and the file round-trips."""

    def __init__(self, tag: str, kind: str, value) -> None:
        self.tag, self.kind, self.value = tag, kind, value


class _Loader(yaml.SafeLoader):
    pass


def _construct_tagged(loader: yaml.SafeLoader, suffix: str, node: yaml.Node) -> Tagged:
    tag = "tag:yaml.org,2002:python/" + suffix
    if isinstance(node, yaml.SequenceNode):
        return Tagged(tag, "seq", loader.construct_sequence(node, deep=True))
    if isinstance(node, yaml.MappingNode):
        return Tagged(tag, "map", loader.construct_mapping(node, deep=True))
    return Tagged(tag, "scalar", loader.construct_scalar(node))


_Loader.add_multi_constructor("tag:yaml.org,2002:python/", _construct_tagged)


class _Dumper(yaml.SafeDumper):
    pass


def _represent_tagged(dumper: yaml.SafeDumper, t: Tagged) -> yaml.Node:
    if t.kind == "seq":
        return dumper.represent_sequence(t.tag, t.value)
    if t.kind == "map":
        return dumper.represent_mapping(t.tag, t.value)
    return dumper.represent_scalar(t.tag, t.value)


_Dumper.add_representer(Tagged, _represent_tagged)


def load_env(path: Path) -> dict:
    """Read an Isaac Lab ``env.yaml`` (its ``!!python/...`` tags are kept as data, nothing is constructed)."""
    return yaml.load(Path(path).read_text(), Loader=_Loader)  # noqa: S506 - SafeLoader; python tags kept as data


def normalise_env(env: dict, engine: str = "physx") -> list[str]:
    """Adapt an Isaac Lab 3.0 env.yaml to the reader of isaacsim.robot.policy.examples 7.2 (Isaac Sim 6.2).

    Isaac Lab 3.0 exports each USD schema config of the robot's spawner with the ``func`` that applies it, and
    ``articulation_props`` as a list (one entry per physics backend). The runner treats every key of these dicts as a
    USD attribute and expects one dict. This keeps the entry for ``engine`` and drops ``func``; values are unchanged.
    Returns what was changed (recorded in BUNDLE.json)."""
    changes: list[str] = []
    spawn = (((env.get("scene") or {}).get("robot") or {}).get("spawn")) or {}
    art_ns, _ = NAMESPACE_BY_ENGINE[engine]
    for key in ("rigid_props", "articulation_props", "collision_props", "mass_props", "joint_drive_props"):
        v = spawn.get(key)
        if isinstance(v, list):
            keep = [x for x in v if isinstance(x, dict) and x.get("_usd_namespace") == art_ns] or v[:1]
            spawn[key] = keep[0] if keep else None
            changes.append(f"scene.robot.spawn.{key}: list of {len(v)} -> the {engine} entry")
            v = spawn[key]
        if isinstance(v, dict) and "func" in v:
            del v["func"]
            changes.append(f"scene.robot.spawn.{key}.func dropped")
    return changes


def make_bundle(run: Path, out: Path, *, require_descriptor: bool = True) -> dict:
    """``require_descriptor=False``: a policy the simulator never runs (an expert that only records demonstrations) may
    lack ``IO_descriptors.yaml`` (Isaac Lab cannot describe every observation term, e.g. the contrib lift task's)."""
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"source_run": run.name, "files": {}}
    required = REQUIRED if require_descriptor else tuple(f for f in REQUIRED if f != "IO_descriptors.yaml")
    for name, rel in PARTS.items():
        src = run / rel
        if not src.is_file():
            if name in required:
                raise SystemExit(f"{src} missing: {name} is required")
            continue
        if name == "env.yaml":
            env = yaml.load(src.read_text(), Loader=_Loader)  # noqa: S506 - SafeLoader; python tags kept as data
            meta["source_env_sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
            meta["env_changes"] = normalise_env(env)
            (out / name).write_text(yaml.dump(env, Dumper=_Dumper, sort_keys=False))
        else:
            shutil.copyfile(src, out / name)
        meta["files"][name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    (out / "BUNDLE.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def swap_policy(bundle: Path, policy: Path, out: Path, *, source: str) -> dict:
    """A bundle that runs another policy with the same task contract: ``bundle``'s env.yaml, IO_descriptors.yaml and
    agent.yaml, ``policy`` as policy.pt (Isaac Lab's pretrained checkpoint of the same task, exported by play.py;
    design §5.11). BUNDLE.json records the new hashes and where the policy came from."""
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"source_run": source, "files": {}, "policy_from": source}
    for name in ("env.yaml", "IO_descriptors.yaml", "agent.yaml"):
        if (bundle / name).is_file():
            shutil.copyfile(bundle / name, out / name)
            meta["files"][name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    shutil.copyfile(policy, out / "policy.pt")
    meta["files"]["policy.pt"] = hashlib.sha256((out / "policy.pt").read_bytes()).hexdigest()
    (out / "BUNDLE.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta
