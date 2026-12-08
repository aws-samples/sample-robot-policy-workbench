"""Components: a folder with ``component.yaml`` that a run, a suite or an experiment can name instead of a catalog entry.

    my_policy/
      component.yaml        name, kind (policy | controller), entrypoint, robots, params, runtime, requirements
      my_policy/policy.py   kind policy: ``make_policy(robot, params, instruction)`` -> a strands-robots ``Policy``;
                            kind controller: ``main() -> int``, a control stack (robots_sim_control.controllers.base)
      requirements.txt      optional; pinned (``name==version``) lines only

A folder becomes a **bundle**: its files, a content hash, and provenance (repository, commit, path). Bundles are
stored under ``sources/<hash>/`` in the data bucket; a run names a bundle by hash and records it.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - contracts are dependency-free; PyYAML is present wherever components are read
    yaml = None

from .audit import static_audit

MANIFEST = "component.yaml"
MANIFEST_JSON = "_manifest.json"          # beside the files in the bundle: the API is dependency-free and reads this
KINDS = ("policy", "controller", "recipe")
# policy: a strands-robots Policy for an arm, run by the control loop (runtimes policy, vla); controller: a control stack
# of its own (``main()`` with the controllers' base API: Episode, Robot, ArmIO), run like a packaged stack (runtime default)
# recipe: a trainer, ``train(dataset, out, params) -> metrics`` run as a SageMaker job on the training image (runtime
# train), whose ``policy`` entrypoint (``make_policy(robot, params, instruction)``, with ``params["model_dir"]``) runs
# the trained model; the trained model is registered with this bundle as its code
# A recipe with ``engine: fauna_lab`` is a plugin of fauna-lab's trainer (the Sprout, RL image): ``register: pkg.mod:fn``
# (``fn(api, params)`` adds algorithms, critics, hooks and environment changes) and/or ``train: pkg.mod:fn``; it has no
# ``entrypoint`` or ``policy`` (the model it produces is a deploy bundle the simulated firmware runs)
FAUNA_ENGINE = "fauna_lab"
FAUNA_ENTRIES = ("register", "train")
RUNTIMES = {"policy": ("policy", "vla"), "controller": ("default",), "recipe": ("train",)}
DEFAULT_RUNTIME = {"policy": "policy", "controller": "default", "recipe": "train"}
MAX_FILES, MAX_BYTES, MAX_FILE_BYTES = 500, 20 * 1024 * 1024, 5 * 1024 * 1024
SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".mypy_cache", ".pytest_cache"}
NAME = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
ENTRY = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")
PINNED = re.compile(r"^[A-Za-z0-9_.\-\[\]]+==[A-Za-z0-9_.+!\-]+(\s*;.*)?$")
HASH = re.compile(r"^[0-9a-f]{16,64}$")


class ComponentError(ValueError):
    """The component folder or manifest is invalid; the message names the file and the line when there is one."""


def bundle_files(root: Path) -> list[Path]:
    """The files of a component folder, relative to it, sorted; refuses symlinks and oversized folders."""
    out: list[Path] = []
    total = 0
    for p in sorted(Path(root).rglob("*")):
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or p.name == ".DS_Store":
            continue
        if p.is_symlink():
            raise ComponentError(f"{rel}: symbolic links are not allowed in a component")
        if not p.is_file():
            continue
        size = p.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ComponentError(f"{rel}: {size / 1e6:.1f} MB; a component file is at most {MAX_FILE_BYTES / 1e6:.0f} MB "
                                 "(weights belong in a model package)")
        total += size
        out.append(rel)
    if len(out) > MAX_FILES or total > MAX_BYTES:
        raise ComponentError(f"{len(out)} files, {total / 1e6:.1f} MB: a component is at most {MAX_FILES} files and "
                             f"{MAX_BYTES / 1e6:.0f} MB")
    return out


def bundle_hash(root: Path, files: list[Path] | None = None) -> str:
    """A hash of the paths and contents (not of timestamps or modes): the same files give the same hash anywhere."""
    rels = files if files is not None else bundle_files(root)
    return digest_hash({str(rel): hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest() for rel in rels})


def digest_hash(digests: dict[str, str]) -> str:
    """``bundle_hash`` from each file's SHA-256 (hex) by relative path: what the API recomputes for an upload it never
    reads. The files are taken in path order (by path component, as ``bundle_files`` lists them)."""
    h = hashlib.sha256()
    for rel in sorted(digests, key=lambda r: PurePosixPath(r).parts):
        h.update(rel.encode() + b"\0" + bytes.fromhex(digests[rel]))
    return h.hexdigest()[:32]


RESERVED = (MANIFEST_JSON, "_provenance.json", "_pending.json")


def check_upload_path(rel: str) -> str | None:
    """Why ``rel`` cannot be a file of an uploaded bundle, or None."""
    p = PurePosixPath(rel)
    if not rel or rel.startswith("/") or "\\" in rel or p.is_absolute() \
            or any(part in ("", ".", "..") for part in rel.split("/")):
        return f"{rel!r}: a relative path without '.' or '..' parts"
    if any(part in SKIP_DIRS for part in p.parts) or p.name == ".DS_Store":
        return f"{rel!r}: not a component file"
    if rel in RESERVED:
        return f"{rel!r}: reserved name"
    return None


def parse_manifest(text: str) -> dict[str, Any]:
    if yaml is None:
        raise ComponentError("PyYAML is required to read component.yaml")
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ComponentError(f"{MANIFEST}: {e}") from e
    if not isinstance(doc, dict):
        raise ComponentError(f"{MANIFEST}: must be a mapping")
    return doc


def check_manifest(doc: dict[str, Any]) -> list[str]:
    """Problems in a component.yaml document (schema only; ``validate`` also reads the folder)."""
    p: list[str] = []
    if not NAME.match(str(doc.get("name", ""))):
        p.append("name: lowercase letters, digits and _ (2 to 41 characters)")
    kind = doc.get("kind", "policy")
    if kind not in KINDS:
        p.append(f"kind: one of {list(KINDS)}")
        kind = "policy"
    fauna = kind == "recipe" and doc.get("engine") == FAUNA_ENGINE
    if doc.get("engine") not in (None, FAUNA_ENGINE) or (doc.get("engine") and kind != "recipe"):
        p.append(f"engine: only a recipe may name an engine, and only {FAUNA_ENGINE!r}")
    if fauna:
        given = [k for k in FAUNA_ENTRIES if doc.get(k)]
        if not given:
            p.append("a fauna_lab recipe needs 'register' and/or 'train': 'package.module:function'")
        for k in given:
            if not ENTRY.match(str(doc[k])):
                p.append(f"{k}: 'package.module:function'")
    else:
        if not ENTRY.match(str(doc.get("entrypoint", ""))):
            p.append("entrypoint: 'package.module:function'")
        if kind == "recipe" and not ENTRY.match(str(doc.get("policy", ""))):
            p.append("policy: 'package.module:function' returning the trained model's strands-robots Policy")
    robots = doc.get("robots")
    if not isinstance(robots, list) or not robots or not all(isinstance(r, str) for r in robots):
        p.append("robots: a list of the robots this component drives")
    if runtime_of(doc) not in RUNTIMES[kind]:
        p.append(f"runtime: a {kind} component runs in {list(RUNTIMES[kind])}")
    if not isinstance(doc.get("privileged", False), bool):
        p.append("privileged: true or false (true: the policy reads the MuJoCo world's true object poses)")
    elif doc.get("privileged") and kind != "policy":
        p.append("privileged: only a policy reads the world's state")
    params = doc.get("params", {})
    if not isinstance(params, dict) or not all(isinstance(v, (str, int, float, bool)) for v in params.values()):
        p.append("params: a mapping of names to numbers, strings or booleans (the defaults)")
    return p


def validate(root: Path) -> dict[str, Any]:
    """Read and check a component folder; returns the manifest. Raises ``ComponentError`` listing every problem."""
    root = Path(root)
    mf = root / MANIFEST
    if not mf.exists():
        raise ComponentError(f"{root}: no {MANIFEST}")
    doc = parse_manifest(mf.read_text())
    problems = [f"{MANIFEST} {m}" for m in check_manifest(doc)]
    files = bundle_files(root)
    if not problems:
        if doc.get("kind") == "recipe" and doc.get("engine") == FAUNA_ENGINE:
            keys: tuple[str, ...] = tuple(k for k in FAUNA_ENTRIES if doc.get(k))
        else:
            keys = ("entrypoint", "policy") if doc.get("kind") == "recipe" else ("entrypoint",)
        for key in keys:
            mod, _, _ = str(doc[key]).partition(":")
            rel = Path(*mod.split("."))
            if not any(str(f) in (f"{rel}.py", f"{rel}/__init__.py") for f in files):
                problems.append(f"{MANIFEST} {key}: module {mod} is not in the folder ({rel}.py)")
    req = root / "requirements.txt"
    if req.exists():
        for i, line in enumerate(req.read_text().splitlines(), 1):
            line = line.strip()
            if line and not line.startswith("#") and not PINNED.match(line):
                problems.append(f"requirements.txt:{i}: '{line}' must be pinned as name==version")
    for f in static_audit(root)["findings"]:
        problems.append(f"{f['file']}:{f['line']}: {f['why']} ({f['match']})")
    if problems:
        raise ComponentError("\n".join(problems))
    return doc


def runtime_of(doc: dict[str, Any]) -> str:
    kind = doc.get("kind", "policy")
    return str(doc.get("runtime") or DEFAULT_RUNTIME.get(kind, "policy"))


def check_robot(doc: dict[str, Any], robot: str) -> None:
    if robot not in doc.get("robots", []):
        raise ComponentError(f"component {doc.get('name')!r} drives {doc.get('robots')}, not robot {robot!r}")


def check_loaded(doc: dict[str, Any], *, robot: str, entry: str, runtime: str) -> None:
    """The control side checks the folder it fetched against what the API validated for the run (the JSON manifest is
    written by the uploader, component.yaml is in the hashed files)."""
    problems = check_manifest(doc)
    if problems:
        raise ComponentError(f"{MANIFEST}: {'; '.join(problems)}")
    check_robot(doc, robot)
    if doc.get("kind") == "recipe":              # a trained model's run: the recipe's policy entrypoint
        if doc.get("policy") != entry:
            raise ComponentError(f"{MANIFEST} policy {doc.get('policy')!r} differs from the run's {entry!r}")
        return
    if doc["entrypoint"] != entry or runtime_of(doc) != runtime:
        raise ComponentError(f"{MANIFEST} (entrypoint {doc['entrypoint']!r}, runtime {runtime_of(doc)!r}) "
                             f"differs from what the run was validated with ({entry!r}, {runtime!r})")


def source_prefix(bundle: str) -> str:
    if not HASH.match(bundle):
        raise ComponentError(f"bundle id {bundle!r} is not a hash")
    return f"sources/{bundle}/"
