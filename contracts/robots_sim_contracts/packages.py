"""Load and validate robot / scene / task / controller packages (plain directories, YAML or JSON).

Packages are data, not code: a new robot or scene never rebuilds an image. Every image reads them from a local
directory synced from S3 (``PACKAGES_DIR``), laid out as ``robots/<name>/``, ``scenes/<name>/``, ``tasks/<name>/``,
``controllers/<name>/``, ``models/<name>/``.

A **model** is a trained policy a control stack loads (``model.yaml`` + the weights, fetched from a pinned source by
``assets.yaml``). A control stack that runs models (``controller.yaml: models``) names the policy types it can run
and its default model; a run picks any model that fits the stack and the robot, so the same stack is evaluated
with different weights.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # PyYAML is present in every image (ROS, Isaac Sim); JSON is accepted everywhere as a fallback
    import yaml as _yaml
except ImportError:  # pragma: no cover - exercised only in yaml-less environments
    _yaml = None

KINDS = ("robots", "scenes", "tasks", "controllers", "models")
BASE_TYPES = ("wheeled", "legged", "arm")
MANIFEST = {"robots": "robot.yaml", "scenes": "scene.yaml", "tasks": "task.yaml", "controllers": "controller.yaml",
            "models": "model.yaml"}


class PackageError(ValueError):
    """A package is missing or malformed."""


def load_doc(path: Path) -> dict[str, Any]:
    path = Path(path)
    text = path.read_text()
    if _yaml is not None:
        data = _yaml.safe_load(text)
    elif path.suffix in (".yaml", ".yml"):
        raise PackageError(f"{path}: PyYAML is not installed in this interpreter (pip install pyyaml)")
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise PackageError(f"{path}: expected a mapping at the top level")
    return data


def packages_dir() -> Path:
    return Path(os.environ.get("PACKAGES_DIR", Path(__file__).resolve().parents[2] / "packages"))


def _require(doc: dict, keys: list[str], where: str) -> None:
    missing = [k for k in keys if k not in doc]
    if missing:
        raise PackageError(f"{where}: missing keys {missing}")


@dataclass
class Robot:
    name: str
    dir: Path
    doc: dict[str, Any]
    contract: dict[str, Any] = field(default_factory=dict)

    @property
    def ns(self) -> str:
        return self.doc["namespace"]

    @property
    def base_type(self) -> str:
        return self.doc["base"]["type"]

    @property
    def is_arm(self) -> bool:
        return self.base_type == "arm"

    @property
    def footprint_radius(self) -> float:
        return float(self.doc["footprint"]["radius"])

    def usd_reference(self, assets_root: str | None) -> str:
        """Where ``sim.usd`` points (wheeled robots and arms), in this order:
          * a URL (``omniverse://``, ``http(s)://``, ``file:``) or an absolute path: used as is;
          * a file inside the robot package (``robot.usd``, ``usd/my_robot.usd``...): shipped with the package;
          * otherwise a path in the Isaac Sim asset library (``Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd``).
        """
        usd = str(self.doc["sim"]["usd"])
        if "://" in usd or usd.startswith(("file:", "/")):
            return usd
        local = self.dir / usd
        if local.exists():
            return str(local.resolve())
        if not assets_root:
            raise PackageError(f"robot {self.name}: sim.usd {usd!r} is not in the package and no Isaac asset root is set")
        return f"{assets_root.rstrip('/')}/{usd}"

    def provided_topics(self) -> list[dict]:
        return list(self.contract.get("robot_io", {}).get("provides", []))

    def consumed_topics(self) -> list[dict]:
        return list(self.contract.get("robot_io", {}).get("consumes", []))

    def services(self) -> list[dict]:
        return list(self.contract.get("robot_io", {}).get("services", []))


@dataclass
class Scene:
    name: str
    dir: Path
    doc: dict[str, Any]

    def location(self, name: str) -> dict[str, float]:
        try:
            return dict(self.doc["locations"][name])
        except KeyError as e:
            raise PackageError(f"scene {self.name}: unknown location {name!r}") from e

    @property
    def stage_path(self) -> Path:
        return self.dir / self.doc["stage"]

    @property
    def map_yaml(self) -> Path:
        return self.dir / self.doc["map"]

    @property
    def is_manipulation(self) -> bool:
        """A table-top scene for an arm: tracked objects instead of an occupancy map and named floor locations."""
        return self.doc.get("kind", "navigation") == "manipulation"

    @property
    def objects(self) -> list[dict]:
        return list(self.doc.get("objects") or [])


@dataclass
class Task:
    name: str
    dir: Path
    doc: dict[str, Any]


@dataclass
class Controller:
    name: str
    dir: Path
    doc: dict[str, Any]


@dataclass
class Model:
    name: str
    dir: Path
    doc: dict[str, Any]

    @property
    def policy_type(self) -> str:
        return str(self.doc["policy_type"])

    @property
    def weights_dir(self) -> Path:
        """Where the checkpoint is (config.json, weights, processors): ``weights`` in model.yaml, in the package."""
        return self.dir / str(self.doc.get("weights", "fetched"))


def load_robot(name: str, root: Path | None = None) -> Robot:
    d = (root or packages_dir()) / "robots" / name
    if not (d / "robot.yaml").exists():
        raise PackageError(f"robot package {name!r} not found under {d.parent}")
    doc = load_doc(d / "robot.yaml")
    _require(doc, ["name", "namespace", "sim", "base", "sensors", "safety"], f"robot {name}")
    _require(doc["base"], ["type"], f"robot {name}.base")
    if doc["base"]["type"] not in BASE_TYPES:
        raise PackageError(f"robot {name}: base.type must be one of {'|'.join(BASE_TYPES)}")
    if doc["base"]["type"] == "arm":
        _require(doc["base"], ["joints", "gripper_joint", "drive", "init_joint_positions"], f"robot {name}.base")
        _require(doc["sim"], ["usd"], f"robot {name}.sim")
    else:
        _require(doc, ["odometry", "footprint"], f"robot {name}")
        _require(doc["base"], ["max_linear", "max_angular", "cmd_timeout_s"], f"robot {name}.base")
        if "radius" not in doc["footprint"]:
            raise PackageError(f"robot {name}: footprint.radius is required (ground-truth collision check)")
    if doc["base"]["type"] == "wheeled":
        _require(doc["base"], ["kinematics", "wheel_radius", "track_width", "left_joints", "right_joints"], f"robot {name}.base")
        _require(doc["sim"], ["usd"], f"robot {name}.sim")
    elif doc["base"]["type"] == "legged":
        _require(doc["sim"], ["policy"], f"robot {name}.sim")
    _require(doc["sim"], ["base_link_prim", "physics_dt", "render_dt"], f"robot {name}.sim")
    if doc["base"]["type"] != "arm":
        _require(doc["sim"], ["spawn_z"], f"robot {name}.sim")
    contract = load_doc(d / "contract.yaml") if (d / "contract.yaml").exists() else {}
    if not contract:
        raise PackageError(f"robot {name}: contract.yaml missing")
    _derive_motor_units(name, doc)
    return Robot(name=name, dir=d, doc=doc, contract=contract)


def _derive_motor_units(name: str, doc: dict) -> None:
    """``base.motor_units: registry`` (or ``{from: registry, <joint>: {...}}``) takes each joint's range from the
    strands-robots description (limits in degrees) and the motor range from its LeRobot normalisation, so the
    package restates neither. Entries given per joint replace the derived ones (a real arm's calibration)."""
    base = doc.get("base") or {}
    mu = base.get("motor_units")
    if mu != "registry" and not (isinstance(mu, dict) and mu.get("from") == "registry"):
        return
    from .validate import LEROBOT_NORM_MOTOR, registry_limits_deg, registry_robot  # lazy: validate imports this module

    key = doc.get("registry")
    reg = registry_robot(str(key)) if key else None
    limits = registry_limits_deg(str(key)) if key else None
    if not key or reg is None or not limits:
        raise PackageError(f"robot {name}: base.motor_units: registry needs `registry:` naming a robot that the "
                           f"installed strands-robots can load")
    norm = (reg.get("hardware") or {}).get("lerobot_norm") or {}
    given = {k: v for k, v in mu.items() if k != "from"} if isinstance(mu, dict) else {}
    out: dict[str, Any] = {}
    for joint in base.get("joints") or []:
        if joint in given:
            out[joint] = given[joint]
            continue
        motor = LEROBOT_NORM_MOTOR.get(norm.get(joint, norm.get("*")))
        if joint not in limits or motor is None:
            raise PackageError(f"robot {name}: no registry limits or LeRobot normalisation for joint {joint!r}; "
                               f"give it under base.motor_units")
        out[joint] = {"joint_deg": limits[joint], "motor": list(motor)}
    base["motor_units"] = out


def load_scene(name: str, root: Path | None = None) -> Scene:
    d = (root or packages_dir()) / "scenes" / name
    if not (d / "scene.yaml").exists():
        raise PackageError(f"scene package {name!r} not found under {d.parent}")
    doc = load_doc(d / "scene.yaml")
    if doc.get("kind", "navigation") == "manipulation":
        _require(doc, ["name", "stage", "spawns", "objects"], f"scene {name}")
        doc.setdefault("locations", {})
        doc.setdefault("obstacles", [])
    else:
        _require(doc, ["name", "stage", "map", "spawns", "locations", "obstacles"], f"scene {name}")
    return Scene(name=name, dir=d, doc=doc)


def load_task(name: str, root: Path | None = None) -> Task:
    d = (root or packages_dir()) / "tasks" / name
    if not (d / "task.yaml").exists():
        raise PackageError(f"task package {name!r} not found under {d.parent}")
    doc = load_doc(d / "task.yaml")
    _require(doc, ["name", "instruction", "timeout_s", "success", "instances", "compatible_profiles"], f"task {name}")
    return Task(name=name, dir=d, doc=doc)


def arm_start_pose(robot_doc: dict, task_doc: dict | None = None) -> list[float]:
    """An arm's joint positions (rad, ``base.joints`` order) at every episode reset: the robot package's
    ``base.init_joint_positions``, with the task's ``instances.arm_joint_positions`` ({joint: rad}) on top. The simulator's
    reset and the Isaac Lab env of the same task both use this, so a policy trained in Isaac Lab starts where it learnt to."""
    b = robot_doc["base"]
    joints = list(b["joints"])
    q = [float(v) for v in b["init_joint_positions"]]
    over = ((task_doc or {}).get("instances") or {}).get("arm_joint_positions") or {}
    if unknown := sorted(set(over) - set(joints)):
        raise PackageError(f"task {(task_doc or {}).get('name')}: arm_joint_positions names {unknown}, not joints of "
                           f"robot {robot_doc.get('name')} ({joints})")
    for j, v in over.items():
        q[joints.index(j)] = float(v)
    return q


def load_controller(name: str, root: Path | None = None) -> Controller:
    d = (root or packages_dir()) / "controllers" / name
    if not (d / "controller.yaml").exists():
        raise PackageError(f"controller package {name!r} not found under {d.parent}")
    doc = load_doc(d / "controller.yaml")
    _require(doc, ["name", "entrypoint"], f"controller {name}")
    return Controller(name=name, dir=d, doc=doc)


def load_model(name: str, root: Path | None = None) -> Model:
    d = (root or packages_dir()) / "models" / name
    if not (d / "model.yaml").exists():
        raise PackageError(f"model package {name!r} not found under {d.parent}")
    doc = load_doc(d / "model.yaml")
    _require(doc, ["name", "policy_type", "robots", "interface"], f"model {name}")
    return Model(name=name, dir=d, doc=doc)


def model_fits(controller_doc: dict, model_doc: dict, robot_doc: dict | None = None) -> bool:
    """A control stack runs a model when it runs that policy type (``controller.yaml: models.policy_types``) and,
    given a robot, the model was trained for it (``model.yaml: robots``)."""
    types = (controller_doc.get("models") or {}).get("policy_types") or []
    if model_doc.get("policy_type") not in types:
        return False
    return robot_doc is None or robot_doc.get("name") in (model_doc.get("robots") or [])


def firmware_policy_types(robot_doc: dict) -> list[str]:
    """The policy types a robot's simulated firmware can run in place of its default policy
    (``robot.yaml: sim.policy.models.policy_types``; a legged robot's locomotion policy, design §5.11)."""
    return list(((((robot_doc.get("sim") or {}).get("policy") or {}).get("models")) or {}).get("policy_types") or [])


def firmware_fits(robot_doc: dict, model_doc: dict) -> bool:
    """A robot's firmware runs a model when it takes that policy type and the model was trained for the robot."""
    return model_doc.get("policy_type") in firmware_policy_types(robot_doc) and robot_doc.get("name") in (model_doc.get("robots") or [])


def compatible_models(controller_doc: dict, model_docs: list[dict], robot_doc: dict | None = None) -> list[str]:
    return [m["name"] for m in model_docs if model_fits(controller_doc, m, robot_doc)]


def check_compatible(robot: Robot, task: Task) -> None:
    profiles = set(robot.doc.get("profiles", []))
    if not profiles & set(task.doc["compatible_profiles"]):
        raise PackageError(f"task {task.name} needs one of {task.doc['compatible_profiles']}; robot {robot.name} has {sorted(profiles)}")


def catalog(root: Path | None = None) -> dict[str, list[dict]]:
    """Summaries of every package (what the API's /v1/catalog serves)."""
    return {k: [{kk: vv for kk, vv in item.items() if kk not in ("doc", "contract")} for item in v] for k, v in full_catalog(root).items()
            if k in KINDS}


def controller_fits(robot_doc: dict, controller_doc: dict) -> bool:
    """A control stack drives a robot when their profiles intersect and, if the stack lists ``robots`` (a policy
    trained for one embodiment), the robot is one of them."""
    if not set(robot_doc.get("profiles", [])) & set(controller_doc.get("compatible_profiles", [])):
        return False
    only = controller_doc.get("robots")
    return not only or robot_doc.get("name") in only


def compatible_controllers(robot_doc: dict, controller_docs: list[dict]) -> list[str]:
    return [c["name"] for c in controller_docs if controller_fits(robot_doc, c)]


def full_catalog(root: Path | None = None) -> dict[str, Any]:
    """Every package with its full manifest (``doc``), plus robot -> compatible control stacks. This is what the
    publish step writes to S3 as ``catalog.json``; the API serves it and builds task instances from it."""
    root = root or packages_dir()
    docs: dict[str, list[tuple[Path, dict]]] = {k: [] for k in KINDS}
    for kind in KINDS:
        base = root / kind
        if base.is_dir():
            docs[kind] = [(d, load_doc(d / MANIFEST[kind])) for d in sorted(base.iterdir()) if (d / MANIFEST[kind]).exists()]
    controller_docs = [doc for _, doc in docs["controllers"]]
    model_docs = [doc for _, doc in docs["models"]]
    robot_docs = [doc for _, doc in docs["robots"]]
    out: dict[str, Any] = {k: [] for k in KINDS}
    for kind in KINDS:
        for d, doc in docs[kind]:
            item = {"name": doc.get("name", d.name), "display_name": doc.get("display_name", d.name),
                    "description": doc.get("description", ""), "doc": doc}
            if kind == "robots":
                item.update(base_type=doc["base"]["type"], profiles=doc.get("profiles", []),
                            control_stacks=compatible_controllers(doc, controller_docs),
                            firmware_models=[m["name"] for m in model_docs if firmware_fits(doc, m)],
                            contract=load_doc(d / "contract.yaml") if (d / "contract.yaml").exists() else {})
            if kind == "scenes":
                item.update(locations=sorted(doc.get("locations", {})), spawns=sorted(doc.get("spawns", {})))
            if kind == "tasks":
                item.update(compatible_profiles=doc.get("compatible_profiles", []), timeout_s=doc.get("timeout_s"))
            if kind == "controllers":
                item.update(uses_llm=bool(doc.get("uses_llm")), compatible_profiles=doc.get("compatible_profiles", []),
                            robots=[r["name"] for r in robot_docs if controller_fits(r, doc)],
                            models=compatible_models(doc, model_docs),
                            default_model=(doc.get("models") or {}).get("default"))
            if kind == "models":
                wdir = d / str(doc.get("weights", "fetched"))
                size = sum(p.stat().st_size for p in wdir.rglob("*") if p.is_file() and not p.name.startswith(".")) \
                    if wdir.is_dir() else None
                item.update(policy_type=doc.get("policy_type"), robots=list(doc.get("robots") or []), size_bytes=size,
                            control_stacks=[c["name"] for c in controller_docs if model_fits(c, doc)],
                            firmware_robots=[r["name"] for r in robot_docs if firmware_fits(r, doc)])
            out[kind].append(item)
    return out
