"""Validate robot / scene / task / control-stack packages before they are published (and in the tests).

Each check reports an ERROR (a run with this package would fail, or be scored wrongly) or a WARN (it would run,
but probably not as intended). Beyond the per-package schema it checks what only shows up at run time otherwise:

  * robot     the contract lists exactly the topics the simulator publishes for this robot.yaml (the runtime
              audit fails a run on any missing topic); a package-local USD exists; render_dt is a multiple of
              physics_dt; a legged robot names a policy spec Isaac Sim ships; footprint radius covers the polygon
  * scene     stage, map yaml and map image exist; the stage is Z-up in metres with /World as default prim;
              every spawn and location is inside the map, on a free cell, and not inside an obstacle box
  * task      spawn / return_to / candidates are location names; success keys are known
  * stack     the entrypoint is a module in the audited controllers package and passes the static audit; a stack
              that runs models names policy types and a default model that fits it
  * model     its robots exist; its interface fits them (cameras, state and action size, motor units); once
              fetched, the checkpoint's config.json agrees with model.yaml (policy type, inputs, image size)
  * pairs     which scene x task pairs can generate episodes; which locations a robot's footprint cannot reach

    from robots_sim_contracts.validate import validate_all
    report = validate_all(Path("packages"), controllers_src=Path("images/control/robots_sim_control/controllers"))
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .audit import static_audit
from .geometry import clearance, footprint_points, point_box_distance
from .assets import declared_assets, is_external
from .dataset import dataset_spec
from .randomisation import problems as randomisation_problems
from .hosts import host_problems
from .packages import (KINDS, MANIFEST, PackageError, arm_start_pose, controller_fits, firmware_policy_types, load_controller, load_doc, load_model, load_robot,
                       load_scene, load_task, model_fits)

PROFILES = {"core", "base_wheeled", "base_legged", "manipulator", "sensors"}
BASE_PROFILE = {"wheeled": "base_wheeled", "legged": "base_legged", "arm": "manipulator"}
LEGGED_SPECS = {"spot", "anymal", "go2", "h1"}        # get_<spec>_spec() in Isaac Sim 6.2's isaacsim.robot.policy.examples
TESTED_LEGGED_SPECS = {"spot"}
SUCCESS_KEYS = {"waypoint_tolerance_m", "ordered", "heading_tolerance_rad", "max_collisions", "allow_fall"}
MANIPULATION_SUCCESS_KEYS = {"items", "container", "container_xy_m", "container_z_m", "require_rest_pose", "end_on_success",
                             "goal", "lift_m", "hold_s"}     # goal: place (default) | lift (design §5.11)
CONTROLLER_PKG = "robots_sim_control.controllers."
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")


@dataclass
class Finding:
    level: str          # ERROR | WARN
    where: str          # e.g. robots/rover/contract.yaml
    message: str

    def __str__(self) -> str:
        return f"{self.level:5} {self.where}: {self.message}"


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    scene_task: dict[tuple[str, str], str] = field(default_factory=dict)      # (scene, task) -> "ok" | reason
    robot_stacks: dict[str, list[str]] = field(default_factory=dict)

    def error(self, where: str, msg: str) -> None:
        self.findings.append(Finding("ERROR", where, msg))

    def warn(self, where: str, msg: str) -> None:
        self.findings.append(Finding("WARN", where, msg))

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "ERROR"]

    @property
    def ok(self) -> bool:
        return not self.errors


# ----------------------------------------------------------------------------- what the simulator publishes


def expected_robot_io(doc: dict[str, Any]) -> dict[str, set[str]]:
    """The plane-1 interface images/sim/sim_app/ros_io.py serves for this robot.yaml (keep the two in step)."""
    ns, sensors = doc["namespace"], doc.get("sensors") or {}
    services = {f"/{ns}/estop", f"/{ns}/estop_reset"}
    if doc["base"]["type"] == "arm":
        provides = {"/clock", f"/{ns}/joint_states"}
        for cam in sensors.get("cameras") or []:
            provides |= {f"/{ns}/camera/{cam['name']}/image_raw/compressed", f"/{ns}/camera/{cam['name']}/camera_info"}
        return {"provides": provides, "consumes": {f"/{ns}/joint_trajectory"}, "services": services}
    provides = {"/clock", "/odom", "/tf", f"/{ns}/joint_states", f"/{ns}/imu"}
    if sensors.get("lidar"):
        provides.add(sensors["lidar"].get("topic", "/scan"))
    if sensors.get("lidar3d"):
        provides.add(sensors["lidar3d"].get("topic", "/points"))
    for cam in sensors.get("cameras") or []:
        provides |= {f"/{ns}/camera/{cam['name']}/image_raw/compressed", f"/{ns}/camera/{cam['name']}/camera_info"}
        if cam.get("depth"):
            provides.add(f"/{ns}/camera/{cam['name']}/depth/image_raw/compressed")
    return {"provides": provides, "consumes": {"/cmd_vel"}, "services": services}


# ----------------------------------------------------------------------------- map helpers


@dataclass
class Map:
    width: int
    height: int
    resolution: float
    origin: tuple[float, float]
    pixels: bytes
    free_thresh: float
    negate: bool

    def cell(self, x: float, y: float) -> tuple[int, int] | None:
        col = int((x - self.origin[0]) / self.resolution)
        row = self.height - 1 - int((y - self.origin[1]) / self.resolution)
        return (col, row) if 0 <= col < self.width and 0 <= row < self.height else None

    def is_free(self, x: float, y: float) -> bool:
        c = self.cell(x, y)
        if c is None:
            return False
        v = self.pixels[c[1] * self.width + c[0]]
        occ = v / 255.0 if self.negate else (255 - v) / 255.0
        return occ < self.free_thresh


def read_pgm(path: Path) -> tuple[int, int, int, bytes]:
    data = path.read_bytes()
    tokens, i = [], 0
    while len(tokens) < 4:                     # magic, width, height, maxval (comments allowed)
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while data[i:i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    if tokens[0] != b"P5":
        raise ValueError(f"{path.name}: only binary PGM (P5) maps are supported, got {tokens[0]!r}")
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    pixels = data[i + 1:i + 1 + w * h]
    if maxval != 255 or len(pixels) != w * h:
        raise ValueError(f"{path.name}: expected 8-bit {w}x{h} pixels")
    return w, h, maxval, pixels


def load_map(scene_dir: Path, map_yaml: str) -> Map:
    meta = load_doc(scene_dir / map_yaml)
    w, h, _maxval, pixels = read_pgm(scene_dir / meta["image"])
    return Map(w, h, float(meta["resolution"]), (float(meta["origin"][0]), float(meta["origin"][1])), pixels,
               float(meta.get("free_thresh", 0.25)), bool(meta.get("negate", 0)))


# ----------------------------------------------------------------------------- per package


def _check_name(rep: Report, where: str, dirname: str, doc: dict) -> None:
    if doc.get("name") != dirname:
        rep.error(where, f"name {doc.get('name')!r} must equal the folder name {dirname!r}")
    if not NAME_RE.match(dirname):
        rep.error(where, f"folder name {dirname!r}: use lower-case letters, digits and underscores")
    if not doc.get("display_name"):
        rep.warn(where, "display_name is empty (the web app shows the folder name)")


def usd_links_and_joints(path: Path) -> tuple[set[str], set[str]] | None:
    """(link prim names, joint names) of a robot USD, or None without usd-core. Links: the Xforms below the default
    prim (the names cameras and the base are mounted on); joints: every UsdPhysics joint's name."""
    try:
        from pxr import Usd, UsdGeom, UsdPhysics
    except ImportError:
        return None
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    links, joints = set(), set()
    for p in Usd.PrimRange(root):
        if p == root:
            continue
        if p.IsA(UsdPhysics.Joint):
            joints.add(p.GetName())
        elif p.IsA(UsdGeom.Xformable) and p.HasAPI(UsdPhysics.RigidBodyAPI):
            links.add(p.GetName())
    return links, joints


def _check_arm_usd(rep: Report, where: str, d: Path, doc: dict) -> None:
    """The training env and the simulator both mount the robot.yaml cameras and the base on links of the package USD
    and drive base.joints (design §5.11): check those names exist in it, so drift fails here, not in a demo."""
    usd = d / str(doc["sim"]["usd"])
    if not usd.is_file():
        return
    found = usd_links_and_joints(usd)
    if found is None:
        return                                    # no usd-core in this interpreter: publish_packages.py has it
    links, joints = found
    if bad := sorted(set(doc["base"]["joints"]) - joints):
        rep.error(f"{where}/robot.yaml", f"base.joints {bad} are not joints of {doc['sim']['usd']} (it has {sorted(joints)})")
    base = doc["sim"].get("base_link_prim")
    if base and base not in links:
        rep.error(f"{where}/robot.yaml", f"sim.base_link_prim {base!r} is not a link of {doc['sim']['usd']}")
    for cam in (doc.get("sensors") or {}).get("cameras") or []:
        if "pose" in cam and cam.get("parent") not in links:
            rep.error(f"{where}/robot.yaml", f"camera {cam.get('name')}: parent {cam.get('parent')!r} is not a link of "
                                            f"{doc['sim']['usd']} (links: {sorted(links)})")


def registry_robot(key: str) -> dict | None:
    """The strands-robots registry entry ``key`` (joint labels, gripper, LeRobot normalisation), or None when the
    library is not installed or has no such robot."""
    import importlib.util
    import json

    spec = importlib.util.find_spec("strands_robots")
    if spec is None or not spec.submodule_search_locations:
        return None
    f = Path(next(iter(spec.submodule_search_locations))) / "registry" / "robots.json"
    if not f.exists():
        return None
    return (json.loads(f.read_text()).get("robots") or {}).get(key)


def registry_limits_deg(key: str) -> dict[str, list[float]] | None:
    """The registry robot's joint limits in degrees (from its model), or None where the library cannot load it."""
    try:
        import math

        from strands_robots.description import Description

        return {k: [round(math.degrees(x), 3) for x in v] for k, v in Description.load(key).limits.items()}
    except Exception:  # noqa: BLE001 - library absent, or a robot it cannot load here
        return None


LEROBOT_NORM_MOTOR = {"range_m100_100": [-100, 100], "range_0_100": [0, 100]}


def check_registry(rep: Report, where: str, doc: dict) -> None:
    """``registry: <key>`` links a robot package to its strands-robots description; the values the package restates
    must equal the registry's, or be listed in ``registry_overrides: {field: reason}``."""
    key = doc.get("registry")
    if not key:
        return
    reg = registry_robot(str(key))
    if reg is None:
        rep.warn(where, f"registry: {key!r} not checked (strands-robots not installed, or no such robot in its registry)")
        return
    overrides = doc.get("registry_overrides") or {}
    base = doc.get("base") or {}

    def differs(field: str, ours: Any, theirs: Any) -> None:
        if ours != theirs and field not in overrides:
            rep.error(where, f"{field}: {ours!r} differs from the registry's {theirs!r} for {key!r}; fix it or "
                             f"explain it under registry_overrides.{field}")

    labels = reg.get("joint_labels") or {}
    if labels and base.get("joints"):
        differs("base.joints", list(base["joints"]), [labels[k] for k in sorted(labels, key=int)])
    gripper = (reg.get("gripper") or {}).get("keys")
    if gripper and base.get("gripper_joint"):
        differs("base.gripper_joint", base["gripper_joint"], gripper[0])
    limits = registry_limits_deg(str(key))
    for joint, m in (base.get("motor_units") or {}).items():
        if limits and joint in limits and m.get("joint_deg") is not None:
            ours = [round(float(x), 3) for x in m["joint_deg"]]
            if ours != limits[joint]:
                differs(f"base.motor_units.{joint}.joint_deg", ours, limits[joint])
    norm = ((reg.get("hardware") or {}).get("lerobot_norm") or {})
    for joint, m in (base.get("motor_units") or {}).items():
        want = LEROBOT_NORM_MOTOR.get(norm.get(joint, norm.get("*")))
        if want is not None:
            differs(f"base.motor_units.{joint}.motor", list(m.get("motor", [])), want)


def validate_robot(rep: Report, root: Path, name: str) -> Any:
    where = f"robots/{name}"
    try:
        robot = load_robot(name, root)
    except PackageError as e:
        rep.error(where, str(e))
        return None
    doc, d = robot.doc, robot.dir
    _check_name(rep, f"{where}/robot.yaml", name, doc)
    check_registry(rep, f"{where}/robot.yaml", doc)
    mj = doc.get("mujoco")
    if mj is not None:                                  # the MuJoCo engine's arm (design §5.13): jaw pads, grasp point
        if not isinstance(mj, dict) or (mj.get("grasp_point") is not None and not _vec3(mj["grasp_point"])):
            rep.error(f"{where}/robot.yaml mujoco", "a mapping: jaw_pads (a folder in the package), grasp_point (3 values)")
        elif mj.get("jaw_pads"):
            dests = {str(a.get("dest", "")).rstrip("/") for a in declared_assets(d)}
            if str(mj["jaw_pads"]).rstrip("/") not in dests and not (d / str(mj["jaw_pads"])).is_dir():
                rep.error(f"{where}/robot.yaml mujoco.jaw_pads", f"{mj['jaw_pads']!r}: neither an assets.yaml dest nor a folder")
    profiles = set(doc.get("profiles") or [])
    if bad := profiles - PROFILES:
        rep.error(f"{where}/robot.yaml", f"unknown profiles {sorted(bad)}; known: {sorted(PROFILES)}")
    base_profile = BASE_PROFILE[doc["base"]["type"]]
    if base_profile not in profiles or "core" not in profiles:
        rep.error(f"{where}/robot.yaml", f"profiles must include core and {base_profile}")
    sim = doc["sim"]
    pd, rd = float(sim["physics_dt"]), float(sim["render_dt"])
    if pd <= 0 or rd < pd or abs(rd / pd - round(rd / pd)) > 1e-6:
        rep.error(f"{where}/robot.yaml", f"sim.render_dt ({rd}) must be a whole multiple of sim.physics_dt ({pd})")
    if doc["base"]["type"] in ("wheeled", "arm"):
        usd = str(sim["usd"])
        local = not ("://" in usd or usd.startswith(("file:", "/")) or usd.startswith("Isaac/"))
        if local and not (d / usd).exists():
            if is_external(d, usd):
                rep.warn(f"{where}/robot.yaml", f"sim.usd {usd!r} comes from assets.yaml and is not fetched yet "
                                                "(scripts/fetch_assets.py; publishing fetches it)")
            else:
                rep.error(f"{where}/robot.yaml", f"sim.usd {usd!r} is neither in the package nor an Isaac asset path "
                                                "(Isaac/...) nor a URL")
    if doc["base"]["type"] == "wheeled":
        if not doc["base"]["left_joints"] or not doc["base"]["right_joints"]:
            rep.error(f"{where}/robot.yaml", "base.left_joints and base.right_joints must name the wheel joints")
        if doc["base"]["kinematics"] not in ("diff", "skid"):
            rep.error(f"{where}/robot.yaml", "base.kinematics must be diff or skid")
    elif doc["base"]["type"] == "arm":
        b = doc["base"]
        joints = list(b["joints"])
        if b["gripper_joint"] not in joints:
            rep.error(f"{where}/robot.yaml", f"base.gripper_joint {b['gripper_joint']!r} is not in base.joints")
        if len(b["init_joint_positions"]) != len(joints):
            rep.error(f"{where}/robot.yaml", "base.init_joint_positions needs one value (rad) per joint in base.joints")
        for k in ("stiffness", "damping", "max_effort", "max_velocity"):
            if k not in b["drive"]:
                rep.error(f"{where}/robot.yaml", f"base.drive.{k} is missing (SI units: N m/rad, N m s/rad, N m, rad/s)")
        if bad := set(b.get("rest_pose_deg") or {}) - set(joints):
            rep.error(f"{where}/robot.yaml", f"base.rest_pose_deg names unknown joints {sorted(bad)}")
        if bad := set(b.get("motor_units") or {}) - set(joints):
            rep.error(f"{where}/robot.yaml", f"base.motor_units names unknown joints {sorted(bad)}")
        _check_arm_usd(rep, where, d, doc)
    elif ((sim.get("policy") or {}).get("runner")) == "fauna_bundle":
        _check_fauna_robot(rep, where, doc)
    else:
        spec = (sim.get("policy") or {}).get("spec")
        if spec not in LEGGED_SPECS:
            rep.error(f"{where}/robot.yaml", f"sim.policy.spec {spec!r}: Isaac Sim 6.2 ships {sorted(LEGGED_SPECS)}")
        elif spec not in TESTED_LEGGED_SPECS:
            rep.warn(f"{where}/robot.yaml", f"sim.policy.spec {spec!r} ships with Isaac Sim but has not been run in "
                                           "robots-sim yet (spot has)")
    fp = doc.get("footprint") or {}
    if fp.get("polygon"):
        far = max(math.hypot(x, y) for x, y in fp["polygon"])
        if float(fp["radius"]) + 1e-6 < far:
            rep.warn(f"{where}/robot.yaml", f"footprint.radius {fp['radius']} is smaller than the polygon (farthest "
                                           f"corner {far:.3f} m); it should be the circumscribed radius")
    sensors = doc.get("sensors") or {}
    arm = doc["base"]["type"] == "arm"
    for cam in sensors.get("cameras") or []:
        if not re.match(r"^[a-z][a-z0-9_]*$", str(cam.get("name", ""))):
            rep.error(f"{where}/robot.yaml", f"camera name {cam.get('name')!r}: lower-case letters, digits, underscores")
        # two ways to place a camera: mount [x y z roll pitch yaw] in base_link (+X forward) with a horizontal FOV,
        # or pose {xyz, quat_wxyz, convention} in any link with pinhole intrinsics (focal length + aperture)
        need = ["frame", "rate_hz", "width", "height"]
        need += ["pose", "focal_length", "horizontal_aperture"] if "pose" in cam else ["hfov_deg", "mount"]
        for k in need:
            if k not in cam:
                rep.error(f"{where}/robot.yaml", f"camera {cam.get('name')}: missing {k}")
        if "pose" in cam and (cam["pose"].get("convention", "ros") not in ("ros", "usd") or len(cam["pose"].get("quat_wxyz") or []) != 4):
            rep.error(f"{where}/robot.yaml", f"camera {cam.get('name')}: pose needs xyz, quat_wxyz (4 values) and "
                                            "convention ros | usd")
    if lidar := sensors.get("lidar"):
        for k in ("frame", "topic", "rate_hz", "beams", "range_min", "range_max", "mount"):
            if k not in lidar:
                rep.error(f"{where}/robot.yaml", f"sensors.lidar: missing {k}")
    elif "sensors" in profiles and not arm:
        rep.warn(f"{where}/robot.yaml", "no lidar: Nav2's AMCL and costmaps need /scan")
    # contract vs what the simulator will publish
    exp = expected_robot_io(doc)
    io = robot.contract.get("robot_io") or {}
    for key in ("provides", "consumes", "services"):
        declared = {x["name"] for x in io.get(key) or []}
        if missing := sorted(declared - exp[key]):
            rep.error(f"{where}/contract.yaml", f"robot_io.{key} lists {missing}, which the simulator does not "
                                               "serve for this robot.yaml (the runtime audit would fail every run)")
        if extra := sorted(exp[key] - declared):
            rep.warn(f"{where}/contract.yaml", f"robot_io.{key} omits {extra} (served, but not part of the contract)")
    allow = set((robot.contract.get("controller") or {}).get("allow_topics") or [])
    sensor_topics = {t for t in exp["provides"] if t not in ("/tf", "/clock", f"/{doc['namespace']}/joint_states")}
    if missing := sorted(sensor_topics - allow):
        rep.warn(f"{where}/contract.yaml", f"controller.allow_topics omits robot topics {missing}")
    if not (robot.contract.get("controller") or {}).get("deny_patterns"):
        rep.error(f"{where}/contract.yaml", "controller.deny_patterns is empty: copy the reference list (ground truth "
                                           "and simulator-control names must never be visible to a controller)")
    _validate_dataset(rep, where, doc, io)
    nav = d / "nav2_overrides.yaml"
    if arm:
        pass                                   # an arm has no Nav2
    elif not nav.exists():
        rep.warn(where, "no nav2_overrides.yaml: Nav2 runs with the base parameters (footprint, speeds not tuned)")
    elif fp.get("polygon"):
        text = nav.read_text()
        if "footprint" not in text:
            rep.warn(f"{where}/nav2_overrides.yaml", "no costmap footprint: Nav2 plans with the base footprint")
    return robot


def _validate_dataset(rep: Report, where: str, doc: dict, io: dict) -> None:
    """robot.yaml ``dataset`` (LeRobot export): well-formed, and every stream it reads is a contract topic (the bag
    records contract topics only)."""
    try:
        spec = dataset_spec(doc)
    except PackageError as e:
        rep.error(f"{where}/robot.yaml", str(e))
        return
    if spec is None:
        return
    provided = {x["name"] for x in io.get("provides") or []}
    consumed = {x["name"] for x in io.get("consumes") or []}
    for key, pool, kind in (("state", provided, "provides"), ("action", consumed, "consumes")):
        if spec[key]["topic"] not in pool:
            rep.error(f"{where}/robot.yaml", f"dataset.{key}.topic {spec[key]['topic']} is not in contract "
                                            f"robot_io.{kind} (the episode bag records contract topics only)")
    for c in spec["cameras"]:
        if c["topic"] not in provided:
            rep.error(f"{where}/robot.yaml", f"dataset camera {c['name']}: {c['topic']} is not in contract robot_io.provides")
        if c["rate_hz"] < spec["fps"] - 1e-6:
            rep.warn(f"{where}/robot.yaml", f"dataset.fps {spec['fps']} exceeds camera {c['name']}'s {c['rate_hz']:g} Hz: "
                                           "frames repeat")


def validate_scene(rep: Report, root: Path, name: str) -> Any:
    where = f"scenes/{name}"
    try:
        scene = load_scene(name, root)
    except PackageError as e:
        rep.error(where, str(e))
        return None
    doc, d = scene.doc, scene.dir
    _check_name(rep, f"{where}/scene.yaml", name, doc)
    stage = d / doc["stage"]
    if not stage.exists():
        rep.error(f"{where}/scene.yaml", f"stage {doc['stage']!r} not found in the package")
    elif stage.suffix == ".usda":
        head = stage.read_text(errors="replace")[:4000]
        if 'defaultPrim = "World"' not in head:
            rep.error(f"{where}/{stage.name}", 'defaultPrim must be "World" (the robot is added at /World/Robot)')
        if not re.search(r'upAxis\s*=\s*"Z"', head):
            rep.error(f"{where}/{stage.name}", 'upAxis must be "Z"')
        if not re.search(r"metersPerUnit\s*=\s*1(\.0+)?\b", head):
            rep.error(f"{where}/{stage.name}", "metersPerUnit must be 1 (metres)")
        for ref in re.findall(r"@\./?([^@]+)@", stage.read_text(errors="replace")):
            if not (d / ref).exists():
                if is_external(d, ref):
                    rep.warn(f"{where}/{stage.name}", f"references {ref}, which comes from assets.yaml and is not "
                                                      "fetched yet (scripts/fetch_assets.py; publishing fetches it)")
                else:
                    rep.error(f"{where}/{stage.name}", f"references {ref}, which is not in the package")
    else:
        rep.warn(f"{where}/scene.yaml", f"{stage.name} is binary USD: defaultPrim /World, Z-up and metres can't be "
                                       "checked here")
    _check_director_camera(rep, where, doc.get("director_camera"))
    if scene.is_manipulation:
        _validate_manipulation_scene(rep, where, doc)
        _validate_mujoco_scene(rep, where, scene.dir, doc)
        return scene
    if not doc.get("map_frame_equals_world", False):
        rep.error(f"{where}/scene.yaml", "map_frame_equals_world must be true (map coordinates = world coordinates)")
    m = None
    try:
        m = load_map(d, doc["map"])
    except Exception as e:  # noqa: BLE001 - any map problem is a package error
        rep.error(f"{where}/{doc['map']}", f"map unreadable: {e}")
    if not doc["spawns"]:
        rep.error(f"{where}/scene.yaml", "spawns is empty")
    for kind in ("spawns", "locations"):
        for lname, p in (doc.get(kind) or {}).items():
            w = f"{where}/scene.yaml {kind}.{lname}"
            if not all(k in p for k in ("x", "y", "yaw")):
                rep.error(w, "needs x, y and yaw (radians)")
                continue
            if m is not None and not m.is_free(p["x"], p["y"]):
                rep.error(w, f"({p['x']}, {p['y']}) is outside the map or not on a free cell")
            for ob in doc["obstacles"]:
                if point_box_distance(p["x"], p["y"], *ob["center"], *ob["size"]) == 0.0:
                    rep.error(w, f"inside obstacle {ob['name']}")
    for ob in doc["obstacles"]:
        if not all(k in ob for k in ("name", "center", "size")):
            rep.error(f"{where}/scene.yaml obstacles", f"{ob}: needs name, center [x, y] and size [sx, sy]")
    if not doc["obstacles"]:
        rep.warn(f"{where}/scene.yaml", "obstacles is empty: collisions are detected only against these boxes, so no "
                                        "collision will ever be scored in this scene")
    return scene


def _vec3(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)


def _check_director_camera(rep: Report, where: str, cam) -> None:
    """``director_camera`` (optional, design §1.1 F20): the simulator-side overhead view recorded for demo footage."""
    if cam is None:
        return
    w = f"{where}/scene.yaml director_camera"
    if not isinstance(cam, dict):
        rep.error(w, "must be a mapping (mode, offset | xyz + look_at, width, height, focal_length)")
        return
    mode = cam.get("mode", "follow")
    if mode == "follow":
        if "offset" in cam and not _vec3(cam["offset"]):
            rep.error(w, "offset must be [dx, dy, dz] in metres from the robot's base")
    elif mode == "fixed":
        if not (_vec3(cam.get("xyz")) and _vec3(cam.get("look_at"))):
            rep.error(w, "mode fixed needs xyz and look_at, each [x, y, z] in metres")
    else:
        rep.error(w, f"mode {mode!r}: use follow or fixed")
    for k, lo, hi in (("width", 64, 1920), ("height", 64, 1080)):
        v = cam.get(k)
        if v is not None and not (isinstance(v, int) and lo <= v <= hi and v % 2 == 0):
            rep.error(w, f"{k} must be an even integer in [{lo}, {hi}] (H.264 needs even sizes)")
    f = cam.get("focal_length")
    if f is not None and not (isinstance(f, (int, float)) and 5 <= f <= 200):
        rep.error(w, "focal_length is in mm, between 5 and 200")


def _validate_manipulation_scene(rep: Report, where: str, doc: dict) -> None:
    if not doc["spawns"]:
        rep.error(f"{where}/scene.yaml", "spawns is empty (where the arm is mounted)")
    for sname, p in doc["spawns"].items():
        if not all(k in p for k in ("x", "y", "z", "yaw")):
            rep.error(f"{where}/scene.yaml spawns.{sname}", "an arm mount needs x, y, z and yaw (radians)")
    names = set()
    for o in doc["objects"]:
        w = f"{where}/scene.yaml objects.{o.get('name')}"
        for k in ("name", "prim", "pose", "mass"):
            if k not in o:
                rep.error(w, f"missing {k}")
        if not str(o.get("prim", "")).startswith("/World/"):
            rep.error(w, f"prim {o.get('prim')!r} must be an absolute path under /World")
        pose = o.get("pose") or {}
        if len(pose.get("xyz") or []) != 3 or len(pose.get("quat_wxyz", [1, 0, 0, 0])) != 4:
            rep.error(w, "pose needs xyz (3 values) and optionally quat_wxyz (4 values)")
        if o.get("role", "item") not in ("item", "container", "fixture"):
            rep.error(w, f"role {o.get('role')!r}: item | container | fixture")
        if o.get("name") in names:
            rep.error(w, "duplicate object name")
        names.add(o.get("name"))
    if not doc["objects"]:
        rep.warn(f"{where}/scene.yaml", "objects is empty: nothing to track or score")


def _validate_mujoco_scene(rep: Report, where: str, d: Path, doc: dict) -> None:
    """``mujoco`` (optional, design §5.13): the scene for the MuJoCo engine, statics and one MJCF body per object."""
    mj = doc.get("mujoco")
    if mj is None:
        return
    w = f"{where}/scene.yaml mujoco"
    if not isinstance(mj, dict):
        rep.error(w, "must be a mapping (floor, statics, objects)")
        return
    for st in mj.get("statics") or []:
        if not (isinstance(st, dict) and st.get("name") and _vec3(st.get("xyz")) and _vec3(st.get("half_size"))):
            rep.error(f"{w}.statics", f"{st!r}: a static needs name, xyz and half_size (3 values each)")
        elif st.get("shape", "box") not in ("box", "cylinder", "sphere", "capsule"):
            rep.error(f"{w}.statics.{st['name']}", f"shape {st.get('shape')!r}: box | cylinder | sphere | capsule")
    scene_objects = {o.get("name") for o in doc.get("objects") or []}
    for name, path in (mj.get("objects") or {}).items():
        if name not in scene_objects:
            rep.error(f"{w}.objects.{name}", "not one of the scene's tracked objects")
        if not (d / str(path)).is_file():
            rep.error(f"{w}.objects.{name}", f"{path!r} is not a file in the package")
    if missing := sorted(scene_objects - set(mj.get("objects") or {})):
        rep.warn(w, f"objects without a MuJoCo body (they are left out of a MuJoCo run): {missing}")


def validate_task(rep: Report, root: Path, name: str) -> Any:
    where = f"tasks/{name}"
    try:
        task = load_task(name, root)
    except PackageError as e:
        rep.error(where, str(e))
        return None
    doc = task.doc
    _check_name(rep, f"{where}/task.yaml", name, doc)
    if bad := set(doc["compatible_profiles"]) - PROFILES:
        rep.error(f"{where}/task.yaml", f"unknown compatible_profiles {sorted(bad)}")
    if doc.get("kind") == "manipulation":
        if bad := set(doc["success"]) - MANIPULATION_SUCCESS_KEYS:
            rep.error(f"{where}/task.yaml", f"unknown success keys {sorted(bad)}; known: {sorted(MANIPULATION_SUCCESS_KEYS)}")
        goal = doc["success"].get("goal", "place")
        if goal not in ("place", "lift"):
            rep.error(f"{where}/task.yaml", f"success.goal {goal!r}: place | lift")
        for k in ("items",) + (("container",) if goal == "place" else ()):
            if not doc["success"].get(k):
                rep.error(f"{where}/task.yaml", f"success.{k} is required (object names of the scene)")
        if "manipulator" not in doc["compatible_profiles"]:
            rep.warn(f"{where}/task.yaml", "a manipulation task is normally compatible with the manipulator profile")
        ajp = doc["instances"].get("arm_joint_positions")
        if ajp is not None and not (isinstance(ajp, dict) and all(
                isinstance(v, (int, float)) and abs(v) <= 2 * math.pi for v in ajp.values())):
            rep.error(f"{where}/task.yaml", "instances.arm_joint_positions must map joint names to radians (|q| <= 2 pi)")
        for p in randomisation_problems(doc):
            rep.error(f"{where}/task.yaml", p)
        return task
    if doc.get("randomisation") is not None:
        rep.error(f"{where}/task.yaml", "randomisation applies to manipulation tasks only")
    if bad := set(doc["success"]) - SUCCESS_KEYS:
        rep.error(f"{where}/task.yaml", f"unknown success keys {sorted(bad)}; known: {sorted(SUCCESS_KEYS)}")
    spec = doc["instances"]
    if not doc.get("interactive") and "{waypoints}" not in doc["instruction"] and spec.get("waypoints_per_instance"):
        rep.warn(f"{where}/task.yaml", "instruction has no {waypoints} placeholder: controllers won't be told where to go")
    if doc.get("requires_llm") and not doc.get("interactive"):
        rep.warn(f"{where}/task.yaml", "requires_llm without interactive: fine, but only LLM stacks can run it")
    return task


def validate_controller(rep: Report, root: Path, name: str, controllers_src: Path | None) -> Any:
    where = f"controllers/{name}"
    try:
        ctl = load_controller(name, root)
    except PackageError as e:
        rep.error(where, str(e))
        return None
    doc = ctl.doc
    _check_name(rep, f"{where}/controller.yaml", name, doc)
    entry = str(doc["entrypoint"])
    if not entry.startswith(CONTROLLER_PKG):
        rep.error(f"{where}/controller.yaml", f"entrypoint {entry!r} must be {CONTROLLER_PKG}<module> (the package the "
                                              "contract audit covers)")
    elif controllers_src is not None:
        mod = controllers_src / f"{entry[len(CONTROLLER_PKG):]}.py"
        if not mod.exists():
            rep.error(f"{where}/controller.yaml", f"entrypoint module {mod} does not exist")
        else:
            audit = static_audit(mod.parent)
            for f in audit["findings"]:
                if f["file"] == mod.name:
                    rep.error(f"images/control/robots_sim_control/controllers/{mod.name}:{f['line']}",
                              f"static audit: {f['why']} ({f['match']!r})")
            if "def main" not in mod.read_text():
                rep.error(f"images/control/robots_sim_control/controllers/{mod.name}", "no main(): the module must run "
                                                                                     "as `python -m <entrypoint>`")
    if bad := set(doc.get("compatible_profiles") or []) - PROFILES:
        rep.error(f"{where}/controller.yaml", f"unknown compatible_profiles {sorted(bad)}")
    if not doc.get("compatible_profiles"):
        rep.error(f"{where}/controller.yaml", "compatible_profiles is empty: no robot will offer this control stack")
    if doc.get("uses_llm") and not doc.get("model_id_default"):
        rep.warn(f"{where}/controller.yaml", "uses_llm without model_id_default")
    for problem in host_problems(doc):
        rep.error(f"{where}/controller.yaml", f"host: {problem}")
    return ctl


# ----------------------------------------------------------------------------- cross-package


def scene_task_status(scene, task) -> str:
    spec = task.doc["instances"]
    if scene.is_manipulation != (task.doc.get("kind") == "manipulation"):
        return "incompatible (manipulation and navigation do not mix)"
    if scene.is_manipulation:
        objs = {o["name"] for o in scene.objects}
        need = set(task.doc["success"].get("items") or []) | {task.doc["success"].get("container")} | set(spec.get("objects") or [])
        if missing := sorted(n for n in need - objs if n):
            return f"objects {missing} are not in the scene"
        if spec.get("spawn") and spec["spawn"] not in scene.doc["spawns"]:
            return f"spawn {spec['spawn']!r} is not a spawn of the scene"
        return "ok"
    spawn = spec.get("spawn")
    names = set(scene.doc["locations"]) | set(scene.doc["spawns"])
    if spawn and spawn not in names:
        return f"spawn {spawn!r} is not a spawn or location of the scene"
    if spec.get("return_to") and spec["return_to"] not in scene.doc["locations"]:
        return f"return_to {spec['return_to']!r} is not a location of the scene"
    want = int(spec.get("waypoints_per_instance", 0) or 0)
    have = [c for c in spec.get("candidates") or [] if c in scene.doc["locations"]]
    if want and not have:
        return "none of the task's candidate locations exists in the scene"
    if want and len(have) < want:
        return f"ok (only {len(have)} of the {want} waypoints per episode exist; episodes get fewer)"
    return "ok"


FIRMWARE_POLICY_TYPES = ("isaaclab_locomotion", "fauna_bundle")


def _check_fauna_robot(rep: Report, where: str, doc: dict) -> None:
    """A legged robot whose firmware runs Fauna deploy bundles (``sim.policy.runner: fauna_bundle``, design §5.15): the
    robot generation the bundles name, a physics step the 50 Hz policy step is a whole number of, and the policy type
    its models must have."""
    f = f"{where}/robot.yaml"
    pol = (doc.get("sim") or {}).get("policy") or {}
    if "fauna_bundle" not in firmware_policy_types(doc):
        rep.error(f, "sim.policy.models.policy_types must list fauna_bundle")
    if not (pol.get("fauna") or {}).get("robot_generation"):
        rep.error(f, "sim.policy.fauna.robot_generation is missing (the bundles' settings.json robot_generation)")
    from .fauna_runtime import CONTROL_DT_S

    dt = float((doc.get("sim") or {}).get("physics_dt") or 0)
    ratio = CONTROL_DT_S / dt if dt > 0 else 0.0
    if not ratio or abs(ratio - round(ratio)) > 1e-6:
        rep.error(f, f"sim.physics_dt {dt}: the {CONTROL_DT_S} s policy step must be a whole number of physics steps")


def _validate_fauna_model(rep: Report, root: Path, model: Any, f: str) -> Any:
    """A Fauna deploy bundle as a model (``weights: .``: policy.onnx, settings.json, metadata.json beside model.yaml).
    The runtime's own loader decides (contract, hashes, operator domains, external data); then every robot named must
    run bundles of its generation at a physics step that divides the policy step."""
    from .fauna_runtime import BundleError, load_bundle

    doc = model.doc
    gens = set()
    for rname in doc.get("robots") or []:
        try:
            robot = load_robot(rname, root)
        except PackageError:
            rep.error(f, f"robots names {rname!r}, which is not a robot package")
            continue
        if doc["policy_type"] not in firmware_policy_types(robot.doc):
            rep.error(f, f"robot {rname} does not list {doc['policy_type']} under sim.policy.models.policy_types")
        gens.add((((robot.doc.get("sim") or {}).get("policy") or {}).get("fauna") or {}).get("robot_generation"))
    try:
        load_bundle(model.dir, robot_generation=next(iter(gens)) if len(gens) == 1 and None not in gens else "sprout")
    except BundleError as e:
        for p in e.problems:
            rep.error(f, f"fauna bundle: {p}")
    return model


def _validate_firmware_model(rep: Report, root: Path, model: Any, f: str) -> Any:
    """A locomotion policy bundle (``weights: .``: policy.pt, env.yaml, IO_descriptors.yaml, BUNDLE.json beside
    model.yaml) a robot's simulated firmware runs (design §5.11). The checks are those that, when wrong, make the
    policy load and then behave badly (Isaac Sim's runner reports a missing joint or term, not a wrong timestep):
    the files are there and are the ones the bundle recorded, the training physics step is the robot's, the descriptor
    declares one action per policy output, and every robot named runs this policy type."""
    import hashlib

    from .policy_bundle import RUN_FILES, load_env

    doc, d = model.doc, model.dir
    for need in RUN_FILES:
        if not (d / need).is_file():
            rep.error(f, f"policy bundle: {need} is missing next to model.yaml")
            return model
    meta = {}
    if (d / "BUNDLE.json").is_file():
        import json

        meta = json.loads((d / "BUNDLE.json").read_text())
        for name, want in (meta.get("files") or {}).items():
            if (d / name).is_file() and hashlib.sha256((d / name).read_bytes()).hexdigest() != want:
                rep.error(f, f"policy bundle: {name} does not match the SHA-256 in BUNDLE.json (files of different runs?)")
    pinned = ((doc.get("bundle") or {}).get("sha256") or {}).get("policy.pt")
    if pinned and hashlib.sha256((d / "policy.pt").read_bytes()).hexdigest() != pinned:
        rep.error(f, "policy bundle: policy.pt does not match bundle.sha256 in model.yaml")
    try:
        env = load_env(d / "env.yaml")
        dt, decimation = float(env["sim"]["dt"]), int(env["decimation"])
    except Exception as e:  # noqa: BLE001
        rep.error(f, f"policy bundle: env.yaml has no sim.dt / decimation ({e!r})")
        return model
    import yaml

    io = yaml.safe_load((d / "IO_descriptors.yaml").read_text()) or {}
    if not (io.get("actions") and (io.get("observations") or {}).get("policy")):
        rep.error(f, "policy bundle: IO_descriptors.yaml declares no policy observations or actions")
    for rname in doc.get("robots") or []:
        try:
            robot = load_robot(rname, root)
        except PackageError:
            rep.error(f, f"robots names {rname!r}, which is not a robot package")
            continue
        if doc["policy_type"] not in firmware_policy_types(robot.doc):
            rep.error(f, f"robot {rname} does not list {doc['policy_type']} under sim.policy.models.policy_types")
        want = float((robot.doc.get("sim") or {}).get("physics_dt") or 0)
        if abs(want - dt) > 1e-9:
            rep.error(f, f"trained with physics dt {dt} (decimation {decimation}), robot {rname} simulates at {want}: "
                         "the policy would run at the wrong rate")
    return model


def _validate_server_model(rep: Report, model, f: str) -> Any:
    """A model behind a policy server (design §5.9): no checkpoint in the package, a server to reach and the keys of
    its observation and action."""
    doc = model.doc
    srv = doc["server"]
    if not isinstance(srv, dict) or not (srv.get("url") or srv.get("url_env") or srv.get("image")):
        rep.error(f, "server needs url (ws:// or wss://), url_env (the run parameter that holds the URL) or image "
                     "(a policy-server image the fleet runs for the run)")
    elif srv.get("url") and not str(srv["url"]).startswith(("ws://", "wss://")):
        rep.error(f, f"server.url {srv['url']!r}: ws:// or wss:// expected")
    elif srv.get("url_env") and not re.fullmatch(r"POLICY_SERVER_URL(_[A-Z0-9]+)?", str(srv["url_env"])):
        rep.error(f, "server.url_env must be POLICY_SERVER_URL or POLICY_SERVER_URL_<NAME> (a run parameter)")
    if doc.get("policy_type") != "openpi_server":
        rep.error(f, "a model with a server has policy_type openpi_server")
    iface = doc.get("interface") or {}
    for k in ("state", "action"):
        if (iface.get(k) or {}).get("units", "motor") not in ("motor", "rad"):
            rep.error(f, f"interface.{k}.units must be motor or rad")
    return model


def validate_model(rep: Report, root: Path, name: str) -> Any:
    where = f"models/{name}"
    try:
        model = load_model(name, root)
    except PackageError as e:
        rep.error(where, str(e))
        return None
    doc, f = model.doc, f"{where}/model.yaml"
    _check_name(rep, f, name, doc)
    if doc.get("weights") == "." and doc.get("policy_type") == "fauna_bundle":
        return _validate_fauna_model(rep, root, model, f)
    if doc.get("weights") == "." and doc.get("policy_type") in FIRMWARE_POLICY_TYPES:
        return _validate_firmware_model(rep, root, model, f)
    iface = doc.get("interface") or {}
    cams = iface.get("cameras") or {}
    if not cams:
        rep.error(f, "interface.cameras must map the robot's cameras to the model's image inputs")
    for rname in doc.get("robots") or []:
        try:
            robot = load_robot(rname, root)
        except PackageError:
            rep.error(f, f"robots names {rname!r}, which is not a robot package")
            continue
        have = {c["name"] for c in (robot.doc.get("sensors") or {}).get("cameras") or []}
        if missing := sorted(set(cams) - have):
            rep.error(f, f"interface.cameras uses {missing}, which robot {rname} does not have (it has {sorted(have)})")
        joints = list((robot.doc.get("base") or {}).get("joints") or [])
        for k in ("state", "action"):
            dim = (iface.get(k) or {}).get("dim")
            if joints and dim not in (None, len(joints)):
                rep.error(f, f"interface.{k}.dim {dim} != robot {rname}'s {len(joints)} joints")
            if (iface.get(k) or {}).get("units") == "motor" and set(joints) - set((robot.doc["base"].get("motor_units") or {})):
                rep.error(f, f"interface.{k}.units motor: robot {rname} has no motor_units for every joint")
    try:
        declared = declared_assets(model.dir)
    except PackageError:
        declared = []
    if doc.get("server") is not None:
        return _validate_server_model(rep, model, f)
    cfg_path = model.weights_dir / "config.json"
    if not cfg_path.exists():
        if declared:
            rep.warn(f, "checkpoint not fetched yet (scripts/fetch_assets.py; publishing fetches it)")
        else:
            rep.error(f, f"no checkpoint: {model.weights_dir.relative_to(model.dir)}/config.json is missing and "
                         "assets.yaml declares nothing to fetch")
        return model
    import json

    cfg = json.loads(cfg_path.read_text())
    if cfg.get("type") != doc.get("policy_type"):
        rep.error(f, f"policy_type {doc.get('policy_type')!r} but the checkpoint is a {cfg.get('type')!r} policy")
    feats = cfg.get("input_features") or {}
    for cam, key in cams.items():
        if key not in feats:
            rep.error(f, f"interface.cameras.{cam} -> {key}, which is not an input of the checkpoint ({sorted(feats)})")
    sdim = ((feats.get("observation.state") or {}).get("shape") or [None])[0]
    if sdim is not None and (iface.get("state") or {}).get("dim") not in (None, sdim):
        rep.error(f, f"interface.state.dim != the checkpoint's observation.state {sdim}")
    return model


def validate_all(root: Path, controllers_src: Path | None = None) -> Report:
    rep = Report()
    loaded: dict[str, dict[str, Any]] = {k: {} for k in KINDS}
    for kind in KINDS:
        base = root / kind
        if not base.is_dir():
            rep.warn(kind, "no packages of this kind")
            continue
        for d in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
            if not (d / MANIFEST[kind]).exists():
                rep.error(f"{kind}/{d.name}", f"missing {MANIFEST[kind]}")
                continue
            try:
                declared_assets(d)
            except PackageError as e:
                rep.error(f"{kind}/{d.name}/assets.yaml", str(e).split(": ", 1)[-1])
            fn = {"robots": validate_robot, "scenes": validate_scene, "tasks": validate_task,
                  "models": validate_model}.get(kind)
            obj = fn(rep, root, d.name) if fn else validate_controller(rep, root, d.name, controllers_src)
            if obj is not None:
                loaded[kind][d.name] = obj
    for sname, scene in loaded["scenes"].items():
        for tname, task in loaded["tasks"].items():
            rep.scene_task[(sname, tname)] = scene_task_status(scene, task)
    for cname, ctl in loaded["controllers"].items():        # stacks that run models: types and a default that fits
        spec = ctl.doc.get("models")
        if spec is None:
            continue
        where = f"controllers/{cname}/controller.yaml"
        if not spec.get("policy_types"):
            rep.error(where, "models.policy_types must list the policy types the stack runs")
        default = spec.get("default")
        if not default and not spec.get("optional"):
            rep.error(where, "models.default must name the model a run uses when it names none (or optional: true)")
        elif not default:
            pass
        elif default not in loaded["models"]:
            rep.error(where, f"models.default {default!r} is not a model package")
        elif not model_fits(ctl.doc, loaded["models"][default].doc):
            rep.error(where, f"models.default {default!r} is a {loaded['models'][default].policy_type} policy, "
                             f"not one of {spec.get('policy_types')}")
        if not spec.get("optional") and not any(model_fits(ctl.doc, m.doc) for m in loaded["models"].values()):
            rep.warn(where, "no model package fits this stack")
    for mname, model in loaded["models"].items():
        if model.policy_type in FIRMWARE_POLICY_TYPES:
            if not any(r.doc.get("name") in (model.doc.get("robots") or []) for r in loaded["robots"].values()):
                rep.error(f"models/{mname}", "no robot package named in robots")
        elif not any(model_fits(c.doc, model.doc) for c in loaded["controllers"].values()):
            rep.warn(f"models/{mname}", f"no control stack runs {model.policy_type} policies")
    for rname, robot in loaded["robots"].items():
        rep.robot_stacks[rname] = sorted(n for n, c in loaded["controllers"].items() if controller_fits(robot.doc, c.doc))
        if not rep.robot_stacks[rname]:
            rep.warn(f"robots/{rname}", "no control stack is compatible with this robot's profiles")
        if robot.is_arm:
            for tname, task in loaded["tasks"].items():     # a task's arm start pose names this arm's joints
                if task.doc.get("kind") == "manipulation" and task.doc["instances"].get("arm_joint_positions"):
                    try:
                        arm_start_pose(robot.doc, task.doc)
                    except PackageError as e:
                        rep.error(f"tasks/{tname}/task.yaml", str(e))
            continue
        outline = footprint_points(robot.doc["footprint"])
        for sname, scene in loaded["scenes"].items():
            if scene.is_manipulation:
                continue
            tight = []
            for lname, p in scene.doc["locations"].items():
                c, _ob = clearance(p["x"], p["y"], p["yaw"], outline, scene.doc["obstacles"])
                if c < 0.05:
                    tight.append(lname)
            if tight:
                rep.warn(f"scenes/{sname}", f"robot {rname}'s footprint touches an obstacle at {tight}: those goals "
                                            "can't be reached by this robot")
    return rep


def format_report(rep: Report) -> str:
    lines = [str(f) for f in sorted(rep.findings, key=lambda f: (f.level != "ERROR", f.where))]
    if rep.robot_stacks:
        lines += ["", "robot -> control stacks offered:"]
        lines += [f"  {r:<16} {', '.join(s) or '(none)'}" for r, s in sorted(rep.robot_stacks.items())]
    if rep.scene_task:
        lines += ["", "scene x task (can the task generate episodes in the scene?):"]
        lines += [f"  {s:<20} {t:<16} {v}" for (s, t), v in sorted(rep.scene_task.items())]
    n_err, n_warn = len(rep.errors), len(rep.findings) - len(rep.errors)
    lines += ["", f"{'OK' if rep.ok else 'FAILED'}: {n_err} error(s), {n_warn} warning(s)"]
    return "\n".join(lines)
