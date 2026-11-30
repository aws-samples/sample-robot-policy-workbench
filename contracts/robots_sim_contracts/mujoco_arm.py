"""An arm for grasping in the MuJoCo engine (design §5.13): the strands-robots registry's MJCF of the robot (for the
SO-101, TheRobotStudio's so101_new_calib: the joints, ranges and drives LeIsaac's USD has) with its gripper's mesh
hulls replaced by jaw pads. A convex hull of a printed jaw fills the gap between the jaws, so an object placed there is
pushed out before they close; the pads (MuJoCo Menagerie's robotstudio_so101, Apache-2.0: boxes, tip spheres and three
convex pad meshes, condim 6 with high friction) leave the gap open, and an orange is grasped without assistance.

The robot package names the pads in ``robot.yaml`` (``mujoco.jaw_pads``: the folder of the pad meshes, fetched from a
pinned commit by ``assets.yaml``). Needs mujoco; imported lazily by ``mujoco_world``.
"""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

PAD = {"condim": 6, "friction": [1.0, 5e-3, 5e-4], "solref": [0.01, 1.0], "priority": 1, "group": 3,
       "rgba": [1, 0, 0, 1], "mass": 0.0}
# (type, size, pos, euler): Menagerie so101.xml, in the frames of its gripper body and moving-jaw body, which are the
# registry MJCF's frames for the same printed parts
FIXED_JAW = [
    ("box", [0.0325, 0.015, 0.015], [-0.0025, 0, -0.022], None),
    ("box", [0.01, 0.015, 0.005], [-0.024, 0, -0.04], None),
    ("sphere", [0.00075], [-0.0081, 0, -0.101], None),
    ("sphere", [0.00075], [-0.0081, 0.0035, -0.0975], None),
    ("sphere", [0.00075], [-0.0081, -0.0035, -0.0975], None),
    ("capsule", [0.0011, 0.002], [-0.009, 0, -0.103], [1.57, 0, 0]),
    ("box", [0.001, 0.004, 0.004], [-0.009, 0, -0.0982], None),
    ("box", [0.001, 0.005, 0.006], [-0.0108, 0, -0.0905], None),
    ("box", [0.001, 0.009, 0.008], [-0.0125, 0, -0.0727], None),
    ("box", [0.001, 0.01, 0.008], [-0.0143, 0, -0.053], None),
]
MOVING_JAW = [
    ("box", [0.01, 0.01, 0.015], [0.0, -0.013, 0.019], None),
    ("sphere", [0.00075], [-0.012, -0.078, 0.0192], None),
    ("sphere", [0.00075], [-0.012, -0.0745, 0.0225], None),
    ("sphere", [0.00075], [-0.012, -0.0745, 0.0155], None),
    ("box", [0.001, 0.004, 0.004], [-0.0113, -0.076, 0.01875], None),
    ("box", [0.001, 0.005, 0.006], [-0.0093, -0.067, 0.01875], None),
]
FIXED_JAW_MESHES = [("wrist_roll_follower_so101_gripper_part0_v1", [0, -0.000218, 0.00095], [0, 1, 0, 0])]
MOVING_JAW_MESHES = [("moving_jaw_so101_gripper_part0_v1", [0, 0, 0.0189], [1, 0, 0, 0]),
                     ("moving_jaw_so101_gripper_part1_v1", [0, 0, 0.0189], [1, 0, 0, 0])]
BODIES = {"gripper": "gripper", "moving_jaw": "moving_jaw_so101_v1"}
_BUILT: dict[str, str] = {}


def pads_dir(robot_doc: dict[str, Any], packages: Path | None) -> Path | None:
    """The folder of the robot's jaw pad meshes, or None when the robot names none (the registry's arm is used)."""
    rel = (robot_doc.get("mujoco") or {}).get("jaw_pads")
    if not rel or packages is None:
        return None
    d = Path(packages) / "robots" / robot_doc["name"] / rel
    return d if d.is_dir() else None


def build(src: str, pads: Path, out_dir: Path | None = None) -> str:
    """The registry MJCF ``src`` with jaw pads instead of the gripper's mesh hulls; returns the written file's path
    (cached per source and pad folder)."""
    import mujoco

    key = hashlib.sha256(f"{Path(src).resolve()}:{Path(pads).resolve()}".encode()).hexdigest()[:16]
    if key in _BUILT and Path(_BUILT[key]).exists():
        return _BUILT[key]
    spec = mujoco.MjSpec.from_file(src)
    base = Path(src).parent
    spec.compiler.meshdir = str(base / spec.compiler.meshdir) if spec.compiler.meshdir else str(base)
    types = {"box": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
             "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}
    gripper, jaw = spec.body(BODIES["gripper"]), spec.body(BODIES["moving_jaw"])
    if gripper is None or jaw is None:
        raise ValueError(f"{src}: no {BODIES['gripper']!r} / {BODIES['moving_jaw']!r} body to put jaw pads on")
    for body in (gripper, jaw):
        for g in list(body.geoms):
            if g.contype or g.conaffinity:          # the hulls that fill the jaws' gap
                spec.delete(g)
    for name, _, _ in FIXED_JAW_MESHES + MOVING_JAW_MESHES:
        spec.add_mesh(name=f"pad_{name}", file=str((Path(pads) / f"{name}.stl").resolve()))
    for body, prims, meshes in ((gripper, FIXED_JAW, FIXED_JAW_MESHES), (jaw, MOVING_JAW, MOVING_JAW_MESHES)):
        for i, (t, size, pos, euler) in enumerate(prims):
            g = body.add_geom(**dict(PAD, type=types[t], size=size + [0] * (3 - len(size)), pos=pos,
                                     name=f"{body.name}_pad{i}"))
            if euler:
                g.alt.euler = euler
        for name, pos, quat in meshes:
            body.add_geom(**dict(PAD, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"pad_{name}", pos=pos, quat=quat))
    out = Path(out_dir or tempfile.mkdtemp(prefix="rs-arm-")) / f"{Path(src).stem}_pads_{key}.xml"
    out.write_text(spec.to_xml())
    _BUILT[key] = str(out)
    return str(out)


def arm_model(robot_doc: dict[str, Any], packages: Path | None) -> str:
    """What ``strands_robots.Robot`` loads for this robot in the MuJoCo engine: the pad arm when the package names its
    pads, else the registry name."""
    pads = pads_dir(robot_doc, packages)
    if pads is None:
        return str(robot_doc["registry"])
    from strands_robots.description import Description

    return build(str(Description.load(str(robot_doc["registry"])).model_path), pads)
