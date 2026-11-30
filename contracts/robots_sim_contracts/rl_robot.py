"""A robot package as an Isaac Lab training environment sees it (design §5.11): one source of truth.

The RL image builds its robots from the same packages the simulator runs (``packages/robots/<name>``): the USD, joint
names and order, drive gains, articulation settings, the gripper's effort rule and the cameras. This module turns a
``robot.yaml`` into plain values; ``images/rl/rl_envs/robots_sim_rl_envs/packages.py`` turns those into Isaac Lab
configs, and ``validate_packages.py`` checks them against the USD. No Isaac Lab and no YAML here: the doc is the parsed
``robot.yaml``.

Two ways a package is the source:
  * ``sim.usd`` (an arm such as so101): the training env spawns the package's own USD file with the package's drive,
    articulation and camera settings, exactly as the simulator's ArmAdapter authors them;
  * ``sim.policy`` (a legged robot such as quadruped): the simulator gets the robot from Isaac Sim's asset library
    through the bundled policy spec, so the training env must spawn the same library asset; ``library_asset`` gives
    the path the env's USD must end with, and the job records whether it does.
"""
from __future__ import annotations

from typing import Any


class RobotSpecError(ValueError):
    pass


def quat_xyzw(q_wxyz: list[float] | tuple[float, ...]) -> tuple[float, float, float, float]:
    """robot.yaml writes quaternions w, x, y, z; Isaac Lab 3.0 takes x, y, z, w."""
    w, x, y, z = (float(v) for v in q_wxyz)
    return (x, y, z, w)


def camera_specs(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """The robot's link-mounted cameras as mounted by the simulator: parent link, prim name below it, pose in the parent
    link (position, quaternion x y z w, convention) and pinhole intrinsics. Cameras placed with ``mount`` in base_link
    (mobile robots: a field-of-view camera the RL tasks do not use) are left out."""
    out = []
    for c in (doc.get("sensors") or {}).get("cameras") or []:
        if "pose" not in c:
            continue
        pose = c["pose"]
        if "parent" not in c or "xyz" not in pose or "quat_wxyz" not in pose:
            raise RobotSpecError(f"camera {c.get('name')!r}: needs parent, pose.xyz and pose.quat_wxyz")
        out.append({"name": c["name"], "parent": c["parent"], "prim": f"{c['parent']}/{c['name']}_cam",
                    "pos": tuple(float(v) for v in pose["xyz"]), "rot_xyzw": quat_xyzw(pose["quat_wxyz"]),
                    "convention": pose.get("convention", "ros"),
                    "focal_length": float(c["focal_length"]), "horizontal_aperture": float(c["horizontal_aperture"]),
                    "clipping": tuple(float(v) for v in (c.get("clipping") or (0.01, 50.0))),
                    "width": int(c["width"]), "height": int(c["height"]), "rate_hz": c.get("rate_hz")})
    return out


def arm_spec(doc: dict[str, Any]) -> dict[str, Any]:
    """Everything the training env needs to spawn an arm package the way the simulator's ArmAdapter does."""
    sim, base = doc.get("sim") or {}, doc.get("base") or {}
    if base.get("type") != "arm":
        raise RobotSpecError(f"robot {doc.get('name')}: base type {base.get('type')!r}, not an arm")
    if not sim.get("usd"):
        raise RobotSpecError(f"robot {doc.get('name')}: no sim.usd (the package's USD file)")
    joints = list(base.get("joints") or [])
    d = base.get("drive") or {}
    missing = [k for k in ("stiffness", "damping", "max_effort", "max_velocity") if k not in d]
    if not joints or missing:
        raise RobotSpecError(f"robot {doc.get('name')}: base.joints and base.drive {missing} are needed")
    init = list(base.get("init_joint_positions") or [0.0] * len(joints))
    if len(init) != len(joints):
        raise RobotSpecError(f"robot {doc.get('name')}: {len(init)} init_joint_positions for {len(joints)} joints")
    art = sim.get("articulation") or {}
    return {
        "name": doc.get("name"), "usd": sim["usd"], "base_link": sim.get("base_link_prim"),
        "joints": joints, "gripper_joint": base.get("gripper_joint"),
        "drive": {"stiffness": float(d["stiffness"]), "damping": float(d["damping"]),
                  "effort": float(d["max_effort"]), "velocity": float(d["max_velocity"])},
        "init_joint_pos": dict(zip(joints, (float(v) for v in init))),
        "articulation": {"fix_root_link": bool(art.get("fix_root_link", True)),
                         "self_collisions": bool(art.get("self_collisions", True)),
                         "solver_position_iterations": int(art.get("solver_position_iterations", 4)),
                         "solver_velocity_iterations": int(art.get("solver_velocity_iterations", 4))},
        "physics_dt": float(sim["physics_dt"]) if sim.get("physics_dt") else None,
        "gripper_effort_per_kg": float(base["gripper_effort_per_kg"]) if base.get("gripper_effort_per_kg") else None,
        "cameras": camera_specs(doc),
    }


def gripper_effort(spec: dict[str, Any], object_mass_kg: float | None) -> float:
    """The gripper's effort limit while it handles an object of this mass: the simulator's rule (LeIsaac's:
    ``gripper_effort_per_kg`` x mass, so a light object is not crushed or flung), else the drive's limit."""
    per_kg = spec.get("gripper_effort_per_kg")
    if per_kg and object_mass_kg:
        return round(float(per_kg) * float(object_mass_kg), 6)
    return spec["drive"]["effort"]


def library_asset(assets_doc: dict[str, Any] | None) -> str | None:
    """The Isaac Sim asset-library path of the robot's USD (assets.yaml ``library``), if the package has one."""
    for a in (assets_doc or {}).get("assets") or []:
        if a.get("library", "").endswith((".usd", ".usda", ".usdc")):
            return a["library"]
    return None


# Library assets that Isaac Lab's tasks spawn in place of the one Isaac Sim's bundled policy spec loads: the same
# articulation (joints, masses, drives) with simplified geometry. Each pair is documented here and settled by the
# parity gate (design §5.11) and by the bundled policy running on the full asset in the simulator.
LIBRARY_EQUIVALENTS = {
    "Isaac/Robots/Unitree/H1/h1.usd": ("Robots/Unitree/H1/h1_minimal.usd",),   # Isaac Lab's Isaac-Velocity-Flat-H1
}


def same_library_asset(usd_path: str, library: str | None) -> bool:
    """Does a USD path (an Isaac Lab ``ISAAC_NUCLEUS_DIR`` URL) name this library asset, or a documented equivalent of it
    (``LIBRARY_EQUIVALENTS``)? Compared by the path inside the library (``Isaac/Robots/...``); the library version is the
    image's (Isaac Sim 6.2 on both sides)."""
    if not library:
        return False
    path = usd_path.replace("\\", "/")
    tails = [library.split("Isaac/", 1)[-1], *LIBRARY_EQUIVALENTS.get(library, ())]
    return any(path.endswith("Isaac/" + t) or path.endswith("/" + t) for t in tails)


def equivalent_asset(usd_path: str, library: str | None) -> str | None:
    """The documented equivalent a USD path names (None for the library asset itself or a mismatch)."""
    for t in LIBRARY_EQUIVALENTS.get(library or "", ()):
        if usd_path.replace("\\", "/").endswith("/" + t):
            return t.rsplit("/", 1)[-1]
    return None


def missing_links(spec: dict[str, Any], links: set[str]) -> list[str]:
    """Camera parents and the base link that are not links of the USD (``links``: prim names below the robot)."""
    want = {c["parent"] for c in spec.get("cameras") or []} | ({spec["base_link"]} if spec.get("base_link") else set())
    return sorted(w for w in want if w not in links)
