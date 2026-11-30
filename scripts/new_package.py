#!/usr/bin/env python3
"""Create a new robot, scene, task or control-stack package from the commented templates in templates/.

    scripts/new_package.py robot-wheeled <name> [--display "My AMR"]
    scripts/new_package.py robot-legged  <name> [--display "My quadruped"]
    scripts/new_package.py robot-arm     <name> [--display "My arm"]
    scripts/new_package.py scene         <name> [--display "My hall"]
    scripts/new_package.py scene-manipulation <name> [--display "My table"]
    scripts/new_package.py task          <name> [--display "My task"]
    scripts/new_package.py task-manipulation  <name> [--display "Put the cube in the bin"]
    scripts/new_package.py control-stack <name> [--display "My control stack"]
    scripts/new_package.py control-stack-arm  <name> [--display "My arm controller"]

<name>: lower-case letters, digits and underscores; it becomes the folder name, the package name and (robots) the
ROS namespace. Nothing is overwritten. The script prints the files it created and what to do next; the full guide
is docs/extending.md.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "templates"
PKG = ROOT / "packages"
CONTROLLERS = ROOT / "images" / "control" / "robots_sim_control" / "controllers"

KINDS = {
    "robot-wheeled": {"dir": "robots", "files": [(T / "robot_wheeled" / "robot.yaml", "robot.yaml"),
                                                 (T / "robot_common" / "contract.yaml", "contract.yaml"),
                                                 (T / "robot_common" / "nav2_overrides.yaml", "nav2_overrides.yaml")],
                      "base": "wheeled"},
    "robot-legged": {"dir": "robots", "files": [(T / "robot_legged" / "robot.yaml", "robot.yaml"),
                                                (T / "robot_common" / "contract.yaml", "contract.yaml"),
                                                (T / "robot_common" / "nav2_overrides.yaml", "nav2_overrides.yaml")],
                     "base": "legged"},
    "robot-arm": {"dir": "robots", "files": [(T / "robot_arm" / "robot.yaml", "robot.yaml"),
                                             (T / "robot_arm" / "contract.yaml", "contract.yaml"),
                                             (T / "robot_arm" / "assets.yaml", "assets.yaml")], "base": "arm"},
    "scene": {"dir": "scenes", "files": [(T / "scene" / "generate.py", "generate.py")]},
    "scene-manipulation": {"dir": "scenes", "files": [(T / "scene_manipulation" / "scene.usda", "scene.usda"),
                                                      (T / "scene_manipulation" / "scene.yaml", "scene.yaml")]},
    "task-manipulation": {"dir": "tasks", "files": [(T / "task_manipulation" / "task.yaml", "task.yaml")]},
    "control-stack-arm": {"dir": "controllers", "files": [(T / "controller_arm" / "controller.yaml", "controller.yaml")],
                          "module": T / "controller_arm" / "controller.py"},
    "task": {"dir": "tasks", "files": [(T / "task" / "task.yaml", "task.yaml")]},
    "control-stack": {"dir": "controllers", "files": [(T / "controller" / "controller.yaml", "controller.yaml")],
                      "module": T / "controller" / "controller.py"},
}

NEXT = {
    "robot-wheeled": """next:
  1. put the robot's USD in {pkg}/usd/ (or set sim.usd to an Isaac asset path / URL) and fill in robot.yaml:
     wheel joint names, wheel radius, track width, base_link prim, sensor mounts, footprint
  2. copy the footprint polygon into nav2_overrides.yaml; if you rename sensors, update contract.yaml
  3. python3 scripts/validate_packages.py
  4. try it on a GPU dev box (docs/extending.md#test-on-a-gpu-dev-box), then publish:
     python3 infrastructure/scripts/publish_packages.py --bucket <DataBucketName>""",
    "robot-legged": """next:
  1. pick sim.policy.spec (spot | anymal | go2) and set base_link_prim, spawn_z, physics_dt to that policy's values
  2. set sensor mounts and the footprint; copy the footprint polygon into nav2_overrides.yaml
  3. python3 scripts/validate_packages.py
  4. try it on a GPU dev box (docs/extending.md#test-on-a-gpu-dev-box), then publish""",
    "robot-arm": """next:
  1. put the arm's USD in {pkg}/usd/ and set sim.usd (or fill in assets.yaml and run scripts/fetch_assets.py)
  2. probe it for the joint and link names (docs/extending.md#adding-an-arm); fill in base.joints, gripper_joint,
     base_link_prim, the drive gains and the camera parents and poses
  3. python3 scripts/validate_packages.py (it checks contract.yaml against robot.yaml)
  4. try it on a GPU dev box with the scaffolded arm control stack, then publish""",
    "scene-manipulation": """next:
  1. put your environment USD in {pkg}/ (or fetched/ via assets.yaml) and point scene.usda's reference at it
  2. list the rigid bodies to track in scene.yaml: objects (prim path, pose, mass, role) and the arm mount in spawns
  3. python3 scripts/validate_packages.py, then check it on a dev box (cam_probe.py renders the robot's cameras)""",
    "task-manipulation": """next:
  1. edit {pkg}/task.yaml: instruction, items + container (object names of your scene), noise, timeout
  2. python3 scripts/validate_packages.py (the scene x task table shows where it can run), then publish""",
    "control-stack-arm": """next:
  1. write the stack in {module} (it starts as a scripted joint motion through controllers/arm.py)
  2. python3 scripts/validate_packages.py (runs the static contract audit on it)
  3. try it on a GPU dev box, rebuild the control image (IMAGES=control), publish the package""",
    "scene": """next:
  1. edit the room, boxes and locations in {pkg}/generate.py
  2. python3 {pkg}/generate.py            (writes scene.usda, map.pgm, map.yaml, scene.yaml)
  3. python3 scripts/validate_packages.py (the scene x task table shows which tasks can run in it)
  4. publish: python3 infrastructure/scripts/publish_packages.py --bucket <DataBucketName>""",
    "task": """next:
  1. edit {pkg}/task.yaml: instruction, success criteria, candidate locations (names from your scenes)
  2. python3 scripts/validate_packages.py, then publish""",
    "control-stack": """next:
  1. write the stack in {module} (it starts as a working Nav2 waypoint follower)
  2. python3 scripts/validate_packages.py (runs the static contract audit on it)
  3. try it on a GPU dev box (docs/extending.md#test-on-a-gpu-dev-box)
  4. rebuild the control image: IMAGES=control infrastructure/scripts/build_images.sh
  5. publish the package: python3 infrastructure/scripts/publish_packages.py --bucket <DataBucketName>""",
}


def render(src: Path, name: str, display: str, base: str) -> str:
    return src.read_text().replace("__NAME__", name).replace("__DISPLAY__", display).replace("__BASE__", base)


def main() -> int:
    ap = argparse.ArgumentParser(description="Create a package from templates/ (see docs/extending.md)")
    ap.add_argument("kind", choices=sorted(KINDS))
    ap.add_argument("name")
    ap.add_argument("--display", help="display name for the web app (default: derived from <name>)")
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", a.name):
        print("name: lower-case letters, digits and underscores, starting with a letter", file=sys.stderr)
        return 2
    k = KINDS[a.kind]
    display = a.display or a.name.replace("_", " ").capitalize()
    pkg = PKG / k["dir"] / a.name
    module = CONTROLLERS / f"{a.name}.py"
    if pkg.exists() or ("module" in k and module.exists()):
        print(f"{pkg if pkg.exists() else module} already exists; nothing written", file=sys.stderr)
        return 1
    pkg.mkdir(parents=True)
    created = []
    for src, dst in k["files"]:
        (pkg / dst).write_text(render(src, a.name, display, k.get("base", "")))
        created.append(pkg / dst)
    if "module" in k:
        module.write_text(render(k["module"], a.name, display, ""))
        created.append(module)
    if a.kind == "scene":
        shutil.copymode(T / "scene" / "generate.py", pkg / "generate.py")
        subprocess.run([sys.executable, str(pkg / "generate.py")], check=True)
        created += [pkg / f for f in ("scene.usda", "map.pgm", "map.yaml", "scene.yaml")]
    for f in created:
        print(f"created {f.relative_to(ROOT)}")
    print(NEXT[a.kind].format(pkg=pkg.relative_to(ROOT), module=module.relative_to(ROOT)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
