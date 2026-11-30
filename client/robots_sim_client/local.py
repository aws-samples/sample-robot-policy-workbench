"""The laptop tier: a component's policy against the same seeded episodes in a MuJoCo world, no cloud.

    rs local run ./my_policy --scene so101_table_lift --task lift_cube --episodes 5
    rs local run examples/components/pick_place_expert --scene leisaac_kitchen_orange --task pick_orange

The episodes (starts, object poses, timeout) and the success tests (the cube lifted 4 cm and held for a second; every
orange on the plate with the arm at rest) are the platform's, scored from the simulation's own state; contacts and
looks are MuJoCo's (``robots_sim_contracts.mujoco_world``). A place task runs in its scene's MuJoCo version, with the
robot's cameras when the policy asks for them. Needs ``pip install strands-robots mujoco``.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

from robots_sim_contracts import component as cmp
from robots_sim_contracts.instances import make_instances
from robots_sim_contracts.packages import load_robot, load_scene, load_task

CONTROL_HZ = 30.0


from robots_sim_contracts.mujoco_world import LiftJudge, run_episode

__all__ = ["LiftJudge", "run_local", "load_policy"]


def install_requirements(folder: Path) -> None:
    """The folder's pinned requirements into ``<folder>/.deps`` (wheels only), once per change of the file."""
    import hashlib
    import subprocess

    req = folder / "requirements.txt"
    if not req.exists() or not req.read_text().strip():
        return
    stamp = folder / ".deps" / ".requirements.sha"
    digest = hashlib.sha256(req.read_bytes()).hexdigest()
    if stamp.exists() and stamp.read_text() == digest:
        return
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--only-binary=:all:", "--target",
                    str(folder / ".deps"), "-r", str(req)], check=True)
    stamp.write_text(digest)


def load_policy(folder: Path, robot: str, instruction: str, joints: list[str], world: Any = None) -> Any:
    doc = cmp.validate(folder)
    cmp.check_robot(doc, robot)
    install_requirements(folder)
    deps = folder / ".deps"
    for p in (deps, folder):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    module, _, func = doc["entrypoint"].partition(":")
    top = module.split(".")[0]
    for name in [m for m in sys.modules if m == top or m.startswith(top + ".")]:    # another folder's module of that name
        f = getattr(sys.modules[name], "__file__", None) or ""
        if not f or not Path(f).resolve().is_relative_to(folder.resolve()):
            del sys.modules[name]
    importlib.invalidate_caches()
    factory = getattr(importlib.import_module(module), func)
    kw = {"world": world} if doc.get("privileged") else {}
    return factory(robot={"name": robot, "joints": joints, "cameras": [], "doc": {}}, params=doc.get("params") or {},
                   instruction=instruction, **kw)


def run_local(folder: Path, packages: Path, *, scene: str = "so101_table_lift", task: str = "lift_cube",
              robot: str = "so101", episodes: int = 3, seed: int = 42, log=print) -> dict[str, Any]:
    if not (Path(packages) / "robots").is_dir():
        raise FileNotFoundError(f"{packages} is not robots-sim's packages folder: run from the repository, or set "
                                "ROBOTS_SIM_PACKAGES (rs local run --packages)")
    sc, tk, rb = load_scene(scene, packages), load_task(task, packages), load_robot(robot, packages)
    joints = list(rb.doc["base"]["joints"])
    results = []
    for inst in make_instances(tk, sc, seed=seed, count=episodes):
        v = run_episode(inst, rb.doc, tk.doc,
                        lambda instruction, world=None: load_policy(folder, robot, instruction, joints, world),
                        scene_doc=sc.doc, scene_dir=sc.dir, packages=Path(packages))
        lift = "peakLiftM" in v
        results.append({"index": inst["index"], "success": v["success"], "peak_lift_m": v.get("peakLiftM"),
                        "items": v.get("itemsInContainer"), "sim_s": v["episodeSimS"], "wall_s": v["wallS"],
                        "stopped_by": v.get("stoppedBy")})
        what = (f"{'lifted' if v['success'] else 'not lifted'} (peak {v['peakLiftM'] * 100:.1f} cm)" if lift else
                f"{'success' if v['success'] else 'no success'} ({v['itemsInContainer']}/{v['itemsTotal']} placed"
                f"{', at rest' if v.get('endedAtRest') else ''})")
        log(f"episode {inst['index'] + 1}/{episodes}: {what} in {v['episodeSimS']:.1f} s of simulation, "
            f"{v['wallS']:.1f} s wall")
    return {"episodes": results, "successes": sum(r["success"] for r in results), "total": len(results), "seed": seed}
