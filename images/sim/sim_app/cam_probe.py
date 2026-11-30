"""Debug tool: render every robot camera of a robot in a scene (as the simulator mounts them) to PNGs, with each
camera's world pose. Also renders a copy of each camera placed in /World at the same world pose, which tells a
camera-mounting problem from a scene/lighting problem.

  /isaac-sim/python.sh /opt/robots-sim/sim_app/cam_probe.py --robot so101 --scene leisaac_kitchen_orange --out /out
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ap = argparse.ArgumentParser()
ap.add_argument("--robot", required=True)
ap.add_argument("--scene", required=True)
ap.add_argument("--packages", default="/packages")
ap.add_argument("--out", default="/out")
ap.add_argument("--frames", type=int, default=60)
ap.add_argument("--q-motor", default="", help='arm joint states in motor units, "a,b,c,d,e,f;..." (one render each)')
a = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

from adapters import ROBOT_PRIM, make_adapter  # noqa: E402
from robots_sim_contracts.packages import load_robot, load_scene  # noqa: E402
from sensors import Camera, camera_parent  # noqa: E402

robot, scene = load_robot(a.robot, Path(a.packages)), load_scene(a.scene, Path(a.packages))
ctx = omni.usd.get_context()
ctx.open_stage(str(scene.stage_path))
for _ in range(10):
    app.update()
stage = ctx.get_stage()
start = next(iter(scene.doc["spawns"].values()))
adapter = make_adapter(robot)
adapter.author(stage, start)
if robot.is_arm:          # how the articulation was authored (fixed base)
    from pxr import UsdPhysics

    for path in (ROBOT_PRIM, f"{ROBOT_PRIM}/{robot.doc['sim']['base_link_prim']}", f"{ROBOT_PRIM}/root_joint"):
        p = stage.GetPrimAtPath(path)
        print(f"[probe] {path}: {p.GetTypeName()} schemas {list(p.GetAppliedSchemas())}", flush=True)
        if p.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(p)
            print(f"[probe]   body0 {j.GetBody0Rel().GetTargets()} body1 {j.GetBody1Rel().GetTargets()} "
                  f"pos0 {j.GetLocalPos0Attr().Get()} rot0 {j.GetLocalRot0Attr().Get()}", flush=True)
cams = [Camera(c, camera_parent(robot, c, ROBOT_PRIM)) for c in robot.doc["sensors"]["cameras"]]
for c in cams:
    c.author()
omni.timeline.get_timeline_interface().play()
for _ in range(5):
    app.update()
cache = UsdGeom.XformCache()
worlds = []
for c in cams:
    m = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(c.path))
    t, fwd = m.ExtractTranslation(), m.TransformDir(Gf.Vec3d(0, 0, -1))
    q = m.RemoveScaleShear().ExtractRotationQuat()
    print(f"[probe] {c.name}: world pos {[round(v, 3) for v in t]} looks along {[round(v, 3) for v in fwd]}", flush=True)
    cfg = {**c.cfg, "name": f"{c.name}_world", "pose": {"xyz": list(t), "quat_wxyz": [q.GetReal(), *q.GetImaginary()],
                                                       "convention": "usd"}}
    cfg.setdefault("focal_length", c.focal)
    cfg.setdefault("horizontal_aperture", c.h_ap)
    worlds.append(Camera(cfg, "/World"))
for w in worlds:
    w.author()
for _ in range(a.frames):
    app.update()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def save_all(suffix: str = "") -> None:
    for c in cams + worlds:
        d = c.sensor.get_data("rgb")
        arr = d[0] if isinstance(d, tuple) else d
        arr = arr.numpy() if hasattr(arr, "numpy") else np.asarray(arr)
        Image.fromarray(arr[..., :3].astype(np.uint8)).save(out / f"{c.name}{suffix}.png")
        print(f"[probe] {c.name}{suffix}: mean {arr[..., :3].mean():.1f}", flush=True)


# --q-motor "s1;s2;...": render the arm at joint states given in the robot's motor units (robot.yaml motor_units),
# e.g. states from a training dataset, to compare the simulator's pose with the dataset's frames
if a.q_motor and robot.is_arm:
    adapter.on_play()
    mu = robot.doc["base"].get("motor_units") or {}
    for k, state in enumerate(a.q_motor.split(";")):
        m = [float(v) for v in state.split(",")]
        q = []
        for j, v in zip(robot.doc["base"]["joints"], m):
            (j0, j1), (m0, m1) = mu[j]["joint_deg"], mu[j]["motor"]
            q.append(np.radians((v - m0) / (m1 - m0) * (j1 - j0) + j0))
        q = np.array([q], dtype=np.float32)
        for _ in range(30):
            adapter.art.set_dof_positions(q, dof_indices=adapter._idx)
            adapter.art.set_dof_position_targets(q, dof_indices=adapter._idx)
            app.update()
        rp, rq = adapter.art.get_world_poses()
        print(f"[probe] state {k}: motor {m} -> q(deg) {np.degrees(q[0]).round(1).tolist()}; root link at "
              f"{rp.numpy()[0].round(3).tolist()} {rq.numpy()[0].round(3).tolist()} (mount {start})", flush=True)
        save_all(f"_q{k}")
    app.close()
    sys.exit(0)
save_all()
app.close()
sys.exit(0)
