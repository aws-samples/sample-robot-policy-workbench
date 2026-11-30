"""Diagnostic probe: what this Isaac Sim build provides to the sim app (run with ./python.sh probe.py).

Opens a scene, references a robot, plays, and reports: DOF/link names, a PhysX raycast, an RTX camera frame,
rclpy + simulation_interfaces availability, timings and memory. Used to pin API assumptions per Isaac version.
  ./python.sh probe.py --scene /pkg/scenes/warehouse_demo/scene.usda --robot Isaac/Robots/Clearpath/Jackal/jackal_basic.usd
  ./python.sh probe.py --scene /packages/scenes/warehouse_demo/scene.usda --robot /packages/robots/my_amr/usd/my_amr.usd
"""
import argparse
import json
import os
import resource
import time

T0 = time.time()
parser = argparse.ArgumentParser()
parser.add_argument("--scene", required=True)
parser.add_argument("--robot", default="")
parser.add_argument("--spot", action="store_true")
parser.add_argument("--frames", type=int, default=120)
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "extra_args": ["--enable", "isaacsim.ros2.bridge"]})
report = {"boot_s": round(time.time() - T0, 1)}

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import UsdPhysics  # noqa: E402

root = get_assets_root_path()
report["assets_root"] = root
t = time.time()
omni.usd.get_context().open_stage(args.scene)
for _ in range(10):
    app.update()
stage = omni.usd.get_context().get_stage()
report["open_s"] = round(time.time() - t, 1)
if not stage.GetPrimAtPath("/World/PhysicsScene").IsValid():
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

art = None
spot = None
if args.spot:
    from isaacsim.robot.policy.examples import RobotPolicyRunner, get_spot_spec

    spot = RobotPolicyRunner(get_spot_spec(), prim_path="/World/Robot", position=[-10.0, 0.0, 0.7])
    art = spot.spawn()
    report["spot_physics_dt"] = spot.physics_dt
    report["spot_decimation"] = spot.decimation
elif args.robot:
    from isaacsim.core.experimental.prims import Articulation

    prim = stage.DefinePrim("/World/Robot", "Xform")
    # same resolution as robot.yaml sim.usd: URL / absolute path / local file as is, else the Isaac asset library
    ref = args.robot if ("://" in args.robot or os.path.isabs(args.robot) or os.path.exists(args.robot)) else f"{root}/{args.robot}"
    prim.GetReferences().AddReference(os.path.abspath(ref) if os.path.exists(ref) else ref)
    roots = []
    for _ in range(300):      # remote references (an Isaac asset, or a local file that references one) load async
        app.update()
        roots = [r for r in (Articulation.fetch_articulation_root_api_prim_paths("/World/Robot") or []) if r]
        if roots:
            break
    report["articulation_roots"] = roots
    art = Articulation(roots[0] if roots else "/World/Robot")

# prim tree (2 levels) of the robot
if stage.GetPrimAtPath("/World/Robot").IsValid():
    tree = []
    for p in stage.GetPrimAtPath("/World/Robot").GetChildren():
        tree.append(str(p.GetPath()) + " [" + p.GetTypeName() + "] " + ",".join(p.GetAppliedSchemas()))
        for c in p.GetChildren():
            tree.append("  " + str(c.GetPath()) + " [" + c.GetTypeName() + "]")
    report["robot_tree"] = tree[:80]

timeline = omni.timeline.get_timeline_interface()
timeline.play()
app.update()
if spot is not None:
    cmd = np.zeros(3, dtype=np.float32)
    state = {"first": True}

    def on_step(dt, ctx):
        if state["first"]:
            spot.restart_from_default_state(cmd)
            state["first"] = False
        else:
            spot.step(dt, cmd)

    from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

    SimulationManager.register_callback(on_step, IsaacEvents.POST_PHYSICS_STEP)
for _ in range(10):
    app.update()
if art is not None:
    try:
        report["dof_names"] = list(art.dof_names)
        report["link_names"] = list(art.link_names)
        pos, quat = art.get_world_poses()
        report["root_pose"] = [pos.numpy().tolist(), quat.numpy().tolist()]
    except Exception as e:  # noqa: BLE001
        report["art_error"] = repr(e)

# PhysX raycast
try:
    from omni.physx import get_physx_scene_query_interface

    hit = get_physx_scene_query_interface().raycast_closest((-10.0, 0.0, 0.5), (1.0, 0.0, 0.0), 30.0)
    report["raycast"] = {k: (str(v) if not isinstance(v, (int, float, bool)) else v) for k, v in hit.items()}
except Exception as e:  # noqa: BLE001
    report["raycast_error"] = repr(e)

# RTX camera
try:
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

    cam = RtxCamera("/World/ProbeCam", positions=[[-11.0, 0.0, 1.0]], orientations=[[0.5, 0.5, -0.5, -0.5]])
    sensor = CameraSensor(cam, resolution=(240, 320), annotators=["rgb"])
    t = time.time()
    rgb = None
    for i in range(args.frames):
        app.update()
        d = sensor.get_data("rgb")
        arr = d[0] if isinstance(d, tuple) else d
        if i == 0:
            report["camera_data_type"] = f"{type(d).__name__}/{type(arr).__name__}"
        try:
            arr = arr.numpy()
        except Exception:  # noqa: BLE001
            arr = np.asarray(arr) if arr is not None else None
        if arr is not None and getattr(arr, "size", 0) and float(np.max(arr)) > 0:
            rgb = arr
            report["camera_first_frame_after_updates"] = i + 1
            break
    report["camera_wait_s"] = round(time.time() - t, 1)
    report["camera_shape"] = None if rgb is None else list(rgb.shape)
    report["camera_mean"] = None if rgb is None else float(rgb[..., :3].mean())
except Exception as e:  # noqa: BLE001
    import traceback

    report["camera_error"] = traceback.format_exc()[-1500:]

# rate test
t = time.time()
n0 = SimulationManager.get_num_physics_steps()
for _ in range(100):
    app.update()
report["100_updates_s"] = round(time.time() - t, 2)
report["physics_steps_per_update"] = (SimulationManager.get_num_physics_steps() - n0) / 100
report["sim_time"] = SimulationManager.get_simulation_time()
if art is not None:
    try:
        pos, quat = art.get_world_poses()
        report["root_pose_after"] = [pos.numpy().tolist(), quat.numpy().tolist()]
    except Exception as e:  # noqa: BLE001
        report["art_error2"] = repr(e)

# ROS
try:
    import rclpy
    from rclpy.context import Context

    ctx = Context()
    rclpy.init(context=ctx, domain_id=42)
    node = rclpy.create_node("probe", context=ctx)
    from rosgraph_msgs.msg import Clock  # noqa: F401
    from sensor_msgs.msg import CompressedImage, LaserScan  # noqa: F401
    from simulation_interfaces.srv import GetSimulationState, SetEntityState  # noqa: F401

    report["ros"] = {"rmw": rclpy.get_rmw_implementation_identifier(), "ok": True, "ROS_DISTRO": os.environ.get("ROS_DISTRO"),
                     "RMW_IMPLEMENTATION": os.environ.get("RMW_IMPLEMENTATION")}
    node.destroy_node()
    rclpy.shutdown(context=ctx)
except Exception as e:  # noqa: BLE001
    import traceback

    report["ros_error"] = traceback.format_exc()[-1500:]

for mod in ("cv2", "PIL", "yaml", "torch", "warp"):
    try:
        __import__(mod)
        report.setdefault("python_modules", []).append(mod)
    except Exception:  # noqa: BLE001
        pass
report["maxrss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
report["total_s"] = round(time.time() - T0, 1)
print("PROBE_REPORT " + json.dumps(report))
timeline.stop()
app.close()
