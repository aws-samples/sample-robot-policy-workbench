"""robots-sim simulator: headless Isaac Sim + robot adapter + plane-1 driver + plane-2 control + plane-3 observer.

Run with Isaac Sim's interpreter:  ./python.sh /opt/robots-sim/sim_app/bringup.py
Configuration comes from the environment (see config.py). Robot, scene and task data come from packages on disk;
nothing robot-specific is baked into the image.
"""
from __future__ import annotations

import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import SimConfig  # noqa: E402
from health import serve_health  # noqa: E402
from robots_sim_contracts.geometry import quat_wxyz_to_rpy  # noqa: E402
from robots_sim_contracts.packages import PackageError, arm_start_pose, load_robot, load_scene, load_task  # noqa: E402

T_BOOT = time.time()
cfg = SimConfig.from_env()
robot = load_robot(cfg.robot, cfg.packages_dir)
scene = load_scene(cfg.scene, cfg.packages_dir)
# the task (optional: a standalone simulator has none) may set an arm's reset pose (instances.arm_joint_positions)
task_doc = None
if os.environ.get("TASK"):
    try:
        task_doc = load_task(os.environ["TASK"], cfg.packages_dir).doc
    except PackageError as e:
        print(f"[sim] task {os.environ['TASK']!r} not loaded: {e}", flush=True)


def log(msg: str) -> None:
    print(f"[sim {time.strftime('%H:%M:%S')}] {msg}", flush=True)


log(f"robot={robot.name} scene={scene.name} robot_domain={cfg.robot_domain} sim_control_domain={cfg.sim_control_domain}")
if cfg.robot_domain == cfg.sim_control_domain:
    raise SystemExit("ROS_DOMAIN_ID and SIM_CONTROL_DOMAIN_ID must differ: plane 2 must not be visible to the controller")


class State:
    timeline = "stopped"
    sim_t = 0.0
    gt_pose = None
    ready = False
    error: str | None = None
    rtf = 0.0
    scans = 0
    scan_finite = 0.0
    images = 0
    image_drops: dict = {}      # camera -> renders with no frame (e.g. a camera inside geometry)
    steps = 0
    object_poses: dict = {}
    last_image_t = -1.0
    sync_pauses = 0
    # start-up progress, for the operator (runner -> API -> web app): what the simulator is doing right now
    stage = "boot"
    stage_detail = "Starting Isaac Sim (Kit, RTX renderer, ROS 2 bridge)"
    stage_since = time.time()


state = State()
ros = None                      # set once the ROS interfaces exist (the health endpoint serves before that)


def set_stage(stage: str, detail: str) -> None:
    if (stage, detail) != (state.stage, state.stage_detail):
        state.stage, state.stage_detail, state.stage_since = stage, detail, time.time()
        log(f"stage {stage}: {detail}")


def health_status() -> dict:
    return {"ready": state.ready, "error": state.error, "sim_time": round(state.sim_t, 2), "rtf": round(state.rtf, 3),
            "robot": robot.name, "scene": scene.name, "timeline": state.timeline, "scans": state.scans,
            "scan_finite": round(state.scan_finite, 3), "images": state.images,
            "image_drops": dict(state.image_drops),
            "cmd_vel_msgs": ros.cmd_count if ros else 0, "trajectories": ros.traj_count if ros else 0,
            "sync_pauses": state.sync_pauses, "stage": state.stage, "stage_detail": state.stage_detail,
            "stage_s": round(time.time() - state.stage_since, 1), "boot_s": round(time.time() - T_BOOT, 1)}


# served from the start (before Kit boots), so the runner can report the start-up stages; ready only at the end
serve_health(cfg.health_port, health_status)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "extra_args": ["--enable", "isaacsim.ros2.bridge"]})
log(f"Isaac Sim up after {time.time() - T_BOOT:.1f}s")
set_stage("stage", f"Loading the scene ({scene.doc.get('display_name') or scene.name})")

import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents  # noqa: E402
from pxr import Gf, PhysxSchema, UsdPhysics  # noqa: E402

from adapters import ROBOT_PRIM, make_adapter  # noqa: E402
from objects import TrackedObjects  # noqa: E402
from director import Director  # noqa: E402
from observer import Observer  # noqa: E402
from randomise import SceneRandomiser  # noqa: E402
from ros_io import RobotIO, SimControl  # noqa: E402
from sensors import Camera, Imu, Lidar2D, Lidar3D, Odometry, camera_parent  # noqa: E402


stop = {"flag": False}
signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

# ---------------------------------------------------------------------------------------------------- stage
sim_cfg = robot.doc["sim"]
physics_dt, render_dt = float(sim_cfg["physics_dt"]), float(sim_cfg["render_dt"])
ctx = omni.usd.get_context()
ctx.open_stage(str(scene.stage_path))
for _ in range(10):
    app.update()
stage = ctx.get_stage()
ps_path = "/World/PhysicsScene"
if not stage.GetPrimAtPath(ps_path).IsValid():
    ps = UsdPhysics.Scene.Define(stage, ps_path)
    ps.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    ps.CreateGravityMagnitudeAttr(9.81)
physx = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath(ps_path))
physx.CreateTimeStepsPerSecondAttr(int(round(1.0 / physics_dt)))
px_cfg = sim_cfg.get("physx") or {}           # robot-specific scene settings (e.g. LeIsaac's table-top contact tuning)
if "bounce_threshold_velocity" in px_cfg:
    physx.CreateBounceThresholdAttr(float(px_cfg["bounce_threshold_velocity"]))
if "friction_correlation_distance" in px_cfg:
    physx.CreateFrictionCorrelationDistanceAttr(float(px_cfg["friction_correlation_distance"]))
if "enable_stabilization" in px_cfg:
    physx.CreateEnableStabilizationAttr(bool(px_cfg["enable_stabilization"]))
if os.environ.get("LOCKSTEP") == "1":          # a lockstep run asks for repeatable contacts too (PhysX's enhanced determinism)
    physx.CreateEnableEnhancedDeterminismAttr(True)
SimulationManager.setup_simulation(dt=physics_dt)
# One robot's articulation is far cheaper to step on the CPU than through GPU PhysX + tensor-API round trips;
# the GPU stays free for rendering. A robot package can ask for GPU PhysX (sim.physics_device: cuda), e.g. to
# match the solver a policy was trained with; SIM_PHYSICS_DEVICE overrides both.
physics_device = os.environ.get("SIM_PHYSICS_DEVICE") or str(sim_cfg.get("physics_device", "cpu"))
try:
    SimulationManager.set_device(physics_device)
except Exception as e:  # noqa: BLE001
    log(f"could not select physics device {physics_device}: {e!r}")
log(f"physics device: {physics_device}")
RenderingManager.set_dt(render_dt)

set_stage("robot", f"Adding the robot ({robot.doc.get('display_name') or robot.name}) and its sensors")
spawn_name = cfg.spawn or next(iter(scene.doc["spawns"]))
start = scene.doc["spawns"].get(spawn_name) or scene.location(spawn_name)
adapter = make_adapter(robot)
adapter.scene_doc = scene.doc          # a legged policy with a height scan casts against the scene's terrain
is_arm = robot.is_arm
if is_arm and task_doc is not None:
    adapter.set_start_pose(arm_start_pose(robot.doc, task_doc))
adapter.author(stage, start)
objects = TrackedObjects(scene) if scene.is_manipulation else None
if objects is not None and is_arm:
    adapter.objects = objects
cams = [Camera(c, camera_parent(robot, c, ROBOT_PRIM)) for c in robot.doc["sensors"].get("cameras", [])]
for c in cams:
    c.author()
lidar_cfg = robot.doc["sensors"].get("lidar")
lidar = Lidar2D(lidar_cfg, ROBOT_PRIM) if lidar_cfg else None
lidar3d = None                          # set once the ROS endpoints know whether the run switched it off
imu_cfg = robot.doc["sensors"].get("imu")
odo, imu = (None, None) if is_arm else (Odometry(robot, start), Imu())
log(f"stage ready: {scene.stage_path.name}, robot at {spawn_name} ({start['x']:.2f}, {start['y']:.2f}, {start['yaw']:.2f})")

# ---------------------------------------------------------------------------------------------------- ROS + observer
set_stage("ros", "Starting the ROS 2 interfaces (robot topics, simulator control, ground-truth observer)")
ros = RobotIO(robot, adapter, cfg.robot_domain)
plane2 = SimControl(cfg.sim_control_domain, state, objects)
observer = Observer(cfg.trace_dir, robot, scene)
# the episode's lights and camera mounting from the ground-truth marker (design §5.7)
randomiser = SceneRandomiser(cams, log)
# demo footage (design §1.1 F20): a scene-level overhead camera, recorded only when a robot camera renders
director = None
if scene.doc.get("director_camera") and cams:
    try:
        director = Director(scene.doc["director_camera"], Path(cfg.trace_dir),
                            fps=min(float(c.cfg["rate_hz"]) for c in cams))
        director.author((start["x"], start["y"], 0.0))
        log(f"director camera: {director.cfg.get('mode', 'follow')} {director.w}x{director.h} at {director.fps:g} fps")
    except Exception as e:  # noqa: BLE001 - demo footage never blocks a run
        log(f"director camera disabled: {e!r}")
        director = None
clock_period = 0.01


def on_physics(dt: float, _ctx) -> None:
    t = SimulationManager.get_simulation_time()
    adapter.physics_step(dt, t)
    state.steps += 1
    if t - on_physics.last_clock >= clock_period - 1e-9:
        ros.clock(t)
        on_physics.last_clock = t


on_physics.last_clock = -1.0
_cb = SimulationManager.register_callback(on_physics, IsaacEvents.POST_PHYSICS_STEP)

set_stage("play", "Starting physics")
timeline = omni.timeline.get_timeline_interface()
timeline.play()
app.update()
state.timeline = "playing"
adapter.on_play()
if objects is not None:
    objects.on_play()
log(f"playing: physics_dt={physics_dt} render_dt={render_dt} rtf_target={cfg.rtf}")

# ---------------------------------------------------------------------------------------------------- main loop
pending: list[dict] = []      # plane-2 requests waiting for the robot to settle
next_at = {"scan": 0.0, "img": 0.0, "obs": 0.0, "log": 0.0, "points": 0.0}
lidar_period = 1.0 / float(lidar_cfg["rate_hz"]) if lidar_cfg else math.inf
img_period = min((1.0 / float(c.cfg["rate_hz"]) for c in cams), default=math.inf)
obs_period = 1.0 / cfg.observer_hz
wall0, sim0 = time.time(), SimulationManager.get_simulation_time()
t_play = sim0
rtf_w, rtf_s = wall0, sim0
announced = False
seen_teleports = 0
# Rendering is the expensive part of a frame on a small GPU. Render only when a camera frame is due; advance physics
# alone (SimulationManager.step) on the frames in between. SIM_RENDER_EVERY_FRAME=1 restores render-every-frame.
substeps = max(1, int(round(render_dt / physics_dt)))
physics_only_ok = os.environ.get("SIM_RENDER_EVERY_FRAME", "0") != "1"
prof = {"update": 0.0, "physics": 0.0, "lidar": 0.0, "camera": 0.0, "pub": 0.0, "obs": 0.0, "frames": 0, "renders": 0}


def handle_plane2(t: float) -> None:
    while not plane2.requests.empty():
        kind, args, done, out = plane2.requests.get_nowait()
        if kind == "place":
            try:
                objects.request_place(args["name"], args["xyz"], args["quat"])
                objects.apply_pending()
                out["ok"] = True
            except Exception as e:  # noqa: BLE001
                out.update(ok=False, error=f"place {args.get('name')}: {e!r}")
            done.set()
            log(f"plane2 place {args['name']} -> {[round(v, 3) for v in args['xyz']]}")
            continue
        if kind in ("teleport", "reset"):
            if kind == "reset" and objects is not None:
                objects.request_reset()
                objects.apply_pending()
            pose = args if kind == "teleport" else dict(start)
            adapter.request_teleport(pose["x"], pose["y"], pose["yaw"])
            pending.append({"done": done, "out": out, "deadline": t + 60.0, "kind": kind})
            log(f"plane2 {kind} -> ({pose['x']:.2f}, {pose['y']:.2f}, {pose['yaw']:.2f})")
        elif kind == "set_state":
            if args["state"] == "playing":
                timeline.play()
                state.timeline = "playing"
                out["ok"] = True
            elif args["state"] == "paused":
                timeline.pause()
                state.timeline = "paused"
                out["ok"] = True
            else:
                out.update(ok=False, error="STOPPED is not supported (it would discard the authored robot); use reset")
            done.set()
    for p in list(pending):
        if adapter.ready():
            p["out"]["ok"] = True
            p["done"].set()
            pending.remove(p)
        elif t > p["deadline"] or getattr(adapter, "failed", None):
            p["out"].update(ok=False, error=getattr(adapter, "failed", None) or f"{p['kind']}: robot did not settle")
            p["done"].set()
            pending.remove(p)


def warmup_detail(played_s: float, lidar_ok: bool) -> str:
    """Why the simulator is not ready yet, in the order the conditions clear."""
    if cams and state.images == 0:
        return ("Rendering the first camera frames (on a fresh instance the RTX renderer compiles its shaders first: "
                "about a minute)")
    if not adapter.ready():
        return {"legged": "The robot is standing up under its locomotion policy",
                "arm": "The arm is settling at its initial joint positions"}.get(robot.base_type,
                                                                                   "The robot is settling on the floor")
    if not lidar_ok:
        return "Waiting for lidar returns"
    if played_s <= 2.0:
        return "Physics warm-up (2 simulated seconds)"
    return "Final checks"


exit_code = 0
sync = {"paused": False, "since": 0.0}
try:
    while app.is_running() and not stop["flag"]:
        # benchmark mode for arms (base.pause_between_trajectories): no simulated time passes between the end
        # of a trajectory and the next one, like an evaluation loop that pauses while the policy infers
        if is_arm and adapter.pause_between:
            if sync["paused"]:
                if adapter.player.playing or not plane2.requests.empty() or pending \
                        or time.time() - sync["since"] > adapter.max_pause_wall_s or stop["flag"]:
                    timeline.play()
                    sync["paused"] = False
                    adapter.traj_done_t = None
                else:
                    time.sleep(0.002)
                    continue
            elif state.timeline == "playing" and adapter.should_pause(state.last_image_t):
                timeline.pause()
                app.update()
                sync.update(paused=True, since=time.time())
                state.sync_pauses += 1
                continue
        t_prev = SimulationManager.get_simulation_time()
        need_render = bool(cams) and t_prev + render_dt >= next_at["img"]
        w0 = time.time()
        if need_render or not physics_only_ok or state.timeline != "playing":
            app.update()
            prof["update"] += time.time() - w0
            prof["renders"] += 1
        else:
            SimulationManager.step(steps=substeps)
            prof["physics"] += time.time() - w0
            if SimulationManager.get_simulation_time() <= t_prev:   # this build does not advance time that way
                physics_only_ok = False
                log("physics-only stepping does not advance simulation time here; rendering every frame")
        prof["frames"] += 1
        t = SimulationManager.get_simulation_time()
        state.sim_t = t
        handle_plane2(t)
        if state.timeline != "playing" or adapter.art is None:
            time.sleep(0.01)
            continue
        w0 = time.time()
        pos, quat = adapter.base_pose()
        lin, ang = adapter.base_velocity()
        state.gt_pose = (tuple(float(v) for v in pos), tuple(float(q) for q in quat))
        if not is_arm:
            _, _, yaw = quat_wxyz_to_rpy(*(float(q) for q in quat))
            odo.update(t, pos, yaw, teleported=adapter.teleports != seen_teleports)
            seen_teleports = adapter.teleports
            imu.update(t, quat, lin, ang, odo.yaw)
            ros.odom(t, odo)
        names, jp, jv = adapter.joint_state()
        ros.joints(t, names, jp, jv)
        if imu_cfg and not is_arm:
            ros.imu(t, imu, imu_cfg["frame"])
        prof["pub"] += time.time() - w0
        if lidar3d is None and ros is not None and getattr(ros, "lidar3d", None):
            lidar3d = Lidar3D(ros.lidar3d, ROBOT_PRIM)
            log(f"3D lidar {ros.lidar3d['name']}: {len(lidar3d.dirs)} rays at {ros.lidar3d['rate_hz']} Hz on {ros.lidar3d['topic']}")
        if lidar3d is not None and t >= next_at["points"]:
            w0 = time.time()
            ros.points(t, lidar3d.cloud(pos, quat))
            prof["lidar"] += time.time() - w0
            next_at["points"] = t + 1.0 / float(ros.lidar3d["rate_hz"]) - 1e-6
        if lidar and t >= next_at["scan"]:
            w0 = time.time()
            ranges = lidar.scan(pos, quat)
            ros.scan(t, ranges)
            state.scan_finite = sum(1 for r in ranges if r != math.inf) / max(len(ranges), 1)
            prof["lidar"] += time.time() - w0
            state.scans += 1
            next_at["scan"] = t + lidar_period - 1e-6
        if cams and need_render:
            w0 = time.time()
            for c in cams:
                jpg = c.jpeg()
                if jpg:
                    ros.image(t, c, jpg, f"{c.cfg['frame'].removesuffix('_link')}_optical")
                    state.images += 1
                    state.last_image_t = t
                    if c.cfg.get("depth") and (png := c.depth_png()):
                        ros.depth(t, c, png, f"{c.cfg['frame'].removesuffix('_link')}_optical")
                else:
                    n_drop = state.image_drops.get(c.name, 0) + 1
                    state.image_drops[c.name] = n_drop
                    if n_drop in (1, 10, 100) or n_drop % 1000 == 0:
                        log(f"camera {c.name}: no frame from the renderer at t={t:.2f} ({n_drop} so far)")
            if director is not None:
                director.frame(observer.episode, pos)
                if director.failed:
                    log(director.failed)
                    director = None
            prof["camera"] += time.time() - w0
            next_at["img"] = t + img_period - 1e-6
        if t >= next_at["obs"]:
            w0 = time.time()
            if objects is not None:
                state.object_poses = objects.poses()
                observer.sample_objects(t, {n: p for n, (p, _q) in state.object_poses.items()},
                                        {n: math.degrees(float(v)) for n, v in zip(names, jp)})
            if not is_arm:
                observer.sample(t, pos, quat, lin)
            if randomiser is not None:
                try:
                    randomiser.apply(observer.randomisation)
                except Exception as e:  # noqa: BLE001 - a randomisation fault must not end the run
                    log(f"randomisation disabled: {e!r}")
                    randomiser = None
            prof["obs"] += time.time() - w0
            next_at["obs"] = t + obs_period - 1e-6
        failed = getattr(adapter, "failed", None)
        if failed:
            state.error, state.ready = failed, False
        else:
            # a scene always has walls in range: a scan with (almost) no returns is a sensor-model fault, not a robot
            # in an empty hall - refuse to report ready rather than let localisation run blind
            lidar_ok = lidar is None or (state.scans > 0 and state.scan_finite >= 0.1)
            state.ready = t - t_play > 2.0 and adapter.ready() and lidar_ok
            if lidar is not None and state.scans > 20 and state.scan_finite < 0.1:
                state.error = f"lidar returns only {state.scan_finite:.0%} finite ranges"
        if state.ready and not announced:
            announced = True
            set_stage("ready", "Simulator ready")
            log(f"READY after {time.time() - T_BOOT:.1f}s (sim t={t:.1f}s)")
        elif not announced and not state.error:
            set_stage("warmup", warmup_detail(t - t_play, lidar_ok))
        # pace to the target real-time factor (never run ahead of wall clock * rtf)
        now = time.time()
        if cfg.rtf > 0:
            target = wall0 + (t - sim0) / cfg.rtf
            if target > now:
                time.sleep(min(target - now, 0.25))
            elif now - target > 2.0:      # running behind: re-anchor instead of sprinting to catch up
                wall0, sim0 = now, t
        if now - rtf_w >= 5.0:
            state.rtf = (t - rtf_s) / (now - rtf_w)
            rtf_w, rtf_s = now, t
        if now >= next_at["log"]:
            x, y = float(pos[0]), float(pos[1])
            f = max(prof["frames"], 1)
            motion = (f"traj={ros.traj_count} q(deg)={[round(math.degrees(float(v))) for v in jp]}" if is_arm else
                      f"cmd={ros.cmd_count} odom=({odo.x:.2f},{odo.y:.2f}) gt=({x:.2f},{y:.2f})")
            log(f"t={t:.1f}s rtf={state.rtf:.2f} ready={state.ready} scans={state.scans} ({state.scan_finite:.0%} finite) imgs={state.images} "
                f"{motion} episode={observer.episode} | "
                f"ms/frame: render-update {1e3 * prof['update'] / max(prof['renders'], 1):.0f} (x{prof['renders']}), "
                f"physics-only {1e3 * prof['physics'] / max(f - prof['renders'], 1):.0f}, lidar {1e3 * prof['lidar'] / f:.1f}, "
                f"camera {1e3 * prof['camera'] / f:.1f}, pub {1e3 * prof['pub'] / f:.1f}, obs {1e3 * prof['obs'] / f:.1f}")
            prof = {k: 0 for k in prof}
            if os.environ.get("SIM_DEBUG") == "1":
                try:
                    log(f"debug z={float(pos[2]):.3f} q={[round(float(v),3) for v in quat]} dof targets={adapter.art.get_dof_velocity_targets().numpy().round(2).tolist()} "
                        f"vel={adapter.art.get_dof_velocities().numpy().round(2).tolist()} "
                        f"gains={[g.numpy().round(1).tolist() for g in adapter.art.get_dof_gains()]} cmd={adapter.command.get(t)}")
                except Exception as e:  # noqa: BLE001
                    log(f"debug failed: {e!r}")
            next_at["log"] = now + cfg.log_every_s
except Exception:  # noqa: BLE001
    state.error, state.ready = traceback.format_exc()[-800:], False
    set_stage("error", "The simulator failed (see the run's sim log)")
    log("FATAL: " + state.error)
    exit_code = 1
finally:
    observer.close(state.sim_t)
    if director is not None:
        director.close()
    try:
        SimulationManager.deregister_callback(_cb)
        timeline.stop()
    except Exception:  # noqa: BLE001
        pass
    ros.close()
    plane2.close()
    log("shutting down")
    app.close()
    sys.exit(exit_code)
