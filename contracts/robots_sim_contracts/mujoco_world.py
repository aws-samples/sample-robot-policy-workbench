"""The MuJoCo engine's episodes: an arm policy against a manipulation task's seeded instances in a strands-robots
``Simulation``, scored from the simulation's own state. Shared by ``rs local run`` (a laptop) and the cloud engine
(``ENGINE=mujoco``). Needs strands-robots and mujoco; imported lazily, so the rest of this package stays
dependency-free.

Two kinds of task:

- ``goal: lift`` (``so101_table_lift``): the task's object on the world's ground plane, the registry's arm, the lift test.
- ``goal: place`` (the default; PickOrange): the scene's MuJoCo version (``scene.yaml: mujoco``: static geometry and an
  MJCF body per tracked object, at the instance's poses), the arm with jaw pads (``mujoco_arm``), the robot's cameras
  from ``robot.yaml`` (ROS optical poses and pinhole intrinsics converted to MuJoCo cameras), and the same ground-truth
  scorer as Isaac Sim (``scoring.score_manipulation`` on object and joint samples).

A policy factory that takes a ``world`` argument gets the episode's ``World``: the true poses of the scene's objects
(``objects()``), for a scripted expert that demonstrates a task (a privileged policy: MuJoCo engine only).

Fidelity: contacts, friction and looks are MuJoCo's, so a verdict here is the MuJoCo task's; Isaac Sim is the reference
for the Isaac task.
"""
from __future__ import annotations

import inspect
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable

CONTROL_HZ = 30.0
SUPPORTED_GOALS = ("lift", "place")
SAMPLE_HZ = 10.0                 # ground-truth samples for the scorer (Isaac's observer samples objects at 10 Hz too)


class LiftJudge:
    """The platform's lift test on a sample stream: the item at least ``lift_m`` above its start, held ``hold_s``."""

    def __init__(self, start_z: float, lift_m: float, hold_s: float):
        self.start_z, self.lift_m, self.hold_s = start_z, lift_m, hold_s
        self.since: float | None = None
        self.peak = 0.0
        self.first_t: float | None = None

    def update(self, t: float, z: float) -> bool:
        lifted = z - self.start_z
        self.peak = max(self.peak, lifted)
        if lifted >= self.lift_m:
            if self.since is None:
                self.since = t
            if self.first_t is None:
                self.first_t = t
            return t - self.since >= self.hold_s
        self.since = None
        return False


def goal_of(task_doc: dict) -> str:
    return str((task_doc.get("success") or {}).get("goal") or "place")


def supports(robot_doc: dict, task_doc: dict, scene_doc: dict | None = None) -> str | None:
    """Why this engine cannot run the robot, task and scene, or None."""
    if (robot_doc.get("base") or {}).get("type") != "arm":
        return "the MuJoCo engine runs arms"
    if not robot_doc.get("registry"):
        return f"robot {robot_doc.get('name')!r} names no strands-robots registry entry (robot.yaml: registry)"
    goal = goal_of(task_doc)
    if goal not in SUPPORTED_GOALS:
        return f"the MuJoCo engine scores {list(SUPPORTED_GOALS)} tasks"
    if goal == "place":
        if scene_doc is None:
            return "a place task needs its scene's MuJoCo version"
        mj = scene_doc.get("mujoco") or {}
        if not mj:
            return f"scene {scene_doc.get('name')!r} has no MuJoCo version (scene.yaml: mujoco)"
        spec = task_doc.get("success") or {}
        wanted = set(spec.get("items") or []) | {spec.get("container")}
        missing = sorted(wanted - set(mj.get("objects") or {}) - {None})
        if missing:
            return f"scene {scene_doc.get('name')!r}: its MuJoCo version has no {missing}"
    return None


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def camera_args(cam: dict[str, Any]) -> dict[str, Any]:
    """A ``robot.yaml`` camera as ``Simulation.camera`` arguments: the pose in its parent link with the ROS optical
    convention (+Z forward, +Y down) turned into MuJoCo's (-Z forward, +Y up), and the vertical field of view of the
    pinhole (focal length, horizontal aperture) at the image size."""
    p = cam["pose"]
    q = tuple(float(v) for v in p["quat_wxyz"])
    if str(p.get("convention", "ros")) == "ros":
        q = _qmul(q, (0.0, 1.0, 0.0, 0.0))
    w, h = int(cam["width"]), int(cam["height"])
    hfov = 2 * math.atan(float(cam["horizontal_aperture"]) / 2 / float(cam["focal_length"]))
    vfov = math.degrees(2 * math.atan(math.tan(hfov / 2) * h / w))
    return {"position": tuple(float(v) for v in p["xyz"]), "orientation": q, "fov": vfov, "size": (w, h)}


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


class World:
    """One episode's MuJoCo world for a place task: the scene's statics and objects at the instance's poses, the arm at
    its spawn. ``objects()`` is privileged (ground truth); a policy sees only what ``Robot.observe`` gives it."""

    def __init__(self, inst: dict, robot_doc: dict, scene_doc: dict, scene_dir: Path, packages: Path | None):
        from strands_robots import Robot, Simulation

        from .mujoco_arm import arm_model

        mj = scene_doc["mujoco"]
        self.robot_doc, self.inst = robot_doc, inst
        self.sim = Simulation()
        s = inst["start"]
        self.base_xyz = (float(s["x"]), float(s["y"]), float(s.get("z", 0.0)))
        self.base_quat = _yaw_quat(float(s.get("yaw", 0.0)))
        self.model_path = arm_model(robot_doc, packages)
        self.arm = Robot(self.model_path, sim=self.sim, position=self.base_xyz, orientation=self.base_quat)
        for st in mj.get("statics") or []:
            self.sim.add_object(st["name"], shape=st.get("shape", "box"), position=tuple(st["xyz"]),
                                size=tuple(st["half_size"]), color=tuple(st.get("rgba") or (0.6, 0.6, 0.6, 1)),
                                free=False)
        self.names = []
        for o in inst["objects"]:
            path = (mj.get("objects") or {}).get(o["name"])
            if path is None:
                continue
            self.sim.add_object(o["name"], path=str((Path(scene_dir) / path).resolve()), position=tuple(o["xyz"]),
                                orientation=tuple(o.get("quat_wxyz") or (1, 0, 0, 0)))
            self.names.append(o["name"])
        self.cameras: list[str] = []
        self.label: Any = None           # the policy's label for this step (``last_label``), for a recorder

    def add_cameras(self, names: list[str] | None = None) -> None:
        """The robot's cameras (all of them, or ``names``), on their parent links."""
        for cam in (self.robot_doc.get("sensors") or {}).get("cameras") or []:
            if (names is None or cam["name"] in names) and cam["name"] not in self.cameras:
                self.sim.camera(cam["name"], attach=f"{self.arm.id}/{cam['parent']}", **camera_args(cam))
                self.cameras.append(cam["name"])

    def randomise_visuals(self, level: float, seed: int) -> dict[str, float]:
        """Domain randomisation of what the cameras see, seeded (an episode is the same every time): the lights'
        brightness and position, the headlight, the colours of everything but the oranges (a policy must still find
        them), and each camera's pose and field of view. ``level`` 0 does nothing, 1 is about +-30 % light, +-1 cm and
        +-1.5 degrees of camera pose, +-15 % colour. Call after ``add_cameras`` and before the first render."""
        import mujoco
        import numpy as np

        level = max(0.0, float(level))
        if level == 0:
            return {}
        m, rng = self.sim.backend.model, np.random.default_rng(int(seed) & 0x7FFFFFFF)
        light = float(np.clip(rng.normal(1.0, 0.15 * level), 0.4, 1.8))
        for i in range(m.nlight):
            m.light_diffuse[i] *= float(np.clip(rng.normal(1.0, 0.15 * level), 0.4, 1.8))
            m.light_pos[i] += rng.normal(0, 0.15 * level, 3)
        m.vis.headlight.diffuse[:] = np.clip(m.vis.headlight.diffuse * light, 0.0, 1.0)
        m.vis.headlight.ambient[:] = np.clip(m.vis.headlight.ambient * float(rng.normal(1.0, 0.15 * level)), 0.0, 1.0)
        keep = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.names if "orange" in n.lower()}
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) not in keep:
                m.geom_rgba[g, :3] = np.clip(m.geom_rgba[g, :3] * rng.normal(1.0, 0.075 * level, 3), 0.0, 1.0)
        for c in range(m.ncam):
            m.cam_pos[c] += rng.normal(0, 0.005 * level, 3)
            rv = np.radians(rng.normal(0, 0.75 * level, 3))                    # a small rotation, as a quaternion
            ang = float(np.linalg.norm(rv))
            dq = np.r_[np.cos(ang / 2), (rv / ang * np.sin(ang / 2)) if ang > 1e-9 else np.zeros(3)]
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, m.cam_quat[c], dq)
            m.cam_quat[c] = q / np.linalg.norm(q)
            m.cam_fovy[c] = float(np.clip(m.cam_fovy[c] + rng.normal(0, 1.0 * level), 20.0, 120.0))
        return {"light": round(light, 3), "level": level}

    def objects(self) -> dict[str, tuple[float, float, float]]:
        return {n: tuple(float(v) for v in self.sim.pose(n).position) for n in self.names}

    def joints_deg(self) -> dict[str, float]:
        q = self.arm.observe(images=False).joints.positions
        return {j: math.degrees(float(v)) for j, v in zip(self.robot_doc["base"]["joints"], q)}

    def close(self) -> None:
        if hasattr(self.sim, "close"):
            self.sim.close()


def _wants_world(make_policy: Callable) -> bool:
    try:
        return "world" in inspect.signature(make_policy).parameters
    except (TypeError, ValueError):
        return False


def run_episode(inst: dict, robot_doc: dict, task_doc: dict, make_policy: Callable[..., Any], *,
                scene_doc: dict | None = None, scene_dir: Path | None = None, packages: Path | None = None,
                on_step: Callable[[Any, Any, Any], None] | None = None, trace: list | None = None,
                stall_s: float | None = None, visual_level: float = 0.0) -> dict[str, Any]:
    """One episode; ``make_policy(instruction[, world=])`` builds the policy. Returns a verdict in the platform's shape.
    ``on_step(world, obs, action)``, when given, sees every control step with the action the policy returned for it
    (a recorder; the robot's cameras are added). ``trace``, when given, receives the ground-truth events (the
    observer's trace format: ``episode_start``, ``objects`` samples, ``episode_end``). ``stall_s`` ends an episode that
    has not succeeded when neither the arm (1 degree) nor an item (1 cm) has moved for that many simulated seconds;
    ``visual_level`` randomises lights, colours and camera poses (``World.randomise_visuals``)."""
    if goal_of(task_doc) == "lift":
        return _lift_episode(inst, robot_doc, task_doc, make_policy)
    return _place_episode(inst, robot_doc, task_doc, make_policy, scene_doc or {}, Path(scene_dir or "."),
                          packages, on_step, trace, stall_s, visual_level)


def _watched(policy: Any, on_tick: Callable[..., None]) -> Any:
    """``policy`` with ``on_tick(obs, action, label)`` called after every action it returns (the episode's ground-truth
    sampling and recording); ``.last`` keeps the last action that was not a hold. ``label`` is the policy's
    ``last_label`` when it has one: the action a recording should hold for this step when it differs from the one the
    policy executed (a demonstrator that perturbs its own actions: DART; one that relabels a learner's states: DAgger). Every other attribute and method is
    the policy's. (A ``stop_when`` would do the sampling too, but it makes the run loop render every camera on every
    step: the policy's own requests for frames are what keep a VLA's episode fast.)"""
    from strands_robots import Policy

    class Watched(Policy):
        units = getattr(policy, "units", "rad")
        hz = getattr(policy, "hz", None)

        def __init__(self):
            self.last = None

        def __getattr__(self, k):
            return getattr(policy, k)

        def requirements(self):
            return policy.requirements()

        def reset(self):
            if hasattr(policy, "reset"):
                policy.reset()

        def needs_observation(self, *, instruction=None):
            f = getattr(policy, "needs_observation", None)
            return True if f is None else f(instruction=instruction)

        def act(self, obs, *, instruction=None):
            a = policy.act(obs, instruction=instruction)
            if a is not None:
                self.last = a
            on_tick(obs, self.last, getattr(policy, "last_label", None))
            return a

    return Watched()


STALL_JOINT_DEG, STALL_ITEM_M = 1.0, 0.01


def _place_episode(inst, robot_doc, task_doc, make_policy, scene_doc, scene_dir, packages, on_step, trace=None,
                   stall_s=None, visual_level=0.0):
    from .scoring import at_rest, items_in_container, score_manipulation

    t0 = time.time()
    world = World(inst, robot_doc, scene_doc, scene_dir, packages)
    try:
        base = robot_doc["base"]
        rest, tol = base.get("rest_pose_deg") or {}, float(base.get("rest_tolerance_deg", 30))
        score_inst = {**inst, "rest_pose_deg": rest, "rest_tolerance_deg": tol}
        spec = inst["success_spec"]
        policy = make_policy(inst["instruction"], world=world) if _wants_world(make_policy) \
            else make_policy(inst["instruction"])
        req = policy.requirements() if hasattr(policy, "requirements") else None
        wanted = list((getattr(req, "images", None) or {}).keys())
        if wanted or on_step is not None:
            world.add_cameras(wanted or None)
        if visual_level:
            world.randomise_visuals(visual_level, int(inst.get("seed") or 0) * 1000 + int(inst.get("index") or 0))
        settle = float(inst.get("settle_s") or 0.0)
        if settle > 0:                                      # the arm holds its reset pose while the objects settle
            world.sim.step(max(1, int(settle / float(world.sim.backend.model.opt.timestep))))
        done = threading.Event()
        t_start = float(world.sim.time)
        events: list[dict] = trace if trace is not None else []
        events.append({"type": "episode_start", "t": t_start})
        state = {"next": t_start, "start": None, "ref": None, "moved_t": t_start, "stalled": False}

        def sample() -> dict:
            ev = {"type": "objects", "t": float(world.sim.time), "objects": {k: list(v) for k, v in world.objects().items()},
                  "joints_deg": world.joints_deg()}
            events.append(ev)
            return ev

        def stalled(ev: dict) -> bool:
            """Nothing has moved (the arm by a degree, an item by a centimetre) for ``stall_s`` simulated seconds."""
            ref = state["ref"]
            moved = ref is None or any(abs(ev["joints_deg"][j] - ref["joints_deg"][j]) > STALL_JOINT_DEG
                                       for j in ev["joints_deg"]) or any(
                math.dist(ev["objects"][n], ref["objects"][n]) > STALL_ITEM_M for n in ev["objects"])
            if moved:
                state["ref"], state["moved_t"] = ev, ev["t"]
            return ev["t"] - state["moved_t"] >= float(stall_s)

        def on_tick(obs: Any, action: Any, label: Any = None) -> None:
            world.label = label
            if on_step is not None:
                on_step(world, obs, action)
            t = float(world.sim.time)
            if t + 1e-9 < state["next"]:
                return
            state["next"] = t + 1.0 / SAMPLE_HZ
            ev = sample()
            state["start"] = state["start"] or dict(ev["objects"])
            won = len(items_in_container(ev, spec, state["start"])) == len(spec["items"]) and (
                not spec.get("require_rest_pose") or at_rest(ev, rest, tol))
            if won and spec.get("end_on_success", True):
                done.set()
            elif stall_s and not won and stalled(ev):
                state["stalled"] = True
                done.set()

        policy = _watched(policy, on_tick)
        hz = float(getattr(policy, "hz", None) or CONTROL_HZ)
        res = world.arm.run(policy, instruction=inst["instruction"], hz=hz, seconds=float(inst["timeout_s"]),
                            stop_event=done, units="rad")
        sample()
        events.append({"type": "episode_end", "t": float(world.sim.time)})
        v = score_manipulation(events, score_inst)
        v.update(engine="mujoco", wallS=round(time.time() - t0, 1), stoppedBy=getattr(res, "stopped_by", None),
                 endReason="success" if v["success"] else ("timeout" if v.get("timedOut") else "stopped"))
        if state["stalled"] and not v["success"]:
            v.update(endReason="stalled", stalledAfterS=round(state["moved_t"] - t_start, 1),
                     failureReason=f"stalled: nothing moved for {float(stall_s):g} s from t = "
                                   f"{state['moved_t'] - t_start:.0f} s, {v.get('itemsInContainer', 0)}/"
                                   f"{v.get('itemsTotal', len(spec['items']))} items in the {spec['container']}")
        return v
    finally:
        world.close()


def _lift_episode(inst, robot_doc, task_doc, make_policy):
    from strands_robots import Robot, Simulation

    t0 = time.time()
    spec = task_doc["success"]
    sim = Simulation()
    try:
        arm = Robot(str(robot_doc["registry"]), sim=sim, position=(inst["start"]["x"], inst["start"]["y"], 0.0))
        cube = inst["objects"][0]
        obj = sim.add_object("cube", shape="box", position=tuple(cube["xyz"]), size=0.0125, mass=0.03,
                             color=(0.9, 0.2, 0.1, 1))
        policy = make_policy(inst["instruction"])
        judge = LiftJudge(cube["xyz"][2], float(spec["lift_m"]), float(spec["hold_s"]))
        done = {"success": False}

        def stop_when(obs: Any) -> bool:
            done["success"] = judge.update(sim.time, float(obj.pose.position[2]))
            return done["success"]

        res = arm.run(policy, instruction=inst["instruction"], hz=float(getattr(policy, "hz", None) or CONTROL_HZ),
                      seconds=float(inst["timeout_s"]), stop_when=stop_when, units="rad")
        ok = done["success"]
        return {"success": ok, "mode": "manipulation", "engine": "mujoco", "itemsTotal": 1,
                "itemsPeak": 1 if judge.first_t is not None else 0, "peakLiftM": round(judge.peak, 4),
                "durationS": round(judge.first_t, 2) if ok and judge.first_t is not None else None,
                "episodeSimS": round(sim.time, 2), "wallS": round(time.time() - t0, 1), "collisions": 0, "falls": 0,
                "endReason": "success" if ok else "timeout", "stoppedBy": res.stopped_by,
                "failureReason": None if ok else f"timed out with the cube at most {judge.peak * 100:.1f} cm up"}
    finally:
        if hasattr(sim, "close"):
            sim.close()
