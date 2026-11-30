"""Robot adapters: the part of a robot that runs on its embedded controller (motor control, locomotion policy).

The control container never sees any of this — it sends /cmd_vel and reads sensors, exactly as it would with a
real robot's driver. Adapters are selected by ``robot.yaml: base.type`` and parameterised only by the package.

All Isaac Sim imports are deferred to methods so the module imports in a plain Python (unit tests).
"""
from __future__ import annotations

import hashlib
import math
import os
import threading
from pathlib import Path

import numpy as np

ROBOT_PRIM = "/World/Robot"


class Command:
    """Latest base velocity command, with a staleness timeout in simulated time (a real motor controller's watchdog)."""

    def __init__(self, timeout_s: float, vmax: float, vymax: float, wmax: float) -> None:
        self._lock = threading.Lock()
        self.timeout_s, self.vmax, self.vymax, self.wmax = timeout_s, vmax, vymax, wmax
        self._v = (0.0, 0.0, 0.0)
        self._stamp = -1e9
        self.estop = False

    def set(self, vx: float, vy: float, wz: float, sim_t: float) -> None:
        clip = lambda x, m: max(-m, min(m, float(x)))  # noqa: E731
        with self._lock:
            self._v = (clip(vx, self.vmax), clip(vy, self.vymax), clip(wz, self.wmax))
            self._stamp = sim_t

    def get(self, sim_t: float) -> tuple[float, float, float]:
        with self._lock:
            if self.estop or sim_t - self._stamp > self.timeout_s:
                return (0.0, 0.0, 0.0)
            return self._v

    def zero(self) -> None:
        with self._lock:
            self._v, self._stamp = (0.0, 0.0, 0.0), -1e9


class Adapter:
    """Common interface. Pose/velocity getters return ground truth and are for the sensor models and the observer
    only; nothing here is published as-is."""

    def __init__(self, robot) -> None:
        self.robot = robot
        b = robot.doc["base"]
        self.command = Command(float(b.get("cmd_timeout_s", 0.5)), float(b.get("max_linear", 0.0)),
                               float(b.get("max_lateral", 0.0)), float(b.get("max_angular", 0.0)))
        self.art = None
        self._teleport: tuple[float, float, float] | None = None
        self._teleport_done = threading.Event()
        self.teleports = 0
        self._ready_after = 0.0
        self.sim_t = 0.0
        self.scene_doc: dict = {}

    # -- lifecycle ---------------------------------------------------------------------------------------------
    def author(self, stage, pose: dict) -> None:  # pragma: no cover - needs Isaac Sim
        raise NotImplementedError

    def on_play(self) -> None:  # pragma: no cover
        raise NotImplementedError

    def physics_step(self, dt: float, sim_t: float) -> None:  # pragma: no cover
        raise NotImplementedError

    def ready(self) -> bool:
        return self.art is not None and self._teleport is None and self.sim_t >= self._ready_after

    # -- plane 2 -----------------------------------------------------------------------------------------------
    def request_teleport(self, x: float, y: float, yaw: float) -> threading.Event:
        """Queue an articulation-aware teleport; applied in the next physics step (main thread)."""
        self._teleport_done.clear()
        self._teleport = (x, y, yaw)
        return self._teleport_done

    # -- ground truth ------------------------------------------------------------------------------------------
    def base_pose(self) -> tuple[np.ndarray, np.ndarray]:
        pos, quat = self.art.get_world_poses()
        return pos.numpy()[0].astype(float), quat.numpy()[0].astype(float)   # xyz, wxyz

    def base_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        lin, ang = self.art.get_velocities()
        return lin.numpy()[0].astype(float), ang.numpy()[0].astype(float)

    def joint_state(self) -> tuple[list[str], np.ndarray, np.ndarray]:
        return list(self.art.dof_names), self.art.get_dof_positions().numpy()[0], self.art.get_dof_velocities().numpy()[0]


class WheeledAdapter(Adapter):
    """Differential / skid-steer motor controller: /cmd_vel -> wheel velocity targets (velocity-mode drives)."""

    def author(self, stage, pose: dict) -> None:  # pragma: no cover - needs Isaac Sim
        from isaacsim.storage.native import get_assets_root_path
        from pxr import Gf, UsdGeom, UsdPhysics

        sim = self.robot.doc["sim"]
        prim = stage.DefinePrim(ROBOT_PRIM, "Xform")
        prim.GetReferences().AddReference(self.robot.usd_reference(get_assets_root_path()))
        xf = UsdGeom.Xformable(prim)
        # keep the asset's own root transform (some assets carry an up-axis/orientation fix-up on their root) and
        # compose the spawn pose on top of it
        ops = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
        q_yaw = Gf.Quatd(math.cos(pose["yaw"] / 2), 0, 0, math.sin(pose["yaw"] / 2))
        q_asset = Gf.Quatd(1, 0, 0, 0)
        orient = ops.get(UsdGeom.XformOp.TypeOrient)
        if orient is not None and orient.Get() is not None:
            q = orient.Get()
            q_asset = Gf.Quatd(q.GetReal(), *q.GetImaginary())
        scale = ops.get(UsdGeom.XformOp.TypeScale)
        scale_v = scale.Get() if scale is not None else None
        xf.ClearXformOpOrder()
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(pose["x"], pose["y"], float(sim["spawn_z"])))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(q_yaw * q_asset)
        if scale_v is not None:
            xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*scale_v))
        self._q_asset = (q_asset.GetReal(), *q_asset.GetImaginary())
        print(f"[sim] asset root orient {self._q_asset} scale {scale_v}", flush=True)
        # velocity-mode wheel drives (stiffness 0), so a stale/zero command brakes the wheels
        b = self.robot.doc["base"]
        joints = set(b["left_joints"]) | set(b["right_joints"])
        for p in stage.Traverse():
            if p.GetName() in joints and p.IsA(UsdPhysics.RevoluteJoint):
                drive = UsdPhysics.DriveAPI.Apply(p, "angular")
                drive.CreateStiffnessAttr(0.0)
                drive.CreateDampingAttr(float(b.get("wheel_damping", 1.0e4)))
                drive.CreateMaxForceAttr(1.0e6)
                drive.CreateTargetVelocityAttr(0.0)

    def on_play(self) -> None:  # pragma: no cover
        from isaacsim.core.experimental.prims import Articulation

        roots = Articulation.fetch_articulation_root_api_prim_paths(ROBOT_PRIM)
        self.art = Articulation(roots[0] if roots and roots[0] else ROBOT_PRIM)
        b = self.robot.doc["base"]
        self._left = self.art.get_dof_indices(b["left_joints"])
        self._right = self.art.get_dof_indices(b["right_joints"])
        self._nl, self._nr = len(b["left_joints"]), len(b["right_joints"])
        self._r = float(b["wheel_radius"])
        self._track = float(b["track_width"]) * float(b.get("slip_factor", 1.0))
        self._ready_after = self.sim_t + 0.5

    def physics_step(self, dt: float, sim_t: float) -> None:  # pragma: no cover
        self.sim_t = sim_t
        if self.art is None:
            return
        if self._teleport is not None:
            x, y, yaw = self._teleport
            z = float(self.robot.doc["sim"]["spawn_z"])
            self.art.set_world_poses(positions=[[x, y, z]], orientations=[[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]])
            self.art.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
            self.art.set_dof_velocities(np.zeros((1, len(self.art.dof_names)), dtype=np.float32))
            self.command.zero()
            self._teleport = None
            self.teleports += 1
            self._last_targets = None
            self._ready_after = sim_t + 0.5
            self._teleport_done.set()
        v, _vy, w = self.command.get(sim_t)
        wl = (v - w * self._track / 2) / self._r
        wr = (v + w * self._track / 2) / self._r
        if (wl, wr) == getattr(self, "_last_targets", None):
            return   # drives hold their target; tensor-API writes are the expensive part of a physics step
        self._last_targets = (wl, wr)
        self.art.set_dof_velocity_targets(np.full((1, self._nl), wl, dtype=np.float32), dof_indices=self._left)
        self.art.set_dof_velocity_targets(np.full((1, self._nr), wr, dtype=np.float32), dof_indices=self._right)


BUNDLE_FILES = ("policy.pt", "env.yaml", "IO_descriptors.yaml")


def model_bundle(packages_dir: Path, name: str) -> tuple[Path, str]:
    """The folder of the run's firmware model (``<packages>/models/<name>``, fetched by the init container: a packaged
    model or where its training job published it) and the SHA-256 of its ``policy.pt``, which the runner needs for
    every TorchScript model. The hash must match the one ``model.yaml`` pinned (``bundle.sha256``), so a bundle that is not
    the one the model was registered with never runs."""
    root = (packages_dir / "models").resolve()
    d = (root / name).resolve()
    if root not in d.parents:
        raise RuntimeError(f"model {name!r} is outside {root}")
    missing = [f for f in BUNDLE_FILES if not (d / f).is_file()]
    if missing:
        raise RuntimeError(f"policy bundle {d} lacks {missing}")
    sha = hashlib.sha256((d / "policy.pt").read_bytes()).hexdigest()
    doc_path = d / "model.yaml"
    if doc_path.is_file():
        import yaml

        want = ((((yaml.safe_load(doc_path.read_text()) or {}).get("bundle") or {}).get("sha256")) or {}).get("policy.pt")
        if want and want != sha:
            raise RuntimeError(f"policy.pt of model {name} has sha256 {sha}, model.yaml pins {want}")
    return d, sha


class LeggedAdapter(Adapter):
    """Quadruped 'firmware': an Isaac Lab-trained locomotion policy that tracks /cmd_vel at physics rate."""

    def author(self, stage, pose: dict) -> None:  # pragma: no cover - needs Isaac Sim
        from isaacsim.robot.policy.examples import RobotPolicyRunner
        import isaacsim.robot.policy.examples as pe

        pol = self.robot.doc["sim"]["policy"]
        spec_fn = getattr(pe, f"get_{pol['spec']}_spec")
        z = float(self.robot.doc["sim"]["spawn_z"])
        self._quat = lambda yaw: [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]  # noqa: E731
        firmware_model = os.environ.get("FIRMWARE_MODEL") == "1" and os.environ.get("MODEL")
        runner_extra: dict = {}
        if firmware_model:
            from robots_sim_contracts.height_scan_runner import needs_height_scan, runner_kwargs
            from isaacsim.robot.policy.examples import PolicyArtifact
            d, sha = model_bundle(Path(os.environ.get("PACKAGES_DIR", "/packages")), firmware_model)
            print(f"[sim] {self.robot.name}: locomotion policy {firmware_model} (policy.pt sha256 {sha[:12]})", flush=True)
            engines = {pol.get("engine", "physx"): PolicyArtifact.from_bundle(str(d), model_sha256=sha)}
            scan = needs_height_scan(d)
            if scan is not None:        # a rough-terrain policy: its height scan, cast on the scene's terrain
                kw = runner_kwargs(d, scan, self._terrain_caster(stage))
                spec = spec_fn(engines=engines, binding=kw.pop("binding"))
                runner_extra.update(kw)
                print(f"[sim] {self.robot.name}: height scan of {scan.width} rays ({scan.scanner.shape[0]} x "
                      f"{scan.scanner.shape[1]}, {scan.scanner.resolution} m) on "
                      f"{'the scene terrain' if self.scene_doc.get('terrain') else 'a flat ground'}", flush=True)
            else:
                spec = spec_fn(engines=engines)
        else:
            spec = spec_fn()
        self.runner = RobotPolicyRunner(spec, prim_path=ROBOT_PRIM, position=[pose["x"], pose["y"], z],
                                        orientation=self._quat(pose["yaw"]), training_engine=pol.get("engine", "physx"),
                                        **runner_extra)
        self.runner.spawn()
        try:
            from robots_sim_contracts.physx_sleep import disable_sleep
            print(f"[sim] {self.robot.name}: PhysX sleep off on {disable_sleep(stage, ROBOT_PRIM)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[sim] {self.robot.name}: could not turn PhysX sleep off: {e!r}", flush=True)
        if self.scene_doc.get("terrain"):
            # on a terrain scene, the training env's startup materials (the feet's friction) on the robot, as Isaac
            # Sim's policy examples apply them; the scene's ground has the training ground's friction (scenegen)
            try:
                print(f"[sim] {self.robot.name}: startup materials applied to "
                      f"{sorted(self.runner.apply_scene_properties())}", flush=True)
            except Exception as e:  # noqa: BLE001 - the robot keeps its asset's materials
                print(f"[sim] {self.robot.name}: startup materials not applied: {e!r}", flush=True)
        self.policy_dt = self.runner.physics_dt
        want = float(self.robot.doc["sim"]["physics_dt"])
        if abs(self.policy_dt - want) > 1e-9:
            raise RuntimeError(f"robot.yaml physics_dt={want} but the policy was trained at {self.policy_dt}")
        self._restart = True
        self._cmd = np.zeros(3, dtype=np.float32)
        self.failed: str | None = None

    def _terrain_caster(self, stage):  # pragma: no cover - needs Isaac Sim
        """Ray casts on the scene's terrain (``scene.yaml`` terrain.features), else on a flat ground at z=0:
        the geometry Isaac Lab's scanner sees (its terrain only, not the robot or the scene's walls)."""
        from robots_sim_contracts.height_scan_runner import WarpMeshCaster, flat_ground
        from robots_sim_contracts.terrain import Terrain

        terrain = Terrain.from_doc(self.scene_doc)
        if terrain is None:
            return WarpMeshCaster(*flat_ground())
        v, f = terrain.mesh()                   # the features the stage's blocks and heightfield are built from
        v2, f2 = flat_ground()                  # the floor around the terrain features
        return WarpMeshCaster(np.vstack([v, v2]), np.vstack([f, f2 + len(v)]))

    def on_play(self) -> None:  # pragma: no cover
        self.art = self.runner.articulation
        # PhysX sleep froze a quadruped that paused against a step (the new joint targets never woke it): off, as in
        # Isaac Sim's policy examples
        try:
            self.art.set_sleep_thresholds([0.0])
            self.art.set_stabilization_thresholds([0.0])
        except Exception as e:  # noqa: BLE001
            print(f"[sim] {self.robot.name}: could not turn articulation sleep off: {e!r}", flush=True)
        self._ready_after = self.sim_t + float(self.robot.doc["base"].get("stand_settle_s", 2.0))

    def physics_step(self, dt: float, sim_t: float) -> None:  # pragma: no cover
        self.sim_t = sim_t
        if self.failed:
            return
        try:
            if self._teleport is not None:
                x, y, yaw = self._teleport
                z = float(self.robot.doc["sim"]["spawn_z"])
                self.art.set_default_state(positions=[[x, y, z]], orientations=[self._quat(yaw)])
                self.command.zero()
                self._restart = True
                self._teleport = None
                self.teleports += 1
                self._ready_after = sim_t + float(self.robot.doc["base"].get("stand_settle_s", 2.0))
                self._teleport_done.set()
            if self._restart:
                self._cmd[:] = 0.0
                self.runner.restart_from_default_state(self._cmd)
                self._restart = False
                return
            v, vy, w = self.command.get(sim_t)
            self._cmd[:] = (v, vy, w)
            self.runner.step(dt, self._cmd)
        except Exception as e:  # noqa: BLE001 - a physics callback must not raise
            self.failed = f"locomotion policy failed: {e!r}"


class JointTrajectoryPlayer:
    """Joint-position trajectory playback: one point per physics step, then hold the last point. A new trajectory
    replaces the one playing (like a servo controller that takes the latest command). Thread-safe: ROS callbacks
    load, the physics callback plays."""

    def __init__(self, n_joints: int, max_points: int) -> None:
        self._lock = threading.Lock()
        self.n, self.max_points = n_joints, max_points
        self._points: np.ndarray | None = None
        self._k = 0
        self.received = 0
        self.rejected = 0

    def load(self, points: np.ndarray) -> bool:
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != self.n or not 0 < len(points) <= self.max_points \
                or not np.all(np.isfinite(points)):
            self.rejected += 1
            return False
        with self._lock:
            self._points, self._k = points, 0
            self.received += 1
        return True

    def clear(self) -> None:
        with self._lock:
            self._points, self._k = None, 0

    def next_target(self) -> np.ndarray | None:
        """The target for this physics step, or None while nothing new is to be applied (hold)."""
        with self._lock:
            if self._points is None or self._k >= len(self._points):
                return None
            q = self._points[self._k]
            self._k += 1
            return q

    @property
    def playing(self) -> bool:
        with self._lock:
            return self._points is not None and self._k < len(self._points)


class ArmAdapter(Adapter):
    """Fixed-base arm 'servo controllers': joint-position drives tracking a joint trajectory point per physics step.

    Plane 2's robot reset (SetEntityState / ResetSimulation on 'robot') puts the joints back at
    base.init_joint_positions; the base never moves. The gripper's effort limit follows the nearest tracked object's
    mass (base.gripper_effort_per_kg), as in LeIsaac.
    """

    def __init__(self, robot) -> None:
        super().__init__(robot)
        b = robot.doc["base"]
        self.joints = list(b["joints"])
        self.init_q = np.array(b["init_joint_positions"], dtype=np.float32)
        self.player = JointTrajectoryPlayer(len(self.joints), int(b.get("trajectory_max_points", 400)))
        self.objects = None                  # sim_app.objects.TrackedObjects, set by bringup (gripper effort rule)
        self.failed: str | None = None
        self._effort_every = 6
        self._steps = 0
        self._gripper_effort = None
        self.root_path = ROBOT_PRIM
        # benchmark mode (base.pause_between_trajectories): the simulation pauses between the end of one
        # trajectory and the arrival of the next, as LeIsaac's evaluation pauses while the policy infers
        # LOCKSTEP=1 (run parameter): the same, for any arm; the episode no longer depends on how long the policy takes
        # to answer (one step of simulated time per action), and the wait for it is long enough for a slow model
        lockstep = os.environ.get("LOCKSTEP") == "1"
        self.pause_between = lockstep or bool(b.get("pause_between_trajectories", False))
        self.max_pause_wall_s = float(os.environ.get("LOCKSTEP_MAX_WAIT_S", 120.0)) if lockstep \
            else float(b.get("max_pause_wall_s", 10.0))
        self.traj_done_t: float | None = None
        self._was_playing = False

    def set_start_pose(self, q_rad) -> None:
        """The joints at every reset (``packages.arm_start_pose``: the robot's init pose with the task's on top)."""
        q = np.array(q_rad, dtype=np.float32)
        if q.shape != self.init_q.shape:
            raise ValueError(f"start pose has {q.size} joints, the arm {self.init_q.size}")
        if not np.allclose(q, self.init_q):
            print(f"[sim] arm start pose from the task: {np.round(q, 3).tolist()} rad", flush=True)
        self.init_q = q

    def author(self, stage, pose: dict) -> None:  # pragma: no cover - needs Isaac Sim
        from isaacsim.storage.native import get_assets_root_path
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

        sim = self.robot.doc["sim"]
        prim = stage.DefinePrim(ROBOT_PRIM, "Xform")
        prim.GetReferences().AddReference(self.robot.usd_reference(get_assets_root_path()))
        xf = UsdGeom.Xformable(prim)
        ops = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
        scale = ops.get(UsdGeom.XformOp.TypeScale)
        scale_v = scale.Get() if scale is not None else None
        xf.ClearXformOpOrder()
        z = float(pose.get("z", sim.get("spawn_z", 0.0)))
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(pose["x"], pose["y"], z))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(math.cos(pose["yaw"] / 2), 0, 0, math.sin(pose["yaw"] / 2)))
        if scale_v is not None:
            xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*scale_v))
        art_cfg = sim.get("articulation") or {}
        roots = [p for p in stage.Traverse() if str(p.GetPath()).startswith(ROBOT_PRIM + "/") or p.GetPath() == prim.GetPath()]
        root = next((p for p in roots if p.HasAPI(UsdPhysics.ArticulationRootAPI)), None)
        if root is None:
            raise RuntimeError(f"robot {self.robot.name}: no ArticulationRootAPI in {sim['usd']}")
        base_link = stage.GetPrimAtPath(f"{ROBOT_PRIM}/{sim['base_link_prim']}")
        if art_cfg.get("fix_root_link", True):
            # Fixed base: a fixed joint from the world to the root link, defined UNDER the root link, with the
            # articulation root API moved up to the robot prim (Isaac Lab's fix_root_link layout). Measured in Isaac
            # Sim 6.2: the same joint defined beside the link (at /World/Robot/root_joint) is not taken as the
            # articulation's root joint, and the "fixed" base floats away from its mount.
            has_fixed = any(p.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets()
                            for p in roots)
            if not has_fixed:
                j = UsdPhysics.FixedJoint.Define(stage, f"{base_link.GetPath()}/root_joint")
                j.CreateBody1Rel().SetTargets([base_link.GetPath()])
                j.CreateLocalPos0Attr(Gf.Vec3f(pose["x"], pose["y"], z))
                j.CreateLocalRot0Attr(Gf.Quatf(math.cos(pose["yaw"] / 2), 0, 0, math.sin(pose["yaw"] / 2)))
                j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
                j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
            if root.GetPath() != prim.GetPath():
                root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                if root.HasAPI(PhysxSchema.PhysxArticulationAPI):
                    root.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
                UsdPhysics.ArticulationRootAPI.Apply(prim)
                root = prim
        px = PhysxSchema.PhysxArticulationAPI.Apply(root)
        px.CreateEnabledSelfCollisionsAttr(bool(art_cfg.get("self_collisions", True)))
        px.CreateSolverPositionIterationCountAttr(int(art_cfg.get("solver_position_iterations", 4)))
        px.CreateSolverVelocityIterationCountAttr(int(art_cfg.get("solver_velocity_iterations", 4)))
        self.root_path = str(root.GetPath())
        # position drives on every listed joint (gains are written in SI units through the tensor API at play)
        for p in roots:
            if p.GetName() in self.joints and p.IsA(UsdPhysics.RevoluteJoint):
                drive = UsdPhysics.DriveAPI.Apply(p, "angular")
                drive.CreateTypeAttr("force")
                drive.CreateTargetPositionAttr(0.0)
        print(f"[sim] arm {self.robot.name}: articulation root {self.root_path}, fixed base at "
              f"({pose['x']:.3f}, {pose['y']:.3f}, {z:.3f}) yaw {pose['yaw']:.3f}", flush=True)

    def on_play(self) -> None:  # pragma: no cover
        from isaacsim.core.experimental.prims import Articulation

        self.art = Articulation(self.root_path)
        names = list(self.art.dof_names)
        missing = [j for j in self.joints if j not in names]
        if missing:
            self.failed = f"joints {missing} not in the articulation (has {names})"
            return
        self._idx = self.art.get_dof_indices(self.joints)
        d = self.robot.doc["base"]["drive"]
        n = len(self.joints)
        self.art.set_dof_gains(stiffnesses=np.full((1, n), float(d["stiffness"]), dtype=np.float32),
                               dampings=np.full((1, n), float(d["damping"]), dtype=np.float32), dof_indices=self._idx)
        self.art.set_dof_max_efforts(np.full((1, n), float(d["max_effort"]), dtype=np.float32), dof_indices=self._idx)
        self.art.set_dof_max_velocities(np.full((1, n), float(d["max_velocity"]), dtype=np.float32), dof_indices=self._idx)
        g = self.joints.index(self.robot.doc["base"]["gripper_joint"])
        self._gripper_dof = self.art.get_dof_indices([self.joints[g]])
        self._reset_joints()
        self._ready_after = self.sim_t + 0.5
        print(f"[sim] arm dofs {names}; gains {[a.numpy().round(3).tolist() for a in self.art.get_dof_gains()]}", flush=True)

    def _reset_joints(self) -> None:  # pragma: no cover
        q = self.init_q[None]
        self.art.set_dof_positions(q, dof_indices=self._idx)
        self.art.set_dof_velocities(np.zeros_like(q), dof_indices=self._idx)
        self.art.set_dof_position_targets(q, dof_indices=self._idx)
        self.player.clear()
        self.traj_done_t, self._was_playing = None, False

    def should_pause(self, last_image_t: float) -> bool:
        """Benchmark mode: the last trajectory has been played and a camera frame of the result is out."""
        return (self.pause_between and self.traj_done_t is not None and last_image_t >= self.traj_done_t
                and not self.player.playing)

    def set_trajectory(self, names: list[str], points: list[list[float]]) -> bool:
        """From the ROS driver: reorder to base.joints and queue (rejects unknown or missing joints)."""
        if self.command.estop:
            return False
        try:
            order = [list(names).index(j) for j in self.joints]
            pts = np.asarray(points, dtype=np.float32)
        except ValueError:
            self.player.rejected += 1
            return False
        return self.player.load(pts[:, order] if pts.ndim == 2 else pts)

    def physics_step(self, dt: float, sim_t: float) -> None:  # pragma: no cover
        self.sim_t = sim_t
        if self.art is None or self.failed:
            return
        try:
            if self._teleport is not None:
                self._reset_joints()
                self._teleport = None
                self.teleports += 1
                self._ready_after = sim_t + 0.5
                self._teleport_done.set()
                return
            if self.command.estop:
                self.player.clear()
            q = self.player.next_target()
            if q is not None:
                self.art.set_dof_position_targets(q[None], dof_indices=self._idx)
                self._was_playing, self.traj_done_t = True, None
            elif self._was_playing:
                self._was_playing, self.traj_done_t = False, sim_t
            self._steps += 1
            if self.objects is not None and self._steps % self._effort_every == 0:
                self._gripper_effort_rule()
        except Exception as e:  # noqa: BLE001 - a physics callback must not raise
            self.failed = f"arm adapter failed: {e!r}"

    def _gripper_effort_rule(self) -> None:  # pragma: no cover
        per_kg = self.robot.doc["base"].get("gripper_effort_per_kg")
        if not per_kg:
            return
        jaw = self.link_position(self.robot.doc["base"].get("effort_link", "jaw"))
        near = self.objects.nearest(jaw)
        if near is None:
            return
        effort = float(near["mass"]) * float(per_kg)
        if self._gripper_effort is None or abs(effort - self._gripper_effort) > 0.1:
            self.art.set_dof_max_efforts(np.array([[effort]], dtype=np.float32), dof_indices=self._gripper_dof)
            self._gripper_effort = effort

    def link_position(self, link: str) -> np.ndarray:  # pragma: no cover
        from isaacsim.core.experimental.prims import RigidPrim

        if not hasattr(self, "_links"):
            self._links = {}
        if link not in self._links:
            self._links[link] = RigidPrim(f"{ROBOT_PRIM}/{link}")
        pos, _ = self._links[link].get_world_poses()
        return pos.numpy()[0].astype(float)

    def joint_state(self) -> tuple[list[str], np.ndarray, np.ndarray]:
        q = self.art.get_dof_positions().numpy()[0]
        v = self.art.get_dof_velocities().numpy()[0]
        names = list(self.art.dof_names)
        return names, q, v


def make_adapter(robot) -> Adapter:
    return {"wheeled": WheeledAdapter, "legged": LeggedAdapter, "arm": ArmAdapter}[robot.doc["base"]["type"]](robot)
