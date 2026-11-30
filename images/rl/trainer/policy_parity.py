"""Sim-to-sim parity check of a locomotion policy bundle against Isaac Sim's bundled policy (design §5.11).

Run with Isaac Sim's Python, headless:

    /isaac-sim/python.sh images/rl/trainer/policy_parity.py <bundle dir> [out.json] [--spec spot|go2|h1|anymal]
        [--spawn-z 0.65] [--fall-z 0.30] [--max-linear 0.8] [--max-angular 1.0] [--scene <scene package dir>]

The training job runs it before it registers a locomotion policy (rl_job.py: the parity gate; the values come from the
robot package's robot.yaml). For each policy (``bundled``, then ``bundle``) on a flat ground plane it spawns the robot through ``RobotPolicyRunner``,
lets it stand for 2 s, then plays the same command schedule and records the base's planar velocity (world frame,
rotated into the body frame) and height at 50 Hz. Reports per-segment mean tracking error and falls.

A pass means: the bundle binds and runs in the same runner the robots-sim simulator uses, never falls, and tracks
each command at least as well as the bundled policy plus a margin (``TOL_MPS``). Exit 0 on pass.

A rough-terrain bundle (its policy observes Isaac Lab's height scan) runs with robots-sim's height scan
(``robots_sim_contracts.height_scan_runner``): on the flat plane as above (the gate), then on the terrain of
``--scene`` (a scene package with a ``terrain``): three walks from its first spawn to its ``far_end`` location with a
heading hold, for the bundle and the bundled flat policy, reported as ``terrain_bundle`` / ``terrain_bundled``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
import time

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
import isaacsim.robot.policy.examples as pe  # noqa: E402
from isaacsim.robot.policy.examples import PolicyArtifact, RobotPolicyRunner  # noqa: E402

TOL_MPS = 0.15


def opt(name: str, default: str) -> str:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


SPEC = opt("--spec", "spot")
SCENE = opt("--scene", "")
SPAWN_Z = float(opt("--spawn-z", "0.65"))
FALL_Z = float(opt("--fall-z", "0.30"))
VMAX, WMAX = float(opt("--max-linear", "0.8")), float(opt("--max-angular", "1.0"))
# (seconds, vx, vy, wz): within the Nav2 range of the robot package (base.max_linear, base.max_angular)
SCHEDULE = [
    (2.0, 0.0, 0.0, 0.0),
    (4.0, round(0.6 * VMAX, 3), 0.0, 0.0),
    (4.0, VMAX, 0.0, 0.0),
    (4.0, 0.0, 0.0, round(0.8 * WMAX, 3)),
    (4.0, round(0.5 * VMAX, 3), 0.0, round(-0.5 * WMAX, 3)),
    # small commands, as Nav2 sends them when it starts a turn or creeps up to a goal: a policy with a deadband stands
    # still here (NVIDIA's Go2 at 0.15 rad/s held Nav2's rotate-to-heading for minutes, design §12, R7-R8)
    (4.0, 0.0, 0.0, round(0.2 * WMAX, 3)),
    (4.0, round(0.2 * VMAX, 3), 0.0, 0.0),
    (3.0, 0.0, 0.0, 0.0),
]
get_spec = getattr(pe, f"get_{SPEC}_spec")


def rpy(q) -> tuple[float, float, float]:
    w, x, y, z = (float(v) for v in q)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return roll, pitch, math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def add_terrain(features: list[dict], material: dict):
    """The scene's terrain as a static triangle-mesh collider with the scene's ground material on it and on the
    ground plane, as scenegen writes the stage (vertices, faces returned)."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, Vt
    from robots_sim_contracts.terrain import Terrain

    terrain = Terrain(features)
    stage = omni.usd.get_context().get_stage()
    colliders = []
    fv, ff = terrain.mesh(blocks=False)            # the heightfields: one triangle mesh
    if len(ff):
        m = UsdGeom.Mesh.Define(stage, "/World/Terrain")
        m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in fv]))
        m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(ff)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in ff.reshape(-1)]))
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr().Set("none")
        colliders.append(m.GetPrim())
    for i, (cx, cy, sx, sy, sz, _) in enumerate(terrain.boxes()):   # the blocks: solid boxes, as scenegen writes them
        c = UsdGeom.Cube.Define(stage, f"/World/TerrainBlocks/Block{i:03d}")
        c.CreateSizeAttr(1.0)
        c.AddTranslateOp().Set(Gf.Vec3d(cx, cy, sz / 2))
        c.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        colliders.append(c.GetPrim())
    v, f = terrain.mesh()                           # all of it, for the height scan
    mat = UsdShade.Material.Define(stage, "/World/GroundMaterial")
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr().Set(float(material.get("static_friction", 1.0)))
    api.CreateDynamicFrictionAttr().Set(float(material.get("dynamic_friction", 1.0)))
    api.CreateRestitutionAttr().Set(float(material.get("restitution", 0.0)))
    for prim in colliders + [p for p in stage.Traverse()
                                 if p.HasAPI(UsdPhysics.CollisionAPI) and "GroundPlane" in str(p.GetPath())]:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                                                     materialPurpose="physics")
    return v, f


def drives(art) -> dict:
    """The robot's joint drives as the runner left them: gains, effort and velocity limits."""
    out = {}
    for name, fn in (("gains", "get_dof_gains"), ("max_efforts", "get_dof_max_efforts"),
                     ("max_velocities", "get_dof_max_velocities")):
        try:
            v = getattr(art, fn)()
            v = v if isinstance(v, tuple) else (v,)
            out[name] = [np.round(np.asarray(a.numpy() if hasattr(a, "numpy") else a).reshape(-1)[:3], 3).tolist()
                         for a in v]
        except Exception as e:  # noqa: BLE001
            out[name] = repr(e)[:120]
    return out


def sleep_off_usd() -> dict:
    from robots_sim_contracts.physx_sleep import disable_sleep

    try:
        return disable_sleep(omni.usd.get_context().get_stage(), "/World/Robot")
    except Exception as e:  # noqa: BLE001 - reported in the walk's result
        return {"error": repr(e)[:200]}


def no_sleep(art) -> None:
    """PhysX puts a still articulation to sleep and new joint targets do not wake it: a quadruped that paused against
    a step froze there for good (measured: x, z and pitch unchanged to the millimetre for 60 s). Isaac Sim's policy
    examples turn sleep and stabilisation off the same way."""
    try:
        art.set_sleep_thresholds([0.0])
        art.set_stabilization_thresholds([0.0])
    except Exception as e:  # noqa: BLE001
        print(f"[parity] could not turn articulation sleep off: {e!r}", flush=True)


def startup_materials(runner) -> list[str]:
    """The training env's startup material events (the robot's feet friction) applied to the spawned robot, as
    Isaac Sim's policy examples do; [] when the env config has none."""
    try:
        return sorted(runner.apply_scene_properties())
    except Exception as e:  # noqa: BLE001 - reported, the walk runs with the asset's materials
        print(f"[parity] startup materials not applied: {e!r}", flush=True)
        return []


def scan_extra(bundle: str | None, terrain=None) -> tuple[dict, dict]:
    """(spec overrides, runner kwargs) for a bundle whose policy observes a height scan; ({}, {}) otherwise."""
    if not bundle:
        return {}, {}
    from robots_sim_contracts.height_scan_runner import WarpMeshCaster, flat_ground, needs_height_scan, runner_kwargs

    term = needs_height_scan(bundle)
    if term is None:
        return {}, {}
    v, f = flat_ground()
    if terrain is not None:
        tv, tf = terrain
        v, f = np.vstack([tv, v]), np.vstack([tf, f + len(tv)])
    kw = runner_kwargs(bundle, term, WarpMeshCaster(v, f))
    return {"binding": kw.pop("binding")}, kw


def run(spec, label: str, runner_kw: dict | None = None) -> dict:
    omni.usd.get_context().new_stage()
    world = World(physics_dt=0.005, rendering_dt=0.02, stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    runner = RobotPolicyRunner(spec, prim_path="/World/Robot", position=[0.0, 0.0, SPAWN_Z], orientation=[1, 0, 0, 0],
                               **(runner_kw or {}))
    runner.spawn()                                   # resolves the env config: physics_dt is known only after this
    sleep_off_usd()
    world.set_simulation_dt(physics_dt=runner.physics_dt, rendering_dt=max(runner.physics_dt, 0.02))
    world.reset()
    runner.restart_from_default_state(np.zeros(3, dtype=np.float32))
    art = runner.articulation
    no_sleep(art)
    dt = runner.physics_dt
    out = {"label": label, "physics_dt": dt, "segments": [], "fell": False}
    for secs, vx, vy, wz in SCHEDULE:
        cmd = np.array([vx, vy, wz], dtype=np.float32)
        samples = []
        n = int(round(secs / dt))
        for i in range(n):
            runner.step(dt, cmd)
            world.step(render=False)
            if i % int(round(0.02 / dt)) == 0:
                pos, quat = (a.numpy().reshape(-1) for a in art.get_world_poses())   # experimental API: warp arrays
                lin, ang = (a.numpy().reshape(-1) for a in art.get_velocities())
                yaw = yaw_of(quat)
                bx = math.cos(yaw) * lin[0] + math.sin(yaw) * lin[1]
                by = -math.sin(yaw) * lin[0] + math.cos(yaw) * lin[1]
                samples.append((bx, by, float(ang[2]), float(pos[2])))
                if pos[2] < FALL_Z:
                    out["fell"] = True
        s = np.array(samples[len(samples) // 2:])  # second half: after the transient
        out["segments"].append({"cmd": [vx, vy, wz], "mean": s[:, :3].mean(0).round(3).tolist(),
                                "err": float(np.abs(s[:, :3].mean(0) - [vx, vy, wz]).max().round(3)),
                                "min_z": float(np.min(np.array(samples)[:, 3]).round(3))})
    runner.close()
    world.clear_instance()
    return out


TERRAIN_WALKS_Y = (0.0, -1.0, 1.0)      # lateral offsets of the walks across the terrain (all its bands span them)


def run_terrain(spec, label: str, scene: dict, bundle: str | None, dy: float = 0.0) -> dict:
    """Walk the scene's terrain from its first spawn (shifted ``dy`` sideways) to ``far_end`` at 0.5 x the robot's
    speed, holding the heading and the line (as Nav2 would on a straight corridor). Reports progress and falls
    (height above the ground under the base)."""
    from robots_sim_contracts.terrain import Terrain

    omni.usd.get_context().new_stage()
    world = World(physics_dt=0.005, rendering_dt=0.02, stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    feats = scene["terrain"]["features"]
    mesh = add_terrain(feats, scene["terrain"].get("material") or {})
    ground = Terrain(feats)
    over, kw = scan_extra(bundle, mesh)
    providers: list = []                  # the run's height-scan provider, for the trace
    if "task_state_provider" in kw:
        make = kw["task_state_provider"]
        kw["task_state_provider"] = lambda robot: providers.append(make(robot)) or providers[-1]
    start = dict(next(iter(scene["spawns"].values())))
    start["y"] = float(start["y"]) + dy
    goal = scene["locations"]["far_end"]
    runner = RobotPolicyRunner(dataclasses.replace(spec, **over) if over else spec, prim_path="/World/Robot",
                               position=[start["x"], start["y"], SPAWN_Z], orientation=[1, 0, 0, 0], **kw)
    runner.spawn()
    sleep = sleep_off_usd()
    materials = startup_materials(runner)
    world.set_simulation_dt(physics_dt=runner.physics_dt, rendering_dt=max(runner.physics_dt, 0.02))
    world.reset()
    runner.restart_from_default_state(np.zeros(3, dtype=np.float32))
    art, dt = runner.articulation, runner.physics_dt
    no_sleep(art)
    v = 0.5 * VMAX
    limit_s = 2.0 + 2.0 * abs(goal["x"] - start["x"]) / v
    out = {"label": label, "y0": round(start["y"], 2), "fell": False, "reached": False, "max_x": start["x"],
           "min_clearance": None, "materials": materials, "sleep_off": sleep, "drives": drives(art)}
    t, cmd = 0.0, np.zeros(3, dtype=np.float32)
    while t < limit_s:
        runner.step(dt, cmd)
        world.step(render=False)
        t += dt
        pos, quat = (a.numpy().reshape(-1) for a in art.get_world_poses())
        yaw = yaw_of(quat)
        cmd[:] = (0.0, 0.0, 0.0) if t < 2.0 else (v, 0.0, float(np.clip(-1.5 * yaw - 0.5 * (pos[1] - start["y"]),
                                                                          -0.5 * WMAX, 0.5 * WMAX)))
        clear = float(pos[2]) - ground.height_at(float(pos[0]), float(pos[1]))
        if int(round(t / dt)) % int(round(1.0 / dt)) == 0:      # once a simulated second: where it is, what it sees
            _, pitch, _ = rpy(quat)
            row = {"t": round(t, 1), "x": round(float(pos[0]), 2), "y": round(float(pos[1]), 2),
                   "z": round(float(pos[2]), 3), "pitch": round(pitch, 2), "clear": round(clear, 3)}
            scan = providers[0].last if providers and providers[0].last is not None else None
            if scan is not None:
                g = np.clip(np.asarray(scan, dtype=float).reshape(11, 17), -1.0, 1.0)
                row["scan_ahead"] = round(float(g[:, 12:].mean()), 3)      # x > +0.3 m in the robot's frame
                row["scan_under"] = round(float(g[:, 6:11].mean()), 3)
            try:                                   # how far the joints are from their targets (a saturated drive)
                q = np.asarray(art.get_dof_positions().numpy()).reshape(-1)
                qt = np.asarray(art.get_dof_position_targets().numpy()).reshape(-1)
                row["target_err_max"] = round(float(np.abs(qt - q).max()), 3)
            except Exception:  # noqa: BLE001
                pass
            out.setdefault("trace", []).append(row)
        out["min_clearance"] = round(clear if out["min_clearance"] is None else min(out["min_clearance"], clear), 3)
        out["max_x"] = round(max(out["max_x"], float(pos[0])), 2)
        if clear < FALL_Z:
            out.update(fell=True, fell_at=[round(float(pos[0]), 2), round(float(pos[1]), 2)], fell_t=round(t, 2))
            break
        if pos[0] >= goal["x"] - 0.75:
            out.update(reached=True, reached_t=round(t, 2))
            break
    runner.close()
    world.clear_instance()
    return out


def summarise(walks: list[dict]) -> dict:
    """The walks of one policy: it crossed if most walks reached the far end and none fell."""
    n_reached = sum(1 for w in walks if w["reached"])
    falls = [w["fell_at"] for w in walks if w["fell"]]
    best = max(walks, key=lambda w: w["max_x"])
    return {"label": walks[0]["label"], "walks": walks, "reached_walks": n_reached, "of": len(walks),
            "reached": n_reached * 2 > len(walks) and not falls, "fell": bool(falls),
            **({"fell_at": falls[0]} if falls else {}), "max_x": best["max_x"],
            "min_clearance": min(w["min_clearance"] for w in walks if w["min_clearance"] is not None),
            **({"reached_t": min(w["reached_t"] for w in walks if w["reached"])} if n_reached else {})}


def main() -> int:
    bundle = sys.argv[1]
    sha = hashlib.sha256(open(f"{bundle}/policy.pt", "rb").read()).hexdigest()
    t0 = time.time()
    res = {"bundled": run(get_spec(), "bundled")}
    engines = {"physx": PolicyArtifact.from_bundle(bundle, model_sha256=sha)}
    scan = None
    try:
        over, kw = scan_extra(bundle)
        scan = bool(over)
        res["bundle"] = run(get_spec(engines=engines, **over), "bundle", kw)
    except Exception as e:  # noqa: BLE001 - report the binding error as the result
        res["bundle"] = {"error": repr(e)}
    ok = "error" not in res["bundle"] and not res["bundle"]["fell"] and all(
        b["err"] <= a["err"] + TOL_MPS for a, b in zip(res["bundled"]["segments"], res["bundle"]["segments"]))
    if scan and SCENE:
        # three walks per policy: one walk over steps is a coin toss for a policy that stalls at an edge now and then
        # (NVIDIA's rough Go2 crossed once and stalled at the first step once)
        scene = json.loads(open(f"{SCENE}/scene.yaml").read())
        res["terrain_bundled"] = summarise([run_terrain(get_spec(), "bundled", scene, None, dy) for dy in TERRAIN_WALKS_Y])
        try:
            res["terrain_bundle"] = summarise([run_terrain(get_spec(engines=engines), "bundle", scene, bundle, dy)
                                               for dy in TERRAIN_WALKS_Y])
        except Exception as e:  # noqa: BLE001
            res["terrain_bundle"] = {"error": repr(e)}
        tb = res["terrain_bundle"]
        # measured, not gated: in Isaac Sim's runner both rough policies (NVIDIA's and ours) cross the course in some
        # walks and jam a leg against a step edge in others (drive at its effort limit, 2 rad from its target, the
        # robot still), so a crossing rule would keep every rough policy off the robot. The fleet suite
        # measures success and falls over many episodes; the gate keeps the flat-plane checks
        res["terrain_ok"] = "error" not in tb and bool(tb.get("reached"))
        res["scene"] = scene.get("name")
    elif scan:
        res["terrain_bundle"] = {"error": "a height-scan policy needs --scene (a scene package with a terrain)"}
        ok = False
    res.update(ok=ok, tolerance_mps=TOL_MPS, wall_s=round(time.time() - t0, 1), policy_sha256=sha, spec=SPEC,
               fell_bundle=bool(res["bundle"].get("fell")), schedule=SCHEDULE)
    text = json.dumps(res, indent=1)
    print("[parity]", text, flush=True)
    if len(sys.argv) > 2 and not sys.argv[2].startswith("--"):
        open(sys.argv[2], "w").write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    import os
    import traceback
    rc = 1
    try:
        rc = main()
    except BaseException:  # noqa: BLE001 - SimulationApp.close() ends the process: report before it
        tb = traceback.format_exc()
        print("[parity] FAILED\n" + tb, flush=True)
        if len(sys.argv) > 2 and not sys.argv[2].startswith("--"):
            open(sys.argv[2], "w").write(json.dumps({"ok": False, "traceback": tb}))
    finally:
        sys.stdout.flush()
        os._exit(rc)  # app.close() can hang or swallow the exit code; the job only needs the result file
