"""Turn PhysX sleep off for a robot, on its USD prims (design §5.11). Needs Isaac Sim's pxr (imports inside).

PhysX puts a body that stays still for a moment to sleep, and a new joint drive target set through the tensor API
does not wake it. A quadruped that paused against a step then froze for good: base position and pitch unchanged to
the millimetre for 60 s in the parity gate's terrain walks, for NVIDIA's rough-terrain Go2 and ours.
Isaac Lab's tasks run with sleep off; this authors the same on the robot's articulation root and rigid bodies before
the simulation starts.
"""
from __future__ import annotations


def disable_sleep(stage, root_path: str) -> dict[str, int]:
    """Sleep and stabilisation thresholds 0 on every articulation root and rigid body under ``root_path``."""
    from pxr import PhysxSchema, Usd, UsdPhysics

    n_art = n_body = 0
    root = stage.GetPrimAtPath(root_path)
    for prim in Usd.PrimRange(root):
        if prim.IsInstanceProxy():
            continue
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            api.CreateSleepThresholdAttr().Set(0.0)
            api.CreateStabilizationThresholdAttr().Set(0.0)
            n_art += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            api.CreateSleepThresholdAttr().Set(0.0)
            api.CreateStabilizationThresholdAttr().Set(0.0)
            n_body += 1
    return {"articulations": n_art, "bodies": n_body}
