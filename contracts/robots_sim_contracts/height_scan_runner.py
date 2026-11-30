"""Run a rough-terrain policy (one that observes Isaac Lab's ``height_scan``) in Isaac Sim's ``RobotPolicyRunner``
(design §5.11). Used by the simulator's legged adapter and by the training job's parity gate; needs Isaac Sim (imports
are inside the functions, so the module loads anywhere).

Isaac Sim 6.2's runner derives a policy's observation from its IO descriptor and knows no height scan, so:

- the **binding** is the descriptor's, with the scan inserted where env.yaml has it, as the runner's passthrough
  task-context term (``task_joint_pos`` on the ``height_scan`` reference: the value is read from the task context and
  the term's clip and scale are applied, which is Isaac Lab's processing of the scan);
- the **task-state provider** casts the scanner's rays (``height_scan``) against the terrain mesh with Warp, as Isaac
  Lab's ``RayCaster`` does against its terrain mesh only (never the robot), and puts the values in the context.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import height_scan as hs


def needs_height_scan(bundle: Path) -> hs.HeightScanTerm | None:
    from .policy_bundle import load_env

    return hs.height_scan_term(load_env(Path(bundle) / "env.yaml"))


def binding_hook(bundle: Path, term: hs.HeightScanTerm):
    """The spec's ``binding`` callable: the IO descriptor's terms plus the scan at its env.yaml position."""
    import yaml
    from isaacsim.robot.policy.examples.binding import PolicyBinding, Term, derive_binding

    desc = yaml.safe_load((Path(bundle) / "IO_descriptors.yaml").read_text())
    records = [r for r in desc["observations"]["policy"]
               if not str(r.get("full_path") or "").endswith(".height_scan") and r.get("name") != "height_scan"]
    want = [n for i, n in enumerate(term.funcs) if i != term.index]
    have = [str(r.get("full_path")) for r in records]
    if have != want:
        raise ValueError(f"{bundle}: IO descriptor terms {have} are not env.yaml's policy terms {want} (without the scan)")

    def binding(env_config) -> "PolicyBinding":
        base = derive_binding({**desc, "observations": {**desc["observations"], "policy": records}})
        obs = list(base.observation_terms)
        obs.insert(term.index, Term(semantic="task_joint_pos", width=term.width, task_refs=(hs.CONTEXT_REF,),
                                    clip=term.clip, scale=term.scale))
        return PolicyBinding(observation_terms=tuple(obs), action_terms=base.action_terms)

    return binding


class WarpMeshCaster:
    """Vertical-ray casts against one static triangle mesh (the scene's terrain), on the GPU when there is one."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        import warp as wp

        wp.init()
        self.wp = wp
        self.device = "cuda:0" if wp.is_cuda_available() else "cpu"
        self.mesh = wp.Mesh(points=wp.array(np.asarray(vertices, np.float32), dtype=wp.vec3, device=self.device),
                            indices=wp.array(np.asarray(faces, np.int32).reshape(-1), dtype=wp.int32, device=self.device))

        @wp.kernel
        def _cast(mesh: wp.uint64, starts: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), max_d: float,
                  out: wp.array(dtype=float)):
            i = wp.tid()
            q = wp.mesh_query_ray(mesh, starts[i], dirs[i], max_d)
            if q.result:
                out[i] = starts[i][2] + dirs[i][2] * q.t
            else:
                out[i] = wp.inf

        self._kernel = _cast

    def __call__(self, starts: np.ndarray, dirs: np.ndarray, max_distance: float) -> np.ndarray:
        wp = self.wp
        s = wp.array(np.asarray(starts, np.float32), dtype=wp.vec3, device=self.device)
        d = wp.array(np.asarray(dirs, np.float32), dtype=wp.vec3, device=self.device)
        out = wp.zeros(len(starts), dtype=float, device=self.device)
        wp.launch(self._kernel, dim=len(starts), inputs=[self.mesh.id, s, d, float(min(max_distance, 1e6)), out],
                  device=self.device)
        return out.numpy().astype(np.float64)


def flat_ground() -> tuple[np.ndarray, np.ndarray]:
    """A 200 x 200 m plane at z = 0 (two triangles): the terrain of a scene without one."""
    v = np.array([[-100, -100, 0], [100, -100, 0], [100, 100, 0], [-100, 100, 0]], dtype=np.float64)
    return v, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)


class HeightScanProvider:
    """The runner's task-state provider: the scan of the robot's base, in the context the binding reads."""

    def __init__(self, robot, scanner: hs.HeightScanner) -> None:
        self.robot, self.scanner = robot, scanner
        self.last: np.ndarray | None = None

    def reset(self) -> None:
        self.last = None

    def read(self) -> dict:
        pos, quat = (np.asarray(a.numpy() if hasattr(a, "numpy") else a, dtype=np.float64).reshape(-1)
                     for a in self.robot.get_world_poses())
        self.last = self.scanner.read(pos[:3], quat[:4])
        return {hs.CONTEXT_KEY: self.last}


def runner_kwargs(bundle: Path, term: hs.HeightScanTerm, caster) -> dict:
    """What to add to a spec (``binding``) and to ``RobotPolicyRunner`` (``task_state_provider``)."""
    scanner = hs.HeightScanner(term, caster)
    return {"binding": binding_hook(bundle, term),
            "task_state_provider": lambda robot: HeightScanProvider(robot, scanner)}
