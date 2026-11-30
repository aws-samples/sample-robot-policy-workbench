"""A scripted pick-and-place expert with privileged state (the MuJoCo world's true object poses).

For each item not yet in the container, farthest from it first: open the jaws above the item, lower the grasp point to
the item's centre with the jaws pointing down, close, lift, carry over the container, lower, release. When every item
is in, go to the robot's rest pose (the task requires it). Inverse kinematics on the arm's own MJCF (the episode's arm
model): damped least squares on the four positioning joints for the grasp point and the jaws' direction, from several
starts. The approach above an item is corrected for the arm's sag under gravity (its soft position drives) by the
measured tool point (forward kinematics of the measured joints); the final descent is not, so the jaws do not chase an
item they are already touching. A failed grasp is retried from the item's new pose until the episode's timeout.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from strands_robots import Observation, Policy

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ITEM_RADIUS_M = 0.0265           # the orange's radius: its origin is its bottom (scene.yaml)


class ArmIK:
    """Inverse kinematics of the grasp point (``grasp_point`` in the gripper body) on the arm's MJCF at its spawn."""

    def __init__(self, mjcf: str, base_xyz, base_quat_wxyz, grasp_point, body: str = "gripper"):
        spec = mujoco.MjSpec.from_file(mjcf)
        for g in [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]:
            spec.delete(g)
        root = spec.worldbody.bodies[0]
        root.pos, root.quat = list(base_xyz), list(base_quat_wxyz)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.body = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, body)
        self.grasp = np.asarray(grasp_point, dtype=float)
        self.lo, self.hi = self.m.jnt_range[:5, 0], self.m.jnt_range[:5, 1]

    def _fk(self, q):
        self.d.qpos[:] = 0
        self.d.qpos[: len(q)] = q
        mujoco.mj_fwdPosition(self.m, self.d)
        R = self.d.xmat[self.body].reshape(3, 3)
        return self.d.xpos[self.body] + R @ self.grasp, R

    def tool(self, q) -> np.ndarray:
        return self._fk(np.asarray(q, dtype=float))[0]

    def solve(self, target, q0, roll=0.0, iters=300):
        want = np.array([0.0, 0.0, -1.0])                        # jaws down: the gripper body's -z
        q = np.array(q0[:5], dtype=float)
        q[4] = roll
        err = np.zeros(3)
        for _ in range(iters):
            p, R = self._fk(np.r_[q, 0])
            err = np.asarray(target) - p
            jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
            mujoco.mj_jac(self.m, self.d, jacp, jacr, p, self.body)
            J = np.vstack([jacp[:, :4], 0.2 * jacr[:, :4]])
            e = np.r_[err, 0.2 * np.cross(R @ want, want)]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
            q[:4] = np.clip(q[:4] + np.clip(dq, -0.2, 0.2), self.lo[:4], self.hi[:4])
            if np.linalg.norm(err) < 1e-3:
                break
        _, R = self._fk(np.r_[q, 0])
        ang = float(np.arccos(np.clip(np.dot(R @ want, want), -1, 1)))
        return q, float(np.linalg.norm(err)), ang

    def best(self, target, q0, tries=4, seed=0):
        rng = np.random.default_rng(seed)
        starts = [np.asarray(q0, dtype=float)] + [rng.uniform(self.lo, self.hi) * 0.8 for _ in range(tries)]
        sols = [self.solve(target, s) for s in starts]
        return min(sols, key=lambda r: r[1] + 0.05 * r[2])[0]


_MODEL = None                    # the learner's factory, loaded once per process (a 450M-parameter checkpoint)


def _learner(world, instruction):
    """The catalog model the run names (``model`` of the run, ``MODEL`` in the engine), as a chunk policy; None without
    one. Imported lazily: the engine's image has it, a laptop does not."""
    import os
    from pathlib import Path

    global _MODEL
    if not os.environ.get("MODEL"):
        return None
    if _MODEL is None:
        from robots_sim_control.mujoco_engine import model_factory

        _MODEL = model_factory(world.robot_doc, Path(os.environ.get("PACKAGES_DIR", "/packages")))
    return _MODEL(instruction)


class PickPlaceExpert(Policy):
    """The scripted demonstrator, in three modes (all in ``params``):

    - *plain* (default): executes its own plan. Recordings of it are clean demonstrations.
    - *perturbed* (``noise_deg`` > 0, DART): executes its plan plus a joint-angle noise (std ``noise_deg``, held
      ``noise_hold_s``) in the transit moves (approach, lift, carry, retreat; the descent, grasp, lowering and release
      run the clean plan), and exposes the clean plan as ``last_label``: a recording stores the label, so the data holds
      states off the plan with the action that returns to it.
    - *relabelling a learner* (the run names a ``model``, DAgger): a LeRobot checkpoint drives the arm in segments of
      ``segment_s``; the expert executes a segment with probability ``beta`` (default 0: the learner always drives);
      ``last_label`` is always what the expert would do from the state the arm is in. The expert then works from the
      measured state (``closed_loop``): a phase ends when the arm has reached it, an item the learner moved is
      re-planned from its new place.
    """

    units = "rad"
    hz = 30.0

    def __init__(self, world, params, learner=None):
        doc = world.robot_doc
        spec = world.inst["success_spec"]
        self.world, self.items, self.container = world, list(spec["items"]), spec["container"]
        self.tol_xy = float(spec.get("container_xy_m", 0.10)) * 0.8
        self.tol_z = float(spec.get("container_z_m", 0.07))
        rest = doc["base"]["rest_pose_deg"]
        self.rest = np.array([math.radians(float(rest[j])) for j in JOINTS])
        self.ik = ArmIK(world.model_path, world.base_xyz, world.base_quat, doc["mujoco"]["grasp_point"])
        self.p = {k: float(v) for k, v in params.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        self.learner = learner
        self.closed_loop = bool(params.get("closed_loop", learner is not None))
        self.noise = math.radians(self.p.get("noise_deg", 0.0))
        self.noise_hold = max(1, int(self.p.get("noise_hold_s", 0.4) * self.hz))
        self.beta = float(self.p.get("beta", 0.0 if learner is not None else 1.0))
        self.segment = max(1, int(self.p.get("segment_s", 1.0) * self.hz))
        inst = world.inst
        self.rng = np.random.default_rng((int(self.p.get("seed", 0)) * 7919 + int(inst.get("seed") or 0) * 1000
                                          + int(inst.get("index") or 0)) & 0x7FFFFFFF)
        self.last_label = None
        self.reset()

    def reset(self):
        self.ramp, self.phases, self.current, self.done = [], [], None, False
        self.last = self.last_cmd = None
        self.waited, self.stage, self.plan_item = 0, 0, None
        self.noise_left, self.offset = 0, np.zeros(5)
        self.seg_left, self.seg_expert = 0, True
        if self.learner is not None and hasattr(self.learner, "reset"):
            self.learner.reset()

    # -- the plan -----------------------------------------------------------------------------------------------
    def _ramp(self, q_from, q_to, seconds):
        n = max(1, int(seconds * self.hz))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)                                  # smoothstep: start and end at rest
            self.ramp.append(q_from + (q_to - q_from) * s)

    def _plan(self):
        objs = self.world.objects()
        c = np.asarray(objs[self.container], dtype=float)
        todo = [n for n in self.items if not (abs(objs[n][0] - c[0]) < self.tol_xy and abs(objs[n][1] - c[1]) < self.tol_xy
                                              and objs[n][2] - c[2] < self.tol_z)]
        self.stage, self.plan_item = 0, None
        if not todo:
            self.phases, self.done = [{"q": self.rest, "s": 2.5}], True
            return
        name = max(todo, key=lambda n: np.hypot(*(np.asarray(objs[n][:2]) - c[:2])))
        self.plan_item, self.plan_xyz = name, np.asarray(objs[name], dtype=float)
        o = np.asarray(objs[name], dtype=float) + [0, 0, ITEM_RADIUS_M]
        opened, closed, p = math.radians(self.p.get("open_deg", 70.0)), math.radians(-10.0), self.p
        self.phases = [
            {"xyz": o + [0, 0, p.get("approach_m", 0.08)], "g": opened, "s": 1.5, "fix": True},
            {"xyz": o + [0, 0, 0.003], "g": opened, "s": 1.0, "fine": True},
            {"hold": True, "g": closed, "s": 0.8, "fine": True},
            {"xyz": o + [0, 0, p.get("lift_m", 0.10)], "g": closed, "s": 1.0},
            {"xyz": c + [0, 0, p.get("carry_m", 0.12)], "g": closed, "s": 1.5},
            {"xyz": c + [0, 0, p.get("release_m", 0.065)], "g": closed, "s": 0.8, "fine": True},
            {"hold": True, "g": opened, "s": 0.6, "fine": True},
            {"xyz": c + [0, 0, p.get("carry_m", 0.12)], "g": opened, "s": 0.6},
        ]

    def _start(self, ph, seconds=None):
        if "q" in ph:
            target = ph["q"]
        elif ph.get("hold"):
            target = np.r_[self.last[:5], ph["g"]]
        else:
            ph.setdefault("aim", np.asarray(ph["xyz"], dtype=float))
            target = np.r_[self.ik.best(ph["aim"], self.last[:5]), ph["g"]]
        self.last = target
        self._ramp(self.last_cmd, target, seconds or ph["s"])
        self.current = ph
        self.stage += 1

    def _reached(self, q) -> bool:
        d = np.abs(np.asarray(q, dtype=float) - self.last)
        return bool(np.all(d[:5] < math.radians(4.0)) and d[5] < math.radians(8.0))

    def _stale(self) -> bool:
        """The item being picked is not where the plan found it (the learner moved it) before the jaws closed."""
        if self.plan_item is None or self.stage > 2 or self.done:
            return False
        now = np.asarray(self.world.objects()[self.plan_item], dtype=float)
        return bool(np.linalg.norm(now[:2] - self.plan_xyz[:2]) > 0.03)

    def _expert(self, obs):
        q = np.asarray(obs.joints.positions, dtype=float)
        if self.last_cmd is None:
            self.last_cmd, self.last = q.copy(), q.copy()
        if not self.ramp:
            ph = self.current
            if ph is not None and ph.get("fix") and ph.get("fixes", 0) < 3:
                err = np.asarray(ph["xyz"]) - self.ik.tool(q)
                if np.linalg.norm(err) > 0.004:                      # sagged short of the target: aim past it
                    ph["fixes"] = ph.get("fixes", 0) + 1
                    ph["aim"] = ph["aim"] + err
                    self._start(ph, seconds=0.4)
            if not self.ramp:
                if self.closed_loop and ph is not None and not self.done:
                    # state feedback: wait (at most 2 s) for the arm to reach the phase, re-plan a moved item
                    if self.waited < int(2.0 * self.hz) and not self._reached(q):
                        self.waited += 1
                        return self.last_cmd
                    if self._stale():
                        self.phases = []
                self.waited = 0
                if not self.phases:
                    if self.done:
                        return self.rest
                    self._plan()
                if self.closed_loop:
                    self.last_cmd = q.copy()                         # from where the arm is, not from where it was told
                self._start(self.phases.pop(0))
        self.last_cmd = self.ramp.pop(0)
        return self.last_cmd

    # -- the policy ---------------------------------------------------------------------------------------------
    def requirements(self):
        if self.learner is not None and hasattr(self.learner, "requirements"):
            return self.learner.requirements()
        from strands_robots.policy.requirements import Requirements

        return Requirements()

    def needs_observation(self, *, instruction=None):
        """The cameras render only for the learner's inference (its chunk queue empty), never for the expert."""
        if self.learner is None or self.seg_expert:
            return False
        return bool(self.learner.needs_observation(instruction=instruction))

    def act(self, obs: Observation, *, instruction=None):
        label = np.array(self._expert(obs), dtype=float)
        self.last_label = label
        if self.learner is not None:
            if self.seg_left <= 0:                                   # a new segment: who drives it
                expert = bool(self.rng.random() < self.beta)
                if expert != self.seg_expert:                        # a hand-over: the learner starts from a fresh frame
                    self.learner.reset()
                self.seg_expert, self.seg_left = expert, self.segment
            self.seg_left -= 1
            if not self.seg_expert:
                a = self.learner.act(obs, instruction=instruction)
                return None if a is None else a
        if self.noise > 0 and not (self.current or {}).get("fine"):   # transit only: the grasp and release are clean
            if self.noise_left <= 0:
                self.offset, self.noise_left = self.rng.normal(0.0, self.noise, 5), self.noise_hold
            self.noise_left -= 1
            label_exec = label.copy()
            label_exec[:5] += self.offset
            return label_exec
        return label


def make_policy(robot, params, instruction, world=None):
    if world is None:
        raise RuntimeError("pick_place_expert is privileged: it reads the MuJoCo world's object poses (ENGINE=mujoco)")
    return PickPlaceExpert(world, params, learner=_learner(world, instruction))
