"""Scripted lift expert for the SO-101 (design §5.11): a top-down grasp from privileged state.

Phases per environment, at the task's control rate: move above the cube with the gripper open, descend until the
pinch point is at the cube's centre, close, lift and hold. Joint targets come from damped least-squares IK on the
package USD's kinematics (``arm_kinematics.ArmChain``) with three goals: the pinch point at the target, the fingers
pointing straight down, and the jaw's closing direction along a face of the cube (the closest of world x or y). Each
step moves a joint by at most ``max_step`` radians, so the motion is one a position-controlled arm in another
simulator (and a real one) can follow: an RL expert with unbounded absolute targets learnt to strike the table instead
(design §5.11, replay check).

The output is the task's action vector: the arm's absolute joint-position action ``(target - default) / scale`` and
the binary gripper action (+1 open, -1 close).
"""
from __future__ import annotations

import math

import numpy as np

from arm_kinematics import ArmChain, axis, point

# the SO-101 gripper link (LeIsaac's so101_follower.usd): fingers along the link's -z, the fixed finger's inner face at
# x = -0.008 and the moving jaw's tip at x = +0.009 when closed (0 rad), so the closing direction is the link's x axis;
# the pinch point is half a 2.5 cm cube inside the fixed finger, 1.2 cm above the finger tips (z = -0.104)
PINCH = (0.0045, 0.0, -0.092)
APPROACH, DESCEND, CLOSE, LIFT = 0, 1, 2, 3


class ScriptedLift:
    def __init__(self, chain: ArmChain, arm_joints: list[str], default_q: np.ndarray, scale: float, *,
                 dt: float, above_m: float = 0.07, grasp_dz: float = 0.004, lift_m: float = 0.08,
                 max_step: float = 0.06, close_s: float = 0.5, tol_m: float = 0.008, phase_timeout_s: float = 2.5,
                 iters: int = 4, damping: float = 0.02) -> None:
        self.chain = chain
        self.idx = [chain.joints.index(j) for j in arm_joints]       # the arm joints in the chain (gripper excluded)
        self.arm_joints = arm_joints
        self.default_q, self.scale = np.asarray(default_q, dtype=float), float(scale)
        self.dt, self.above, self.grasp_dz, self.lift = dt, above_m, grasp_dz, lift_m
        self.max_step, self.close_steps, self.tol = max_step, int(round(close_s / dt)), tol_m
        self.timeout = int(round(phase_timeout_s / dt))
        self.iters, self.damping = iters, damping
        self.phase = self.t = self.cube0 = self.target_q = self.yaw_goal = None

    def reset(self, n: int, envs=None) -> None:
        if self.phase is None or envs is None:
            self.phase, self.t = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
            self.cube0, self.target_q, self.yaw_goal = np.zeros((n, 3)), None, np.full(n, np.nan)
            return
        self.phase[envs], self.t[envs] = APPROACH, 0
        self.yaw_goal[envs] = np.nan
        if self.target_q is not None:
            self.target_q[envs] = np.nan

    # ---------------------------------------------------------------------------------------------- IK
    # residual weights per phase: (x-y position, height, fingers down, jaw yaw). Grasp: all of them; lift: height first,
    # the cube may tilt with the hand (pointing straight down while rising runs the wrist into its limit)
    WEIGHTS = {APPROACH: (10.0, 10.0, 1.0, 0.3), DESCEND: (10.0, 10.0, 1.0, 0.3), CLOSE: (10.0, 10.0, 1.0, 0.3),
               LIFT: (3.0, 10.0, 0.2, 0.05)}

    def residual(self, q_full: np.ndarray, root: np.ndarray, target: np.ndarray, yaw_goal: np.ndarray,
                 w: np.ndarray) -> np.ndarray:
        M = self.chain.fk(q_full, root)["gripper"]
        p = point(M, PINCH)
        down = axis(M, 2)                 # the link's +z points up when the fingers (-z) point down
        x = axis(M, 0)
        yaw = np.arctan2(x[:, 1], x[:, 0])
        yerr = np.arctan2(np.sin(yaw - yaw_goal), np.cos(yaw - yaw_goal))
        d = p - target
        return np.concatenate([d[:, :2] * w[:, :1], d[:, 2:] * w[:, 1:2], down[:, :2] * w[:, 2:3],
                               yerr[:, None] * w[:, 3:4]], axis=1)

    @staticmethod
    def face_yaw(yaw: np.ndarray, cube_yaw: np.ndarray | None = None) -> np.ndarray:
        """The jaw yaw closest to ``yaw`` that closes across a pair of the cube's faces (the cube turned by
        ``cube_yaw``: the task's randomisation, design §5.7)."""
        c = np.zeros_like(yaw) if cube_yaw is None else cube_yaw
        return c + np.round((yaw - c) / (math.pi / 2)) * (math.pi / 2)

    def ik(self, q_full: np.ndarray, root: np.ndarray, target: np.ndarray,
           cube_yaw: np.ndarray | None = None) -> np.ndarray:
        q = q_full.copy()
        if np.isnan(self.yaw_goal).any():
            x = axis(self.chain.fk(q, root)["gripper"], 0)
            new = np.isnan(self.yaw_goal)
            self.yaw_goal[new] = self.face_yaw(np.arctan2(x[new, 1], x[new, 0]),
                                               None if cube_yaw is None else cube_yaw[new])
        lo, hi = self.chain.limits[self.idx, 0], self.chain.limits[self.idx, 1]
        w = np.array([self.WEIGHTS[int(ph)] for ph in self.phase])
        eps = 1e-4
        for _ in range(self.iters):
            r = self.residual(q, root, target, self.yaw_goal, w)
            J = np.zeros(r.shape + (len(self.idx),))
            for k, j in enumerate(self.idx):
                dq = q.copy()
                dq[:, j] += eps
                J[:, :, k] = (self.residual(dq, root, target, self.yaw_goal, w) - r) / eps
            JT = np.transpose(J, (0, 2, 1))
            A = JT @ J + (self.damping ** 2) * np.eye(len(self.idx))
            step = -np.linalg.solve(A, (JT @ r[..., None]))[..., 0]
            q[:, self.idx] = np.clip(q[:, self.idx] + step, lo, hi)
        return q

    # ---------------------------------------------------------------------------------------------- step
    def act(self, q_full: np.ndarray, root: np.ndarray, cube: np.ndarray,
            cube_yaw: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """One control step. q_full (N, chain joints), root (N, 4, 4), cube (N, 3), all in the env frame; cube_yaw (N,)
        the cube's yaw about world z (None: square to the world axes).
        Returns (arm actions (N, n_arm), gripper actions (N,))."""
        n = q_full.shape[0]
        if self.phase is None or len(self.phase) != n:
            self.reset(n)
        if self.target_q is None:
            self.target_q = np.full((n, len(self.idx)), np.nan)
        moving = self.phase <= DESCEND
        self.cube0[moving] = cube[moving]               # the cube is still where it rests: follow it until the grasp
        target = self.cube0.copy()
        target[:, 2] += np.where(self.phase == APPROACH, self.above,
                                 np.where(self.phase == LIFT, self.lift, self.grasp_dz))
        q_goal = self.ik(q_full, root, target, cube_yaw)[:, self.idx]
        cur = q_full[:, self.idx]
        prev = np.where(np.isnan(self.target_q), cur, self.target_q)
        q_cmd = prev + np.clip(q_goal - prev, -self.max_step, self.max_step)
        if (self.phase == CLOSE).any():                  # hold the arm still while the jaw closes
            q_cmd[self.phase == CLOSE] = prev[self.phase == CLOSE]
        self.target_q = q_cmd
        # phase transitions on the pinch point's error, or after a time-out
        p = point(self.chain.fk(q_full, root)["gripper"], PINCH)
        err = np.linalg.norm(p - target, axis=1)
        self.t += 1
        adv = ((self.phase == APPROACH) & ((err < self.tol * 2) | (self.t > self.timeout))) \
            | ((self.phase == DESCEND) & ((err < self.tol) | (self.t > self.timeout))) \
            | ((self.phase == CLOSE) & (self.t > self.close_steps))
        self.phase = np.where(adv, np.minimum(self.phase + 1, LIFT), self.phase)
        self.t = np.where(adv, 0, self.t)
        arm = (q_cmd - self.default_q[self.idx]) / self.scale
        grip = np.where(self.phase >= CLOSE, -1.0, 1.0)
        return arm, grip
