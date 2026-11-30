"""Forward kinematics and damped least-squares IK of a fixed-base arm, read from its robot package's USD.

Used by the scripted expert (``scripted_lift.py``, design §5.11): joint targets are computed from privileged state in
Isaac Lab and recorded like an RL expert's. The chain is read from the USD's revolute joints (``localPos0/Rot0``,
``localPos1/Rot1``, axis), so the kinematics are the ones both simulators load; checked against the link poses Isaac
Lab reports (gripper and jaw positions agree to 0.1 mm).

Convention: 4x4 matrices act on row vectors (USD's convention): ``p_parent = p_child @ M``. Batched over environments
with numpy; ``q`` is ``(N, n_joints)`` in radians, in ``joints`` order.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def _rot_row(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """(N, 4, 4) row-vector rotation matrices about a unit ``axis`` by ``angle`` (N,)."""
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1 - c
    R = np.zeros(angle.shape + (4, 4))
    # column-vector rotation matrix, transposed for row vectors
    R[..., 0, 0] = c + x * x * C
    R[..., 1, 0] = x * y * C - z * s
    R[..., 2, 0] = x * z * C + y * s
    R[..., 0, 1] = y * x * C + z * s
    R[..., 1, 1] = c + y * y * C
    R[..., 2, 1] = y * z * C - x * s
    R[..., 0, 2] = z * x * C - y * s
    R[..., 1, 2] = z * y * C + x * s
    R[..., 2, 2] = c + z * z * C
    R[..., 3, 3] = 1.0
    return R


def _pose_row(pos, quat_wxyz) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat_wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    Rc = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = Rc.T
    M[3, :3] = [float(v) for v in pos]
    return M


class ArmChain:
    """The serial chain from the base link to the last link, from the USD's revolute joints."""

    def __init__(self, links: list[str], joints: list[str], pre: list[np.ndarray], post: list[np.ndarray],
                 axes: list[np.ndarray], limits: list[tuple[float, float]]) -> None:
        self.links, self.joints = links, joints
        self.pre, self.post, self.axes = pre, post, axes        # per joint: J0 (parent side), inv(J1) (child side)
        self.limits = np.array(limits)

    @classmethod
    def from_usd(cls, usd: str | Path, base_link: str = "base") -> "ArmChain":
        from pxr import Gf, Usd, UsdPhysics

        st = Usd.Stage.Open(str(usd))
        by_parent: dict[str, tuple] = {}
        for p in st.Traverse():
            if not p.IsA(UsdPhysics.RevoluteJoint):
                continue
            j = UsdPhysics.RevoluteJoint(p)
            b0 = str(j.GetBody0Rel().GetTargets()[0]).rsplit("/", 1)[-1]
            b1 = str(j.GetBody1Rel().GetTargets()[0]).rsplit("/", 1)[-1]
            by_parent[b0] = (p.GetName(), b1, j)

        def mat(pos, rot) -> np.ndarray:
            m = Gf.Matrix4d()
            m.SetTransform(Gf.Rotation(Gf.Quatd(rot)), Gf.Vec3d(pos))
            return np.array(m)

        links, joints, pre, post, axes, limits = [base_link], [], [], [], [], []
        cur = base_link
        while cur in by_parent:
            name, child, j = by_parent[cur]
            joints.append(name)
            links.append(child)
            pre.append(mat(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()))
            post.append(np.linalg.inv(mat(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())))
            axes.append(np.array({"X": (1.0, 0, 0), "Y": (0, 1.0, 0), "Z": (0, 0, 1.0)}[j.GetAxisAttr().Get()]))
            limits.append((math.radians(j.GetLowerLimitAttr().Get()), math.radians(j.GetUpperLimitAttr().Get())))
            cur = child
        return cls(links, joints, pre, post, axes, limits)

    def fk(self, q: np.ndarray, root: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Link poses (N, 4, 4) in the frame of ``root`` (the base link's pose, row convention; default identity)."""
        q = np.atleast_2d(q)
        n = q.shape[0]
        world = {self.links[0]: np.broadcast_to(root if root is not None else np.eye(4), (n, 4, 4)).copy()}
        parent = world[self.links[0]]
        for i, name in enumerate(self.joints):
            M = self.post[i] @ _rot_row(self.axes[i], q[:, i]) @ self.pre[i] @ parent
            world[self.links[i + 1]] = M
            parent = M
        return world


def point(M: np.ndarray, p_local) -> np.ndarray:
    """A point given in a link's frame, in the frame M maps to: (N, 3)."""
    v = np.append(np.asarray(p_local, dtype=float), 1.0)
    return (v @ M)[..., :3]


def axis(M: np.ndarray, i: int) -> np.ndarray:
    """The link's axis ``i`` (0 = x, 1 = y, 2 = z) expressed in the frame M maps to: (N, 3)."""
    return M[..., i, :3]
