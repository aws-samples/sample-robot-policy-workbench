"""A GPU-free practice world: the scene in MuJoCo, behind the same plane-1 driver as the kinematic stand-in
(``kinematic_robot --world mujoco``; design §3.8, docs/standalone.md).

The world is planar rigid-body physics: every scene obstacle (``scene.yaml: obstacles``, walls included: the boxes
the fleet's observer scores collisions against) is a static box, and the robot is one body with the footprint of
its package (the polygon's bounding box, offset from base_link as the polygon is) on x and y slide joints and a yaw
hinge. ``/cmd_vel`` sets velocity actuators with force limits, so the base accelerates over about 0.1 s, slides along
a wall it touches instead of passing through, and can be pushed off its path. The lidar is ``mj_multiRay`` from the
lidar's mount over the robot package's beams. Legged robots move as the same planar base: their gait is not
simulated. It is a practice and CI world for control stacks, not a replacement for Isaac Sim.
"""
from __future__ import annotations

import math

import numpy as np

WALL_HEIGHT_M = 1.5
# the base's dynamics (robot packages declare speeds, not masses or accelerations): a 30 kg base that reaches its
# commanded speed at 2 m/s^2 and its yaw rate at 4 rad/s^2
MASS_KG, ACCEL_MPS2, ANG_ACCEL_RADPS2 = 30.0, 2.0, 4.0


def footprint_box(footprint: dict) -> tuple[float, float, float, float]:
    """(center x, center y, half x, half y) of the footprint in base_link (a circle: its bounding square)."""
    poly = footprint.get("polygon")
    if not poly:
        r = float(footprint["radius"])
        return 0.0, 0.0, r, r
    xs, ys = [float(p[0]) for p in poly], [float(p[1]) for p in poly]
    return (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2, (max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2


def world_xml(obstacles: list[dict], footprint: dict, *, mass_kg: float, timestep: float, accel: float,
              ang_accel: float) -> str:
    cx, cy, hx, hy = footprint_box(footprint)
    inertia_z = mass_kg * ((2 * hx) ** 2 + (2 * hy) ** 2) / 12 + mass_kg * (cx * cx + cy * cy)
    boxes = []
    for i, ob in enumerate(obstacles):
        (ox, oy), (sx, sy) = ob["center"], ob["size"]
        h = float(ob.get("height", WALL_HEIGHT_M))
        yaw = float(ob.get("yaw", 0.0))
        boxes.append(f'<geom name="ob{i}" type="box" pos="{ox} {oy} {h / 2}" size="{sx / 2} {sy / 2} {h / 2}" '
                     f'euler="0 0 {yaw}" contype="2" conaffinity="1" rgba="0.6 0.6 0.6 1"/>')
    # velocity actuators: kv = mass / 0.1 s; the force limit caps acceleration at the base's rated value
    kv, kw = mass_kg / 0.1, inertia_z / 0.1
    f, tau = mass_kg * accel, inertia_z * ang_accel
    return f"""<mujoco model="robots-sim practice world">
  <option timestep="{timestep}" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    {''.join(boxes)}
    <body name="robot" pos="0 0 0.2">
      <joint name="x" type="slide" axis="1 0 0" damping="0"/>
      <joint name="y" type="slide" axis="0 1 0" damping="0"/>
      <joint name="yaw" type="hinge" axis="0 0 1" damping="0"/>
      <geom name="footprint" type="box" pos="{cx} {cy} 0" size="{hx} {hy} 0.15" contype="1" conaffinity="2"
            mass="{mass_kg}" friction="0.3 0.005 0.0001" rgba="0.2 0.4 0.8 1"/>
      <inertial pos="{cx} {cy} 0" mass="{mass_kg}" diaginertia="{inertia_z} {inertia_z} {inertia_z}"/>
    </body>
  </worldbody>
  <actuator>
    <velocity name="vx" joint="x" kv="{kv}" forcerange="{-f} {f}" forcelimited="true"/>
    <velocity name="vy" joint="y" kv="{kv}" forcerange="{-f} {f}" forcelimited="true"/>
    <velocity name="wz" joint="yaw" kv="{kw}" forcerange="{-tau} {tau}" forcelimited="true"/>
  </actuator>
</mujoco>"""


class MujocoWorld:
    def __init__(self, scene_doc: dict, robot_doc: dict, x0: float, y0: float, yaw0: float, *,
                 timestep: float = 0.002) -> None:
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(world_xml(
            scene_doc.get("obstacles") or [], robot_doc["footprint"], mass_kg=MASS_KG, timestep=timestep,
            accel=ACCEL_MPS2, ang_accel=ANG_ACCEL_RADPS2))
        self.data = mujoco.MjData(self.model)
        self.body = self.model.body("robot").id
        self.geom = self.model.geom("footprint").id
        self.data.qpos[:3] = [x0, y0, yaw0]
        mujoco.mj_forward(self.model, self.data)

    def pose(self) -> tuple[float, float, float]:
        x, y, yaw = (float(v) for v in self.data.qpos[:3])
        return x, y, math.atan2(math.sin(yaw), math.cos(yaw))

    def velocity(self) -> tuple[float, float]:
        """(forward speed in base_link, yaw rate)."""
        vx, vy, w = (float(v) for v in self.data.qvel[:3])
        yaw = float(self.data.qpos[2])
        return vx * math.cos(yaw) + vy * math.sin(yaw), w

    def step(self, v: float, w: float, dt: float) -> None:
        """Advance ``dt`` seconds with the body-frame command (v forward, w yaw rate)."""
        yaw = float(self.data.qpos[2])
        self.data.ctrl[:] = [v * math.cos(yaw), v * math.sin(yaw), w]
        for _ in range(max(1, int(round(dt / self.model.opt.timestep)))):
            self.mj.mj_step(self.model, self.data)

    def touching(self) -> bool:
        """The robot's footprint is in contact with an obstacle."""
        return any(self.geom in (c.geom1, c.geom2) for c in self.data.contact[: self.data.ncon])

    def raycast(self, x: float, y: float, z: float, yaw: float, beams: int, rmin: float, rmax: float) -> np.ndarray:
        """Ranges of a planar lidar at (x, y, z) heading ``yaw``, beams from -pi (inf: no return within rmax)."""
        angles = yaw - math.pi + np.arange(beams) * (2 * math.pi / beams)
        vec = np.stack([np.cos(angles), np.sin(angles), np.zeros(beams)], axis=1).ravel()
        dist = np.full(beams, -1.0)
        geomid = np.full(beams, -1, dtype=np.int32)
        self.mj.mj_multiRay(self.model, self.data, np.array([x, y, z], dtype=np.float64), vec, None, 1, self.body,
                            geomid, dist, None, beams, rmax)
        return np.where((dist >= rmin) & (dist <= rmax), dist, np.inf)
