"""ROS 2 endpoints of the simulator: plane 1 (robot I/O) and plane 2 (simulation_interfaces), on separate domains.

Each plane gets its own rclpy Context bound to its own ROS domain, so the controller's graph (plane 1) physically
cannot discover the simulator-control / ground-truth services (plane 2). Isaac Sim's stock
``isaacsim.ros2.sim_control`` extension uses the process-wide default context (= the robot domain) and teleports
articulations as plain Xforms, so the sim app serves the standard interfaces itself instead (design §3.4/§3.5).

Service callbacks run on executor threads; anything that touches the stage is handed to the main loop.
"""
from __future__ import annotations

import math
import os
import queue
import threading
import time

import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from robots_sim_contracts.geometry import quat_wxyz_to_rpy


def sensors_off() -> set[str]:
    """Sensors a run switches off (run parameter SENSORS_OFF, comma-separated names: an ablation, design §5.1)."""
    return {x.strip() for x in os.environ.get("SENSORS_OFF", "").split(",") if x.strip()}


def _stamp(msg_time, t: float) -> None:
    msg_time.sec = int(t)
    msg_time.nanosec = int(round((t - int(t)) * 1e9)) % 1_000_000_000


class _Plane:
    def __init__(self, name: str, domain: int) -> None:
        self.ctx = Context()
        rclpy.init(context=self.ctx, domain_id=domain)
        self.node = rclpy.create_node(name, context=self.ctx)
        self.executor = SingleThreadedExecutor(context=self.ctx)
        self.executor.add_node(self.node)
        self._t = threading.Thread(target=self._spin, daemon=True, name=f"{name}-spin")
        self._t.start()

    def _spin(self) -> None:
        while self.ctx.ok():
            try:
                self.executor.spin_once(timeout_sec=0.05)
            except Exception:  # noqa: BLE001 - context shutting down
                if not self.ctx.ok():
                    return

    def close(self) -> None:
        try:
            self.node.destroy_node()
            rclpy.shutdown(context=self.ctx)
        except Exception:  # noqa: BLE001
            pass


class RobotIO(_Plane):
    """Plane 1: what a real robot driver would publish/serve. Topic names come from the robot package."""

    def __init__(self, robot, adapter, domain: int) -> None:
        super().__init__(f"{robot.ns}_sim_driver", domain)
        from geometry_msgs.msg import TransformStamped, Twist  # noqa: F401
        from nav_msgs.msg import Odometry
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CameraInfo, CompressedImage, Imu, JointState, LaserScan, PointCloud2, PointField
        from std_srvs.srv import Trigger
        from tf2_msgs.msg import TFMessage

        self.robot, self.adapter = robot, adapter
        ns = robot.ns
        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        n = self.node
        self.M = dict(Odometry=Odometry, Clock=Clock, JointState=JointState, LaserScan=LaserScan, Imu=Imu,
                      CompressedImage=CompressedImage, CameraInfo=CameraInfo, TFMessage=TFMessage,
                      TransformStamped=TransformStamped)
        self.pub_clock = n.create_publisher(Clock, "/clock", 10)
        self.pub_js = n.create_publisher(JointState, f"/{ns}/joint_states", 10)
        self.arm = robot.doc["base"]["type"] == "arm"
        if self.arm:                       # fixed-base arm: no odometry, IMU or base TF; joint trajectories in
            from trajectory_msgs.msg import JointTrajectory

            self.pub_odom = self.pub_tf = self.pub_imu = None
            n.create_subscription(JointTrajectory, f"/{ns}/joint_trajectory", self._on_trajectory, 10)
        else:
            self.pub_odom = n.create_publisher(Odometry, "/odom", 10)
            self.pub_tf = n.create_publisher(TFMessage, "/tf", 100)
            self.pub_imu = n.create_publisher(Imu, f"/{ns}/imu", sensor_qos)
            n.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        lidar = robot.doc["sensors"].get("lidar")
        self.lidar_cfg = lidar
        self.pub_scan = n.create_publisher(LaserScan, lidar["topic"], 5) if lidar else None
        self.M.update(PointCloud2=PointCloud2, PointField=PointField)
        l3 = robot.doc["sensors"].get("lidar3d")
        self.lidar3d = l3 if l3 and l3["name"] not in sensors_off() else None
        self.pub_points = n.create_publisher(PointCloud2, l3["topic"], sensor_qos) if self.lidar3d else None
        self.pub_img, self.pub_info, self.pub_depth = {}, {}, {}
        for cam in robot.doc["sensors"].get("cameras", []):
            self.pub_img[cam["name"]] = n.create_publisher(CompressedImage, f"/{ns}/camera/{cam['name']}/image_raw/compressed", sensor_qos)
            self.pub_info[cam["name"]] = n.create_publisher(CameraInfo, f"/{ns}/camera/{cam['name']}/camera_info", sensor_qos)
            if cam.get("depth"):           # a depth camera: 16-bit PNG of millimetres
                self.pub_depth[cam["name"]] = n.create_publisher(
                    CompressedImage, f"/{ns}/camera/{cam['name']}/depth/image_raw/compressed", sensor_qos)
        n.create_service(Trigger, f"/{ns}/estop", self._on_estop)
        n.create_service(Trigger, f"/{ns}/estop_reset", self._on_estop_reset)
        self.cmd_count = 0
        self.traj_count = 0

    # -- inputs ------------------------------------------------------------------------------------------------
    def _on_trajectory(self, msg) -> None:
        if self.adapter.set_trajectory(list(msg.joint_names), [list(p.positions) for p in msg.points]):
            self.traj_count += 1
    def _on_cmd(self, msg) -> None:
        self.adapter.command.set(msg.linear.x, msg.linear.y, msg.angular.z, self.adapter.sim_t)
        self.cmd_count += 1

    def _on_estop(self, _req, resp):
        self.adapter.command.estop = True
        resp.success, resp.message = True, "e-stop engaged: base commands ignored until estop_reset"
        return resp

    def _on_estop_reset(self, _req, resp):
        self.adapter.command.estop = False
        resp.success, resp.message = True, "e-stop released"
        return resp

    # -- outputs -----------------------------------------------------------------------------------------------
    def clock(self, t: float) -> None:
        m = self.M["Clock"]()
        _stamp(m.clock, t)
        self.pub_clock.publish(m)

    def odom(self, t: float, odo) -> None:
        q = (math.cos(odo.yaw / 2), 0.0, 0.0, math.sin(odo.yaw / 2))
        m = self.M["Odometry"]()
        _stamp(m.header.stamp, t)
        m.header.frame_id, m.child_frame_id = "odom", "base_link"
        m.pose.pose.position.x, m.pose.pose.position.y = odo.x, odo.y
        m.pose.pose.orientation.w, m.pose.pose.orientation.z = q[0], q[3]
        m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z = odo.vx, odo.vy, odo.wz
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.01
        cov[35] = 0.02
        cov[14] = cov[21] = cov[28] = 1e3
        m.pose.covariance = cov
        m.twist.covariance = cov
        self.pub_odom.publish(m)
        tf = self.M["TransformStamped"]()
        tf.header = m.header
        tf.child_frame_id = "base_link"
        tf.transform.translation.x, tf.transform.translation.y = odo.x, odo.y
        tf.transform.rotation.w, tf.transform.rotation.z = q[0], q[3]
        self.pub_tf.publish(self.M["TFMessage"](transforms=[tf]))

    def joints(self, t: float, names, pos, vel) -> None:
        m = self.M["JointState"]()
        _stamp(m.header.stamp, t)
        m.name = list(names)
        m.position = [float(v) for v in pos]
        m.velocity = [float(v) for v in vel]
        self.pub_js.publish(m)

    def imu(self, t: float, imu, frame: str) -> None:
        m = self.M["Imu"]()
        _stamp(m.header.stamp, t)
        m.header.frame_id = frame
        m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = imu.quat
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = (float(v) for v in imu.ang_body)
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = (float(v) for v in imu.acc_body)
        m.orientation_covariance[0] = m.orientation_covariance[4] = 0.001
        m.orientation_covariance[8] = 0.05
        self.pub_imu.publish(m)

    def points(self, t: float, pts) -> None:
        from robots_sim_contracts.lidar3d import FIELDS, POINT_STEP, pack

        m = self.M["PointCloud2"]()
        _stamp(m.header.stamp, t)
        m.header.frame_id = "base_link"               # planar base_link (lidar3d.to_base_link)
        m.height, m.width = 1, int(len(pts))
        fields = []
        for name, off in FIELDS:
            f = self.M["PointField"]()
            f.name, f.offset, f.datatype, f.count = name, off, 7, 1          # 7 = FLOAT32
            fields.append(f)
        m.fields = fields
        m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, POINT_STEP, POINT_STEP * int(len(pts)), True
        m.data = pack(pts)
        self.pub_points.publish(m)

    def scan(self, t: float, ranges: list[float]) -> None:
        c = self.lidar_cfg
        m = self.M["LaserScan"]()
        _stamp(m.header.stamp, t)
        m.header.frame_id = c["frame"]
        n = len(ranges)
        m.angle_min = -math.pi
        m.angle_increment = 2 * math.pi / n
        m.angle_max = m.angle_min + m.angle_increment * (n - 1)
        m.scan_time = 1.0 / float(c["rate_hz"])
        m.range_min, m.range_max = float(c["range_min"]), float(c["range_max"])
        m.ranges = [float(r) for r in ranges]
        self.pub_scan.publish(m)

    def depth(self, t: float, cam, png: bytes, frame: str) -> None:
        m = self.M["CompressedImage"]()
        _stamp(m.header.stamp, t)
        m.header.frame_id = frame
        m.format = "16UC1; png compressed"           # image_transport's compressed format for a 16-bit image
        m.data = png
        self.pub_depth[cam.name].publish(m)

    def image(self, t: float, cam, jpeg: bytes, frame: str) -> None:
        m = self.M["CompressedImage"]()
        _stamp(m.header.stamp, t)
        m.header.frame_id = frame
        m.format = "jpeg"
        m.data = jpeg
        self.pub_img[cam.name].publish(m)
        info = self.M["CameraInfo"]()
        info.header = m.header
        info.width, info.height = cam.w, cam.h
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [cam.fx, 0.0, cam.w / 2, 0.0, cam.fx, cam.h / 2, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [cam.fx, 0.0, cam.w / 2, 0.0, 0.0, cam.fx, cam.h / 2, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.pub_info[cam.name].publish(info)


class SimControl(_Plane):
    """Plane 2 on its own domain: the ROS 2 Simulation Interfaces standard, articulation-aware for our robots."""

    ENTITY = "robot"

    def __init__(self, domain: int, state, objects=None) -> None:
        super().__init__("robots_sim_control", domain)
        from simulation_interfaces.msg import Result, SimulationState, SimulatorFeatures
        from simulation_interfaces.srv import (GetEntityState, GetSimulationState, GetSimulatorFeatures, ResetSimulation,
                                               SetEntityState, SetSimulationState)

        self.state = state
        self.objects = objects             # TrackedObjects (manipulation scenes): entities by object name
        self.Result, self.SimulationState, self.SimulatorFeatures = Result, SimulationState, SimulatorFeatures
        self.requests: "queue.Queue[tuple[str, dict, threading.Event, dict]]" = queue.Queue()
        n = self.node
        n.create_service(GetSimulationState, "/get_simulation_state", self._get_state)
        n.create_service(SetSimulationState, "/set_simulation_state", self._set_state)
        n.create_service(ResetSimulation, "/reset_simulation", self._reset)
        n.create_service(SetEntityState, "/set_entity_state", self._set_entity)
        n.create_service(GetEntityState, "/get_entity_state", self._get_entity)
        n.create_service(GetSimulatorFeatures, "/get_simulator_features", self._features)

    def _call_main(self, kind: str, args: dict, timeout: float = 120.0) -> dict:
        done, out = threading.Event(), {}
        self.requests.put((kind, args, done, out))
        if not done.wait(timeout):
            return {"ok": False, "error": f"{kind}: timed out waiting for the simulation loop"}
        return out

    def _result(self, ok: bool, err: str = ""):
        R = self.Result
        return R(result=R.RESULT_OK if ok else R.RESULT_OPERATION_FAILED, error_message=err)

    def _get_state(self, _req, resp):
        S = self.SimulationState
        resp.state = S(state={"playing": S.STATE_PLAYING, "paused": S.STATE_PAUSED}.get(self.state.timeline, S.STATE_STOPPED))
        resp.result = self._result(True)
        return resp

    def _set_state(self, req, resp):
        S = self.SimulationState
        target = {S.STATE_PLAYING: "playing", S.STATE_PAUSED: "paused", S.STATE_STOPPED: "stopped"}.get(req.state.state)
        if target is None:
            resp.result = self.Result(result=self.Result.RESULT_FEATURE_UNSUPPORTED, error_message="unsupported state")
            return resp
        out = self._call_main("set_state", {"state": target})
        resp.result = self._result(out.get("ok", False), out.get("error", ""))
        return resp

    def _reset(self, _req, resp):
        out = self._call_main("reset", {})
        resp.result = self._result(out.get("ok", False), out.get("error", ""))
        return resp

    def _is_object(self, entity: str) -> bool:
        return self.objects is not None and entity in self.objects.by_name

    def _set_entity(self, req, resp):
        if self._is_object(req.entity):
            p, q = req.state.pose.position, req.state.pose.orientation
            out = self._call_main("place", {"name": req.entity, "xyz": [p.x, p.y, p.z], "quat": [q.w, q.x, q.y, q.z]})
            resp.result = self._result(out.get("ok", False), out.get("error", ""))
            return resp
        if req.entity not in (self.ENTITY, "/World/Robot"):
            resp.result = self.Result(result=self.Result.RESULT_NOT_FOUND, error_message=f"unknown entity {req.entity}")
            return resp
        p, q = req.state.pose.position, req.state.pose.orientation
        _, _, yaw = quat_wxyz_to_rpy(q.w, q.x, q.y, q.z)
        out = self._call_main("teleport", {"x": p.x, "y": p.y, "yaw": yaw})
        resp.result = self._result(out.get("ok", False), out.get("error", ""))
        return resp

    def _get_entity(self, req, resp):
        if self._is_object(req.entity):
            gt = (getattr(self.state, "object_poses", None) or {}).get(req.entity)
        elif req.entity in (self.ENTITY, "/World/Robot"):
            gt = self.state.gt_pose
        else:
            resp.result = self.Result(result=self.Result.RESULT_NOT_FOUND, error_message=f"unknown entity {req.entity}")
            return resp
        if gt is None:
            resp.result = self._result(False, "no pose yet")
            return resp
        (x, y, z), (w, qx, qy, qz) = gt
        resp.state.pose.position.x, resp.state.pose.position.y, resp.state.pose.position.z = x, y, z
        o = resp.state.pose.orientation
        o.w, o.x, o.y, o.z = w, qx, qy, qz
        _stamp(resp.state.header.stamp, self.state.sim_t)
        resp.state.header.frame_id = "world"
        resp.result = self._result(True)
        return resp

    def _features(self, _req, resp):
        F = self.SimulatorFeatures
        feats = [getattr(F, k) for k in ("SIMULATION_STATE_GETTING", "SIMULATION_STATE_SETTING",
                                          "SIMULATION_STATE_PAUSE", "SIMULATION_RESET", "SIMULATION_RESET_STATE",
                                          "ENTITY_STATE_GETTING", "ENTITY_STATE_SETTING") if hasattr(F, k)]
        resp.features.features = feats
        resp.features.custom_info = ("robots-sim sim app: entity 'robot' is articulation-aware (teleport + controller/policy "
                                     "reset; for an arm: joints back to their initial positions); tracked scene objects "
                                     "are entities by name")
        return resp


def wait_until(pred, timeout: float, step: float = 0.05) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(step)
    return pred()
