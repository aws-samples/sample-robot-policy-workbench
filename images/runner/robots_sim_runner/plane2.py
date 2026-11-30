"""Plane-2 client: ROS 2 Simulation Interfaces services on the simulator-control domain (never the robot's)."""
from __future__ import annotations

import math
import time

import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor


class SimControlClient:
    def __init__(self, domain: int) -> None:
        from simulation_interfaces.msg import Result, SimulationState
        from simulation_interfaces.srv import GetEntityState, GetSimulationState, SetEntityState

        self.Result, self.SimulationState = Result, SimulationState
        self.ctx = Context()
        rclpy.init(context=self.ctx, domain_id=domain)
        self.node = rclpy.create_node("robots_sim_runner", context=self.ctx)
        self.exe = SingleThreadedExecutor(context=self.ctx)
        self.exe.add_node(self.node)
        self.cli = {
            "state": self.node.create_client(GetSimulationState, "/get_simulation_state"),
            "set_entity": self.node.create_client(SetEntityState, "/set_entity_state"),
            "get_entity": self.node.create_client(GetEntityState, "/get_entity_state"),
        }
        self.types = {"state": GetSimulationState, "set_entity": SetEntityState, "get_entity": GetEntityState}

    def _call(self, name: str, req, timeout: float):
        cli = self.cli[name]
        t0 = time.time()
        while not cli.wait_for_service(timeout_sec=1.0):
            if time.time() - t0 > timeout:
                raise TimeoutError(f"plane-2 service {cli.srv_name} not available")
        fut = cli.call_async(req)
        self.exe.spin_until_future_complete(fut, timeout_sec=max(1.0, timeout - (time.time() - t0)))
        if not fut.done():
            raise TimeoutError(f"plane-2 call {cli.srv_name} timed out")
        return fut.result()

    def playing(self, timeout: float = 30.0) -> bool:
        r = self._call("state", self.types["state"].Request(), timeout)
        return r.state.state == self.SimulationState.STATE_PLAYING

    def teleport(self, x: float, y: float, yaw: float, timeout: float = 120.0) -> None:
        self.set_entity("robot", [x, y, 0.0], [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], timeout)

    def set_entity(self, entity: str, xyz, quat_wxyz, timeout: float = 120.0) -> None:
        """Place an entity: 'robot' (articulation-aware teleport / arm joint reset) or a tracked scene object."""
        req = self.types["set_entity"].Request()
        req.entity = entity
        p, o = req.state.pose.position, req.state.pose.orientation
        p.x, p.y, p.z = (float(v) for v in xyz)
        o.w, o.x, o.y, o.z = (float(v) for v in quat_wxyz)
        r = self._call("set_entity", req, timeout)
        if r.result.result != self.Result.RESULT_OK:
            raise RuntimeError(f"SetEntityState({entity}) failed: {r.result.error_message}")

    def close(self) -> None:
        self.node.destroy_node()
        rclpy.shutdown(context=self.ctx)
