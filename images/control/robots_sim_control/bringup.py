"""Prepare the control stack for one robot package: URDF, Nav2 parameters, launch description.

Everything is derived from the robot and scene packages, so no robot model is baked into the image:
  * URDF   base_link + one fixed frame per sensor mount (robot_state_publisher turns it into /tf_static)
  * Nav2   images/control/config/nav2_base.yaml <- robot nav2_overrides.yaml <- map, initial pose, use_sim_time
"""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
from typing import Any

import yaml

from robots_sim_contracts.packages import Robot, Scene

# every control node runs on the simulator's /clock; a real robot without one: USE_SIM_TIME=0 (wall clock)
USE_SIM_TIME = os.environ.get("USE_SIM_TIME", "1") == "1"

HERE = Path(__file__).resolve().parent
BASE_PARAMS = HERE.parent / "config" / "nav2_base.yaml"
LOCALIZATION_NODES = ["map_server", "amcl"]
NAVIGATION_NODES = ["controller_server", "smoother_server", "planner_server", "behavior_server", "bt_navigator"]


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _frame(name: str, parent: str, mount: list[float]) -> str:
    x, y, z, r, p, yw = (float(v) for v in mount)
    return (f'  <link name="{name}"/>\n'
            f'  <joint name="{name}_joint" type="fixed"><parent link="{parent}"/><child link="{name}"/>'
            f'<origin xyz="{x} {y} {z}" rpy="{r} {p} {yw}"/></joint>\n')


def urdf(robot: Robot) -> str:
    """Frames only: the sim/real driver publishes odom->base_link; sensor frames are static and come from here."""
    s = robot.doc["sensors"]
    body = '  <link name="base_link"/>\n' + _frame("base_footprint", "base_link", [0, 0, 0, 0, 0, 0])
    if s.get("lidar"):
        body += _frame(s["lidar"]["frame"], "base_link", s["lidar"]["mount"])
    if s.get("lidar3d") and s["lidar3d"]["frame"] != (s.get("lidar") or {}).get("frame"):
        body += _frame(s["lidar3d"]["frame"], "base_link", s["lidar3d"]["mount"])
    for cam in s.get("cameras", []):
        body += _frame(cam["frame"], "base_link", cam["mount"])
        optical = cam["frame"].removesuffix("_link") + "_optical"
        body += _frame(optical, cam["frame"], [0, 0, 0, -math.pi / 2, 0, -math.pi / 2])
    if s.get("imu"):
        body += _frame(s["imu"]["frame"], "base_link", s["imu"]["mount"])
    return f'<?xml version="1.0"?>\n<robot name="{robot.name}">\n{body}</robot>\n'


def voxel_layer(l3: dict) -> dict[str, Any]:
    """Nav2's voxel layer on a 3D lidar's PointCloud2: points between 0.1 m (above floor returns) and 2 m mark."""
    rng = float(l3["range_max"])
    return {"plugin": "nav2_costmap_2d::VoxelLayer", "enabled": True, "publish_voxel_map": False,
            "origin_z": 0.0, "z_resolution": 0.1, "z_voxels": 20, "max_obstacle_height": 2.0, "mark_threshold": 0,
            "observation_sources": "points",
            "points": {"topic": l3["topic"], "data_type": "PointCloud2", "marking": True, "clearing": True,
                       "min_obstacle_height": 0.1, "max_obstacle_height": 2.0,
                       "obstacle_max_range": min(6.0, rng), "obstacle_min_range": 0.0,
                       "raytrace_max_range": min(8.0, rng), "raytrace_min_range": 0.0}}


def nav2_params(robot: Robot, scene: Scene, initial: dict[str, float]) -> dict[str, Any]:
    params = yaml.safe_load(BASE_PARAMS.read_text())
    over = robot.dir / "nav2_overrides.yaml"
    if over.exists():
        params = deep_merge(params, yaml.safe_load(over.read_text()) or {})
    params["map_server"]["ros__parameters"]["yaml_filename"] = str(scene.map_yaml)
    params["amcl"]["ros__parameters"]["initial_pose"] = {"x": initial["x"], "y": initial["y"], "z": 0.0, "yaw": initial["yaw"]}
    lidar = robot.doc["sensors"].get("lidar") or {}
    if lidar:
        params["amcl"]["ros__parameters"]["scan_topic"] = lidar["topic"]
        params["amcl"]["ros__parameters"]["laser_max_range"] = float(lidar["range_max"])
        for cm in ("local_costmap", "global_costmap"):
            params[cm][cm]["ros__parameters"]["obstacle_layer"]["scan"]["topic"] = lidar["topic"]
    l3 = robot.doc["sensors"].get("lidar3d") or {}
    off = {x.strip() for x in os.environ.get("SENSORS_OFF", "").split(",") if x.strip()}
    if l3 and l3["name"] not in off:
        # obstacles out of the 2D lidar's plane (a low pallet, an overhang) from the 3D lidar's points
        for cm in ("local_costmap", "global_costmap"):
            rp = params[cm][cm]["ros__parameters"]
            plugins = list(rp["plugins"])
            plugins.insert(plugins.index("inflation_layer"), "voxel_layer")
            rp["plugins"] = plugins
            rp["voxel_layer"] = voxel_layer(l3)
    b = robot.doc["base"]
    fp = params["controller_server"]["ros__parameters"]["FollowPath"]
    fp["desired_linear_vel"] = min(float(fp["desired_linear_vel"]), float(b["max_linear"]))
    fp["rotate_to_heading_angular_vel"] = min(float(fp["rotate_to_heading_angular_vel"]), float(b["max_angular"]))
    # every node runs on the simulator's (or the robot's) clock
    for node, cfg in params.items():
        if isinstance(cfg, dict) and "ros__parameters" in cfg:
            cfg["ros__parameters"]["use_sim_time"] = USE_SIM_TIME
        elif isinstance(cfg, dict):
            for inner in cfg.values():
                if isinstance(inner, dict) and "ros__parameters" in inner:
                    inner["ros__parameters"]["use_sim_time"] = USE_SIM_TIME
    return params


def write_launch_files(robot: Robot, scene: Scene, initial: dict[str, float], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"urdf": out_dir / "robot.urdf", "params": out_dir / "nav2_params.yaml"}
    paths["urdf"].write_text(urdf(robot))
    paths["params"].write_text(yaml.safe_dump(nav2_params(robot, scene, initial), sort_keys=False))
    return paths
