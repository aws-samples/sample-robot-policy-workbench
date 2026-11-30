"""ROS 2 launch description for the control stack (run via `ros2 launch <this file> robot_ns:=... urdf:=... params:=...`).

robot_state_publisher + Nav2 localisation + Nav2 navigation, each node its own process (no composition: a
composed container can stall the whole stack when one plugin blocks on TF at activation).
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


SIM_TIME = os.environ.get("USE_SIM_TIME", "1") == "1"       # as robots_sim_control.bringup


def _nodes(context):
    ns = LaunchConfiguration("robot_ns").perform(context)
    params = LaunchConfiguration("params").perform(context)
    urdf = open(LaunchConfiguration("urdf").perform(context)).read()
    common = {"output": "screen", "respawn": False}
    nodes = [
        Node(package="robot_state_publisher", executable="robot_state_publisher", name="robot_state_publisher",
             parameters=[{"robot_description": urdf, "use_sim_time": SIM_TIME}], remappings=[("joint_states", f"/{ns}/joint_states")],
             **common),
        Node(package="nav2_map_server", executable="map_server", name="map_server", parameters=[params], **common),
        Node(package="nav2_amcl", executable="amcl", name="amcl", parameters=[params], **common),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_localization",
             parameters=[params, {"use_sim_time": SIM_TIME}], **common),
        Node(package="nav2_controller", executable="controller_server", name="controller_server", parameters=[params], **common),
        Node(package="nav2_smoother", executable="smoother_server", name="smoother_server", parameters=[params], **common),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", parameters=[params], **common),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server", parameters=[params], **common),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", parameters=[params], **common),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
             parameters=[params, {"use_sim_time": SIM_TIME}], **common),
    ]
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot_ns"),
        DeclareLaunchArgument("params"),
        DeclareLaunchArgument("urdf"),
        OpaqueFunction(function=_nodes),
    ])
