"""Starts the camera, servo controller and robot controller together (EE405 Team 8).
    ros2 launch ~/ros2_ws/src/mission_manager/start_robot.launch.py"""
import os
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

SRC = os.path.expanduser("~/ros2_ws/src")
FILES = ("peripherals/launch/depth_camera.launch.py",
         "driver/servo_controller/launch/servo_controller.launch.py",
         "driver/ros_robot_controller/launch/ros_robot_controller.launch.py")


def generate_launch_description():
    return LaunchDescription([IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(SRC, f)))
                              for f in FILES])
