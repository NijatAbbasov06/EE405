from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='yolo_detector',
            executable='pose_node',
            name='yolo_pose_node',
            output='screen',
            parameters=[
                # Add any ROS parameters here
            ]
        )
    ])
