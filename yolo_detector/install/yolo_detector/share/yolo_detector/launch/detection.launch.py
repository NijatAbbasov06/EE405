from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='yolo_detector',
            executable='detection_node',
            name='yolo_detection_node',
            output='screen',
            parameters=[
                # Add any specific parameters for detection here if necessary
            ]
        )
    ])
