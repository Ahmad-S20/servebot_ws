import os
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    oak_launch = os.path.join(
        get_package_share_directory('depthai_ros_driver'),
        'launch', 'camera.launch.py')
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(oak_launch),
            launch_arguments={
                'params_file': os.path.expanduser('~/servebot_ws/oak.yaml')
            }.items()),
        Node(package='foxglove_bridge', executable='foxglove_bridge'),
    ])
