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
        # Where the camera sits on the robot (measured Dec 14):
        # 7.5 cm behind the wheel axle, 4 cm to the left, 97.5 cm high, looking straight ahead.
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='camera_position',
             arguments=['--x', '-0.075', '--y', '0.04', '--z', '0.975',
                        '--frame-id', 'base_link', '--child-frame-id', 'oak-d-base-frame']),
        Node(package='foxglove_bridge', executable='foxglove_bridge'),
    ])