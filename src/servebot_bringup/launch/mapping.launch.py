import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    lidar = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('sllidar_ros2'), 'launch', 'sllidar_a1_launch.py')),
        launch_arguments={
            'serial_port': '/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0',
            'frame_id': 'laser'}.items())

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py')),
        launch_arguments={
            'slam_params_file': os.path.expanduser('~/servebot_ws/slam.yaml'),
            'use_sim_time': 'false'}.items())

    foxglove = Node(package='foxglove_bridge', executable='foxglove_bridge', name='foxglove_bridge')

    lidar_position = Node(
        package='tf2_ros', executable='static_transform_publisher',
        arguments=['--x', '0', '--y', '0', '--z', '1.05',
                   '--frame-id', 'base_link', '--child-frame-id', 'laser'])

    fake_base = Node(
        package='servebot_base', executable='base_node',
        parameters=[{'simulated': True}])

    return LaunchDescription([lidar, foxglove, lidar_position, fake_base, slam])
