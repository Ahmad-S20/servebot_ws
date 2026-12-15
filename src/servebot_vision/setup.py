from setuptools import find_packages, setup

package_name = 'servebot_vision'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='yahyaahmad',
    maintainer_email='yahyaahmad@todo.todo',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'qr_node = servebot_vision.qr_node:main',
            'detection_viewer = servebot_vision.detection_viewer:main',
            'depth_obstacles = servebot_vision.depth_obstacles:main',
            'camera_mapper = servebot_vision.camera_mapper:main',
        ],
    },
)
