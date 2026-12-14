"""ServeBot scan merger: lidar + camera in ONE scan, so SLAM can draw both on one map.

Why: slam_toolbox accepts only ONE scan topic. The lidar sits at 1.045 m, ABOVE
the tables (about 0.9 m), so tables are missing from a lidar-only map. The camera
"fake lidar" (/servebot/camera_scan) sees 0.08-1.10 m high in front of the robot.
This node puts both together: for every direction it keeps the NEAREST thing seen
by either sensor.

In:   /scan                    lidar (frame 'laser', 11 cm behind base_link)
      /servebot/camera_scan    camera fake lidar (frame base_link, -45..+45 deg)
Out:  /scan_merged             LaserScan in base_link, 360 deg, every 1 deg

Run:  ros2 run servebot_vision scan_merger
"""
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

N_BINS = 360                          # 1 deg bins (the A1 lidar gives about 1 point per degree)
ANG_MIN = -math.pi
ANG_INC = 2 * math.pi / N_BINS


def scan_to_xy(msg, off_x=0.0, off_y=0.0):
    """LaserScan -> x, y of every valid point, shifted by the sensor position."""
    r = np.asarray(msg.ranges, dtype=np.float32)
    a = msg.angle_min + np.arange(len(r), dtype=np.float32) * msg.angle_increment
    ok = np.isfinite(r) & (r >= max(msg.range_min, 0.01)) & (r <= msg.range_max)
    return r[ok] * np.cos(a[ok]) + off_x, r[ok] * np.sin(a[ok]) + off_y


def bin_nearest(x, y, ranges):
    """Put points into the 1-degree bins, keeping the nearest per bin (in place)."""
    if x.size == 0:
        return ranges
    ang = np.arctan2(y, x)
    rng = np.hypot(x, y).astype(np.float32)
    idx = np.floor((ang - ANG_MIN) / ANG_INC).astype(int) % N_BINS
    np.minimum.at(ranges, idx, rng)
    return ranges


class ScanMerger(Node):
    def __init__(self):
        super().__init__('scan_merger')
        self.declare_parameter('lidar_x', -0.11)     # same as the lidar static TF
        self.declare_parameter('lidar_y', 0.0)
        self.declare_parameter('camera_max_age', 0.5)  # s; older camera scans are ignored
        self.lx = self.get_parameter('lidar_x').value
        self.ly = self.get_parameter('lidar_y').value
        self.cam_age = self.get_parameter('camera_max_age').value

        self.cam = None
        self.cam_time = 0.0
        self.n = self.n_cam = 0

        self.create_subscription(LaserScan, '/servebot/camera_scan', self.on_camera, 2)
        self.create_subscription(LaserScan, '/scan', self.on_lidar, 2)
        self.pub = self.create_publisher(LaserScan, '/scan_merged', 5)
        self.create_timer(5.0, self.report)
        self.get_logger().info('Scan merger ready: /scan + /servebot/camera_scan -> /scan_merged')

    def on_camera(self, msg):
        self.cam = msg
        self.cam_time = time.time()

    def on_lidar(self, msg):
        ranges = np.full(N_BINS, np.inf, dtype=np.float32)
        bin_nearest(*scan_to_xy(msg, self.lx, self.ly), ranges)
        if self.cam is not None and time.time() - self.cam_time < self.cam_age:
            bin_nearest(*scan_to_xy(self.cam), ranges)
            self.n_cam += 1
        out = LaserScan()
        out.header.stamp = msg.header.stamp       # lidar time: SLAM matches with odom
        out.header.frame_id = 'base_link'
        out.angle_min = ANG_MIN
        out.angle_max = ANG_MIN + (N_BINS - 1) * ANG_INC
        out.angle_increment = ANG_INC
        out.time_increment = 0.0
        out.scan_time = msg.scan_time
        out.range_min = 0.05
        out.range_max = max(msg.range_max, 12.0)
        out.ranges = ranges.tolist()
        self.pub.publish(out)
        self.n += 1

    def report(self):
        if self.n:
            self.get_logger().info(
                f'{self.n / 5.0:.1f} merged scans/s, camera included in {self.n_cam} of {self.n}')
        else:
            self.get_logger().info('no lidar scan yet (is the lidar running?)')
        self.n = self.n_cam = 0


def main():
    rclpy.init()
    rclpy.spin(ScanMerger())


if __name__ == '__main__':
    main()