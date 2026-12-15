#!/usr/bin/env python3
"""
camera_mapper: keeps what the camera sees on its own map layer.

  Sheet 1  /map           SLAM, lidar only (walls)
  Sheet 2  /camera_map    camera only - the lidar can NOT erase it
  Sheet 3  /map_combined  /map + camera objects  -> save this one

How a cell is decided (log-odds, the standard occupancy-grid method):
  every time the camera SEES an object in a cell  -> +HIT
  every time the camera sees THROUGH a cell empty -> -MISS
  the cell counts as an object when its score > OCCUPIED (2 sightings)

Erasing rules:
  1. The camera sees through a cell empty (between clear_min and clear_max metres,
     because closer than ~1.5 m it cannot see low things) -> erase a little.
     BUT only in directions where the camera really got depth. Where it was blind
     (dark/plain fabric like a bed, glare) nothing is erased: unknown is not empty.
  2. The ROBOT DRIVES over a cell -> nothing is standing there -> erased at once.
"""
import array
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid
import tf2_ros

HIT = 0.85        # added each time the camera sees an object in a cell
MISS = 0.4        # removed each time the camera sees the cell empty
SCORE_MAX = 3.5   # cap, so an old object can still be erased (~6 empty looks)
SCORE_MIN = -2.0
OCCUPIED = 1.2    # above this = object (2 sightings)


class CameraMapper(Node):
    def __init__(self):
        super().__init__('camera_mapper')
        self.declare_parameter('clear_min', 1.5)
        self.declare_parameter('clear_max', 2.5)
        self.declare_parameter('robot_radius', 0.30)   # m; cells under the robot are erased
        self.clear_min = self.get_parameter('clear_min').value
        self.clear_max = self.get_parameter('clear_max').value
        self.robot_r = self.get_parameter('robot_radius').value

        self.scores = {}      # (ix, iy) -> score, counted from the first map's corner
        self.anchor = None    # (x, y, resolution) of the first /map
        self.map = None
        self.scans = 0
        self.tf_misses = 0
        self.blind = 0        # directions skipped because the camera had no depth
        self.driven = 0       # cells erased because the robot drove over them

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        latched = QoSProfile(depth=1,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, latched)
        self.create_subscription(LaserScan, '/servebot/camera_scan', self.on_scan, 10)
        self.pub_camera = self.create_publisher(OccupancyGrid, '/camera_map', latched)
        self.pub_combined = self.create_publisher(OccupancyGrid, '/map_combined', latched)

        self.create_timer(1.0, self.publish)
        self.create_timer(0.2, self.clear_under_robot)
        self.create_timer(5.0, self.report)
        self.get_logger().info(
            f'Camera mapper ready | erase at {self.clear_min}-{self.clear_max} m (not where blind)'
            f' + under the robot | waiting for /map (is SLAM running?)')

    # ---------- inputs ----------
    def on_map(self, msg):
        if self.anchor is None:
            o = msg.info.origin.position
            self.anchor = (o.x, o.y, msg.info.resolution)
            self.get_logger().info('Got /map, drawing camera objects')
        self.map = msg

    def cell(self, x, y):
        ax, ay, res = self.anchor
        return (math.floor((x - ax) / res), math.floor((y - ay) / res))

    def robot_pose(self, frame, stamp):
        for t_ in (stamp, Time()):  # exact time, else latest
            try:
                t = self.tf_buffer.lookup_transform(
                    'map', frame, t_, timeout=Duration(seconds=0.05))
                q = t.transform.rotation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                return t.transform.translation.x, t.transform.translation.y, yaw
            except tf2_ros.TransformException:
                continue
        return None

    def on_scan(self, scan):
        if self.anchor is None:
            return
        pose = self.robot_pose(scan.header.frame_id, Time.from_msg(scan.header.stamp))
        if pose is None:
            self.tf_misses += 1
            return
        self.scans += 1
        tx, ty, yaw = pose
        step = self.anchor[2] * 0.5
        far = min(self.clear_max, scan.range_max)
        reach_all = scan.intensities if len(scan.intensities) == len(scan.ranges) else None

        hits, empty = set(), set()
        for i, r in enumerate(scan.ranges):
            a = yaw + scan.angle_min + i * scan.angle_increment
            c, s = math.cos(a), math.sin(a)
            is_hit = math.isfinite(r) and scan.range_min <= r < scan.range_max - 0.01
            if is_hit:
                hits.add(self.cell(tx + r * c, ty + r * s))
            reach = reach_all[i] if reach_all is not None else far
            if reach <= 0.0:
                self.blind += 1
                continue                              # camera was blind here: erase nothing
            end = (r - step * 2) if is_hit else min(far, reach)
            d = self.clear_min
            while d < end:
                empty.add(self.cell(tx + d * c, ty + d * s))
                d += step

        for k in empty - hits:
            self.scores[k] = max(SCORE_MIN, self.scores.get(k, 0.0) - MISS)
        for k in hits:
            self.scores[k] = min(SCORE_MAX, self.scores.get(k, 0.0) + HIT)

    def clear_under_robot(self):
        """The robot is standing here, so nothing else is: erase it."""
        if self.anchor is None:
            return
        pose = self.robot_pose('base_link', Time())
        if pose is None:
            return
        x, y, _ = pose
        res = self.anchor[2]
        n = int(math.ceil(self.robot_r / res))
        cx, cy = self.cell(x, y)
        for dx in range(-n, n + 1):
            for dy in range(-n, n + 1):
                if (dx * dx + dy * dy) * res * res <= self.robot_r * self.robot_r:
                    k = (cx + dx, cy + dy)
                    if self.scores.get(k, 0.0) > 0.0:
                        self.driven += 1
                    self.scores[k] = SCORE_MIN

    # ---------- outputs ----------
    def publish(self):
        if self.map is None:
            return
        m = self.map
        w, h, res = m.info.width, m.info.height, m.info.resolution
        ax, ay, _ = self.anchor
        dx = round((m.info.origin.position.x - ax) / res)   # SLAM map grows, follow it
        dy = round((m.info.origin.position.y - ay) / res)

        cam = np.full(w * h, -1, dtype=np.int8)
        for (ix, iy), score in self.scores.items():
            cx, cy = ix - dx, iy - dy
            if 0 <= cx < w and 0 <= cy < h:
                if score > OCCUPIED:
                    cam[cy * w + cx] = 100
                elif score < 0:
                    cam[cy * w + cx] = 0

        combined = np.array(m.data, dtype=np.int8)
        combined[cam == 100] = 100

        now = self.get_clock().now().to_msg()
        for pub, data in ((self.pub_camera, cam), (self.pub_combined, combined)):
            out = OccupancyGrid()
            out.header.frame_id = m.header.frame_id or 'map'
            out.header.stamp = now
            out.info = m.info
            out.data = array.array('b', data.tobytes())
            pub.publish(out)

    def report(self):
        if self.anchor is None:
            self.get_logger().info('waiting for /map (is SLAM running?)')
            return
        objects = sum(1 for v in self.scores.values() if v > OCCUPIED)
        msg = f'{self.scans / 5.0:.1f} camera scans/s | camera object cells: {objects}'
        if self.driven:
            msg += f' | erased {self.driven} cells by driving over them'
        if self.blind:
            msg += f' | kept {self.blind} blind directions'
        if self.tf_misses:
            msg += f' | no robot position for {self.tf_misses} scans'
        self.get_logger().info(msg)
        self.scans = self.tf_misses = self.blind = self.driven = 0


def main():
    rclpy.init()
    rclpy.spin(CameraMapper())


if __name__ == '__main__':
    main()