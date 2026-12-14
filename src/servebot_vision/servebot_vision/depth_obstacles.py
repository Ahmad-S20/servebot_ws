"""ServeBot depth obstacles: turns the camera's depth image into a small 3D point
cloud that Nav2 can use as an obstacle source.

Why a node of our own (and not a full point cloud)?
  The depth image is 1280x720 = 921,600 points, 10 times a second. That is far too
  much for the Pi and for Nav2. We take only every `step`-th pixel (step 8 ->
  160x90 = 14,400 points) and drop points that are too near or too far. Nav2 only
  needs "is something there?", not a detailed 3D model.

In:   /oak/stereo/image_raw     depth, 16UC1, millimetres, aligned to the color camera
      /oak/stereo/camera_info   lens numbers for that image
Out:  /servebot/camera_points   sensor_msgs/PointCloud2 (x, y, z in the camera optical
                                frame); Nav2 turns it into the robot frame with TF and
                                keeps only points between min and max obstacle height.
      /servebot/camera_scan     sensor_msgs/LaserScan in base_link: a "fake lidar" made
                                from the camera. For every direction it keeps the
                                NEAREST point between min_height and max_height above the
                                floor. It looks exactly like the lidar's red dots in
                                Foxglove, and Nav2 can use it like the lidar.

Run:  ros2 run servebot_vision depth_obstacles
"""
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, LaserScan, PointCloud2, PointField


def depth_to_points(depth_mm, fx, fy, cx, cy, step=8, min_m=0.3, max_m=3.5):
    """Every step-th depth pixel -> N x 3 float32 points (x right, y down, z forward)."""
    d = depth_mm[::step, ::step].astype(np.float32) / 1000.0
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    u = u * step + step / 2.0          # pixel position in the full image
    v = v * step + step / 2.0
    ok = (d >= min_m) & (d <= max_m)   # 0 = no depth; also drop very near / far
    z = d[ok]
    x = (u[ok] - cx) * z / fx
    y = (v[ok] - cy) * z / fy
    return np.stack([x, y, z], axis=1).astype(np.float32)


def optical_to_base(pts, cam_x, cam_y, cam_z):
    """Camera optical frame (x right, y down, z forward) -> base_link
    (x forward, y left, z up). The camera looks straight ahead (no tilt)."""
    xb = pts[:, 2] + cam_x
    yb = -pts[:, 0] + cam_y
    zb = -pts[:, 1] + cam_z
    return xb, yb, zb


def points_to_scan(xb, yb, zb, min_h, max_h, angle_min, angle_max, angle_inc, range_max,
                   min_points=4, cell=0.10):
    """Nearest REAL obstacle per direction, only points min_h..max_h above the floor.

    Noise filter: depth is noisy far away (a few cm at 1 m, 10+ cm at 3 m), so single
    stray points (mostly the far floor) would show up as random dots. A direction only
    counts if at least `min_points` points sit in the same 10 cm distance cell.
    Returns ranges (inf = nothing seen in that direction)."""
    keep = (zb >= min_h) & (zb <= max_h)
    x, y = xb[keep], yb[keep]
    n = int(round((angle_max - angle_min) / angle_inc)) + 1
    ranges = np.full(n, np.inf, dtype=np.float32)
    if x.size == 0:
        return ranges
    ang = np.arctan2(y, x)
    rng = np.hypot(x, y)
    idx = np.round((ang - angle_min) / angle_inc).astype(int)
    ok = (idx >= 0) & (idx < n) & (rng <= range_max)
    idx, rng = idx[ok], rng[ok]
    if idx.size == 0:
        return ranges
    n_cells = int(range_max / cell) + 1
    cells = np.minimum((rng / cell).astype(int), n_cells - 1)
    counts = np.zeros((n, n_cells), dtype=np.int32)
    np.add.at(counts, (idx, cells), 1)
    good = counts >= min_points                     # cells with enough points
    has = good.any(axis=1)
    first = np.argmax(good, axis=1)                 # nearest good cell per direction
    # range = nearest point inside that nearest good cell
    sel = good[idx, cells] & (cells == first[idx])
    np.minimum.at(ranges, idx[sel], rng[sel].astype(np.float32))
    ranges[~has] = np.inf
    return ranges


def make_cloud(points, header):
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = len(points)
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate('xyz')]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * len(points)
    msg.is_dense = True
    msg.data = points.tobytes()
    return msg


class DepthObstacles(Node):
    def __init__(self):
        super().__init__('depth_obstacles')
        self.declare_parameter('step', 8)          # take every 8th pixel
        self.declare_parameter('min_range', 0.3)   # m
        self.declare_parameter('max_range', 3.5)   # m
        self.declare_parameter('rate', 5.0)        # clouds per second
        self.step = self.get_parameter('step').value
        self.min_r = self.get_parameter('min_range').value
        self.max_r = self.get_parameter('max_range').value
        self.period = 1.0 / self.get_parameter('rate').value
        # Camera position on the robot (same numbers as camera.launch.py)
        self.declare_parameter('cam_x', -0.075)
        self.declare_parameter('cam_y', 0.04)
        self.declare_parameter('cam_z', 0.975)
        # Obstacle height band for the fake lidar: above floor noise, below robot top
        self.declare_parameter('min_height', 0.15)   # above floor noise
        self.declare_parameter('max_height', 1.10)
        self.declare_parameter('scan_range', 2.5)    # m; depth is too noisy beyond this
        self.declare_parameter('min_points', 4)      # points needed to trust a direction
        self.cam = (self.get_parameter('cam_x').value, self.get_parameter('cam_y').value,
                    self.get_parameter('cam_z').value)
        self.min_h = self.get_parameter('min_height').value
        self.max_h = self.get_parameter('max_height').value
        self.scan_range = self.get_parameter('scan_range').value
        self.min_pts = self.get_parameter('min_points').value
        self.ang_min, self.ang_max = math.radians(-45), math.radians(45)
        self.ang_inc = math.radians(0.5)

        self.lens = None          # fx, fy, cx, cy
        self.lens_size = None     # (width, height) the lens numbers belong to
        self.last = 0.0
        self.count = 0
        self.points_sum = 0

        self.create_subscription(CameraInfo, '/oak/stereo/camera_info', self.on_info, 1)
        self.create_subscription(Image, '/oak/stereo/image_raw', self.on_depth, 1)
        self.pub = self.create_publisher(PointCloud2, '/servebot/camera_points', 2)
        self.pub_scan = self.create_publisher(LaserScan, '/servebot/camera_scan', 2)
        self.create_timer(5.0, self.report)
        self.get_logger().info(
            f'Depth obstacles ready | every {self.step}th pixel | '
            f'{self.min_r}-{self.max_r} m | {1 / self.period:.0f} clouds/s | '
            f'fake lidar {self.min_h}-{self.max_h} m high, up to {self.scan_range} m')

    def on_info(self, msg):
        k = msg.k
        self.lens = (k[0], k[4], k[2], k[5])
        self.lens_size = (msg.width, msg.height)

    def on_depth(self, msg):
        now = time.time()
        if self.lens is None or now - self.last < self.period:
            return
        self.last = now
        depth = np.frombuffer(msg.data, np.uint16).reshape(
            msg.height, msg.step // 2)[:, :msg.width]
        fx, fy, cx, cy = self.lens
        if self.lens_size and self.lens_size[0] and self.lens_size != (msg.width, msg.height):
            sx = msg.width / self.lens_size[0]       # safety: lens numbers for another size
            sy = msg.height / self.lens_size[1]
            fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
        pts = depth_to_points(depth, fx, fy, cx, cy, self.step, self.min_r, self.max_r)
        self.pub.publish(make_cloud(pts, msg.header))
        self.publish_scan(pts, msg.header)
        self.count += 1
        self.points_sum += len(pts)

    def publish_scan(self, pts, header):
        xb, yb, zb = optical_to_base(pts, *self.cam)
        ranges = points_to_scan(xb, yb, zb, self.min_h, self.max_h, self.ang_min,
                                self.ang_max, self.ang_inc, self.scan_range, self.min_pts)
        scan = LaserScan()
        scan.header.stamp = header.stamp
        scan.header.frame_id = 'base_link'
        scan.angle_min, scan.angle_max = self.ang_min, self.ang_max
        scan.angle_increment = self.ang_inc
        scan.range_min, scan.range_max = 0.05, float(self.scan_range)
        scan.ranges = ranges.tolist()
        self.pub_scan.publish(scan)
        self.hits = int(np.isfinite(ranges).sum())

    def report(self):
        if self.count:
            self.get_logger().info(
                f'{self.count / 5.0:.1f} clouds/s, about {self.points_sum // self.count} points each'
                f' | fake lidar: obstacles in {getattr(self, "hits", 0)} of 181 directions')
        else:
            self.get_logger().info('no depth yet (is the camera running?)')
        self.count = self.points_sum = 0


def main():
    rclpy.init()
    rclpy.spin(DepthObstacles())


if __name__ == '__main__':
    main()