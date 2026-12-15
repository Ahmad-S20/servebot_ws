"""ServeBot depth obstacles: turns the camera's depth image into a small 3D point
cloud and a "fake lidar" that Nav2 and camera_mapper can use as an obstacle source.

Why a node of our own (and not a full point cloud)?
  The depth image is 1280x720 = 921,600 points, 10 times a second. That is far too
  much for the Pi and for Nav2. We take only every `step`-th pixel (step 8 ->
  160x90 = 14,400 points) and drop points that are too near or too far.

Floor finding (new):
  The camera may point down a little, and the robot rocks when it speeds up or brakes.
  A 3 degree tilt makes the floor 2.5 m away look 13 cm high, so carpet and floor were
  marked as obstacles. Now every frame we FIND the floor (RANSAC plane fit on the low
  points) and measure each point's height ABOVE THAT FLOOR, not above a fixed 0 cm.
  If the floor cannot be found (blocked view), the last good floor is used.

In:   /oak/stereo/image_raw     depth, 16UC1, millimetres, aligned to the color camera
      /oak/stereo/camera_info   lens numbers for that image
Out:  /servebot/camera_points   sensor_msgs/PointCloud2 (x, y, z in the camera optical frame)
      /servebot/camera_scan     sensor_msgs/LaserScan in base_link: for every direction the
                                NEAREST point between min_height and max_height above the
                                floor that was found.
                                intensities = how far the camera got real depth in that
                                direction (0 = blind there). camera_mapper never erases where
                                the camera was blind: "unknown is not empty".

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
    (x forward, y left, z up), assuming no tilt. The floor fit corrects the tilt."""
    xb = pts[:, 2] + cam_x
    yb = -pts[:, 0] + cam_y
    zb = -pts[:, 1] + cam_z
    return xb, yb, zb


def find_floor(xb, yb, zb, rng, search_h=0.35, tol=0.03, iters=60, max_tilt_deg=10.0,
               max_offset=0.12, min_inliers=150, sample=2500):
    """RANSAC: find the floor plane z = a*x + b*y + c among the low points.

    1. Take the low points (z below search_h) as floor candidates.
    2. Many times: pick 3 random points, make a plane, count points within `tol` of it.
    3. Keep the plane with the most points; refine it with a least-squares fit.
    The plane must be almost level (tilt < max_tilt_deg) and near 0 cm under the
    robot (|c| < max_offset), so a low table top is never taken as the floor.
    Returns (a, b, c, inliers) or None."""
    cand = zb < search_h
    if cand.sum() < min_inliers:
        return None
    P = np.stack([xb[cand], yb[cand], zb[cand]], axis=1)
    if len(P) > sample:
        P = P[rng.choice(len(P), sample, replace=False)]
    max_slope = math.tan(math.radians(max_tilt_deg))

    best_count, best_mask = 0, None
    for _ in range(iters):
        p1, p2, p3 = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(p2 - p1, p3 - p1)
        if abs(n[2]) < 1e-6:
            continue                                   # vertical plane = a wall, not floor
        a, b = -n[0] / n[2], -n[1] / n[2]
        c = p1[2] - a * p1[0] - b * p1[1]
        if math.hypot(a, b) > max_slope or abs(c) > max_offset:
            continue
        dist = np.abs(P[:, 2] - (a * P[:, 0] + b * P[:, 1] + c)) / math.sqrt(1 + a * a + b * b)
        mask = dist < tol
        count = int(mask.sum())
        if count > best_count:
            best_count, best_mask = count, mask

    if best_mask is None or best_count < min_inliers:
        return None
    F = P[best_mask]                                   # refine with all floor points
    A = np.stack([F[:, 0], F[:, 1], np.ones(len(F))], axis=1)
    (a, b, c), *_ = np.linalg.lstsq(A, F[:, 2], rcond=None)
    if math.hypot(a, b) > max_slope or abs(c) > max_offset:
        return None
    return float(a), float(b), float(c), best_count


def points_to_scan(xb, yb, hb, min_h, max_h, angle_min, angle_max, angle_inc, range_max,
                   min_points=4, cell=0.10, noise_k=0.0):
    """Nearest REAL obstacle per direction, only points min_h..max_h above the floor.

    Stereo depth error grows with distance squared, so far floor points jump higher.
    The minimum height therefore grows with distance: min_h + noise_k * d^2
    (0.12 m at 0 m, 0.14 m at 1 m, 0.20 m at 2 m, 0.22 m at 2.2 m).

    Noise filter: a direction only counts if at least `min_points` points sit in the
    same 10 cm distance cell. Returns ranges (inf = nothing seen in that direction)."""
    d2 = xb * xb + yb * yb
    keep = (hb >= min_h + noise_k * d2) & (hb <= max_h)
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
    sel = good[idx, cells] & (cells == first[idx])
    np.minimum.at(ranges, idx[sel], rng[sel].astype(np.float32))
    ranges[~has] = np.inf
    return ranges


def view_reach(xb, yb, angle_min, angle_max, angle_inc, range_max, min_points=3):
    """For every direction: how far the camera got REAL depth readings (floor, wall,
    anything), capped at range_max. 0 = no depth at all in that direction (dark or
    plain fabric, glare): the camera was blind there, so nothing may be erased."""
    n = int(round((angle_max - angle_min) / angle_inc)) + 1
    reach = np.zeros(n, dtype=np.float32)
    if xb.size == 0:
        return reach
    rng = np.minimum(np.hypot(xb, yb), range_max)
    idx = np.round((np.arctan2(yb, xb) - angle_min) / angle_inc).astype(int)
    ok = (idx >= 0) & (idx < n)
    idx, rng = idx[ok], rng[ok]
    if idx.size == 0:
        return reach
    counts = np.bincount(idx, minlength=n)
    np.maximum.at(reach, idx, rng.astype(np.float32))
    reach[counts < min_points] = 0.0
    return reach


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
        # Obstacle height band, measured ABOVE THE FLOOR THAT WAS FOUND
        self.declare_parameter('min_height', 0.12)
        self.declare_parameter('max_height', 1.10)
        self.declare_parameter('scan_range', 2.2)    # m; depth is too noisy beyond this
        self.declare_parameter('min_points', 4)      # points needed to trust a direction
        self.declare_parameter('fit_floor', True)    # False = old behaviour (floor at 0 cm)
        self.declare_parameter('noise_k', 0.0)       # optional: min height grows by noise_k * distance^2
        self.cam = (self.get_parameter('cam_x').value, self.get_parameter('cam_y').value,
                    self.get_parameter('cam_z').value)
        self.min_h = self.get_parameter('min_height').value
        self.max_h = self.get_parameter('max_height').value
        self.scan_range = self.get_parameter('scan_range').value
        self.min_pts = self.get_parameter('min_points').value
        self.fit_floor = self.get_parameter('fit_floor').value
        self.noise_k = self.get_parameter('noise_k').value
        self.ang_min, self.ang_max = math.radians(-45), math.radians(45)
        self.ang_inc = math.radians(0.5)

        self.lens = None          # fx, fy, cx, cy
        self.lens_size = None     # (width, height) the lens numbers belong to
        self.last = 0.0
        self.count = 0
        self.points_sum = 0
        self.hits = 0
        self.floor = (0.0, 0.0, 0.0)   # a, b, c of z = a*x + b*y + c (last good floor)
        self.floor_found = 0
        self.rng = np.random.default_rng()

        self.create_subscription(CameraInfo, '/oak/stereo/camera_info', self.on_info, 1)
        self.create_subscription(Image, '/oak/stereo/image_raw', self.on_depth, 1)
        self.pub = self.create_publisher(PointCloud2, '/servebot/camera_points', 2)
        self.pub_scan = self.create_publisher(LaserScan, '/servebot/camera_scan', 2)
        self.create_timer(5.0, self.report)
        self.get_logger().info(
            f'Depth obstacles ready | every {self.step}th pixel | '
            f'{self.min_r}-{self.max_r} m | {1 / self.period:.0f} clouds/s | '
            f'fake lidar {self.min_h}-{self.max_h} m above the floor, up to {self.scan_range} m | '
            f'floor finding {"on" if self.fit_floor else "off"}')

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
        if self.fit_floor:
            f = find_floor(xb, yb, zb, self.rng)
            if f is not None:
                self.floor = f[:3]
                self.floor_found += 1
        a, b, c = self.floor
        hb = zb - (a * xb + b * yb + c)              # height above the floor
        ranges = points_to_scan(xb, yb, hb, self.min_h, self.max_h, self.ang_min,
                                self.ang_max, self.ang_inc, self.scan_range, self.min_pts,
                                noise_k=self.noise_k)
        scan = LaserScan()
        scan.header.stamp = header.stamp
        scan.header.frame_id = 'base_link'
        scan.angle_min, scan.angle_max = self.ang_min, self.ang_max
        scan.angle_increment = self.ang_inc
        scan.range_min, scan.range_max = 0.05, float(self.scan_range)
        scan.ranges = ranges.tolist()
        scan.intensities = view_reach(xb, yb, self.ang_min, self.ang_max, self.ang_inc,
                                      self.scan_range).tolist()
        self.pub_scan.publish(scan)
        self.hits = int(np.isfinite(ranges).sum())

    def report(self):
        if self.count:
            a, b, c = self.floor
            tilt = math.degrees(math.atan(math.hypot(a, b)))
            self.get_logger().info(
                f'{self.count / 5.0:.1f} clouds/s, about {self.points_sum // self.count} points each'
                f' | floor found in {self.floor_found} of {self.count} frames'
                f' (tilt {tilt:.1f} deg, height {c * 100:+.1f} cm)'
                f' | fake lidar: obstacles in {self.hits} of 181 directions')
        else:
            self.get_logger().info('no depth yet (is the camera running?)')
        self.count = self.points_sum = self.floor_found = 0


def main():
    rclpy.init()
    rclpy.spin(DepthObstacles())


if __name__ == '__main__':
    main()