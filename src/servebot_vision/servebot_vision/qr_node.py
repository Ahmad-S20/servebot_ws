"""ServeBot QR node: finds table QR codes and says where they are.

Every 1/check_rate seconds:
  1. Look for QRs (several at once) with QrFinder: last-seen spot, whole
     image, QR-looking regions, zoomed tiles, OpenCV - cheap steps first. A tracker says when a QR appears / is gone.
  2. Read each QR's distance from the depth image (inside the QR shape only,
     outliers removed). Depth is aligned to color.
  3. Turn pixel + distance into a 3D point with the camera's lens numbers.
  4. Publish:
       /servebot/qr                  std_msgs/String  JSON list: table, distance, angle
       /servebot/qr/point            PointStamped     QR center, camera frame
       /servebot/qr/image/compressed picture with the QR box (for Foxglove)

Run:   ros2 run servebot_vision qr_node
Change a setting at start:
       ros2 run servebot_vision qr_node --ros-args -p use_raw:=true -p check_rate:=5.0
"""
import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String

try:                                   # optional 2nd decoder for small crops
    from pyzbar import pyzbar as PYZBAR
except ImportError:
    PYZBAR = None

MODELS = os.path.expanduser('~/servebot_ws/models/wechat')
DEPTH_MAX_AGE = 0.15   # max time gap (s) between the color and depth images used together


# ---------- helper functions (no ROS inside, easy to test) ----------

class QrFinder:
    """Finds QR codes, trying cheap methods first and stopping at the first success.

      1. around the last place each QR was seen (zoomed)   - cheap, very stable
      2. WeChat on the whole frame                         - fast, normal QRs
      3. "QR-looking" regions (many sharp edges), zoomed   - small / far QRs
      4. 4 overlapping zoomed tiles                        - small + tilted QRs
      5. OpenCV on the whole frame                         - strong tilt

    Why zoom helps: WeChat's network shrinks the whole image to a fixed size
    before looking, so a small QR in a big frame almost disappears. Measured on
    your saved frame: whole frame = no read, zoomed crop/tile = read.
    A time budget stops the slow steps from eating the Pi's CPU.
    """

    def __init__(self, wechat, opencv=None, pyzbar=None, zoom=1.5,
                 target_px=240, budget_ms=350):
        self.wechat, self.opencv, self.pyzbar = wechat, opencv, pyzbar
        self.zoom, self.target_px, self.budget = zoom, target_px, budget_ms / 1000.0
        self.last_boxes = {}           # text -> (x, y, w, h) where it was last seen

    # ---- small building blocks ----
    def _wechat(self, img, zoom=1.0, dx=0, dy=0, name='wechat'):
        out = []
        texts, points = self.wechat.detectAndDecode(img)
        for text, pts in zip(texts, points):
            if text:
                c = np.array(pts, dtype=np.float64).reshape(4, 2) / zoom + [dx, dy]
                out.append((text, c, name))
        return out

    def _read_box(self, frame, box, name):
        """Crop a box (+ margin), zoom it so the QR is ~target_px, and decode."""
        x, y, w, h = box
        m = int(0.4 * max(w, h))
        H, W = frame.shape[:2]
        x0, y0 = max(0, x - m), max(0, y - m)
        x1, y1 = min(W, x + w + m), min(H, y + h + m)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return []
        z = max(1.0, min(4.0, self.target_px / max(w, h, 1)))
        crop = cv2.resize(frame[y0:y1, x0:x1], None, fx=z, fy=z,
                          interpolation=cv2.INTER_CUBIC)
        found = self._wechat(crop, z, x0, y0, name)
        if not found and self.pyzbar is not None:      # 2nd opinion on the small crop
            for d in self.pyzbar.decode(crop, symbols=[self.pyzbar.ZBarSymbol.QRCODE]):
                if d.polygon and len(d.polygon) == 4:
                    c = np.array([(p.x, p.y) for p in d.polygon], np.float64) / z + [x0, y0]
                else:
                    r = d.rect
                    c = np.array([(r.left, r.top), (r.left + r.width, r.top),
                                  (r.left + r.width, r.top + r.height),
                                  (r.left, r.top + r.height)], np.float64) / z + [x0, y0]
                found.append((d.data.decode(errors='ignore'), c, name + '+zbar'))
        return found

    @staticmethod
    def candidates(frame, max_n=3):
        """Boxes that LOOK like a QR: small squarish areas packed with sharp edges."""
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        gx = cv2.convertScaleAbs(cv2.Sobel(small, cv2.CV_16S, 1, 0))
        gy = cv2.convertScaleAbs(cv2.Sobel(small, cv2.CV_16S, 0, 1))
        mag = cv2.blur(cv2.addWeighted(gx, 0.5, gy, 0.5, 0), (7, 7))
        level = max(70.0, float(np.percentile(mag, 97)))    # only the busiest areas
        _, th = cv2.threshold(mag, level, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w < 8 or h < 8 or w > 250 or h > 250 or max(w, h) / min(w, h) > 2.5:
                continue
            fill = cv2.contourArea(c) / float(w * h)
            if fill < 0.4:
                continue
            score = float(mag[y:y + h, x:x + w].mean()) * fill * min(w, h) / max(w, h)
            boxes.append((score, (x * 2, y * 2, w * 2, h * 2)))
        boxes.sort(key=lambda b: b[0], reverse=True)
        return [b[1] for b in boxes[:max_n]]

    @staticmethod
    def tiles(shape, cols=2, rows=2, overlap=0.25):
        h, w = shape[:2]
        tw, th = int(w / cols * (1 + overlap)), int(h / rows * (1 + overlap))
        for r in range(rows):
            for c in range(cols):
                yield (int(c * (w - tw) / max(cols - 1, 1)),
                       int(r * (h - th) / max(rows - 1, 1)), tw, th)

    # ---- the search ----
    def find(self, frame):
        t0 = time.time()
        found = {}

        def add(items):
            for text, c, name in items:
                found.setdefault(text, (text, c, name))

        def over_budget():
            return time.time() - t0 > self.budget

        # 1. where we saw QRs last time
        for text, box in list(self.last_boxes.items()):
            add(self._read_box(frame, box, 'track'))
        # 2. whole frame
        add(self._wechat(frame))
        # 3. QR-looking regions
        if not found and self.zoom and not over_budget():
            for box in self.candidates(frame):
                add(self._read_box(frame, box, 'region'))
                if found or over_budget():
                    break
        # 4. zoomed tiles
        if not found and self.zoom and not over_budget():
            for x, y, tw, th in self.tiles(frame.shape):
                tile = cv2.resize(frame[y:y + th, x:x + tw], None, fx=self.zoom,
                                  fy=self.zoom, interpolation=cv2.INTER_CUBIC)
                add(self._wechat(tile, self.zoom, x, y, 'tiles'))
                if over_budget():
                    break
        # 5. OpenCV (strong tilt)
        if not found and self.opencv is not None and not over_budget():
            ok, texts, points = self.opencv.detectAndDecodeMulti(frame)[:3]
            if ok and points is not None:
                for text, pts in zip(texts, points):
                    if text:
                        add([(text, np.array(pts, np.float64).reshape(4, 2), 'opencv')])

        # remember where each QR is, for step 1 next time
        self.last_boxes = {}
        for text, c, _ in found.values():
            x0, y0 = c.min(axis=0)
            x1, y1 = c.max(axis=0)
            self.last_boxes[text] = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        return list(found.values())


def qr_depth_m(depth_mm, corners, color_shape, min_mm=100, max_mm=5000):
    """Robust QR distance in meters, or None.

    - only pixels INSIDE the QR shape (85% of it, edges are noisy)
    - only values between min_mm and max_mm (0 = "no depth")
    - drop outliers far from the median (MAD rule), then take the median
    """
    sy = depth_mm.shape[0] / color_shape[0]     # depth may be another size
    sx = depth_mm.shape[1] / color_shape[1]
    pts = corners * [sx, sy]
    center = pts.mean(axis=0)
    pts = center + (pts - center) * 0.85
    h, w = depth_mm.shape
    x0 = max(0, int(np.floor(pts[:, 0].min())))
    y0 = max(0, int(np.floor(pts[:, 1].min())))
    x1 = min(w, int(np.ceil(pts[:, 0].max())) + 1)
    y1 = min(h, int(np.ceil(pts[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    roi = depth_mm[y0:y1, x0:x1]
    mask = np.zeros(roi.shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(pts - [x0, y0]).astype(np.int32)], 1)
    vals = roi[mask != 0].astype(np.float64)
    vals = vals[(vals >= min_mm) & (vals <= max_mm)]
    if vals.size < 5:
        return None
    med = np.median(vals)
    mad = np.median(np.abs(vals - med))
    keep = vals[np.abs(vals - med) <= max(50.0, 3.0 * 1.4826 * mad)]
    if keep.size < 3:
        return None
    return float(np.median(keep)) / 1000.0


class QrTracker:
    """Remembers which QRs are visible. A QR is 'gone' only after
    `timeout` seconds without seeing it, so one missed frame is not a flicker."""

    def __init__(self, timeout=1.5):
        self.timeout = timeout
        self.tracks = {}      # text -> {'first', 'last', 'count', 'visible'}

    def update(self, texts, now):
        """Returns (new_visible, gone) lists of texts."""
        new, gone = [], []
        for t in texts:
            tr = self.tracks.get(t)
            if tr is None or not tr['visible']:
                new.append(t)
                self.tracks[t] = {'first': now, 'last': now, 'count': 1, 'visible': True}
            else:
                tr['last'] = now
                tr['count'] += 1
        for t, tr in self.tracks.items():
            if tr['visible'] and now - tr['last'] > self.timeout:
                tr['visible'] = False
                gone.append(t)
        return new, gone

    def visible(self):
        return [t for t, tr in self.tracks.items() if tr['visible']]


def pixel_to_3d(u, v, z, fx, fy, cx, cy):
    """Pinhole model: pixel (u, v) at distance z -> (x right, y down, z forward)."""
    return (u - cx) * z / fx, (v - cy) * z / fy, z


# ------------------------------- the node ---------------------------------

class QrNode(Node):
    def __init__(self):
        super().__init__('qr_node')

        # Settings you can change with -p name:=value
        self.declare_parameter('use_raw', False)            # raw image instead of JPEG
        self.declare_parameter('check_rate', 3.0)           # QR checks per second
        self.declare_parameter('use_opencv_fallback', True)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('lost_timeout', 1.5)          # s before a QR is "gone"
        self.declare_parameter('zoom', 1.5)                  # zoom search; 0 = off
        self.declare_parameter('budget_ms', 350)             # max search time per check
        self.zoom = self.get_parameter('zoom').value
        use_raw = self.get_parameter('use_raw').value
        self.period = 1.0 / self.get_parameter('check_rate').value
        self.debug_image = self.get_parameter('publish_debug_image').value

        self.wechat = cv2.wechat_qrcode_WeChatQRCode(
            f'{MODELS}/detect.prototxt', f'{MODELS}/detect.caffemodel',
            f'{MODELS}/sr.prototxt', f'{MODELS}/sr.caffemodel')
        self.opencv = (cv2.QRCodeDetector()
                       if self.get_parameter('use_opencv_fallback').value else None)
        self.finder = QrFinder(self.wechat, self.opencv, PYZBAR, zoom=self.zoom,
                               budget_ms=self.get_parameter('budget_ms').value)

        self.depth = None
        self.depth_time = 0.0
        self.depth_stamp = None
        self.lens = None           # fx, fy, cx, cy
        self.lens_size = None      # image (width, height) the lens numbers belong to
        self.tracker = QrTracker(self.get_parameter('lost_timeout').value)
        self.last_check = 0.0
        self.last_seen = 0.0
        self.checks = 0
        self.hits = 0

        if use_raw:
            self.create_subscription(Image, '/oak/rgb/image_rect', self.on_raw, 1)
        else:
            self.create_subscription(
                CompressedImage, '/oak/rgb/image_rect/compressed', self.on_jpeg, 1)
        self.create_subscription(Image, '/oak/stereo/image_raw', self.on_depth, 1)
        self.create_subscription(CameraInfo, '/oak/rgb/camera_info', self.on_info, 1)

        self.pub_text = self.create_publisher(String, '/servebot/qr', 10)
        self.pub_point = self.create_publisher(PointStamped, '/servebot/qr/point', 10)
        self.pub_image = self.create_publisher(
            CompressedImage, '/servebot/qr/image/compressed', 1)
        self.create_timer(2.0, self.report)

        self.get_logger().info(
            f'QR node ready | image: {"raw" if use_raw else "jpeg"} | '
            f'{1 / self.period:.1f} checks/s | zoom: {self.zoom} | '
            f'opencv: {self.opencv is not None} | pyzbar: {PYZBAR is not None}')

    # ---- inputs ----
    def on_info(self, msg):
        k = msg.k
        self.lens = (k[0], k[4], k[2], k[5])
        self.lens_size = (msg.width, msg.height)

    def lens_for(self, width, height):
        """Lens numbers for this image size (safety check from the friend's code:
        if the image size differs from camera_info, scale them, never use them raw)."""
        if self.lens is None or not self.lens_size or not self.lens_size[0]:
            return None
        sx = width / self.lens_size[0]
        sy = height / self.lens_size[1]
        fx, fy, cx, cy = self.lens
        return fx * sx, fy * sy, cx * sx, cy * sy

    def on_depth(self, msg):
        row = msg.step // 2
        self.depth = np.frombuffer(msg.data, np.uint16).reshape(
            msg.height, row)[:, :msg.width]
        self.depth_time = time.time()
        self.depth_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def on_jpeg(self, msg):
        if self.time_to_check():
            frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                self.process(frame, msg.header)

    def on_raw(self, msg):
        if self.time_to_check():
            frame = np.frombuffer(msg.data, np.uint8).reshape(
                msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3).copy()
            if msg.encoding == 'rgb8':
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            self.process(frame, msg.header)

    def time_to_check(self):
        now = time.time()
        if now - self.last_check < self.period:
            return False
        self.last_check = now
        return True

    # ---- the main work ----
    def process(self, frame, header):
        self.checks += 1
        now = time.time()
        t0 = now
        qrs = self.finder.find(frame)
        ms = round((time.time() - t0) * 1000)

        new, gone = self.tracker.update([q[0] for q in qrs], now)
        for t in new:
            self.get_logger().info(f'>>> QR visible: {t}')
        for t in gone:
            self.get_logger().info(f'<<< QR gone: {t}')
        if not qrs:
            if self.debug_image:            # still send the picture, so the view never freezes
                cv2.putText(frame, 'no QR', (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 0, 255), 2)
                self.publish_image(frame, header)
            return
        self.hits += 1

        # Depth must belong to (almost) the same moment as this color image.
        # Compare camera timestamps, not "now" (the search itself takes time).
        depth_ok = self.depth is not None
        if depth_ok and header is not None and self.depth_stamp is not None:
            color_stamp = header.stamp.sec + header.stamp.nanosec * 1e-9
            depth_ok = abs(color_stamp - self.depth_stamp) < DEPTH_MAX_AGE
        depth = self.depth
        lens = self.lens_for(frame.shape[1], frame.shape[0])
        results = []
        for text, corners, used in qrs:
            r = {'table': text, 'detector': used, 'ms': ms,
                 'distance_m': None, 'angle_deg': None}
            dist = qr_depth_m(depth, corners, frame.shape[:2]) if depth_ok else None
            if dist is not None and lens is not None:
                u, v = corners.mean(axis=0)
                x, y, z = pixel_to_3d(u, v, dist, *lens)
                r['distance_m'] = round(math.hypot(x, z), 2)
                r['angle_deg'] = round(math.degrees(math.atan2(x, z)), 1)  # + = right
                p = PointStamped()
                p.header = header
                p.point.x, p.point.y, p.point.z = float(x), float(y), float(z)
                self.pub_point.publish(p)
            results.append(r)
            if self.debug_image:
                cv2.polylines(frame, [corners.astype(np.int32)], True, (0, 255, 0), 3)
                u0, v0 = corners.min(axis=0).astype(int)
                cv2.putText(frame, f"{text} {r['distance_m']}m {r['angle_deg']}deg",
                            (int(u0), max(int(v0) - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        self.pub_text.publish(String(data=json.dumps(results)))
        self.get_logger().info(str(results))

        if self.debug_image:
            self.publish_image(frame, header)

    def publish_image(self, frame, header):
        out = CompressedImage()
        out.header = header
        out.format = 'jpeg'
        out.data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        self.pub_image.publish(out)

    def report(self):
        """Every 2 s: how many checks found a QR (useful for tests)."""
        if self.checks:
            self.get_logger().info(
                f'read rate: {self.hits}/{self.checks} checks | visible: {self.tracker.visible()}')
        self.checks = self.hits = 0


def main():
    rclpy.init()
    rclpy.spin(QrNode())


if __name__ == '__main__':
    main()