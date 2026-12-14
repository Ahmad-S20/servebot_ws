"""ServeBot detection viewer: draws the OAK-D's YOLO detections on the camera image.

The YOLO model runs ON THE CAMERA CHIP. This node only reads its results and
draws them (box + Track ID + name + score + distance), so you can watch it in Foxglove.

In:   /oak/nn/spatial_detections      vision_msgs/Detection3DArray
      /oak/rgb/image_rect/compressed  camera picture
Out:  /servebot/detections/image/compressed   picture with boxes (Foxglove)
      /servebot/objects                       std_msgs/String JSON list:
            [{"id": 3, "name": "person", "score": 0.81, "distance_m": 1.6,
              "x_m": -0.3, "y_m": 0.1, "z_m": 1.5}, ...]

What we learned from the real camera (2026-12-14):
  - bbox center/size are in the YOLO input square (416x416), NOT the full image.
    They must be mapped back to 1280x720 (see to_image()).
  - with rgb.i_keep_preview_aspect_ratio = true YOLO only sees the CENTER square
    of the image (the left/right sides are cut off). With false it sees the whole
    image, squeezed. Set the same value here with -p keep_aspect:=true/false.
  - position is in meters (distance is reliable); its x/y signs are not the ROS
    camera convention, so do not use x/y for driving until we check them.

Run:  ros2 run servebot_vision detection_viewer
"""
import json
import math
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from vision_msgs.msg import Detection3DArray

YOLO_JSON = '/opt/ros/jazzy/share/depthai_ros_driver/config/nn/yolo.json'
DETECTIONS_MAX_AGE = 0.5   # s; older detections are not drawn

# Colors (BGR) for the objects that matter most to a waiter robot
COLORS = {'person': (0, 200, 255), 'chair': (255, 160, 0), 'diningtable': (0, 220, 0)}
DEFAULT_COLOR = (200, 200, 200)


def load_labels(path):
    """Class names from the model's json file (index = class_id)."""
    try:
        with open(path) as f:
            return json.load(f)['mappings']['labels']
    except (OSError, KeyError, ValueError):
        return []


def parse(msg, labels, min_score):
    """Detection3DArray -> list of plain dicts (easy to use and to test)."""
    out = []
    for d in msg.detections:
        if not d.results:
            continue
        hyp = d.results[0].hypothesis
        if hyp.score < min_score:
            continue
        try:
            cid = int(hyp.class_id)
            name = labels[cid] if 0 <= cid < len(labels) else hyp.class_id
        except ValueError:
            name = hyp.class_id
        p = d.results[0].pose.pose.position
        out.append({
            'name': name,
            'score': round(float(hyp.score), 2),
            'distance_m': round(math.sqrt(p.x ** 2 + p.y ** 2 + p.z ** 2), 2),
            'x_m': round(p.x, 2), 'y_m': round(p.y, 2), 'z_m': round(p.z, 2),
            'cx': d.bbox.center.position.x, 'cy': d.bbox.center.position.y,
            'w': d.bbox.size.x, 'h': d.bbox.size.y,
        })
    return out


def iou(a, b):
    """Overlap of two boxes (cx, cy, w, h): 0 = none, 1 = identical."""
    ax0, ay0, ax1, ay1 = a['cx'] - a['w'] / 2, a['cy'] - a['h'] / 2, a['cx'] + a['w'] / 2, a['cy'] + a['h'] / 2
    bx0, by0, bx1, by1 = b['cx'] - b['w'] / 2, b['cy'] - b['h'] / 2, b['cx'] + b['w'] / 2, b['cy'] + b['h'] / 2
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a['w'] * a['h'] + b['w'] * b['h'] - inter
    return inter / union if union > 0 else 0.0


class IdTracker:
    """Gives each object a Track ID that stays the same while it is visible.

    Each new detection is matched to the existing track of the SAME class whose
    box overlaps it the most (IoU >= min_iou). No match -> new ID.
    A track that is not seen for `timeout` seconds is forgotten.
    """

    def __init__(self, min_iou=0.3, timeout=1.0):
        self.min_iou, self.timeout = min_iou, timeout
        self.tracks = {}        # id -> {'box': obj, 'name': str, 'last': time}
        self.next_id = 1

    def update(self, objects, now):
        for tid in [t for t, tr in self.tracks.items() if now - tr['last'] > self.timeout]:
            del self.tracks[tid]
        free = set(self.tracks)
        # best matches first, so two objects never fight over one track
        pairs = sorted(((iou(o, self.tracks[t]['box']), i, t)
                        for i, o in enumerate(objects) for t in free
                        if self.tracks[t]['name'] == o['name']), reverse=True)
        taken = set()
        for score, i, t in pairs:
            if score < self.min_iou:
                break
            if i in taken or t not in free:
                continue
            objects[i]['id'] = t
            taken.add(i)
            free.discard(t)
        for i, o in enumerate(objects):
            if i not in taken:
                o['id'] = self.next_id
                self.next_id += 1
            self.tracks[o['id']] = {'box': o, 'name': o['name'], 'last': now}
        return objects


def to_image(o, img_w, img_h, nn_size=416, keep_aspect=False, nn_h=None):
    """Map a box from the YOLO input (nn_size x nn_h) to image pixels.
    nn_h None = square input (nn_size x nn_size)."""
    nn_w, nn_h = nn_size, (nn_h or nn_size)
    if keep_aspect:                      # YOLO saw only the center square
        side = min(img_w, img_h)
        sx = sy = side / nn_w
        ox, oy = (img_w - side) / 2, (img_h - side) / 2
    else:                                # YOLO saw the whole image (scaled)
        sx, sy = img_w / nn_w, img_h / nn_h
        ox = oy = 0.0
    cx, cy = o['cx'] * sx + ox, o['cy'] * sy + oy
    w, h = o['w'] * sx, o['h'] * sy
    return int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)


def draw(frame, objects, nn_size=416, keep_aspect=False, nn_h=None):
    H, W = frame.shape[:2]
    if keep_aspect:                      # show what YOLO can't see
        side = min(W, H)
        ox = (W - side) // 2
        cv2.rectangle(frame, (ox, 0), (ox + side - 1, H - 1), (90, 90, 90), 1)
    for o in objects:
        x0, y0, x1, y1 = to_image(o, W, H, nn_size, keep_aspect, nn_h)
        color = COLORS.get(o['name'], DEFAULT_COLOR)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        tid = f"#{o['id']} " if 'id' in o else ''
        label = f"{tid}{o['name']} {o['score']:.2f} {o['distance_m']:.2f}m"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y0, th + 6)
        cv2.rectangle(frame, (x0, ty - th - 6), (x0 + tw + 4, ty), color, -1)
        cv2.putText(frame, label, (x0 + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 2)
    return frame


class DetectionViewer(Node):
    def __init__(self):
        super().__init__('detection_viewer')
        self.declare_parameter('min_score', 0.5)
        self.declare_parameter('draw_rate', 5.0)      # pictures per second
        self.declare_parameter('labels_file', YOLO_JSON)
        self.declare_parameter('nn_size', 416)          # YOLO input WIDTH (= preview width)
        self.declare_parameter('nn_height', 0)          # YOLO input HEIGHT; 0 = square
        self.declare_parameter('keep_aspect', False)    # = rgb.i_keep_preview_aspect_ratio
        self.nn_size = self.get_parameter('nn_size').value
        self.nn_h = self.get_parameter('nn_height').value or None
        self.keep_aspect = self.get_parameter('keep_aspect').value
        self.min_score = self.get_parameter('min_score').value
        self.period = 1.0 / self.get_parameter('draw_rate').value
        self.labels = load_labels(self.get_parameter('labels_file').value)

        self.objects = []
        self.objects_time = 0.0
        self.last_draw = 0.0
        self.counts = {}
        self.tracker = IdTracker()

        self.create_subscription(Detection3DArray, '/oak/nn/spatial_detections',
                                 self.on_detections, 5)
        self.create_subscription(CompressedImage, '/oak/rgb/image_rect/compressed',
                                 self.on_image, 1)
        self.pub_image = self.create_publisher(
            CompressedImage, '/servebot/detections/image/compressed', 1)
        self.pub_objects = self.create_publisher(String, '/servebot/objects', 10)
        self.create_timer(2.0, self.report)
        self.get_logger().info(
            f'Detection viewer ready | {len(self.labels)} labels | '
            f'min score {self.min_score} | nn {self.nn_size}x{self.nn_h or self.nn_size} | '
            f'keep_aspect {self.keep_aspect}')

    def on_detections(self, msg):
        self.objects_time = time.time()
        self.objects = self.tracker.update(
            parse(msg, self.labels, self.min_score), self.objects_time)
        for o in self.objects:
            self.counts[o['name']] = self.counts.get(o['name'], 0) + 1
        clean = [{k: o[k] for k in ('id', 'name', 'score', 'distance_m', 'x_m', 'y_m', 'z_m')}
                 for o in self.objects]
        self.pub_objects.publish(String(data=json.dumps(clean)))

    def on_image(self, msg):
        now = time.time()
        if now - self.last_draw < self.period:
            return
        self.last_draw = now
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        if now - self.objects_time < DETECTIONS_MAX_AGE:
            draw(frame, self.objects, self.nn_size, self.keep_aspect, self.nn_h)
        out = CompressedImage()
        out.header = msg.header
        out.format = 'jpeg'
        out.data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        self.pub_image.publish(out)

    def report(self):
        """Every 2 s: what was seen (object: number of detections)."""
        if self.counts:
            seen = ', '.join(f'{k}: {v}' for k, v in sorted(self.counts.items()))
            self.get_logger().info(f'seen in last 2 s -> {seen}')
        else:
            self.get_logger().info('seen in last 2 s -> nothing')
        self.counts = {}


def main():
    rclpy.init()
    rclpy.spin(DetectionViewer())


if __name__ == '__main__':
    main()