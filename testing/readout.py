import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection3DArray

LABELS = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
          'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike',
          'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']


class Readout(Node):
    def __init__(self):
        super().__init__('readout')
        self.center_cm = None
        self.objects = []
        self.last_det = 0.0
        self.create_subscription(Image, '/oak/stereo/image_raw',
                                 self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Detection3DArray, '/oak/nn/spatial_detections',
                                 self.on_det, qos_profile_sensor_data)
        self.create_timer(0.5, self.show)

    def on_depth(self, msg):
        d = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
        h, w = d.shape
        patch = d[h // 2 - 10:h // 2 + 10, w // 2 - 10:w // 2 + 10]
        ok = patch[patch > 0]
        self.center_cm = float(np.median(ok)) / 10 if ok.size else None

    def on_det(self, msg):
        self.last_det = time.time()
        self.objects = []
        for det in msg.detections:
            r = det.results[0]
            cid = int(r.hypothesis.class_id)
            name = LABELS[cid] if cid < len(LABELS) else 'class %d' % cid
            z = r.pose.pose.position.z * 100
            self.objects.append('%s %d%% %.0f cm' % (name, r.hypothesis.score * 100, z))

    def show(self):
        if time.time() - self.last_det > 1.0:
            self.objects = []
        c = 'no depth' if self.center_cm is None else '%.0f cm' % self.center_cm
        print('CENTER: %-9s | AI: %s' % (c, ', '.join(self.objects) or 'nothing'))


def main():
    rclpy.init()
    try:
        rclpy.spin(Readout())
    except KeyboardInterrupt:
        pass


main()
