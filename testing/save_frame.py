"""Save ONE camera frame exactly as the node sees it (no extra compression).

Run:  python3 ~/servebot_ws/testing/save_frame.py
Output: ~/servebot_ws/testing/frame_raw.png and frame_jpeg.png
"""
import os

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image

OUT = os.path.expanduser('~/servebot_ws/testing')


class Saver(Node):
    def __init__(self):
        super().__init__('frame_saver')
        self.done = set()
        self.create_subscription(Image, '/oak/rgb/image_rect', self.on_raw, 1)
        self.create_subscription(
            CompressedImage, '/oak/rgb/image_rect/compressed', self.on_jpeg, 1)

    def on_raw(self, msg):
        if 'raw' in self.done:
            return
        f = np.frombuffer(msg.data, np.uint8).reshape(
            msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        if msg.encoding == 'rgb8':
            f = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        cv2.imwrite(f'{OUT}/frame_raw.png', f)
        self.done.add('raw')
        print('saved frame_raw.png', f.shape)

    def on_jpeg(self, msg):
        if 'jpeg' in self.done:
            return
        f = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(f'{OUT}/frame_jpeg.png', f)
        self.done.add('jpeg')
        print('saved frame_jpeg.png', f.shape)


rclpy.init()
node = Saver()
while rclpy.ok() and len(node.done) < 2:
    rclpy.spin_once(node, timeout_sec=1.0)
print('done')