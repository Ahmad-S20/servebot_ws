import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage


class QrReader(Node):
    def __init__(self):
        super().__init__('qr_reader')
        self.det = cv2.QRCodeDetector()
        self.text = ''
        self.seen = 0.0
        self.last_try = 0.0
        self.create_subscription(
            CompressedImage, '/oak/rgb/image_rect/compressed', self.on_image, 1)
        self.create_timer(0.5, self.show)

    def on_image(self, msg):
        now = time.time()
        if now - self.last_try < 0.3:
            return
        self.last_try = now
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        text, points, _ = self.det.detectAndDecode(frame)
        if text:
            self.text = text
            self.seen = now

    def show(self):
        if time.time() - self.seen < 1.0:
            print('QR: %s' % self.text)
        else:
            print('QR: none')


rclpy.init()
rclpy.spin(QrReader())
