"""QR test: runs 3 detectors on the same camera frame and prints who read it.

Run:  python3 ~/servebot_ws/testing/qr_compare.py
Needs the camera running (camera.launch.py).
"""
import os
import time

import cv2
import numpy as np
import rclpy
from pyzbar import pyzbar
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

MODELS = os.path.expanduser('~/servebot_ws/models/wechat')


def run_opencv(det, frame):
    text, _, _ = det.detectAndDecode(frame)
    return text


def run_pyzbar(frame):
    found = pyzbar.decode(frame, symbols=[pyzbar.ZBarSymbol.QRCODE])
    return found[0].data.decode() if found else ''


def run_wechat(det, frame):
    texts, _ = det.detectAndDecode(frame)
    return texts[0] if texts else ''


class QrCompare(Node):
    def __init__(self):
        super().__init__('qr_compare')
        self.opencv = cv2.QRCodeDetector()
        self.wechat = cv2.wechat_qrcode_WeChatQRCode(
            f'{MODELS}/detect.prototxt', f'{MODELS}/detect.caffemodel',
            f'{MODELS}/sr.prototxt', f'{MODELS}/sr.caffemodel')
        self.last = 0.0
        self.create_subscription(
            CompressedImage, '/oak/rgb/image_rect/compressed', self.on_image, 1)

    def on_image(self, msg):
        if time.time() - self.last < 0.5:      # test 2 frames per second
            return
        self.last = time.time()
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        line = []
        for name, fn in [('opencv', lambda f: run_opencv(self.opencv, f)),
                         ('pyzbar', run_pyzbar),
                         ('wechat', lambda f: run_wechat(self.wechat, f))]:
            t = time.time()
            text = fn(frame)
            ms = (time.time() - t) * 1000
            line.append(f'{name}: {text or "-":10s} {ms:4.0f}ms')
        print(' | '.join(line))


rclpy.init()
rclpy.spin(QrCompare())