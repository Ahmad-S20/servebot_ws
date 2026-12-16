#!/usr/bin/env python3
"""
ServeBot ROS test: forward for a few seconds, then stop.  (needs servebot_bridge.py running)

It repeats "F <speed>" 10 times per second (the Uno stops by itself if it does not hear
a command for 0.5 s), then sends "S", waits until the robot stands still, and prints how
far it moved.

Run:  python3 servebot_test_forward.py --seconds 2 --speed 60
Needs about 1.5 m of free floor in front of the robot.
"""
import argparse
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Int32, Int32MultiArray, String

TICKS_PER_METER = 162.0     # measured on Dec 9 (left 166, right 158)
WHEEL_DISTANCE = 0.53       # m


class Test(Node):
    def __init__(self):
        super().__init__("servebot_test_forward")
        self.pub = self.create_publisher(String, "/servebot/cmd", 10)
        self.create_subscription(Int32MultiArray, "/servebot/ticks", self.on_ticks, 10)
        self.create_subscription(Float32, "/servebot/yaw", self.on_yaw, 10)
        self.create_subscription(Int32, "/servebot/state", self.on_state, 10)
        self.ticks = None
        self.yaw = None
        self.state = None

    def on_ticks(self, m):
        self.ticks = list(m.data)

    def on_yaw(self, m):
        self.yaw = m.data

    def on_state(self, m):
        self.state = m.data

    def say(self, text):
        self.pub.publish(String(data=text))

    def spin_for(self, seconds, each=None, period=0.1):
        end = time.time() + seconds
        nxt = time.time()
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.01)
            if each and time.time() >= nxt:
                each()
                nxt += period

    def wait_for(self, cond, timeout):
        end = time.time() + timeout
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if cond():
                return True
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--speed", type=int, default=60)
    a = ap.parse_args()

    rclpy.init()
    node = Test()
    try:
        print("waiting for the bridge (telemetry from the Uno) ...")
        if not node.wait_for(lambda: node.ticks is not None and node.yaw is not None and node.state is not None, 20):
            print("NO TELEMETRY. Is servebot_bridge.py running? Is the port right?")
            return
        if node.state == 8:
            print("Uno is in ERROR state. Send S, check the robot, then try again.")
            return
        node.spin_for(0.5)
        t0, y0 = list(node.ticks), node.yaw
        print(f"start: ticks {t0}  yaw {y0:.2f} deg")

        node.say("H")                     # the way we face now is "straight"
        node.spin_for(0.1)
        print(f"forward at {a.speed} ticks/s for {a.seconds} s ...")
        node.spin_for(a.seconds, each=lambda: node.say(f"F {a.speed}"))
        print("stop")
        for _ in range(3):
            node.say("S")
            node.spin_for(0.05)
        node.wait_for(lambda: node.state == 0, 8)
        node.spin_for(0.5)

        t1, y1 = list(node.ticks), node.yaw
        dl, dr = t1[0] - t0[0], t1[1] - t0[1]
        print(f"end:   ticks {t1}  yaw {y1:.2f} deg   (state {node.state})")
        print(f"moved: left {dl} ticks, right {dr} ticks")
        print(f"       about {((dl + dr) / 2) / TICKS_PER_METER:.2f} m forward")
        print(f"       turn from ticks: {((dr - dl) / TICKS_PER_METER / WHEEL_DISTANCE) * 57.2958:.1f} deg (left = +)")
        print(f"       turn from MPU:   {y1 - y0:.1f} deg (left = +)")
    finally:
        for _ in range(3):
            node.say("S")
            node.spin_for(0.05)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
