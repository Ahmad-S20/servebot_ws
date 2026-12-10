#!/usr/bin/env python3
"""
ServeBot turn-by-angle (needs servebot_bridge.py running; close the keyboard script first).

  ros2 topic pub --once /servebot/turn_by std_msgs/msg/Float32 "{data: 90.0}"     # turn LEFT 90 deg
  ros2 topic pub --once /servebot/turn_by std_msgs/msg/Float32 "{data: -45.0}"    # turn RIGHT 45 deg

How it works:
  * reads the MPU angle from /servebot/yaw (degrees, left = +)
  * sends "L 40" / "R 40" 10 times per second until the rest of the turn is small
  * then sends S a little EARLY (stop_early_deg), because the robot still rolls a few degrees after S
  * after every turn it measures how far it really rolled and adjusts stop_early_deg by itself
    (autotune), so the turns get more accurate by themselves
  * publishes /servebot/turn_done (Bool) when the turn is finished

Parameters (ros2 run style):  --ros-args -p stop_early_deg:=30.0 -p speed:=40 -p autotune:=true
"""
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, Int32, String

IDLE, TURNING, STOPPING = 0, 1, 2


class ServeBotTurn(Node):
    def __init__(self):
        super().__init__("servebot_turn")
        self.declare_parameter("stop_early_deg", 30.0)
        self.declare_parameter("speed", 40)
        self.declare_parameter("autotune", True)
        self.declare_parameter("timeout", 20.0)
        self.stop_early = float(self.get_parameter("stop_early_deg").value)
        self.speed = int(self.get_parameter("speed").value)
        self.autotune = bool(self.get_parameter("autotune").value)
        self.timeout = float(self.get_parameter("timeout").value)

        self.pub_cmd = self.create_publisher(String, "/servebot/cmd", 10)
        self.pub_done = self.create_publisher(Bool, "/servebot/turn_done", 10)
        self.create_subscription(Float32, "/servebot/yaw", self.on_yaw, 10)
        self.create_subscription(Int32, "/servebot/state", self.on_state, 10)
        self.create_subscription(Float32, "/servebot/turn_by", self.on_turn_by, 10)

        self.yaw = None
        self.yaw_time = 0.0
        self.state = None
        self.mode = IDLE
        self.target = 0.0
        self.delta = 0.0
        self.sign = 1
        self.start_yaw = 0.0
        self.start_time = 0.0
        self.last_cmd = 0.0
        self.stop_time = 0.0
        self.yaw_at_stop = 0.0
        self.last_stop_cmd = 0.0
        self.create_timer(0.02, self.tick)
        self.get_logger().info(
            f"ready: turn speed {self.speed}, stop early {self.stop_early:.1f} deg, autotune {self.autotune}")

    def say(self, text):
        self.pub_cmd.publish(String(data=text))

    def on_yaw(self, m):
        self.yaw = m.data
        self.yaw_time = time.time()

    def on_state(self, m):
        self.state = m.data

    def on_turn_by(self, m):
        if self.mode != IDLE:
            self.get_logger().warn("still turning, ignored the new turn command")
            return
        if self.yaw is None or time.time() - self.yaw_time > 0.5:
            self.get_logger().error("no fresh angle from /servebot/yaw: is the bridge running?")
            return
        if abs(m.data) < 1.0:
            self.get_logger().warn("turn is smaller than 1 degree, ignored")
            return
        self.delta = float(m.data)
        self.sign = 1 if self.delta > 0 else -1
        self.start_yaw = self.yaw
        self.target = self.yaw + self.delta
        self.start_time = time.time()
        self.last_cmd = 0.0
        self.mode = TURNING
        self.get_logger().info(f"turning {'left' if self.sign > 0 else 'right'} {abs(self.delta):.1f} deg "
                               f"(from {self.start_yaw:.1f} to {self.target:.1f})")

    def start_stopping(self, why):
        self.say("S")
        self.last_stop_cmd = time.time()
        self.stop_time = self.last_stop_cmd
        self.yaw_at_stop = self.yaw if self.yaw is not None else self.start_yaw
        self.mode = STOPPING
        self.get_logger().info(f"stop ({why})")

    def tick(self):
        if self.mode == IDLE:
            return
        now = time.time()
        if self.mode == TURNING:
            if self.yaw is None or now - self.yaw_time > 0.5:
                self.start_stopping("no fresh angle")
                return
            if now - self.start_time > self.timeout:
                self.start_stopping("timeout")
                return
            remaining = (self.target - self.yaw) * self.sign        # + = still to go
            if remaining <= self.stop_early:
                self.start_stopping("target reached" if remaining >= -1 else "overshoot")
                return
            if now - self.last_cmd >= 0.1:
                self.say(f"{'L' if self.sign > 0 else 'R'} {self.speed}")
                self.last_cmd = now
            return
        # STOPPING: repeat S for a short moment, then wait until the robot stands still
        if now - self.stop_time < 0.35 and now - self.last_stop_cmd >= 0.1:
            self.say("S")
            self.last_stop_cmd = now
        still = self.state == 0 and now - self.stop_time > 0.6
        if still or now - self.stop_time > 5.0:
            self.finish()

    def finish(self):
        turned = (self.yaw - self.start_yaw)
        error = (self.yaw - self.target) * self.sign                # + = turned too far
        coast = abs(self.yaw - self.yaw_at_stop)
        self.get_logger().info(
            f"done: turned {turned:+.1f} deg (wanted {self.delta:+.1f}), error {error:+.1f} deg, "
            f"rolled {coast:.1f} deg after S")
        if self.autotune and abs(self.delta) > 2 * self.stop_early:
            new = max(1.0, min(60.0, 0.5 * self.stop_early + 0.5 * coast))
            self.get_logger().info(f"autotune: stop_early {self.stop_early:.1f} -> {new:.1f} deg")
            self.stop_early = new
        self.mode = IDLE
        self.pub_done.publish(Bool(data=True))

    def shutdown(self):
        for _ in range(3):
            self.say("S")
            time.sleep(0.02)


def main():
    rclpy.init()
    node = ServeBotTurn()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
