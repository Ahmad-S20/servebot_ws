#!/usr/bin/env python3
"""ServeBot: /cmd_vel (Twist) -> 'V left right' for the Arduino.

Nav2 (or a test command) publishes /cmd_vel: linear.x in m/s, angular.z in rad/s (left = +).
This node turns that into wheel speeds in ticks/s and publishes 'V l r' on /servebot/cmd
(the bridge sends it to the Arduino). It repeats the last command at 10 Hz; if /cmd_vel goes
quiet for 0.4 s it sends S, so the robot never keeps driving by itself.
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import String


def twist_to_wheels(v, w, wheel_distance, ticks_per_meter, max_linear, min_wheel=40.0, dead_band=3.0):
    """m/s, rad/s -> (left, right) in ticks/s. Left turn (w > 0) = right wheel faster.

    The wheels cannot turn slower than min_wheel (40 ticks/s). If Nav2 asks for a movement that is
    slower (but not practically zero), the whole command is scaled up so the faster wheel runs at
    min_wheel. The direction and the curve stay the same. Below dead_band it is treated as stop.
    """
    v = max(-max_linear, min(max_linear, v))
    vl = (v - w * wheel_distance / 2.0) * ticks_per_meter
    vr = (v + w * wheel_distance / 2.0) * ticks_per_meter
    m = max(abs(vl), abs(vr))
    if m < dead_band:
        return 0.0, 0.0
    if m < min_wheel:
        k = min_wheel / m
        vl, vr = vl * k, vr * k
    return vl, vr


class CmdVel(Node):
    def __init__(self):
        super().__init__("servebot_cmdvel")
        self.declare_parameter("ticks_per_meter", 162.0)
        self.declare_parameter("wheel_distance", 0.53)
        self.declare_parameter("max_linear", 0.6)
        self.declare_parameter("timeout", 0.4)
        self.tpm = self.get_parameter("ticks_per_meter").value
        self.b = self.get_parameter("wheel_distance").value
        self.max_lin = self.get_parameter("max_linear").value
        self.timeout = self.get_parameter("timeout").value

        self.pub = self.create_publisher(String, "/servebot/cmd", 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_twist, 10)
        self.last = None            # (time, left, right)
        self.sent_stop = True
        self.create_timer(0.1, self.tick)
        self.get_logger().info("cmd_vel -> V ready (ticks_per_meter=%.1f wheel_distance=%.2f)" % (self.tpm, self.b))

    def on_twist(self, m):
        l, r = twist_to_wheels(m.linear.x, m.angular.z, self.b, self.tpm, self.max_lin)
        self.last = (self.get_clock().now(), l, r)

    def send(self, text):
        self.pub.publish(String(data=text))

    def tick(self):
        now = self.get_clock().now()
        if self.last is not None:
            age = (now - self.last[0]).nanoseconds / 1e9
            if age < self.timeout:
                l, r = int(round(self.last[1])), int(round(self.last[2]))
                self.send("V %d %d" % (l, r))
                self.sent_stop = False
                return
        if not self.sent_stop:
            self.send("S")
            self.sent_stop = True


def main():
    rclpy.init()
    node = CmdVel()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.send("S")          # may fail if ROS is already shutting down; the Arduino stops by itself
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
