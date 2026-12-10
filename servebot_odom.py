#!/usr/bin/env python3
"""
ServeBot odometry (needs servebot_bridge.py running).

  reads   /servebot/ticks  (left, right wheel ticks, forward = +)
          /servebot/yaw    (MPU angle in degrees, turn LEFT = +)
  makes   /odom            nav_msgs/Odometry   (x, y, angle, speeds)
          TF  odom -> base_link

  distance  = average of the two wheels' ticks / ticks_per_meter
  direction = MPU yaw (use_imu_yaw:=true, default) or the difference of the wheels (false)

Position is 0,0,0 when this program starts. Reset without restarting:
  ros2 service call /servebot/reset_odom std_srvs/srv/Empty

Run:  python3 servebot_odom.py --ros-args -p ticks_per_meter:=162.0 -p wheel_distance:=0.53
"""
import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float32, Int32MultiArray
from std_srvs.srv import Empty
from tf2_ros import TransformBroadcaster


class OdomMath:
    """Pure maths (no ROS), so it can be tested alone."""

    def __init__(self, ticks_per_meter, wheel_distance, use_imu_yaw=True):
        self.tpm = ticks_per_meter
        self.wd = wheel_distance
        self.use_imu = use_imu_yaw
        self.reset()

    def reset(self):
        self.x = self.y = self.theta = 0.0
        self.prev = None          # (left, right) ticks at the last update
        self.yaw0 = None

    def update(self, left, right, yaw_deg, dt):
        """returns (x, y, theta, v, w). First call only sets the starting point."""
        if self.prev is None:
            self.prev = (left, right)
            self.yaw0 = yaw_deg
            return self.x, self.y, self.theta, 0.0, 0.0
        dl = (left - self.prev[0]) / self.tpm
        dr = (right - self.prev[1]) / self.tpm
        self.prev = (left, right)
        d = (dl + dr) / 2.0
        if self.use_imu:
            new_theta = math.radians(yaw_deg - self.yaw0)
        else:
            new_theta = self.theta + (dr - dl) / self.wd
        dtheta = new_theta - self.theta
        mid = self.theta + dtheta / 2.0
        self.x += d * math.cos(mid)
        self.y += d * math.sin(mid)
        self.theta = new_theta
        if dt > 0:
            return self.x, self.y, self.theta, d / dt, dtheta / dt
        return self.x, self.y, self.theta, 0.0, 0.0


class ServeBotOdom(Node):
    def __init__(self):
        super().__init__("servebot_odom")
        self.declare_parameter("ticks_per_meter", 162.0)
        self.declare_parameter("wheel_distance", 0.53)
        self.declare_parameter("use_imu_yaw", True)
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")
        tpm = float(self.get_parameter("ticks_per_meter").value)
        wd = float(self.get_parameter("wheel_distance").value)
        use_imu = bool(self.get_parameter("use_imu_yaw").value)
        self.odom_frame = self.get_parameter("odom_frame").value
        self.base_frame = self.get_parameter("base_frame").value
        self.math = OdomMath(tpm, wd, use_imu)

        self.pub = self.create_publisher(Odometry, "/odom", 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Int32MultiArray, "/servebot/ticks", self.on_ticks, 10)
        self.create_subscription(Float32, "/servebot/yaw", self.on_yaw, 10)
        self.create_service(Empty, "/servebot/reset_odom", self.on_reset)
        self.ticks = None
        self.last_time = None
        self.get_logger().info(
            f"odometry: {tpm} ticks/m, wheel distance {wd} m, direction from {'MPU' if use_imu else 'wheels'}")

    def on_ticks(self, msg):
        if len(msg.data) == 2:
            self.ticks = (msg.data[0], msg.data[1])

    def on_yaw(self, msg):
        # the bridge publishes ticks first, yaw second, from the same Uno line: update now
        if self.ticks is None:
            return
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        dt = 0.0 if self.last_time is None else t - self.last_time
        self.last_time = t
        x, y, th, v, w = self.math.update(self.ticks[0], self.ticks[1], msg.data, dt)
        self.publish(now.to_msg(), x, y, th, v, w)

    def publish(self, stamp, x, y, th, v, w):
        qz, qw = math.sin(th / 2.0), math.cos(th / 2.0)
        o = Odometry()
        o.header.stamp = stamp
        o.header.frame_id = self.odom_frame
        o.child_frame_id = self.base_frame
        o.pose.pose.position.x = x
        o.pose.pose.position.y = y
        o.pose.pose.orientation.z = qz
        o.pose.pose.orientation.w = qw
        o.twist.twist.linear.x = v
        o.twist.twist.angular.z = w
        o.pose.covariance[0] = 0.01
        o.pose.covariance[7] = 0.01
        o.pose.covariance[35] = 0.02
        o.twist.covariance[0] = 0.01
        o.twist.covariance[35] = 0.02
        self.pub.publish(o)

        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.odom_frame
        t.child_frame_id = self.base_frame
        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw
        self.tf.sendTransform(t)

    def on_reset(self, request, response):
        self.math.reset()
        self.get_logger().info("odometry reset to 0,0,0")
        return response


def main():
    rclpy.init()
    node = ServeBotOdom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
