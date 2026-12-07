#!/usr/bin/env python3
"""ServeBot base node: /cmd_vel -> Arduino wheel speeds, Arduino ticks + gyro -> /odom and TF."""
import math
import threading
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, TransformStamped
from nav_msgs.msg import Odometry
from tf2_ros import TransformBroadcaster


class BaseNode(Node):
    def __init__(self):
        super().__init__('servebot_base')
        self.declare_parameter('port', '/dev/ttyUSB1')
        self.declare_parameter('baud', 115200)
        self.declare_parameter('simulated', False)
        self.declare_parameter('wheel_diameter', 0.165)
        self.declare_parameter('ticks_per_rev', 91.0)
        self.declare_parameter('wheel_separation', 0.50)
        self.declare_parameter('max_ticks_per_s', 200.0)
        self.declare_parameter('yaw_sign', -1.0)
        self.declare_parameter('use_gyro', True)
        self.declare_parameter('cmd_timeout', 0.5)

        p = self.get_parameter
        self.simulated = p('simulated').value
        self.m_per_tick = math.pi * p('wheel_diameter').value / p('ticks_per_rev').value
        self.sep = p('wheel_separation').value
        self.max_t = p('max_ticks_per_s').value
        self.yaw_sign = p('yaw_sign').value
        self.use_gyro = p('use_gyro').value
        self.cmd_timeout = p('cmd_timeout').value

        self.v_cmd = 0.0
        self.w_cmd = 0.0
        self.last_cmd = 0.0

        self.lock = threading.Lock()
        self.ticks_l = 0.0
        self.ticks_r = 0.0
        self.yaw_deg = 0.0
        self.have_data = False

        self.prev_l = None
        self.prev_r = None
        self.yaw0 = None
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.prev_time = self.get_clock().now()

        self.pub = self.create_publisher(Odometry, 'odom', 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Twist, 'cmd_vel', self.on_cmd, 10)

        self.ser = None
        self.alive = False
        if self.simulated:
            self.get_logger().info('SIMULATED mode: no Arduino, wheels are fake')
        else:
            self.open_serial()

        self.create_timer(0.05, self.step)

    def open_serial(self):
        import serial
        port = self.get_parameter('port').value
        baud = self.get_parameter('baud').value
        self.get_logger().info(f'Opening {port} @ {baud} ... keep the robot still while the gyro calibrates')
        self.ser = serial.Serial(port, baud, timeout=0.2)
        self.alive = True
        threading.Thread(target=self.reader, daemon=True).start()

    def reader(self):
        while self.alive:
            try:
                line = self.ser.readline().decode(errors='ignore').strip()
            except Exception as e:
                self.get_logger().error(f'Serial error: {e}')
                time.sleep(1.0)
                continue
            if not line:
                continue
            if line.startswith('O '):
                parts = line.split()
                if len(parts) == 4:
                    try:
                        l, r, yaw = float(parts[1]), float(parts[2]), float(parts[3]) / 100.0
                    except ValueError:
                        continue
                    with self.lock:
                        self.ticks_l, self.ticks_r, self.yaw_deg = l, r, yaw
                        self.have_data = True
            elif line.startswith('E '):
                self.get_logger().error('Arduino: ' + line[2:])
            else:
                self.get_logger().info('Arduino: ' + line)

    def on_cmd(self, msg: Twist):
        self.v_cmd = msg.linear.x
        self.w_cmd = msg.angular.z
        self.last_cmd = time.time()

    def wheel_targets(self):
        if time.time() - self.last_cmd > self.cmd_timeout:
            return 0.0, 0.0
        vl = self.v_cmd - self.w_cmd * self.sep / 2.0
        vr = self.v_cmd + self.w_cmd * self.sep / 2.0
        tl = min(max(vl, 0.0) / self.m_per_tick, self.max_t)
        tr = min(max(vr, 0.0) / self.m_per_tick, self.max_t)
        return tl, tr

    def step(self):
        now = self.get_clock().now()
        dt = (now - self.prev_time).nanoseconds / 1e9
        self.prev_time = now
        tl, tr = self.wheel_targets()

        if self.simulated:
            with self.lock:
                self.ticks_l += tl * dt
                self.ticks_r += tr * dt
                self.yaw_deg += math.degrees((tr - tl) * self.m_per_tick / self.sep * dt) / self.yaw_sign
                self.have_data = True
        else:
            try:
                self.ser.write(f'V {tl:.1f} {tr:.1f}\n'.encode())
            except Exception as e:
                self.get_logger().error(f'Serial write failed: {e}')

        with self.lock:
            if not self.have_data:
                return
            l, r, yaw = self.ticks_l, self.ticks_r, self.yaw_deg

        if self.prev_l is None:
            self.prev_l, self.prev_r, self.yaw0 = l, r, yaw
            return

        dl = (l - self.prev_l) * self.m_per_tick
        dr = (r - self.prev_r) * self.m_per_tick
        self.prev_l, self.prev_r = l, r
        d = (dl + dr) / 2.0

        old_theta = self.theta
        if self.use_gyro:
            self.theta = self.yaw_sign * math.radians(yaw - self.yaw0)
        else:
            self.theta += (dr - dl) / self.sep
        dtheta = math.atan2(math.sin(self.theta - old_theta), math.cos(self.theta - old_theta))
        mid = old_theta + dtheta / 2.0
        self.x += d * math.cos(mid)
        self.y += d * math.sin(mid)

        stamp = now.to_msg()
        qz, qw = math.sin(self.theta / 2.0), math.cos(self.theta / 2.0)

        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_link'
        t.transform.translation.x = self.x
        t.transform.translation.y = self.y
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw
        self.tf.sendTransform(t)

        o = Odometry()
        o.header.stamp = stamp
        o.header.frame_id = 'odom'
        o.child_frame_id = 'base_link'
        o.pose.pose.position.x = self.x
        o.pose.pose.position.y = self.y
        o.pose.pose.orientation.z = qz
        o.pose.pose.orientation.w = qw
        o.twist.twist.linear.x = d / dt if dt > 0 else 0.0
        o.twist.twist.angular.z = dtheta / dt if dt > 0 else 0.0
        o.pose.covariance[0] = o.pose.covariance[7] = 0.02
        o.pose.covariance[35] = 0.01
        o.twist.covariance[0] = 0.02
        o.twist.covariance[35] = 0.02
        self.pub.publish(o)

    def stop_robot(self):
        if self.ser:
            try:
                self.ser.write(b'S\n')
                self.alive = False
            except Exception:
                pass


def main():
    rclpy.init()
    node = BaseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
