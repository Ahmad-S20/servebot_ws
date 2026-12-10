#!/usr/bin/env python3
"""
ServeBot bridge: ROS 2  <->  Arduino Uno (friend's v15 motor code, ROS version)

What it does (nothing more):
  * opens the serial port to the Uno (115200 baud)
  * switches the short T line on (command "O 1") and reads it
  * publishes what it reads:
        /servebot/ticks   Int32MultiArray  [left, right]   forward = positive
        /servebot/yaw     Float32          degrees, ROS sign (turn LEFT = positive)
        /servebot/state   Int32            0 stopped 1 starting 2 forward 3 backward
                                           4 turn right 5 turn left 6 stopping
                                           7 direction change 8 ERROR
  * listens on /servebot/cmd (std_msgs/String) and sends the text to the Uno:
        "F 60"  "B 60"  "R 40"  "L 40"  "S"  "+"  "-"  "H" (take the current direction as straight)
    The Uno stops by itself if no command arrives for 0.5 s, so whoever
    drives (test script, keyboard) must repeat the command ~10 times per second.

Run:   python3 servebot_bridge.py --ros-args -p port:=/dev/ttyUSB0
"""
import time

import rclpy
import serial
from rclpy.node import Node
from std_msgs.msg import Float32, Int32, Int32MultiArray, String

ALLOWED_FIRST = set("FBRLSX+-HV")     # motion commands + H (new straight line); no Z, E, O ...


def parse_t_line(line):
    """'T 9338 2 3 -0.96 1 1' -> (ms, left, right, yaw_deg_uno, state, mpu) or None."""
    parts = line.split()
    if len(parts) != 7 or parts[0] != "T":
        return None
    try:
        return (int(parts[1]), int(parts[2]), int(parts[3]),
                float(parts[4]), int(parts[5]), int(parts[6]))
    except ValueError:
        return None


def clean_command(text):
    """Return the command line to send to the Uno, or None if it is not allowed."""
    text = text.strip()
    if not text or text[0].upper() not in ALLOWED_FIRST:
        return None
    if len(text) > 16:
        return None
    return text.upper()


class ServeBotBridge(Node):
    def __init__(self):
        super().__init__("servebot_bridge")
        self.declare_parameter("port", "/dev/ttyUSB0")
        self.declare_parameter("baud", 115200)
        self.port = self.get_parameter("port").value
        self.baud = int(self.get_parameter("baud").value)

        self.pub_ticks = self.create_publisher(Int32MultiArray, "/servebot/ticks", 10)
        self.pub_yaw = self.create_publisher(Float32, "/servebot/yaw", 10)
        self.pub_state = self.create_publisher(Int32, "/servebot/state", 10)
        self.create_subscription(String, "/servebot/cmd", self.on_cmd, 10)

        self.ser = None
        self.buf = b""
        self.opened_at = 0.0
        self.last_t = 0.0          # time of the last T line
        self.ready = False         # saw "SERVEBOT READY"
        self.next_open = 0.0

        self.create_timer(0.005, self.read_serial)   # 200 Hz
        self.create_timer(1.0, self.keep_alive)      # switch the T line on / reopen port
        self.open_port()

    # ---------- serial ----------
    def open_port(self):
        self.next_open = time.time() + 2.0
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0)
            self.buf = b""
            self.ready = False
            self.last_t = 0.0
            self.opened_at = time.time()
            self.get_logger().info(
                f"opened {self.port} at {self.baud} (the Uno restarts and calibrates the gyro ~4 s: keep the robot still)")
        except (serial.SerialException, OSError) as e:
            self.ser = None
            self.get_logger().error(f"cannot open {self.port}: {e} (retrying)")

    def send(self, text):
        if self.ser is None:
            return False
        try:
            self.ser.write((text + "\n").encode())
            return True
        except (serial.SerialException, OSError) as e:
            self.get_logger().error(f"serial write failed: {e}")
            self.close_port()
            return False

    def close_port(self):
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass
        self.ser = None

    def keep_alive(self):
        if self.ser is None:
            if time.time() >= self.next_open:
                self.open_port()
            return
        now = time.time()
        no_t = (now - self.last_t) > 2.0
        waited = (now - self.opened_at) > 8.0
        if no_t and (self.ready or waited):
            self.send("O 1")          # switch the T line on

    def read_serial(self):
        if self.ser is None:
            return
        try:
            n = self.ser.in_waiting
            if n:
                self.buf += self.ser.read(n)
        except (serial.SerialException, OSError) as e:
            self.get_logger().error(f"serial read failed: {e}")
            self.close_port()
            return
        while b"\n" in self.buf:
            raw, self.buf = self.buf.split(b"\n", 1)
            self.handle_line(raw.decode(errors="ignore").strip())
        if len(self.buf) > 400:        # garbage without a newline
            self.buf = b""

    def handle_line(self, line):
        if not line:
            return
        if line.startswith("T "):
            t = parse_t_line(line)
            if t is None:
                return
            self.last_t = time.time()
            _, left, right, yaw, state, _mpu = t
            m = Int32MultiArray()
            m.data = [left, right]
            self.pub_ticks.publish(m)
            self.pub_yaw.publish(Float32(data=-yaw))     # Uno: right = +, ROS: left = +
            self.pub_state.publish(Int32(data=state))
            return
        if "SERVEBOT READY" in line:
            self.ready = True
        if "ERROR" in line or "timeout" in line.lower() or line.startswith("!"):
            self.get_logger().warn(f"Uno: {line}")
        else:
            self.get_logger().info(f"Uno: {line}")

    # ---------- commands ----------
    def on_cmd(self, msg):
        cmd = clean_command(msg.data)
        if cmd is None:
            self.get_logger().warn(f"ignored command: {msg.data!r}")
            return
        self.send(cmd)

    def stop_and_close(self):
        for _ in range(3):
            self.send("S")
            time.sleep(0.02)
        self.close_port()


def main():
    rclpy.init()
    node = ServeBotBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_and_close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
