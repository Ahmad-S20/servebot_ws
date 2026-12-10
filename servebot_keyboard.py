#!/usr/bin/env python3
"""
ServeBot keyboard drive (needs servebot_bridge.py running).

  hold  w / UP     forward          hold  s / DOWN   backward
  hold  a / LEFT   turn left        hold  d / RIGHT  turn right
  + / -            speed up / down  (forward and backward only)
  space or x       stop now         q                quit (stops first)

How "release = stop" works: a terminal cannot see a key being released, but while you
HOLD a key the terminal keeps repeating it. This script sends the command 10 times per
second as long as keys keep arriving. If no key arrives for HOLD_TIMEOUT seconds, it sends S.
(The first repeat comes ~0.5 s after the first press, so HOLD_TIMEOUT must be longer than that.)
If this script dies, the Uno stops by itself after 0.5 s without commands.

Run:  python3 servebot_keyboard.py            (options: --speed 60  --turn 40  --hold 0.7)
"""
import argparse
import os
import select
import sys
import termios
import time
import tty

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

SPEED_MIN, SPEED_MAX, SPEED_STEP = 40, 200, 10
PERIOD = 0.1                       # send the command every 0.1 s while a key is held

ARROWS = {0x41: "w", 0x42: "s", 0x43: "d", 0x44: "a"}   # ESC [ A/B/C/D


def parse_keys(data):
    """bytes from the terminal -> list of keys: w a s d + - q space x (others are ignored)."""
    keys = []
    i = 0
    while i < len(data):
        c = data[i]
        if c == 0x1B:                                   # arrow key = ESC [ A..D
            if data[i + 1:i + 2] == b"[" and i + 2 < len(data):
                k = ARROWS.get(data[i + 2])
                if k:
                    keys.append(k)
                i += 3
            else:
                i += 1
            continue
        ch = chr(c)
        if ch.lower() in "wasdqx":
            keys.append(ch.lower())
        elif ch in "+=":
            keys.append("+")
        elif ch in "-_":
            keys.append("-")
        elif ch == " ":
            keys.append(" ")
        i += 1
    return keys


def command_for(direction, speed, turn):
    return {"w": f"F {speed}", "s": f"B {speed}", "a": f"L {turn}", "d": f"R {turn}"}[direction]


NAMES = {"w": "forward", "s": "backward", "a": "turn left", "d": "turn right"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=int, default=60, help="ticks/s for forward/backward (40..200)")
    ap.add_argument("--turn", type=int, default=40, help="turn speed, ticks/s per wheel (40 = slowest, max 80)")
    ap.add_argument("--hold", type=float, default=0.7, help="seconds without a key before S is sent")
    a = ap.parse_args()
    speed = max(SPEED_MIN, min(SPEED_MAX, a.speed))
    turn = max(SPEED_MIN, min(80, a.turn))

    rclpy.init()
    node = Node("servebot_keyboard")
    pub = node.create_publisher(String, "/servebot/cmd", 10)

    def say(text):
        pub.publish(String(data=text))

    def stop():
        for _ in range(3):
            say("S")
            time.sleep(0.02)

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    print(__doc__.split("Run:")[0].strip())
    print(f"\nspeed {speed} ticks/s, turn {turn} ticks/s, hold timeout {a.hold} s.  Keep a hand near the power.\n")
    direction = None
    last_key = 0.0
    last_pub = 0.0
    try:
        tty.setcbreak(fd)
        while True:
            now = time.time()
            if select.select([fd], [], [], 0.02)[0]:
                data = os.read(fd, 64)
                if data.endswith(b"\x1b") or data.endswith(b"\x1b["):      # arrow key split in two reads
                    if select.select([fd], [], [], 0.02)[0]:
                        data += os.read(fd, 8)
                for k in parse_keys(data):
                    if k in NAMES:
                        if direction is None:
                            say("H")          # start of a move: the way we face now is "straight"
                        if direction != k:
                            print(f"{NAMES[k]}" + (f" ({speed})" if k in "ws" else ""))
                        direction = k
                        last_key = now
                    elif k in "+-":
                        speed = max(SPEED_MIN, min(SPEED_MAX, speed + (SPEED_STEP if k == "+" else -SPEED_STEP)))
                        print(f"speed {speed}")
                    elif k in " x":
                        if direction:
                            print("stop")
                        direction = None
                        stop()
                    elif k == "q":
                        print("quit")
                        return
            if direction:
                if now - last_key <= a.hold:
                    if now - last_pub >= PERIOD:
                        say(command_for(direction, speed, turn))
                        last_pub = now
                else:
                    print("stop")
                    direction = None
                    stop()
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
