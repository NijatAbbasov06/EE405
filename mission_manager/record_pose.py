#!/usr/bin/env python3

import sys
import json
import math
import time
import threading
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.executors import SingleThreadedExecutor
from tf2_ros import Buffer, TransformListener

from mission_config import CFG   # settings: mission_config.yaml
MAP_NAME = CFG["navigation"]["map_name"]

if len(sys.argv) != 2 or sys.argv[1] not in ["home", "A", "B", "C"]:
    print("Usage: python3 record_pose.py home|A|B|C")
    sys.exit(1)

name = sys.argv[1]

rclpy.init()

node = Node("waypoint_recorder")
tf_buffer = Buffer()
tf_listener = TransformListener(tf_buffer, node)

executor = SingleThreadedExecutor()
executor.add_node(node)

thread = threading.Thread(
    target=executor.spin,
    daemon=True
)
thread.start()

print("Reading live robot position from TF...", flush=True)

transform = None
last_error = ""

deadline = time.monotonic() + 30.0

try:
    while time.monotonic() < deadline:
        try:
            candidate = tf_buffer.lookup_transform(
                "map",
                "base_footprint",
                Time()
            )

            stamp = Time.from_msg(candidate.header.stamp)
            age = (
                node.get_clock().now() - stamp
            ).nanoseconds / 1e9

            if -1.0 <= age <= 3.0:
                transform = candidate
                break

            last_error = f"TF age invalid: {age:.2f} seconds"

        except Exception as e:
            last_error = str(e)

        time.sleep(0.2)

    if transform is None:
        raise RuntimeError(
            "Could not obtain a fresh robot pose: " + last_error
        )

    p = transform.transform.translation
    q = transform.transform.rotation

    yaw = math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    )

    pose = {
        "x": round(p.x, 4),
        "y": round(p.y, 4),
        "yaw_rad": round(yaw, 5),
        "yaw_deg": round(math.degrees(yaw), 2)
    }

    path = (
        Path.home()
        / "ros2_ws/src/mission_manager/scan_waypoints.json"
    )

    if path.exists():
        data = json.loads(path.read_text())

        if data.get("map") != MAP_NAME:
            raise RuntimeError("Waypoint map mismatch")
    else:
        data = {
            "map": MAP_NAME,
            "waypoints": {}
        }

    data["waypoints"][name] = pose

    path.write_text(json.dumps(data, indent=2))

    print(f"\n========== SAVED {name} ==========")
    print(json.dumps(pose, indent=2))
    print(f"TF age: {age:.2f} seconds")
    print(f"Saved to: {path}")

finally:
    executor.shutdown()
    thread.join(timeout=3.0)
    node.destroy_node()
    rclpy.shutdown()
