#!/usr/bin/env python3

import argparse
import json
import math
import signal
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from action_msgs.msg import GoalStatus


WAYPOINT_FILE = (
    Path.home()
    / "ros2_ws/src/mission_manager/scan_waypoints.json"
)

from mission_config import CFG   # settings: mission_config.yaml
EXPECTED_MAP = CFG["navigation"]["map_name"]
NAV_TIMEOUT = CFG["navigation"]["nav_timeout"]

stop_requested = False


def on_sigint(signum, frame):
    global stop_requested
    stop_requested = True


def wait_future(node, future, timeout, check_stop=True):
    end = time.monotonic() + timeout

    while rclpy.ok() and not future.done():
        if check_stop and stop_requested:
            return False

        if time.monotonic() >= end:
            return False

        rclpy.spin_once(node, timeout_sec=0.2)

    return future.done()


def make_pose(node, waypoint):
    pose = PoseStamped()
    pose.header.frame_id = "map"
    pose.header.stamp = node.get_clock().now().to_msg()

    pose.pose.position.x = float(waypoint["x"])
    pose.pose.position.y = float(waypoint["y"])
    pose.pose.position.z = 0.0

    yaw = float(waypoint["yaw_rad"])

    pose.pose.orientation.x = 0.0
    pose.pose.orientation.y = 0.0
    pose.pose.orientation.z = math.sin(yaw / 2.0)
    pose.pose.orientation.w = math.cos(yaw / 2.0)

    return pose


def cancel_goal(node, handle):
    print("\nRequesting navigation cancellation...", flush=True)

    future = handle.cancel_goal_async()

    if wait_future(node, future, 5.0, check_stop=False):
        response = future.result()

        if response is not None and response.goals_canceling:
            print("Cancellation acknowledged.")
        else:
            print("Cancellation was not confirmed.")
    else:
        print("Cancellation response timed out.")

    print("Verify the robot has physically stopped.")


def check_path(node, target):
    print("\n========== PATH CHECK ==========", flush=True)

    client = ActionClient(
        node,
        ComputePathToPose,
        "/compute_path_to_pose"
    )

    if not client.wait_for_server(timeout_sec=10.0):
        raise RuntimeError("Nav2 path planner is unavailable")

    goal = ComputePathToPose.Goal()
    goal.goal = target
    goal.planner_id = ""
    goal.use_start = False

    future = client.send_goal_async(goal)

    if not wait_future(node, future, 10.0):
        raise RuntimeError("Path request was not acknowledged")

    handle = future.result()

    if handle is None or not handle.accepted:
        raise RuntimeError("Path request was rejected")

    result_future = handle.get_result_async()

    if not wait_future(node, result_future, 30.0):
        cancel_goal(node, handle)
        raise RuntimeError("Path computation timed out or interrupted")

    response = result_future.result()

    if response.status != GoalStatus.STATUS_SUCCEEDED:
        raise RuntimeError(
            f"Path computation failed: status {response.status}"
        )

    path = response.result.path.poses

    if len(path) < 2:
        raise RuntimeError("Nav2 returned an empty or invalid path")

    distance = 0.0

    for previous, current in zip(path[:-1], path[1:]):
        dx = current.pose.position.x - previous.pose.position.x
        dy = current.pose.position.y - previous.pose.position.y
        distance += math.hypot(dx, dy)

    print(f"Path contains {len(path)} poses")
    print(f"Planned path length: {distance:.2f} m")
    print("PATH CHECK PASSED", flush=True)

    return True


def navigate(node, target):
    print("\n========== AUTONOMOUS NAVIGATION ==========")
    print("Robot movement is now enabled.", flush=True)

    client = ActionClient(
        node,
        NavigateToPose,
        "/navigate_to_pose"
    )

    if not client.wait_for_server(timeout_sec=10.0):
        raise RuntimeError("NavigateToPose server unavailable")

    goal = NavigateToPose.Goal()
    goal.pose = target

    last_feedback = [0.0]

    def feedback_callback(message):
        now = time.monotonic()

        if now - last_feedback[0] >= 3.0:
            last_feedback[0] = now
            remaining = message.feedback.distance_remaining
            print(
                f"Distance remaining: {remaining:.2f} m",
                flush=True
            )

    future = client.send_goal_async(
        goal,
        feedback_callback=feedback_callback
    )

    if not wait_future(node, future, 10.0):
        raise RuntimeError("Navigation goal not acknowledged")

    handle = future.result()

    if handle is None or not handle.accepted:
        raise RuntimeError("Navigation goal rejected")

    print("Goal accepted. Navigating...", flush=True)

    result_future = handle.get_result_async()

    if not wait_future(node, result_future, NAV_TIMEOUT):
        cancel_goal(node, handle)

        if stop_requested:
            print("Navigation interrupted by operator.")
        else:
            print("Navigation timeout.")

        return False

    response = result_future.result()

    if response.status == GoalStatus.STATUS_SUCCEEDED:
        print("\nNAVIGATION SUCCESSFUL")
        return True

    print(
        f"\nNAVIGATION FAILED: status {response.status}"
    )
    return False


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "zone",
        choices=["home", "A", "B", "C"]
    )

    parser.add_argument(
        "--go",
        action="store_true",
        help="Actually move the robot after path validation"
    )

    args = parser.parse_args()

    if not WAYPOINT_FILE.exists():
        raise RuntimeError("scan_waypoints.json not found")

    data = json.loads(WAYPOINT_FILE.read_text())

    if data.get("map") != EXPECTED_MAP:
        raise RuntimeError("Waypoint map mismatch")

    waypoint = data["waypoints"].get(args.zone)

    if waypoint is None:
        raise RuntimeError("Selected waypoint not recorded")

    print(f"Target: Zone {args.zone}")
    print(json.dumps(waypoint, indent=2))

    rclpy.init()
    node = Node("team8_waypoint_test")

    try:
        target = make_pose(node, waypoint)

        check_path(node, target)

        if not args.go:
            print("\nDRY RUN COMPLETE")
            print("No movement commands were sent.")
            print("Use --go to perform supervised navigation.")
            return

        if stop_requested:
            print("Interrupted. No navigation goal sent.")
            return

        if not navigate(node, target):
            raise RuntimeError("Navigation did not complete")

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, on_sigint)

    try:
        main()
    except Exception as error:
        print("\nERROR:", error)
        raise SystemExit(1)
