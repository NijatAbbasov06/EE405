"""Run normal waypoint navigation, then close the measured front gap."""

import argparse
import math
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import DriveOnHeading
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from navigate_to import ZONE_MAP, navigate_to


BASE = "base_footprint"
STOP_GAP = 0.03
SPEED = 0.02
MAX_AGE = 0.40
MAX_TRAVEL = 0.15
SCAN_SPREAD = 0.01


class ObservationError(RuntimeError):
    pass


class WaypointOutput:
    """Keep the existing waypoint logger and label its intermediate result."""

    def __init__(self, output):
        self.output = output

    def write(self, text):
        if text.strip() == "NAVIGATION SUCCESSFUL":
            text = "WAYPOINT REACHED\n"
        self.output.write(text)
        return len(text)

    def flush(self):
        self.output.flush()


def nearest_forward_x(scan, transform, half_width):
    """Project scan returns into the base frame and use the nearest forward x."""
    q = transform.rotation
    t = transform.translation
    r00 = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    r01 = 2.0 * (q.x * q.y - q.z * q.w)
    r10 = 2.0 * (q.x * q.y + q.z * q.w)
    r11 = 1.0 - 2.0 * (q.x * q.x + q.z * q.z)

    nearest = math.inf
    for index, distance in enumerate(scan.ranges):
        if not math.isfinite(distance) or not scan.range_min <= distance <= scan.range_max:
            continue
        angle = scan.angle_min + index * scan.angle_increment
        lx, ly = distance * math.cos(angle), distance * math.sin(angle)
        x = t.x + r00 * lx + r01 * ly
        y = t.y + r10 * lx + r11 * ly
        if x > 0.0 and abs(y) <= half_width:
            nearest = min(nearest, x)

    if not math.isfinite(nearest):
        raise ObservationError("No valid forward return across the chassis width")
    return nearest


class Approach(Node):
    def __init__(self, half_width, front_offset):
        super().__init__("waypoint_close_approach")
        self.half_width = half_width
        self.front_offset = front_offset
        self.scan = None
        self.sequence = 0
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.subscription = self.create_subscription(
            LaserScan, "/scan", self.receive_scan, qos_profile_sensor_data
        )
        self.driver = ActionClient(self, DriveOnHeading, "/drive_on_heading")

    def receive_scan(self, message):
        self.scan = message
        self.sequence += 1

    def forward_x(self):
        if self.scan is None:
            raise ObservationError("Waiting for /scan")

        stamp = Time.from_msg(self.scan.header.stamp)
        age = (self.get_clock().now().nanoseconds - stamp.nanoseconds) / 1e9
        if stamp.nanoseconds == 0 or not -0.05 <= age <= MAX_AGE:
            raise ObservationError("Laser scan timestamp is stale or invalid")

        try:
            transform = self.tf.lookup_transform(BASE, self.scan.header.frame_id, stamp)
        except TransformException as error:
            raise ObservationError(f"Waiting for scan-to-base TF: {error}") from error

        return nearest_forward_x(self.scan, transform.transform, self.half_width)

    def stable_forward_x(self):
        """Use three distinct, fresh scans with consistent forward returns."""
        readings = []
        last_sequence = self.sequence
        deadline = time.monotonic() + 12.0
        reason = "forward readings did not settle"
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.sequence == last_sequence:
                continue
            last_sequence = self.sequence

            try:
                readings.append(self.forward_x())
            except ObservationError as error:
                readings.clear()
                reason = str(error)
                continue

            readings = readings[-3:]
            if len(readings) == 3 and max(readings) - min(readings) <= SCAN_SPREAD:
                # Use the farthest of the compatible readings when confirming arrival.
                return max(readings)

        raise ObservationError(f"Could not measure a stable front distance: {reason}")

    def wait_for(self, future, timeout, description):
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done() or future.result() is None:
            raise RuntimeError(f"Timed out waiting for {description}")
        return future.result()

    def run_forward(self, initial_gap):
        goal = DriveOnHeading.Goal()
        goal.target.x = min(MAX_TRAVEL, initial_gap - STOP_GAP)
        goal.speed = SPEED
        goal.time_allowance.sec = math.ceil(goal.target.x / SPEED) + 2

        handle = self.wait_for(self.driver.send_goal_async(goal), 2.0, "forward goal")
        if not handle.accepted:
            raise RuntimeError("Nav2 rejected the forward goal")

        result_future = handle.get_result_async()
        last_sequence = self.sequence
        last_good = time.monotonic()
        deadline = last_good + goal.time_allowance.sec + 1.0
        closest_gap = initial_gap
        reached_gap = None
        failure = None

        try:
            while not result_future.done() and rclpy.ok():
                if time.monotonic() >= deadline:
                    failure = "Timed out waiting for the forward move"
                    break

                rclpy.spin_once(self, timeout_sec=0.04)
                if self.sequence != last_sequence:
                    last_sequence = self.sequence
                    try:
                        gap = self.forward_x() - self.front_offset
                    except ObservationError:
                        gap = None

                    if gap is not None:
                        if gap <= 0.0:
                            failure = "Invalid gap at the robot's front boundary"
                            break
                        if gap > closest_gap + 0.03:
                            failure = "Lost the original forward obstacle"
                            break
                        last_good = time.monotonic()
                        closest_gap = min(closest_gap, gap)
                        if gap <= STOP_GAP:
                            reached_gap = gap
                            print(f"Measured gap: {100 * gap:.2f} cm. Stopping.", flush=True)
                            break

                if time.monotonic() - last_good > MAX_AGE:
                    failure = "Lost fresh forward scan feedback"
                    break
        finally:
            if not result_future.done():
                handle.cancel_goal_async()
                self.wait_for(result_future, 3.0, "forward motion to stop")

        if failure:
            raise RuntimeError(failure)

        status = result_future.result().status
        if reached_gap is None:
            if status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError(f"Forward approach ended with Nav2 status {status}")
            raise RuntimeError(
                f"Forward move ended before confirming 3 cm. "
                f"Closest live reading: {100 * closest_gap:.2f} cm"
            )
        if status not in (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_CANCELED):
            raise RuntimeError(f"Forward approach ended with Nav2 status {status}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="Same target names as navigate_to.py")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--go", action="store_true", help="Navigate, then approach")
    mode.add_argument("--measure", action="store_true", help="Measure only, without motion")
    parser.add_argument("--zone-map", type=Path, default=ZONE_MAP)
    parser.add_argument("--width-cm", type=float, default=32.0, help="Measured chassis width")
    parser.add_argument("--front-offset-cm", type=float, default=17.22, help="Calibrated forward offset")
    parser.add_argument("--tape-gap-cm", type=float, help="Physical gap during --measure")
    args = parser.parse_args()

    if not (args.go or args.measure):
        navigate_to(args.target, zone_map=args.zone_map)
        return

    if args.width_cm is None or not math.isfinite(args.width_cm) or args.width_cm <= 0.0:
        parser.error("--go and --measure require a positive --width-cm")
    if args.front_offset_cm is not None and (
        not math.isfinite(args.front_offset_cm) or args.front_offset_cm < 0.0
    ):
        parser.error("--front-offset-cm must be finite and nonnegative")
    if args.go and args.front_offset_cm is None:
        parser.error("--go requires the measured --front-offset-cm")
    if args.tape_gap_cm is not None and (
        not args.measure or not math.isfinite(args.tape_gap_cm) or args.tape_gap_cm <= 0.0
    ):
        parser.error("--tape-gap-cm requires --measure and a positive physical gap")

    front_offset = None if args.front_offset_cm is None else args.front_offset_cm / 100.0
    rclpy.init()
    node = None
    try:
        node = Approach(args.width_cm / 200.0, front_offset)
        if args.measure:
            forward = node.stable_forward_x()
            print(f"Nearest obstacle forward x: {100.0 * forward:.2f} cm from base origin")
            if front_offset is not None:
                print(f"Estimated front gap: {100.0 * (forward - front_offset):.2f} cm")
            if args.tape_gap_cm is not None:
                offset = 100.0 * forward - args.tape_gap_cm
                if offset < 0.0:
                    raise RuntimeError("Tape gap exceeds forward x. Check the measured obstacle.")
                print(f"Calibrated --front-offset-cm {offset:.2f}")
            return

        if not node.driver.wait_for_server(timeout_sec=3.0):
            raise RuntimeError("/drive_on_heading action server is unavailable")

        with redirect_stdout(WaypointOutput(sys.stdout)):
            navigate_to(args.target, go=True, zone_map=args.zone_map)

        initial_gap = node.stable_forward_x() - front_offset
        print(f"Gap after waypoint: {100.0 * initial_gap:.2f} cm", flush=True)
        if initial_gap <= 0.0:
            raise RuntimeError("Forward return is inside the calibrated front boundary")
        if initial_gap > STOP_GAP:
            if initial_gap - STOP_GAP > MAX_TRAVEL:
                raise RuntimeError("Chair is outside the final approach distance")
            node.run_forward(initial_gap)

        print("NAVIGATION SUCCESSFUL", flush=True)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Navigation interrupted", file=sys.stderr)
        raise SystemExit(130) from None
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as error:
        print(f"Navigation failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None
