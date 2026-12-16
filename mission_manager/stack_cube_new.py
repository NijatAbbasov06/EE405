#!/usr/bin/env python3
"""stack_cube: put the cube that is in the gripper on top of another cube at this zone (EE405 Team 8).

Same as place_cube with a cube as the target, kept so the planner's existing step works:
    {"action": "stack_cube", "cube": "green_cube", "on": "blue_cube", "zone": "horse"}
      cube = the cube in the gripper, on = the cube to put it on, zone = checked by the executor.
Returns True / False like place_cube.

By hand on the robot (holding a cube):
    python3 stack_cube_new.py blue_cube
"""

import argparse

from place_cube_new import place_cube


def stack_cube(step):
    step = dict(step)
    step["target"] = step.get("on") or step.get("target")
    return place_cube(step)


def main():
    parser = argparse.ArgumentParser(description="Put the held cube on top of another cube.")
    parser.add_argument("on", help="the cube to stack on, e.g. blue_cube")
    parser.add_argument("--cube", help="the cube in the gripper, e.g. green_cube")
    args = parser.parse_args()
    import rclpy
    try:
        ok = stack_cube({"action": "stack_cube", "on": args.on, "cube": args.cube})
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
