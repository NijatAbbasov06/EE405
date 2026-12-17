#!/usr/bin/env python3
"""push_button: press the red button at the zone where the robot is now (EE405 Team 8).

Pushing never drives: the plan has a navigate_to step to the button's zone first.
mission_controller.py calls push_button(step) with
    {"action": "push_button", "target": "red_button"}          press once
    {"action": "push_button", "target": "red_button", "times": 2}   optional: press twice
("Push it twice" from the planner arrives as two separate steps, which also works.)
The gripper must be empty (the planner makes sure). Returns True after pressing, False if the
button isn't seen or can't be reached (reason printed). The arm ends in the look pose Q_OBS.

Steps:
  1. Close the gripper: the two fingertips together are what presses the button.
  2. Look from the look pose (base joint turns if needed, as in pick_cube): YOLO finds the button's
     rectangle in the RGB image; its centre pixel is turned into a point on the plane at
     BUTTON_TOP (place_cube_new.py), measured from the robot base.
  3. Same straight-down path as pick_cube: from 6 cm above the press point down to PRESS_DEPTH
     below the button's top, hold HOLD seconds, back up. Repeat for "times".

BUTTON_TOP is a placeholder in place_cube_new.py. If it's lower than the real button top, the arm pushes
harder than PRESS_DEPTH into the button, so measure it before pressing for real.

Test by hand on the robot (servo controller and camera running, robot parked at the button's zone):
    python3 push_red_button_new.py --look-only     # find the button and print the press point, no pressing
    python3 push_red_button_new.py                 # press once
"""

import argparse
import time

import numpy as np

import pick_cube_new as pc            # arm code, path planning
import place_cube_new as pl           # object detection and the arena numbers (BUTTON_TOP)

from mission_config import CFG   # settings: mission_config.yaml
PRESS_DEPTH = CFG["button"]["press_depth"]       # m, closed fingertips go this far below the button top (1.5 cm clicked on the robot)
MAX_PRESS_TILT = CFG["button"]["max_tilt"]       # deg, far buttons: the press may come in tilted at most this much
HOLD = CFG["button"]["hold"]                # s, held at the bottom of the press


def _fail(reason):
    print(f"PUSH FAILED: {reason}", flush=True)
    return False


def _fingertip(node, g):
    """Fingertip (closed gripper) position from the arm's real joint angles right now."""
    return np.array(g.forward_kinematics(node.get_joint_positions(), "tcp"))[:3, 3]


def _push(node, g, times, look_only, depth, hold):
    print("PUSH red_button: closing the gripper, arm to the look pose", flush=True)
    node.gripper_close(1.0)
    time.sleep(1.0)
    q_look, seen = pl._look(node, g, None, "button")
    if seen is None:
        node.move_to(g.Q_OBS)
        return _fail("button not seen in the near and far looks, with the base joint at 0 and +-0.45 rad")
    if any(seen["button"]["touches"]):               # box cut off by the image edge: its centre is off
        q_aim = pc._aim_q(g, q_look, seen["button"]["centre"], force=True)
        if q_aim is None:
            print("  button cut off by the image edge, and no look pose points the camera closer to it",
                  flush=True)
        else:
            node.move_to(q_aim)
            seen2 = pl._observe(node, g, None, "button_aimed", "button")
            if "button" in seen2:
                q_look, seen = q_aim, seen2
                cut = "still cut off by the image edge" if any(seen["button"]["touches"]) else "whole button in view"
                print(f"  aimed look: {cut}", flush=True)
            else:
                print("  aimed look: button not seen, keeping the first look", flush=True)
    centre = seen["button"]["centre"]
    print(f"  button top centre at {np.round(100 * centre, 1)} cm (ahead, left, high); "
          f"BUTTON_TOP = {100 * pl.BUTTON_TOP:.1f} cm", flush=True)

    press_z = pl.BUTTON_TOP - depth                           # lowest fingertip height
    p_top = np.array([centre[0], centre[1], press_z + g.GRASP_DEPTH])   # _plan subtracts GRASP_DEPTH
    plan = pc._plan(node, g, p_top, 0.0, max_tilt=MAX_PRESS_TILT)
    if plan is None:
        node.move_to(g.Q_OBS)
        return _fail("no IK solution for pressing this button: out of the arm's reach")
    tilt, path, p_press = plan
    print(f"  press point {np.round(100 * p_press, 1)} cm: fingertips go {100 * depth:.1f} cm "
          f"below the button top", flush=True)
    if look_only:
        if not pc._is_q_obs(g, q_look):
            node.move_to(g.Q_OBS)
        print("LOOK ONLY: press point found, nothing pressed. The arm is back in the look pose.", flush=True)
        return True

    node.move_to(g.pulse2angle(path[0]))                      # 6 cm above the press point
    for k in range(times):
        pc._follow(node, path)                                # straight down onto the button
        if hasattr(pc, "_settle"):
            pc._settle(node, g, path[-1])                     # servos stop about 1 deg short: send the rest again
        time.sleep(hold)
        reached = _fingertip(node, g)                         # where the arm really is, pressing
        pc._follow(node, path[::-1])                          # straight back up
        print(f"  pressed {k + 1}/{times}: fingertips reached {100 * reached[2]:.1f} cm high "
              f"(planned {100 * p_press[2]:.1f} cm, button top {100 * pl.BUTTON_TOP:.1f} cm), "
              f"{100 * np.linalg.norm(reached[:2] - p_press[:2]):.1f} cm sideways from the planned spot",
              flush=True)
    node.move_to(q_look)
    if not pc._is_q_obs(g, q_look):
        node.move_to(g.Q_OBS)
    print("PUSH SUCCESSFUL", flush=True)
    return True


def push_button(step=None, look_only=False, depth=None, hold=None):
    """Executor entry point. Returns True after pressing, else False.
    depth: m below the button top (default PRESS_DEPTH)."""
    step = dict(step or {})
    try:
        times = max(1, int(step.get("times", 1)))
    except (TypeError, ValueError):
        times = 1
    depth = PRESS_DEPTH if depth is None else float(depth)
    hold = HOLD if hold is None else float(hold)
    node = None
    pc.TIMES.clear()
    pc.RUN.update(action="button", target="red_button")
    t0 = time.time()
    try:
        g = pc._load()
        pc.TIMES["start-up"] = time.time() - t0
        node = g.GraspingNode("push_button")
        return _push(node, g, times, look_only, depth, hold)
    except Exception as error:
        return _fail(f"{type(error).__name__}: {error}")
    finally:
        if node is not None:
            node.destroy_node()
        pc._print_times(t0)


def main():
    parser = argparse.ArgumentParser(description="Press the red button at the current zone.")
    parser.add_argument("--times", type=int, default=1, help="how many presses (default 1)")
    parser.add_argument("--look-only", action="store_true",
                        help="find the button and print the press point; nothing is pressed")
    parser.add_argument("--depth", type=float, default=100 * PRESS_DEPTH, metavar="CM",
                        help=f"how far below the button top the fingertips go, in cm "
                             f"(default {100 * PRESS_DEPTH:.1f})")
    parser.add_argument("--hold", type=float, default=HOLD, metavar="S",
                        help=f"seconds held at the bottom of the press (default {HOLD})")
    args = parser.parse_args()
    import rclpy
    try:
        ok = push_button({"action": "push_button", "target": "red_button", "times": args.times},
                         look_only=args.look_only, depth=args.depth / 100, hold=args.hold)
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
