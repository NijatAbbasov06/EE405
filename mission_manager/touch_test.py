#!/usr/bin/env python3
"""touch_test: where the arm's fingers really go vs where the camera sees a cube (EE405 Team 8, Dec 17).

For each spot (cm straight ahead of the arm's turning joint, cube standing on the chair):
  1. The arm opens the gripper and moves the fingertips to the grasp point of a cube standing there,
     on the same path a pick would use (pick_cube_new._plan, WITHOUT the reach correction), with the same
     servo correction.
  2. You put the cube between the open fingers, centred and square to the robot, and press Enter.
  3. The gripper closes and opens once (centres the cube sideways, like a grasp), the arm goes straight
     back up and looks for the cube the same way a pick does, and prints where the camera sees it.
  4. You take the cube away and press Enter.
camera - arm at a spot = how far a pick there misses (negative ahead: the fingers land short).
Dec 17 (spots 22 and 27): 0.8 and 2.1 cm short; the camera's 3.8 cm between the spots matched a ruler
(3.6-4 cm), so the arm, not the camera, is off. --save writes the commanded and real reach of every spot to
reach_correction.json, which pick_cube_new uses to aim farther (_aim_point).

    python3 touch_test.py --save                  # spots 18 20 22 24 26 28 30 cm from the turning joint
    python3 touch_test.py --spots 22 27           # check only, nothing saved
"""

import argparse
import json
import time

import numpy as np

import pick_cube_new as pc

SPOTS = [18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0]   # cm; the arm model reaches up to 31 cm here (simulation)


def _spot(node, g, d_cm, model_class):
    """Returns (where the arm put the cube's top-face centre, where the camera sees it) or None."""
    p_top = np.array([g.J1_X + d_cm / 100.0, 0.0, pc.CHAIR_TOP + pc.CUBE_SIZE])
    plan = pc._plan(node, g, p_top, 0.0)
    if plan is None:
        print(f"\nSPOT {d_cm:g} cm: the arm can't reach it, skipped", flush=True)
        return None
    tilt, path, p_grasp = plan
    print(f"\nSPOT {d_cm:g} cm from the turning joint ({100 * p_top[0]:.1f} cm ahead in the pick printouts), "
          f"gripper tilt up to {tilt} deg", flush=True)
    node.gripper_open(1.0)
    time.sleep(1.2)
    node.move_to(g.pulse2angle(path[0]))              # 6 cm above, then straight down like a pick
    pc._follow(node, path)
    pc._settle(node, g, path[-1])
    pc._report_reach(node, g, path[-1], p_grasp)
    input("  Put the cube on the chair between the open fingers, centred and square to the robot.\n"
          "  Take your hand away and press Enter: ")
    node.gripper_close(1.0)                           # centres the cube sideways, like a grasp
    time.sleep(1.2)
    node.gripper_open(1.0)
    time.sleep(1.2)
    pc._follow(node, path[::-1])                      # straight back up, the cube stays on the chair
    found = pc._find(node, g, model_class)            # same looks as a pick
    if found is None:
        print("  camera: cube not seen in any look", flush=True)
        node.move_to(g.Q_OBS)
        input("  Take the cube away and press Enter: ")
        return None
    est = found[1]
    pc._report("camera", est)
    m = est[0]                                        # what a pick would aim at
    d = m - p_top
    print(f"  arm:    cube centre (fingertips) {100 * p_top[0]:.1f} cm ahead, {100 * p_top[1]:+.1f} cm left",
          flush=True)
    print(f"  camera: cube centre {100 * m[0]:.1f} cm ahead, {100 * m[1]:+.1f} cm left", flush=True)
    word = "short (toward the robot)" if d[0] < 0 else "too far (away from the robot)"
    print(f"  camera - arm: {100 * d[0]:+.1f} cm ahead, {100 * d[1]:+.1f} cm left -> a pick here lands "
          f"{100 * abs(d[0]):.1f} cm {word}", flush=True)
    node.move_to(g.Q_OBS)
    input("  Take the cube away and press Enter: ")
    return p_top, m


def main():
    parser = argparse.ArgumentParser(description="Where the arm's fingers go vs where the camera sees the cube.")
    parser.add_argument("--spots", type=float, nargs="+", default=SPOTS,
                        help="cm straight ahead of the arm's turning joint (default 18 20 22 24 26 28 30)")
    parser.add_argument("--cube", default="green_cube", choices=sorted(pc.TO_MODEL_CLASS))
    parser.add_argument("--save", action="store_true", help=f"write the results to {pc.REACH_FILE.name}")
    args = parser.parse_args()
    import rclpy
    pc.USE_REACH = False                              # measure the arm as its model says, no correction
    node = None
    pc.RUN.update(action="touch", target=args.cube)
    try:
        g = pc._load()
        node = g.GraspingNode("touch_test")
        node.move_to(g.Q_OBS)
        done = []
        for d_cm in args.spots:
            r = _spot(node, g, d_cm, pc.TO_MODEL_CLASS[args.cube])
            if r is not None:
                done.append((d_cm, *r))
        if not done:
            return
        print("\n  RESULT (cm from the arm's turning joint):", flush=True)
        rows = []
        for d_cm, a, m in done:
            real = float(np.hypot(m[0] - g.J1_X, m[1]))
            rows.append({"commanded_cm": round(d_cm, 2), "real_cm": round(100 * real, 2),
                         "camera_minus_arm_cm": [round(100 * (m[0] - a[0]), 2), round(100 * (m[1] - a[1]), 2)]})
            print(f"    arm sent to {d_cm:5.1f}, camera sees the cube at {100 * real:5.1f}: "
                  f"a pick there lands {100 * (m[0] - a[0]):+.1f} cm", flush=True)
        if args.save and len(rows) >= 2:
            data = {"date": time.strftime("%Y-%m-%d %H:%M"), "yolo": pc.MODEL_PATH.name,
                    "corners": pc.CORNERS_FILE, "spots": rows}
            pc.REACH_FILE.write_text(json.dumps(data, indent=1))
            print(f"SAVED {pc.REACH_FILE.name}: picks, places, the button and insertion now aim by these spots",
                  flush=True)
        elif args.save:
            print("NOT SAVED: fewer than 2 spots measured", flush=True)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
