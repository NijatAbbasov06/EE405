#!/usr/bin/env python3
"""TEMPORARY stack_cube (EE405 Team 8), until YOLO is retrained. Delete it after that.

Same as stack_cube.py, with two changes:
  1. The lower cube's top height comes from the arena, not from YOLO: chair 16.5 + cube 3.0 = 19.5 cm.
     YOLO's corner square is a few px too big, which reads the top 1-1.5 cm too high. The lower
     cube's position (ahead, left) is moved along the camera ray to that height.
  2. The check after letting go accepts the stacked cube's top up to 2.5 cm off (YOLO reads it high too).

    python3 stack_cube_temporary.py blue_cube --cube green_cube [--look-only]
Executor: from stack_cube_temporary import stack_cube
"""

import argparse

import numpy as np

import pick_cube as pc
import place_cube as pl

LOWER_TOP = pl.CHAIR_TOP + pc.CUBE_SIZE   # m, top of a cube standing on a chair (0.195)
CHECK_Z = 0.025                           # m, height tolerance of the check after letting go

_observe = pl._observe
_fix = {"label": None, "cls": None, "done": False}


def _observe_fixed(node, g, held):
    if _fix["done"] and held is None:
        held = _fix["label"]              # check after letting go: ignore the lower cube, keep the stacked one
    seen = _observe(node, g, held)
    v = seen.get(_fix["cls"])
    if v is not None and not _fix["done"]:
        cam, p = seen["_T_cam"][:3, 3], v["top"]
        if p[2] < cam[2] - 0.01:
            v["top"] = cam + (LOWER_TOP - cam[2]) / (p[2] - cam[2]) * (p - cam)
            print(f"  TEMPORARY: {_fix['label']} top face from YOLO {np.round(100 * p, 1)} cm, "
                  f"used {np.round(100 * v['top'], 1)} cm", flush=True)
        _fix["done"] = True
    return seen


def stack_cube(step, look_only=False):
    step = dict(step)
    step["target"] = step.get("on") or step.get("target")
    label = pc.LABELS.get(step["target"], step["target"])
    _fix.update(label=label, cls=pc.TO_MODEL_CLASS.get(label), done=False)
    check_z = pl.CHECK_Z
    pl._observe, pl.CHECK_Z = _observe_fixed, CHECK_Z
    try:
        return pl.place_cube(step, look_only=look_only)
    finally:
        pl._observe, pl.CHECK_Z = _observe, check_z


def main():
    parser = argparse.ArgumentParser(description="TEMPORARY: put the held cube on top of another cube.")
    parser.add_argument("on", help="the cube to stack on, e.g. blue_cube")
    parser.add_argument("--cube", help="the cube in the gripper, e.g. green_cube")
    parser.add_argument("--look-only", action="store_true", help="find the spot and plan, don't move down")
    args = parser.parse_args()
    import rclpy
    try:
        ok = stack_cube({"action": "stack_cube", "on": args.on, "cube": args.cube}, look_only=args.look_only)
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
