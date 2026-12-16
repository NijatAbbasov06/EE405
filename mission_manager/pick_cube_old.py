#!/usr/bin/env python3
"""pick_cube: pick up one cube at the zone where the robot is parked (EE405 Team 8).

mission_controller.py calls pick_cube(step) after Nav2 has stopped at the cube's zone:
    step = {"action": "pick_cube", "cube": "red_cube"}               cube on the chair
    step = {"action": "pick_cube", "cube": "red_cube", "level": 2}   cube on another cube
Returns True when the cube is in the gripper, False otherwise (the reason is printed).
On success the arm stays in the look pose Q_OBS, holding the cube, for the next step.

Same steps as Lab 4's GraspingNode.grasp() (manipulation_experiment/manipulation/grasping.py),
with the ArUco marker replaced by YOLO:
  1. Open the gripper; the arm goes to the look pose Q_OBS (camera about 33 cm above the floor,
     20 cm in front of the arm base, looking straight down). If the cube isn't seen, the base
     joint turns (Lab 4 SCAN_J1) and the robot looks again.
  2. RGB image -> YOLO (ee405_v8s_pose.pt) -> the 4 corners of the requested cube's top face
     -> solvePnP (30 mm square) -> top-face pose measured from the camera lens.
     Median of up to N_FRAMES RGB images. The depth image is not used.
  3. Lab 4 FK (joint angles at the moment of the images) -> pose measured from the robot base.
  4. Path from grasping.py plan_pick_path: grasp point 1.5 cm below the top face, straight line
     up to 6 cm above it, the gripper tilting up to 18 deg in the upper part so that cubes on the
     16.5 cm chair stay reachable (Lab 4's straight-down approach fails there).
     Second, closer look with the camera 18 cm above the top face when the arm can do it
     (Lab 4 REFINE; at chair height it can't, and the first look is already ~13 cm away).
  5. Move to the top of the path, follow it down, close the gripper, follow it back up.
  6. Back in the look pose, YOLO looks again: if the cube is still at its old spot, the grasp
     failed (gripper opens, returns False).

Test by hand on the robot (servo controller and camera running, robot parked at a zone):
    python3 pick_cube.py red_cube --look-only   # steps 1-4 planning only, the arm does not go down
    python3 pick_cube.py red_cube               # full pick
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from yolo26_inventory import LABELS, MODEL_PATH   # same model file and class names as the scan

ROOT = Path(__file__).resolve().parent
MANIPULATION_DIR = ROOT.parent / "manipulation_experiment"

CUBE_SIZE = 0.030         # m, side of the cube top face (ruler: 3.0 cm)
MIN_FRAMES = 3            # fewest good RGB images for one position estimate
FRAME_TIMEOUT = 6.0       # s, longest time spent collecting images at one arm pose
REFINE_MAX_JUMP = 0.04    # m, the second look is used only if it differs less than this
STILL_THERE = 0.03        # m, after lifting: cube within this of its old spot = grasp failed
YOLO_CONF = 0.25          # box confidence, same as the scan
CORNER_CONF = 0.5         # corner (keypoint) confidence
MIN_TOP_Z = 0.12          # m, refuse lower top faces: cube on the floor or a bad measurement
                          # (chair 16.5 cm + cube 3 cm = 19.5 cm; a floor grasp tipped the robot)
MAX_TOP_Z = 0.30          # m, refuse higher top faces: bad measurement
PATH_STEP_TIME = 0.1      # s per point of the 31-point path (about 3 s down, 3 s up)

# mission name -> YOLO class name, e.g. "red_cube" -> "cube_red"
TO_MODEL_CLASS = {label: model for model, label in LABELS.items() if label.endswith("_cube")}

# Top face corners for solvePnP, clockwise as the model gives them (same as Lab 6 yolo_pose.py).
_H = CUBE_SIZE / 2
TOP_FACE = np.array([[-_H, _H, 0.0], [_H, _H, 0.0], [_H, -_H, 0.0], [-_H, -_H, 0.0]], np.float32)

# Where the last cube was grasped, measured from the robot base (for place_cube's "vacated" spot).
LAST_PICK = {}

_model = None


def _load():
    """Import Lab 4 code and load YOLO once. Done here, not at import, so SIM mode stays light."""
    global _model
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # don't let JAX grab GPU memory
    if str(MANIPULATION_DIR) not in sys.path:
        sys.path.insert(0, str(MANIPULATION_DIR))
    from manipulation import grasping
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(str(MODEL_PATH))
    return grasping


def _clockwise(corners):
    """The model gives the corners clockwise (corner 1 can be any corner). If they ever come
    counter-clockwise, reverse them, so solvePnP still sees the top face facing the camera."""
    x, y = corners[:, 0], corners[:, 1]
    area = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)   # > 0 means clockwise in image pixels
    return corners if area > 0 else corners[::-1].copy()


def _top_face_corners(result, model_class):
    """4 corner pixels of the requested cube in one YOLO result, or None."""
    if result.keypoints is None or len(result.boxes) == 0:
        return None
    xy = result.keypoints.xy.cpu().numpy()
    conf = result.keypoints.conf
    conf = conf.cpu().numpy() if conf is not None else np.ones(xy.shape[:2])
    best = None
    for i, box in enumerate(result.boxes):
        if result.names[int(box.cls.item())] != model_class:
            continue
        points, point_conf = xy[i][:4], conf[i][:4]
        if len(points) < 4 or (point_conf < CORNER_CONF).any() or (points <= 0).any():
            continue                                  # solvePnP needs all 4 corners
        score = float(box.conf.item())
        if best is None or score > best[0]:
            best = (score, points)
    return None if best is None else _clockwise(np.asarray(best[1], np.float64))


def _measure(node, grasping, model_class):
    """Arm must stand still. Returns (top-face centre (3,), yaw, camera-to-cube distance)
    measured from the robot base, or None if the cube isn't seen in enough RGB images."""
    import cv2
    import rclpy

    q = node.get_joint_positions()                    # joint angles while the images are taken
    K = node.marker_detector.camera_intrinsic         # resources/camera_calibration.npz
    dist = node.marker_detector.dist_coeffs
    poses, ranges = [], []
    skipped = False
    node.image = None
    start = time.time()
    while len(poses) < grasping.N_FRAMES and time.time() - start < FRAME_TIMEOUT:
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.image is None:
            continue
        image, node.image = node.image, None
        if not skipped:                               # first image may be from while the arm moved
            skipped = True
            continue
        result = _model.predict(image, conf=YOLO_CONF, imgsz=640, verbose=False)[0]
        corners = _top_face_corners(result, model_class)
        if corners is None:
            continue
        ok, rvec, tvec = cv2.solvePnP(TOP_FACE, corners.astype(np.float32), K, dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        face = grasping.MarkerDetectionResult(rvec.reshape(3), tvec.reshape(3), corners)
        T = node.get_block_pose(face, q)              # Lab 4: FK(camera) @ solvePnP pose
        if T[2, 2] > 0.5:                             # keep only a face that points up
            poses.append(T)
            ranges.append(float(np.linalg.norm(tvec)))

    if len(poses) < MIN_FRAMES:
        return None
    p_top = np.median(np.array([T[:3, 3] for T in poses]), axis=0)
    yaws = np.array([np.arctan2(T[1, 0], T[0, 0]) for T in poses])
    yaw = np.angle(np.mean(np.exp(4j * yaws))) / 4.0  # average modulo 90 deg (square top face)
    return p_top, yaw, float(np.median(ranges)), len(poses)


def _report(label, est):
    p, yaw, cam_range, n = est
    print(f"  {label}: top-face centre {100 * p[0]:.1f} cm ahead, {100 * p[1]:+.1f} cm left, "
          f"{100 * p[2]:.1f} cm high (robot base frame); camera lens to top face "
          f"{100 * cam_range:.1f} cm; yaw {np.degrees(yaw):+.0f} deg; {n} RGB images", flush=True)


def _find(node, grasping, model_class):
    """Look from Q_OBS; turn the base joint if the cube isn't seen (Lab 4 find_block)."""
    for j1 in grasping.SCAN_J1:
        q = grasping.Q_OBS.copy()
        q[0] = j1
        node.move_to(q)
        est = _measure(node, grasping, model_class)
        if est is not None:
            return q, est
        print(f"  {model_class} not seen with the base joint at {j1:+.1f} rad", flush=True)
    return None


def _fail(cube, reason):
    print(f"PICK FAILED {cube}: {reason}", flush=True)
    return False


def _plan(node, grasping, p_top, yaw):
    """grasping.py plan_pick_path. Returns (tilt deg, servo pulses from the top of the path
    down to the grasp point, grasp point) or None if the arm can't do it."""
    result = node.plan_pick_path(p_top, yaw)
    if result is None:
        return None
    tilt, path, _ = result
    p_grasp = np.asarray(p_top, float) + grasping.GRASP_OFFSET - [0.0, 0.0, grasping.GRASP_DEPTH]
    return tilt, path, p_grasp


def _follow(node, path):
    """Send the path one point at a time (each step is at most 15 pulses)."""
    for pulses in path:
        node.set_joint_positions_pulse(pulses, PATH_STEP_TIME)
        time.sleep(PATH_STEP_TIME)
    time.sleep(0.4)


def _pick(node, grasping, cube, model_class, look_only):
    print(f"PICK {cube}: opening gripper, arm to the look pose", flush=True)
    node.gripper_open(1.0)

    found = _find(node, grasping, model_class)
    if found is None:
        node.move_to(grasping.Q_OBS)
        return _fail(cube, "not seen from the look pose, with the base joint at 0, +-0.6, +-1.2 rad")
    q_look, est = found
    _report("first look", est)
    p_top, yaw = est[0], est[1]

    if not MIN_TOP_Z <= p_top[2] <= MAX_TOP_Z:
        node.move_to(grasping.Q_OBS)
        return _fail(cube, f"top face measured {100 * p_top[2]:.1f} cm high, outside "
                           f"{100 * MIN_TOP_Z:.0f}-{100 * MAX_TOP_Z:.0f} cm: not grasping")

    plan = _plan(node, grasping, p_top, yaw)
    if plan is None:
        node.move_to(grasping.Q_OBS)
        return _fail(cube, "no IK solution for the grasp path: the cube is out of the arm's reach")
    tilt, path, p_grasp = plan

    if look_only:
        print(f"LOOK ONLY {cube}: reachable (gripper tilt up to {tilt} deg on the way down), "
              f"grasp point {np.round(100 * p_grasp, 1)} cm. The arm stays in the look pose.",
              flush=True)
        return True

    if grasping.REFINE:                               # second look, camera above the cube
        q_close = node.solve_look_pose(p_top, yaw)
        if q_close is None:
            print("  second look skipped: the arm can't put the camera 18 cm above this cube",
                  flush=True)
        else:
            node.move_to(q_close)
            est2 = _measure(node, grasping, model_class)
            plan2 = None
            if est2 is not None and np.linalg.norm(est2[0] - p_top) < REFINE_MAX_JUMP:
                plan2 = _plan(node, grasping, est2[0], est2[1])
            if plan2 is not None:
                _report("second look", est2)
                p_top, yaw = est2[0], est2[1]
                tilt, path, p_grasp = plan2
            else:
                print("  second look not used, keeping the first measurement", flush=True)

    print(f"  grasp point {np.round(100 * p_grasp, 1)} cm, gripper tilt up to {tilt} deg",
          flush=True)
    node.move_to(grasping.pulse2angle(path[0]))       # top of the path, 6 cm above the grasp point
    _follow(node, path)                               # straight down to the grasp point
    node.gripper_close(1.5)
    time.sleep(1.7)
    _follow(node, path[::-1])                         # straight back up

    node.move_to(q_look)                              # check that the cube left its spot
    after = _measure(node, grasping, model_class)
    if after is not None and np.linalg.norm(after[0] - p_top) < STILL_THERE:
        _report("still there", after)
        node.gripper_open(1.0)
        time.sleep(1.2)
        node.move_to(grasping.Q_OBS)
        return _fail(cube, "the cube is still at its spot after lifting")
    if q_look[0] != grasping.Q_OBS[0]:
        node.move_to(grasping.Q_OBS)                  # base joint back to straight ahead

    LAST_PICK.clear()
    LAST_PICK.update(cube=cube, grasp_point=p_grasp.tolist(), yaw=float(yaw))
    print(f"PICK SUCCESSFUL {cube}", flush=True)
    return True


def pick_cube(step, look_only=False):
    """Executor entry point. Returns True when the cube is in the gripper, else False."""
    cube = step.get("cube") if isinstance(step, dict) else step
    model_class = TO_MODEL_CLASS.get(cube)
    if model_class is None:
        return _fail(cube, f"unknown cube name, expected one of {sorted(TO_MODEL_CLASS)}")

    node = None
    try:
        grasping = _load()
        node = grasping.GraspingNode("pick_cube")
        return _pick(node, grasping, cube, model_class, look_only)
    except Exception as error:                        # any failure -> False, the executor decides
        return _fail(cube, f"{type(error).__name__}: {error}")
    finally:
        if node is not None:
            node.destroy_node()


def main():
    parser = argparse.ArgumentParser(description="Pick one cube at the current zone.")
    parser.add_argument("cube", choices=sorted(TO_MODEL_CLASS))
    parser.add_argument("--look-only", action="store_true",
                        help="look, measure and plan only; the arm does not go down")
    args = parser.parse_args()

    import rclpy
    try:
        ok = pick_cube({"action": "pick_cube", "cube": args.cube}, look_only=args.look_only)
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
