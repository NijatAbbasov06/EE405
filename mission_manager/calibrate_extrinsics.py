#!/usr/bin/env python3
"""calibrate_extrinsics: measure where the arm camera is mounted, with a printed checkerboard
(hand-eye calibration, camera on the arm = "eye-in-hand", OpenCV cv2.calibrateHandEye) (EE405 Team 8).

The arm code puts the camera where the robot model says it is mounted (T_joint4_cam_offset in
manipulation/utils/kinematics_utils.py, a design value never measured on this robot). This script
measures where it really is and saves it to camera_extrinsics.json next to this file.
pick_cube_new.py (and so place/stack/button _new) use that file from their next run;
`rm camera_extrinsics.json` goes back to the design value.

Setup: the checkerboard (12 x 8 squares = 11 x 7 inner corners, SQUARE measured with a ruler) taped
flat on the same surface the robot stands on, in front of the robot, long side left-right, about
where the camera looks in the near look. The robot and the board must not move until the script
ends. Camera, servo controller and robot controller running.

What it does:
  1. Finds the board: near look, far look, then both with the base turned 0.45 rad each side
     (pick_cube_new.SEARCH). From that RGB image: where the board lies (solvePnP + the arm's FK).
  2. Plans up to N_LOOKS arm poses that all see the whole board: camera tilted -20 to +30 deg
     (negative = camera beyond the board, looking back at the robot) and the base joint turned up
     to 0.35 rad left/right, as different from each other as possible. Every arm joint, the gripper
     tip and the camera stay at least MIN_CLEARANCE above the board, on the way between looks too.
  3. At each pose: IMAGES_PER_LOOK RGB images, the 77 inner corners in each (OpenCV), the joint
     angles read back from the servos, the board's pose measured from the camera (solvePnP).
  4. cv2.calibrateHandEye with Tsai's and Park's methods (two standard methods; they should agree).
  5. Prints how far apart the looks put the board's centre with the design mount and with the
     measured one, the board's height above the surface the robot stands on (should be about 0),
     and saves camera_extrinsics.json if Tsai and Park agree and the looks agree better than before.

    python3 calibrate_extrinsics.py --plan-only   # steps 1-2 only: find the board, print the planned looks
    python3 calibrate_extrinsics.py               # full calibration (about 1-2 minutes of arm motion)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import pick_cube_new as pc

SQUARE = 0.0160           # m, side of one square: 9 squares = 14.4 cm (ruler, Dec 17)
PATTERN = (11, 7)         # inner corners per row, per column (12 x 8 squares)
N_LOOKS = 15              # arm poses used for the calibration
IMAGES_PER_LOOK = 5       # RGB images per pose (corners: median over them)
MIN_IMAGES = 3            # fewest images with the whole board found, else the pose is skipped
MIN_LOOKS = 10            # fewest usable poses for a result
MAX_REPROJ_PX = 1.0       # px RMS, a pose whose corners don't fit solvePnP this well is skipped (blur)
MARGIN_PX = 20            # px, the whole board must be this far inside the 640 x 360 RGB image
MIN_CLEARANCE = 0.15      # m, every arm joint, the gripper tip and the camera stay this high above the
                          # surface the robot stands on: the arm base sits 11.6 cm above it (robot model,
                          # T_base), so this also keeps the arm above the robot's own top plate
JOINT_MAX = 2.05          # rad, the servos stop at 2.09; the look poses in pick_cube_new.py use up to 2.05
TILTS = (-20, -10, 0, 10, 20, 30)   # deg, camera tilt from straight down
DISTANCES = (0.26, 0.32)  # m, camera to board centre
TURNS = (0.0, 0.2, -0.2, 0.35, -0.35)   # rad, base joint turned away from pointing at the board
AGREE_MM = 5.0            # Tsai and Park must agree within this (mm) ...
AGREE_DEG = 1.0           # ... and this (deg), else the data is bad: not saved
OUT = Path(__file__).with_name("camera_extrinsics.json")
IMAGE_DIR = Path.home() / "ee405_dataset" / "extrinsics"

_OBJ = np.array([[i * SQUARE, j * SQUARE, 0.0] for j in range(PATTERN[1]) for i in range(PATTERN[0])])
_CENTRE = np.array([(PATTERN[0] - 1) * SQUARE / 2, (PATTERN[1] - 1) * SQUARE / 2, 0.0, 1.0])
_OUTLINE = np.array([[-SQUARE, -SQUARE, 0], [PATTERN[0] * SQUARE, -SQUARE, 0],      # outer edge of
                     [PATTERN[0] * SQUARE, PATTERN[1] * SQUARE, 0], [-SQUARE, PATTERN[1] * SQUARE, 0]])  # the squares


def _load():
    """Lab 4 arm code with the robot model's design camera mount (any camera_extrinsics.json is ignored)."""
    import jax
    import jax.numpy as jnp
    if str(pc.MANIPULATION_DIR) not in sys.path:
        sys.path.insert(0, str(pc.MANIPULATION_DIR))
    from manipulation import grasping, kinematics_old
    from manipulation.utils.kinematics_utils import get_urdf
    T_design = np.array(get_urdf()["T_joint4_cam_offset"], float)
    kinematics_old._T_CAM = jnp.asarray(T_design, dtype=jnp.float64)
    fk = {name: jax.jit(lambda q, name=name: kinematics_old.forward_kinematics(q, name))
          for name in ("j3", "j4", "j5", "cam", "tcp")}
    return grasping, T_design, lambda q, name: np.array(fk[name](np.asarray(q, np.float64)))


def _images(node, n):
    """n fresh RGB images (the first one after the arm stops is skipped)."""
    import rclpy
    out, skipped = [], False
    node.image = None
    t0 = time.time()
    while len(out) < n and time.time() - t0 < 6.0:
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.image is None:
            continue
        image, node.image = node.image, None
        if not skipped:
            skipped = True
            continue
        out.append(image)
    return out


def _corners(image):
    """The 77 inner corners (px, OpenCV's order) or None if the whole board isn't found."""
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, c = cv2.findChessboardCornersSB(gray, PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    else:
        ok, c = cv2.findChessboardCorners(gray, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = cv2.cornerSubPix(gray, c, (5, 5), (-1, -1),
                                 (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    return c.reshape(-1, 2).astype(np.float64) if ok else None


def _pnp(corners, K, dist):
    """Board pose measured from the camera (4x4) and the corners' RMS reprojection error (px)."""
    import cv2
    ok, rvec, tvec = cv2.solvePnP(_OBJ, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    px, _ = cv2.projectPoints(_OBJ, rvec, tvec, K, dist)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    return T, float(np.sqrt(np.mean(np.sum((px.reshape(-1, 2) - corners) ** 2, axis=1))))


def _orders(c):
    """The 4 ways OpenCV may number the corners (start at any corner of the 11 x 7 grid)."""
    g = c.reshape(PATTERN[1], PATTERN[0], 2)
    return [v.reshape(-1, 2).copy() for v in (g, g[::-1, ::-1], g[:, ::-1], g[::-1, :])]


def _view(node, K, dist, n_images, folder=None, tag=""):
    """Arm standing still. Returns (joint angles read from the servos, median corners, number of
    images with the whole board) or (q, None, n)."""
    import cv2
    q = np.asarray(node.get_joint_positions(), float)
    found = []
    for i, image in enumerate(_images(node, n_images)):
        if folder is not None:
            cv2.imwrite(str(folder / f"{tag}_{i}.jpg"), image)
        c = _corners(image)
        if c is None:
            continue
        if found:                                     # same corner order as the first image
            c = min(_orders(c), key=lambda v: np.linalg.norm(v - found[0]))
        found.append(c)
    if len(found) < min(MIN_IMAGES, n_images):
        return q, None, len(found)
    return q, np.median(np.array(found), axis=0), len(found)


def _same_way_round(corners, T_base_cam, ref, K, dist):
    """The board looks the same turned 180 deg, so OpenCV may number its corners from another corner.
    Keep the numbering whose board axes (robot base frame, design camera mount: off by a few degrees
    at most) point the same way as in the first look. Returns (board pose from the camera, RMS px)."""
    best = None
    for c in _orders(corners):
        T, err = _pnp(c, K, dist)
        R = (T_base_cam @ T)[:3, :3]
        score = np.dot(R[:, 0], ref[:, 0]) + np.dot(R[:, 2], ref[:, 2])
        if best is None or score > best[0]:
            best = (score, T, err)
    return best[1], best[2]


def _project(T_base_cam, T_base_board, points, K, dist):
    import cv2
    T = np.linalg.inv(T_base_cam) @ T_base_board
    if (T[:3, :3] @ points.T + T[:3, 3:4])[2].min() < 0.05:
        return None
    px, _ = cv2.projectPoints(points, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, dist)
    return px.reshape(-1, 2)


def _pose_ok(fk, q, T_base_board, K, dist):
    """Joint limits, clearance above the board's surface, whole board in view (robot model's FK)."""
    if np.abs(q[0]) > JOINT_MAX or not (0.0 <= q[1:4]).all() or q[1:4].max() > JOINT_MAX:
        return False                                  # joints 2-4 between 0 and JOINT_MAX: arm leaning
                                                      # forward, elbow and wrist bent down (like the look poses)
    z0 = max(T_base_board[2, 3], 0.0)
    if min(fk(q, name)[2, 3] for name in ("j3", "j4", "j5", "cam", "tcp")) < z0 + MIN_CLEARANCE:
        return False
    T_cam = fk(q, "cam")
    if abs(np.dot(T_cam[:3, 2], T_base_board[:3, 2])) < np.cos(np.radians(50)):
        return False                                  # board seen too obliquely
    px = _project(T_cam, T_base_board, _OUTLINE, K, dist)
    return px is not None and bool((px[:, 0] > MARGIN_PX).all() and (px[:, 0] < 640 - MARGIN_PX).all()
                                   and (px[:, 1] > MARGIN_PX).all() and (px[:, 1] < 360 - MARGIN_PX).all())


def _arm_for(fk, j1, cam_pos, cam_dir):
    """Joints 2-4 that put the camera at cam_pos looking along cam_dir (base joint at j1), or None."""
    from scipy.optimize import least_squares
    best = None
    for seed in pc.LOOK_POSES.values():
        def res(x):
            T = fk(np.array([j1, *x, 0.0]), "cam")
            return np.concatenate([T[:3, 3] - cam_pos, 0.3 * (T[:3, 2] - cam_dir)])
        fit = least_squares(res, np.array(seed, float), bounds=([0.0, 0.0, 0.0], [JOINT_MAX] * 3))
        if best is None or fit.cost < best.cost:
            best = fit
    err = res(best.x) if best is not None else None
    if best is None or np.linalg.norm(err[:3]) > 0.01 or np.linalg.norm(err[3:]) / 0.3 > np.radians(3):
        return None
    return best.x


def _plan(grasping, fk, T_base_board, K, dist):
    """Up to N_LOOKS arm poses (joint angles) that see the whole board, as different as possible."""
    p = (T_base_board @ _CENTRE)[:3]
    phi = np.arctan2(p[1], p[0] - grasping.J1_X)
    toward = np.array([np.cos(phi), np.sin(phi), 0.0])   # horizontal, from the base joint toward the board
    cands = []
    for tilt in TILTS:
        d = np.cos(np.radians(tilt)) * np.array([0, 0, -1.0]) + np.sin(np.radians(tilt)) * toward
        for rho in DISTANCES:
            x = _arm_for(fk, -phi, p - rho * d, d)
            if x is None:
                continue
            for turn in TURNS:
                q = np.array([-phi + turn, *x, 0.0])
                if _pose_ok(fk, q, T_base_board, K, dist):
                    cands.append({"q": q, "tilt": tilt, "dist": rho, "turn": turn, "R": fk(q, "cam")[:3, :3]})
    if not cands:
        return []
    # most different camera rotations first (greedy), starting from the straight-down look
    chosen = [min(cands, key=lambda c: (abs(c["tilt"]), abs(c["turn"]), -c["dist"]))]
    def angle(R1, R2):
        return np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1))
    while len(chosen) < min(N_LOOKS, len(cands)):
        rest = [c for c in cands if not any(c is s for s in chosen)]
        chosen.append(max(rest, key=lambda c: min(angle(c["R"], s["R"]) for s in chosen)))
    chosen.sort(key=lambda c: (c["turn"], c["tilt"] if c["turn"] >= 0 else -c["tilt"], c["dist"]))
    return chosen


def _path_ok(fk, q0, q1, z0):
    """Straight move in joint space from q0 to q1 keeps the arm above the board's surface."""
    for s in np.linspace(0, 1, 15):
        q = (1 - s) * q0 + s * q1
        if min(fk(q, name)[2, 3] for name in ("j3", "j4", "j5", "cam", "tcp")) < z0 + MIN_CLEARANCE - 0.02:
            return False
    return True


def _spread(views, X):
    """Board centre in the robot base frame from every look, with camera mount X:
    (largest distance from their median in mm, RMS distance in mm, median centre in m)."""
    c = np.array([(T_j4 @ X @ T_cb @ _CENTRE)[:3] for T_j4, T_cb in views])
    m = np.median(c, axis=0)
    d = 1000 * np.linalg.norm(c - m, axis=1)
    return float(d.max()), float(np.sqrt(np.mean(d ** 2))), m


def _hand_eye(views, method):
    import cv2
    R, t = cv2.calibrateHandEye([T[:3, :3] for T, _ in views], [T[:3, 3:4] for T, _ in views],
                                [T[:3, :3] for _, T in views], [T[:3, 3:4] for _, T in views], method=method)
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R, t.ravel()
    return X


def _diff(A, B):
    """Translation (mm) and rotation (deg) between two camera mounts."""
    D = np.linalg.inv(A) @ B
    return (1000 * float(np.linalg.norm(D[:3, 3])),
            float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))))


def calibrate(node, grasping, T_design, fk, plan_only=False):
    import cv2
    K, dist = node.marker_detector.camera_intrinsic, node.marker_detector.dist_coeffs
    folder = IMAGE_DIR / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    print(f"  checkerboard {PATTERN[0] + 1} x {PATTERN[1] + 1} squares of {1000 * SQUARE:.1f} mm; RGB images -> {folder}",
          flush=True)

    # 1. find the board
    T_board = None
    for name, j1 in pc.SEARCH:
        node.move_to(pc._look_q(name, j1))
        q, corners, n = _view(node, K, dist, 3)
        if corners is None:
            print(f"  board not found in the '{name}' look (base joint {j1:+.2f} rad)", flush=True)
            continue
        T_cb, err = _pnp(corners, K, dist)
        T_board = fk(q, "cam") @ T_cb
        c = (T_board @ _CENTRE)[:3]
        print(f"  board found in the '{name}' look: centre {100 * (c[0] - grasping.J1_X):.1f} cm ahead of the base "
              f"joint, {100 * c[1]:+.1f} cm left, {100 * c[2]:+.1f} cm above the surface the robot stands on "
              f"(design camera mount); corners fit {err:.2f} px", flush=True)
        break
    if T_board is None:
        print("CALIBRATION FAILED: checkerboard not found. Tape it flat in front of the robot, long side "
              "left-right, where the camera looks in the near look.", flush=True)
        return False

    # 2. plan the looks
    looks = _plan(grasping, fk, T_board, K, dist)
    print(f"  {len(looks)} looks planned (camera tilt from straight down, + = looking ahead; base joint turn):", flush=True)
    for k, c in enumerate(looks):
        print(f"    {k + 1:2d}. tilt {c['tilt']:+3d} deg, camera {100 * c['dist']:.0f} cm from the board centre, "
              f"base turned {c['turn']:+.2f} rad; joints {np.round(c['q'], 2)}", flush=True)
    if len(looks) < MIN_LOOKS:
        print(f"CALIBRATION FAILED: only {len(looks)} poses see the whole board (need {MIN_LOOKS}). "
              "Move the board closer to where the near look points and run again.", flush=True)
        return False
    if plan_only:
        print("PLAN ONLY: the arm doesn't go through the looks.", flush=True)
        return True

    # 3. go through the looks
    views, prev = [], np.asarray(node.get_joint_positions(), float)
    for k, c in enumerate(looks):
        if not _path_ok(fk, prev, c["q"], max(T_board[2, 3], 0.0)):
            node.move_to(grasping.Q_OBS)              # go around through the near look
        node.move_to(c["q"])
        time.sleep(0.5)                               # let the arm stop shaking
        prev = c["q"]
        q, corners, n = _view(node, K, dist, IMAGES_PER_LOOK, folder, f"{k + 1:02d}")
        label = f"  look {k + 1:2d}/{len(looks)}:"
        if corners is None:
            print(f"{label} whole board found in only {n}/{IMAGES_PER_LOOK} RGB images: skipped", flush=True)
            continue
        T_cb, err = _same_way_round(corners, fk(q, "cam"), T_board[:3, :3], K, dist)
        if err > MAX_REPROJ_PX:
            print(f"{label} corners fit only {err:.2f} px (blurred?): skipped", flush=True)
            continue
        views.append((fk(q, "j4"), T_cb))
        print(f"{label} board in {n}/{IMAGES_PER_LOOK} RGB images, corners fit {err:.2f} px, "
              f"camera {100 * np.linalg.norm(T_cb[:3, 3]):.0f} cm from the board's first corner", flush=True)
    node.move_to(grasping.Q_OBS)
    if len(views) < MIN_LOOKS:
        print(f"CALIBRATION FAILED: the board was measured in only {len(views)} looks (need {MIN_LOOKS})", flush=True)
        return False

    # 4. hand-eye calibration
    X_tsai = _hand_eye(views, cv2.CALIB_HAND_EYE_TSAI)
    X_park = _hand_eye(views, cv2.CALIB_HAND_EYE_PARK)
    d_mm, d_deg = _diff(X_tsai, X_park)

    # 5. check and save
    before = _spread(views, T_design)
    tsai, park = _spread(views, X_tsai), _spread(views, X_park)
    method, X, after = ("Park", X_park, park) if park[1] <= tsai[1] else ("Tsai", X_tsai, tsai)
    c_mm, c_deg = _diff(T_design, X)
    corr = np.linalg.inv(T_design) @ X
    print(f"  {len(views)} looks used. Board centre from every look (robot base frame), distance from their median:",
          flush=True)
    print(f"    design camera mount: largest {before[0]:.1f} mm, RMS {before[1]:.1f} mm; "
          f"board {1000 * before[2][2]:+.1f} mm above the surface the robot stands on", flush=True)
    print(f"    measured (Tsai):     largest {tsai[0]:.1f} mm, RMS {tsai[1]:.1f} mm; "
          f"board {1000 * tsai[2][2]:+.1f} mm above the surface", flush=True)
    print(f"    measured (Park):     largest {park[0]:.1f} mm, RMS {park[1]:.1f} mm; "
          f"board {1000 * park[2][2]:+.1f} mm above the surface", flush=True)
    print(f"  Tsai and Park differ by {d_mm:.1f} mm and {d_deg:.2f} deg", flush=True)
    print(f"  Camera mount ({method}) vs design: moved {c_mm:.1f} mm "
          f"(camera axes, x right, y down, z forward in the RGB image: {1000 * corr[0, 3]:+.1f} {1000 * corr[1, 3]:+.1f} "
          f"{1000 * corr[2, 3]:+.1f} mm), turned {c_deg:.2f} deg", flush=True)
    if d_mm > AGREE_MM or d_deg > AGREE_DEG:
        print(f"CALIBRATION NOT SAVED: Tsai and Park disagree (more than {AGREE_MM:.0f} mm or {AGREE_DEG:.0f} deg). "
              f"Check that the board and the robot didn't move. RGB images: {folder}", flush=True)
        return False
    if after[1] >= before[1]:
        print("CALIBRATION NOT SAVED: the looks don't agree better than with the design mount. "
              f"RGB images: {folder}", flush=True)
        return False
    OUT.write_text(json.dumps({
        "T_joint4_cam_offset": X.tolist(), "correction": corr.tolist(), "method": method,
        "tsai_park_diff_mm_deg": [d_mm, d_deg], "spread_rms_mm_design": before[1], "spread_rms_mm_measured": after[1],
        "board_height_mm": 1000 * after[2][2], "looks": len(views), "square_m": SQUARE,
        "date": time.strftime("%Y-%m-%d %H:%M"), "images": str(folder)}, indent=1))
    print(f"CALIBRATION SAVED: {OUT}. pick_cube_new.py and the other _new files use it from their next run.",
          flush=True)
    return True


def main():
    import rclpy
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan-only", action="store_true", help="find the board and print the planned looks only")
    args = parser.parse_args()
    node = None
    try:
        grasping, T_design, fk = _load()
        node = grasping.GraspingNode("calibrate_extrinsics")
        ok = calibrate(node, grasping, T_design, fk, args.plan_only)
        if args.plan_only:
            node.move_to(grasping.Q_OBS)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
