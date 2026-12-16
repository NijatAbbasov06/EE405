#!/usr/bin/env python3
"""calibrate_extrinsics: hand-eye calibration of the arm camera with the ArUco markers on the cubes (EE405 Team 8).

The arm code puts the camera where the robot model says it is mounted (T_joint4_cam_offset in
manipulation/utils/kinematics_utils.py, a design value never measured on this robot). This script
measures where it really is and saves it to camera_extrinsics.json next to this file.
pick_cube_new.py (and so place/stack/button _new) use that file from then on.

Setup: the cubes with ArUco markers (Lab 4 dictionary 4x4) on the chair in front of the robot, markers
facing up (flat on the cube's top, 16.5 + 3.0 = 19.5 cm above the floor), anywhere the arm can see
them. They must not move until the script ends. Camera, servo controller and robot controller running.

What it does:
  1. Finds the markers: near look, far look, then both with the base turned 0.45 rad each side.
  2. Moves through up to 18 look poses pointed around the markers (near, r20, r24, far, r32 with
     the base joint turned up to 0.35 rad left/right of the markers). At each: 3 RGB images, the 4
     corners of every marker (Lab 4's ArUco detector), the joint angles read back from the servos.
  3. Solves for the camera mount (3 position + 3 angle numbers), each marker's place on the cube top
     (ahead, left, rotation; height known: MARKER_HEIGHT) and the markers' printed size, so that every
     view's corners land where the camera saw them (least squares, px). The size is fitted because a
     wrong size looks exactly like a camera sitting closer or farther along its viewing direction.
  4. Prints the pixel error with the design mount and with the measured one, the correction and the
     marker size found, and saves camera_extrinsics.json if the result is plausible.

    python3 calibrate_extrinsics.py
"""

import json
import time
from pathlib import Path

import numpy as np

import pick_cube_new as pc

VIEW_POSES = ("near", "r20", "r24", "far", "r32")
VIEW_TURNS = (0.0, 0.2, -0.2, 0.35, -0.35)   # rad, base joint left/right of the markers' direction
MAX_VIEWS = 18
MIN_VIEWS = 8             # fewer looks that see a marker: not enough to trust the result
MARGIN = 25               # px, a marker counts as visible only this far inside the RGB image
MAX_SHIFT = 0.03          # m, a mount correction bigger than this means something went wrong: not saved
MAX_TURN = 8.0            # deg, same for the camera angle
MAX_RMS = 2.0             # px, corners must fit this well after the correction, else not saved
MARKER_HEIGHT = 0.195     # m, floor to the marker: chair 16.5 + cube 3.0 cm (ruler), marker lying flat
OUT = Path(__file__).with_name("camera_extrinsics.json")
IMAGE_DIR = Path.home() / "ee405_dataset" / "extrinsics"


def _T(x):
    """6 numbers (rotation vector rad, translation m) -> 4x4."""
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    T[:3, 3] = x[3:]
    return T


def _x(T):
    from scipy.spatial.transform import Rotation
    return np.concatenate([Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def _images(node, n=3):
    """n fresh RGB images (the first one after the arm stops is skipped)."""
    import rclpy
    out, skipped = [], False
    node.image = None
    t0 = time.time()
    while len(out) < n and time.time() - t0 < 5.0:
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.image is None:
            continue
        image, node.image = node.image, None
        if not skipped:
            skipped = True
            continue
        out.append(image)
    return out


def _markers(node, images):
    """{marker id: 4 corners (px, TL TR BR BL), median over the images}."""
    found = {}
    for image in images:
        for mid, r in node.marker_detector.detect_markers_with_pose(image).items():
            found.setdefault(mid, []).append(np.asarray(r.corners, float).reshape(4, 2))
    return {mid: np.median(np.array(c), axis=0) for mid, c in found.items() if len(c) >= max(1, len(images) - 1)}


def _project(T_base_cam, T_base_marker, obj, K, dist):
    import cv2
    T = np.linalg.inv(T_base_cam) @ T_base_marker
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    px, _ = cv2.projectPoints(obj, rvec, T[:3, 3], K, dist)
    return px.reshape(-1, 2)


def _flat(x, y, yaw):
    """Marker lying flat on a cube top at MARKER_HEIGHT, its centre at (x, y), turned yaw."""
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T[:3, 3] = [x, y, MARKER_HEIGHT]
    return T


def _square(size):
    s = size / 2.0
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)   # TL TR BR BL


def _marker_from_view(T_cam, uv, K, dist):
    """(x, y, yaw) of a flat marker from one view: its centre pixel's ray meets the MARKER_HEIGHT plane
    (doesn't depend on the marker size); the rotation from solvePnP."""
    import cv2
    n = cv2.undistortPoints(uv.mean(axis=0).reshape(1, 1, 2), K, dist).reshape(2)
    ray = T_cam[:3, :3] @ np.array([n[0], n[1], 1.0])
    c = T_cam[:3, 3] + (MARKER_HEIGHT - T_cam[2, 3]) / ray[2] * ray
    ok, rvec, tvec = cv2.solvePnP(_square(0.02), uv, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    R = T_cam[:3, :3] @ cv2.Rodrigues(rvec)[0]
    return np.array([c[0], c[1], np.arctan2(R[1, 0], R[0, 0])])


def _visible(T_cam, T_marker, obj, K, dist):
    T = np.linalg.inv(T_cam) @ T_marker
    if T[2, 3] < 0.05:
        return False
    uv = _project(T_cam, T_marker, obj, K, dist)
    return bool((uv[:, 0] > MARGIN).all() and (uv[:, 0] < 640 - MARGIN).all()
                and (uv[:, 1] > MARGIN).all() and (uv[:, 1] < 360 - MARGIN).all())


def _residuals(x, views, ids, K, dist):
    """x: camera mount correction (6), marker size, then (x, y, yaw) for each marker in ids."""
    D, obj = _T(x[:6]), _square(x[6])
    M = {mid: _flat(*x[7 + 3 * k: 10 + 3 * k]) for k, mid in enumerate(ids)}
    return np.concatenate([(_project(T_cam @ D, M[mid], obj, K, dist) - uv).ravel()
                           for T_cam, seen in views for mid, uv in seen.items()])


def _fit(views, first, K, dist):
    """Least squares, first with the design mount (only markers and size), then with the mount too."""
    from scipy.optimize import least_squares
    ids = sorted(first)
    m0 = np.concatenate([[0.02]] + [first[mid] for mid in ids])
    lo, hi = [0.01] + [-np.inf] * (3 * len(ids)), [0.04] + [np.inf] * (3 * len(ids))
    fit0 = least_squares(lambda m: _residuals(np.concatenate([np.zeros(6), m]), views, ids, K, dist), m0,
                         bounds=(lo, hi))
    fit = least_squares(_residuals, np.concatenate([np.zeros(6), fit0.x]), args=(views, ids, K, dist),
                        bounds=([-np.inf] * 6 + lo, [np.inf] * 6 + hi), loss="soft_l1", f_scale=1.0)
    rms0 = float(np.sqrt(np.mean(fit0.fun ** 2)))
    rms = float(np.sqrt(np.mean(_residuals(fit.x, views, ids, K, dist) ** 2)))
    return fit.x, rms0, rms, ids


def calibrate():
    import cv2
    import jax.numpy as jnp
    g = pc._load()
    from manipulation import kinematics_old
    from manipulation.utils.kinematics_utils import get_urdf
    T_off = np.array(get_urdf()["T_joint4_cam_offset"], float)
    kinematics_old._T_CAM = jnp.asarray(T_off, dtype=jnp.float64)   # measure against the design mount
    node = g.GraspingNode("calibrate_extrinsics")
    K, dist = node.marker_detector.camera_intrinsic, node.marker_detector.dist_coeffs
    folder = IMAGE_DIR / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    views, first = [], {}
    try:
        # 1. find the markers
        for name, j1 in pc.SEARCH:
            node.move_to(pc._look_q(name, j1))
            q = np.asarray(node.get_joint_positions(), float)
            seen = _markers(node, _images(node))
            if seen:
                T_cam = np.array(g.forward_kinematics(q, "cam"), float)
                first = {mid: _marker_from_view(T_cam, uv, K, dist) for mid, uv in seen.items()}
                print(f"  markers {sorted(seen)} found in the '{name}' look (base joint {j1:+.2f} rad)", flush=True)
                break
            print(f"  no marker in the '{name}' look (base joint {j1:+.2f} rad)", flush=True)
        if not first:
            print("CALIBRATION FAILED: no ArUco marker seen. Put the cubes on the chair in front of the robot, "
                  "markers facing up.", flush=True)
            return False
        # 2. looks pointed around the markers, only those that should see at least one whole marker
        centre = np.mean([m[:2] for m in first.values()], axis=0)
        aim = -np.arctan2(centre[1], centre[0] - g.J1_X)
        poses = []
        for name in VIEW_POSES:
            for turn in VIEW_TURNS:
                q = pc._look_q(name, aim + turn)
                T_cam = np.array(g.forward_kinematics(q, "cam"), float)
                if any(_visible(T_cam, _flat(*m), _square(0.02), K, dist) for m in first.values()):
                    poses.append((name, aim + turn))
        poses = poses[:MAX_VIEWS]
        print(f"  {len(poses)} looks planned around the markers", flush=True)
        for k, (name, j1) in enumerate(poses):
            node.move_to(pc._look_q(name, j1))
            q = np.asarray(node.get_joint_positions(), float)
            images = _images(node)
            for i, image in enumerate(images):
                cv2.imwrite(str(folder / f"{k:02d}_{name}_{j1:+.2f}_{i}.jpg"), image)
            seen = _markers(node, images)
            if not seen:
                print(f"  look {k + 1}/{len(poses)} ('{name}', base joint {j1:+.2f} rad): no marker seen", flush=True)
                continue
            T_cam = np.array(g.forward_kinematics(q, "cam"), float)
            for mid, uv in seen.items():                  # a marker first seen here joins too
                first.setdefault(mid, _marker_from_view(T_cam, uv, K, dist))
            views.append((T_cam, seen))
            print(f"  look {k + 1}/{len(poses)} ('{name}', base joint {j1:+.2f} rad): markers {sorted(seen)}", flush=True)
    finally:
        node.move_to(g.Q_OBS)
        node.destroy_node()
    if len(views) < MIN_VIEWS:
        print(f"CALIBRATION FAILED: markers seen in only {len(views)} looks (need {MIN_VIEWS})", flush=True)
        return False

    x, rms0, rms, ids = _fit(views, first, K, dist)
    D, size = _T(x[:6]), float(x[6])
    shift = 1000 * D[:3, 3]
    turn = np.degrees(np.linalg.norm(x[:3]))
    n_corners = sum(4 * len(seen) for _, seen in views)
    print(f"  {len(views)} looks, markers {ids}, {n_corners} marker corners. Corner error: {rms0:.2f} px with the design "
          f"mount -> {rms:.2f} px with the measured one", flush=True)
    print(f"  Marker size found: {100 * size:.2f} cm (side of the black square)", flush=True)
    print(f"  Camera mount correction (camera axes: x right, y down, z forward in the RGB image): "
          f"{shift[0]:+.1f} {shift[1]:+.1f} {shift[2]:+.1f} mm, turned {turn:.2f} deg", flush=True)
    if np.linalg.norm(D[:3, 3]) > MAX_SHIFT or turn > MAX_TURN or rms > MAX_RMS:
        print(f"CALIBRATION NOT SAVED: the result is implausible (more than {1000 * MAX_SHIFT:.0f} mm, {MAX_TURN:.0f} deg "
              f"or {MAX_RMS:.1f} px). Check that the cubes didn't move. RGB images: {folder}", flush=True)
        return False
    OUT.write_text(json.dumps({
        "T_joint4_cam_offset": (T_off @ D).tolist(), "correction": D.tolist(),
        "rms_px_design": rms0, "rms_px_measured": rms, "looks": len(views), "markers": ids,
        "marker_size_m": size, "marker_height_m": MARKER_HEIGHT, "date": time.strftime("%Y-%m-%d %H:%M"),
        "images": str(folder)}, indent=1))
    print(f"CALIBRATION SAVED: {OUT}. pick_cube_new.py and the other _new files use it from their next run.",
          flush=True)
    return True


def main():
    import rclpy
    try:
        ok = calibrate()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
