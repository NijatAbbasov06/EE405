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
MIN_TOP_Z = 0.08          # m, refuse lower top faces: cube on the floor or a bad measurement
                          # (chair 16.5 cm + cube 3 cm = 19.5 cm; a floor grasp tipped the robot)
MAX_TOP_Z = 0.30          # m, refuse higher top faces: bad measurement
PATH_STEP_TIME = 0.2      # s per point of the 13-point path (about 2.6 s down, 2.6 s up)

# mission name -> YOLO class name, e.g. "red_cube" -> "cube_red"
TO_MODEL_CLASS = {label: model for model, label in LABELS.items() if label.endswith("_cube")}

# Top face corners for solvePnP, clockwise as the model gives them (same as Lab 6 yolo_pose.py).
_H = CUBE_SIZE / 2
TOP_FACE = np.array([[-_H, _H, 0.0], [_H, _H, 0.0], [_H, -_H, 0.0], [-_H, -_H, 0.0]], np.float32)

# Where the last cube was grasped, measured from the robot base (for place_cube's "vacated" spot).
LAST_PICK = {}

SAVE_IMAGE = None         # set by --save-image: path for the first look's annotated RGB image
_LAST = {}                # last RGB image and corners used in a measurement (for SAVE_IMAGE)

CORNER_CHECK = 0          # set by --corner-check N: compare YOLO's corners with the real edges in N images
CORNER_DIR = Path.home() / "corner_check"
REAL_CUBE = 0.030         # m, cube size measured with a ruler (used only by the corner check)
_HR = REAL_CUBE / 2
REAL_FACE = np.array([[-_HR, _HR, 0.0], [_HR, _HR, 0.0], [_HR, -_HR, 0.0], [-_HR, -_HR, 0.0]], np.float32)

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
    T_cam = np.array(grasping.forward_kinematics(q, "cam"))   # camera pose from FK (diagnostics)
    poses, ranges, sides = [], [], []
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
            sides.append(float(np.mean(np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1))))
            _LAST.update(image=image, corners=corners, rvec=rvec, tvec=tvec, K=K, dist=dist)

    if len(poses) < MIN_FRAMES:
        return None
    p_top = np.median(np.array([T[:3, 3] for T in poses]), axis=0)
    yaws = np.array([np.arctan2(T[1, 0], T[0, 0]) for T in poses])
    yaw = np.angle(np.mean(np.exp(4j * yaws))) / 4.0  # average modulo 90 deg (square top face)
    info = {"cam_height": float(T_cam[2, 3]),                       # camera lens height from FK
            "cam_tilt": float(np.degrees(np.arccos(np.clip(-T_cam[2, 2], -1, 1)))),  # 0 = straight down
            "side_px": float(np.median(sides))}                     # top-face side in RGB pixels
    return p_top, yaw, float(np.median(ranges)), len(poses), info


def _report(label, est):
    p, yaw, cam_range, n, info = est
    print(f"  {label}: top-face centre {100 * p[0]:.1f} cm ahead, {100 * p[1]:+.1f} cm left, "
          f"{100 * p[2]:.1f} cm high (robot base frame); camera lens to top face "
          f"{100 * cam_range:.1f} cm; yaw {np.degrees(yaw):+.0f} deg; {n} RGB images", flush=True)
    print(f"  {label} check: camera lens {100 * info['cam_height']:.1f} cm above the floor (FK), "
          f"tilted {info['cam_tilt']:.1f} deg from straight down; top-face side in the RGB image "
          f"{info['side_px']:.1f} px", flush=True)


def _save_debug_image(path):
    """RGB image of the first look with YOLO's 4 corners and the solvePnP face drawn on it."""
    import cv2
    if not _LAST:
        return
    image = _LAST["image"].copy()
    corners = _LAST["corners"]
    face, _ = cv2.projectPoints(TOP_FACE, _LAST["rvec"], _LAST["tvec"], _LAST["K"], _LAST["dist"])
    cv2.polylines(image, [face.reshape(-1, 1, 2).astype(np.int32)], True, (255, 255, 0), 1)
    cv2.polylines(image, [corners.reshape(-1, 1, 2).astype(np.int32)], True, (0, 255, 0), 1)
    for i, (u, v) in enumerate(corners):
        cv2.circle(image, (int(round(u)), int(round(v))), 2, (0, 0, 255), -1)
        cv2.putText(image, str(i + 1), (int(u) + 4, int(v) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 0, 255), 1)
    h, w = image.shape[:2]
    cv2.drawMarker(image, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
    big = cv2.resize(image, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), big)
    print(f"  saved {path} (2x size: red dots = YOLO corners, green = their square, "
          "cyan = solvePnP's 2.9 cm face)", flush=True)


_SMOOTH = np.exp(-0.5 * (np.arange(-3, 4) / 2.0) ** 2)
_SMOOTH = (_SMOOTH / _SMOOTH.sum()).astype(np.float32)


def _refine_edges(image, corners):
    """Find the cube's real top-face edges near YOLO's 4 edges, from the pixels alone.

    For each edge, 13 short lines are sampled across it (6 px inside to 6 px outside YOLO's edge).
    Along each line, the edge is the first place (coming from the inside) where the colour stops
    looking like the top face. Starting from the inside means a visible side face next to the top face
    can't be mistaken for the edge. A straight line through the 13 points gives the real edge.
    Returns (4 corners where the real edges meet, per-edge offset in px) or None. Offset = where the
    real edge is relative to YOLO's edge, measured outward: negative = YOLO's edge is outside the cube."""
    import cv2
    img = image.astype(np.float32)
    centre = corners.mean(axis=0)
    inner = (centre + 0.5 * (corners - centre)).astype(np.int32)   # YOLO's square shrunk to half
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, inner, 1)
    if mask.sum() < 20:
        return None
    face_colour = np.median(img[mask > 0], axis=0)
    diff = np.linalg.norm(img - face_colour, axis=2).astype(np.float32)   # 0 = top-face colour
    steps = np.arange(-6.0, 6.01, 0.25, dtype=np.float32)
    lines, offsets = [], []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        along = (b - a) / np.linalg.norm(b - a)
        out = np.array([along[1], -along[0]])
        if np.dot(out, (a + b) / 2 - centre) < 0:
            out = -out                                              # make it point away from the face
        points, offs = [], []
        for f in np.linspace(0.2, 0.8, 13):
            p0 = a + f * (b - a)
            xy = (p0[None, :] + steps[:, None] * out[None, :]).astype(np.float32)
            prof = cv2.remap(diff, xy[:, :1].copy(), xy[:, 1:].copy(), cv2.INTER_LINEAR).ravel()
            prof = np.convolve(np.pad(prof, 3, mode="edge"), _SMOOTH, mode="valid")  # ~0.5 px smoothing
            rise = np.diff(prof)
            if rise.max() <= 0:
                continue
            k = next((j for j in range(1, len(rise) - 1) if rise[j] >= 0.3 * rise.max()
                      and rise[j] >= rise[j - 1] and rise[j] >= rise[j + 1]), None)
            if k is None:
                continue
            den = rise[k - 1] - 2 * rise[k] + rise[k + 1]
            dk = 0.5 * (rise[k - 1] - rise[k + 1]) / den if den != 0 else 0.0
            s = float(steps[k] + 0.25 * (0.5 + dk))                 # sub-pixel edge position
            points.append(p0 + s * out)
            offs.append(s)
        if len(points) < 7:
            return None
        vx, vy, x0, y0 = cv2.fitLine(np.array(points, np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
        offsets.append(float(np.median(offs)))
    real = []
    for i in range(4):                                              # corner i = edge i-1 meets edge i
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        t = np.linalg.solve(np.array([d1, -d2]).T, p2 - p1)
        real.append(p1 + t[0] * d1)
    return np.array(real), offsets


def _side_px(c):
    return float(np.mean(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)))


def _corner_check(node, grasping, model_class, n_images):
    """Arm in the look pose, cube seen. Compares YOLO's corners with the real edges in n RGB images."""
    import cv2
    import rclpy
    CORNER_DIR.mkdir(exist_ok=True)
    q = node.get_joint_positions()
    K, dist = node.marker_detector.camera_intrinsic, node.marker_detector.dist_coeffs

    def height(c):
        ok, rvec, tvec = cv2.solvePnP(REAL_FACE, c.astype(np.float32), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        T = node.get_block_pose(grasping.MarkerDetectionResult(rvec.reshape(3), tvec.reshape(3), c), q)
        return float(T[2, 3])

    rows, crops, skipped = [], [], False
    node.image = None
    start = time.time()
    while len(rows) < n_images and time.time() - start < 4 * n_images:
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.image is None:
            continue
        image, node.image = node.image, None
        if not skipped:
            skipped = True
            continue
        result = _model.predict(image, conf=YOLO_CONF, imgsz=640, verbose=False)[0]
        yolo = _top_face_corners(result, model_class)
        if yolo is None:
            continue
        found = _refine_edges(image, yolo)
        if found is None:
            continue
        real, offs = found
        rows.append((_side_px(yolo), _side_px(real), offs, height(yolo), height(real)))
        k = len(rows)
        print(f"  image {k:2d}: side YOLO {rows[-1][0]:5.1f} px, real edges {rows[-1][1]:5.1f} px | "
              f"real edge vs YOLO edge (px, - = YOLO outside): "
              f"{' '.join(f'{o:+.1f}' for o in offs)} | top face: YOLO {100 * rows[-1][3]:.1f} cm, "
              f"real edges {100 * rows[-1][4]:.1f} cm", flush=True)
        x0, y0 = np.floor(np.minimum(yolo.min(0), real.min(0)) - 14).astype(int)
        x1, y1 = np.ceil(np.maximum(yolo.max(0), real.max(0)) + 14).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        crop = cv2.resize(image[y0:y1, x0:x1], None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        for pts, colour in ((yolo, (0, 0, 255)), (real, (0, 255, 0))):
            px = np.round((pts - [x0, y0] + 0.5) * 6 * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(crop, [px], True, colour, 1, cv2.LINE_AA, shift=4)
        cv2.imwrite(str(CORNER_DIR / f"image_{k:02d}.png"), crop)
        crops.append(crop)

    if not rows:
        print("  corner check: no image where both YOLO and the edge finder worked", flush=True)
        return
    m = lambda j: float(np.median([r[j] for r in rows]))
    edge = np.median(np.array([r[2] for r in rows]), axis=0)
    print(f"  CORNER CHECK ({len(rows)} images, medians): side YOLO {m(0):.1f} px, real edges {m(1):.1f} px; "
          f"real edge vs YOLO edge per edge {' '.join(f'{e:+.1f}' for e in edge)} px; "
          f"top face YOLO {100 * m(3):.1f} cm, real edges {100 * m(4):.1f} cm (truth on the chair: 16.5 + 3.0 = 19.5 cm)",
          flush=True)
    h = max(c.shape[0] for c in crops[:6])
    w = max(c.shape[1] for c in crops[:6])
    tiles = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, w - c.shape[1], cv2.BORDER_CONSTANT,
                                value=(255, 255, 255)) for c in crops[:6]]
    tiles += [np.full((h, w, 3), 255, np.uint8)] * (6 - len(tiles))
    cv2.imwrite(str(CORNER_DIR / "summary.png"),
                np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])]))
    print(f"  saved {CORNER_DIR}/image_XX.png and summary.png (6x zoom: red = YOLO, green = real edges)",
          flush=True)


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


PATH_POINTS = 13          # points on the 6 cm straight path (5 mm apart)
MAX_STEP_PULSES = 40      # largest servo change between two path points
TILTS = (0, 14, 16, 18)   # gripper tilts tried at the top of the path (same as grasping.py)
_last_tilt = [14]         # the tilt that worked last time is tried first
TIMES = {}                # seconds spent, for the timing line at the end of each run
_fk_jit = {}


def _fk(grasping, q, name):
    """Compiled forward kinematics (grasping.py's is uncompiled and slow on the robot's CPU)."""
    import jax
    import jax.numpy as jnp
    if name not in _fk_jit:
        _fk_jit[name] = jax.jit(lambda x, n=name: grasping.forward_kinematics(x, n))
    return np.asarray(_fk_jit[name](jnp.asarray(q, dtype=jnp.float64)))


def _plan(node, grasping, p_top, yaw):
    """Straight path like grasping.py plan_pick_path: the closed fingertips move on a vertical line
    from 6 cm above the grasp point down to it; the gripper is straight down for the last 1 cm and
    tilted up to `tilt` degrees above that. Faster: 13 points instead of 31, compiled FK, and the
    tilt that worked last time first. Returns (tilt deg, servo pulses from the top of the path down
    to the grasp point, grasp point) or None if the arm can't do it."""
    t0 = time.time()
    try:
        return _plan_path(node, grasping, p_top, yaw)
    finally:
        TIMES["planning"] = TIMES.get("planning", 0.0) + time.time() - t0


def _plan_path(node, grasping, p_top, yaw):
    from scipy.spatial.transform import Rotation
    g = grasping
    point = np.asarray(p_top, float) + g.GRASP_OFFSET - [0.0, 0.0, g.GRASP_DEPTH]
    if point.shape != (3,) or not np.isfinite(point).all() or not np.isfinite(yaw):
        return None
    start = node.solve_top_down(point, yaw)
    if start is None:
        return None
    R = _fk(g, start, "tcp")[:3, :3]
    phi = np.arctan2(point[1], point[0] - g.J1_X)
    axis = np.array([np.sin(phi), -np.cos(phi), 0.0])
    for tilt in [_last_tilt[0]] + [t for t in TILTS if t != _last_tilt[0]]:
        q, path = start, []
        for dz in np.linspace(0, g.PRE_GRASP_HEIGHT, PATH_POINTS):
            fraction = max(0.0, (dz - 0.010) / (g.PRE_GRASP_HEIGHT - 0.010))
            T = np.eye(4)
            T[:3, :3] = Rotation.from_rotvec(axis * np.deg2rad(tilt) * fraction).as_matrix() @ R
            T[:3, 3] = point + [0, 0, dz]
            sol = g.inverse_kinematics(q, T, n_restarts=0)
            if sol is None:
                break
            q = np.asarray(sol["sol"])
            pulses = g.angle2pulse(q)
            actual = g.pulse2angle(pulses)
            if np.max(abs(actual)) > 2.09 or actual[1] < -0.6:
                break
            if any(_fk(g, actual, n)[2, 3] < T[2, 3] + 0.03 for n in ("j3", "j4", "j5")):
                break                                   # elbow/wrist must stay above the gripper
            if path and np.max(abs(pulses - path[-1])) > MAX_STEP_PULSES:
                break
            if 1000 * np.linalg.norm(_fk(g, actual, "tcp")[:3, 3] - T[:3, 3]) > 2.0:
                break                                   # more than 2 mm off the straight line
            path.append(pulses)
        else:
            _last_tilt[0] = tilt
            return tilt, np.array(path[::-1]), point
    return None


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
    if SAVE_IMAGE:
        _save_debug_image(SAVE_IMAGE)
    if CORNER_CHECK:
        _corner_check(node, grasping, model_class, CORNER_CHECK)
        return True                                   # check only: the arm stays in the look pose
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


def _print_times(t0):
    total = time.time() - t0
    parts = ", ".join(f"{k} {v:.1f} s" for k, v in TIMES.items())
    print(f"  time: {total:.1f} s in total ({parts}; the rest is looking and arm motion)", flush=True)


def pick_cube(step, look_only=False):
    """Executor entry point. Returns True when the cube is in the gripper, else False."""
    cube = step.get("cube") if isinstance(step, dict) else step
    model_class = TO_MODEL_CLASS.get(cube)
    if model_class is None:
        return _fail(cube, f"unknown cube name, expected one of {sorted(TO_MODEL_CLASS)}")

    node = None
    TIMES.clear()
    t0 = time.time()
    try:
        grasping = _load()
        TIMES["start-up"] = time.time() - t0
        node = grasping.GraspingNode("pick_cube")
        return _pick(node, grasping, cube, model_class, look_only)
    except Exception as error:                        # any failure -> False, the executor decides
        return _fail(cube, f"{type(error).__name__}: {error}")
    finally:
        if node is not None:
            node.destroy_node()
        _print_times(t0)


def main():
    parser = argparse.ArgumentParser(description="Pick one cube at the current zone.")
    parser.add_argument("cube", choices=sorted(TO_MODEL_CLASS))
    parser.add_argument("--look-only", action="store_true",
                        help="look, measure and plan only; the arm does not go down")
    parser.add_argument("--save-image", metavar="PNG",
                        help="save the first look's RGB image with YOLO's corners drawn on it")
    parser.add_argument("--corner-check", type=int, default=0, metavar="N",
                        help="compare YOLO's corners with the cube's real edges in N RGB images; "
                             "the arm only looks")
    args = parser.parse_args()
    global SAVE_IMAGE, CORNER_CHECK
    SAVE_IMAGE = args.save_image
    CORNER_CHECK = args.corner_check

    import rclpy
    try:
        ok = pick_cube({"action": "pick_cube", "cube": args.cube}, look_only=args.look_only)
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
