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
     20 cm in front of the arm base, looking straight down; sees 16-24 cm ahead). If the cube
     isn't seen: the "far" look (arm leaned forward, sees 24-36 cm ahead), then both looks with
     the base joint turned 0.45 rad to each side (SEARCH). If the cube is off to the side of the
     image, a second look with the camera pointed at it (LOOK_POSES, AIM_ANGLE).
  2. RGB image -> YOLO (ee405_v8s_pose.pt) -> the 4 corners of the requested cube's top face
     -> solvePnP (30 mm square) -> top-face pose measured from the camera lens.
     Median of up to N_FRAMES RGB images. The depth image is not used.
  3. Lab 4 FK (joint angles at the moment of the images) -> pose measured from the robot base.
  4. Path from grasping.py plan_pick_path: grasp point 1.5 cm below the top face, straight line
     up to 6 cm above it, the gripper tilting up to 18 deg in the upper part so that cubes on the
     16.5 cm chair stay reachable (Lab 4's straight-down approach fails there). Farther cubes
     (beyond about 25 cm): the gripper stays tilted 15, 30 or 45 deg for the whole path and comes
     in along the fingers (STEEP_TILTS); reach on the chair about 12-38 cm.
     Every look saves one RGB image with YOLO's guesses to ~/ee405_dataset/robot_runs/<date>/.
  5. Move to the top of the path, follow it down, close the gripper, follow it back up.
  6. Back in the look pose, YOLO looks again: if the cube is still at its old spot, the grasp
     failed (gripper opens, returns False).

Test by hand on the robot (servo controller and camera running, robot parked at a zone):
    python3 pick_cube_new.py red_cube --look-only   # steps 1-4 planning only, the arm does not go down
    python3 pick_cube_new.py red_cube               # full pick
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

from mission_config import CFG   # settings: mission_config.yaml
CUBE_SIZE = CFG["arena"]["cube_size"]         # m, side of the cube (ruler: 3.0 cm); its height for placing/stacking
YOLO_FACE_SIZE = CFG["arena"]["yolo_face_size"]    # m, side of the square YOLO's 4 corners mark (flat top face inside the rounded
                          # edges): measured Dec 17 from the RGB image at a known camera-to-cube distance
MIN_FRAMES = 3            # fewest good RGB images for one position estimate
FRAME_TIMEOUT = 6.0       # s, longest time spent collecting images at one arm pose
STILL_THERE = 0.03        # m, after lifting: cube within this of its old spot = grasp failed
YOLO_CONF = CFG["detection"]["box_conf"]          # box confidence, same as the scan
CORNER_CONF = CFG["detection"]["corner_conf"]         # corner (keypoint) confidence
MIN_TOP_Z = 0.08          # m, refuse lower top faces: cube on the floor or a bad measurement
                          # (chair 16.5 cm + cube 3 cm = 19.5 cm; a floor grasp tipped the robot)
MAX_TOP_Z = 0.30          # m, refuse higher top faces: bad measurement
CHAIR_TOP = CFG["arena"]["chair_top"]         # m, floor to chair top (ruler). Cubes are only picked from chairs (Dec 17), so the
                          # top face is at CHAIR_TOP + CUBE_SIZE = 19.5 cm. YOLO's corners give the face's
                          # centre direction reliably but its distance only within about 1.3 cm (Dec 17 runs)
PATH_STEP_TIME = 0.2      # s per point of the 13-point path (about 2.6 s down, 2.6 s up)

# mission name -> YOLO class name, e.g. "red_cube" -> "cube_red"
TO_MODEL_CLASS = {label: model for model, label in LABELS.items() if label.endswith("_cube")}

# Top face corners for solvePnP, clockwise as the model gives them (same as Lab 6 yolo_pose.py).
_H = YOLO_FACE_SIZE / 2
TOP_FACE = np.array([[-_H, _H, 0.0], [_H, _H, 0.0], [_H, -_H, 0.0], [-_H, -_H, 0.0]], np.float32)

# Where the last cube was grasped, measured from the robot base (for place_cube's "vacated" spot).
LAST_PICK = {}

SAVE_IMAGE = None         # set by --save-image: path for the first look's annotated RGB image
_LAST = {}                # last RGB image and corners used in a measurement (for SAVE_IMAGE)

CORNER_CHECK = 0          # set by --corner-check N: compare YOLO's corners with the real edges in N images
CORNER_DIR = Path.home() / "corner_check"
REAL_CUBE = CFG["arena"]["cube_size"]         # m, cube size measured with a ruler (used only by the corner check)
_HR = REAL_CUBE / 2
REAL_FACE = np.array([[-_HR, _HR, 0.0], [_HR, _HR, 0.0], [_HR, -_HR, 0.0], [-_HR, -_HR, 0.0]], np.float32)

# Look poses: joints 2-4 (base joint and wrist turn set separately). "near" is Lab 4's Q_OBS:
# camera 33 cm above the floor looking straight down; it sees whole cubes on the chair 16-24 cm
# ahead of the arm base, +-10 cm sideways. The others lean the arm forward so the camera points
# farther out (found with the arm's FK: camera 16-21 cm from a cube on the chair, tilted 2-34 deg,
# no part of the arm lower than 25 cm). "far" sees 24-36 cm ahead, +-12 cm sideways.
LOOK_POSES = {
    "near": (0.0, 1.24, 1.9),     # image centre 17 cm from the base joint, at chair-cube height
    "r20": (0.2, 0.85, 2.05),     # 20 cm
    "r24": (0.4, 0.6, 2.0),       # 24 cm
    "far": (0.55, 0.4, 1.95),     # 28 cm
    "r32": (0.65, 0.25, 1.9),     # 32 cm
    "r36": (0.8, 0.1, 1.75),      # 36 cm
    "r40": (0.75, 0.25, 1.55),    # 40 cm
}
# Search order when the object isn't in view: near, far, then the base turned 0.45 rad (26 deg)
# to each side (sees up to +-22 cm sideways).
SEARCH = (("near", 0.0), ("far", 0.0), ("near", 0.45), ("near", -0.45), ("far", 0.45), ("far", -0.45))
AIM_ANGLE = 15.0          # deg, object found in a far or side look and seen more than this off the
                          # camera's centre line: look again with the camera pointed at it. Never after
                          # the near look (the measurement the grasp was tuned on: other poses read
                          # the same cube about 1 cm differently on the robot)
NOT_HERE_IMAGES = 10      # RGB images without any box of the object's class: not in this view

# Every look saves one RGB image (plus YOLO's guesses as labels) for retraining YOLO.
SAVE_DATASET = CFG["camera"]["save_training_images"]
DATASET_DIR = Path.home() / "ee405_dataset" / "robot_runs"
RUN = {"action": "test", "target": ""}   # set by each action file, used in the image names

_model = None

# Two YOLO models (perception benchmark, Dec 17: 85 robot images neither model was trained on). YOLOv8 v3
# (models.yolo) gives the boxes and classes, YOLO26 (models.corners) the cube corners: cube position 0.31 cm
# typical, 1.31 cm worst. models.corners "" = one model, as before.
CORNERS_FILE = CFG["models"].get("corners") or ""
CORNERS_CONF = 0.05       # YOLO26 box confidence for the corner match (perception handoff, Dec 17)
CORNERS_IOU = 0.5         # a YOLO26 box must overlap the YOLOv8 cube box at least this much (IoU)
CUBE_CLASSES = ("cube_red", "cube_green", "cube_blue")   # hole, button, chair: YOLOv8 only


def _iou(a, b):
    """Overlap (IoU) of box a (4,) with each of boxes b (M, 4), all x0 y0 x1 y1."""
    w = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    h = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a + area_b - inter + 1e-9)


class _TwoModels:
    """Same predict() as one YOLO model. Each cube box keeps YOLOv8's box, class and confidence, with the
    4 corners of the YOLO26 box that overlaps it at least CORNERS_IOU (any class, highest confidence);
    no such box: YOLOv8's own corners."""

    def __init__(self, detect, corners):
        self.detect, self.corners = detect, corners

    def predict(self, image, **kw):
        results = self.detect.predict(image, **kw)
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            return results
        c = self.corners.predict(image, **dict(kw, conf=CORNERS_CONF))[0]
        if c.boxes is None or len(c.boxes) == 0 or c.keypoints is None:
            return results
        kd = r.keypoints.data.cpu().numpy().copy()
        ckd = c.keypoints.data.cpu().numpy()
        if kd.shape[1:] != ckd.shape[1:]:
            return results                            # different corner layout: keep YOLOv8's
        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)
        cboxes = c.boxes.xyxy.cpu().numpy()
        cconf = c.boxes.conf.cpu().numpy()
        changed = False
        for i in range(len(boxes)):
            if r.names[int(classes[i])] not in CUBE_CLASSES:
                continue
            ok = np.flatnonzero(_iou(boxes[i], cboxes) >= CORNERS_IOU)
            if len(ok):
                kd[i] = ckd[ok[np.argmax(cconf[ok])]]
                changed = True
        if changed:
            import torch
            r.update(keypoints=torch.from_numpy(kd))
        return results


# Arm reach correction. Touch test, Dec 17: the arm lands short at long reach (0.8 cm 22 cm out, 2.1 cm 27 cm
# out from the turning joint) while the servos read the sent angles and the camera agrees with a ruler.
# touch_test.py --save measures it at several spots; every planned arm move (_plan, insertion) aims farther.
REACH_FILE = Path(__file__).with_name("reach_correction.json")
USE_REACH = CFG.get("arm", {}).get("use_reach_correction", True)   # False: aim where the arm model says
_reach = {}


def _reach_points():
    """(real reaches, commanded reaches) in m from REACH_FILE, sorted, or None."""
    if "pts" not in _reach:
        _reach["pts"] = None
        if REACH_FILE.exists():
            import json
            data = json.loads(REACH_FILE.read_text())
            pts = sorted((s["real_cm"] / 100.0, s["commanded_cm"] / 100.0) for s in data.get("spots", []))
            real = np.array([p[0] for p in pts])
            cmd = np.array([p[1] for p in pts])
            if len(pts) >= 2 and np.all(np.diff(real) > 0) and np.all(np.diff(cmd) > 0):
                _reach["pts"] = (real, cmd)
                print(f"  arm reach: measured on {data.get('date', '?')} ({REACH_FILE.name}, {len(pts)} spots)",
                      flush=True)
            else:
                print(f"  arm reach: {REACH_FILE.name} not usable (needs 2+ spots, reaches increasing): "
                      f"no correction", flush=True)
    return _reach["pts"]


def _aim_point(grasping, p):
    """Where to send the fingertips so they really land at p. Returns (aim point, real reach, commanded reach),
    reaches in m from the arm's turning joint. Between measured spots: straight lines between them; nearer than
    the first or farther than the last: that spot's shortfall."""
    p = np.asarray(p, float)
    v = np.array([p[0] - grasping.J1_X, p[1]])
    r = float(np.hypot(v[0], v[1]))
    pts = _reach_points() if USE_REACH else None
    if pts is None or r < 1e-6:
        return p, r, r
    real, cmd = pts
    if r <= real[0]:
        rc = r + cmd[0] - real[0]
    elif r >= real[-1]:
        rc = r + cmd[-1] - real[-1]
    else:
        rc = float(np.interp(r, real, cmd))
    aim = p.copy()
    aim[0] = grasping.J1_X + v[0] / r * rc
    aim[1] = v[1] / r * rc
    return aim, r, rc


def _look_q(name, j1=0.0):
    """Joint angles of look pose `name` with the base joint at j1 (rad)."""
    return np.array([float(np.clip(j1, -2.09, 2.09)), *LOOK_POSES[name], 0.0])


def _is_q_obs(grasping, q):
    return np.allclose(q, grasping.Q_OBS, atol=1e-3)


def _aim_q(grasping, q_look, p, force=False):
    """Look pose pointing the camera at point p (robot base frame), or None if the view from
    q_look is already within AIM_ANGLE of the camera's centre line (force=True: aim anyway)."""
    T = _fk(grasping, q_look, "cam")
    v = np.asarray(p, float) - T[:3, 3]
    off = np.degrees(np.arccos(np.clip(np.dot(v, T[:3, 2]) / np.linalg.norm(v), -1, 1)))
    if off <= AIM_ANGLE and not force:
        return None
    r = np.hypot(p[0] - grasping.J1_X, p[1])
    best = None
    for name in LOOK_POSES:                             # image centre closest to p's distance
        Tc = _fk(grasping, _look_q(name), "cam")
        c, z = Tc[:3, 3], Tc[:3, 2]
        if z[2] > -0.2:
            continue
        hit = c + (p[2] - c[2]) / z[2] * z
        err = abs(hit[0] - grasping.J1_X - r)
        if best is None or err < best[0]:
            best = (err, name)
    phi = np.arctan2(p[1], p[0] - grasping.J1_X)
    q = _look_q(best[1], -phi)
    if np.allclose(q, q_look, atol=0.05):
        return None                                     # that is the look we already have
    print(f"  {off:.0f} deg off the camera's centre line: looking again with the camera pointed at it "
          f"('{best[1]}' look, base joint {-phi:+.2f} rad)", flush=True)
    return q


def _save_look(image, result, q, tag):
    """Save one RGB image of a look to DATASET_DIR/<date>/ with YOLO's guesses as YOLO-pose labels
    (class cx cy w h, then 4 corners x y visibility; all 0-1). Never stops the action."""
    if not SAVE_DATASET or image is None:
        return
    try:
        import cv2
        import json
        now = time.localtime()
        folder = DATASET_DIR / time.strftime("%Y%m%d", now)
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        (folder / "info").mkdir(parents=True, exist_ok=True)
        stem = (f"{time.strftime('%H%M%S', now)}_{int(time.time() * 1000) % 1000:03d}_{RUN['action']}_"
                f"{RUN['target']}_{tag}").replace(" ", "_").replace("+", "p").replace("/", "-")
        cv2.imwrite(str(folder / "images" / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        h, w = image.shape[:2]
        lines, found = [], []
        if result is not None and result.boxes is not None and len(result.boxes):
            xy = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else None
            kc = result.keypoints.conf if result.keypoints is not None else None
            kc = kc.cpu().numpy() if kc is not None else None
            for i, box in enumerate(result.boxes):
                x0, y0, x1, y1 = np.asarray(box.xyxy.cpu().numpy()).reshape(-1)[:4]
                row = [int(box.cls.item()), (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]
                for k in range(4):
                    good = xy is not None and (kc is None or kc[i][k] >= CORNER_CONF) and (xy[i][k] > 0).all()
                    row += [xy[i][k][0] / w, xy[i][k][1] / h, 2] if good else [0, 0, 0]
                lines.append(" ".join(f"{float(v):.6f}" if j > 0 and row_is_float(j) else str(int(v))
                                      for j, v in enumerate(row)))
                found.append(f"{result.names[int(box.cls.item())]} {float(box.conf.item()):.2f}")
        (folder / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        (folder / "info" / f"{stem}.json").write_text(json.dumps({
            "action": RUN["action"], "target": RUN["target"], "look": tag,
            "joints_rad": [round(float(a), 4) for a in q], "yolo": found}, indent=1))
        yaml = folder / "data.yaml"
        if not yaml.exists() and result is not None:
            names = [result.names[k] for k in sorted(result.names)]
            yaml.write_text("path: .\ntrain: images\nval: images\nkpt_shape: [4, 3]\n"
                            "flip_idx: [1, 0, 3, 2]\nnames:\n" +
                            "".join(f"  {k}: {n}\n" for k, n in enumerate(names)))
    except Exception as error:                        # saving images must never break an action
        print(f"  (image not saved: {type(error).__name__}: {error})", flush=True)


def row_is_float(j):
    """Label columns: 0 class (int); 1-4 box; then x y visibility per corner (visibility int)."""
    return j <= 4 or (j - 5) % 3 != 2


def _load():
    """Import Lab 4 code and load YOLO once. Done here, not at import, so SIM mode stays light."""
    global _model
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # don't let JAX grab GPU memory
    if str(MANIPULATION_DIR) not in sys.path:
        sys.path.insert(0, str(MANIPULATION_DIR))
    from manipulation import grasping
    _apply_extrinsics()
    if _model is None:
        from ultralytics import YOLO
        import yolo26_inventory
        _model = yolo26_inventory.load_model()      # same file as the scan's YOLO: one shared copy
        if CORNERS_FILE:                              # second model for the cube corners (_TwoModels)
            corners_path = MODEL_PATH.parent / CORNERS_FILE
            _model = _TwoModels(_model, YOLO(str(corners_path)))
            print(f"  YOLO: {MODEL_PATH.name} for boxes and classes, {corners_path.name} for cube corners",
                  flush=True)
    return grasping


EXTRINSICS_FILE = Path(__file__).with_name("camera_extrinsics.json")   # from calibrate_extrinsics.py
USE_EXTRINSICS = CFG["camera"]["use_extrinsics"]     # False: use the robot model's design camera mount even if the file exists
_extrinsics_said = [False]


def _apply_extrinsics():
    """Use the camera mount measured by calibrate_extrinsics.py instead of the robot model's design
    value (T_joint4_cam_offset), if that file exists. Changes every camera pose from FK."""
    if not USE_EXTRINSICS or not EXTRINSICS_FILE.exists():
        return
    import json
    import jax.numpy as jnp
    from manipulation import kinematics_old
    data = json.loads(EXTRINSICS_FILE.read_text())
    kinematics_old._T_CAM = jnp.asarray(np.array(data["T_joint4_cam_offset"], float), dtype=jnp.float64)
    if not _extrinsics_said[0]:
        _extrinsics_said[0] = True
        print(f"  camera mount: measured on {data.get('date', '?')} ({EXTRINSICS_FILE.name})", flush=True)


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


def _measure(node, grasping, model_class, tag="look"):
    """Arm must stand still. Returns (top-face centre (3,), yaw, camera-to-cube distance)
    measured from the robot base, or None if the cube isn't seen in enough RGB images.
    Stops early when YOLO finds no box of this cube's class in the first NOT_HERE_IMAGES images
    (a box with weak corners, e.g. at the image edge, keeps it looking)."""
    import cv2
    import rclpy

    q = node.get_joint_positions()                    # joint angles while the images are taken
    K = node.marker_detector.camera_intrinsic         # resources/camera_calibration.npz
    dist = node.marker_detector.dist_coeffs
    T_cam = np.array(grasping.forward_kinematics(q, "cam"))   # camera pose from FK (diagnostics)
    poses, ranges, sides = [], [], []
    skipped, images, box_seen = False, 0, False
    node.image = None
    start = time.time()
    while len(poses) < grasping.N_FRAMES and time.time() - start < FRAME_TIMEOUT:
        if not box_seen and images >= NOT_HERE_IMAGES:
            break
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.image is None:
            continue
        image, node.image = node.image, None
        if not skipped:                               # first image may be from while the arm moved
            skipped = True
            continue
        result = _model.predict(image, conf=YOLO_CONF, imgsz=640, verbose=False)[0]
        images += 1
        if images == 1:
            _save_look(image, result, q, tag)
        if result.boxes is not None and any(result.names[int(b.cls.item())] == model_class for b in result.boxes):
            box_seen = True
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
    measured_top = float(p_top[2])
    measured_point = p_top.copy()                     # before the chair snap: for the after-lift check
    lens = T_cam[:3, 3]                               # cube on a chair: slide the point along the camera ray
    if p_top[2] < lens[2] - 0.02:                     # (lens -> measured centre) to the chair cube's top height
        p_top = lens + (CHAIR_TOP + CUBE_SIZE - lens[2]) / (p_top[2] - lens[2]) * (p_top - lens)
    yaws = np.array([np.arctan2(T[1, 0], T[0, 0]) for T in poses])
    yaw = np.angle(np.mean(np.exp(4j * yaws))) / 4.0  # average modulo 90 deg (square top face)
    info = {"cam_height": float(T_cam[2, 3]),                       # camera lens height from FK
            "cam_tilt": float(np.degrees(np.arccos(np.clip(-T_cam[2, 2], -1, 1)))),  # 0 = straight down
            "side_px": float(np.median(sides)),                     # top-face side in RGB pixels
            "measured_top": measured_top,                            # top-face height from YOLO + solvePnP
            "measured_point": measured_point}                        # top-face centre, not moved to the chair
    return p_top, yaw, float(np.median(ranges)), len(poses), info


def _report(label, est):
    p, yaw, cam_range, n, info = est
    print(f"  {label}: top-face centre {100 * p[0]:.1f} cm ahead, {100 * p[1]:+.1f} cm left, "
          f"{100 * p[2]:.1f} cm high (robot base frame); camera lens to top face "
          f"{100 * cam_range:.1f} cm; yaw {np.degrees(yaw):+.0f} deg; {n} RGB images", flush=True)
    print(f"  {label} check: camera lens {100 * info['cam_height']:.1f} cm above the floor (FK), "
          f"tilted {info['cam_tilt']:.1f} deg from straight down; top-face side in the RGB image "
          f"{info['side_px']:.1f} px; YOLO + solvePnP measured the top face {100 * info['measured_top']:.1f} cm high, "
          f"moved along the camera ray to the chair cube's {100 * (CHAIR_TOP + CUBE_SIZE):.1f} cm", flush=True)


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
    """Look near, then far, then with the base turned a little to each side (SEARCH)."""
    for name, j1 in SEARCH:
        q = _look_q(name, j1)
        node.move_to(q)
        est = _measure(node, grasping, model_class, f"{name}{j1:+.2f}")
        if est is not None:
            return q, est
        print(f"  {model_class} not seen in the '{name}' look with the base joint at {j1:+.2f} rad",
              flush=True)
    return None


def _fail(cube, reason):
    print(f"PICK FAILED {cube}: {reason}", flush=True)
    return False


PATH_POINTS = 13          # points on the 6 cm straight path (5 mm apart)
MAX_STEP_PULSES = 40      # largest servo change between two path points
TILTS = (0, 14, 16, 18)   # straight-down path: gripper tilts tried at the top (same as grasping.py)
STEEP_TILTS = (15, 30, 45)  # deg, when the straight-down path can't reach: the gripper stays tilted
                          # this much (fingers pointing away from the robot) for the whole path,
                          # which comes in along the fingers. Each 15 deg adds about 5 cm of reach.
MAX_SQUEEZE_TILT = 22     # deg, tilted gripper: the fingers' closing direction may be at most this far
                          # from level, else the cube slips out (cube turned ~45 deg to the arm)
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


def _plan(node, grasping, p_top, yaw, max_tilt=STEEP_TILTS[-1], holding=False):
    """Straight path for the closed fingertips, from 6 cm away down to the grasp point
    (1.5 cm below p_top). Tries, in this order:
      1. grasping.py's path: straight down, gripper straight down for the last 1 cm and tilted up
         to 18 deg above that (what worked on the robot for cubes 12-24 cm ahead);
      2. if that can't reach: the gripper tilted 15, 30 or 45 deg (at most max_tilt) for the whole
         path, coming in along the fingers. holding=True (placing a cube): the release point is
         raised so the tilted cube's lowest corner is as high as a level cube's bottom.
    Returns (tilt deg, servo pulses from the start of the path to the grasp point, grasp point)
    or None if the arm can't do it."""
    t0 = time.time()
    try:
        aim, r, rc = _aim_point(grasping, p_top)       # farther at long reach: the arm lands short
        plan = _plan_path(node, grasping, aim, yaw)
        if plan is None:
            plan = _plan_steep(node, grasping, aim, yaw, max_tilt, holding)
        if plan is not None and rc != r:
            print(f"  reach correction: target {100 * r:.1f} cm from the turning joint, arm sent to "
                  f"{100 * rc:.1f} cm ({REACH_FILE.name})", flush=True)
        return plan
    finally:
        TIMES["planning"] = TIMES.get("planning", 0.0) + time.time() - t0


def _path_ok(g, q, path, T, tol_mm=2.0):
    """Joint limits, elbow/wrist above the gripper, step size, and on the straight line."""
    pulses = g.angle2pulse(q)
    actual = g.pulse2angle(pulses)
    if np.max(abs(actual)) > 2.09 or actual[1] < -0.6:
        return None
    if any(_fk(g, actual, n)[2, 3] < T[2, 3] + 0.03 for n in ("j3", "j4", "j5")):
        return None                                     # elbow/wrist must stay above the gripper
    if path and np.max(abs(pulses - path[-1])) > MAX_STEP_PULSES:
        return None
    if 1000 * np.linalg.norm(_fk(g, actual, "tcp")[:3, 3] - T[:3, 3]) > tol_mm:
        return None                                     # too far off the straight line
    return pulses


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
            pulses = _path_ok(g, q, path, T)
            if pulses is None:
                break
            path.append(pulses)
        else:
            _last_tilt[0] = tilt
            return tilt, np.array(path[::-1]), point
    return None


STEEP_LINE_MM = 3.0       # mm, tilted path: largest distance from the straight line (one servo
                          # pulse is 0.24 deg, which far out moves the fingertips 1-2 mm)
STEEP_SEED = (0.35, 1.41, 0.86)   # joints 2-4 of a 30 deg tilted grasp 28 cm ahead: IK start


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _plan_steep(node, grasping, p_top, yaw, max_tilt, holding):
    """Gripper tilted by a fixed angle for the whole path; the fingertips come in along the fingers."""
    from scipy.spatial.transform import Rotation
    g = grasping
    base = np.asarray(p_top, float) + g.GRASP_OFFSET - [0.0, 0.0, g.GRASP_DEPTH]
    if base.shape != (3,) or not np.isfinite(base).all() or not np.isfinite(yaw):
        return None
    phi = np.arctan2(base[1], base[0] - g.J1_X)
    axis = np.array([np.sin(phi), -np.cos(phi), 0.0])   # level, across the arm: tilting about it
    axis_yaw = np.arctan2(axis[1], axis[0])             # points the fingers away from the robot
    # 4 ways to hold a square cube; the closing direction (tool y) nearest to `axis` stays level
    grips = sorted(((abs(_wrap(2 * (yaw + k * np.pi / 2 - axis_yaw))) / 2, yaw + k * np.pi / 2) for k in range(4)),
                   key=lambda t: (round(t[0], 3), abs(_wrap(t[1] - axis_yaw - np.pi))))
    for tilt in (t for t in STEEP_TILTS if t <= max_tilt):
        for off, psi in grips:
            squeeze = np.degrees(np.arcsin(np.sin(np.radians(tilt)) * np.sin(off)))
            if squeeze > MAX_SQUEEZE_TILT:
                continue
            point = base.copy()
            if holding:                                 # a tilted held cube reaches lower
                a = np.radians(tilt)
                point[2] += CUBE_SIZE / 2 * (np.cos(a) + np.sin(a) - 1.0)
            T = grasping.top_down_T(point, psi)
            T[:3, :3] = Rotation.from_rotvec(axis * np.radians(tilt)).as_matrix() @ T[:3, :3]
            fingers = T[:3, 2]                          # tool z: from the wrist to the fingertips
            roll = _wrap(psi - axis_yaw - np.pi)        # wrist turn this grip needs (about)
            sol = None
            for j5 in (roll, -roll):
                if abs(j5) > 2.09 or sol is not None:
                    continue
                for seed in (np.array([-phi, *STEEP_SEED, j5]), np.array([-phi, 0.4, 1.2, np.pi - 1.6, j5])):
                    sol = g.inverse_kinematics(seed, T, n_restarts=0)
                    if sol is not None:
                        break
            if sol is None:
                continue
            q, path = np.asarray(sol["sol"]), []
            for d in np.linspace(0, g.PRE_GRASP_HEIGHT, PATH_POINTS):
                Td = T.copy()
                Td[:3, 3] = point - d * fingers         # back along the fingers
                if path:
                    sol = g.inverse_kinematics(q, Td, n_restarts=0)
                    if sol is None:
                        break
                    q = np.asarray(sol["sol"])
                pulses = _path_ok(g, q, path, Td, STEEP_LINE_MM)
                if pulses is None:
                    break
                path.append(pulses)
            else:
                print(f"  straight-down path can't reach: gripper tilted {tilt} deg for the whole path "
                      f"(fingers squeeze {squeeze:.0f} deg from level)", flush=True)
                return tilt, np.array(path[::-1]), point
    return None


def _follow(node, path):
    """Send the path one point at a time (each step is at most 15 pulses)."""
    for pulses in path:
        node.set_joint_positions_pulse(pulses, PATH_STEP_TIME)
        time.sleep(PATH_STEP_TIME)
    time.sleep(0.4)


def _settle(node, grasping, pulses, tries=2):
    """The servos stop about 1 deg short of where they are sent (read back at the grasp point, Dec 17).
    Read them and send each joint's remaining error again, so the joints end where the path wanted them."""
    target = grasping.pulse2angle(pulses)
    sent = target.copy()
    for _ in range(tries):
        error = target - np.asarray(node.get_joint_positions(), float)
        if np.max(np.abs(np.degrees(error))) < 0.3:
            break
        sent = sent + np.clip(error, -np.radians(3), np.radians(3))
        node.set_joint_positions(sent, 0.4)
        time.sleep(0.7)


def _settle(node, grasping, pulses, tries=2):
    """The servos stop about 1 deg short of where they are sent (read back at the grasp point, Dec 17).
    Read them and send each joint's remaining error again, so the joints end where the path wanted them."""
    target = grasping.pulse2angle(pulses)
    sent = target.copy()
    for _ in range(tries):
        error = target - np.asarray(node.get_joint_positions(), float)
        if np.max(np.abs(np.degrees(error))) < 0.3:
            break
        sent = sent + np.clip(error, -np.radians(3), np.radians(3))
        node.set_joint_positions(sent, 0.4)
        time.sleep(0.7)


def _report_reach(node, grasping, pulses, p_grasp):
    """Diagnostics at the grasp point: where the servos say the fingertips are, against where they were sent."""
    q_sent = grasping.pulse2angle(pulses)
    q_read = np.asarray(node.get_joint_positions(), float)
    d = _fk(grasping, q_read, "tcp")[:3, 3] - _fk(grasping, q_sent, "tcp")[:3, 3]
    ahead = np.array([p_grasp[0] - grasping.J1_X, p_grasp[1], 0.0])
    ahead /= np.linalg.norm(ahead)
    left = np.array([-ahead[1], ahead[0], 0.0])
    print(f"  at the grasp point: servos read the fingertips {100 * d @ ahead:+.1f} cm farther from the robot, "
          f"{100 * d @ left:+.1f} cm left, {100 * d[2]:+.1f} cm higher than sent; joints 1-5 read minus sent "
          f"{np.round(np.degrees(q_read - q_sent), 1)} deg", flush=True)


def _pick(node, grasping, cube, model_class, look_only):
    print(f"PICK {cube}: opening gripper, arm to the look pose", flush=True)
    node.gripper_open(1.0)

    found = _find(node, grasping, model_class)
    if found is None:
        node.move_to(grasping.Q_OBS)
        return _fail(cube, "not seen in the near and far looks, with the base joint at 0 and +-0.45 rad")
    q_look, est = found
    _report("first look", est)
    q_aim = None                                      # no aimed look: grasp from the look that found the cube
    if q_aim is not None:
        node.move_to(q_aim)
        est2 = _measure(node, grasping, model_class, "aimed")
        if est2 is not None:
            _report("aimed look", est2)
            q_look, est = q_aim, est2
        else:
            print("  aimed look: cube not seen, keeping the first look", flush=True)
    if SAVE_IMAGE:
        _save_debug_image(SAVE_IMAGE)
    if CORNER_CHECK:
        _corner_check(node, grasping, model_class, CORNER_CHECK)
        return True                                   # check only: the arm stays in the look pose
    p_top, yaw = est[0], est[1]

    if not MIN_TOP_Z <= est[4]["measured_top"] <= MAX_TOP_Z:
        node.move_to(grasping.Q_OBS)
        return _fail(cube, f"top face measured {100 * est[4]['measured_top']:.1f} cm high, outside "
                           f"{100 * MIN_TOP_Z:.0f}-{100 * MAX_TOP_Z:.0f} cm: not grasping")

    plan = _plan(node, grasping, p_top, yaw)
    if plan is None:
        node.move_to(grasping.Q_OBS)
        return _fail(cube, "no IK solution for the grasp path: the cube is out of the arm's reach")
    tilt, path, p_grasp = plan

    if look_only:
        if not _is_q_obs(grasping, q_look):
            node.move_to(grasping.Q_OBS)
        print(f"LOOK ONLY {cube}: reachable (gripper tilt up to {tilt} deg), grasp point "
              f"{np.round(100 * p_grasp, 1)} cm. The arm is back in the look pose.", flush=True)
        return True

    print(f"  grasp point {np.round(100 * p_grasp, 1)} cm, gripper tilt up to {tilt} deg",
          flush=True)
    node.move_to(grasping.pulse2angle(path[0]))       # top of the path, 6 cm above the grasp point
    _follow(node, path)                               # straight down to the grasp point
    _settle(node, grasping, path[-1])
    _settle(node, grasping, path[-1])
    _report_reach(node, grasping, path[-1], p_grasp)
    node.gripper_close(1.5)
    time.sleep(1.7)
    _follow(node, path[::-1])                         # straight back up

    node.move_to(q_look)                              # check that the cube left its spot
    after = _measure(node, grasping, model_class, "check")
    # compare the points as measured (no chair snap): a cube held in the gripper reads 4-6 cm higher than on the
    # chair, but the snap would move it back down near its old spot and call a good grasp a miss (Dec 17)
    if after is not None and np.linalg.norm(after[4]["measured_point"] - est[4]["measured_point"]) < STILL_THERE:
        _report("still there", after)
        node.gripper_open(1.0)
        time.sleep(1.2)
        node.move_to(grasping.Q_OBS)
        print(f"  missed: {cube} is still at its spot after lifting (gripper open, arm back in the look pose)",
              flush=True)
        return RETRY
    if not _is_q_obs(grasping, q_look):
        node.move_to(grasping.Q_OBS)                  # back to the look pose, straight ahead
    LAST_PICK.clear()
    T_grasp = _fk(grasping, grasping.pulse2angle(path[-1]), "tcp")   # gripper when the fingers closed
    LAST_PICK.update(cube=cube, grasp_point=[float(p_top[0]), float(p_top[1]), float(p_grasp[2])], yaw=float(yaw),
                     grasp_tilt=float(np.degrees(np.arccos(np.clip(-T_grasp[2, 2], -1, 1)))))
    print(f"PICK SUCCESSFUL {cube}", flush=True)
    return True


TRIES = CFG["pick"]["tries"]                 # attempts per pick: 1 retry after a missed grasp (Dec 17)
RETRY = "retry"           # _pick's answer when the grasp missed: worth trying again


def _pick_tries(node, grasping, cube, model_class, look_only):
    """_pick, once more after a missed grasp. Not repeated when the search found nothing or there is no path."""
    for attempt in range(1, TRIES + 1):
        result = _pick(node, grasping, cube, model_class, look_only)
        if result != RETRY:
            return bool(result)
        if attempt < TRIES:
            print(f"  RETRY {attempt}/{TRIES - 1}: looking again from the look pose", flush=True)
    return _fail(cube, f"the cube is still at its spot after lifting, {TRIES} tries")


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
    RUN.update(action="pick", target=cube)
    t0 = time.time()
    try:
        grasping = _load()
        TIMES["start-up"] = time.time() - t0
        node = grasping.GraspingNode("pick_cube")
        return _pick_tries(node, grasping, cube, model_class, look_only)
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
