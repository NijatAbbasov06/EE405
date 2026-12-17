#!/usr/bin/env python3
"""insert_cube: put the cube that is in the gripper into the hole of the hole box (EE405 Team 8).

The hole box (6.5 cm tall) stands on a chair (16.5 cm), so its top is HOLE_BOX_TOP = 23.0 cm above
the floor (place_cube_new.py, ruler). The hole goes through the whole box, so the 3.0 cm cube
fits completely. Inserting never drives: the plan has navigate_to (hole zone) and pick_cube first.
Corner first: at box height the arm reaches the hole (about 20-26 cm from its turning joint) only with the
gripper tilted 20-35 deg, and the held cube tilts with it. A tilted cube can't pass the 3.3-3.6 cm opening
whole (3.0 * (cos t + sin t) wide), so the gripper lowers it until only its lowest corner is CORNER_DEPTH
inside the hole and lets go: the part inside is CORNER_DEPTH / (sin t * cos t) wide at the rim (2.5 cm at
20 deg), and the free cube can turn level against the hole's walls and drop in. If it is still seen on the
box afterwards, the closed fingertips push down on it once (PUSH_DEPTH below its top face).
While driving to the hole box, keep the arm high (INSERT_LOOK): in the usual look pose the fingertips are
23.1 cm high (FK), at the box top.

mission_controller.py calls insert_cube(step) with
    {"action": "insert_cube", "cube": "green_cube", "target": "hole"}
Returns True when the cube is no longer seen on top of the box after letting go, else False
(reason printed). The arm ends in INSERT_LOOK, high above the box, with the gripper open.

Steps (holding the cube):
  1. Arm to INSERT_LOOK: camera about 17 cm above the box top, tilted 20 deg forward; it sees the
     box top about 12-32 cm ahead of the turning joint, the held cube's bottom stays 4 cm above the
     box. Not found: same pose with the base joint turned 0.45 rad each side.
  2. Hole: YOLO's 4 hole corners (RGB image, median of N_FRAMES images). Each corner pixel is followed
     along its camera ray down to the box top (HOLE_BOX_TOP), so no hole size is needed. Centre = mean
     of the 4 points, rotation = direction of the sides (a square: only mod 90 deg matters).
     Hole cut off by the image edge: look again with the base joint turned toward it.
  3. Path: gripper tilted by one of TILTS for the whole path (the first that reaches), turned so the
     cube's sides are parallel to the hole's sides; the cube moves APPROACH straight down until its lowest
     corner is CORNER_DEPTH below the box top, above the hole centre.
  4. Down the path, servo correction at the bottom (pick_cube_new._settle), open the gripper. Back up the
     same path, back to INSERT_LOOK.
  5. Check: look again. Inserted = the cube is not seen, or seen low (inside the hole) near the hole
     centre. Still on the box: close the gripper, push down on its top face once, look again.

By hand on the robot (holding a cube, robot parked at the hole box):
    python3 insert_cube_into_hole.py --cube green_cube --look-only   # find the hole and plan, no motion down
    python3 insert_cube_into_hole.py --cube green_cube
"""

import argparse
import time

import numpy as np

import pick_cube_new as pc            # arm code, path checks, servo correction
import place_cube_new as pl           # arena numbers (HOLE_BOX_TOP), pixel -> plane

INSERT_LOOK = (-0.1, 0.9, 2.0)        # joints 2-4 of the look pose above the hole box (see step 1)
SEARCH_J1 = (0.0, 0.45, -0.45)        # rad, base joint for the looks, in this order
from mission_config import CFG   # settings: mission_config.yaml
TILTS = tuple(CFG["insert"]["tilts"])  # deg, gripper tilt for the whole insertion path (simulation, Dec 17: reaches a
                          # hole 20-26 cm from the turning joint with a 3 cm approach)
APPROACH = CFG["insert"]["approach"]           # m, straight-down part of the path (6 cm needs more tilt than the arm has)
CORNER_DEPTH = CFG["insert"]["corner_depth"]      # m, the cube's lowest corner goes this far below the box top before letting go
PUSH_DEPTH = CFG["insert"]["push_depth"]         # m, closed fingertips go this far below a stuck cube's top face
INSIDE_XY = 0.015         # m, a low cube this close to the hole centre is in the hole
PUSHES = CFG["insert"].get("pushes", 3)   # pushes at most, while the cube is still partly in the hole
PARTLY_IN_TOP = 0.250     # m, top face lower than this = partly in the hole (lying on the box: 23.0 + 3.0 =
                          # 26.0 cm; YOLO heights were within 0.7 cm on the chair, Dec 17); higher: not pushed
HOLE_EDGE_PX = 4          # px, hole box this close to the image border = cut off


def _fail(reason):
    print(f"INSERT FAILED: {reason}", flush=True)
    return False


def _look_q(j1=0.0):
    return np.array([j1, *INSERT_LOOK, 0.0])


def _images(node, n):
    import rclpy
    out, skipped = [], False
    node.image = None
    t0 = time.time()
    while len(out) < n and time.time() - t0 < pc.FRAME_TIMEOUT:
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.image is None:
            continue
        image, node.image = node.image, None
        if not skipped:                               # first image may be from while the arm moved
            skipped = True
            continue
        out.append(image)
    return out


def _find_hole(node, g, tag):
    """Arm standing still. Returns {"centre": (3,), "yaw": rad, "cut": bool} or None."""
    q = node.get_joint_positions()
    T_cam = np.array(g.forward_kinematics(q, "cam"))
    K, dist = node.marker_detector.camera_intrinsic, node.marker_detector.dist_coeffs
    centres, yaws, cut = [], [], []
    for k, image in enumerate(_images(node, g.N_FRAMES)):
        h, w = image.shape[:2]
        r = pc._model.predict(image, conf=pc.YOLO_CONF, imgsz=640, verbose=False)[0]
        if k == 0:
            pc._save_look(image, r, q, tag)
        if r.boxes is None or r.keypoints is None:
            continue
        xy = r.keypoints.xy.cpu().numpy()
        kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
        best = None
        for i, box in enumerate(r.boxes):
            if r.names[int(box.cls.item())] != "hole":
                continue
            if best is None or box.conf.item() > r.boxes[best].conf.item():
                best = i
        if best is None:
            continue
        x0, y0, x1, y1 = np.asarray(r.boxes[best].xyxy.cpu().numpy()).reshape(-1)[:4]
        cut.append(x0 < HOLE_EDGE_PX or y0 < HOLE_EDGE_PX or x1 > w - 1 - HOLE_EDGE_PX or y1 > h - 1 - HOLE_EDGE_PX)
        pts = xy[best][:4]
        if len(pts) < 4 or (pts <= 0).any() or (kc is not None and (kc[best][:4] < pc.CORNER_CONF).any()):
            continue
        corners = [pl._pixel_to_plane(T_cam, K, dist, tuple(p), pl.HOLE_BOX_TOP) for p in pts]
        if any(c is None for c in corners):
            continue
        corners = np.array(corners)
        centres.append(corners.mean(axis=0))
        sides = np.roll(corners, -1, axis=0) - corners
        yaws.append(np.angle(np.mean(np.exp(4j * np.arctan2(sides[:, 1], sides[:, 0])))) / 4.0)
    if len(centres) < pc.MIN_FRAMES:
        return None
    return {"centre": np.median(np.array(centres), axis=0),
            "yaw": float(np.angle(np.mean(np.exp(4j * np.array(yaws)))) / 4.0),
            "cut": bool(np.mean(cut) > 0.5)}


def _look_for_hole(node, g):
    """INSERT_LOOK with the base joint at 0, then +-0.45 rad. Returns (joint angles, hole) or (None, None)."""
    for j1 in SEARCH_J1:
        q = _look_q(j1)
        node.move_to(q)
        hole = _find_hole(node, g, f"insert_look{j1:+.2f}")
        if hole is None:
            print(f"  hole not seen (base joint {j1:+.2f} rad)", flush=True)
            continue
        if hole["cut"]:                               # look again with the base pointed at it
            phi = np.arctan2(hole["centre"][1], hole["centre"][0] - g.J1_X)
            q2 = _look_q(-phi)
            if not np.allclose(q2, q, atol=0.05):
                print(f"  hole cut off by the image edge: looking again with the base joint at {-phi:+.2f} rad",
                      flush=True)
                node.move_to(q2)
                hole2 = _find_hole(node, g, "insert_aimed")
                if hole2 is not None:
                    return q2, hole2
                node.move_to(q)
        return q, hole
    return None, None


def _cube_tilt_in_gripper():
    """Tilt (deg) the gripper had when it grasped the cube (pick_cube_new.LAST_PICK, same process only).
    Straight-down picks: 0, so the cube is level while the gripper is vertical."""
    return float(pc.LAST_PICK.get("grasp_tilt", 0.0))


def _insert_path(g, hole, hole_yaw):
    """Servo pulses (top -> bottom) that lower the held cube APPROACH straight down until its lowest corner is
    CORNER_DEPTH below the box top over the hole, gripper tilted by one of TILTS, cube lined up with the hole.
    Returns (gripper tilt deg, cube tilt deg, pulses, release point of the fingertips) or None."""
    from scipy.spatial.transform import Rotation
    phi = np.arctan2(hole[1], hole[0] - g.J1_X)
    axis = np.array([np.sin(phi), -np.cos(phi), 0.0])   # level, across the arm (pick_cube's tilt axis)
    for tilt in TILTS:
        cube_tilt = np.radians(abs(tilt - _cube_tilt_in_gripper()))
        # fingertips = cube centre (picked GRASP_DEPTH = half a cube below its top face); the lowest corner
        # is half a cube times (cos + sin) of the cube's tilt below the centre
        lift = pc.CUBE_SIZE / 2 * (np.cos(cube_tilt) + np.sin(cube_tilt))
        p_release = np.array([hole[0], hole[1], pl.HOLE_BOX_TOP - CORNER_DEPTH + lift])
        for k in range(4):                             # 4 gripper turns that line the cube up with the hole
            psi = hole_yaw + k * np.pi / 2
            R = Rotation.from_rotvec(axis * np.radians(tilt)).as_matrix() @ g.top_down_T(p_release, psi)[:3, :3]
            path, q = [], None
            for dz in np.linspace(0.0, APPROACH, pc.PATH_POINTS):
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, p_release + [0.0, 0.0, dz]
                if q is None:                          # bottom of the path: a few starting guesses
                    sol = None
                    roll = pc._wrap(psi - phi - np.pi / 2)   # wrist turn this gripper turn needs (about)
                    for arm in ((0.0, 0.8, 1.8), (0.4, 1.2, np.pi - 1.6), pc.STEEP_SEED):
                        for j5 in (roll, -roll):
                            seed = np.array([-phi, *arm, np.clip(j5, -2.0, 2.0)])
                            sol = g.inverse_kinematics(seed, T, n_restarts=0)
                            if sol is not None:
                                break
                        if sol is not None:
                            break
                else:
                    sol = g.inverse_kinematics(q, T, n_restarts=0)
                if sol is None:
                    break
                q = np.asarray(sol["sol"])
                pulses = pc._path_ok(g, q, path, T)
                if pulses is None:
                    break
                path.append(pulses)
            else:
                return tilt, float(np.degrees(cube_tilt)), np.array(path[::-1]), p_release
    return None


def _cube_seen(node, g, model_class):
    """Median top-face centre (robot base frame) of the held cube's colour if YOLO sees it (any tilt), else None."""
    import cv2
    q = node.get_joint_positions()
    K, dist = node.marker_detector.camera_intrinsic, node.marker_detector.dist_coeffs
    tops = []
    for k, image in enumerate(_images(node, g.N_FRAMES)):
        r = pc._model.predict(image, conf=pc.YOLO_CONF, imgsz=640, verbose=False)[0]
        if k == 0:
            pc._save_look(image, r, q, "insert_check")
        if r.boxes is None or r.keypoints is None:
            continue
        xy = r.keypoints.xy.cpu().numpy()
        for i, box in enumerate(r.boxes):
            if r.names[int(box.cls.item())] != model_class or (xy[i][:4] <= 0).any():
                continue
            corners = pc._clockwise(np.asarray(xy[i][:4], np.float64))
            ok, rvec, tvec = cv2.solvePnP(pc.TOP_FACE, corners.astype(np.float32), K, dist,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                T = node.get_block_pose(g.MarkerDetectionResult(rvec.reshape(3), tvec.reshape(3), corners), q)
                tops.append(T[:3, 3])
    return np.median(np.array(tops), axis=0) if len(tops) >= pc.MIN_FRAMES else None


def _inserted(top, hole):
    """None = in the hole; else a short reason."""
    if top is None:
        return None                                   # not seen: inside the hole (the walls hide it)
    off = np.linalg.norm(top[:2] - hole[:2])
    if top[2] < pl.HOLE_BOX_TOP - 0.01:
        return None if off <= INSIDE_XY else f"fell off the box: top face {100 * top[2]:.1f} cm high, {100 * off:.1f} cm from the hole"
    return f"still on the box: top face {100 * top[2]:.1f} cm high, {100 * off:.1f} cm from the hole centre"


def _push_in(node, g, top):
    """Closed fingertips press down PUSH_DEPTH below the stuck cube's top face, then back up."""
    node.gripper_close(1.0)
    time.sleep(1.0)
    p_top = np.array([top[0], top[1], top[2] - PUSH_DEPTH + g.GRASP_DEPTH])   # _plan subtracts GRASP_DEPTH
    plan = pc._plan(node, g, p_top, 0.0, max_tilt=45)
    if plan is None:
        print("  push: no path to the cube's top face", flush=True)
        return False
    tilt, path, _ = plan
    print(f"  push: closed fingertips press {100 * PUSH_DEPTH:.1f} cm into the cube's top face "
          f"(gripper tilted up to {tilt} deg)", flush=True)
    node.move_to(g.pulse2angle(path[0]))
    pc._follow(node, path)
    if hasattr(pc, "_settle"):
        pc._settle(node, g, path[-1])
    time.sleep(0.5)
    pc._follow(node, path[::-1])
    return True


def _insert(node, g, cube, look_only):
    model_class = pc.TO_MODEL_CLASS.get(cube) if cube else None
    print(f"INSERT {cube or 'held cube'}: arm to the look pose above the hole box", flush=True)
    q_look, hole = _look_for_hole(node, g)
    if hole is None:
        return _fail("hole not seen from the look pose above the box (base joint 0 and +-0.45 rad)")
    c = hole["centre"]
    reach = np.hypot(c[0] - g.J1_X, c[1])
    print(f"  hole centre {100 * (c[0] - g.J1_X):.1f} cm ahead of the turning joint, {100 * c[1]:+.1f} cm left "
          f"(on the box top, {100 * pl.HOLE_BOX_TOP:.1f} cm high); sides at {np.degrees(hole['yaw']):+.0f} deg"
          + ("; still cut off by the image edge" if hole["cut"] else ""), flush=True)

    t0 = time.time()
    aim, r_hole, rc = pc._aim_point(g, c)            # farther at long reach: the arm lands short
    if rc != r_hole:
        print(f"  reach correction: hole {100 * r_hole:.1f} cm from the turning joint, arm sent to {100 * rc:.1f} cm",
              flush=True)
    plan = _insert_path(g, aim, hole["yaw"])
    pc.TIMES["planning"] = pc.TIMES.get("planning", 0.0) + time.time() - t0
    if plan is None:
        return _fail(f"no path to the hole {100 * reach:.1f} cm from the turning joint with the gripper tilted "
                     f"{TILTS[0]}-{TILTS[-1]} deg (simulation: about 20-26 cm reachable)")
    tilt, cube_tilt, path, p_release = plan
    print(f"  path: gripper tilted {tilt} deg (cube {cube_tilt:.0f} deg), {100 * APPROACH:.0f} cm straight down; "
          f"lets go with the cube's lowest corner {100 * CORNER_DEPTH:.1f} cm inside the hole", flush=True)
    if look_only:
        print("LOOK ONLY: hole found and path planned, the arm doesn't go down.", flush=True)
        return True

    node.move_to(g.pulse2angle(path[0]))              # APPROACH above the release point
    pc._follow(node, path)                            # straight down, corner into the hole
    if hasattr(pc, "_settle"):
        pc._settle(node, g, path[-1])
    if hasattr(pc, "_report_reach"):
        pc._report_reach(node, g, path[-1], p_release)
    node.gripper_open(1.0)
    time.sleep(1.5)                                   # let the cube settle into the hole
    pc._follow(node, path[::-1])                      # straight back up
    node.move_to(q_look)

    if model_class is None:
        print("INSERT DONE (no --cube given, so no check)", flush=True)
        return True
    top = _cube_seen(node, g, model_class)
    problem = _inserted(top, c)
    for k in range(1, PUSHES + 1):                    # push while it is still partly in the hole
        if problem is None or not problem.startswith("still on the box") or top is None:
            break
        if top[2] >= PARTLY_IN_TOP:                   # lying on the box: pressing would push the arm into the box
            print(f"  {problem}: lying on the box, not pushed", flush=True)
            break
        print(f"  {problem}: push {k}/{PUSHES}", flush=True)
        if not _push_in(node, g, top):
            break
        node.move_to(q_look)
        node.gripper_open(1.0)
        time.sleep(1.0)
        top = _cube_seen(node, g, model_class)
        problem = _inserted(top, c)
    if problem is not None:
        return _fail(f"{cube} {problem}")
    print(f"INSERT SUCCESSFUL {cube}", flush=True)
    return True


def insert_cube(step, look_only=False):
    """Executor entry point. Returns True / False."""
    step = dict(step or {})
    cube = step.get("cube")
    node = None
    pc.TIMES.clear()
    pc.RUN.update(action="insert", target=cube or "")
    t0 = time.time()
    try:
        g = pc._load()
        pc.TIMES["start-up"] = time.time() - t0
        node = g.GraspingNode("insert_cube")
        return _insert(node, g, cube, look_only)
    except Exception as error:
        return _fail(f"{type(error).__name__}: {error}")
    finally:
        if node is not None:
            node.destroy_node()
        pc._print_times(t0)


def main():
    parser = argparse.ArgumentParser(description="Put the held cube into the hole of the hole box.")
    parser.add_argument("--cube", help="the cube in the gripper, e.g. green_cube (used for the check)")
    parser.add_argument("--look-only", action="store_true", help="find the hole and plan, the arm doesn't go down")
    args = parser.parse_args()
    import rclpy
    try:
        ok = insert_cube({"action": "insert_cube", "cube": args.cube, "target": "hole"}, args.look_only)
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
