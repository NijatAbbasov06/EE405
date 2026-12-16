#!/usr/bin/env python3
"""place_cube: put the cube that is in the gripper down at the zone where the robot is now (EE405 Team 8).

Placing never drives. To place somewhere else, the plan has a navigate_to step first.

mission_controller.py calls place_cube(step). The only field that matters is "target":
    {"action": "place_cube"}                          automatic: hole box if the hole is seen, else chair
    {"action": "place_cube", "target": "chair"}       free spot on this zone's chair
    {"action": "place_cube", "target": "hole_box"}    on the hole box, HOLE_DISTANCE from the hole
    {"action": "place_cube", "target": "blue_cube"}   on top of the blue cube (stacking)
"cube" (the cube in the gripper) is optional; without it, the cube from the last pick_cube is used.
The planner's existing fields still work: "on" (from stack_cube) means the same as a cube target;
"zone" is checked by the executor; "spot" and "placement" are ignored (the camera picks the spot).
Returns True when the cube is seen at the target after letting go, False otherwise (reason printed).
The arm ends in the look pose Q_OBS with the gripper open.

Steps (arm in the look pose, holding the cube):
  1. Look: up to N_FRAMES RGB images -> YOLO -> every object on this zone's chair or box.
     Cubes: 4 corners -> solvePnP (as in pick_cube) -> top-face centre and rotation, from the robot base.
     Hole, button, chair: rectangle centre in the RGB image -> point on their known surface height.
     The base joint turns (as in pick_cube) if the target cube / hole isn't in view.
  2. Choose the spot:
       chair:     free point closest to 20 cm straight ahead, at least CLEARANCE from other objects
       hole_box:  point HOLE_DISTANCE from the hole that is easiest for the arm to reach
       a cube:    centre of that cube's top face, same rotation as that cube
  3. Release height: the held cube's bottom ends DROP above the surface (chair, box or lower cube).
  4. Move: same tilted path as pick_cube, down, open the gripper, back up, look pose.
  5. Check: look again; the cube must be within CHECK_XY of the spot and CHECK_Z of the right height.

Test by hand on the robot (servo controller and camera running, robot holding a cube):
    python3 place_cube.py                      # automatic target
    python3 place_cube.py chair --look-only    # choose and print the spot, the arm doesn't move down
    python3 place_cube.py blue_cube --cube red_cube
"""

import argparse
import time

import numpy as np

import pick_cube as pc            # same YOLO model, camera numbers, path planning and arm code

# ---- arena numbers: change here --------------------------------------------------------------
CHAIR_TOP = 0.165         # m, floor to chair top (all chairs the same, ruler)
HOLE_BOX_TOP = 0.065      # m, floor to the top of the box with the hole (ruler)
HOLE_DISTANCE = 0.10      # m, cube centre this far from the hole centre when target is hole_box
BUTTON_TOP = 0.207        # m, floor to the top of the red button: chair 16.5 + button 4.2 cm (ruler)
                          #   (used by push_red_button.py: how far down the arm goes depends on it)
DROP = 0.010              # m, cube bottom this far above the surface when the gripper opens
CLEARANCE = 0.035         # m, gap kept between the placed cube's edge and other objects' edges
CHECK_XY = 0.03           # m, after release: cube must be this close to the chosen spot ...
CHECK_Z = 0.015           # m, ... and its top face this close to the expected height
CHAIR_SPOT_GOAL = (0.20, 0.0)   # m, preferred spot on the chair (ahead, left) from the robot base
# -----------------------------------------------------------------------------------------------

CUBE_HALF_DIAG = pc.CUBE_SIZE / np.sqrt(2)       # centre-to-corner of a cube's top face
SURFACE = {"chair": CHAIR_TOP, "hole_box": HOLE_BOX_TOP}
TARGET_ALIASES = {"chair": "chair", "desk": "chair", "table": "chair",
                  "hole_box": "hole_box", "box": "hole_box", "hole": "hole_box"}


def _parse_target(step):
    """'auto', 'chair', 'hole_box' or a cube label such as 'blue_cube'."""
    raw = step.get("target") or step.get("on") or "auto"
    raw = str(raw).strip().lower()
    if raw in ("auto", "here", "down", "anywhere"):
        return "auto"
    if raw in TARGET_ALIASES:
        return TARGET_ALIASES[raw]
    if raw in pc.TO_MODEL_CLASS:                    # red_cube, green_cube, blue_cube
        return raw
    if raw in pc.LABELS and pc.LABELS[raw] in pc.TO_MODEL_CLASS:   # cube_red -> red_cube
        return pc.LABELS[raw]
    print(f"  place target {raw!r} is not chair, hole_box or a cube: choosing automatically", flush=True)
    return "auto"


def _held_cube(step):
    name = step.get("cube") or pc.LAST_PICK.get("cube")
    name = pc.LABELS.get(name, name)                # accept cube_red as well as red_cube
    return name if name in pc.TO_MODEL_CLASS else None


def _pixel_to_plane(T_cam, K, dist, uv, z):
    """Point on the horizontal plane at height z seen at RGB pixel uv (robot base frame), or None."""
    import cv2
    n = cv2.undistortPoints(np.array([[uv]], np.float64), K, dist).reshape(2)
    ray = T_cam[:3, :3] @ np.array([n[0], n[1], 1.0])
    if abs(ray[2]) < 1e-6:
        return None
    t = (z - T_cam[2, 3]) / ray[2]
    return None if t <= 0 else T_cam[:3, 3] + t * ray


def _project(T_cam, K, dist, p):
    """RGB pixel where robot-base point p appears."""
    import cv2
    p_cam = np.linalg.inv(T_cam) @ np.append(p, 1.0)
    if p_cam[2] <= 0:
        return None
    uv, _ = cv2.projectPoints(p_cam[:3].reshape(1, 3), np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(2)


def _observe(node, g, held):
    """Arm must stand still. Returns a dict: class -> what was seen (medians over the RGB images).
    Cubes: {"top": (3,), "yaw": rad}. Hole / button: {"centre": (3,), "radius": m}.
    Chair: {"box": (4,), "touches": [left, top, right, bottom] image border}."""
    import cv2
    import rclpy
    q = node.get_joint_positions()
    T_cam = np.array(g.forward_kinematics(q, "cam"))
    K, dist = node.marker_detector.camera_intrinsic, node.marker_detector.dist_coeffs
    held_class = pc.TO_MODEL_CLASS.get(held) if held else None
    seen = {}
    images, skipped = 0, False
    node.image = None
    start = time.time()
    while images < g.N_FRAMES and time.time() - start < pc.FRAME_TIMEOUT:
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.image is None:
            continue
        image, node.image = node.image, None
        if not skipped:
            skipped = True
            continue
        images += 1
        h, w = image.shape[:2]
        r = pc._model.predict(image, conf=pc.YOLO_CONF, imgsz=640, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xy = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
        kc = r.keypoints.conf.cpu().numpy() if (r.keypoints is not None and r.keypoints.conf is not None) else None
        for i, box in enumerate(r.boxes):
            name = r.names[int(box.cls.item())]
            x0, y0, x1, y1 = np.asarray(box.xyxy.cpu().numpy()).reshape(-1)[:4]
            if name.startswith("cube_"):
                if name == held_class or xy is None:
                    continue                          # the cube in the gripper: only one of each colour
                pts = xy[i][:4]
                if len(pts) < 4 or (pts <= 0).any() or (kc is not None and (kc[i][:4] < pc.CORNER_CONF).any()):
                    continue
                corners = pc._clockwise(np.asarray(pts, np.float64))
                ok, rvec, tvec = cv2.solvePnP(pc.TOP_FACE, corners.astype(np.float32), K, dist,
                                              flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue
                T = node.get_block_pose(g.MarkerDetectionResult(rvec.reshape(3), tvec.reshape(3), corners), q)
                if T[2, 2] < 0.5 or (held_class is None and T[2, 3] > CHAIR_TOP + 2 * pc.CUBE_SIZE + 0.01):
                    continue                          # not lying flat, or hanging in the gripper
                seen.setdefault(name, []).append((T[:3, 3], np.arctan2(T[1, 0], T[0, 0])))
            elif name == "chair":
                seen.setdefault(name, []).append(np.array([x0, y0, x1, y1]))
            else:                                     # hole, button
                z = {"hole": HOLE_BOX_TOP, "button": BUTTON_TOP}.get(name, CHAIR_TOP)
                c = _pixel_to_plane(T_cam, K, dist, ((x0 + x1) / 2, (y0 + y1) / 2), z)
                if c is not None:
                    rad = 0.5 * max(x1 - x0, y1 - y0) * np.linalg.norm(c - T_cam[:3, 3]) / K[0, 0]
                    seen.setdefault(name, []).append((c, rad))

    out = {"_T_cam": T_cam, "_K": K, "_dist": dist, "_q": q, "_wh": (w, h) if images else (640, 360)}
    for name, items in seen.items():
        if len(items) < pc.MIN_FRAMES:
            continue
        if name.startswith("cube_"):
            yaws = np.array([y for _, y in items])
            out[name] = {"top": np.median(np.array([p for p, _ in items]), axis=0),
                         "yaw": float(np.angle(np.mean(np.exp(4j * yaws))) / 4.0)}
        elif name == "chair":
            box = np.median(np.array(items), axis=0)
            W, H = out["_wh"]
            out[name] = {"box": box, "touches": [box[0] < 4, box[1] < 4, box[2] > W - 5, box[3] > H - 5]}
        else:
            out[name] = {"centre": np.median(np.array([c for c, _ in items]), axis=0),
                         "radius": float(np.median([r for _, r in items]))}
    return out


def _obstacles(seen):
    """(centre xy, radius) of everything on the surface that the placed cube must keep away from."""
    obs = []
    for name, v in seen.items():
        if name.startswith("cube_"):
            obs.append((v["top"][:2], CUBE_HALF_DIAG))
        elif name in ("hole", "button"):
            obs.append((v["centre"][:2], v["radius"]))
    return obs


def _clear(p_xy, obstacles, own_radius=CUBE_HALF_DIAG):
    return all(np.linalg.norm(p_xy - c) >= own_radius + r + CLEARANCE for c, r in obstacles)


def _reachable_guess(p):
    r = np.hypot(p[0] - 0.0251, p[1])               # distance from the arm's turning axis
    return 0.12 <= r <= 0.26


def _chair_candidates(seen):
    """Free points on the chair, best first."""
    T_cam, K, dist, (W, H) = seen["_T_cam"], seen["_K"], seen["_dist"], seen["_wh"]
    obstacles = _obstacles(seen)
    chair = seen.get("chair")
    if chair is None:
        print("  chair not recognised in the RGB image: assuming the surface under the camera is the chair",
              flush=True)
    out = []
    for x in np.arange(0.14, 0.261, 0.01):
        for y in np.arange(-0.10, 0.101, 0.01):
            p = np.array([x, y, CHAIR_TOP])
            uv = _project(T_cam, K, dist, p)
            if uv is None or not (25 <= uv[0] <= W - 25 and 25 <= uv[1] <= H - 25):
                continue                              # only where the camera could check it is free
            if chair is not None:
                (x0, y0, x1, y1), t = chair["box"], chair["touches"]
                m = 15                                # px kept from chair edges that are inside the image
                if not ((t[0] or uv[0] >= x0 + m) and (t[2] or uv[0] <= x1 - m)
                        and (t[1] or uv[1] >= y0 + m) and (t[3] or uv[1] <= y1 - m)):
                    continue
            if _reachable_guess(p) and _clear(p[:2], obstacles):
                out.append(p)
    out.sort(key=lambda p: np.hypot(p[0] - CHAIR_SPOT_GOAL[0], p[1] - CHAIR_SPOT_GOAL[1]))
    return out


def _hole_candidates(seen):
    """Points HOLE_DISTANCE from the hole, easiest to reach first."""
    hole = seen["hole"]["centre"]
    obstacles = [o for o in _obstacles(seen) if np.linalg.norm(o[0] - hole[:2]) > 1e-6]
    out = []
    for a in np.radians(np.arange(0, 360, 30)):
        p = np.array([hole[0] + HOLE_DISTANCE * np.cos(a), hole[1] + HOLE_DISTANCE * np.sin(a), HOLE_BOX_TOP])
        if _reachable_guess(p) and _clear(p[:2], obstacles):
            out.append(p)
    out.sort(key=lambda p: np.hypot(p[0] - CHAIR_SPOT_GOAL[0], p[1] - CHAIR_SPOT_GOAL[1]))
    return out


def _look(node, g, held, want=None):
    """Look from the look pose; if `want` (a YOLO class) isn't seen, turn the base like pick_cube."""
    for j1 in (g.SCAN_J1 if want else [0.0]):
        q = g.Q_OBS.copy()
        q[0] = j1
        node.move_to(q)
        seen = _observe(node, g, held)
        if want is None or want in seen:
            return q, seen
        print(f"  {want} not seen with the base joint at {j1:+.1f} rad", flush=True)
    return None, None


def _fail(reason):
    print(f"PLACE FAILED: {reason}", flush=True)
    return False


def _place(node, g, target, held, look_only):
    print(f"PLACE {held or 'held cube'} on {target}", flush=True)
    want = pc.TO_MODEL_CLASS[target] if target in pc.TO_MODEL_CLASS else ("hole" if target == "hole_box" else None)
    q_look, seen = _look(node, g, held, want)
    if seen is None:
        node.move_to(g.Q_OBS)
        return _fail(f"{want} not seen from the look pose")
    if target == "auto":
        target = "hole_box" if "hole" in seen else "chair"
        print(f"  automatic target: {target}", flush=True)

    yaw = 0.0
    if target in pc.TO_MODEL_CLASS:                   # stack on that cube
        lower = seen[pc.TO_MODEL_CLASS[target]]
        spots, surface, yaw = [lower["top"].copy()], float(lower["top"][2]), lower["yaw"]
        print(f"  {target} top face at {np.round(100 * lower['top'], 1)} cm, yaw {np.degrees(yaw):+.0f} deg",
              flush=True)
    elif target == "hole_box":
        print(f"  hole centre at {np.round(100 * seen['hole']['centre'], 1)} cm (box top assumed "
              f"{100 * HOLE_BOX_TOP:.1f} cm)", flush=True)
        spots, surface = _hole_candidates(seen), HOLE_BOX_TOP
    else:
        spots, surface = _chair_candidates(seen), CHAIR_TOP
    if not spots:
        node.move_to(g.Q_OBS)
        return _fail(f"no free spot on the {target} that the arm can reach")

    plan = None
    for spot in spots[:6]:                            # IK is slow: try the 6 best spots at most
        p_top = np.array([spot[0], spot[1], surface + pc.CUBE_SIZE + DROP])   # held cube's top face
        plan = pc._plan(node, g, p_top, yaw)
        if plan is not None:
            break
    if plan is None:
        node.move_to(g.Q_OBS)
        return _fail("no IK solution for any of the best spots")
    tilt, path, p_release = plan
    print(f"  spot {np.round(100 * spot[:2], 1)} cm (ahead, left), surface {100 * surface:.1f} cm high; "
          f"gripper opens with the cube's bottom {100 * DROP:.1f} cm above it", flush=True)
    if look_only:
        print("LOOK ONLY: spot chosen, the arm stays in the look pose", flush=True)
        return True

    node.move_to(g.pulse2angle(path[0]))              # top of the path
    pc._follow(node, path)                            # straight down
    node.gripper_open(1.0)
    time.sleep(1.2)
    pc._follow(node, path[::-1])                      # straight back up
    node.move_to(q_look)

    after = _observe(node, g, None)                   # check: is the cube there now?
    expected_top = surface + pc.CUBE_SIZE
    names = [pc.TO_MODEL_CLASS[held]] if held else [n for n in after if n.startswith("cube_")]
    for name in names:
        v = after.get(name)
        if v is None:
            continue
        dxy, dz = np.linalg.norm(v["top"][:2] - spot[:2]), abs(v["top"][2] - expected_top)
        if dxy <= CHECK_XY and dz <= CHECK_Z:
            if q_look[0] != g.Q_OBS[0]:
                node.move_to(g.Q_OBS)
            print(f"PLACE SUCCESSFUL: {name} at {np.round(100 * v['top'], 1)} cm", flush=True)
            return True
        print(f"  {name} seen {100 * dxy:.1f} cm from the spot, top face {100 * (v['top'][2] - expected_top):+.1f} cm "
              "from the expected height", flush=True)
    if q_look[0] != g.Q_OBS[0]:
        node.move_to(g.Q_OBS)
    return _fail("the cube is not seen at the chosen spot after letting go")


def place_cube(step=None, look_only=False):
    """Executor entry point. Returns True when the cube is seen at the target, else False."""
    step = dict(step or {})
    target, held = _parse_target(step), _held_cube(step)
    node = None
    pc.TIMES.clear()
    t0 = time.time()
    try:
        g = pc._load()
        pc.TIMES["start-up"] = time.time() - t0
        node = g.GraspingNode("place_cube")
        return _place(node, g, target, held, look_only)
    except Exception as error:
        return _fail(f"{type(error).__name__}: {error}")
    finally:
        if node is not None:
            node.destroy_node()
        pc._print_times(t0)


def main():
    parser = argparse.ArgumentParser(description="Put the held cube down at the current zone.")
    parser.add_argument("target", nargs="?", default="auto",
                        help="auto (default), chair, hole_box, or a cube name such as blue_cube")
    parser.add_argument("--cube", help="the cube in the gripper, e.g. red_cube (only used for the check)")
    parser.add_argument("--look-only", action="store_true",
                        help="choose and print the spot; the arm does not go down")
    args = parser.parse_args()
    import rclpy
    try:
        ok = place_cube({"action": "place_cube", "target": args.target, "cube": args.cube},
                        look_only=args.look_only)
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
