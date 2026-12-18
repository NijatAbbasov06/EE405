#!/usr/bin/env python3
"""Visit A, B, and C and save a fresh SIFT and YOLO26 inventory."""

import argparse
import json
import subprocess
import sys
import time
import uuid
from yolo26_inventory import assign_observed_cubes
from pathlib import Path

from navigate_to import WAYPOINTS, navigate_to
from yolo26_inventory import MODEL_PATH, assign_observed_objects, observe_waypoint
from zone_inventory import write_json
import identify_zone

ROOT = Path(__file__).resolve().parent
ZONE_MAP = ROOT / "zone_map.json"
PICTURES = {"apple", "bird", "bicycle", "cat", "cow", "dog", "horse", "plane", "zebra"}


# Joints 1-5 (rad) for looking over a box at the wall picture: camera 15 deg below horizontal,
# about 41 cm above the floor and 24 cm ahead of the robot centre (FK with camera_extrinsics.json).
WALL_LOOK = [0.0, 0.0, 1.24, 0.65, 0.0]


def _raise_camera():
    import pick_cube_new as pc
    g = pc._load()
    node = g.GraspingNode("zone_wall_look")
    before = node.get_joint_positions()
    print("Raising the camera to 15 deg below horizontal and retrying", flush=True)
    node.move_to(WALL_LOOK, 1.5)
    return node, before


def scan_picture(waypoint, used_pictures=()):
    arm = None                     # (node, joints before) while the camera is raised
    try:
        while True:
            try:
                result = identify_zone.identify(waypoint, frames=12)
                label = result.get("label")
                if result.get("status") != "recognized" or label not in PICTURES:
                    raise RuntimeError(f"No clear picture winner: {result.get('votes', {})}")
                if label in used_pictures:
                    raise RuntimeError(f"{label!r} was already assigned to another zone")
                return result
            except (RuntimeError, OSError, ValueError) as error:
                print(f"SIFT at {waypoint}: {error}. Retrying here.", flush=True)
                if arm is None:
                    arm = _raise_camera()
    finally:
        if arm is not None:        # back to the camera pose the cube scan expects
            node, before = arm
            node.move_to(before, 1.5)
            node.destroy_node()


def scan_all_zones():
    required_files = (
        ROOT / "identify_zone.py",
        ROOT / "waypoint_nav_test.py",
        ROOT / "scan_waypoints.json",
        MODEL_PATH,
    )
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing scan input: {path}")

    state = {
        "scan_id": uuid.uuid4().hex,
        "scan_status": "scanning",
        "zones": {},
        "objects": {},
    }
    write_json(ZONE_MAP, state)
    pictures = set()

    try:
        for waypoint in WAYPOINTS:
            print(f"Scanning waypoint {waypoint}", flush=True)
            navigate_to(waypoint, go=True)

            picture = scan_picture(waypoint, pictures)
            label = picture["label"]
            pictures.add(label)

            detections = observe_waypoint()
            state["zones"][waypoint] = {
                "picture": label,
                "label": label,
                "vote_agreement": picture["vote_agreement"],
                "free_spots": [],
                **detections,
            }
            write_json(ZONE_MAP, state)
            print(f"{waypoint}: {label}, cubes: {detections['cubes']}", flush=True)

        assign_observed_cubes(state["zones"])

        state["objects"] = assign_observed_objects(state["zones"])
        state["robot"] = {"holding": None}
        state["scan_status"] = "complete"
        write_json(ZONE_MAP, state)
    except (Exception, KeyboardInterrupt):
        state["scan_status"] = "failed"
        write_json(ZONE_MAP, state)
        raise

    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go", action="store_true", help="Drive to waypoints A, B, and C")
    if not parser.parse_args().go:
        parser.error("Use --go to drive to waypoints A, B, and C.")

    try:
        scan_all_zones()
    except KeyboardInterrupt:
        sys.exit("Scan interrupted.")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Scan failed: {error}")

    print(f"Scan complete. Saved {ZONE_MAP}")