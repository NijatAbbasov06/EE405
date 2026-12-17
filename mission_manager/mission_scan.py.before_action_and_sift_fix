#!/usr/bin/env python3
"""Visit A, B, and C and save a fresh SIFT and YOLO26 inventory."""

import argparse
import json
import subprocess
import sys
import uuid
from yolo26_inventory import assign_observed_cubes
from pathlib import Path

from navigate_to import WAYPOINTS, navigate_to
from yolo26_inventory import MODEL_PATH, assign_observed_objects, observe_waypoint
from zone_inventory import write_json

ROOT = Path(__file__).resolve().parent
ZONE_MAP = ROOT / "zone_map.json"
PICTURES = {"apple", "bird", "bicycle", "cat", "cow", "dog", "horse", "plane", "zebra"}


def scan_picture(waypoint):
    result_path = Path.home() / f"zone_{waypoint}_result.json"
    previous_stamp = result_path.stat().st_mtime_ns if result_path.exists() else None

    subprocess.run(
        [
            sys.executable, "-u", str(ROOT / "identify_zone.py"),
            "--waypoint", waypoint, "--frames", "12",
        ],
        check=True,
    )

    if not result_path.is_file() or result_path.stat().st_mtime_ns == previous_stamp:
        raise RuntimeError(f"SIFT did not write a new result for {waypoint}.")

    result = json.loads(result_path.read_text(encoding="utf-8"))
    if (
        result.get("waypoint") != waypoint
        or result.get("status") != "recognized"
        or result.get("label") not in PICTURES
        or result.get("vote_agreement", 0) < 0.65
    ):
        raise RuntimeError(f"SIFT could not confirm the picture at {waypoint}.")
    return result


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

            picture = scan_picture(waypoint)
            label = picture["label"]
            if label in pictures:
                raise RuntimeError(f"SIFT reported {label!r} at more than one waypoint.")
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