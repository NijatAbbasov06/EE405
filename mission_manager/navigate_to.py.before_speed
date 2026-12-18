#!/usr/bin/env python3

import argparse
import json
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ZONE_MAP = ROOT / "zone_map.json"
WAYPOINTS = ("A", "B", "C")


def resolve_waypoint(target, zone_map=ZONE_MAP):
    name = target.strip().casefold()
    if name.upper() in WAYPOINTS:
        return name.upper()
    if name == "home":
        return "home"

    data = json.loads(Path(zone_map).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("scan_status") != "complete":
        raise ValueError("Complete a zone scan before navigating by picture label.")

    label = name.removesuffix(" zone").strip()
    zones = data.get("zones")
    if not isinstance(zones, dict):
        raise ValueError("Zone map has no waypoint records.")

    matches = []
    for waypoint, record in zones.items():
        if waypoint not in WAYPOINTS or not isinstance(record, dict):
            continue
        picture = record.get("picture") or record.get("label")
        if isinstance(picture, str) and picture.casefold() == label:
            matches.append(waypoint)

    if len(matches) != 1:
        raise ValueError(f"Expected one waypoint for {target!r}, found {len(matches)}.")
    return matches[0]


def navigate_to(target, *, go=False, zone_map=ZONE_MAP):
    waypoint = resolve_waypoint(target, zone_map)
    command = [sys.executable, "-u", str(ROOT / "waypoint_nav_test.py"), waypoint]
    if go:
        command.append("--go")

    expected = "NAVIGATION SUCCESSFUL" if go else "DRY RUN COMPLETE"
    confirmed = False

    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                confirmed |= line.strip() == expected
            status = process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            try:
                output, _ = process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise RuntimeError("Waypoint runner did not confirm cancellation.") from None
            if output:
                print(output, end="", flush=True)
            raise

    if status != 0 or not confirmed:
        raise RuntimeError(f"Waypoint {waypoint} did not report {expected} (exit {status}).")

    return waypoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", help="A, B, C, home, or an observed picture label")
    parser.add_argument("--go", action="store_true", help="Drive after the Nav2 path check")
    parser.add_argument("--zone-map", type=Path, default=ZONE_MAP)
    args = parser.parse_args()

    try:
        navigate_to(args.target, go=args.go, zone_map=args.zone_map)
    except KeyboardInterrupt:
        print("Navigation interrupted.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f"Navigation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())