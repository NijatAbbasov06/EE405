"""Persist observed zone state and verified cube movements."""

import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path, value):
    path = Path(path)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def cube_id(record):
    return record if isinstance(record, str) else record["id"]


def cube_level(cubes, cube):
    records = {cube_id(record): record for record in cubes}
    level = 1
    seen = set()

    while True:
        if cube in seen or cube not in records:
            raise ValueError("Invalid cube support chain.")
        seen.add(cube)

        record = records[cube]
        support = record.get("on") if isinstance(record, dict) else None
        if support is None:
            return level

        cube = support
        level += 1


@contextmanager
def verified_cube_action(world, step, waypoint, path=None):
    """Commit the inventory change after the arm reports success."""
    if world.get("scan_status", "complete") != "complete":
        raise RuntimeError("Complete a fresh scan before executing cube actions.")

    next_world = deepcopy(world)
    data = next_world["zones"][waypoint]
    cubes = data["cubes"]
    if not isinstance(cubes, list) or data.get("cubes_observed") is False:
        raise RuntimeError(f"Cube inventory at {waypoint} is uncertain.")

    robot = next_world.setdefault("robot", {})
    held = robot.get("holding")
    action = step["action"]
    cube = step["cube"]
    matches = [record for record in cubes if cube_id(record) == cube]
    level = 1

    if action == "pick_cube":
        if held is not None or len(matches) != 1:
            raise RuntimeError(f"Cannot confirm {cube} at {waypoint} with an empty gripper.")
        if any(isinstance(record, dict) and record.get("on") == cube for record in cubes):
            raise RuntimeError(f"Clear the cube stacked on {cube} first.")

        level = cube_level(cubes, cube)
        record = matches[0]
        cubes.remove(record)
        if isinstance(record, dict) and record.get("spot"):
            free_spots = data.setdefault("free_spots", [])
            if record["spot"] not in free_spots:
                free_spots.append(record["spot"])
        robot["holding"] = cube

    elif action in ("place_cube", "stack_cube"):
        if held != cube or matches:
            raise RuntimeError(f"Cannot release {cube} at {waypoint} while holding {held}.")

        record = {"id": cube}
        if action == "stack_cube":
            bottom = step["on"]
            if not any(cube_id(item) == bottom for item in cubes):
                raise RuntimeError(f"Stack support {bottom} was not observed at {waypoint}.")
            if any(isinstance(item, dict) and item.get("on") == bottom for item in cubes):
                raise RuntimeError(f"Another cube already covers {bottom}.")
            level = cube_level(cubes, bottom)
            record["on"] = bottom
        else:
            spot = step["spot"]
            free_spots = data.setdefault("free_spots", [])
            if spot in free_spots:
                free_spots.remove(spot)
            elif not spot.startswith("vacated:"):
                raise RuntimeError(f"{waypoint}/{spot} is not a verified free spot.")
            if not spot.startswith("vacated:"):
                record["spot"] = spot

        cubes.append(record)
        robot["holding"] = None
    else:
        raise ValueError(f"Unsupported inventory change: {action}")

    pending = {
        **world,
        "scan_status": "uncertain",
        "pending_action": {"action": action, "cube": cube, "waypoint": waypoint},
    }
    if path is not None:
        write_json(path, pending)

    try:
        yield level
        if path is not None:
            write_json(path, next_world)
    except (Exception, KeyboardInterrupt):
        world.update(pending)
        raise

    world.clear()
    world.update(next_world)
