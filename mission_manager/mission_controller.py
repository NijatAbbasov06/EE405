import argparse
import fcntl
import json
import re

from copy import deepcopy
from pathlib import Path

import rclpy

from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from mission_scan import scan_all_zones

from navigate_to import (
    ZONE_MAP,
    WAYPOINTS,
    navigate_to,
    resolve_waypoint,
)

from qwen_planner import (
    ROS_COMMAND_TOPIC,
    ROS_PLAN_TOPIC,
    parse_instruction,
    plan_mission,
)

from zone_inventory import verified_cube_action, write_json

from pick_cube import pick_cube
from place_cube import place_cube
from stack_cube import stack_cube
from push_red_button import push_button
from insert_cube_into_hole import insert_cube


# ============================================
# ACTION REGISTRY
# ============================================

ARM_ACTIONS = {
    "pick_cube",
    "place_cube",
    "stack_cube"
}

FIXTURE_ACTIONS = {
    "push_button",
    "insert_cube"
}

HANDLERS = {
    fn.__name__: fn
    for fn in (
        pick_cube,
        place_cube,
        stack_cube,
        push_button,
        insert_cube
    )
}


# ============================================
# SIMULATED BUTTON AND INSERTION
# ============================================

def apply_fixture(world, step, waypoint):

    push = step["action"] == "push_button"

    target = "red_button" if push else "hole"

    if (
        step["target"] != target
        or world["objects"][target]["waypoint"] != waypoint
    ):
        raise ValueError("Wrong fixture or waypoint")

    held = world["robot"].get("holding")

    if push:

        if held is not None:
            raise ValueError("Gripper occupied")

        world["button_presses"] = (
            world.get("button_presses", 0) + 1
        )

    else:

        if not held or held != step["cube"]:
            raise ValueError("Wrong cube for insertion")

        world.setdefault("inserted", []).append(held)

        world["robot"]["holding"] = None


class MissionNode(Node):
    def __init__(self, topic):
        super().__init__("mission_controller")
        self.instruction = None
        self.sub = self.create_subscription(String, topic, self.receive, 10)
        self.status = self.create_publisher(String, "/mission_manager/status", 10)
        self.preview = self.create_publisher(String, ROS_PLAN_TOPIC, 10)

    def receive(self, message):
        command, _, instruction = message.data.strip().partition(" ")
        if command.lower() == "run_mission" and instruction.strip():
            self.instruction = instruction.strip()

    def report(self, message):
        print(message, flush=True)
        self.status.publish(String(data=message))


def prepare_route(plan, world, world_path):
    """Replay every action on a copy before allowing live motion."""
    simulated = deepcopy(world)
    robot = simulated.setdefault("robot", {})
    actions = list(plan["actions"])
    if plan["return_home"]:
        actions.append({"action": "return_home"})

    route = []
    waypoint = None
    vacated = set()
    for step in actions:
        action = step["action"]
        level = 1
        if action == "navigate_to":
            waypoint = resolve_waypoint(step["target"], world_path)
        elif action == "return_home":
            if robot.get("holding"):
                raise RuntimeError("Returning home requires an empty gripper.")
            waypoint = "home"
        elif waypoint not in simulated["zones"]:
            raise RuntimeError(f"{action} requires a known zone waypoint.")
        elif action in ARM_ACTIONS:
            if "zone" in step and resolve_waypoint(step["zone"], world_path) != waypoint:
                raise RuntimeError(f"{action} does not match waypoint {waypoint}.")
            if action == "place_cube":
                spot = step["spot"]
                if spot.startswith("vacated:") and (waypoint, spot) not in vacated:
                    raise RuntimeError(f"No saved pickup pose for {waypoint}/{spot}.")
            with verified_cube_action(simulated, step, waypoint) as level:
                if step.get("level", step.get("support_level", level)) != level:
                    raise RuntimeError(f"Cube height changed at {waypoint}.")

            # The inventory helper replaces the nested world after a cube move.
            robot = simulated["robot"]
            if action == "pick_cube" and level == 1:
                vacated.add((waypoint, f"vacated:{step['cube']}"))
        elif action in FIXTURE_ACTIONS:
            apply_fixture(simulated, step, waypoint)
        else:
            raise RuntimeError(f"Unknown action {action}.")
        route.append((step, waypoint, level))

    if robot.get("holding") != plan["holding"]:
        raise RuntimeError("The final gripper state differs from the validated plan.")
    return route, simulated


def run(node, text, args):

    # ========================================
    # 1. CHECK VOICE INSTRUCTION
    # ========================================

    text = re.sub(
        r"\b(red\s+button)\s+(?:2|two)\s+times\b",
        r"\1 twice",
        text,
        flags=re.I
    )

    if any(c.isdigit() for c in text):
        raise ValueError(
            "Unclear number. Say twice for two presses."
        )

    parse_instruction(text)

    path = args.world or ZONE_MAP

    if args.demo:
        path = ZONE_MAP.with_name("demo_map.json")

    world = (
        json.loads(path.read_text())
        if path.exists()
        else {}
    )

    if (
        world.get("pending_action")
        or world.get("scan_status") == "uncertain"
    ):
        raise RuntimeError(
            "Check the interrupted action first"
        )

    # ========================================
    # 2. FRESH PHYSICAL SCAN
    # ========================================

    if args.execute:

        stacked = any(
            isinstance(c, dict) and c.get("on")
            for z in world.get("zones", {}).values()
            for c in z.get("cubes") or []
        )

        if stacked or world.get("robot", {}).get("holding"):
            raise RuntimeError(
                "Resolve the previous stack or held cube before rescanning"
            )

        node.report("LIVE scanning A, B, C")

        world = scan_all_zones()

    if world.get("scan_status") != "complete":
        raise RuntimeError("A complete scan is required")

    # ========================================
    # 3. GENERATE QWEN PLAN
    # ========================================

    node.report("Planning: " + text)

    plan = plan_mission(
        text,
        world,
        offline=args.offline
    )

    if (
        plan.get("status") != "ready"
        or plan.get("validated") is not True
    ):
        raise RuntimeError(
            plan.get("reason", "Plan rejected")
        )

    # ========================================
    # 4. VALIDATE COMPLETE ROUTE
    # ========================================

    route, sim = prepare_route(
        dict(plan, return_home=False),
        world,
        path
    )

    # Automatically append return home.

    route.append(
        ({"action": "return_home"}, "home", 1)
    )

    preview = dict(
        plan,
        return_home=True,
        execution_enabled=args.execute,
        registered_actions=list(HANDLERS)
    )

    node.preview.publish(
        String(data=json.dumps(preview))
    )

    print("========== GENERATED PLAN ==========")

    print(
        json.dumps(
            [s for s, _, _ in route],
            indent=2
        ),
        flush=True
    )

    # ========================================
    # 5. EXECUTE ACTIONS
    # ========================================

    mode = "LIVE" if args.execute else "SIM"

    current = WAYPOINTS[-1]

    for i, (step, wp, level) in enumerate(route, 1):

        name = step["action"]

        node.report(
            f"{mode} {i}/{len(route)} "
            f"{wp} {json.dumps(step)}"
        )

        # Simulation never moves hardware.

        if not args.execute:
            continue

        if json.loads(path.read_text()) != world:
            raise RuntimeError("Inventory changed")

        if name in HANDLERS:
            if current != wp:
                raise RuntimeError(f"{name} requires waypoint {wp}")

            updated = deepcopy(world)
            if name in ARM_ACTIONS:
                with verified_cube_action(updated, step, wp) as actual:
                    if actual != level:
                        raise RuntimeError("Cube level changed")
            else:
                apply_fixture(updated, step, wp)

            pending = dict(world, scan_status="uncertain",
                           pending_action=dict(step, waypoint=wp))
            write_json(path, pending)
            try:
                ok = HANDLERS[name](step.copy())
            except NotImplementedError:
                if json.loads(path.read_text()) == pending:
                    write_json(path, world)
                raise

            if ok is not True:
                raise RuntimeError(f"{name} did not confirm success")
            if json.loads(path.read_text()) != pending:
                raise RuntimeError("Inventory changed during action")
            write_json(path, updated)
            world = updated
            continue

        # Navigation actions.

        if name not in ("navigate_to", "return_home"):
            raise RuntimeError("Unknown action")

        if current != wp:

            current = navigate_to(wp, go=True)

            if current != wp:
                raise RuntimeError("Navigation failed")

    # ========================================
    # 6. MISSION RESULT
    # ========================================

    if not args.execute:

        node.report(
            f"SIM inserted {sim.get('inserted', [])}, "
            f"button presses {sim.get('button_presses', 0)}"
        )

    node.report(
        f"{mode} home. "
        f"Holding {plan['holding'] or 'nothing'}"
    )


# ============================================
# MAIN VOICE LOOP
# ============================================

def main(continuous=False):

    p = argparse.ArgumentParser()

    p.add_argument("--instruction", "--text")

    p.add_argument(
        "--topic",
        default=ROS_COMMAND_TOPIC
    )

    p.add_argument(
        "--offline",
        action="store_true"
    )

    modes = p.add_mutually_exclusive_group()

    modes.add_argument("--world", type=Path)

    modes.add_argument(
        "--demo",
        action="store_true"
    )

    modes.add_argument(
        "--execute",
        action="store_true"
    )

    args = p.parse_args()

    if args.execute and args.offline:
        p.error("--offline is simulation only")

    lock = ZONE_MAP.with_name(
        ".mission.lock"
    ).open("a")

    fcntl.flock(
        lock,
        fcntl.LOCK_EX | fcntl.LOCK_NB
    )

    rclpy.init(
        args=[],
        signal_handler_options=SignalHandlerOptions.NO
    )

    node = MissionNode(args.topic)

    try:

        while rclpy.ok():

            node.instruction = args.instruction

            if node.instruction is None:

                print(
                    "LIVE ready"
                    if args.execute
                    else "SIM ready",
                    flush=True
                )

            while rclpy.ok() and node.instruction is None:

                rclpy.spin_once(
                    node,
                    timeout_sec=0.2
                )

            if not rclpy.ok():
                break

            node.destroy_subscription(node.sub)

            try:

                run(
                    node,
                    node.instruction,
                    args
                )

            except Exception as error:

                node.report(f"STOPPED - {error}")

                if (
                    args.execute
                    or not continuous
                    or args.instruction is not None
                ):
                    return 1

            if not continuous or args.instruction is not None:
                return 0

            node.sub = node.create_subscription(
                String,
                args.topic,
                node.receive,
                1
            )

    except KeyboardInterrupt:

        return 130

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
