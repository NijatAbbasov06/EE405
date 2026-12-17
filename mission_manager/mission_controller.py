import argparse
import fcntl
import json
from copy import deepcopy

import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from mission_scan import scan_all_zones
from navigate_to import ZONE_MAP, WAYPOINTS, navigate_to, resolve_waypoint
from qwen_planner import ROS_COMMAND_TOPIC, ROS_PLAN_TOPIC, plan_mission
from zone_inventory import verified_cube_action, write_json

from pick_cube_new import pick_cube
from place_cube_new import place_cube
from stack_cube_temporary_new import stack_cube
from push_red_button_new import push_button


ACTION_FUNCTIONS = {
    "pick_cube": pick_cube,
    "place_cube": place_cube,
    "stack_cube": stack_cube,
    "push_button": push_button,
}
ARM_ACTIONS = {"pick_cube", "place_cube", "stack_cube"}
FIXTURE_ACTIONS = {"push_button", "insert_cube"}


def apply_fixture(world, step, waypoint):
    push = step["action"] == "push_button"
    target = "red_button" if push else "hole"

    if (
        step["target"] != target
        or world["objects"][target]["waypoint"] != waypoint
    ):
        expected = world["objects"][target]["waypoint"]
        expected_zone = world["zones"][expected]
        current_zone = world["zones"][waypoint]
        destination = expected_zone.get("picture") or expected_zone.get("label") or expected
        current = current_zone.get("picture") or current_zone.get("label") or waypoint
        raise ValueError(
            f"{target} is in {destination}, but the robot is in {current}. "
            f"Use target {target!r} for {step['action']} and navigate to {destination} first."
        )

    held = world["robot"].get("holding")
    if push:
        if held is not None:
            raise ValueError("Gripper occupied")
        world["button_presses"] = world.get("button_presses", 0) + 1
    else:
        if not held or held != step["cube"]:
            raise ValueError("Wrong cube for insertion")
        world.setdefault("inserted", []).append(held)
        world["robot"]["holding"] = None


class MissionNode(Node):
    def __init__(self):
        super().__init__("mission_controller")
        self.instruction = None
        self.completed_scan_id = None
        self.sub = self.create_subscription(
            String, ROS_COMMAND_TOPIC, self.receive, 10
        )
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
    for step in actions:
        action = step["action"]
        level = 1

        if action == "navigate_to":
            waypoint = resolve_waypoint(step["target"], world_path)
            if waypoint not in simulated["zones"]:
                raise RuntimeError("navigate_to requires a scanned zone.")
        elif action == "return_home":
            if robot.get("holding"):
                raise RuntimeError("Returning home requires an empty gripper.")
            waypoint = "home"
        elif waypoint not in simulated["zones"]:
            raise RuntimeError(f"{action} requires a known zone waypoint.")
        elif action in ARM_ACTIONS:
            if "zone" in step and resolve_waypoint(step["zone"], world_path) != waypoint:
                raise RuntimeError(f"{action} does not match waypoint {waypoint}.")
            with verified_cube_action(simulated, step, waypoint) as level:
                if step.get("level", step.get("support_level", level)) != level:
                    raise RuntimeError(f"Cube height changed at {waypoint}.")

            # The inventory helper replaces the nested world after a cube move.
            robot = simulated["robot"]
        elif action in FIXTURE_ACTIONS:
            apply_fixture(simulated, step, waypoint)
        else:
            raise RuntimeError(f"Unknown action {action}.")

        route.append((step, waypoint, level))

    if robot.get("holding") != plan["holding"]:
        raise RuntimeError("The final gripper state differs from the validated plan.")

    return route, simulated


def run(node, text, args):
    path = ZONE_MAP
    world = json.loads(path.read_text()) if path.exists() else {}

    if world.get("pending_action") or world.get("scan_status") == "uncertain":
        raise RuntimeError("Check the interrupted action first")

    if args.execute:
        if world.get("robot", {}).get("holding") is not None:
            raise RuntimeError("Check the held cube before rescanning")

        stacked = any(
            isinstance(c, dict) and c.get("on")
            for z in world.get("zones", {}).values()
            for c in z.get("cubes") or []
        )
        finished = (
            bool(world.get("scan_id"))
            and world["scan_id"] == node.completed_scan_id
        )
        if stacked and not finished:
            raise RuntimeError("Previous return home was not confirmed")

        node.report("LIVE scanning A, B, C")
        world = scan_all_zones()

    if world.get("scan_status") != "complete":
        raise RuntimeError("A complete scan is required")

    node.report("Planning: " + text)
    plan = plan_mission(
        text,
        world,
        validate_route=lambda candidate: prepare_route(candidate, world, path),
    )

    if plan.get("status") != "ready":
        raise RuntimeError(plan.get("reason", "Plan rejected"))

    if args.execute:
        if any(step["action"] == "insert_cube" for step in plan["actions"]):
            raise RuntimeError("Cube insertion is not implemented")
        if plan["holding"] is not None:
            raise RuntimeError("Mission must finish with an empty gripper")
        if plan["return_home"] is not True:
            raise RuntimeError("Mission must return home")

    route, sim = prepare_route(plan, world, path)

    preview = dict(
        plan,
        validated=True,
        execution_enabled=args.execute,
        stop_actions=["insert_cube"],
    )
    node.preview.publish(String(data=json.dumps(preview)))

    print("========== GENERATED PLAN ==========")
    print(json.dumps([s for s, _, _ in route], indent=2), flush=True)

    mode = "LIVE" if args.execute else "SIM"
    current = WAYPOINTS[-1]

    for i, (step, wp, level) in enumerate(route, 1):
        name = step["action"]
        node.report(f"{mode} {i}/{len(route)} {wp} {json.dumps(step)}")

        if not args.execute:
            continue

        if json.loads(path.read_text()) != world:
            raise RuntimeError("Inventory changed")

        if name in ACTION_FUNCTIONS:
            if current != wp:
                raise RuntimeError(f"{name} requires waypoint {wp}")

            action = ACTION_FUNCTIONS[name]
            if name in ARM_ACTIONS:
                with verified_cube_action(world, step, wp, path=path) as actual:
                    if actual != level:
                        raise RuntimeError("Cube level changed")
                    if action(step) is not True:
                        raise RuntimeError(f"{name} failed at {wp}")
            else:
                updated = deepcopy(world)
                apply_fixture(updated, step, wp)
                write_json(
                    path,
                    dict(world, scan_status="uncertain", pending_action=step),
                )
                if action(step) is not True:
                    raise RuntimeError(f"{name} failed at {wp}")
                write_json(path, updated)
                world = updated
            continue

        if name not in ("navigate_to", "return_home"):
            raise RuntimeError("Unknown action")

        if current != wp:
            current = navigate_to(wp, go=True)
            if current != wp:
                raise RuntimeError("Navigation failed")

    result = world if args.execute else sim
    held = result["robot"].get("holding")

    if args.execute:
        if current != "home":
            raise RuntimeError("Robot did not return home")
        if held is not None:
            raise RuntimeError("Gripper is still occupied")
        node.completed_scan_id = result["scan_id"]
        node.report("LIVE mission complete. Robot returned home.")
    else:
        node.report(f"SIM mission complete. Holding: {held or 'nothing'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()

    lock = ZONE_MAP.with_name(".mission.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = MissionNode()

    try:
        while rclpy.ok():
            node.instruction = None
            print("LIVE ready" if args.execute else "SIM ready", flush=True)

            while rclpy.ok() and node.instruction is None:
                rclpy.spin_once(node, timeout_sec=0.2)
            if not rclpy.ok():
                break

            node.destroy_subscription(node.sub)
            try:
                run(node, node.instruction, args)
            except Exception as error:
                node.report(f"STOPPED - {error}")
                if args.execute:
                    return 1

            node.sub = node.create_subscription(
                String, ROS_COMMAND_TOPIC, node.receive, 1
            )
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())