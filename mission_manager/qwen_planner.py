#!/usr/bin/env python3
"""Ask the local Qwen model for a mission action list."""

import json
import queue
import sys
import threading
import urllib.request
from copy import deepcopy
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


ROS_COMMAND_TOPIC = "/keyboard_teleop/key"
ROS_PLAN_TOPIC = "/mission_manager/plan_preview"
ROS_STATUS_TOPIC = "/mission_manager/planner_status"

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen3.5:2b"
OLLAMA_TIMEOUT = 180
MAX_ACTIONS = 24
MAX_ATTEMPTS = 2
WORLD_FILE = Path(__file__).with_name("zone_map.json")

NAME = {"type": "string", "minLength": 1}
UPPER_LEVEL = {"type": "integer", "minimum": 2}
ACTION_FIELDS = {
    "navigate_to": ({"target": NAME}, ()),
    "pick_cube": ({"cube": NAME, "level": UPPER_LEVEL}, ("level",)),
    "place_cube": (
        {"cube": NAME, "zone": NAME, "target": {"enum": ["auto", "chair", "hole_box"]}},
        ("target",),
    ),
    "stack_cube": (
        {"cube": NAME, "on": NAME, "zone": NAME, "support_level": UPPER_LEVEL},
        ("support_level",),
    ),
    "insert_cube": ({"cube": NAME, "target": {"enum": ["hole"]}}, ()),
    "push_button": ({"target": {"enum": ["red_button"]}}, ()),
}

ACTION_SCHEMA = {
    "type": "object",
    "required": ["actions"],
    "additionalProperties": False,
    "properties": {
        "reason": NAME,
        "actions": {
            "type": "array",
            "maxItems": MAX_ACTIONS,
            "items": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {"action": {"enum": [name]}, **fields},
                        "required": [
                            "action",
                            *(field for field in fields if field not in optional),
                        ],
                        "additionalProperties": False,
                    }
                    for name, (fields, optional) in ACTION_FIELDS.items()
                ]
            },
        },
    },
}

SYSTEM_PROMPT = """
Return one JSON object containing the complete ordered robot action list.
Use the actual user instruction and the starting inventory. Example locations
below are examples only. Use exact zone labels and cube IDs from the inventory.

LOCATION RULE FOR EVERY ACTION:
1. Find the required zone. For pick_cube use the cube's current zone. For
   stack_cube use the support cube's current zone. For place_cube use the
   requested destination zone. For push_button use fixtures.red_button.
   For insert_cube use fixtures.hole.
2. If the robot's planned current zone differs from the required zone, emit
   navigate_to with the required ZONE LABEL before the action. At the start
   of a plan, the current zone is unknown. After each navigation remember
   that zone. Check again for every action, including actions after "then".
3. The words red_button and hole name fixtures, not navigation destinations.
   Example: if fixtures.red_button is zebra, go to zebra, then push_button
   with target red_button. If already in zebra, press without another trip.

Use one gripper. Navigate before picking. Only pick an accessible, uncovered
cube with an empty gripper. If a cube is covered, pick the upper cube first
and put it down away from the support. On pickup, level 1 is the base and a
higher level is the cube's position in the stack. Include level only above 1.

Use place_cube for putting a held cube down. Supply cube and zone. Specify
target chair or hole_box only when the user asks for that surface. The arm
selects the exact position. Use stack_cube for putting it on another cube.
Supply cube, on, and zone. Include support_level only above level 1.
Remember each new cube location and whether the gripper is occupied.

Use insert_cube with target hole for putting a cube INSIDE the hole.
place_cube with target hole_box puts it ON the box and is a different action.
Press with an empty gripper. Emit one push_button per requested press.
For swaps, remember where each cube was moved. Use a third zone as temporary
placement if needed. The controller handles returning home.

If a required cube, zone, or fixture is unknown, or the mission is unsupported
or ambiguous, return {"actions": [], "reason": "Explain what is missing"}.
Return a complete plan or a reason. A home-only request with an empty gripper
uses {"actions": []}.

Example: "Go to bird, then press the red button twice." Button is in dog.
{"actions":[
  {"action":"navigate_to","target":"bird"},
  {"action":"navigate_to","target":"dog"},
  {"action":"push_button","target":"red_button"},
  {"action":"push_button","target":"red_button"}
]}

Example: "Move blue from bird to dog, then press the red button."
The blue cube is in bird. The button is in zebra.
{"actions":[
  {"action":"navigate_to","target":"bird"},
  {"action":"pick_cube","cube":"blue_cube"},
  {"action":"navigate_to","target":"dog"},
  {"action":"place_cube","cube":"blue_cube","zone":"dog"},
  {"action":"navigate_to","target":"zebra"},
  {"action":"push_button","target":"red_button"}
]}

Example: "Take red, then insert it into the hole, then press the button."
Blue is on top of red in zebra. The hole is in dog. The button is in bird.
{"actions":[
  {"action":"navigate_to","target":"zebra"},
  {"action":"pick_cube","cube":"blue_cube","level":2},
  {"action":"place_cube","cube":"blue_cube","zone":"zebra"},
  {"action":"pick_cube","cube":"red_cube"},
  {"action":"navigate_to","target":"dog"},
  {"action":"insert_cube","cube":"red_cube","target":"hole"},
  {"action":"navigate_to","target":"bird"},
  {"action":"push_button","target":"red_button"}
]}
""".strip()



def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_inventory(world):
    require(world.get("scan_status") == "complete", "A complete scan is required")
    zones = world["zones"]
    require(isinstance(zones, dict) and len(zones) == 3, "Expected three scanned zones")

    names = {}
    cubes = {}
    complete_zones = []
    for waypoint, record in zones.items():
        name = record.get("picture") or record.get("label")
        require(
            isinstance(name, str) and name and name not in names.values(),
            f"Missing or duplicate zone label at {waypoint}",
        )
        names[waypoint] = name
        observed = record.get("cubes")
        if record.get("cubes_observed", observed is not None):
            require(isinstance(observed, list), f"Invalid cube inventory in {name}")
            complete_zones.append(name)
        for item in observed or []:
            data = {"id": item} if isinstance(item, str) else item
            cube = data["id"]
            require(isinstance(cube, str) and cube and cube not in cubes,
                    f"Invalid or duplicate cube in {name}")
            cubes[cube] = {
                "zone": name,
                "on": data.get("on"),
                "accessible": data.get("accessible", True),
            }

    fixtures = {}
    for name, record in world.get("objects", {}).items():
        if record is not None:
            zone = names.get(record.get("waypoint")) or record.get("zone")
            require(zone in names.values(), f"Unknown zone for {name}")
            fixtures[name] = zone

    return {
        "zones": list(names.values()),
        "complete_cube_zones": complete_zones,
        "cubes": cubes,
        "fixtures": fixtures,
        "holding": world.get("robot", {}).get("holding"),
    }


def schema_for_inventory(inventory):
    schema = deepcopy(ACTION_SCHEMA)
    variants = schema["properties"]["actions"]["items"]["anyOf"]
    zones = inventory["zones"]
    known_cubes = set(inventory["cubes"])
    if inventory["holding"]:
        known_cubes.add(inventory["holding"])
    cubes = sorted(known_cubes)
    fixtures = inventory["fixtures"]
    allowed = []

    for variant in variants:
        fields = variant["properties"]
        action = fields["action"]["enum"][0]
        if "cube" in fields and not cubes:
            continue
        if action == "push_button" and "red_button" not in fixtures:
            continue
        if action == "insert_cube" and "hole" not in fixtures:
            continue
        if action == "navigate_to":
            fields["target"] = {"enum": zones}
        if "zone" in fields:
            fields["zone"] = {"enum": zones}
        if "cube" in fields:
            fields["cube"] = {"enum": cubes}
        if "on" in fields:
            fields["on"] = {"enum": cubes}
        if action == "place_cube" and "hole" not in fixtures:
            fields["target"] = {"enum": ["auto", "chair"]}
        allowed.append(variant)

    schema["properties"]["actions"]["items"]["anyOf"] = allowed
    return schema


def query_qwen(instruction, inventory, previous_error=None):
    content = {"instruction": instruction, "inventory": inventory}
    if previous_error:
        content["previous_error"] = previous_error

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps({
            "model": MODEL_NAME,
            "stream": False,
            "think": False,
            "format": schema_for_inventory(inventory),
            "options": {"temperature": 0, "num_predict": 1600},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(content)},
            ],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT) as response:
        return json.loads(json.load(response)["message"]["content"])


def validate_reply(reply):
    require(
        isinstance(reply, dict) and "actions" in reply
        and reply.keys() <= {"actions", "reason"},
        "Expected an object containing actions and an optional reason",
    )
    actions = reply["actions"]
    require(isinstance(actions, list) and len(actions) <= MAX_ACTIONS,
            "Expected an actions list within the action limit")
    if "reason" in reply:
        reason = reply["reason"]
        require(not actions and isinstance(reason, str) and bool(reason.strip()),
                "A rejection must contain a reason and an empty actions list")

    for step in actions:
        require(isinstance(step, dict), "Each action must be an object")
        name = step.get("action")
        require(isinstance(name, str) and name in ACTION_FIELDS,
                f"Unsupported action: {name!r}")
        fields, optional = ACTION_FIELDS[name]
        supplied = step.keys() - {"action"}
        require(set(fields) - set(optional) <= supplied <= set(fields),
                f"Wrong fields for {name}")
        for field in supplied:
            value = step[field]
            spec = fields[field]
            if "enum" in spec:
                valid = value in spec["enum"]
            elif spec["type"] == "integer":
                valid = type(value) is int and value >= spec["minimum"]
            else:
                valid = isinstance(value, str) and bool(value.strip())
            require(valid, f"Invalid {name}.{field}")

    return actions


def plan_mission(instruction, world=None, *, validate_route=None):
    result = {
        "instruction": instruction,
        "actions": [],
        "execution_enabled": False,
        "validated": False,
    }
    try:
        if world is None:
            world = json.loads(WORLD_FILE.read_text(encoding="utf-8"))
        inventory = build_inventory(world)

        previous_error = None
        for _ in range(MAX_ATTEMPTS):
            try:
                reply = query_qwen(instruction, inventory, previous_error)
                actions = validate_reply(reply)
                if "reason" in reply:
                    return {**result, "status": "cannot_plan", "reason": reply["reason"]}

                holding = inventory["holding"]
                for step in actions:
                    if step["action"] == "pick_cube":
                        holding = step["cube"]
                    elif step["action"] in {"place_cube", "stack_cube", "insert_cube"}:
                        holding = None

                candidate = {
                    **result,
                    "status": "ready",
                    "actions": actions,
                    "holding": holding,
                    "return_home": holding is None,
                    "world_source": "observed",
                }
                if validate_route is not None:
                    validate_route(candidate)
                    candidate["validated"] = True
                return candidate
            except (RuntimeError, ValueError, KeyError, TypeError) as error:
                previous_error = str(error)

        raise ValueError(previous_error or "Qwen did not return a valid plan")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return {**result, "status": "cannot_plan", "reason": str(error)}


class QwenPlannerNode(Node):
    """Publish plan previews when running without the mission controller."""

    def __init__(self):
        super().__init__("qwen_mission_planner")
        self.plan_pub = self.create_publisher(String, ROS_PLAN_TOPIC, 10)
        self.status_pub = self.create_publisher(String, ROS_STATUS_TOPIC, 10)
        self.command_sub = self.create_subscription(
            String, ROS_COMMAND_TOPIC, self.on_command, 10
        )
        self.requests = queue.Queue()
        self.results = queue.Queue()
        self.busy = False
        self.worker = threading.Thread(target=self.worker_loop, daemon=True)
        self.worker.start()
        self.timer = self.create_timer(0.1, self.publish_pending_results)

    def publish_status(self, status, detail=""):
        self.status_pub.publish(String(data=json.dumps({"status": status, "detail": detail})))

    def on_command(self, message):
        command, _, instruction = message.data.strip().partition(" ")
        if command.lower() != "run_mission":
            return
        instruction = instruction.strip()
        if not instruction:
            self.publish_status("rejected", "Empty instruction")
            return
        if self.busy:
            self.publish_status("busy", "Another mission is being planned")
            return
        self.busy = True
        self.publish_status("planning", instruction)
        self.requests.put(instruction)

    def worker_loop(self):
        while True:
            self.results.put(plan_mission(self.requests.get()))

    def publish_pending_results(self):
        try:
            result = self.results.get_nowait()
        except queue.Empty:
            return
        self.plan_pub.publish(String(data=json.dumps(result)))
        self.publish_status(
            result["status"], result.get("reason", "Plan preview published")
        )
        self.busy = False


def run_self_tests():
    from unittest.mock import patch

    world = {
        "scan_status": "complete",
        "zones": {
            "A": {"picture": "bird", "cubes": ["red_cube"]},
            "B": {"picture": "dog", "cubes": []},
            "C": {"picture": "zebra", "cubes": []},
        },
    }
    actions = [
        {"action": "navigate_to", "target": "bird"},
        {"action": "pick_cube", "cube": "red_cube"},
        {"action": "navigate_to", "target": "dog"},
        {"action": "place_cube", "cube": "red_cube", "zone": "dog"},
    ]
    with patch(__name__ + ".query_qwen", return_value={"actions": actions}):
        plan = plan_mission("Take red over to dog and put it down.", world)

    assert plan["status"] == "ready", plan
    assert plan["actions"] is actions
    assert plan["holding"] is None and plan["return_home"]
    print("PASS: Qwen's action list is forwarded unchanged")


def main():
    if "--self-test" in sys.argv:
        run_self_tests()
        return

    rclpy.init()
    node = QwenPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()