#!/usr/bin/env python3
"""Ask the local Qwen model for a mission action list."""

import json
import re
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
OLLAMA_TIMEOUT = 60       # s per Qwen try (on the GPU a plan took 2-24 s)
NUM_CTX = 8192
MAX_ACTIONS = 24
MAX_ATTEMPTS = 3
THINK = False          # True: Qwen's own thinking before the JSON (slower)
WORLD_FILE = Path(__file__).with_name("zone_map.json")

NAME = {"type": "string", "minLength": 1}
ACTION_FIELDS = {
    "navigate_to": ({"target": NAME}, ()),
    "pick_cube": ({"cube": NAME}, ()),
    "place_cube": (
        {
            "cube": NAME,
            "zone": NAME,
            "target": {"enum": ["chair", "hole_box"]},
        },
        ("target",),
    ),
    "stack_cube": ({"cube": NAME, "on": NAME, "zone": NAME}, ()),
    "insert_cube": ({"cube": NAME, "target": {"enum": ["hole"]}}, ()),
    "push_button": ({"target": {"enum": ["red_button"]}}, ()),
}


ACTION_SCHEMA = {
    "type": "object",
    "required": ["steps", "actions"],
    "additionalProperties": False,
    "properties": {
        "steps": NAME,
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
        "reason": NAME,
    },
}

SYSTEM_PROMPT = """
You plan actions for a robot with one gripper. There are three zones, each named
after a picture. Every zone has a chair; cubes stand on the chairs. The fixtures
are red_button and hole (the hole is in a box).
You get the instruction and the inventory: each zone's cubes and fixtures, and
what the gripper holds. Answer with one JSON object:
"steps": the plan in words.
  Line 0 is "goal:": the instruction restated, with the zone of every cube and
  fixture it names, read from THIS inventory (never from the examples).
  Then one line per action, each saying where the robot is and what it holds
  after that action. A navigate_to line says why the robot goes there.
"actions": the same plan as actions.

Actions:
- navigate_to target=<zone>: drive to that zone. The first action is always
  navigate_to. Before acting in another zone, navigate_to that zone.
- pick_cube cube=<cube>: pick a cube in the current zone with an empty gripper.
- place_cube cube=<held cube> zone=<current zone>: put the held cube on the chair.
  Add target=hole_box only to put it on the box with the hole.
- stack_cube cube=<held cube> on=<cube> zone=<current zone>: put the held cube on
  top of another cube in the current zone.
- insert_cube cube=<held cube> target=hole: put the held cube into the hole.
- push_button target=red_button: press the button once, with an empty gripper.

Meanings:
- "the cube in the X zone" = the cube listed under zone X.
- "move / place / put A to / into / in the X zone" = pick A, navigate_to X, place_cube.
- "stack A on / onto B", "put A on top of B" = pick A, navigate_to B's zone,
  stack_cube cube=A on=B.
- "insert A into the hole" = pick A, navigate_to the hole's zone, insert_cube.
- "put A on the box with the hole / on the hole box" = pick A, navigate_to the
  hole's zone, place_cube target=hole_box.
- "switch / swap A and B" with A in zone X and B in zone Y = navigate_to X, pick A,
  navigate_to Y, place_cube A, pick B, navigate_to X, place_cube B.
- "press the button" = navigate_to the button's zone, push_button. "twice" = two
  push_button actions.
- "it" = the cube named earlier in the instruction.
- "then" = start the next part after the previous part is finished.

Rules:
- Do every part of the instruction in order. The gripper is empty at the end.
- After each action, update where each cube is, where the robot is and what it holds.
- If the instruction names a zone, cube or fixture that is not in the inventory,
  answer with "actions": [] and "reason" saying what is missing.
- Never add return-home or scan actions.
""".strip()


def example(instruction, zones, steps, actions, reason=None):
    question = {"instruction": instruction, "inventory": {"zones": zones, "holding": None}}
    answer = {"steps": "\\n".join(steps), "actions": actions}
    if reason:
        answer["reason"] = reason
    return [
        {"role": "user", "content": json.dumps(question)},
        {"role": "assistant", "content": json.dumps(answer)},
    ]


def _go(zone):
    return {"action": "navigate_to", "target": zone}


def _pick(cube):
    return {"action": "pick_cube", "cube": cube}


def _place(cube, zone, target="chair"):
    return {"action": "place_cube", "cube": cube, "zone": zone, "target": target}


PRESS = {"action": "push_button", "target": "red_button"}

EXAMPLES = (
    example(
        "Switch the cube in the plane zone and the cube in the bicycle zone.",
        {"bicycle": {"cubes": ["green_cube"], "fixtures": ["hole"]},
         "dog": {"cubes": [], "fixtures": ["red_button"]},
         "plane": {"cubes": ["blue_cube"], "fixtures": []}},
        ["0. goal: swap the cube in plane (blue_cube) and the cube in bicycle (green_cube)",
         "1. navigate_to plane (blue_cube is in plane) | robot: plane | holding: nothing",
         "2. pick blue_cube | robot: plane | holding: blue_cube",
         "3. navigate_to bicycle (blue_cube goes to bicycle) | robot: bicycle | holding: blue_cube",
         "4. place blue_cube | robot: bicycle | holding: nothing",
         "5. pick green_cube | robot: bicycle | holding: green_cube",
         "6. navigate_to plane (green_cube goes to plane) | robot: plane | holding: green_cube",
         "7. place green_cube | robot: plane | holding: nothing"],
        [_go("plane"), _pick("blue_cube"), _go("bicycle"), _place("blue_cube", "bicycle"),
         _pick("green_cube"), _go("plane"), _place("green_cube", "plane")],
    )
    + example(
        "Place the cube in the zebra zone into the dog zone, then push the red button.",
        {"zebra": {"cubes": ["green_cube"], "fixtures": []},
         "horse": {"cubes": ["red_cube"], "fixtures": ["hole"]},
         "dog": {"cubes": [], "fixtures": ["red_button"]}},
        ["0. goal: move the cube in zebra (green_cube) to dog, then press red_button (red_button is in dog)",
         "1. navigate_to zebra (green_cube is in zebra) | robot: zebra | holding: nothing",
         "2. pick green_cube | robot: zebra | holding: green_cube",
         "3. navigate_to dog (green_cube goes to dog) | robot: dog | holding: green_cube",
         "4. place green_cube | robot: dog | holding: nothing",
         "5. push red_button (robot is already in dog, where red_button is) | robot: dog | holding: nothing"],
        [_go("zebra"), _pick("green_cube"), _go("dog"), _place("green_cube", "dog"), PRESS],
    )
    + example(
        "Stack the blue cube onto the red cube in the bird zone.",
        {"cat": {"cubes": ["blue_cube"], "fixtures": ["red_button"]},
         "bird": {"cubes": ["red_cube", "green_cube"], "fixtures": []},
         "apple": {"cubes": [], "fixtures": ["hole"]}},
        ["0. goal: put blue_cube (in cat) on top of red_cube (in bird)",
         "1. navigate_to cat (blue_cube is in cat) | robot: cat | holding: nothing",
         "2. pick blue_cube | robot: cat | holding: blue_cube",
         "3. navigate_to bird (red_cube is in bird) | robot: bird | holding: blue_cube",
         "4. stack blue_cube on red_cube | robot: bird | holding: nothing"],
        [_go("cat"), _pick("blue_cube"), _go("bird"),
         {"action": "stack_cube", "cube": "blue_cube", "on": "red_cube", "zone": "bird"}],
    )
    + example(
        "Place the cube in the dog zone into the zebra zone, then insert the blue cube into the hole.",
        {"dog": {"cubes": ["red_cube"], "fixtures": []},
         "zebra": {"cubes": ["blue_cube"], "fixtures": []},
         "cat": {"cubes": [], "fixtures": ["hole", "red_button"]}},
        ["0. goal: move the cube in dog (red_cube) to zebra, then insert blue_cube (in zebra) into the hole (in cat)",
         "1. navigate_to dog (red_cube is in dog) | robot: dog | holding: nothing",
         "2. pick red_cube | robot: dog | holding: red_cube",
         "3. navigate_to zebra (red_cube goes to zebra) | robot: zebra | holding: red_cube",
         "4. place red_cube | robot: zebra | holding: nothing",
         "5. pick blue_cube (blue_cube is in zebra too) | robot: zebra | holding: blue_cube",
         "6. navigate_to cat (the hole is in cat) | robot: cat | holding: blue_cube",
         "7. insert blue_cube into the hole | robot: cat | holding: nothing"],
        [_go("dog"), _pick("red_cube"), _go("zebra"), _place("red_cube", "zebra"),
         _pick("blue_cube"), _go("cat"), {"action": "insert_cube", "cube": "blue_cube", "target": "hole"}],
    )
    + example(
        "Move the green cube to the horse zone.",
        {"plane": {"cubes": ["green_cube"], "fixtures": ["red_button"]},
         "cat": {"cubes": [], "fixtures": []},
         "zebra": {"cubes": ["red_cube"], "fixtures": ["hole"]}},
        ["0. goal: move green_cube (in plane) to horse; there is no horse zone (zones: plane, cat, zebra)"],
        [],
        reason="No zone named horse",
    )
)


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
        "waypoints": names,
    }


def readable(message, waypoints):
    """Check errors name waypoints A/B/C; Qwen only knows the picture names."""
    return re.sub(r"\b(at|waypoint) ([ABC])\b",
                  lambda m: f"{'in' if m.group(1) == 'at' else 'zone'} {waypoints.get(m.group(2), m.group(2))}",
                  message)


def add_missing_drives(actions, inventory):
    """Python adds navigate_to where Qwen acts in a zone the robot has not driven to (agreed Dec 18)."""
    cube_zone = {cube: info["zone"] for cube, info in inventory["cubes"].items()}
    fixtures = inventory["fixtures"]
    current, fixed = None, []
    for step in actions:
        action = step["action"]
        if action == "navigate_to":
            current = step["target"]
        else:
            if action == "pick_cube":
                needed = cube_zone.get(step["cube"])
            elif action in ("place_cube", "stack_cube"):
                needed = step["zone"]
            elif action == "push_button":
                needed = fixtures.get("red_button")
            else:                                     # insert_cube
                needed = fixtures.get("hole")
            if needed and needed != current:
                print(f"planner: added navigate_to {needed} before {action}", flush=True)
                fixed.append({"action": "navigate_to", "target": needed})
                current = needed
            if action == "pick_cube":
                cube_zone[step["cube"]] = None
            elif action in ("place_cube", "stack_cube"):
                cube_zone[step["cube"]] = step["zone"]
        fixed.append(step)
    return fixed


def prompt_view(inventory):
    """What Qwen sees: each zone with its cubes and fixtures, and the held cube."""
    covered = {info["on"]: cube for cube, info in inventory["cubes"].items() if info["on"]}
    zones = {zone: {"cubes": [], "fixtures": []} for zone in inventory["zones"]}
    for cube, info in inventory["cubes"].items():
        label = cube
        if info["on"]:
            label += f" (on top of {info['on']})"
        if cube in covered:
            label += f" ({covered[cube]} is on top of it)"
        zones[info["zone"]]["cubes"].append(label)
    for fixture, zone in inventory["fixtures"].items():
        if fixture != "chair":                      # every zone has a chair
            zones[zone]["fixtures"].append(fixture)
    return {"zones": zones, "holding": inventory["holding"]}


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
            fields["target"] = {"enum": ["chair"]}
        allowed.append(variant)

    schema["properties"]["actions"]["items"]["anyOf"] = allowed
    return schema


def query_qwen(instruction, inventory, previous_error=None, previous_reply=None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *EXAMPLES, {
        "role": "user",
        "content": json.dumps({"instruction": instruction, "inventory": prompt_view(inventory)}),
    }]
    if previous_error:
        if previous_reply is not None:
            messages.append({"role": "assistant", "content": json.dumps(previous_reply)})
        messages.append({"role": "user", "content": (
            f"That plan was rejected: {previous_error} "
            "Write the complete corrected plan for the same instruction."
        )})

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps({
            "model": MODEL_NAME,
            "stream": False,
            "keep_alive": "5m",                     # unloaded right after planning; 5m only if that is missed
            "think": THINK,
            "format": schema_for_inventory(inventory),
            "options": {"temperature": 0.5 if previous_error else 0,
                        "num_predict": 4096 if THINK else 1600, "num_ctx": NUM_CTX},
            "messages": messages,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT) as response:
        return json.loads(json.load(response)["message"]["content"])


def validate_reply(reply):
    require(
        isinstance(reply, dict) and "actions" in reply
        and reply.keys() <= {"steps", "actions", "reason"},
        "Expected an object containing steps, actions and an optional reason",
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


def warm_up():
    """Load Qwen now and keep it loaded, with the context size the plans use (a different size would reload it).
    Prints how much of it is on the GPU. Never raises."""
    base = OLLAMA_URL.rsplit("/api/", 1)[0]
    try:
        request = urllib.request.Request(
            base + "/api/generate", headers={"Content-Type": "application/json"},
            data=json.dumps({"model": MODEL_NAME, "keep_alive": "5m", "options": {"num_ctx": NUM_CTX}}).encode())
        urllib.request.urlopen(request, timeout=3 * OLLAMA_TIMEOUT).read()
        with urllib.request.urlopen(base + "/api/ps", timeout=5) as response:
            loaded = [m for m in json.load(response).get("models", []) if m.get("name") == MODEL_NAME]
        if loaded and loaded[0].get("size"):
            share = 100 * loaded[0].get("size_vram", 0) / loaded[0]["size"]
            print(f"PLANNER: {MODEL_NAME} loaded, {share:.0f}% on the GPU"
                  + ("" if share > 99 else "  <-- NOT all on the GPU: plans will be slow (too little free memory)"),
                  flush=True)
    except (OSError, ValueError) as error:
        print(f"PLANNER: could not load {MODEL_NAME} in advance: {error}", flush=True)


def gpu_share():
    """Percent of Qwen on the GPU, or None when Qwen is not loaded."""
    base = OLLAMA_URL.rsplit("/api/", 1)[0]
    with urllib.request.urlopen(base + "/api/ps", timeout=5) as response:
        loaded = [m for m in json.load(response).get("models", []) if m.get("name") == MODEL_NAME]
    if not loaded or not loaded[0].get("size"):
        return None
    return 100 * loaded[0].get("size_vram", 0) / loaded[0]["size"]


def unload_qwen():
    """Take Qwen out of memory now and wait until it is gone (max 10 s). Never raises."""
    import time
    base = OLLAMA_URL.rsplit("/api/", 1)[0]
    try:
        request = urllib.request.Request(
            base + "/api/generate", headers={"Content-Type": "application/json"},
            data=json.dumps({"model": MODEL_NAME, "keep_alive": 0}).encode())
        urllib.request.urlopen(request, timeout=30).read()
        for _ in range(40):
            if gpu_share() is None:
                print(f"PLANNER: {MODEL_NAME} unloaded", flush=True)
                return
            time.sleep(0.25)
        print(f"PLANNER: {MODEL_NAME} still loaded after 10 s", flush=True)
    except (OSError, ValueError) as error:
        print(f"PLANNER: could not unload {MODEL_NAME}: {error}", flush=True)


def python_fallback(instruction, world, validate_route, result):
    """Qwen gave no usable plan: the earlier rule planner (qwen_planner_before.py, fixed sentence patterns) writes
    it. Returns a ready plan or None. Printed clearly, because this plan is not from the LLM."""
    try:
        import qwen_planner_before as rules
        rule_world = deepcopy(world)
        for record in rule_world["zones"].values():
            if not record.get("free_spots"):            # scans write []: place_cube finds the real spot
                record["free_spots"] = ["spot_1", "spot_2", "spot_3"]
        old = rules.plan_mission(instruction, rule_world, offline=True)
        if old.get("status") != "ready":
            print(f"PLANNER: Python fallback could not plan either: {old.get('reason')}", flush=True)
            return None
        actions = []
        for step in old["actions"]:
            step = {k: v for k, v in step.items() if k not in ("placement", "spot", "level", "support_level")}
            if step["action"] == "place_cube":
                step.setdefault("target", "chair")
            actions.append(step)
        inventory = build_inventory(world)
        actions = add_missing_drives(actions, inventory)
        holding = inventory["holding"]
        for step in actions:
            if step["action"] == "pick_cube":
                holding = step["cube"]
            elif step["action"] in {"place_cube", "stack_cube", "insert_cube"}:
                holding = None
        candidate = {**result, "status": "ready", "actions": actions, "holding": holding,
                     "return_home": holding is None, "world_source": "observed", "planner": "python_fallback"}
        if validate_route is not None:
            validate_route(candidate)
            candidate["validated"] = True
    except Exception as error:                        # the fallback must never break planning
        print(f"PLANNER: Python fallback failed: {type(error).__name__}: {error}", flush=True)
        return None
    print("PLANNER: Qwen gave no plan, so this plan was made by the Python rule planner (qwen_planner_before.py)",
          flush=True)
    return candidate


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
        previous_reply = None
        for _ in range(MAX_ATTEMPTS):
            reply = None
            try:
                reply = query_qwen(instruction, inventory, previous_error, previous_reply)
                actions = validate_reply(reply)
                if "reason" in reply:
                    return {**result, "status": "cannot_plan", "reason": reply["reason"]}
                for step in actions:
                    if step["action"] == "place_cube":
                        step.setdefault("target", "chair")
                actions = add_missing_drives(actions, inventory)

                holding = inventory["holding"]
                for step in actions:
                    if step["action"] == "pick_cube":
                        holding = step["cube"]
                    elif step["action"] in {"place_cube", "stack_cube", "insert_cube"}:
                        holding = None
                require(holding is None,
                        f"The plan ends with {holding} still in the gripper. "
                        "Finish every part of the instruction; the gripper must be empty at the end.")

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
                previous_error = readable(str(error), inventory["waypoints"])
                previous_reply = reply
            except OSError as error:                  # no answer within OLLAMA_TIMEOUT: another try is as slow
                previous_error = f"Qwen did not answer within {OLLAMA_TIMEOUT} s ({error})"
                print(f"PLANNER: {previous_error}", flush=True)
                break

        fallback = python_fallback(instruction, world, validate_route, result)
        if fallback is not None:
            return fallback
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
    assert plan["actions"] == actions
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