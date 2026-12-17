
#!/usr/bin/env python3
# EE405 Team 8 - Qwen Mission Planner
# Version 2: Planning and validation only.
# IMPORTANT: This file does NOT control robot motion.

import copy
import json
import queue
import re
import sys
import threading
import urllib.request
import urllib.error

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROS_COMMAND_TOPIC = "/keyboard_teleop/key"
ROS_PLAN_TOPIC = "/mission_manager/plan_preview"
ROS_STATUS_TOPIC = "/mission_manager/planner_status"

from mission_config import CFG   # settings: mission_config.yaml
OLLAMA_URL = CFG["planner"]["ollama_url"]
MODEL_NAME = CFG["models"]["planner_llm"]

OLLAMA_TIMEOUT = CFG["planner"]["timeout"]
MAX_ACTIONS = CFG["planner"]["max_actions"]
MAX_ATTEMPTS = CFG["planner"]["max_attempts"]

# Keep this True until real perception and execution are ready.
SIMULATION_ONLY = CFG["planner"]["simulation_only"]


# ============================================================
# 2. ENVIRONMENT DEFINITIONS
# ============================================================

from pathlib import Path

WORLD_FILE = Path(__file__).with_name("zone_map.json")
COLORS = ("red", "green", "blue")
GOAL_KINDS = ("take", "transfer", "swap", "stack", "insert", "push", "navigate")

GOAL_SCHEMA = {
    "type": "object",
    "required": ["goals"],
    "additionalProperties": False,
    "properties": {
        "goals": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {
                "type": "object",
                "required": ["kind", "cube", "source", "target"],
                "additionalProperties": False,
                "properties": {
                    "kind": {"enum": list(GOAL_KINDS)},
                    **{
                        key: {"type": ["string", "null"]}
                        for key in ("cube", "source", "target")
                    },
                },
            },
        },
    },
}

def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def label(value):
    aliases = {"airplane": "plane", "aeroplane": "plane", "bike": "bicycle"}
    return aliases.get(value, value)


def goal(kind, cube=None, source=None, target=None):
    return {
        "kind": kind,
        "cube": cube,
        "source": label(source),
        "target": label(target),
    }


DEST = r"(?:the )?(?P<target>[a-z]+)(?: zone)?"
CUBE = (
    r"(?:(?P<pronoun>it)|(?:the )?(?:(?P<cube>red|green|blue) )?(?:cube|block)"
    r"(?: (?:in|from) (?:the )?(?P<source>[a-z]+) zone)?)"
)

PATTERNS = {
    "stack": (
        r"(?:stack|place|put) (?:(?P<pronoun>it)|(?:the )?(?P<cube>red|green|blue) cube)"
        r" (?:on|onto|on top of) (?:the )?(?P<source>red|green|blue) cube"
        rf"(?: in {DEST})?"
    ),
    "insert": rf"(?:insert|put|place) {CUBE} (?:in|into) (?:the )?hole",
    "transfer": (
        rf"(?:place|put|move|transfer|take) {CUBE}"
        rf" (?:somewhere )?(?:in|into|to|on) {DEST}"
    ),
    "take": rf"(?:take|pick up|grab) {CUBE}",
    "push": r"(?:push|press) (?:the )?red button(?: again| (?P<twice>twice))?",
    "navigate": rf"(?:go|drive|navigate) to {DEST}",
    "swap": (
        r"(?:swap|switch|exchange) (?:the )?cube in (?:the )?(?P<source>[a-z]+) zone "
        r"(?:and|with) (?:the )?cube in (?:the )?(?P<target>[a-z]+) zone",
        r"(?:swap|switch|exchange) (?:the )?(?P<cube>red|green|blue) cube "
        r"(?:and|with) (?:the )?(?P<target>red|green|blue) cube",
    ),
}


def normalize_voice(text):

    # Fix horse's zone → horse zone
    text = re.sub(
        r"\b(horse)\s*['’]\s*s(?=\s+zone\b)",
        r"\1",
        text,
        flags=re.I
    )

    # Fix swup → swap
    text = re.sub(
        r"\bswup(?=\s+(?:the\s+)?(?:(?:red|green|blue)\s+)?cube\b)",
        "Swap",
        text,
        flags=re.I
    )

    # Fix stuck → stack
    cube = r"(?:the\s+)?(?:red|green|blue)\s+cube"

    text = re.sub(
        rf"\bstuck(?=\s+{cube}\s+(?:on|onto|on top of)\s+{cube}\b)",
        "Stack",
        text,
        flags=re.I
    )

    return text


def parse_instruction(instruction):
    instruction = normalize_voice(instruction)
    text = re.sub(r"[^a-z, ]", " ", instruction.lower())
    text = " ".join(text.split()).strip(", ")
    parts = re.split(
        r"\s*,\s*(?:and\s+)?(?:then\s+)?|\s+(?:and\s+)?then\s+|"
        r"\s+and\s+(?=(?:place|put|move|transfer|take|pick|grab|stack|insert|"
        r"press|push|go|drive|navigate|return)\b)",
        text,
    )
    home = bool(re.fullmatch(
        r"(?:return|go back)(?: home| to (?:the )?(?:home|start(?:ing)?(?: point| position)?))",
        parts[-1],
    ))
    if home:
        parts.pop()

    goals = []
    for part in parts:
        part = re.sub(r"^(?:(?:please|robot|jetrover) +)+", "", part)
        match = None
        for kind, forms in PATTERNS.items():
            for form in (forms,) if isinstance(forms, str) else forms:
                match = re.fullmatch(form, part)
                if match:
                    break
            if match:
                break
        require(match, f"Unsupported or ambiguous instruction: {part!r}")
        fields = match.groupdict()
        target = {"insert": "hole", "push": "red_button"}.get(
            kind, fields.get("target")
        )
        goals.append(goal(
            kind, fields.get("pronoun") or fields.get("cube"),
            fields.get("source"), target,
        ))
        if fields.get("twice"):
            goals.append(goals[-1].copy())

    require(0 < len(goals) <= 8 or (home and not goals),
            "Expected one to eight operations")
    return goals, home

# ============================================================
# QWEN FEW-SHOT MISSION PROMPT
# ============================================================

examples = (
    "Swap the cube in the apple zone with the cube in the cat zone.",

    "Place the cube in the dog zone into the apple zone, "
    "then press the red button.",

    "Put the blue cube on top of the red cube in the cat zone.",

    "Stack the blue cube on the green cube, "
    "then take the green cube and insert it into the hole.",

    "Insert the green cube into the hole.",

    "Move the red cube to the chair zone.",

    "Go to the cat zone.",

    "Swap the blue cube and the red cube.",

    "Press the red button twice.",
)

SYSTEM_PROMPT = (
    "Translate the instruction into ordered goals, "
    "exactly one per requested operation. "
    "Output JSON only. "
    "No repeated goals unless explicitly requested. "
    "Use null for absent fields. "
    "Use it only for the word it. "
    "Strip cube and zone from names. "
    "No implicit pickups or home. "
    "Use plane for airplane and bicycle for bike. Examples:\n"
)

for line in examples:
    goals, _ = parse_instruction(line)

    SYSTEM_PROMPT += (
        line + "\n"
        + json.dumps(
            {"goals": goals},
            separators=(",", ":")
        )
        + "\n"
    )

class MissionState:
    def __init__(self, world):
        require(isinstance(world, dict), "World must be an object")
        require(world.get("scan_status", "complete") == "complete",
                "Wait for a completed scan")
        zones = world["zones"]
        require(isinstance(zones, dict) and len(zones) == 3,
                "Expected three observed zone pictures")

        self.zones = {}
        self.aliases = {}
        self.cubes = {}
        self.free = {}
        self.complete = set()
        self.objects = {}
        self.actions = []
        self.held = world.get("robot", {}).get("holding")
        self.last = self.held
        self.at = None

        for key, record in zones.items():
            name = label(record.get("picture", record.get("label", key)))
            require(isinstance(name, str) and name and name not in self.zones,
                    f"Missing or duplicate zone picture: {name!r}")
            self.zones[name] = record
            waypoint = record.get("physical_zone", key)
            require(waypoint not in self.aliases, f"Duplicate waypoint: {waypoint}")
            self.aliases[waypoint] = name

            spots = record.get("free_spots", [])
            require(isinstance(spots, list)
                    and all(isinstance(spot, str) and spot for spot in spots)
                    and len(spots) == len(set(spots)),
                    f"Invalid placement sites for {name}")
            self.free[name] = spots.copy()

            cubes = record.get("cubes")
            if record.get("cubes_observed", cubes is not None):
                require(isinstance(cubes, list), f"Missing cube inventory for {name}")
                self.complete.add(name)

            occupied = set()
            for item in cubes or []:
                data = {"id": item} if isinstance(item, str) else item
                cube = data["id"]
                require(cube in {color + "_cube" for color in COLORS}
                        and cube not in self.cubes,
                        f"Unknown or duplicate cube: {cube}")
                spot = data.get("spot")
                if spot is not None:
                    require(isinstance(spot, str)
                            and spot not in occupied and spot not in spots,
                            f"Placement spot conflicts with {cube}")
                    occupied.add(spot)
                self.cubes[cube] = {
                    "zone": name,
                    "on": data.get("on"),
                    "spot": spot,
                    "accessible": data.get("accessible", True),
                }

        objects = world.get("objects", world.get("special_objects", {}))
        for name, data in objects.items():
            if data is not None:
                dest = data.get("zone") or self.aliases.get(data.get("waypoint"))
                require(dest in self.zones, f"Unknown waypoint for {name}")
                self.objects[name] = dest

        if self.held is not None:
            require(self.held in {color + "_cube" for color in COLORS}
                    and self.held not in self.cubes,
                    "Invalid gripper observation")

        for cube, data in self.cubes.items():
            on = data["on"]
            if on is not None:
                require(on in self.cubes and self.cubes[on]["zone"] == data["zone"],
                        f"Unknown support for {cube}")
                require(data["spot"] is None and self.above(on) == cube,
                        f"Inconsistent stack support for {cube}")
            self.level(cube)

    def above(self, cube):
        matches = [name for name, data in self.cubes.items() if data["on"] == cube]
        require(len(matches) <= 1, f"Multiple cubes claim the same support {cube}")
        return matches[0] if matches else None

    def level(self, cube):
        seen = set()
        while cube is not None:
            require(cube not in seen, "Cyclic stack observation")
            seen.add(cube)
            cube = self.cubes[cube]["on"]
        return len(seen)

    def zone(self, name):
        result = name if name in self.zones else self.objects.get(name)
        require(result in self.zones, f"Location is unknown for {name!r}")
        return result

    def resolve(self, selector, source=None):
        zone = self.zone(source) if source is not None else None
        if selector is None:
            require(zone in self.complete, f"Need a complete cube inventory for {source!r}")
            matches = [cube for cube, data in self.cubes.items() if data["zone"] == zone]
            require(len(matches) == 1, f"Specify which cube in {source!r}")
            return matches[0]

        cube = self.last if selector == "it" else selector + "_cube"
        require(cube is not None and (cube == self.held or cube in self.cubes),
                f"Cube {selector!r} is unknown")
        require(zone is None or (cube in self.cubes and self.cubes[cube]["zone"] == zone),
                f"{cube} is not in the stated source zone")
        return cube

    def emit(self, action, **fields):
        self.actions.append({"action": action, **fields})
        require(len(self.actions) <= MAX_ACTIONS, "Plan exceeds the action limit")

    def navigate(self, zone):
        if self.at != zone:
            self.emit("navigate_to", target=zone)
            self.at = zone

    def staging_zone(self, exclude=()):
        chair = self.objects.get("chair") or ("chair" if "chair" in self.zones else None)
        for zone in (chair, *self.zones):
            if zone not in exclude and zone in self.free and self.free[zone]:
                return zone
        raise ValueError("Need a verified free placement spot to clear the stack or swap cubes")

    def clear(self, cube):
        blocker = self.above(cube)
        if blocker is not None:
            self.clear(blocker)
            self.move(blocker, self.staging_zone())

    def take(self, cube):
        if self.held == cube:
            return
        require(self.held is None, f"Set down {self.held} before picking up {cube}")
        self.clear(cube)
        data = self.cubes[cube]
        require(data["accessible"], f"No verified grasp for {cube}")
        level = self.level(cube)
        self.navigate(data["zone"])
        self.emit("pick_cube", cube=cube, **({"level": level} if level > 1 else {}))

        if data["on"] is None:
            self.free[data["zone"]].append(data["spot"] or f"vacated:{cube}")
        del self.cubes[cube]
        self.held = cube

    def move(self, cube, zone):
        require(self.free[zone], f"No verified free placement spot in {zone}")
        spot = self.free[zone].pop(0)
        self.take(cube)
        self.navigate(zone)
        self.emit("place_cube", cube=cube, zone=zone, placement="free_spot", spot=spot)
        self.cubes[cube] = {"zone": zone, "spot": spot, "on": None, "accessible": True}
        self.held = None

    def swap(self, item):
        first = self.resolve(item["cube"], item["source"])
        second = (
            self.resolve(item["target"]) if item["cube"] is not None
            else self.resolve(None, item["target"])
        )
        require(first in self.cubes and second in self.cubes,
                "Both swap cubes must be in zones")
        left, right = self.cubes[first]["zone"], self.cubes[second]["zone"]
        require(left != right, "Swap requires cubes in different zones")
        if self.free[right]:
            self.move(first, right)
            self.move(second, left)
        elif self.free[left]:
            self.move(second, left)
            self.move(first, right)
        else:
            staging = self.staging_zone(exclude=(left, right))
            self.move(first, staging)
            self.move(second, left)
            self.move(first, right)

    def apply(self, item):
        kind, source, target = item["kind"], item["source"], item["target"]
        if kind == "navigate":
            self.navigate(self.zone(target))
            return
        if kind == "push":
            require(self.held is None, "Set down the cube before pushing the button")
            self.navigate(self.zone("red_button"))
            self.emit("push_button", target="red_button")
            return
        if kind == "swap":
            self.swap(item)
            self.last = None
            return

        cube = self.resolve(item["cube"], None if kind == "stack" else source)
        if kind == "take":
            self.take(cube)
        elif kind == "transfer":
            self.move(cube, self.zone(target))
        elif kind == "insert":
            self.take(cube)
            self.navigate(self.zone("hole"))
            self.emit("insert_cube", cube=cube, target="hole")
            self.held = None
        elif kind == "stack":
            bottom = self.resolve(source)
            require(cube != bottom and bottom in self.cubes, "Need two distinct cubes to stack")
            zone = self.zone(target) if target is not None else self.cubes[bottom]["zone"]
            relocate = self.cubes[bottom]["zone"] != zone
            if self.above(bottom) != cube or relocate:
                if self.held == cube and (relocate or self.above(bottom)):
                    self.move(cube, self.staging_zone())
                if relocate:
                    self.move(bottom, zone)
                self.clear(bottom)

                if self.held != cube:
                    self.clear(cube)

                zone = self.cubes[bottom]["zone"]

                if target is not None and zone != self.zone(target):
                    zone = self.zone(target)
                    self.move(bottom, zone)

                self.take(cube)
                self.navigate(zone)
                level = self.level(bottom)
                self.emit("stack_cube", cube=cube, on=bottom, zone=zone,
                          **({"support_level": level} if level > 1 else {}))
                self.cubes[cube] = {"zone": zone, "spot": None,
                                    "on": bottom, "accessible": True}
                self.held = None
        self.last = cube


def goals_match(answer, goals, world):

    if not isinstance(answer, dict) or set(answer) != {"goals"}:
        return False

    items = answer["goals"]

    if not isinstance(items, list) or len(items) != len(goals):
        return False

    state = MissionState(world)

    for want, raw in zip(goals, items):

        if not isinstance(raw, dict) or raw.keys() != want.keys():
            return False

        got = raw.copy()

        # Correct equivalent color-swap representation
        if want["kind"] == "swap" and want["cube"] in COLORS:

            if (
                got["cube"] is None
                and got["source"] == want["cube"]
            ):
                got["cube"] = got["source"]
                got["source"] = None

        # Resolve explicit color versus "it"
        if want["cube"] == "it" and got["cube"] in COLORS:

            if state.last == got["cube"] + "_cube":
                got["cube"] = "it"

        # Accept an inferred source only when verified
        if (
            want["kind"] in ("take", "transfer", "insert")
            and want["cube"] == "it"
            and want["source"] is None
            and got["source"] is not None
        ):
            state.resolve("it", got["source"])
            got["source"] = None

        # Reject any remaining differences
        if got != want:
            return False

        # Update the temporary inventory
        state.apply(want)

    return True


def query_qwen(instruction, previous_error=None):
    content = {"instruction": instruction}
    if previous_error:
        content["previous_error"] = previous_error
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps({
            "model": MODEL_NAME,
            "stream": False,
            "think": False,
            "format": GOAL_SCHEMA,
            "options": {"temperature": 0, "num_predict": 420},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(content)},
            ],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT) as response:
        return json.loads(json.load(response)["message"]["content"])


def plan_mission(instruction, world=None, *, offline=False):
    result = {"instruction": instruction, "actions": [], "execution_enabled": False}
    try:
        instruction = normalize_voice(instruction)
        goals, explicitly_home = parse_instruction(instruction)
        if world is None:
            world = json.loads(WORLD_FILE.read_text(encoding="utf-8"))

        state = MissionState(world)
        for item in goals:
            state.apply(item)
        require(not explicitly_home or state.held is None,
                "Supply a destination before returning home")

        if goals and not offline:
            problem = None
            for _ in range(MAX_ATTEMPTS):
                try:
                    require(goals_match(query_qwen(instruction, problem), goals, world),
                            "The goals changed a cube, destination or clause order")
                    break
                except (ValueError, KeyError, TypeError) as error:
                    problem = str(error)
            else:
                raise ValueError(problem or "Qwen could not confirm the requested goals")

    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return {**result, "status": "cannot_plan", "reason": str(error)}

    return {
        **result,
        "status": "ready",
        "validated": True,
        "actions": state.actions,
        "holding": state.held,
        "return_home": state.held is None,
        "world_source": "offline_test" if offline else "observed",
    }

# ============================================================
# 11. ROS 2 NODE
# ============================================================

class QwenPlannerNode(Node):

    def __init__(self):
        super().__init__("qwen_mission_planner")

        self.plan_pub = self.create_publisher(
            String, ROS_PLAN_TOPIC, 10
        )

        self.status_pub = self.create_publisher(
            String, ROS_STATUS_TOPIC, 10
        )

        self.command_sub = self.create_subscription(
            String,
            ROS_COMMAND_TOPIC,
            self.on_command,
            10
        )

        self.requests = queue.Queue()
        self.results = queue.Queue()

        self.busy = False

        self.worker = threading.Thread(
            target=self.worker_loop,
            daemon=True
        )
        self.worker.start()

        self.timer = self.create_timer(
            0.1, self.publish_pending_results
        )

        self.get_logger().info(
            "Qwen Planner V2 started - SIMULATION ONLY"
        )
        self.get_logger().info(
            "Listening on " + ROS_COMMAND_TOPIC
        )
        self.get_logger().info(
            "Plan previews: " + ROS_PLAN_TOPIC
        )

    def publish_status(self, status, detail=""):
        message = String()
        message.data = json.dumps({
            "status": status,
            "detail": detail
        })
        self.status_pub.publish(message)

    def on_command(self, msg):
        raw = msg.data.strip()
        prefix = "run_mission "

        if not raw.lower().startswith(prefix):
            return

        instruction = raw[len(prefix):].strip()

        if not instruction:
            self.publish_status(
                "rejected", "Empty instruction"
            )
            return

        if self.busy:
            self.publish_status(
                "busy", "Another mission is being planned"
            )
            return

        self.busy = True

        self.get_logger().info(
            "Instruction: " + instruction
        )

        self.publish_status("planning", instruction)
        self.requests.put(instruction)

    def worker_loop(self):
        while True:
            instruction = self.requests.get()

            try:
                result = plan_mission(instruction)
            except Exception as error:
                result = {
                    "status": "cannot_plan",
                    "reason": str(error),
                    "actions": [],
                    "world_source": "SIMULATED",
                    "execution_enabled": False
                }

            self.results.put(result)

    def publish_pending_results(self):
        while not self.results.empty():
            result = self.results.get_nowait()

            message = String()
            message.data = json.dumps(result)

            self.plan_pub.publish(message)

            self.publish_status(
                result["status"],
                result.get("reason", "Plan preview published")
            )

            self.get_logger().info(
                "PLAN RESULT:\n"
                + json.dumps(result, indent=2)
            )

            self.busy = False


# ============================================================
# 12. BUILT-IN VALIDATOR TESTS
# ============================================================

def action(name, **kwargs):
    return {"action": name, **kwargs}


def run_self_tests():
    world = {
        "zones": {
            "A": {"picture": "bird", "cubes": ["red_cube"]},
            "B": {"picture": "horse", "cubes": ["blue_cube"]},
            "C": {"picture": "dog", "cubes": [], "free_spots": ["chair_clear"]},
        },
        "objects": {"chair": {"waypoint": "C"}},
    }

    result = plan_mission(
        "Put the red cube on top of the blue cube, then take the blue cube.",
        world, offline=True,
    )
    assert result["status"] == "ready", result
    arm_actions = [
        step for step in result["actions"] if step["action"] != "navigate_to"
    ]
    assert [step["action"] for step in arm_actions] == [
        "pick_cube", "stack_cube", "pick_cube", "place_cube", "pick_cube",
    ], result
    assert arm_actions[2] == {"action": "pick_cube", "cube": "red_cube", "level": 2}
    assert arm_actions[3]["spot"] == "chair_clear"
    assert result["holding"] == "blue_cube" and not result["return_home"]

    world["zones"]["C"]["free_spots"] = []
    world["zones"]["A"]["cubes"] = []
    world["zones"]["B"]["cubes"] = [
        "blue_cube", {"id": "red_cube", "on": "blue_cube"},
    ]
    rejected = plan_mission("Take the blue cube.", world, offline=True)
    assert rejected["status"] == "cannot_plan" and not rejected["actions"]
    print("PASS: clear the upper cube first and require a verified staging spot")


# ============================================================
# 13. MAIN
# ============================================================

def main():
    if "--self-test" in sys.argv:
        run_self_tests()
        return

    if not SIMULATION_ONLY:
        raise RuntimeError(
            "This version is not approved for robot execution"
        )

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
