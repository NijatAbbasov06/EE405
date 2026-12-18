
import os
import sys
import json
import time
from collections import Counter

from google import genai
from google.genai import types

import rclpy
from sensor_msgs.msg import CompressedImage

sys.path.append('/home/ubuntu/ros2_ws/src/manipulation_experiment')
from run_action_group import ActionGroupExecution

# ============================================================
# CONFIGURATION
# ============================================================

API_KEY = os.environ['API_KEY']
client = genai.Client(api_key=API_KEY)
MODEL = 'gemini-3.5-flash-lite'

POSITIONS = ['left', 'center', 'right']
COLORS = ['red', 'green', 'blue']

LOOK_ACTIONS = [
    'look_left', 'look_center', 'look_right'
]

MANIP_ACTIONS = [
    'pick_left', 'pick_center', 'pick_right',
    'place_left', 'place_center', 'place_right'
]

ACTIONS = LOOK_ACTIONS + MANIP_ACTIONS

MAX_PLAN_ATTEMPTS = 3
MAX_PLAN_LENGTH = 30

ACTION_HELP = """
ROBOT ACTION MODEL:

There are exactly three positions: left, center, right.
Each position is a vertical stack of zero or more cubes.

Available observation actions:
- look_left
- look_center
- look_right

Available manipulation actions:
- pick_left
- pick_center
- pick_right
- place_left
- place_center
- place_right

PHYSICAL RULES:

1. Each pick action removes ONLY the TOP cube of its stack.
2. The gripper can hold ONLY ONE cube at a time.
3. A place action puts the held cube on TOP of a stack.
4. A cube underneath another cube CANNOT be picked directly.
5. A position may be empty.
6. Temporary storage on another stack is allowed.
7. Cubes cannot disappear, duplicate, or change color.
8. The center position is directly in front of the robot.
9. Actions operate on ROBOT positions, not image coordinates.
10. Never assume an action moves a cube underneath another cube.

All stack arrays are expressed BOTTOM TO TOP.
For example:
["green", "red"] means green at bottom, red on top.
"""

# ============================================================
# JSON SCHEMAS
# ============================================================

def plan_schema(actions):
    return {
        'type': 'OBJECT',
        'properties': {
            'reasoning': {'type': 'STRING'},
            'plan': {
                'type': 'ARRAY',
                'items': {
                    'type': 'STRING',
                    'enum': actions
                }
            }
        },
        'required': ['reasoning', 'plan'],
        'property_ordering': ['reasoning', 'plan']
    }


OBS_SCHEMA = {
    'type': 'OBJECT',
    'properties': {
        'stack': {
            'type': 'ARRAY',
            'items': {'type': 'STRING', 'enum': COLORS}
        },
        'uncertain': {'type': 'BOOLEAN'}
    },
    'required': ['stack', 'uncertain'],
    'property_ordering': ['stack', 'uncertain']
}


STATE_SCHEMA = {
    'type': 'OBJECT',
    'properties': {
        position: {
            'type': 'ARRAY',
            'items': {'type': 'STRING', 'enum': COLORS}
        }
        for position in POSITIONS
    },
    'required': POSITIONS,
    'property_ordering': POSITIONS
}


GOAL_SCHEMA = {
    'type': 'OBJECT',
    'properties': {
        'explanation': {'type': 'STRING'},
        'goal_state': STATE_SCHEMA
    },
    'required': ['explanation', 'goal_state'],
    'property_ordering': ['explanation', 'goal_state']
}


# ============================================================
# CAMERA
# ============================================================

def get_image_bytes(node, timeout=15.0):
    image_bytes = None

    def callback(msg):
        nonlocal image_bytes
        image_bytes = bytes(msg.data)

    sub = node.create_subscription(
        CompressedImage,
        '/depth_cam/rgb/image_raw/compressed',
        callback,
        1
    )

    try:
        deadline = time.monotonic() + timeout

        while image_bytes is None:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "No camera image received within 15 seconds"
                )
            rclpy.spin_once(node, timeout_sec=0.1)

        return image_bytes

    finally:
        node.destroy_subscription(sub)


# ============================================================
# GEMINI API
# ============================================================

def ask_gemini(image_bytes, prompt, schema):

    contents = [prompt]

    if image_bytes is not None:
        contents = [
            types.Part.from_bytes(
                data=image_bytes,
                mime_type='image/jpeg'
            ),
            prompt
        ]

    config = types.GenerateContentConfig(
        response_mime_type='application/json',
        response_schema=schema
    )

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=config
            )

            if not response.text:
                raise ValueError("Empty Gemini response")

            return json.loads(response.text)

        except Exception as e:
            print(f"[Gemini error] {e}")

            if attempt < 2:
                print("[Gemini] Retrying in 20 seconds...")
                time.sleep(20)

    raise RuntimeError("Gemini request failed")


# ============================================================
# STATE VALIDATION
# ============================================================

def state_text(state):
    return json.dumps(state, indent=2)


def all_cubes(state):
    return [
        cube
        for position in POSITIONS
        for cube in state[position]
    ]


def valid_state_structure(state):
    if not isinstance(state, dict):
        return False

    if set(state.keys()) != set(POSITIONS):
        return False

    for position in POSITIONS:
        if not isinstance(state[position], list):
            return False

        if any(cube not in COLORS for cube in state[position]):
            return False

    return True


def validate_observation(state):
    if not valid_state_structure(state):
        return False

    # The lab uses one red, one green, and one blue cube.
    return Counter(all_cubes(state)) == Counter(COLORS)


def validate_goal(initial_state, goal_state):
    if not valid_state_structure(goal_state):
        return False

    # Every original cube must still exist in the goal.
    return Counter(all_cubes(initial_state)) == Counter(
        all_cubes(goal_state)
    )


# ============================================================
# PHASE 1: ENVIRONMENT EXPLORATION
# ============================================================

def get_exploration_plan(node, environment_description, task_goal):

    prompt = f"""
{environment_description}
{task_goal}

{ACTION_HELP}

PHASE 1: EXPLORATION

You are NOT allowed to manipulate cubes.

Return exactly three observation actions.

You MUST inspect all three robot-relative positions:
left, center, right.

Each look action must occur exactly once.

Even if multiple cubes appear in the initial image,
do not assume their actual robot-relative positions.

Return a JSON action plan.
"""

    print("[Phase 1] Asking Gemini for exploration plan...")

    result = ask_gemini(
        get_image_bytes(node),
        prompt,
        plan_schema(LOOK_ACTIONS)
    )

    print("[Gemini exploration response]")
    print(json.dumps(result, indent=2))

    proposed = result['plan']

    if any(action not in LOOK_ACTIONS for action in proposed):
        raise RuntimeError("Invalid exploration action")

    # Keep Gemini's order, remove duplicates, add missing views.
    plan = list(dict.fromkeys(proposed))

    for action in LOOK_ACTIONS:
        if action not in plan:
            plan.append(action)

    print(f"[Phase 1 plan] {plan}")

    return plan


def observe_environment(node, action_list, environment_description):

    # Retry a complete scan once if observations are inconsistent.
    for scan_attempt in range(2):

        state = {position: [] for position in POSITIONS}
        uncertain_positions = []

        if scan_attempt > 0:
            print("[Observation] Rechecking all positions...")

        for action_name in action_list:

            node.execute_action_group(action_name)

            node.get_logger().info(
                f"Action group '{action_name}' execution finished."
            )

            time.sleep(1.0)

            position = action_name.replace('look_', '')

            prompt = f"""
{environment_description}

PHASE 1: VISUAL OBSERVATION

The robot has just executed: {action_name}

You are observing the ROBOT-RELATIVE {position.upper()}
position.

IMPORTANT:
The target cube can appear in the CENTER OF THE IMAGE.
That does NOT make it the robot's center position.

Only identify cubes at the position currently being viewed.

If several cubes are vertically stacked there, report ALL
of them in BOTTOM-TO-TOP order.

If the position is empty, return an empty stack.

The possible cube colors are red, green, and blue.

Never invent a color or cube.
If the image is unclear, set uncertain to true.

Examples of JSON:
{{"stack": ["red"], "uncertain": false}}
{{"stack": ["green", "blue"], "uncertain": false}}
{{"stack": [], "uncertain": false}}

Do not identify adjacent positions.
"""

            print(f"[Observation] Checking {position}...")

            result = ask_gemini(
                get_image_bytes(node),
                prompt,
                OBS_SCHEMA
            )

            print(f"[Observation] {position}: {result}")

            state[position] = result['stack']

            if result['uncertain']:
                uncertain_positions.append(position)

        print("[Detected environment]")
        print(state_text(state))

        if validate_observation(state) and not uncertain_positions:
            print("[Observation] Valid environment state")
            return state

        print("[WARNING] Inconsistent or uncertain observations.")
        print("The robot will recheck before planning.")

    raise RuntimeError(
        "Could not reliably identify all three cubes. "
        "Check camera views and cube positions."
    )


# ============================================================
# PHASE 2A: INTERPRET THE TASK GOAL
# ============================================================

def interpret_goal(initial_state, task_goal):

    feedback = ""

    for attempt in range(3):

        prompt = f"""
{ACTION_HELP}

INITIAL ENVIRONMENT STATE:
{state_text(initial_state)}

INSTRUCTOR TASK:
{task_goal}

YOUR JOB:
Translate the natural-language task into an EXACT target state.

Do NOT generate robot actions yet.

IMPORTANT RULES:

- Represent every stack from BOTTOM TO TOP.
- Include all three positions: left, center, right.
- Preserve every cube exactly once.
- Do not invent or remove cubes.
- Respect the specified cube colors and relative order.
- If asked to switch two cubes, exchange their actual
  positions, preserving all other cubes appropriately.
- If asked to stack cubes, respect the requested order.
- Use other positions for temporary storage only during
  planning; the target state must represent the final goal.
- If the task says "in front of the robot", interpret that
  as the center position under this three-position model.
- If stacking order is unspecified, prefer keeping cubes
  already at their desired destination in place.
- If rainbow order is requested for a vertical stack,
  use red, green, blue from BOTTOM TO TOP.
- Do not confuse image positions with robot positions.

Produce a complete goal_state object.

{feedback}
"""

        print(f"[Goal interpretation] Attempt {attempt + 1}")

        result = ask_gemini(None, prompt, GOAL_SCHEMA)
        goal_state = result['goal_state']

        print("[Gemini goal explanation]")
        print(result['explanation'])

        print("[Proposed goal state]")
        print(state_text(goal_state))

        if validate_goal(initial_state, goal_state):
            return goal_state

        feedback = (
            "Your previous goal state was invalid. "
            "It did not preserve the original cubes exactly. "
            "Correct the goal state."
        )

    raise RuntimeError("Unable to construct a valid goal state")


# ============================================================
# PHASE 2B: DETERMINISTIC ACTION SIMULATOR
# ============================================================

def simulate_plan(initial_state, goal_state, action_list):

    state = {
        position: list(initial_state[position])
        for position in POSITIONS
    }

    held_cube = None
    trace = []

    if not isinstance(action_list, list):
        return False, "Plan is not a list"

    if len(action_list) > MAX_PLAN_LENGTH:
        return False, "Plan exceeds maximum action count"

    for step, action in enumerate(action_list, start=1):

        if action not in MANIP_ACTIONS:
            return False, f"Step {step}: invalid action {action}"

        action_type, position = action.split('_', 1)

        if action_type == 'pick':

            if held_cube is not None:
                return False, (
                    f"Step {step}: cannot pick from {position}. "
                    f"Gripper already holds {held_cube}."
                )

            if not state[position]:
                return False, (
                    f"Step {step}: cannot pick from {position}. "
                    "That stack is empty."
                )

            # Only the top cube can be picked.
            held_cube = state[position].pop()

            explanation = f"Picked {held_cube} from {position}"

        elif action_type == 'place':

            if held_cube is None:
                return False, (
                    f"Step {step}: cannot place at {position}. "
                    "Gripper is empty."
                )

            explanation = f"Placed {held_cube} on {position}"

            state[position].append(held_cube)
            held_cube = None

        trace.append(
            f"{step}. {action}: {explanation}; "
            f"state={json.dumps(state)}"
        )

    trace_text = "\n".join(trace)

    if held_cube is not None:
        return False, (
            "Plan ends while holding a cube.\n" + trace_text
        )

    if state != goal_state:
        return False, (
            "FINAL STATE DOES NOT MATCH GOAL.\n"
            f"Actual final state:\n{state_text(state)}\n"
            f"Required goal state:\n{state_text(goal_state)}\n"
            f"Simulation trace:\n{trace_text}"
        )

    return True, trace_text


# ============================================================
# PHASE 2C: GEMINI PLANNING + AUTOMATIC CORRECTION
# ============================================================

def generate_valid_plan(initial_state, goal_state, task_goal):

    feedback = ""

    for attempt in range(MAX_PLAN_ATTEMPTS):

        prompt = f"""
{ACTION_HELP}

TASK GOAL:
{task_goal}

INITIAL STATE:
{state_text(initial_state)}

REQUIRED FINAL STATE:
{state_text(goal_state)}

PHASE 2: ACTION PLANNING

Generate a sequence using ONLY:
{json.dumps(MANIP_ACTIONS)}

You must move the initial state to the required final state.

PLANNING INSTRUCTIONS:

1. Track all three stacks and the held cube.
2. A pick removes the TOP cube only.
3. A place adds a cube to the TOP only.
4. You cannot access a lower cube without first removing
   all cubes above it.
5. Use other stacks as temporary storage when necessary.
6. Never pick while already holding a cube.
7. Never place when the gripper is empty.
8. Never pick from an empty position.
9. Never invent, remove, or duplicate cubes.
10. Avoid unnecessary actions and circular movements.
11. Make sure the final stacks EXACTLY equal the goal.
12. Recheck the complete sequence before returning it.

EXAMPLE OF A COMMON ERROR:

Initial:
left = ["red"]
center = ["green"]
right = ["blue"]

Incorrect sequence:
pick_right, place_left, pick_left, place_right

Why incorrect?
After place_left, the left stack is ["red", "blue"].
pick_left therefore picks BLUE again, NOT red.
The swap has NOT happened.

Never repeat this kind of mistake.

Return:
- reasoning: a short explanation of the plan.
- plan: the exact action sequence.

{feedback}
"""

        print(
            f"[Phase 2] Asking Gemini for plan "
            f"(attempt {attempt + 1}/{MAX_PLAN_ATTEMPTS})..."
        )

        result = ask_gemini(
            None,
            prompt,
            plan_schema(MANIP_ACTIONS)
        )

        plan = result['plan']

        print("[Gemini reasoning]")
        print(result['reasoning'])

        print(f"[Candidate plan] {plan}")

        valid, report = simulate_plan(
            initial_state,
            goal_state,
            plan
        )

        if valid:
            print("[VALIDATION PASSED]")
            print(report)
            return plan

        print("[VALIDATION FAILED]")
        print(report)

        feedback = f"""
YOUR PREVIOUS PLAN WAS INCORRECT:

Previous plan:
{json.dumps(plan)}

Python simulator feedback:
{report}

IMPORTANT:
The simulator checks actual top-cube movements.
You MUST fix the mistake and generate a NEW valid plan.
Do not repeat the failed sequence.
"""

    raise RuntimeError(
        "Gemini failed to produce a valid plan after "
        f"{MAX_PLAN_ATTEMPTS} attempts."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    rclpy.init()
    node = ActionGroupExecution("action_group_execution")

    try:
        environment_description = (
            "There is a mobile robot with a robotic arm, gripper, "
            "and camera. Three colored cubes are distributed "
            "among left, center, and right positions. "
            "Cubes may be stacked."
        )

        # DO NOT CHANGE THIS !!!
        task_goal = 'Task Goal: Move the red cube to the center, the green cube to the right, and the blue cube to the left.'

        # Phase 1: choose observation actions
        look_plan = get_exploration_plan(
            node,
            environment_description,
            task_goal
        )

        # Phase 1: observe real cube arrangement
        initial_state = observe_environment(
            node,
            look_plan,
            environment_description
        )

        # Phase 2A: interpret the natural-language goal
        goal_state = interpret_goal(
            initial_state,
            task_goal
        )

        # Phase 2B/C: generate and validate action plan
        action_plan = generate_valid_plan(
            initial_state,
            goal_state,
            task_goal
        )

        print("\n========== FINAL RESULT ==========")
        print("[Initial state]")
        print(state_text(initial_state))
        print("[Goal state]")
        print(state_text(goal_state))
        print(f"[Validated plan] {action_plan}")

        # DRY RUN ONLY
        # Do not physically execute pick/place actions.
        for action in action_plan:
            print(f"[DRY RUN] Would execute: {action}")

        print("[SUCCESS] Planning completed.")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

