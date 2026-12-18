import os
import sys
import re
import time
import json

from google import genai
from google.genai import types

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

sys.path.append('/home/ubuntu/ros2_ws/src/manipulation_experiment')
from run_action_group import ActionGroupExecution

API_KEY = os.environ['API_KEY']
client = genai.Client(api_key=API_KEY)
MODEL = 'gemini-3.5-flash-lite'

# Action groups (.d6a files in ~/software/arm_pc/ActionGroups)
ACTIONS = [
    'look_left', 'look_center', 'look_right',
    'pick_left', 'pick_center', 'pick_right',
    'place_left', 'place_center', 'place_right',
]
ACTION_HELP = (
    "Available actions (use these names exactly):\n"
    "- look_left, look_center, look_right: point the camera at that position (observation only).\n"
    "- pick_left, pick_center, pick_right: pick up the top cube at that position.\n"
    "- place_left, place_center, place_right: put the held cube on top of that position."
)


def get_image_bytes(node):
    image_bytes = None

    def callback(msg):
        nonlocal image_bytes
        image_bytes = bytes(msg.data)

    sub = node.create_subscription(CompressedImage, '/depth_cam/rgb/image_raw/compressed', callback, 1)
    while image_bytes is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    return image_bytes


def plan_schema(actions):
    # JSON answer: reasoning first (step-by-step thinking), then a plan that may only contain valid action names
    return {
        'type': 'OBJECT',
        'properties': {
            'reasoning': {'type': 'STRING'},
            'plan': {'type': 'ARRAY', 'items': {'type': 'STRING', 'enum': actions}},
        },
        'required': ['reasoning', 'plan'],
        'property_ordering': ['reasoning', 'plan'],
    }


def get_action_from_gemini(image_bytes, prompt, schema=None):
    contents = [prompt]
    if image_bytes is not None:
        contents = [types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg'), prompt]

    config = None
    if schema is not None:
        config = types.GenerateContentConfig(response_mime_type='application/json', response_schema=schema)

    for attempt in range(3):
        try:
            response = client.models.generate_content(model=MODEL, contents=contents, config=config)
            return response.text or ''
        except Exception as e:
            print(f"[Gemini error] {e}\n -> retry {attempt + 1}/3 in 20 s")
            time.sleep(20)
    raise RuntimeError("Gemini call failed 3 times")


def parse_action_list(text, actions):
    # 1) JSON answer: {"reasoning": "...", "plan": [...]}
    try:
        data = json.loads(text[text.find('{'): text.rfind('}') + 1])
        return [a for a in data.get('plan', []) if a in actions]
    except (ValueError, AttributeError):
        pass
    # 2) Fallback: valid action names in the order they appear after [Output] (or in the whole text)
    if '[Output]' in text:
        text = text.split('[Output]')[-1]
    pattern = r'\b(' + '|'.join(re.escape(a) for a in sorted(actions, key=len, reverse=True)) + r')\b'
    return re.findall(pattern, text)


def main():
    rclpy.init()
    node = ActionGroupExecution("action_group_execution")

    actions = ACTIONS

    # Only camera observation actions for Phase 1
    look_actions = [
        'look_left',
        'look_center',
        'look_right'
    ]

    action_text = ACTION_HELP

    # Phase 1 allows only look actions
    look_schema = plan_schema(look_actions)

    # Phase 2 allows all nine actions
    schema = plan_schema(actions)

    # Phase 1: scan the environment
    environment_description = (
        "Environment Description: There is a mobile robot equipped with a robotic arm and a gripper. "
        "Three colored cubes are positioned to the left, center, and right of the robot.\n"
        "There are only three positions: left, center and right. The center position is directly in front of the robot. "
        "Cubes can be stacked: one position can hold several cubes, and a pick takes the top cube of that position."
    )

    # DO NOT CHANGE THIS !!!!
    task_goal = "Task Goal: Switch the blue and red cubes."
    output_prompt = (
        action_text + "\n"
        "[Phase 1: Exploration]\n"
        "The image is the robot's current camera view. Before solving the task, the robot must find out "
        "which cube (color) is at the left, center and right positions.\n"
        "Choose ONLY look actions (look_left, look_center, look_right); "
        "do NOT pick or place anything in this phase.\n"
        "You MUST return exactly three observation actions: "
        "look_left, look_center, and look_right, each exactly once. "
        "Even if multiple cubes are visible in the current image, "
        "you MUST explicitly observe every robot-relative position "
        "using its corresponding look action. "
        "Do not skip any position and do not repeat an action.\n"
        'Answer in JSON: {"reasoning": "<short reasoning>", "plan": ["<action>", ...]}'
    )
    prompt = environment_description + '\n' + task_goal + '\n' + output_prompt

    print("[Get Action] Asking Gemini...")

    response = get_action_from_gemini(
        get_image_bytes(node),
        prompt,
        look_schema
    )

    print(response)

    action_list = parse_action_list(response, look_actions)

    # Ensure all three positions are observed
    # Keep Gemini's selected actions and add any missing observations

    action_list = list(dict.fromkeys(action_list))

    missing_actions = [
        action for action in look_actions
        if action not in action_list
    ]

    if missing_actions:
        print(f"[Phase 1] Adding missing observations: {missing_actions}")
        action_list.extend(missing_actions)

    print(f"[Phase 1 plan] {action_list}")

    print(f"[Phase 1 plan] {action_list}")

    analysis_response = "Environment analysis:"

    for action_name in action_list:
        node.execute_action_group(action_name)
        node.get_logger().info(f"Action group '{action_name}' execution finished.")
        time.sleep(1.0)
        # print(f"[Debug] Execute action group: {action_name}")

        output_prompt = (
            f"[Phase 1: Observation after action '{action_name}']\n"
            "The image is the camera view right after this action. The camera now points at the position "
            "in the action name (for example, after look_left the cube in the middle of the image is the LEFT cube).\n"
            "Report the color of the cube at that position, and any other cube you can see with its position "
            "(left, center or right of the robot). If no cube is visible, say 'no cube'.\n"
            "Report ONLY the robot-relative position named in the executed look action. "
            "For example, after look_right, if the cube in the center of the image is blue, "
            "answer 'right: blue cube', NOT 'center: blue cube'. "
            "After look_left report 'left: <color> cube'; "
            "after look_center report 'center: <color> cube'. "
            "Do not report other positions. Answer in one short line."
        )
        prompt = environment_description + '\n' + task_goal + '\n' + output_prompt

        print("[Environment Analysis] Asking Gemini...")
        response = get_action_from_gemini(get_image_bytes(node), prompt)
        print(response)
        analysis_response += f"\n- After '{action_name}': {response.strip()}"

    print(analysis_response)

    # Phase 2: execute the actions
    output_prompt = (
        action_text + "\n"
        "[Phase 2: Execution]\n"
        "Using the Environment analysis above (which cube color is at which position), plan the complete "
        "sequence of actions that achieves the Task Goal.\n"
        "Rules:\n"
        "1. Use only the available action names, written exactly.\n"
        "2. The gripper holds one cube at a time: after each pick, place that cube before the next pick.\n"
        "3. A pick takes the TOP cube of a position and a place puts the cube on TOP of a position, so plan the "
        "order carefully when stacking. If a cube is in the way, put it temporarily on another position "
        "(on top of another cube) and move it again later.\n"
        "4. Do not move a cube that is already where the Task Goal needs it.\n"
        "5. Look actions are not needed in this phase.\n"
        "Think step by step in 'reasoning': (a) current state: for each position, its cubes from bottom to top, "
        "(b) goal state, (c) the state after every action. Then write the plan.\n"
        'Answer in JSON: {"reasoning": "...", "plan": ["<action>", ...]}'
    )
    prompt = environment_description + '\n' + task_goal + '\n' + analysis_response + '\n' + output_prompt

    print("[Execute Actions] Asking Gemini...")
    response = get_action_from_gemini(None, prompt, schema)
    print(response)

    action_list = parse_action_list(response, actions)
    print(f"[Phase 2 plan] {action_list}")

    # Check that Gemini returned a nonempty plan
    if not action_list:
        raise RuntimeError("Gemini returned an empty Phase 2 plan")

    # Verify the pick/place sequence
    holding_cube = False

    for action_name in action_list:
        if action_name.startswith("pick_"):
            if holding_cube:
                raise RuntimeError("Cannot pick another cube while holding one")
            holding_cube = True

        elif action_name.startswith("place_"):
            if not holding_cube:
                raise RuntimeError("Cannot place a cube without picking one")
            holding_cube = False

        else:
            raise RuntimeError(f"Unexpected Phase 2 action: {action_name}")

    if holding_cube:
        raise RuntimeError("Plan ends while still holding a cube")

    # DRY RUN: display actions without moving cubes
    for action_name in action_list:
        print(f"[DRY RUN] Would execute: {action_name}")
        # print(f"[Debug] Execute action group: {action_name}")

    node.destroy_node()
    rclpy.shutdown()


if __name__=='__main__':
    main()
