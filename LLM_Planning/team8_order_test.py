#!/usr/bin/env python3
"""EE405 Team 8 — Gemini cube observation and robot planning.

Default: real camera look motions, Gemini planning, Python validation, DRY RUN.
--execute: supervised physical pick/place with confirmation at every action.
--allow-stacking: only after exact stack-height motions are verified safe.
After confirmed physical completion, return the arm to look_center (with confirmation).

Requires ROS 2 controllers and depth camera running in the same ROS_DOMAIN_ID.
The supplied .d6a action groups and robot controllers are never modified.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter, deque
from itertools import permutations, product
from pathlib import Path

import rclpy
from google import genai
from google.genai import types
from sensor_msgs.msg import CompressedImage

sys.path.append('/home/ubuntu/ros2_ws/src/manipulation_experiment')
from run_action_group import ActionGroupExecution

MODEL = 'gemini-3.5-flash-lite'
ACTION_DIR = Path('/home/ubuntu/software/arm_pc/ActionGroups')
POSITIONS = ('left', 'center', 'right')
COLORS = ('red', 'green', 'blue')
LOOKS = tuple(f'look_{p}' for p in POSITIONS)
MOVES = tuple(f'{v}_{p}' for v in ('pick', 'place') for p in POSITIONS)

# DO NOT CHANGE THIS: instructor-provided task goal.
task_goal = "Task Goal: Place the red cube on top of the blue cube at the left position, and leave the green cube at the center."
DEFAULT_GOAL = "Task Goal: Pick up and place all the cubes in front of the robot."

RULES = """Robot positions are LEFT, CENTER, RIGHT (relative to the robot).
CENTER is directly IN FRONT of the robot. The camera's image-center is
NOT necessarily robot-center when looking left or right.
Each location has a stack of zero or more cubes; list colors BOTTOM to TOP.
A pick removes the TOP cube; a place adds a held cube to the TOP.
The gripper can hold only one cube. You must place it before picking again.
There are exactly three cubes, one red, one green and one blue.
"""


def plan_schema(allowed):
    return {
        'type': 'OBJECT',
        'properties': {
            'reasoning': {'type': 'STRING'},
            'plan': {'type': 'ARRAY', 'items': {'type': 'STRING', 'enum': list(allowed)}},
        },
        'required': ['reasoning', 'plan'],
        'property_ordering': ['reasoning', 'plan'],
    }


OBS_SCHEMA = {
    'type': 'OBJECT',
    'properties': {
        'stack': {'type': 'ARRAY', 'items': {'type': 'STRING', 'enum': list(COLORS)}},
        'uncertain': {'type': 'BOOLEAN'},
    },
    'required': ['stack', 'uncertain'],
    'property_ordering': ['stack', 'uncertain'],
}
GOAL_SCHEMA = {
    'type': 'OBJECT',
    'properties': {
        'explanation': {'type': 'STRING'},
        'order_required': {'type': 'BOOLEAN'},
        'goal_state': {
            'type': 'OBJECT',
            'properties': {
                p: {'type': 'ARRAY', 'items': {'type': 'STRING', 'enum': list(COLORS)}}
                for p in POSITIONS
            },
            'required': list(POSITIONS),
        },
    },
    'required': ['explanation', 'order_required', 'goal_state'],
}


def pretty(data):
    return json.dumps(data, indent=2)


def ask_gemini(client, prompt, schema, image=None):
    contents = [prompt] if image is None else [
        types.Part.from_bytes(data=image, mime_type='image/jpeg'), prompt
    ]
    config = types.GenerateContentConfig(
        response_mime_type='application/json', response_schema=schema
    )
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL, contents=contents, config=config
            )
            return json.loads(response.text)
        except Exception as exc:
            if attempt == 2 or '429' in str(exc):
                raise
            print(f'[Gemini] Temporary error: {exc}; retrying...', flush=True)
            time.sleep(10)


def camera_image(node, timeout=15):
    received = []
    sub = node.create_subscription(
        CompressedImage, '/depth_cam/rgb/image_raw/compressed',
        lambda msg: received.append(bytes(msg.data)), 1
    )
    try:
        end = time.monotonic() + timeout
        while not received:
            if time.monotonic() >= end:
                raise TimeoutError('No depth-camera images; start depth_camera.launch.py')
            rclpy.spin_once(node, timeout_sec=0.1)
        return received[-1]
    finally:
        node.destroy_subscription(sub)


def check_servo(node, timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if node.joints_pub.get_subscription_count() > 0:
            return
        rclpy.spin_once(node, timeout_sec=0.2)
    raise RuntimeError('No /servo_controller subscriber in the current ROS domain.')


def action(node, name):
    if name not in LOOKS + MOVES:
        raise ValueError(f'Unknown action: {name}')
    if not (ACTION_DIR / f'{name}.d6a').is_file():
        raise FileNotFoundError(f'Missing action group: {name}.d6a')
    check_servo(node)
    print('[ROBOT]', name, flush=True)
    node.execute_action_group(name)
    # The controller returning does NOT confirm the physical result.


def valid_state(state):
    return (
        isinstance(state, dict) and set(state) == set(POSITIONS)
        and all(isinstance(state[p], list) for p in POSITIONS)
        and Counter(c for p in POSITIONS for c in state[p]) == Counter(COLORS)
    )


def observe(node, client):
    response = ask_gemini(
        client,
        RULES + '\nObserve every robot-relative position exactly once. '
        'Return only look_left, look_center and look_right, in any order. '
        'No pick or place actions.',
        plan_schema(LOOKS), camera_image(node)
    )
    proposal = response.get('plan', [])
    if not isinstance(proposal, list) or any(x not in LOOKS for x in proposal):
        raise RuntimeError('Invalid Gemini exploration plan')
    scans = list(dict.fromkeys(proposal))
    scans.extend(x for x in LOOKS if x not in scans)
    print('[Exploration]', scans)

    for attempt in range(2):
        state = {}
        uncertain = False
        for look in scans:
            action(node, look)
            time.sleep(1)
            pos = look.split('_')[1]
            prompt = (
                RULES + f'\nThe robot JUST executed {look}; camera now points at the '
                f'ROBOT-{pos.upper()} location. Report ONLY this location. '
                'The cube near the middle of the current image belongs to the '
                f'ROBOT-{pos.upper()} location, not necessarily robot-center. '
                'Return its visible stack, bottom to top; [] if empty. '
                'Set uncertain=true if the color or any cube is unclear. NEVER guess.'
            )
            result = ask_gemini(client, prompt, OBS_SCHEMA, camera_image(node))
            state[pos] = result['stack']
            uncertain |= result['uncertain']
            print(f'[Observation] {pos}: {result}')
        if not uncertain and valid_state(state):
            print('[Detected environment]', pretty(state))
            return state
        print(f'[WARNING] Uncertain or inconsistent scan {attempt + 1}/2.')
    raise RuntimeError('Cannot reliably locate all three cubes; no pick/place executed.')


def interpret_goal(client, initial):
    prompt = f'''{RULES}
INITIAL STATE: {pretty(initial)}
INSTRUCTOR TASK: {task_goal}

Interpret the goal, NOT the movement sequence. Specify where every cube must end.
CRITICAL RULES:
- Follow the task exactly. Do NOT invent extra requirements.
- If the task EXPLICITLY specifies a bottom-to-top stacking order, set
  order_required=true and preserve that EXACT order.
- If the task does NOT specify stacking order, set order_required=false.
  ANY order satisfying its positional requirements is acceptable.
- When order is unspecified, prefer to KEEP cubes already at the correct
  destination, and minimize the number of pick/place actions.
- 'In front of the robot' means the CENTER position.
- Stacks are arrays ordered BOTTOM to TOP. Every cube appears exactly once.
- Provide an example goal_state and whether its stack order is mandatory.
'''
    result = ask_gemini(client, prompt, GOAL_SCHEMA)
    goal = result['goal_state']
    if not valid_state(goal):
        raise RuntimeError(f'Invalid interpreted goal: {goal}')

    # The unchanged instructor goal contains NO stacking color order.
    # Treat model-proposed color order as optional, not a new requirement.
    if task_goal == DEFAULT_GOAL:
        if goal['left'] or goal['right'] or len(goal['center']) != 3:
            raise RuntimeError('Gemini misunderstood "all cubes in front"; refusing to move.')
        fixed_order = False
    else:
        fixed_order = result['order_required']

    print('[Goal interpretation]', result['explanation'])
    print('[Fixed stack order required]', fixed_order)
    return goal, fixed_order


def state_key(state):
    return tuple(tuple(state[p]) for p in POSITIONS)


def key_state(key):
    return {p: list(key[i]) for i, p in enumerate(POSITIONS)}


def acceptable_goals(goal, fixed_order):
    if fixed_order:
        return {state_key(goal)}
    # Same destination for every cube, but any stack order is allowed.
    options = [set(permutations(goal[p])) for p in POSITIONS]
    return set(product(*options))


def shortest_plan(initial, acceptable):
    """BFS over complete pick/place transfers; always returns a shortest plan."""
    start = state_key(initial)
    queue = deque([start])
    paths = {start: []}
    while queue:
        state = queue.popleft()
        if state in acceptable:
            return key_state(state), paths[state]
        for src_i, src in enumerate(POSITIONS):
            if not state[src_i]:
                continue
            for dst_i, dst in enumerate(POSITIONS):
                if src_i == dst_i:
                    continue
                nxt = [list(stack) for stack in state]
                nxt[dst_i].append(nxt[src_i].pop())
                nxt = tuple(tuple(stack) for stack in nxt)
                if nxt not in paths:
                    paths[nxt] = paths[state] + [f'pick_{src}', f'place_{dst}']
                    queue.append(nxt)
    raise RuntimeError('No possible rearrangement reaches the goal.')


def simulate(initial, plan):
    """Return the final state and a per-action trace; reject illegal actions."""
    if not isinstance(plan, list) or len(plan) > 30:
        raise ValueError('Plan must contain at most 30 actions.')
    state = {p: list(initial[p]) for p in POSITIONS}
    held = None
    trace = []
    for i, name in enumerate(plan, 1):
        if name not in MOVES:
            raise ValueError(f'Step {i}: unknown action {name}')
        verb, pos = name.split('_')
        before = len(state[pos])
        if verb == 'pick':
            if held is not None or not state[pos]:
                raise ValueError(f'Step {i}: invalid pick from {pos}')
            held = state[pos].pop()
        else:
            if held is None:
                raise ValueError(f'Step {i}: gripper empty')
            state[pos].append(held)
            held = None
        trace.append((name, before, {p: list(state[p]) for p in POSITIONS}))
    if held is not None:
        raise ValueError('Plan leaves a cube held in the gripper.')
    return state, trace


def get_plan(client, initial, goal, shortest):
    feedback = ''
    for attempt in range(1, 4):
        prompt = f'''{RULES}
INSTRUCTOR GOAL: {task_goal}
INITIAL STATE: {pretty(initial)}
REQUIRED FINAL STATE: {pretty(goal)}

Return a sequence of pick/place actions that reaches EXACTLY that state.
Use only {', '.join(MOVES)}.
The TOP item is the LAST item of every stack. Never pick a buried cube.
The gripper must be empty at the end. Prefer the FEWEST possible actions.
After each action, update the state before choosing the next action.
{feedback}'''
        result = ask_gemini(client, prompt, plan_schema(MOVES))
        plan = result['plan']
        try:
            end, _ = simulate(initial, plan)
            if end != goal:
                raise ValueError(f'Wrong final arrangement: {pretty(end)}')
            print(f'[Gemini plan, attempt {attempt}]', plan)
            if len(plan) == len(shortest):
                return plan
            print('[Optimization] Gemini plan is valid but longer than necessary.')
            break
        except ValueError as exc:
            print(f'[Plan rejected, attempt {attempt}] {exc}')
            feedback = f'PREVIOUS PLAN FAILED: {exc}. Recalculate each stack carefully.'
    print('[Planner fallback] Using shortest verified symbolic plan.')
    return shortest


def confirmation(message, required='YES'):
    print('\n' + message, flush=True)
    try:
        answer = input(f'Type {required} to continue (anything else stops): ').strip()
    except EOFError:
        raise RuntimeError('Interactive terminal required; stopped.') from None
    if answer != required:
        raise RuntimeError('Stopped by operator before the next command.')


def execute(node, plan, initial, trace, allow_stacking):
    # A pick from a pile or place on an existing pile requires height-specific
    # motion that prerecorded action groups might not support.
    stacks = [
        (i, name, height)
        for i, (name, height, _) in enumerate(trace, 1)
        if (name.startswith('pick_') and height > 1)
        or (name.startswith('place_') and height > 0)
    ]
    print('\n=== PHYSICAL PLAN PREVIEW ===')
    for i, (name, height, predicted) in enumerate(trace, 1):
        suffix = ' [STACK HEIGHT CHECK]' if any(x[0] == i for x in stacks) else ''
        print(f'{i}. {name}{suffix} -> {json.dumps(predicted)}')
    if stacks and not allow_stacking:
        raise RuntimeError('Stacking actions detected. No movement issued. '
                           'Verify actual stack-height trajectories before --allow-stacking.')
    check_servo(node)
    confirmation('Check actual cube positions, robot path, and all action heights. '
                 'An operator must have access to the PHYSICAL power cutoff. '
                 'Ctrl+C is NOT a guaranteed immediate stop.')
    for i, (name, height, predicted) in enumerate(trace, 1):
        stack_move = any(x[0] == i for x in stacks)
        message = (f'Step {i}/{len(plan)}: {name}; existing cubes at this position: '
                   f'{height}. Confirm safe robot pose and unobstructed trajectory.')
        if stack_move:
            confirmation(message + ' Confirm THIS EXACT stack-height motion was '
                         'separately verified collision-free.', required='STACK')
        else:
            confirmation(message)
        action(node, name)
        confirmation(f'Did {name} physically succeed? Check grasp/release and '
                     'actual cube positions. Do not approve a failed action.')
    # Only return to the forward-facing pose after the operator has confirmed
    # every actual pick/place action. A failure, cancellation, or dry run must
    # never trigger additional arm motion.
    confirmation(
        'All pick/place actions were confirmed successful. The robot will now '
        'run look_center to face forward. Check that the gripper is empty and '
        'the entire return path clears the final cubes/stack.'
    )
    action(node, 'look_center')
    print('[DONE] All movements confirmed; look_center command completed. '
          'Visually verify the final arm pose.')


def main():
    parser = argparse.ArgumentParser(description='EE405 Team 8 Gemini robot planner')
    parser.add_argument('--execute', action='store_true',
                        help='Supervised physical pick/place (asks before each move)')
    parser.add_argument('--allow-stacking', action='store_true',
                        help='Only after verifying fixed trajectories at required heights')
    args = parser.parse_args()
    if args.allow_stacking and not args.execute:
        parser.error('--allow-stacking requires --execute')
    if not os.environ.get('API_KEY'):
        raise RuntimeError('API_KEY environment variable is missing.')
    client = genai.Client(api_key=os.environ['API_KEY'])

    rclpy.init()
    node = ActionGroupExecution('action_group_execution')
    try:
        initial = observe(node, client)
        proposed_goal, fixed_order = interpret_goal(client, initial)
        goal, optimal = shortest_plan(initial, acceptable_goals(proposed_goal, fixed_order))
        print('[Optimized goal]', pretty(goal))
        print('[Minimum action count]', len(optimal))
        plan = get_plan(client, initial, goal, optimal)
        end, trace = simulate(initial, plan)
        if end != goal:
            raise RuntimeError('Final plan failed verification; no physical execution.')
        print('\n[VALIDATED PLAN]', plan)
        if args.execute:
            execute(node, plan, initial, trace, args.allow_stacking)
        else:
            for name in plan:
                print('[DRY RUN]', name)
            print('[SUCCESS] Valid plan; physical pick/place NOT executed.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
