import os
import sys
import re
import argparse
import copy
import pickle
import signal
import time
import numpy as np

from jetrover_gym.manipulation_env import JetRoverManipulationEnv


class PickleLogger:
    def __init__(self, filename):
        self.filename = filename
        self.data = []
        self.step = 0

    def __call__(self, observation, action, reward, next_observation, terminated=0, truncated=0, metadata=None):
        step = copy.deepcopy(
            dict(
                observation=observation,
                action=action,
                next_observation=next_observation,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                metadata=metadata,
            )
        )

        self.data.append(step)
        self.step += 1

    def make_new_rollout(self, filename=None):
        if filename is not None:
            self.filename = filename
        self.data = []
        self.step = 0

    def save(self):
        print(f"Saving rollout to: {self.filename}")
        with open(self.filename, "wb") as f:
            pickle.dump(self.data, f)
        print(f"Done saving.")

def print_yellow(x):
    return print("\033[93m {}\033[00m".format(x))

def print_help():
    print_yellow("[Teleop Controls]")
    print_yellow("space: toggle gripper")
    print_yellow("r: reset robot")
    print_yellow("m: to save demonstration")
    print_yellow("h: help")
    print_yellow("q: quit")
    print_yellow("Belows can be typed at one command e.g. 'aso(enter)'")
    print_yellow("w, s : move upward/downward")
    print_yellow("a, d : move forward/backward based on the robot's torso")
    print_yellow("u, i:  rotate the gripper wrist (servo #5) clockwise/counterclockwise")

def get_new_episode_idx(task_demo_path):
    def extract_episode_idx(filename):
        numbers = re.findall(r'\d+', filename)  # Find all numbers
        return int(numbers[-1]) if numbers else 0  # Return the last one, or 0 if no number

    all_files = os.listdir(task_demo_path)
    if len(all_files) > 0:
        sorted_files = sorted(all_files, key=extract_episode_idx)
        last_ep_idx = extract_episode_idx(sorted_files[-1])
        new_ep_idx = int(last_ep_idx) + 1
    else:
        new_ep_idx = 1

    return new_ep_idx

def parse_args():
    # [Team 8] options; with no options the program behaves exactly as before
    p = argparse.ArgumentParser(description="Keyboard teleoperation of the JetRover arm")
    p.add_argument("--start-z", type=float, default=None,
                   help="gripper height (m) at reset, e.g. 0.29 to clear the hole box. Default: original start (~0.22)")
    p.add_argument("--no-yolo-check", action="store_true",
                   help="move the arm even when YOLO sees no cube. For recording camera data only: saving demos (m) is blocked")
    p.add_argument("--task", default="jetrover-pickup-cube",
                   help="demo folder name under teleoperation_dataset/ (e.g. jetrover-insert-cube)")
    return p.parse_args()

def main():
    args = parse_args()

    def signal_handler(sig, frame):
        print("\nCtrl+C detected. Exiting Teleoperation program.")
        sys.exit(0)  # Exit cleanly

    # Register SIGINT (Ctrl+C)
    signal.signal(signal.SIGINT, signal_handler)

    """ Definition for user's hyperparameters and constants """
    _dt = 0.4       # max = 1
    _dr = 1
    KEYBOARD_ACTION_MAP = {
        "d": np.array([-_dt, 0, 0, 0, 0], dtype=np.float32),
        "a": np.array([_dt, 0, 0, 0, 0], dtype=np.float32),
        "s": np.array([0, 0, -_dt, 0, 0], dtype=np.float32),
        "w": np.array([0, 0, _dt, 0, 0], dtype=np.float32),
        "u": np.array([0, 0, 0, _dr, 0], dtype=np.float32),
        "i": np.array([0, 0, 0, -_dr, 0], dtype=np.float32),
    }

    """ Select tasks """
    task_name = args.task
    env = JetRoverManipulationEnv(debug=True, start_z=args.start_z)
    if args.no_yolo_check:
        print_yellow("[INFO] YOLO check is OFF: the arm moves without a cube in view. Saving demos (m) is blocked.")
    is_closed = False
    global_step = 0

    """ Utilities """
    def _execute_action(env, action):
        nonlocal global_step

        # Observation BEFORE executing the action
        obs_before = env._get_observation()

        if not args.no_yolo_check and not env.cube_pose_is_fresh():
            print("[STOP] No fresh YOLO cube detection.")
            return

        # Execute action
        obs_after, reward, terminated, truncated, info = env.step(action)

        if info["action_success"]:
            logger(
                obs_before,
                action,
                reward,
                obs_after,
                terminated,
                truncated,
                None
            )

            global_step += 1
            print(f"Global step: {global_step}")
        else:
            print("[WARNING] Action failed; demonstration should be discarded.")

    def _execute_reset(env):
        nonlocal is_closed, global_step

        obs = env.reset()
        is_closed = False
        action = np.array([0., 0., 0., 0., is_closed], dtype=np.float32)
        print(f"Gripper is now {'closed' if is_closed else 'open'}")
        obs, reward, terminated, truncated, info = env.step(action)
        global_step = 0
        print(f"Global step: {global_step}")

    """ Logger to store rollout data """
    root_demo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),"teleoperation_dataset")
    task_demo_path = os.path.join(root_demo_path, task_name)
    if not os.path.exists(task_demo_path):
        os.makedirs(task_demo_path)

    filename_template = "{task_name}_episode_{ep_idx}.pkl"
    new_ep_idx = get_new_episode_idx(task_demo_path)
    filename = os.path.join(task_demo_path, filename_template.format(task_name=task_name, ep_idx=new_ep_idx))
    logger = PickleLogger(filename=filename)

    """ Start Teleoperation """
    print_help()
    print("Started Teleoperation.")
    print(f"Current log's file: {logger.filename}")

    _execute_reset(env)

    while True:
        # Check for key press
        key = input("Next action (h to help): ")

        if key == "h":
            print_help()
        elif key == "q":
            print("Quitting teleoperation.")
            break
        elif key == "r":
            print("Resetting robot...")
            _execute_reset(env)
            new_ep_idx = get_new_episode_idx(task_demo_path)
            new_filename = os.path.join(task_demo_path, filename_template.format(task_name=task_name, ep_idx=new_ep_idx))
            logger.make_new_rollout(filename=new_filename)
            print(f"Gripper is now {'closed' if is_closed else 'open'}")
            print_help()
            print(f"Current log's file: {logger.filename}")
        elif key == "m" and args.no_yolo_check:
            print("[BLOCKED] Saving demos is disabled with --no-yolo-check (cube data would be invalid).")
        elif key == "m":
            logger.save()
            new_ep_idx = get_new_episode_idx(task_demo_path)
            new_filename = os.path.join(task_demo_path, filename_template.format(task_name=task_name, ep_idx=new_ep_idx))
            logger.make_new_rollout(filename=new_filename)
            print(f"New log's file: {logger.filename}")
        elif key == " ":
            is_closed = not is_closed
            _execute_action(env, np.array([0, 0, 0, 0, is_closed], dtype=np.float32))
            print(f"Gripper is now {'closed' if is_closed else 'open'}")
        else:
            action = np.array([0, 0, 0, 0, 0], dtype=np.float32)
            for char in key:
                if char not in KEYBOARD_ACTION_MAP:
                    print(f"Invalid key: '{char}'")
                    break
                
                action += KEYBOARD_ACTION_MAP[char]
            action[-1] = float(is_closed)
            _execute_action(env, action)

    print("Teleoperation ended.")

if __name__ == "__main__":
    main()
