import os
import sys
import time
import numpy as np
import torch
import rclpy

from geometry_msgs.msg import Pose

sys.path.insert(0, os.path.abspath("./iql"))

from iql.IQL import IQL
from jetrover_gym.manipulation_env import (
    JetRoverManipulationEnv,
    GRIPPER_PULSE_MIN
)

MODEL_PATH = "iql/results/models/actor.pth"
MAX_ACTIONS = 25

if os.environ.get("ROS_DOMAIN_ID") != "8":
    raise RuntimeError("Set ROS_DOMAIN_ID=8 first")

# Load model before initializing any robot hardware
policy = IQL(
    state_dim=9,
    action_dim=5,
    expectile=0.7,
    discount=0.99,
    tau=0.005,
    temperature=3.0
)

weights = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

policy.actor.load_state_dict(weights)
policy.actor.eval()

print("\n[OK] Trained actor loaded")
print("[WARNING] Reset will physically move the arm.")

if input("Type RESET to initialize the robot: ").strip() != "RESET":
    sys.exit("Cancelled before robot initialization")

rclpy.init()
env = None

try:
    env = JetRoverManipulationEnv(debug=True)
    obs, _ = env.reset()

    # Keep the internal state consistent with the reset command
    env._gripper_pulse = GRIPPER_PULSE_MIN

    # Independently monitor fresh YOLO measurements
    last_pose = {"time": None}

    def cube_callback(msg):
        xyz = np.array([
            msg.position.x,
            msg.position.y,
            msg.position.z
        ], dtype=float)

        if np.all(np.isfinite(xyz)) and xyz[2] > 0:
            last_pose["time"] = time.monotonic()

    subscription = env._node.create_subscription(
        Pose,
        "/yolo_detector/cube_pose",
        cube_callback,
        10
    )

    print("\n========== SUPERVISED IQL TEST ==========")

    for step in range(MAX_ACTIONS):

        # Wait for a recent valid YOLO observation
        deadline = time.monotonic() + 3.0

        while time.monotonic() < deadline:
            rclpy.spin_once(env._node, timeout_sec=0.1)
            timestamp = last_pose["time"]

            if timestamp is not None:
                if time.monotonic() - timestamp < 2.0:
                    break

        timestamp = last_pose["time"]

        if timestamp is None or time.monotonic() - timestamp >= 2.0:
            print("[STOP] No fresh YOLO cube detection.")
            break

        obs = env._get_observation()
        state = np.asarray(obs["state"], dtype=np.float32)

        if state.shape != (9,) or not np.all(np.isfinite(state)):
            print("[STOP] Invalid observation.")
            break

        action = np.asarray(
            policy.select_action(state),
            dtype=np.float32
        ).reshape(-1)

        if (
            action.shape != (5,)
            or not np.all(np.isfinite(action))
            or np.any(np.abs(action) > 1.05)
            or abs(float(action[1])) > 0.01
        ):
            print("[STOP] Unexpected action:", action)
            break

        # Y motion is disabled in this environment
        action[1] = 0.0

        print(f"\n========== STEP {step + 1} ==========")
        print("State:", np.round(state, 4))
        print("Predicted action:", np.round(action, 4))

        if action[0] < -0.1:
            print("Movement: BACKWARD")
        elif action[0] > 0.1:
            print("Movement: FORWARD")

        if action[2] < -0.1:
            print("Movement: DOWN")
        elif action[2] > 0.1:
            print("Movement: UP")

        print(
            "Gripper:",
            "CLOSED" if action[4] > 0.5 else "OPEN"
        )

        # Prevent repeated descent at the bottom boundary
        if action[2] < -0.1 and state[2] <= 0.025:
            print("[STOP] Policy requests DOWN near lower height limit.")
            break

        if action[2] > 0.1 and state[2] >= 0.275:
            print("[STOP] Policy requests UP near upper height limit.")
            break

        if action[0] < -0.1 and state[0] <= 0.155:
            print("[STOP] Policy requests BACKWARD near workspace limit.")
            break

        if action[0] > 0.1 and state[0] >= 0.235:
            print("[STOP] Policy requests FORWARD near workspace limit.")
            break

        answer = input(
            "\nType MOVE to execute, or anything else to STOP: "
        ).strip()

        if answer != "MOVE":
            print("[STOP] Operator stopped the test.")
            break

        try:
            obs, reward, terminated, truncated, info = env.step(action)
        except Exception as exc:
            print("[STOP] Robot action failed:", repr(exc))
            break

        if not info.get("action_success", False):
            print("[STOP] Controller rejected the action.")
            break

        print("Reward:", reward)
        print("New state:", np.round(obs["state"], 4))

        if terminated or truncated:
            print("[DONE] Environment ended episode.")
            break

    print("\n========== TEST FINISHED ==========")

finally:
    if env is not None:
        env.close()
    elif rclpy.ok():
        rclpy.shutdown()
