import os
import sys
import time
import numpy as np
import torch
import rclpy

sys.path.insert(0, os.path.abspath("./iql"))

from iql.IQL import IQL
from jetrover_gym.manipulation_env import JetRoverManipulationEnv

MODEL_PATH = "iql/results/models/actor.pth"

MAX_ACTIONS = 25
MAX_LIFT_ACTIONS = 10

# Conservative testing bounds in the environment's
# end-effector coordinate system, in meters.
# Verify these against the real robot before use.
MIN_TEST_Z = 0.035
MAX_TEST_Z = 0.25
MIN_TEST_X = 0.15
MAX_TEST_X = 0.24

POS_SCALE = 0.05

BACKWARD_LIMITS = {
    "standard": 0,
    "closer_a": 1,
    "closer_b": 2
}


def load_policy():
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

    return policy


def read_state(env):
    obs = env._get_observation()
    state = np.asarray(
        obs["state"], dtype=np.float32
    )

    if state.shape != (9,):
        raise RuntimeError("Invalid state dimension")

    if not np.all(np.isfinite(state)):
        raise RuntimeError("Non-finite robot state")

    return state


def validate_action(action, state, env,
                    mode, backward_count,
                    lift_count):

    if action.shape != (5,):
        return "Invalid action dimension"

    if not np.all(np.isfinite(action)):
        return "Action contains NaN or Inf"

    dx, dy, dz, wrist, grip = action

    if abs(dy) > 0.05:
        return "Unexpected Y movement"

    if abs(wrist) > 0.05:
        return "Unexpected wrist movement"

    if abs(dx) > 0.45 or abs(dz) > 0.45:
        return "Unexpectedly large movement"

    if not -0.05 <= grip <= 1.05:
        return "Invalid gripper command"

    if abs(dx) > 0.1 and abs(dz) > 0.1:
        return "Simultaneous X and Z movement"

    closed = state[5] > 0.5

    # The training demonstrations used backward motion
    # before descending, not forward corrections.
    if dx > 0.1:
        return "Unexpected FORWARD movement"

    if dx < -0.1:
        if closed:
            return "Horizontal movement after grasp"

        if backward_count >= BACKWARD_LIMITS[mode]:
            return "Backward movement count exceeded"

    # Avoid opening or descending with a held object.
    if closed and grip <= 0.5:
        return "Policy wants to reopen gripper"

    if closed and dz < -0.1:
        return "Policy wants to descend after grasp"

    if closed and lift_count >= MAX_LIFT_ACTIONS:
        return "Maximum lift actions reached"

    if not closed and dz > 0.1:
        return "Unexpected upward movement before grasp"

    # Validate requested end-effector target.
    # The environment commands from env.target_pos.
    target = np.asarray(
        env.target_pos, dtype=np.float64
    ) + action[:3] * POS_SCALE

    if target[0] < MIN_TEST_X or target[0] > MAX_TEST_X:
        return "X workspace boundary"

    if target[2] < MIN_TEST_Z or target[2] > MAX_TEST_Z:
        return "Z test safety boundary"

    if dz < -0.1 and state[2] <= MIN_TEST_Z:
        return "Already at minimum test height"

    # Avoid closing while clearly above the cube.
    if not closed and grip > 0.5 and state[2] > 0.08:
        return "Gripper closure requested too high"

    return None


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "8":
        raise RuntimeError("ROS_DOMAIN_ID must be 8")

    print("========== LOADING TRAINED MODEL ==========")
    policy = load_policy()
    print("[OK] Actor loaded.")

    print("\nSelect cube configuration:")
    print("  standard  = no backward movement")
    print("  closer_a  = at most 1 backward movement")
    print("  closer_b  = at most 2 backward movements")

    mode = input("Configuration: ").strip().lower()

    if mode not in BACKWARD_LIMITS:
        print("[STOP] Invalid configuration.")
        return

    print("\nWARNING: RESET physically moves the robot.")

    confirmation = input(
        "Type RESET to initialize the robot: "
    ).strip()

    if confirmation != "RESET":
        print("Cancelled.")
        return

    rclpy.init()
    env = None

    backward_count = 0
    lift_count = 0

    try:
        env = JetRoverManipulationEnv(
            debug=True,
            max_episode_steps=MAX_ACTIONS
        )

        obs, info = env.reset()

        print("\nWaiting for valid cube detection...")

        deadline = time.monotonic() + 15.0

        while time.monotonic() < deadline:
            read_state(env)

            if env.cube_pose_is_fresh():
                break

            time.sleep(0.15)

        if not env.cube_pose_is_fresh():
            print("[STOP] No fresh YOLO cube detection.")
            return

        print("[OK] Fresh YOLO cube detected.")
        print("\n========== START TEST ==========")

        for step_number in range(1, MAX_ACTIONS + 1):

            state = read_state(env)
            closed = state[5] > 0.5

            # Before grasping, cube perception must remain fresh.
            # After grasping the cube may be hidden by the gripper.
            if not closed and not env.cube_pose_is_fresh():
                print("[STOP] Cube detection is stale.")
                break

            action = np.asarray(
                policy.select_action(state),
                dtype=np.float32
            ).reshape(-1)

            # Suppress tiny numerical errors on the unused axes.
            if action.shape == (5,):
                if abs(action[1]) < 0.01:
                    action[1] = 0.0

                if abs(action[3]) < 0.01:
                    action[3] = 0.0

            print(
                f"\n========== STEP {step_number} =========="
            )
            print("State:", np.round(state, 4))
            print("Action:", np.round(action, 4))

            if action.shape != (5,):
                print("[STOP] Wrong action shape.")
                break

            print("Current X:", round(float(state[0]), 4))
            print("Current Z:", round(float(state[2]), 4))
            print("Gripper closed:", closed)

            if action[0] < -0.1:
                print("Predicted movement: BACKWARD")
            elif action[2] < -0.1:
                print("Predicted movement: DOWN")
            elif action[2] > 0.1:
                print("Predicted movement: UP")
            elif action[4] > 0.5 and not closed:
                print("Predicted movement: CLOSE GRIPPER")
            else:
                print("Predicted movement: OTHER / NO-OP")

            reason = validate_action(
                action, state, env, mode,
                backward_count, lift_count
            )

            if reason is not None:
                print("[STOP]", reason)
                break

            # Do not repeatedly execute no-op commands.
            motion = np.max(np.abs(action[:4])) > 0.1
            closing = not closed and action[4] > 0.5

            if not motion and not closing:
                print("[STOP] No useful new action.")
                break

            answer = input(
                "Type MOVE to execute this ONE action: "
            ).strip()

            if answer != "MOVE":
                print("[STOP] Operator stopped test.")
                break

            try:
                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )
            except Exception as exc:
                print("[STOP] Controller exception:", repr(exc))
                break

            if not info.get("action_success", False):
                print("[STOP] Controller rejected action.")
                break

            if action[0] < -0.1:
                backward_count += 1

            if closed and action[2] > 0.1:
                lift_count += 1

            new_state = np.asarray(
                obs["state"], dtype=np.float32
            )

            print("New state:", np.round(new_state, 4))
            print("Reward:", reward)

            # Gripper height is not proof the cube was lifted.
            if new_state[5] > 0.5 and new_state[2] >= 0.18:
                print(
                    "[STOP] Reached evaluation-height region."
                )
                print(
                    "Verify visually whether the CUBE "
                    "was actually lifted."
                )
                break

            if terminated or truncated:
                print("[STOP] Environment ended episode.")
                break

        print("\n========== TEST FINISHED ==========")

    except KeyboardInterrupt:
        print("\n[STOP] Interrupted by operator.")

    finally:
        if env is not None:
            env.close()
        elif rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
