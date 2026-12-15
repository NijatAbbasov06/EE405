import sys
from time import sleep
from math import pi

import cv2
from gymnasium import Env, spaces
import numpy as np
import rclpy
from rclpy import ok as ros_ok
from rclpy import spin_once
from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation

from jetrover_gym.manipulation_node import ManipulationNode
from jetrover_gym.utils import T_to_xyz_rpy, xyz_rpy_to_T

from manipulation.utils.kinematics_utils import pulse2angle, angle2pulse
from manipulation.kinematics import forward_kinematics, inverse_kinematics

from time import monotonic

GRIPPER_PULSE_MIN = 120
GRIPPER_PULSE_MAX = 550
GRIPPER_THRESOLD = 0.5
WRIST_MAX = pi / 4
EE_POS_LOWER = np.array([0.15, -0.001, 0.02], dtype=np.float32)
EE_POS_UPPER = np.array([0.24, 0.001, 0.29], dtype=np.float32)

INIT_JOINT_PULSES = {
    'init': np.array([500, 765, 15, 220, 500], dtype=np.int64),
    'look center': np.array([500, 360, 355, 90, 500], dtype=np.int64)
}
INIT_JOINT_PULSE = INIT_JOINT_PULSES['look center']

class JetRoverManipulationEnv(Env):
    """Hiwonder JetRover manipulation environment backed by ROS 2 and IK."""

    def __init__(self,
                 name='jetrover_manipulation',
                 max_episode_steps=100,
                 debug=False,
                 ik_error_threshold=0.01,
                 delta_pulse_max=60,
                 pos_scale=0.05,
                 rot_scale=0.5,
                 control_duration=1.0,
                 sleep_duration=0.5,
                 start_z=None
                 ):
        """Initialize the environment.

        Args:
            name: name of the node to be used.
            max_episode_steps: max step after which the environment will be terminated.
            debug: if true, verbose output will be printed.
            ik_error_threshold: threshold to determine if IK solver succeeded.
            delta_pulse_max: max delta pulse to be applied in each step.
            pos_scale: scaling factor for delta position.
            rot_scale: scaling factor for delta rotation.
            start_z: [Team 8] gripper height (m, above the arm base) at reset.
                None = original 'look center' start (gripper at about 0.22 m).
                e.g. 0.29 = 6.7 cm higher, clears the hole box. The height cap
                is raised to start_z + 0.04 so 'w' still has room to go up.
        """
        self._max_episode_steps = max_episode_steps
        self._debug = debug
        self._ik_error_threshold = ik_error_threshold
        self._delta_pulse_max = delta_pulse_max
        self._pos_scale = pos_scale
        self._rot_scale = rot_scale
        self._control_duration = control_duration
        self._sleep_duration = sleep_duration

        # [Team 8] optional higher start + matching height cap
        self._start_z = start_z
        self._ee_pos_upper = EE_POS_UPPER.copy()
        if start_z is not None:
            self._ee_pos_upper[2] = max(EE_POS_UPPER[2], start_z + 0.04)

        self._node = ManipulationNode(name)
        self._gripper_pulse = GRIPPER_PULSE_MIN

        self.observation_space = spaces.Dict()
        # Set your observation space
        self.observation_space['state'] = spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)
        self.global_step = 0

        # EE delta_pos (xyz), delta_wrist, and gripper_state (open/close)
        self.action_space = spaces.Box(
            low=np.array([-1, 0, -1, -1, 0], np.float32),
            high=np.array([1, 0, 1, 1, 1], np.float32),
            shape=(5,),
            dtype=np.float32
        ) 
        
       	# Variables to store the latest cube pose
        self._cube_pos = np.zeros(3, dtype=np.float32)
        self._cube_rpy = np.zeros(3, dtype=np.float32)

        # Subscriber for Cube Pose
        self._node.create_subscription(
            Pose, 
            '/yolo_detector/cube_pose', 
            self._cube_pose_callback, 
            10
        )
        self._last_cube_pose_time = None
        
    def _cube_pose_callback(self, msg):
        """Callback to update cube pose asynchronously."""
        # if self._cube_pos.any() and self._cube_rpy.any():
        #     return

        self._cube_pos = np.array([msg.position.x, msg.position.y, msg.position.z])
        quat = [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w]
        self._cube_rpy = Rotation.from_quat(quat).as_euler('xyz')
        self._last_cube_pose_time = monotonic()

    def _get_observation(self):
        """Get observation of the state

        Returns:
            obs: EE position (xyz), pitch, wrist, and gripper_state (open/close)
        """
        # Process incoming ROS 2 messages (Cube Pose)
        for _ in range(10):
            spin_once(self._node, timeout_sec=0.0)
        obs = {}

        obs_state = []

        joint_pulses = self._node.get_joint_positions_pulse()
        joint_angles = pulse2angle(joint_pulses)
        transform_matrix = forward_kinematics(joint_angles, 'tcp')
        pos, rpy = T_to_xyz_rpy(transform_matrix)

        gripper_state = (self._gripper_pulse - GRIPPER_PULSE_MIN) / (GRIPPER_PULSE_MAX - GRIPPER_PULSE_MIN)

        # Design your state space
        # Your code here
        obs_state.extend(pos)              # gripper x, y, z
        obs_state.append(rpy[1])           # pitch
        obs_state.append(joint_angles[4])  # wrist angle
        obs_state.append(gripper_state)    # 0 open, 1 closed
        obs_state.extend(self._cube_pos)   # cube x, y, z

        obs['state'] = np.asarray(obs_state, dtype=np.float32)

        return obs

    def _bounded_ee_pos(self, pos: np.ndarray) -> np.ndarray:
        """Limit the position of the end-effector to be within the workspace.

        Args:
            pos: end-effector position

        Returns:
            pos: end-effector position
        """
        return np.clip(pos, EE_POS_LOWER, self._ee_pos_upper)

    def _control(self, action: np.ndarray) -> bool:
        """Apply a delta action by solving IK and sending commands.

        Args:
            action: EE delta_position (xyz), delta_wrist, and gripper_state (open/close)

        Returns:
            result: True if success to apply the action
        """
        # Get xyz and rpy using forward kinematics 
        joint_pulses = self._node.get_joint_positions_pulse()
        joint_angles = pulse2angle(joint_pulses)
        joint_angles = joint_angles.astype(np.float32)
        transform_matrix = forward_kinematics(joint_angles, 'tcp')
        pos, rpy = T_to_xyz_rpy(transform_matrix)

        # Calculate delta xyz and rpy
        delta_pos = action[:3] * self._pos_scale
        delta_joint5 = action[3] * self._rot_scale
        gripper_action = action[4]

        # Get values using inverse kinematics
        target_pos = self.target_pos + delta_pos
        target_pos = self._bounded_ee_pos(target_pos)
        target_rpy = self.target_rpy
        
        target_transform_matrix = xyz_rpy_to_T(target_pos, target_rpy)
        res = inverse_kinematics(joint_angles, target_transform_matrix, rot_weight=0.0)
        if res is None:
            print("[Control failed] IK returned None")
            return False
        ik_error = res["pos_error"]

        if ik_error > self._ik_error_threshold:
            print(f"[Control failed] No IK solution!: error = {res['pos_error']}")
            return False

        sol = res["sol"].astype(np.float32)
        sol[4] = joint_angles[4] + delta_joint5
        sol[4] = np.clip(sol[4], -WRIST_MAX, WRIST_MAX)

        target_joint_pulses = angle2pulse(sol)
        target_joint_pulses = target_joint_pulses.astype(np.int64)

        if np.any(target_joint_pulses < 0):
            print("[Control failed] Target has negative pulses!")
            return False

        delta_joint_pulses = np.abs(target_joint_pulses - joint_pulses)
        if np.any(delta_joint_pulses[:-1] >= self._delta_pulse_max):
            print(f"[Control failed] Too different pulses! _delta_pulse_max = {self._delta_pulse_max}")
            print(f"[Control failed] delta_joint_pulses: {delta_joint_pulses}")
            return False

        self.target_pos = target_pos
        self.target_rpy = target_rpy

        # Change servos
        self._node.set_joint_positions_pulse(target_joint_pulses, self._control_duration)

        # Gripper
        # gripper_action: 0 = open, 1 = close
        # Interpolate the gripper pulse
        # target_gripper_pulse = int(GRIPPER_PULSE_MIN + gripper_action * (GRIPPER_PULSE_MAX - GRIPPER_PULSE_MIN))
        # Descretize the gripper pulse
        target_gripper_pulse = GRIPPER_PULSE_MAX if gripper_action > GRIPPER_THRESOLD else GRIPPER_PULSE_MIN
        self._node._set_position_pulse([(10, target_gripper_pulse)], self._control_duration)
        self._gripper_pulse = target_gripper_pulse

        sleep(self._control_duration + self._sleep_duration)

        if self._debug:
            print("==================")
            print(f"[Debug] Previous pulses: {joint_pulses}")
            print(f"[Debug] Target pulses: {target_joint_pulses}")
            print(f"[Debug] Target xyz, rpy: {self.target_pos}, {self.target_rpy}")
            print(f"[Debug] action: {action}")
        return True
    
    def reset(self, seed=None, options=None):
        """Reset the robot to initial position."""
        super().reset(seed=seed)

        if self._debug:
            print("[Debug] Reset")
        target_joint_pulses = INIT_JOINT_PULSE
        if self._start_z is not None:
            target_joint_pulses = self._high_start_pulses()
        self._node.set_joint_positions_pulse(target_joint_pulses, self._control_duration)
        self._node._set_position_pulse([(10, GRIPPER_PULSE_MIN)], self._control_duration)
        self._gripper_pulse = GRIPPER_PULSE_MIN
        sleep(self._control_duration)
        
        joint_pulses = self._node.get_joint_positions_pulse()
        transform_matrix = forward_kinematics(pulse2angle(joint_pulses), 'tcp')
        pos, rpy = T_to_xyz_rpy(transform_matrix)
        self.target_pos = pos
        self.target_rpy = rpy
    

       	# Variables to store the latest cube pose
        self._cube_pos = np.zeros(3, dtype=np.float32)
        self._cube_rpy = np.zeros(3, dtype=np.float32)
        self._last_cube_pose_time = None
        self._grasp_z = None
        self.global_step = 0
        obs = self._get_observation()
        info = dict()
        return obs, info

    def _high_start_pulses(self):
        """[Team 8] Servo pulses for a start like 'look center' but with the gripper at start_z.

        Computed with the same IK as _control (position only, rot_weight=0), straight from
        the 'look center' angles, so the arm goes directly to the high pose and never
        passes through the low one. Falls back to 'look center' if IK fails.
        """
        q0 = pulse2angle(INIT_JOINT_PULSE).astype(np.float32)
        pos, rpy = T_to_xyz_rpy(forward_kinematics(q0, 'tcp'))
        target = np.array(pos, dtype=np.float32)
        target[2] = self._start_z
        target = self._bounded_ee_pos(target)
        res = inverse_kinematics(q0, xyz_rpy_to_T(target, np.array(rpy)), rot_weight=0.0)
        if res is None or res["pos_error"] > self._ik_error_threshold:
            print(f"[WARNING] No IK solution for start_z={self._start_z}; using 'look center' instead.")
            return INIT_JOINT_PULSE
        sol = res["sol"].astype(np.float32)
        sol[4] = q0[4]  # keep the wrist as in 'look center'
        pulses = angle2pulse(sol).astype(np.int64)
        if np.any(pulses < 0) or np.any(pulses > 1000):
            print(f"[WARNING] start_z={self._start_z} gives out-of-range pulses {pulses}; using 'look center' instead.")
            return INIT_JOINT_PULSE
        if self._debug:
            print(f"[Debug] High start: gripper target {np.round(target, 3)}, pulses {pulses}")
        return pulses

    def step(self, action: np.ndarray):
        """Advance the environment by one step.

        Args:
            action: EE delta_position (xyz), delta_wrist, and gripper_state (open/close)
        """
        action_success = self._control(action)
        self.global_step += 1

        obs = self._get_observation()

        # Design your reward
        reward = 0.0
        ee_z = obs['state'][2]
        gripper_closed = obs['state'][5] > 0.5

        if gripper_closed and self._grasp_z is None:
            self._grasp_z = ee_z
        if not gripper_closed:
            self._grasp_z = None

        if gripper_closed and ee_z > self._grasp_z + 0.05:
            reward = 1.0

        if self._debug:
            print(f"[Debug] Reward: {reward}")

        terminated = False
        truncated = False
        info = {
            'action_success': action_success
        }
        return obs, reward, terminated, truncated, info

    def close(self):
        if ros_ok():
            rclpy.shutdown()

    def cube_pose_is_fresh(self, max_age=2.0):
        if self._last_cube_pose_time is None:
            return False

        if monotonic() - self._last_cube_pose_time > max_age:
            return False

        if not np.all(np.isfinite(self._cube_pos)):
            return False

        if self._cube_pos[2] <= 0:
            return False

        return True


if __name__ == "__main__":
    rclpy.init()
    env = JetRoverManipulationEnv(debug=True)

    obs, info = env.reset()
    breakpoint()
    for _ in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
    env.close()
