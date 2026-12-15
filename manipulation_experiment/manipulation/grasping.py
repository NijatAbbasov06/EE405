import os
import time
import cv2
import rclpy
import numpy as np

from .kinematics_old import forward_kinematics, inverse_kinematics
from .utils.kinematics_utils import *
from .utils.grasping_base import GraspingNodeBase
from .marker_detector import MarkerDetectionResult


###############################################################################################
## TUNE IN LAB  (all positions are in the robot frame: x forward, y left, z up, meters)
###############################################################################################
# Observation pose [rad]: camera looks straight down from ~33 cm height, ~20 cm in front.
Q_OBS = np.array([0.0, 0.0, 1.24, 1.9, 0.0])
# Joint-1 (base yaw) angles tried in order when the block is not visible. + = turn right.
SCAN_J1 = [0.0, 0.6, -0.6, 1.2, -1.2]
N_FRAMES = 10               # frames averaged for one block pose estimate
GRASP_DEPTH = 0.015         # closed-finger tip (TCP) goes this far BELOW the marker (top face)
PRE_GRASP_HEIGHT = 0.06     # approach / lift height above the grasp point
GRASP_OFFSET = np.array([0.0, 0.0, 0.0])   # constant correction added to every grasp point
REFINE = True               # 2nd, closer measurement with the camera centered above the block
REFINE_CAM_HEIGHT = 0.18    # camera height above the block's top face for that 2nd look
# Place spots: name -> (distance from arm base [m], angle [deg]; 0 = straight ahead, + = robot's LEFT)
PLACE_SPOTS = {
    "spot_1": (0.20, 60.0),
    "spot_2": (0.20, 80.0),
    "spot_3": (0.20, 100.0),
}
PLACE_Z = None              # TCP height at release [m]; None = same surface the block was picked from
RELEASE_CLEARANCE = 0.01    # release this much above the pick height (block drops 1 cm)
MOVE_TIME = 2.0             # seconds per arm move
###############################################################################################

J1_X = 0.0251328065010765   # joint-1 axis position (x) in the robot frame, from get_urdf()


def top_down_T(p, psi):
    """TCP pose: tool z-axis pointing straight down, closing direction (tool y) at yaw psi."""
    y = np.array([np.cos(psi), np.sin(psi), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, p
    return T


class GraspingNode(GraspingNodeBase):
    def __init__(self, name):
        super().__init__(name)
        self.running = True

        self.last_q = None
        self.grasping = False
        self.grasp_targets = []

        #####
        ## TODO : Define custom class variables, if needed.
        self.last_pick_z = None     # TCP height used for the last successful grasp
        self.cmd_q = Q_OBS.copy()   # last commanded joint position

        #####

    ### Utility functions for controlling the robot arm and gripper
    ### DO NOT MODIFY THESE FUNCTIONS

    def gripper_close(self, duration=1.5):
        '''
        Close the gripper.
        '''
        self._set_position_pulse([(10, 550)], duration)

    def gripper_open(self, duration=1.5):
        '''
        Open the gripper.
        '''
        self._set_position_pulse([(10, 100)], duration)

    def get_joint_positions(self):
        '''
        Returns: current joint positions in "radians" as a numpy array
        '''
        q = self.get_joint_positions_pulse() # Base function method
        return pulse2angle(q)

    def set_joint_positions(self, q, duration):
        '''
        q: "radians", list or numpy array of joint angles
        duration: time to move in seconds
        '''
        pulse = angle2pulse(q)
        self.set_joint_positions_pulse(pulse, duration) # Base function method

    def get_detected_markers(self):
        rclpy.spin_once(self, timeout_sec=0.01)
        if self.image is not None:
            detected_markers = self.marker_detector.detect_markers_with_pose(self.image)
            self.image = None
        else:
            detected_markers = {}
        return detected_markers

    #########################################################################################################################
    ## Helper functions (ours)

    def move_to(self, q, duration=MOVE_TIME):
        """Move the arm and wait until it has (roughly) arrived."""
        q = np.clip(np.asarray(q, dtype=float), -2.09, 2.09)
        self.set_joint_positions(q, duration)
        time.sleep(duration + 0.4)
        self.cmd_q = q

    def collect_detections(self, marker_id, n=N_FRAMES, timeout=4.0):
        """Grab fresh camera frames (arm must stand still) and return detections of marker_id."""
        self.image = None                       # drop the frame taken while moving
        results, t0 = [], time.time()
        while len(results) < n and time.time() - t0 < timeout:
            dets = self.get_detected_markers()
            if marker_id in dets:
                results.append(dets[marker_id])
        return results

    def estimate_block(self, marker_id):
        """
        Average the block's top-face pose over several frames.
        Returns (p_top (3,), yaw) in the robot frame, or None.
        """
        q = self.get_joint_positions()          # measured joints at capture time
        results = self.collect_detections(marker_id)
        Ts = [self.get_block_pose(r, q) for r in results]
        Ts = [T for T in Ts if T[2, 2] > 0.5]   # keep markers that face up (top face)
        if len(Ts) < 3:
            return None
        p = np.median(np.array([T[:3, 3] for T in Ts]), axis=0)
        yaws = np.array([np.arctan2(T[1, 0], T[0, 0]) for T in Ts])
        yaw = np.angle(np.mean(np.exp(4j * yaws))) / 4.0   # mean modulo 90 deg (cube symmetry)
        print(f"  block {marker_id}: top=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m, "
              f"yaw={np.degrees(yaw):.1f} deg, {len(Ts)} frames")
        return p, yaw

    def find_block(self, marker_id):
        """Look from the observation pose; turn the base if the block is not visible."""
        for j1 in SCAN_J1:
            q = Q_OBS.copy()
            q[0] = j1
            self.move_to(q)
            est = self.estimate_block(marker_id)
            if est is not None:
                return est
            print(f"  marker {marker_id} not seen at j1={j1:+.1f}")
        return None

    def solve_top_down(self, p, yaw):
        """
        Kinematic feasibility + IK for a top-down TCP pose at p.
        The block is a cube, so yaw, yaw+90, yaw+180, yaw+270 all work:
        try all four and keep the one with the least wrist (joint 5) twist.
        Returns q (5,) or None.
        """
        phi = np.arctan2(p[1], p[0] - J1_X)
        seed = np.array([-phi, 0.4, 1.2, np.pi - 1.6, 0.0])   # elbow-up, tool down
        best, best_cost = None, np.inf
        for k in range(4):
            T = top_down_T(p, yaw + k * np.pi / 2)
            sol = inverse_kinematics(seed, T, n_restarts=0)
            if sol is None:
                sol = inverse_kinematics(seed, T, n_restarts=8)
            if sol is None:
                continue
            q = np.asarray(sol["sol"])
            if not self.is_sane(q, p[2]):
                continue
            cost = abs(q[4]) + 0.2 * np.linalg.norm(q[:4] - seed[:4])
            if cost < best_cost:
                best, best_cost = q, cost
        return best

    def is_sane(self, q, z_tcp):
        """Reject weird IK branches: elbow/wrist must stay above the gripper, shoulder not folded back."""
        if q[1] < -0.6:
            return False
        for name in ('j3', 'j4', 'j5'):
            if float(forward_kinematics(q, name)[2, 3]) < z_tcp + 0.03:
                return False
        return True

    def solve_look_pose(self, p_top, yaw):
        """Top-down pose that puts the CAMERA (not the gripper) right above the block."""
        target = p_top + np.array([0.0, 0.0, REFINE_CAM_HEIGHT - 0.10])
        q = None
        for _ in range(3):
            q = self.solve_top_down(target, yaw)
            if q is None:
                return None
            c = np.array(forward_kinematics(q, 'cam'))[:3, 3]
            target[:2] -= (c[:2] - p_top[:2])
            target[2] -= (c[2] - p_top[2] - REFINE_CAM_HEIGHT)
        return q


    def plan_pick_path(self, p_top, yaw):
        from scipy.spatial.transform import Rotation

        point = (
            np.asarray(p_top, float)
            + GRASP_OFFSET
            - [0, 0, GRASP_DEPTH]
        )

        if point.shape != (3,):
            return None

        if not np.isfinite(point).all() or not np.isfinite(yaw):
            return None

        start = self.solve_top_down(point, yaw)

        if start is None:
            return None

        R = np.array(
            forward_kinematics(start, "tcp")
        )[:3, :3]

        phi = np.arctan2(
            point[1], point[0] - J1_X
        )

        axis = np.array([
            np.sin(phi),
            -np.cos(phi),
            0.0
        ])

        for tilt in (0, 14, 16, 18):

            q = start
            path = []
            errors = []

            for dz in np.linspace(
                0, PRE_GRASP_HEIGHT, 31
            ):
                fraction = max(
                    0.0,
                    (dz - 0.010) /
                    (PRE_GRASP_HEIGHT - 0.010)
                )

                T = np.eye(4)

                T[:3, :3] = (
                    Rotation.from_rotvec(
                        axis * np.deg2rad(tilt) * fraction
                    ).as_matrix() @ R
                )

                T[:3, 3] = point + [0, 0, dz]

                sol = inverse_kinematics(
                    q, T, n_restarts=0
                )

                if sol is None:
                    break

                q = np.asarray(sol["sol"])
                pulses = angle2pulse(q)
                actual = pulse2angle(pulses)

                if np.max(abs(actual)) > 2.09:
                    break

                if not self.is_sane(actual, T[2, 3]):
                    break

                if path and np.max(
                    abs(pulses - path[-1])
                ) > 15:
                    break

                tcp = np.asarray(
                    forward_kinematics(actual, "tcp")
                )[:3, 3]

                error = 1000 * np.linalg.norm(
                    tcp - T[:3, 3]
                )

                if not np.isfinite(error) or error > 2.0:
                    break

                path.append(pulses)
                errors.append(error)

            else:
                return tilt, np.array(path[::-1]), max(errors)

        return None

    def plan_pick(self, p_top, yaw):
        """Grasp point = top face minus GRASP_DEPTH. Returns (q_pre, q_grasp, p_grasp) or None."""
        p_grasp = p_top + np.array([0.0, 0.0, -GRASP_DEPTH]) + GRASP_OFFSET
        q_grasp = self.solve_top_down(p_grasp, yaw)
        if q_grasp is None:
            return None
        T_g = np.array(forward_kinematics(q_grasp, 'tcp'))
        # keep the same gripper yaw for the approach point straight above
        psi = np.arctan2(T_g[1, 1], T_g[0, 1])
        T_pre = top_down_T(p_grasp + np.array([0, 0, PRE_GRASP_HEIGHT]), psi)
        sol = inverse_kinematics(q_grasp, T_pre, n_restarts=0)
        if sol is None:
            return None
        return np.asarray(sol["sol"]), q_grasp, p_grasp

    #########################################################################################################################
    ## TODO : Implement the following functions to complete the grasping functionality.

    def get_block_pose(self,
        detection_result : MarkerDetectionResult,
        q=None,
    ):
        """
            Calculate the block's pose in the world coordinate frame
            given the marker's rotation and translation vectors.
            Returns a 4x4 transformation matrix representing the block's pose.
            (= pose of the block's top face / marker frame, z-axis = marker normal)
        """
        ######
        ## TODO : Implement this function to compute the block's pose, given the marker's rvec and tvec.
        if q is None:
            q = self.get_joint_positions()
        T_base_cam = np.array(forward_kinematics(q, 'cam'))     # T_cam   (FK)
        T_cam_marker = detection_result.T_cam_marker()          # T_cam_marker (PnP)
        T_block = T_base_cam @ T_cam_marker                     # T_marker = T_cam T_cam_marker

        ######

        return T_block

    def grasp(self, target_marker_id: int | str) -> bool:
        """
            Execute grasping action for the object with the specified marker ID.
            If target_marker_id is a string, it should map to a predefined marker ID.
            Returns True if successful, False otherwise.
        """
        ######
        ## TODO : Implement this function to perform the complete grasping sequence.
        is_success = False
        if isinstance(target_marker_id, str):
            target_marker_id = self.marker_ids[target_marker_id.lower()]

        self.gripper_open(1.0)
        est = self.find_block(target_marker_id)                   # T_marker (averaged)
        if est is None:
            print(f"  marker {target_marker_id} not found.")
            self.move_to(Q_OBS)
            return False

        plan = self.plan_pick(*est)                                # T_grasp + IK + feasibility
        if plan is None:
            print("  grasp pose is not kinematically feasible (too far / too close?).")
            self.move_to(Q_OBS)
            return False
        q_pre, q_grasp, p_grasp = plan

        if REFINE:                                                 # iterative: measure again, closer
            q_look = self.solve_look_pose(*est)
            if q_look is not None:
                self.move_to(q_look)
                est2 = self.estimate_block(target_marker_id)
                if est2 is not None and np.linalg.norm(est2[0] - est[0]) < 0.04:
                    plan2 = self.plan_pick(*est2)
                    if plan2 is not None:
                        q_pre, q_grasp, p_grasp = plan2
                else:
                    print("  refine skipped, using first estimate")

        self.move_to(q_pre)
        self.move_to(q_grasp, 1.5)                                 # go down
        self.gripper_close(1.5)
        time.sleep(1.7)
        self.move_to(q_pre, 1.5)                                   # lift
        self.move_to(Q_OBS)                                        # q_home
        self.last_pick_z = float(p_grasp[2])
        is_success = True

        ######
        return is_success

    def place(self, action_name) -> bool:
        """
            Execute placing action given an action name.
            You may utilize predefined action groups if available.
        """

        ######
        ## TODO : Implement this function to perform the placing action.
        ## You may utilize predefined action groups if available.

        is_success = False

        if action_name not in PLACE_SPOTS:
            # fallback: recorded action group (only if such a file exists on the robot)
            path = os.path.join(self.controller.action_path, f"{action_name}.d6a")
            if os.path.exists(path):
                self.controller.run_action(action_name)
                return True
            print(f"  unknown place target '{action_name}' (not in PLACE_SPOTS, no action group file)")
            return False

        r, ang = PLACE_SPOTS[action_name]
        a = np.radians(ang)
        z = PLACE_Z if PLACE_Z is not None else (self.last_pick_z if self.last_pick_z is not None else 0.10)
        z += RELEASE_CLEARANCE

        q_place = None
        for dz in (0.0, 0.03, 0.06):                               # if too low to reach, release higher
            p = np.array([J1_X + r * np.cos(a), r * np.sin(a), z + dz])
            q_place = self.solve_top_down(p, a)
            if q_place is not None:
                break
        if q_place is None:
            print(f"  place spot '{action_name}' not reachable; edit PLACE_SPOTS")
            return False

        T_p = np.array(forward_kinematics(q_place, 'tcp'))
        psi = np.arctan2(T_p[1, 1], T_p[0, 1])
        sol = inverse_kinematics(q_place, top_down_T(T_p[:3, 3] + np.array([0, 0, PRE_GRASP_HEIGHT]), psi),
                                 n_restarts=0)
        q_above = np.asarray(sol["sol"]) if sol is not None else q_place

        self.move_to(q_above)
        self.move_to(q_place, 1.5)
        self.gripper_open(1.0)
        time.sleep(1.2)
        self.move_to(q_above, 1.5)
        self.move_to(Q_OBS)
        is_success = True

        ######
        return is_success
