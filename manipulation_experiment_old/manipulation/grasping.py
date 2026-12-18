import time
import cv2
import rclpy
import numpy as np

from .kinematics import *
from .utils.kinematics_utils import *
from .utils.grasping_base import GraspingNodeBase
from .marker_detector import MarkerDetectionResult


class GraspingNode(GraspingNodeBase):
    def __init__(self, name):
        super().__init__(name)
        self.running = True
        
        self.last_q = None
        self.grasping = False
        self.grasp_targets = []

        #####
        ## TODO : Define custom class variables, if needed.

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
    ## TODO : Implement the following functions to complete the grasping functionality.

    def get_block_pose(self, 
        detection_result : MarkerDetectionResult, 
    ):
        """
            Calculate the block's pose in the world coordinate frame 
            given the marker's rotation and translation vectors.
            Returns a 4x4 transformation matrix representing the block's pose.
        """
        ######
        ## TODO : Implement this function to compute the block's pose, given the marker's rvec and tvec.
        T_block = None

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

        ######
        return is_success