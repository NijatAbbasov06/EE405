import numpy as np
import jax
import jax.numpy as jnp
from functools import partial
from scipy.optimize import least_squares
from .utils.kinematics_utils import get_urdf
from jaxlie import SO3

#####

def forward_kinematics(
    q: np.ndarray, 
    target: str,
) -> np.ndarray:
    """
    Compute the forward kinematics for the robotic arm.
    Args:
        q (np.ndarray): Joint angles (1D array of size 5) in radian.
        target (str): Target frame to compute the pose for. Options are:
                      'j1', 'j2', 'j3', 'j4', 'j5', 'cam', 'tcp'.
                      Default is 'j1'.
    Returns:
        jnp.ndarray: 4x4 transformation matrix of the target frame.
    """

    ######
    ## TODO : Implement Forward Kinematics using the robot's URDF parameters.
    ## You can refer to the URDF parameters defined in get_urdf() function in utils/kinematics_utils.py.
    pose = None

    #####

    return pose

def inverse_kinematics(
    q: np.ndarray, 
    T_target: np.ndarray
) -> dict | None:
    """
    Compute the inverse kinematics for the robotic arm.
    Args:
        q (np.ndarray): Initial joint angles (1D array of size 5) in radian.
        T_target (np.ndarray): 4x4 transformation matrix of the target end-effector pose (tcp).
    
        Returns:
            dict | None: A dictionary containing the solution joint angles and position error, or None if failed.
                {
                    "sol": np.ndarray,  # Solution joint angles (1D array of size 5) in radian or None if failed
                    "pos_error": float  # Position error in meters or None if failed
                }
    """

    #####
    ## TODO : Implement Inverse Kinematics using numerical optimization.
    ## You may use jax.jacfwd, scipy.optimize.least_squares and forward_kinematics function for this purpose.
    ## When the optimization fails, return None.
    ## (Optional) Refer to jax.jit function to speed up the repeated computation.

    pos_error : float = None
    ik_solution : np.ndarray = None

    #####

    result = {}
    result["sol"] = ik_solution
    result["pos_error"] = pos_error

    return result