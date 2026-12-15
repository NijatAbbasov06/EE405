import numpy as np
import jax
import jax.numpy as jnp
from functools import partial
from scipy.optimize import least_squares
from .utils.kinematics_utils import get_urdf
from jaxlie import SO3

# float64 everywhere (exact FK/IK, no float32 round-off)
jax.config.update("jax_enable_x64", True)

#####

_URDF = get_urdf()
_STATICS = [jnp.asarray(_URDF[k], dtype=jnp.float64) for k in
            ("T_base_joint_1", "T_joint1_joint_2", "T_joint2_joint_3",
             "T_joint3_joint_4", "T_joint4_joint_5")]
_AXES = [jnp.asarray(_URDF["Axis_joint_%d" % i], dtype=jnp.float64) for i in range(1, 6)]
_T_BASE = jnp.asarray(_URDF["T_base"], dtype=jnp.float64)
_T_TCP = jnp.asarray(_URDF["T_joint5_TCP_offset"], dtype=jnp.float64)
_T_CAM = jnp.asarray(_URDF["T_joint4_cam_offset"], dtype=jnp.float64)
_NAMES = ['j1', 'j2', 'j3', 'j4', 'j5']

JOINT_LIMIT = 2.09  # rad, same as URDF / servo range (pulse 0..1000 = +-120 deg)


def _rot_T(axis, theta):
    # 4x4 pure rotation of theta about axis (exp map on SO(3), done by jaxlie)
    R = SO3.exp(theta * axis).as_matrix()
    return jnp.eye(4, dtype=jnp.float64).at[:3, :3].set(R)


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
    q = jnp.asarray(q, dtype=jnp.float64)

    if target == 'cam':
        n_joints, offset = 4, _T_CAM      # camera is mounted on link 4
    elif target == 'tcp':
        n_joints, offset = 5, _T_TCP
    else:
        n_joints, offset = _NAMES.index(target) + 1, None

    pose = _T_BASE
    for i in range(n_joints):
        pose = pose @ _STATICS[i] @ _rot_T(_AXES[i], q[i])
    if offset is not None:
        pose = pose @ offset

    #####

    return pose


def _pose_error(q, T_target):
    # 6D residual: position error (m) + rotation error (rad, log map)
    T = forward_kinematics(q, 'tcp')
    p_err = T[:3, 3] - T_target[:3, 3]
    r_err = SO3.from_matrix(T[:3, :3].T @ T_target[:3, :3]).log()
    return jnp.concatenate([p_err, r_err])

_err_jit = jax.jit(_pose_error)
_jac_jit = jax.jit(jax.jacfwd(_pose_error))


def inverse_kinematics(
    q: np.ndarray,
    T_target: np.ndarray,
    n_restarts: int = 30,
    pos_tol: float = 1e-3,
    rot_tol: float = 1e-3,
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

    T_t = jnp.asarray(np.asarray(T_target, dtype=np.float64))
    fun = lambda x: np.asarray(_err_jit(jnp.asarray(x), T_t))
    jac = lambda x: np.asarray(_jac_jit(jnp.asarray(x), T_t))

    lim = JOINT_LIMIT - 1e-3
    q0 = np.clip(np.asarray(q, dtype=np.float64)[:5], -lim, lim)
    rng = np.random.default_rng(0)

    pos_error: float = None
    ik_solution: np.ndarray = None
    for attempt in range(n_restarts + 1):
        x0 = q0 if attempt == 0 else rng.uniform(-lim, lim, 5)
        res = least_squares(fun, x0, jac=jac, bounds=(-JOINT_LIMIT, JOINT_LIMIT),
                            method='trf', xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
        e = fun(res.x)
        p_e, r_e = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
        if p_e < pos_tol and r_e < rot_tol:
            ik_solution, pos_error = res.x, p_e
            break

    if ik_solution is None:
        return None

    #####

    result = {}
    result["sol"] = ik_solution
    result["pos_error"] = pos_error

    return result
