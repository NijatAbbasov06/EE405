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
    urdf = get_urdf()

    def rot_T(axis, theta):
        # SE(3) matrix for a pure rotation of theta about a unit axis (Rodrigues)
        a = jnp.asarray(axis, dtype=jnp.float32)
        a = a / jnp.linalg.norm(a)
        K = jnp.array([[0., -a[2], a[1]],
                       [a[2], 0., -a[0]],
                       [-a[1], a[0], 0.]])
        R = jnp.eye(3) + jnp.sin(theta) * K + (1.0 - jnp.cos(theta)) * (K @ K)
        T = jnp.eye(4).at[:3, :3].set(R)
        return T

    statics = [urdf["T_base_joint_1"], urdf["T_joint1_joint_2"], urdf["T_joint2_joint_3"],
               urdf["T_joint3_joint_4"], urdf["T_joint4_joint_5"]]
    axes = [urdf["Axis_joint_1"], urdf["Axis_joint_2"], urdf["Axis_joint_3"],
            urdf["Axis_joint_4"], urdf["Axis_joint_5"]]
    names = ['j1', 'j2', 'j3', 'j4', 'j5']

    if target == 'cam':
        n_joints, offset = 4, urdf["T_joint4_cam_offset"]
    elif target == 'tcp':
        n_joints, offset = 5, urdf["T_joint5_TCP_offset"]
    else:
        n_joints, offset = names.index(target) + 1, None

    pose = jnp.asarray(urdf["T_base"])
    for i in range(n_joints):
        pose = pose @ jnp.asarray(statics[i]) @ rot_T(axes[i], q[i])
    if offset is not None:
        pose = pose @ jnp.asarray(offset)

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

    T_target = jnp.asarray(T_target, dtype=jnp.float32)
    p_target = T_target[:3, 3]
    R_target = SO3.from_matrix(T_target[:3, :3])

    @jax.jit
    def err_fn(qq):
        T_ee = forward_kinematics(qq, target='tcp')
        e_pos = p_target - T_ee[:3, 3]
        R_ee = SO3.from_matrix(T_ee[:3, :3])
        e_rot = (R_ee.inverse() @ R_target).log()
        return jnp.concatenate([e_pos, e_rot])

    jac_fn = jax.jit(jax.jacfwd(err_fn))

    f = lambda x: np.asarray(err_fn(jnp.asarray(x, dtype=jnp.float32)), dtype=np.float64)
    j = lambda x: np.asarray(jac_fn(jnp.asarray(x, dtype=jnp.float32)), dtype=np.float64)

    lo, hi = -2.09, 2.09
    q0 = np.clip(np.asarray(q, dtype=np.float64)[:5], lo + 1e-3, hi - 1e-3)
    rng = np.random.default_rng(0)
    tol = 1e-3
    best = None

    for attempt in range(30):
        x0 = q0 if attempt == 0 else rng.uniform(lo + 1e-3, hi - 1e-3, size=5)
        try:
            res = least_squares(f, x0, jac=j, bounds=(lo, hi), xtol=1e-10, ftol=1e-10, gtol=1e-10)
        except Exception:
            continue
        e = f(res.x)
        p_err = float(np.linalg.norm(e[:3]))
        r_err = float(np.linalg.norm(e[3:]))
        if best is None or p_err + r_err < best[1] + best[2]:
            best = (res.x, p_err, r_err)
        if p_err < tol and r_err < tol:
            break

    if best is None or best[1] >= tol or best[2] >= tol:
        return None

    ik_solution = np.asarray(best[0], dtype=np.float64)
    pos_error = best[1]

    #####

    result = {}
    result["sol"] = ik_solution
    result["pos_error"] = pos_error

    return result
