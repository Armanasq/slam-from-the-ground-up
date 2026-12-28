"""Rotations and rigid transforms (chapter 01).

Conventions used everywhere in slamfoundry:
- T_AB is a 4x4 homogeneous matrix that maps coordinates in frame B to frame A: p_A = T_AB @ p_B.
  Its translation column is the origin of B expressed in A. Composition chains names: T_AC = T_AB @ T_BC.
- Quaternions are Hamilton, scalar first: q = (w, x, y, z), as in the EuRoC files [@sola2017quaternion].
- Rotation vectors (axis times angle) are in radians.
"""
import numpy as np
from .lie import hat as _hat, inv_se3 as _inv_se3
from .lie_single import log_so3


def hat(w):
    """3-vector to the skew-symmetric matrix with hat(w) @ v == cross(w, v). slamfoundry.core.lie.hat (batched)."""
    if np.ndim(w) == 1:          # one vector, as slamfoundry 1 built it: same values, 25x faster than the batched np.stack
        return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])   # (half of chapter 07's time)
    return _hat(w)


def carry_covariance(cov, d):
    """cov (6, 6) of the error of a pose, position then rotation vector, both in the world's axes (as nav_msgs/Odometry has it), after the pose has moved
    on by d (3,) m in the world: A cov A^T with A = [[I, -hat(d)], [0, I]]. An error of orientation swings the rest of the path. The covariance of the
    new pose is this plus that of the step."""
    A = np.eye(6)
    A[:3, 3:] = -hat(d)
    return A @ cov @ A.T


def step_covariance(xa, xb, joint):
    """What the error of pose b adds to that of pose a before it: the covariance (6, 6), position and rotation in the world's axes, of e_b - A e_a with A
    as in carry_covariance. xa, xb: states with R and p; joint (2n, 2n): the covariance of their errors (phi, p, ...), a's first, n entries each, with
    R_true = R Exp(phi) and p_true = p + the rest. An error that the two share, such as where the whole path lies, cancels."""
    n = len(joint) // 2
    A = np.eye(6)
    A[:3, 3:] = -hat(xb.p - xa.p)
    M = np.zeros((6, 2 * n))
    for at, x, sign in (0, xa, -A), (n, xb, np.eye(6)):
        J = np.zeros((6, 6))                                        # (phi, p) to (position, rotation in the world's axes)
        J[:3, 3:], J[3:, :3] = np.eye(3), x.R
        M[:, at:at + 6] = sign @ J
    return M @ joint @ M.T


def odometry_covariance(R, v, P):
    """From the error of a filter or a window to the covariances of nav_msgs/Odometry. P (9, 9 or larger) is that of (phi, p, v, ...) with R_true =
    R Exp(phi), the rest true minus estimate, in the world; R = R_world_body; v (3,) the velocity in the world. Returns (pose (6, 6): position and
    rotation in the world's axes; velocity (3,) in the body's frame; its covariance (3, 3)), all to first order."""
    J = np.zeros((9, len(P)))
    J[:3, 3:6], J[3:6, :3], J[6:, :3], J[6:, 6:9] = np.eye(3), R, hat(R.T @ v), R.T
    C = J @ P @ J.T
    return C[:6, :6], R.T @ v, C[6:, 6:]


def rigid_fault(T, tol=5e-3):
    """What keeps T (..., 4, 4) from being rigid transforms, in words, or None. R (..., 3, 3) is judged alone. tol bounds the
    entries of R R^T - I: a rotation typed with three decimals reaches 2e-3, a scale that is wrong by 1 % gives 2e-2. NaN is
    passed over, because no comparison with it is true."""
    T = np.asarray(T, float)
    if T.shape[-1] == 4 and np.any(np.abs(T[..., 3, :] - [0, 0, 0, 1]) > tol):
        return "the last row is not 0 0 0 1; is it transposed?"
    R = T[..., :3, :3]
    err = np.abs(R @ np.swapaxes(R, -1, -2) - np.eye(3)).max(initial=0.0)
    if err > tol:
        return f"|R R^T - I| = {err:.1e}"
    with np.errstate(invalid="ignore"):                         # det warns of a NaN
        if np.any(np.linalg.det(R) < 0):
            return "det R = -1, a reflection"


def make_T(R, t):
    """T = [R, t; 0, 1] from a rotation (3, 3) and a translation (3,). Raises ValueError when R is no rotation, as after a scale
    or with a rotation vector in its place. An R of NaN, which marks a pose that was not found, is let through."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    fault = rigid_fault(T[:3, :3])
    if fault:
        raise ValueError(f"make_T needs a rotation matrix: {fault}")
    return T


def inv_T(T):
    """Inverse of a rigid transform without a general matrix inverse: (R, t) -> (R^T, -R^T t). Works on (..., 4, 4).
    slamfoundry.core.lie.inv_se3."""
    return _inv_se3(T)


def transform(T, p):
    """Apply T to points p of shape (N, 3)."""
    return p @ T[:3, :3].T + T[:3, 3]


def rotvec_to_R(w):
    """Rodrigues' formula. Below 1e-8 rad the second-order series is used, exact to machine precision there."""
    th = np.linalg.norm(w)
    K = hat(w)
    if th < 1e-8:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K


def R_to_rotvec(R):
    """Inverse of rotvec_to_R for angles in [0, pi]. Delegates to lie.log_so3, which is accurate at every angle
    (chapter 03 measured the arccos version this replaced: up to 1.4e-4 rad wrong just below pi)."""
    return log_so3(np.asarray(R, float))


def quat_to_R(q):
    """Hamilton quaternion (w, x, y, z) to rotation matrix. q need not be unit; it is normalised.
    SciPy, ROS and TUM files have w last. That order gives a valid but wrong rotation, which nothing here can
    detect: reorder with q[[3, 0, 1, 2]]."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def R_to_quat(R):
    """Rotation matrix to Hamilton (w, x, y, z) with w >= 0. Branches on the largest diagonal term for stability."""
    tr = np.trace(R)
    if tr > 0:
        s = 2 * np.sqrt(1 + tr)
        q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        v = np.zeros(3)
        v[i] = s / 4
        v[j] = (R[j, i] + R[i, j]) / s
        v[k] = (R[k, i] + R[i, k]) / s
        q = [(R[k, j] - R[j, k]) / s, *v]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def euler_zyx_to_R(yaw, pitch, roll):
    """R = Rz(yaw) Ry(pitch) Rx(roll), the aerospace yaw-pitch-roll sequence."""
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def R_to_euler_zyx(R):
    """Inverse of euler_zyx_to_R. At pitch = +-90 deg (gimbal lock) only yaw - roll or yaw + roll is defined; roll is set to 0."""
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    if abs(abs(R[2, 0]) - 1) < 1e-9:
        return np.arctan2(-R[0, 1], R[1, 1]), pitch, 0.0
    return np.arctan2(R[1, 0], R[0, 0]), pitch, np.arctan2(R[2, 1], R[2, 2])


def project_to_SO3(R):
    """Nearest rotation in the Frobenius norm (SVD). Needed for poses stored with few digits, such as KITTI's."""
    U, _, Vt = np.linalg.svd(R)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def rotation_angle(R):
    """Angle of a rotation matrix in radians, in [0, pi].
    atan2 of the antisymmetric and symmetric parts, not arccos of the trace: near zero arccos turns a 1e-13 trace
    error into a 1e-9 rad angle error (found by the chapter 02 check S2; see LEDGER.md)."""
    s = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return np.arctan2(s, (np.trace(R) - 1) / 2)


def umeyama(X, Y, with_scale=True):
    """Least-squares (c, R, t) minimising sum ||y_i - (c R x_i + t)||^2 for point sets X, Y of shape (n, m).
    Equations (34) to (43) of Umeyama [@umeyama1991]. The sign matrix S keeps R a rotation, never a reflection."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if len(X) < X.shape[1] or X.shape != Y.shape:
        raise ValueError(f"umeyama needs matching point sets of at least {X.shape[1]} points, got {X.shape} and {Y.shape}")
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    sx2 = (Xc ** 2).sum(1).mean()
    Sxy = Yc.T @ Xc / len(X)
    U, D, Vt = np.linalg.svd(Sxy)
    S = np.eye(X.shape[1])
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    R = U @ S @ Vt
    c = np.trace(np.diag(D) @ S) / sx2 if with_scale else 1.0
    t = my - c * R @ mx
    return c, R, t
