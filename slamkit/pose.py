"""Rotations and rigid transforms (chapter 01).

Conventions used everywhere in slamkit:
- T_AB is a 4x4 homogeneous matrix that maps coordinates in frame B to frame A: p_A = T_AB @ p_B.
  Its translation column is the origin of B expressed in A. Composition chains names: T_AC = T_AB @ T_BC.
- Quaternions are Hamilton, scalar first: q = (w, x, y, z), as in the EuRoC files [@sola2017quaternion].
- Rotation vectors (axis times angle) are in radians.
"""
import numpy as np


def hat(w):
    """3-vector to the skew-symmetric matrix with hat(w) @ v == cross(w, v)."""
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inv_T(T):
    """Inverse of a rigid transform without a general matrix inverse: (R, t) -> (R^T, -R^T t). Works on (..., 4, 4)."""
    R, t = T[..., :3, :3], T[..., :3, 3]
    Ti = np.zeros_like(T)
    Ti[..., :3, :3] = np.swapaxes(R, -1, -2)
    Ti[..., :3, 3] = -np.einsum("...ji,...j->...i", R, t)
    Ti[..., 3, 3] = 1.0
    return Ti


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
    """Inverse of rotvec_to_R for angles in [0, pi]. Near pi the axis is read from the symmetric part of R."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - th < 1e-6:
        # sin(th) ~ 0: the antisymmetric part vanishes, so use R = 2 a a^T - I (+ small terms)
        B = (R + np.eye(3)) / 2
        a = B[np.argmax(np.diag(B))]
        a = a / np.linalg.norm(a)
        # fix the sign with the remaining antisymmetric part when it is above noise
        s = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if a @ s < 0:
            a = -a
        return th * a
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def quat_to_R(q):
    """Hamilton quaternion (w, x, y, z) to rotation matrix. q need not be unit; it is normalised."""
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
