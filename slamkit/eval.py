"""Trajectory scoring (chapter 02): association, alignment, ATE, RPE and the KITTI segment metric.

Trajectories are arrays of 4x4 poses T_WB(i) (body in world) with timestamps in seconds.
"""
import numpy as np
from .pose import inv_T, rotation_angle


# ---------- association ----------

def associate(t_ref, t_est, max_dt, offset=0.0):
    """Match each estimate time (shifted by offset) to the nearest reference time within max_dt.
    Each reference time is used at most once, by the estimate nearest to it. Returns index arrays (i_ref, i_est), in
    increasing time.
    Both inputs must be sorted. The nearest-neighbour rule follows the TUM benchmark tools [@sturm2012benchmark].
    Two types.Trajectory objects can be given instead of times; they are compared in seconds on one clock."""
    if hasattr(t_ref, "stamps") and hasattr(t_est, "stamps"):
        t_ref, t_est = t_ref.seconds(t_ref.stamps[0]), t_est.seconds(t_ref.stamps[0])
    t_est = np.asarray(t_est) + offset
    j = np.clip(np.searchsorted(t_ref, t_est), 1, len(t_ref) - 1)
    left, right = t_ref[j - 1], t_ref[j]
    j = np.where(np.abs(t_est - left) <= np.abs(right - t_est), j - 1, j)
    ok = np.abs(t_ref[j] - t_est) <= max_dt
    i_ref, i_est = j[ok], np.nonzero(ok)[0]
    order = np.lexsort((np.abs(t_ref[i_ref] - t_est[i_est]), i_ref))    # one estimate per reference sample: its nearest
    _, first = np.unique(i_ref[order], return_index=True)
    keep = order[first]
    return i_ref[keep], i_est[keep]


# ---------- alignment ----------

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


def yaw_align(X, Y):
    """Rotation about z only, plus translation: the 4-DoF alignment for visual-inertial runs, where gravity
    makes roll and pitch observable. The z residual does not depend on the yaw, so the yaw solves a 2D problem."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    a = (Xc[:, 0] * Yc[:, 0] + Xc[:, 1] * Yc[:, 1]).sum()
    b = (Xc[:, 0] * Yc[:, 1] - Xc[:, 1] * Yc[:, 0]).sum()
    th = np.arctan2(b, a)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    return 1.0, R, my - R @ mx


def align(T_ref, T_est, mode="se3"):
    """Return T_est moved into the reference frame, and the (c, R, t) used.
    mode: 'se3' (rotation and translation), 'sim3' (plus scale), 'yaw' (4-DoF), 'none'.
    The fit uses positions only, as in the TUM and evo tools."""
    X, Y = T_est[:, :3, 3], T_ref[:, :3, 3]
    if mode == "none":
        c, R, t = 1.0, np.eye(3), np.zeros(3)
    elif mode == "yaw":
        c, R, t = yaw_align(X, Y)
    else:
        c, R, t = umeyama(X, Y, with_scale=(mode == "sim3"))
    out = T_est.copy()
    out[:, :3, :3] = R @ T_est[:, :3, :3]
    out[:, :3, 3] = c * X @ R.T + t
    return out, (c, R, t)


# ---------- errors ----------

def ate(T_ref, T_est):
    """Absolute trajectory error: per-pose position error (m) after alignment, and its RMSE."""
    e = np.linalg.norm(T_ref[:, :3, 3] - T_est[:, :3, 3], axis=1)
    return e, float(np.sqrt((e ** 2).mean()))


def rpe(T_ref, T_est, delta=1):
    """Relative pose error over a fixed frame gap: E_i = (Q_i^-1 Q_{i+d})^-1 (P_i^-1 P_{i+d}).
    Returns translation errors (m) and rotation errors (rad). Independent of any global alignment."""
    dQ = inv_T(T_ref[:-delta]) @ T_ref[delta:]
    dP = inv_T(T_est[:-delta]) @ T_est[delta:]
    E = inv_T(dQ) @ dP
    return np.linalg.norm(E[:, :3, 3], axis=1), np.array([rotation_angle(R) for R in E[:, :3, :3]])


def path_length(T):
    d = np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def kitti_segment_errors(T_gt, T_est, lengths=(100, 200, 300, 400, 500, 600, 700, 800), step=10):
    """The KITTI odometry metric, re-implemented from the devkit's evaluate_odometry.cpp [@geiger2012kitti]:
    for every 10th first frame and each length L, the last frame is the first one whose ground-truth path distance
    exceeds L; the error of the relative pose over that segment is divided by L.
    Returns an array of rows (first_frame, L, t_err per metre, r_err in rad per metre)."""
    dist = path_length(T_gt)
    rows = []
    for f in range(0, len(T_gt), step):
        for L in lengths:
            idx = np.nonzero(dist > dist[f] + L)[0]
            if len(idx) == 0:
                continue
            l = idx[0]
            E = inv_T(inv_T(T_est[f]) @ T_est[l]) @ (inv_T(T_gt[f]) @ T_gt[l])
            rows.append((f, L, np.linalg.norm(E[:3, 3]) / L, rotation_angle(E[:3, :3]) / L))
    return np.array(rows)


def kitti_score(T_gt, T_est):
    """Mean translation error (fraction of distance) and mean rotation error (rad/m) over all segments, the two
    numbers the devkit writes to stats.txt. Multiply by 100 for percent; by 180/pi * 100 for deg per 100 m."""
    r = kitti_segment_errors(T_gt, T_est)
    return r[:, 2].mean(), r[:, 3].mean()
