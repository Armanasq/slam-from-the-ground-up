"""Trajectory scoring (chapter 02): association, alignment, ATE, RPE and the KITTI segment metric.

Trajectories are arrays of 4x4 poses T_WB(i) (body in world) with timestamps in seconds.
"""
import warnings
from bisect import bisect_left
from contextvars import ContextVar
import numpy as np
from ..core.time import NS, apart, check_step, shift, to_ns
from ..core.pose import inv_T, rotation_angle, umeyama        # umeyama also serves frontend.registration


# ---------- association ----------

def associate(t_ref, t_est, max_dt, offset=0.0):
    """Pair estimate times (shifted by offset) with reference times that are at most max_dt away, each used at most once. Every estimate takes its
    nearest reference time. Of several with the same nearest one, the closest keeps it (of equals the first), and the others are paired with
    reference times that are nobody's nearest: as many of them as can be, and of those pairings the least sum of |dt|. An estimate that has its
    nearest time is never moved off it, even where that would make room for one pair more: one pose too many at the end of a run could then move
    every pair of the run by one. Returns index arrays (i_ref, i_est), in increasing time.
    Both inputs must be sorted. The nearest-neighbour rule follows the TUM benchmark tools [@sturm2012benchmark].
    max_dt and offset have the unit of the times. Two types.Trajectory objects can be given instead: their integer stamps are
    compared, and max_dt and offset are in seconds. Warns when nothing matches because of the clocks or the units."""
    if hasattr(t_ref, "stamps") or hasattr(t_est, "stamps"):
        t_ref, t_est, max_dt, offset = _in_ns(t_ref, t_est, max_dt, offset)
    t_est = np.asarray(t_est) + offset
    j = np.clip(np.searchsorted(t_ref, t_est), 1, len(t_ref) - 1)
    left, right = t_ref[j - 1], t_ref[j]
    j = np.where(_off_by(t_est, left) <= _off_by(right, t_est), j - 1, j)
    ok = _off_by(t_ref[j], t_est) <= max_dt
    if not ok.any():
        _question_times(t_ref, t_est, max_dt)
    i_ref, i_est = j[ok], np.nonzero(ok)[0]
    order = np.lexsort((_off_by(t_ref[i_ref], t_est[i_est]), i_ref))    # one estimate per reference sample: its nearest
    _, first = np.unique(i_ref[order], return_index=True)
    keep = order[first]
    if len(keep) < len(i_est):                                  # estimates lost their nearest to a closer one
        free = np.delete(np.arange(len(t_ref)), i_ref)
        lost = np.delete(i_est, keep)
        lost = lost[np.argsort(t_est[lost], kind="stable")]
        a, b = _most_pairs(np.asarray(t_ref)[free], t_est[lost], max_dt)
        i_ref, i_est = np.r_[i_ref[keep], free[a]], np.r_[i_est[keep], lost[b]]
        order = np.argsort(i_ref)
        return i_ref[order], i_est[order]
    return i_ref[keep], i_est[keep]


def _most_pairs(t_ref, t_est, max_dt):
    """(i_ref, i_est): the one-to-one pairing of sorted times at most max_dt apart with the most pairs, then the least sum of |dt|. On a line two
    pairs that cross are no shorter than the two uncrossed, so one pass over the estimates, with the best pairing that ends at each reference
    time or before, finds it. Its work is the number of (estimate, reference within max_dt) candidates."""
    ref, est, max_dt = np.asarray(t_ref).tolist(), np.asarray(t_est).tolist(), np.asarray(max_dt).item()      # Python numbers: exact
    # a state: ((pairs, -sum of |dt|), chain of them); F[r]: the best with reference times up to r
    best = empty = ((0, 0), None)
    F, last = {}, -1
    upto = lambda r: best if r >= last else F.get(r, empty)
    for k, t in enumerate(est):
        lo = hi = bisect_left(ref, t)
        while lo and t - ref[lo - 1] <= max_dt:
            lo -= 1
        while hi < len(ref) and ref[hi] - t <= max_dt:
            hi += 1
        if lo == hi:
            continue
        new = {lo - 1: upto(lo - 1)}
        run = new[lo - 1]
        for r in range(lo, hi):
            (n, dt), chain = upto(r - 1)
            paired = (n + 1, dt - abs(t - ref[r])), (r, k, chain)
            run = new[r] = max(run, upto(r), paired, key=lambda state: state[0])    # of equals the earlier estimate and reference
        F, best, last = new, run, hi - 1
    pairs, chain = [], best[1]
    while chain:
        pairs.append(chain[:2])
        chain = chain[2]
    out = np.array(pairs[::-1], np.intp).reshape(-1, 2)
    return out[:, 0], out[:, 1]


def _off_by(a, b):
    """|a - b|, of integer times over all of int64 (core.time.apart)."""
    a, b = np.asarray(a), np.asarray(b)
    return apart(a, b) if a.dtype.kind in "iu" and b.dtype.kind in "iu" else np.abs(a - b)


def _in_ns(ref, est, max_dt, offset):
    """The stamps of two trajectories, the estimate's shifted by offset, and max_dt, both turned from seconds into the nanoseconds of the stamps."""
    if not (hasattr(ref, "stamps") and hasattr(est, "stamps")):
        raise TypeError("associate needs two trajectories or two arrays of times, not one of each")
    for t in (ref.stamps, est.stamps):
        check_step(t, stacklevel=4)
    return ref.stamps, shift(est.stamps, to_ns(offset)), np.rint(max_dt * NS), 0


# set by a caller that says itself why nothing matched; one value per thread, where the filters of warnings are the whole process's
_quiet = ContextVar("slamfoundry.evaluation.eval._quiet", default=False)


def _question_times(t_ref, t_est, max_dt):
    """Warn when no time matched and the reason is a wrong clock or unit: the two spans lie apart, or whole numbers, such as ns, are
    compared within a fraction, such as 0.01 s. Between two samples, as in a scan over offsets, no match is an answer."""
    if not len(t_est) or _quiet.get():
        return
    if t_ref[0] > t_est[-1] and _off_by(t_ref[0], t_est[-1]) > max_dt or t_est[0] > t_ref[-1] and _off_by(t_est[0], t_ref[-1]) > max_dt:
        why = f"the reference spans {t_ref[0]:.10g} to {t_ref[-1]:.10g} and the estimate {t_est[0]:.10g} to {t_est[-1]:.10g}; is it one clock?"
    elif 0 < max_dt < 1 and np.asarray(t_ref).dtype.kind in "iu":
        why = f"the times are whole numbers and max_dt is {max_dt:g}; are they in nanoseconds and seconds?"
    else:
        return
    warnings.warn(f"no pair of times matches: {why}", RuntimeWarning, stacklevel=3)


# ---------- alignment ----------

MODES = ("se3", "sim3", "yaw", "none")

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
    if mode not in MODES:
        raise ValueError(f"align: mode {mode!r} is none of {', '.join(MODES)}")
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

def _paired(what, T_ref, T_est):
    """One pose of either would be broadcast against all of the other."""
    if len(T_ref) != len(T_est):
        raise ValueError(f"{what}: the poses are paired one to one, got {len(T_ref)} of the reference and {len(T_est)} of the estimate")


def ate(T_ref, T_est):
    """Absolute trajectory error: per-pose position error (m) after alignment, and its RMSE."""
    _paired("ate", T_ref, T_est)
    e = np.linalg.norm(T_ref[:, :3, 3] - T_est[:, :3, 3], axis=1)
    return e, float(np.sqrt((e ** 2).mean()))


def rpe(T_ref, T_est, delta=1):
    """Relative pose error over a fixed frame gap: E_i = (Q_i^-1 Q_{i+d})^-1 (P_i^-1 P_{i+d}).
    Returns translation errors (m) and rotation errors (rad). Independent of any global alignment."""
    if not delta >= 1:
        raise ValueError(f"rpe: delta is a gap of at least one frame, got {delta}")
    _paired("rpe", T_ref, T_est)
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
    Returns an array of rows (first_frame, L, t_err per metre, r_err in rad per metre), with no row if the path is too short."""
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
    return np.array(rows, float).reshape(-1, 4)


def kitti_score(T_gt, T_est):
    """Mean translation error (fraction of distance) and mean rotation error (rad/m) over all segments, the two
    numbers the devkit writes to stats.txt. Multiply by 100 for percent; by 180/pi * 100 for deg per 100 m."""
    r = kitti_segment_errors(T_gt, T_est)
    if not len(r):
        raise ValueError(f"no segment to score: the path is {path_length(T_gt)[-1]:.1f} m long and the shortest segment is 100 m")
    return r[:, 2].mean(), r[:, 3].mean()
