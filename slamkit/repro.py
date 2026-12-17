"""Reproducing a reported number (chapter 35): read a trajectory written by ORB-SLAM3, score it the way the paper
says it scored its own runs, and apply a verdict rule that was written down before the runs.

The scorer is slamkit.eval (chapter 02); this module adds only the reader, the per-run score and the verdict.
"""
import numpy as np
from . import eval as ev
from .pose import quat_to_R


def read_orbslam3_euroc(path):
    """A file from ORB-SLAM3's System::SaveTrajectoryEuRoC: one row per tracked frame,
    'stamp_ns tx ty tz qx qy qz qw'. The quaternion is scalar-last (TUM order), unlike EuRoC's own csv, which puts
    w first. Visual-inertial modes write the IMU body pose T_WB; pure visual modes write the left camera T_WC.
    Returns t in seconds and T (N, 4, 4)."""
    d = np.loadtxt(path, ndmin=2)
    if d.shape[1] != 8:
        raise ValueError(f"{path}: expected 8 columns, got {d.shape[1]}")
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, 3] = d[:, 1:4]
    T[:, :3, :3] = [quat_to_R(q) for q in d[:, [7, 4, 5, 6]]]   # x y z w -> w x y z
    return d[:, 0] * 1e-9, T


def score(t_gt, T_gt, t_est, T_est, mode="se3", max_dt=0.01, offset=0.0):
    """ATE RMSE of one run after pairing by time and aligning with `mode` (see slamkit.eval.align).
    Returns a dict: ate (m), pairs, scale (the Sim(3) scale c, also when mode is not sim3), errors, indices."""
    i, j = ev.associate(t_gt, t_est, max_dt, offset)
    A, _ = ev.align(T_gt[i], T_est[j], mode)
    e, rmse = ev.ate(T_gt[i], A)
    c = ev.umeyama(T_est[j, :3, 3], T_gt[i, :3, 3])[0]
    return {"ate": rmse, "pairs": len(i), "scale": c, "errors": e, "i_gt": i, "i_est": j}


def verdict(paper, runs, factor=1.5):
    """The pre-registered rule of chapter 35. `runs` holds one ATE per run, np.inf for a failed run.
    Reproduced when the paper's value lies inside [min, max] of the runs and the median of the runs is within
    `factor` of the paper's value. If the true median of the runs were the paper's value, the chance that all n
    runs fall on one side of it is 2 * 0.5**n (0.002 for n = 10)."""
    r = np.asarray(runs, float)
    med = float(np.median(r))
    inside = bool(r.min() <= paper <= r.max())
    close = bool(np.isfinite(med) and paper / factor <= med <= paper * factor)
    return {"median": med, "min": float(r.min()), "max": float(r.max()), "inside": inside, "close": close,
            "reproduced": inside and close}
