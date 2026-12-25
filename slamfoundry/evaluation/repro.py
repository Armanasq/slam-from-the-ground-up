"""Reproducing a reported number (chapter 35): read a trajectory written by ORB-SLAM3, score it the way the paper
says it scored its own runs, and apply a verdict rule that was written down before the runs.

The scorer is slamfoundry.eval (chapter 02); this module adds only the reader, the per-run score and the verdict.
"""
from functools import lru_cache

import numpy as np
from . import eval as ev
from ..core.pose import quat_to_R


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
    """ATE RMSE of one run after pairing by time and aligning with `mode` (see slamfoundry.eval.align).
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


@lru_cache
def median_variance(n):
    """Variance of the median of n standard normal draws, from 200 000 simulated sets (to about 0.5 %)."""
    return float(np.median(np.random.default_rng(0).normal(size=(200_000, n)), axis=1).var())


def compare(paper, runs, n_paper=10, factor=1.5, level=0.05):
    """How many times larger is our error than the paper's, q, when the paper gives only the median of its n_paper runs? The estimate
    is median(runs) / paper, and it scatters because both medians do. If the logarithm of the error is Gaussian, log q has the
    standard deviation s sqrt(v(n) + v(n_paper)), with s that of log(runs) and v = median_variance. s comes from n runs, so the bounds
    use Student's t with n - 1 degrees of freedom. Runs that fall into groups break the formula, because their median can jump the
    gap; so both medians are also drawn 2000 times from our own runs, and the wider bounds count. Each is wrong with probability `level`,
    about. The answer is 'reproduced' if q is
    below `factor`, else 'worse' if q is above 1, else 'cannot tell'. A failed run (np.inf) has no logarithm: the answer is then
    'worse' if the median is infinite, else 'cannot tell'."""
    from scipy.stats import norm, t
    x = np.asarray(runs, float)
    if len(x) < 3 or not paper > 0 or not (x > 0).all():
        raise ValueError("compare needs at least three positive errors and a positive value from the paper")
    q = float(np.median(x) / paper)
    if np.isinf(x).any():
        return {"q": q, "low": 0.0, "high": np.inf, "answer": "worse" if np.isinf(q) else "cannot tell"}
    n, y, g = len(x), np.log(x), np.random.default_rng(0)
    t_n = t.ppf(1 - level, n - 1)
    v = median_variance(n) + median_variance(n_paper)
    half = t_n * np.std(y, ddof=1) * np.sqrt(v)         # eq-repro-q
    ours = np.median(g.choice(y, (2000, n)), axis=1)
    theirs = np.median(g.choice(y, (2000, n_paper)), axis=1)
    down, up = np.quantile(ours - theirs, [level, 1 - level])
    small = t_n / norm.ppf(1 - level) * np.sqrt(n / (n - 1))
    low = float(q * np.exp(-max(half, small * up)))
    high = float(q * np.exp(max(half, -small * down)))
    return {"q": q, "low": low, "high": high, "answer": "reproduced" if high < factor else "worse" if low > 1 else "cannot tell"}
