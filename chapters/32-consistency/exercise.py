"""Chapter 32, the reader's lab. Fill in band and cov_from_factor below, then run

    python chapters/32-consistency/exercise.py               # your functions
    python chapters/32-consistency/exercise.py --reference   # the book's; must print "all agree"

Your band is printed for the hand example (3 runs of a 2-dimensional error) and for the simulator's test (32 runs,
velocity, 3 dof). Your covariance recovery then runs on the linear position graph of the lab (KITTI 00's keyframes
with known rotations), and the variance of the last keyframe's x coordinate is printed beside the book's. A few seconds.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import consistency as cs, datasets, opt


def band(n, d, p=0.95):
    """Two-sided band of probability p on the mean of n independent NEES values of dimension d."""
    raise NotImplementedError("eq-nees-band: the SUM of n NEES values is chi2 with n*d degrees of freedom; "
                              "take chi2.ppf at (1-p)/2 and 1-(1-p)/2, then divide by n")


def cov_from_factor(R):
    """Entries of (R^T R)^-1 on the pattern of the sparse upper-triangular R; NaN elsewhere."""
    raise NotImplementedError(
        "eq-cov-recursion: R = R.tocsr(); S = NaN array n x n; for i from n-1 down to 0: J = columns > i where row i "
        "is nonzero, r = those values, rii = R[i, i]; off = -(r @ S[J][:, J]) / rii; S[i, J] = S[J, i] = off; "
        "S[i, i] = (1/rii - r @ off) / rii (with J empty, S[i, i] = 1/rii^2)")


if "--reference" in sys.argv:
    band, cov_from_factor = cs.band, cs.cov_from_factor

# 1. the hand example: three runs of a 2-dimensional error, and the simulator's 32 runs of velocity
lo3, hi3 = band(3, 2)
print(f"band for 3 runs, 2 dof: [{lo3:.4f}, {hi3:.4f}]   (by hand: [0.4124, 4.816])")
lo32, hi32 = band(32, 3)

# 2. the linear position graph of the lab: odometry sigma 0.05 m, loops 0.1 m, keyframe 0 held by a 1 mm prior
G = opt.kitti_pose_graph(datasets.kitti_poses("00"), seed=0)
nk = len(G["X"])
pairs = [(k, k + 1) for k in range(nk - 1)] + list(G["loops"])
w = np.array([1 / 0.05 ** 2] * (nk - 1) + [1 / 0.1 ** 2] * len(G["loops"]))
Lw = np.zeros((nk, nk))
for (i, j), wi in zip(pairs, w):
    Lw[i, i] += wi; Lw[j, j] += wi; Lw[i, j] -= wi; Lw[j, i] -= wi
Lw[0, 0] += 1e6
H = sp.csc_matrix(np.kron(Lw, np.eye(3)))           # SLAM Handbook eq. 6.52, with the prior in place of the anchor
Rf, order = cs.sqrt_factor(H)
S = cov_from_factor(Rf)
pos = np.empty_like(order)
pos[order] = np.arange(len(order))
v = S[pos[3 * nk - 3], pos[3 * nk - 3]]
print(f"entries recovered: {np.isfinite(S).sum()} of {S.size}")

ok = compare([
    ("ex_band32_lo", f"{lo32:.6f}", 1e-6, 0),
    ("ex_band32_hi", f"{hi32:.6f}", 1e-6, 0),
    ("ex_last_var_x", f"{v:.9e}", 1e-8, 0),
], __file__)
sys.exit(0 if ok else 1)
