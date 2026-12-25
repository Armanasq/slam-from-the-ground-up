"""Chapter 29, the reader's lab: write the motion-consistency test and its threshold, run RGB-D odometry with them on
walking_xyz frames 0 to 239, and compare your rejection rate and ATE with the book's.

    python chapters/29-dynamic-lifelong/exercise.py              # your functions
    python chapters/29-dynamic-lifelong/exercise.py --reference  # slamfoundry's functions; must print "all agree"
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import dynamic as dy
from slamfoundry import eval as ev

DEPTH_C = dy.DEPTH_C                     # sigma_z = DEPTH_C z^2 (Sturm et al. 2012, pdf p. 5)


def threshold(alpha):
    """eq-dyn-chi2: the value a chi-square variable with two degrees of freedom exceeds with probability alpha."""
    raise NotImplementedError("eq-dyn-chi2: for two degrees of freedom P(x > c) = exp(-c / 2); solve for c")


def mc_d2(u0, z0, s0, u1, s1, T10, K):
    """eq-dyn-pred and eq-dyn-d2 for N pairs: back-project u0 (N, 2) at depth z0 (N,), move it by T10 (frame 0 into
    frame 1), project, and return the squared Mahalanobis norm (N,) of u1 - prediction under
    Sigma = (s0^2 + s1^2) I + sigma_z^2 j j^T, where j is the derivative of the prediction with respect to z0."""
    raise NotImplementedError(
        "eq-dyn-pred: x0 = K^-1 (u0, 1); X1 = z0 R x0 + t; prediction = pi(X1). "
        "eq-dyn-d2: j = f / z1 (R x0 - X1 / z1 (R x0)_z) for the two pixel axes; invert the 2 x 2 Sigma per point. "
        "A finite difference in z0 checks your j")


REFERENCE = "--reference" in sys.argv
if REFERENCE:
    threshold = dy.chi2_threshold

    def mc_d2(u0, z0, s0, u1, s1, T10, K):
        return dy.mc_test(u0, z0, s0, u1, s1, T10, K)[0]
else:
    def _mc_test(u0, z0, s0, u1, s1, T10, K, alpha=0.01):      # rgbd_vo calls this; it now runs your functions
        d2 = mc_d2(u0, z0, s0, u1, s1, T10, K)
        return d2, d2 <= threshold(alpha)
    dy.mc_test = _mc_test

S = dy.tum_sequence("walking_xyz")
N0, N1 = 0, 240                                                   # the chapter's stretch
frames = ((g, d, None) for g, _, d in (dy.tum_frame(S, k) for k in range(N0, N1)))
T, st = dy.rgbd_vo(frames, dy.K_FR3, reject="mc", alpha=0.01, seed=0)
tests = [t for t in st["tests"] if t is not None]
n_t, n_f = sum(len(t[0]) for t in tests), sum((~t[6]).sum() for t in tests)
i_ref, i_est = ev.associate(S["t_gt"], S["t"][N0:N1], 0.02)
G = S["T_gt"][i_ref]
ate = ev.ate(G, ev.align(G, T[i_est], "se3")[0])[1]
rows = [
    ("chi2_99", f"{threshold(0.01):.2f}", 0, 0.005),
    ("ex_tested", n_t, 0.01, 0),
    ("ex_rate_pct", f"{100 * n_f / n_t:.2f}", 0, 0.2),
    ("ex_ate_cm", f"{100 * ate:.2f}", 0, 0.2),
]
compare(rows, __file__)
