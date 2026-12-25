"""Chapter 03, the reader's lab. Fill in exp_so3, log_so3 and jr_so3 below, then run

    set -a; source .env.local; set +a
    python chapters/03-lie-groups/exercise.py               # your functions
    python chapters/03-lie-groups/exercise.py --reference   # the book's; must print "all agree"

Your functions are checked three ways: your J_r against central differences built from your own exp and log, your
exp and log on every relative rotation of KITTI 00, and the 95 % coverage of the tangent Gaussian at 10 mrad of heading
noise per frame, where your log turns the Monte Carlo end poses into tangent vectors. The simulation itself uses
slamfoundry's batched exp_se3, so that it runs in seconds; the seed is the book's, so the samples are the book's.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # 4000 stacked 4x4 products: 20x faster on one thread
import sys
from functools import reduce
from pathlib import Path
import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, lie, pose

hat, vee = lie.hat, lie.vee      # hat(w) @ v == cross(w, v); vee is its inverse


def exp_so3(w):
    """Rotation vector (3,) to rotation matrix: I + sin(th)/th K + (1 - cos th)/th^2 K^2, with K = hat(w), th = |w|."""
    raise NotImplementedError("eq-exp-so3: both coefficients are 0/0 at th = 0; below a small angle use "
                              "their Taylor series 1 - th^2/6 and 1/2 - th^2/24")


def log_so3(R):
    """Rotation matrix to rotation vector, angle in [0, pi]."""
    raise NotImplementedError("eq-log-so3: th = atan2(|vee(R - R^T)| / 2, (trace R - 1) / 2). For th < pi/2 the "
                              "vector is vee(R - R^T) / 2 * th / sin th. Beyond, take the axis from the largest "
                              "column of (R + R^T)/2 - cos(th) I and its sign from vee(R - R^T)")


def jr_so3(w):
    """Right Jacobian of SO(3): I - (1 - cos th)/th^2 K + (th - sin th)/th^3 K^2."""
    raise NotImplementedError("eq-jr-so3: same small-angle care as exp_so3; the second series is 1/6 - th^2/120")


if "--reference" in sys.argv:
    exp_so3, log_so3, jr_so3 = lie.exp_so3, lie.log_so3, lie.jr_so3


def log_se3(T):
    """eq-log-se3 built on your log_so3."""
    w = log_so3(T[:3, :3])
    return np.concatenate([lie.jl_inv_so3(w) @ T[:3, 3], w])


# 1. your J_r against central differences that use your exp and log (right perturbation)
W = np.random.default_rng(7).normal(size=(20, 3))
jr_err = max(np.abs(jr_so3(w) - lie.numdiff(exp_so3, w, lambda a, d: a + d,
                                             lambda B, A: log_so3(A.T @ B), 3)).max() for w in W)

# 2. every relative rotation of KITTI 00
T = datasets.kitti_poses("00")
dT = pose.inv_T(T[:-1]) @ T[1:]
logs = [log_so3(r) for r in dT[:, :3, :3]]
turn = np.degrees(sum(np.linalg.norm(x) for x in logs))
rt = max(np.abs(exp_so3(x) - r).max() for x, r in zip(logs, dT[:, :3, :3]))

# 3. coverage of the 95 % tangent region at 10 mrad per frame (validate.py's level, seed and sample count)
s_r, N = 10, 4000
Q = np.diag([0.02**2] * 3 + [0.0, (s_r * 1e-3) ** 2, 0.0])
S3 = lie.propagate_cov(dT, Q)[np.ix_([0, 2, 4], [0, 2, 4])]
Tm = lie.sample_end_poses(T[0], dT, Q, N, np.random.default_rng(1000 + int(10 * s_r)))
Tn_inv = pose.inv_T(reduce(np.matmul, dT, T[0]))
d = np.array([log_se3(Tn_inv @ X) for X in Tm])[:, [0, 2, 4]]
cov = np.mean(np.einsum("ni,ij,nj->n", d, np.linalg.inv(S3), d) <= chi2.ppf(0.95, 3))

ok = compare([
    ("ex_jr_fd_max", f"{jr_err:.1e}", 0, 1e-7),
    ("ex_total_turn_deg", f"{turn:.3f}", 1e-6, 0),
    ("ex_roundtrip_max", f"{rt:.1e}", 0, 1e-12),
    ("cov_t_10", f"{cov:.3f}", 0, 0.001),
], __file__)
sys.exit(0 if ok else 1)
