"""Chapter 02, the reader's lab. Fill in umeyama and rpe below, then run

    python chapters/02-scoring/exercise.py               # your functions
    python chapters/02-scoring/exercise.py --reference   # the book's; must print "all agree"

On KITTI 00 your functions score the damaged copies of validate.py: the half-scale copy under SE(3) alignment (S1),
the copy with 0.01 deg of heading drift per frame (S2) and the copy with one pose moved 5 m (S5). On EuRoC V2_01 they
score the Vicon marker poses against the ground truth before and after the lever-arm correction (S6). Each number is
printed beside the book's. About 3 s.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, pose
from slamfoundry import eval as ev


def umeyama(X, Y, with_scale=True):
    """(c, R, t) minimising the mean of ||y_i - (c R x_i + t)||^2 over point sets X, Y (n, 3); c = 1 without scale."""
    raise NotImplementedError(
        "eq-umeyama: centre both sets; Sxy = Yc^T Xc / n; U, D, Vt = svd(Sxy); S = I, with S[2, 2] = -1 when "
        "det U det Vt < 0; R = U S Vt; c = trace(diag(D) S) / sigma_x^2 (mean squared norm of Xc); t = mu_y - c R mu_x")


def rpe(T_ref, T_est, delta=1):
    """Relative pose error over a gap of delta frames: translation errors (m) and rotation angles (rad), (N - delta,)."""
    raise NotImplementedError(
        "eq-rpe: dQ = inv(Q_i) Q_i+d, dP = inv(P_i) P_i+d, E = inv(dQ) dP, with pose.inv_T on the stacks; return "
        "|E[:, :3, 3]| and the angle of E[:, :3, :3]. Take the angle with pose.rotation_angle: arccos of the trace "
        "loses 1e-9 rad near zero (the S2 entry of the chapter's ledger)")


if "--reference" in sys.argv:
    umeyama, rpe = ev.umeyama, ev.rpe


def align_se3(T_ref, T_est):
    """T_est moved onto T_ref by your umeyama without scale, positions only, as slamfoundry.eval.align does."""
    c, R, t = umeyama(T_est[:, :3, 3], T_ref[:, :3, 3], with_scale=False)
    out = T_est.copy()
    out[:, :3, :3] = R @ T_est[:, :3, :3]
    out[:, :3, 3] = c * T_est[:, :3, 3] @ R.T + t
    return out


T = datasets.kitti_poses("00")

# S1: half scale, rotated and moved; SE(3) cannot absorb the scale
Rs = pose.rotvec_to_R([0.3, -0.2, 1.0])
E1 = T.copy()
E1[:, :3, :3] = Rs @ T[:, :3, :3]
E1[:, :3, 3] = 0.5 * T[:, :3, 3] @ Rs.T + [10.0, -5.0, 2.0]

# S2: 0.01 deg too much turn about the camera's y axis at every step
delta = np.radians(0.01)
dT = pose.inv_T(T[:-1]) @ T[1:]
Ry = pose.rotvec_to_R([0.0, delta, 0.0])
E2 = T.copy()
for k in range(len(dT)):
    step = dT[k].copy()
    step[:3, :3] = Ry @ step[:3, :3]
    E2[k + 1] = E2[k] @ step
_, er2 = rpe(T, E2, 1)

# S5: one pose moved 5 m
E5 = T.copy()
E5[len(T) // 2, :3, 3] += [5.0, 0.0, 0.0]
e5, ate5 = ev.ate(T, align_se3(T, E5))
rt5, _ = rpe(T, E5, 1)

# S6: EuRoC Vicon marker poses against the ground-truth body poses, raw and lever-arm corrected
tg, Tg, _ = datasets.euroc_groundtruth()
tv, Tv, T_BS = datasets.euroc_vicon()
i, j = ev.associate(tg, tv, max_dt=0.0025)
TvB = Tv @ pose.inv_T(T_BS)

ok = compare([
    ("s1_ate_se3_m", f"{ev.ate(T, align_se3(T, E1))[1]:.0f}", 0, 0),
    ("s2_ate_se3_m", f"{ev.ate(T, align_se3(T, E2))[1]:.1f}", 0, 0),
    ("ex_rpe_r_dev_rad", f"{np.abs(er2 - delta).max():.1e}", 0, 1e-9),   # S2's own bound
    ("s5_rmse_m", f"{ate5:.3f}", 0, 0),
    ("s5_median_m", f"{np.median(e5):.4f}", 0, 0),
    ("ex_rpe_t_over_1m", int((rt5 > 1).sum()), 0, 0),
    ("s6_ate_raw_mm", f"{1000 * ev.ate(Tg[i], align_se3(Tg[i], Tv[j]))[1]:.1f}", 0, 0),
    ("s6_ate_cor_mm", f"{1000 * ev.ate(Tg[i], align_se3(Tg[i], TvB[j]))[1]:.1f}", 0, 0),
], __file__)
sys.exit(0 if ok else 1)
