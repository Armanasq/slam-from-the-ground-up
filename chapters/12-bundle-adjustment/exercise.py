"""Chapter 12, the reader's lab. Fill in the two functions, then run:

    python chapters/12-bundle-adjustment/exercise.py               # your functions
    python chapters/12-bundle-adjustment/exercise.py --reference   # slamfoundry's, which must print "all agree"

It builds the book's fixed synthetic scene (slamfoundry.ba.synthetic_scene(n_cams=6, n_pts=100, seed=3): six cameras on
an arc around a cube of points, 1 px noise, cameras 0 and 1 held at the truth), puts your residual Jacobian and your
Schur solve inside slamfoundry.ba's Levenberg-Marquardt, and prints your numbers beside the book's (results.json).
Under a second.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import ba, lie
from slamfoundry.camera import project, project_jacobian


def pinhole_blocks(T, X, K, z, b=None, jac=True):
    """Reprojection residuals of N observations, one camera pose and one world point each (monocular: b is None).
    T (N, 4, 4) camera poses T_CW, X (N, 3) world points, K (3, 3), z (N, 2) measured pixels.
    r = project(X_c, K) - z with X_c = R X + t. With jac=False return r (N, 2) only. Otherwise return
    (r, Jc, Jp): Jc (N, 2, 6) = d r / d(rho, theta) for the right perturbation T Exp(rho, theta) (slamfoundry.lie.exp_se3),
    Jp (N, 2, 3) = d r / d X. project_jacobian(X_c, K) is d project / d X_c (N, 2, 3); lie.hat(X) is (N, 3, 3)."""
    raise NotImplementedError("eq-ba-jac: chain d project / d X_c with d X_c / d(rho, theta) = [R, -R hat(X)]")


def schur_solve(U, V, W, ci, pj, gc, gp, free):
    """Solve the normal equations [[H_cc, H_cp], [H_pc, H_pp]] (dc, dp) = -(gc, gp) by eliminating the points.
    U (C, 6, 6) camera blocks, V (P, 3, 3) point blocks, W (m, 6, 3) the block of observation m, which sits at
    camera ci[m], point pj[m] (several observations of one pair add), gc (C, 6), gp (P, 3). free (6C,) bool: the
    camera coordinates not held; held ones stay 0. Return dc (6C,) and dp (3P,).
    1. S = H_cc - H_cp V^-1 H_pc and rhs = -gc + H_cp V^-1 gp (both summed over observations, a 3x3 inverse each)
    2. dc[free] = solve(S[free, free], rhs[free])
    3. dp_j = V_j^-1 (-gp_j - sum over observations of j of W_m^T dc_ci[m])"""
    raise NotImplementedError("eq-ba-schur and eq-ba-back")


if "--reference" in sys.argv:
    pinhole_blocks, schur_solve = ba.pinhole_blocks, ba.schur_solve
ba.pinhole_blocks, ba.schur_solve = pinhole_blocks, schur_solve     # BA.blocks and ba.solve call these by name

ex = ba.synthetic_scene(n_cams=6, n_pts=100, seed=3)
p, s0 = ex["prob"], ex["init"]
_, Jc, Jp = p.blocks(s0)
U, V, W, gc, gp = ba.normal_blocks(p, s0)
dc, dp = ba.schur_solve(U, V, W, p.ci, p.pj, gc, gp, ba.free_mask(6, 6, [0, 1]))
s1, h = ba.solve(p, s0, fixed=[0, 1])

ok = compare([
    ("ex_jac_abs_sum", f"{np.abs(Jc).sum() + np.abs(Jp).sum():.6e}", 1e-9, 0),
    ("ex_gn_step_norm", f"{np.linalg.norm(np.r_[dc, dp]):.6e}", 1e-6, 0),
    ("ex_cost", f"{h['cost'][-1]:.6e}", 1e-6, 0),
    ("ex_iters", len(h["cost"]) - 1, 0, 1),
    ("ex_pt_rms_mm", f"{1000 * np.sqrt(((s1.X - ex['truth'].X) ** 2).sum(1).mean()):.4f}", 1e-4, 0),
], __file__)
sys.exit(0 if ok else 1)
