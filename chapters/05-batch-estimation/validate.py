"""Chapter 05 lab: least squares on manifolds, checked against scipy and GTSAM, on Gao's curve and on a KITTI 00 pose
graph.

Criteria, written before the first run (2026-12-17).
Answerability, before building (A0): a variance estimated from N = 1000 draws has a relative standard error of
sqrt(2/999) = 0.045, so a ratio of Monte Carlo to predicted variance can be told apart from 1 only outside
[0.866, 1.134] (3 SE); a 95 % coverage has SE sqrt(0.95 * 0.05 / 1000) = 0.0069, so only deviations beyond 0.021 are
detectable; the mean NEES of a d-dimensional error has SE sqrt(2d/1000) (6 dof: +-0.33 at 3 SE; 2 dof: +-0.19). The
pose graph's first-order error is expected far below these bounds (its heading spread at the end is about 0.002 rad x
sqrt(454) = 0.04 rad before loop closures), so V1 and V2 can only confirm agreement to within them. The bearing case
is built to be detectable: with two bearings from a 2 m baseline to a point 20 m away, sigma_R / R ~ sqrt(2) R
sigma_theta / b = 14 sigma_theta, i.e. 1.4 % at 1 mrad (linear) and 28 % at 20 mrad (strongly nonlinear).

Curve fit, Gao's problem [@gao2021slam, pdf pp. 128 and 132]: y = exp(a x^2 + b x + c) + w, (a, b, c) = (1, 2, 1), x_i = i/100,
i = 0..99, sigma = 1, start (2, -1, 5); seed 1.
  C1 slamfoundry GN and LM reach scipy.optimize.least_squares (MINPACK 'lm', tolerances 1e-15): max |difference| /
     max |theta| <= 1e-8 for both
  C2 sigma^2 (J^T J)^-1 at the truth against the covariance of 1000 Monte Carlo fits: all three variance ratios in
     [0.866, 1.134]
Two-parameter surface (a, b) with c held at its fitted value; 41 x 41 starts on a in [-9, 11], b in [-8, 12].
"Converged" means within 1e-6 of the minimiser; GN gets 100 iterations, LM 200; LM uses tau = 1e-3, diag(H) scaling.
  F1 GN fails to converge from at least 10 % of the starts
  F2 LM (Nielsen's update) converges from at least 95 % of the starts where GN fails
  D1 Nielsen's update converges from at least as many starts as Marquardt's x10 rule, and its median iteration count
     over the starts where both converge is not larger
  The start shown in the failure figure and the video: of the starts where GN fails and LM converges, the one nearest
  the minimiser.
Pose graph, KITTI 00: keyframes every 10th frame (smoke: first 2500 frames), odometry noise 0.05 m and 0.002 rad per
axis, loop closures (opt.kitti_pose_graph: revisits within 5 m, at least 50 keyframes apart) 0.1 m and 0.005 rad;
seed 0; start from dead reckoning; gauge fixed by holding keyframe 0 at the truth unless stated.
  G1 the same graph with a prior on keyframe 0 (sigma 1e-3 on all six axes) in slamfoundry LM and in GTSAM 4.2
     LevenbergMarquardtOptimizer: positions agree within 1e-6 m, rotations within 1e-8 rad, costs within 1e-12
     relative
  G2 GTSAM Marginals at slamfoundry's solution against slamfoundry's inverse-Hessian blocks (tangent order swapped with
     GTSAM_PERM): relative Frobenius difference <= 1e-6 for every keyframe
  S1 the information matrix has exactly 3N - 2 + 2L non-zero 6x6 blocks (N keyframes, L loop closures), hand count
  S2 one linear solve at the start, timed for keyframe strides 20, 10, 5, 2, 1: sparse (SuperLU, minimum degree)
     and dense (Cholesky) solutions agree within 1e-8 relative; the fitted log-log exponent of time against size is
     at least 2 for dense and at most 1.5 for sparse; sparse is at least 10x faster at the largest size both run
  K1 with no prior and nothing fixed the Hessian has exactly 6 eigenvalues below 1e-10 lambda_max and the 7th is at
     least 1e3 times the 6th; with keyframe 0 fixed it has none below 1e-10 lambda_max
  K2 LM with no prior and nothing fixed reaches the cost of the fixed-gauge solution within 1e-9 relative, and its
     poses equal the fixed-gauge poses after one rigid transform within 1e-5 m
  K3 the covariance of the relative pose between keyframes 1 and N-2 is the same (1e-6 relative Frobenius) with
     keyframe 0 fixed and with keyframe N-1 fixed, while the position standard deviation of keyframe 1 differs between
     the two gauges by at least a factor of 2
  V1 1000 Monte Carlo draws of all measurement noise, each solved by GN from the truth: for the last keyframe and the
     keyframe with the largest predicted position sigma, all six ratios of Monte Carlo to inverse-Hessian variance
     (at the truth) lie in [0.866, 1.134]
  V2 same draws: the fraction of errors inside the 95 % region of each draw's own reported covariance is within
     0.95 +- 0.021 and the mean NEES within 6 +- 0.33, at both keyframes
Added on 2026-12-22 (review 05, open 1), written before it was run:
  V5 the graph of V1, 1000 new draws whose odometry noise keeps its standard deviations but takes 5 % of its variance
     from a bias common to the whole run. The independent answer is the first-order covariance of a least-squares
     estimate whose weights are wrong, H^-1 J^T Sigma J H^-1 (eq-cov-sandwich), computed at the truth. At V1's two
     keyframes: the ratios of Monte Carlo to that covariance lie in [0.866, 1.134]; the coverage of the 95 % region the
     solver reports is within 3 binomial standard errors of the coverage a Gaussian with that covariance would have;
     twice the converged cost has the mean trace((I - J H^-1 J^T) Sigma) within 3 standard errors. The same at 50 %
     is reported without a check, since its errors are larger than V1 showed to be linear
Bearing-only point from two observers at (-1, 0) and (1, 0), point at (0, 20), 1000 draws, LM from the truth:
  V3 sigma_theta = 1 mrad: coverage within 0.95 +- 0.021 and both variance ratios (range and cross-range directions
     of the predicted covariance) in [0.866, 1.134]
  V4 sigma_theta = 20 mrad: the inverse Hessian is detectably wrong: coverage outside 0.95 +- 0.021 or the
     range-direction variance ratio outside [0.866, 1.134]
Robust kernels, scale c = sqrt(chi2_6(0.95)) = 3.55 for all three, on the pose graph:
  R1 one false loop closure (Z = identity between keyframe N/2 and the keyframe 50 m from it that is closest to 50 m
     away and at least 50 keyframes earlier): ATE (positions, no alignment, gauge fixed) of L2 is more than 5x the
     clean L2 ATE; Cauchy and Geman-McClure are within 1.2x the clean L2 ATE; Huber is below L2
  R2 the same problems in GTSAM with its Huber, Cauchy and GemanMcClure noise models (prior on keyframe 0 as in G1)
     reach the same poses as slamfoundry's IRLS within 1e-5 m
  R3 an extra loop closure on a true revisit pair with its translation offset by m = 5, 10, 20, 50 m (u = 50 to 500):
     the largest shift of any keyframe from the clean solution of the same kernel follows the kernel's influence
     psi(u) = u w(u) at large u; fitted log-log slope against m: Huber 0 +- 0.15, Cauchy -1 +- 0.15,
     Geman-McClure -3 +- 0.3
Post hoc checks, added 2026-12-17 after the first smoke run failed G1, G2 and R2, written before they were run (see
ledger.md). A test found that GTSAM 4.2's BetweenFactorPose3 Jacobian is (-Ad, I) without Jr^-1(r); these checks test
that explanation and leave G1, G2 and R2 as written:
  G1b (post hoc) GTSAM's answer is not stationary for the exact cost: its largest exact gradient entry exceeds 1e-6, its
      cost exceeds slamfoundry's, and slamfoundry LM started from GTSAM's answer reaches slamfoundry's answer within 1e-6 m
  G2b (post hoc) GTSAM Marginals equal the inverse of slamfoundry's Hessian built with GTSAM's Jacobian (exact=False):
      relative Frobenius difference <= 1e-6 for every keyframe
  R2b (post hoc) for each robust kernel, slamfoundry LM started from GTSAM's answer reaches slamfoundry's own answer within
      1e-5 m at a cost no higher than GTSAM's
R3 harness change after the first smoke run (ledger.md): the solves had a 300-iteration cap, and a test showed Huber's
IRLS still creeping (contraction about 0.99 per iteration) when it hit the cap, so the shift was not the shift at the
solution the criterion names. The cap is now 5000 and R3 also reports whether every solve converged; the criterion
and its bands are unchanged.
Registered after the decision of 2026-12-20 (G1, G2, R2 are findings about GTSAM's BetweenFactor Jacobian;
D1 and G1b retired; R1 stays open):
  D1r (registered after the decision of 2026-12-20) the comparison the source makes: Madsen et al. 2004, pdf
     p. 8 (book pp. 13 to 14), say Nielsen's update (2.21) "in general outperforms" Marquardt's rule (2.20) (x2 when
     the gain ratio is below 0.25, divide by 3 above 0.75), not the x10 rule D1 used. Both rules run inside the same
     LM, Madsen's Algorithm 3.16 written out here (D = I, mu_0 = 1e-3 max a_ii, eps1 = 1e-10, eps2 = 1e-12, kmax
     200), so only the update differs. Held-out data: the curve redrawn with noise seed 2 (D1 used seed 1), c held at
     that fit's value, and 40 x 40 starts half a cell off D1's grid (a from -8.75 to 10.75, b from -7.75 to 11.75).
     Pass if Nielsen converges (within 1e-6 of the minimiser) from at least as many starts as (2.20), and its median
     iteration count over the starts where both converge is not larger
  G1br (registered after the decision of 2026-12-20) on the pose graph redrawn with noise seed 1 (G1b used seed
     0): GTSAM's LM answer has an exact gradient above 1e-5 and a cost above slamfoundry's by more than 1e-12 relative,
     and slamfoundry LM started from GTSAM's answer stops with an exact gradient below 1e-5 and a cost within 1e-12
     relative of slamfoundry's answer from dead reckoning. Derivation: slamfoundry LM stops by rounding with gradients up to
     3.4e-6 (ledger, t_g1b.py), so 1e-5 is above that floor; the last step it cannot take predicts a decrease of
     about 1e-13 on a cost of 28.5 (3e-15 relative), so 1e-12 relative is above the cost's rounding. Positions are
     not compared, because the cost is flat to rounding over about 1e-6 m
R1 harness fix after the decision (2026-12-20): the code took keyframe N/2 and the earlier keyframe closest to
50 m from it, which on the full graph is 126 m away (no keyframe 50 or more earlier comes within 126 m of keyframe
227). It now takes the first keyframe from N/2 on that has a keyframe at least 50 earlier within 1 m of 50 m, as the
criterion says. R1's thresholds are unchanged.
Smoke (--smoke): KITTI cut to the first 2500 frames (250 keyframes, 2 loop closures); every Monte Carlo keeps 1000
draws, the grid keeps 41 x 41 starts, and every check is unchanged.
Run: python chapters/05-batch-estimation/validate.py [--smoke]
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # many small products; also makes the dense timing one-thread
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import gtsam
from scipy.optimize import least_squares
from scipy.sparse.linalg import splu
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, lie, opt
from slamfoundry.pose import inv_T

R = Results(__file__)
HERE = Path(__file__).resolve().parent
P = lie.GTSAM_PERM
NMC = 1000
lo3, hi3 = 1 - 3 * np.sqrt(2 / (NMC - 1)), 1 + 3 * np.sqrt(2 / (NMC - 1))
cov_band = 3 * np.sqrt(0.95 * 0.05 / NMC)
R["mc_n"], R["ratio_lo"], R["ratio_hi"], R["cov_band"] = NMC, f"{lo3:.3f}", f"{hi3:.3f}", f"{cov_band:.3f}"


def ratios_in(r):
    return bool(np.all((r >= lo3) & (r <= hi3)))


# ================= curve fit (Gao) =================
th_true, th0, sig_c = np.array([1.0, 2.0, 1.0]), np.array([2.0, -1.0, 5.0]), 1.0
xc = np.arange(100) / 100.0
V = np.stack([xc**2, xc, np.ones_like(xc)], 1)


def curve(th, y, cols=slice(None), fixed=None):
    """Whitened residual (model - y) / sigma and its Jacobian; th may hold only some of (a, b, c)."""
    def full(t):
        f = np.array(fixed, float).copy() if fixed is not None else np.zeros(3)
        f[cols] = t
        return f

    def res(t):
        e = V @ full(t)
        if e.max() > 300:                               # exp would overflow: report an infinite cost, no warning
            return np.full(len(y), np.inf)
        return (np.exp(e) - y) / sig_c

    def jac(t):
        return (np.exp(V @ full(t)) / sig_c)[:, None] * V[:, cols]
    return opt.VectorProblem(res, jac)


rng = np.random.default_rng(1)
yc = np.exp(V @ th_true) + sig_c * rng.standard_normal(len(xc))
prob3 = curve(None, yc)
th_gn, h_gn = opt.solve(prob3, th0, method="gn", max_iter=100, g_tol=1e-12)
th_lm, h_lm = opt.solve(prob3, th0, method="lm", max_iter=200, g_tol=1e-12)
sci = least_squares(prob3.residual_fn, th0, jac=prob3.jacobian, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15)
d_gn, d_lm = np.abs(th_gn - sci.x).max() / np.abs(sci.x).max(), np.abs(th_lm - sci.x).max() / np.abs(sci.x).max()
R.check("C1 curve fit equals scipy least_squares", d_gn <= 1e-8 and d_lm <= 1e-8,
        f"GN {th_gn.round(6).tolist()} ({len(h_gn['cost']) - 1} it), LM {len(h_lm['cost']) - 1} it, "
        f"scipy {sci.x.round(6).tolist()} ({sci.nfev} evals); rel. difference GN {d_gn:.1e}, LM {d_lm:.1e}")
R["c_a"], R["c_b"], R["c_c"] = (f"{v:.4f}" for v in sci.x)
R["c_gn_it"], R["c_lm_it"], R["c_scipy_nfev"] = len(h_gn["cost"]) - 1, len(h_lm["cost"]) - 1, sci.nfev
R["c_cost"] = f"{2 * h_lm['cost'][-1]:.3f}"                # Gao prints the sum of squares, without the 1/2
R["c_diff"] = f"{max(d_gn, d_lm):.0e}"
Jt = prob3.jacobian(th_true)
Sc = np.linalg.inv(Jt.T @ Jt)
mc = []
for k in range(NMC):
    yk = np.exp(V @ th_true) + sig_c * np.random.default_rng(100 + k).standard_normal(len(xc))
    mc.append(opt.solve(curve(None, yk), th_true, method="lm", g_tol=1e-12)[0])
mc = np.array(mc)
rc = np.diag(np.cov(mc.T)) / np.diag(Sc)
R.check("C2 curve-fit covariance equals Monte Carlo", ratios_in(rc), f"variance ratios MC / (J^T J)^-1: {rc.round(3).tolist()}")
R["c_ratio_min"], R["c_ratio_max"] = f"{rc.min():.3f}", f"{rc.max():.3f}"
R["c_sig"] = ", ".join(f"{s:.3f}" for s in np.sqrt(np.diag(Sc)))

# ================= GN against LM on a 2D surface =================
c_fix = sci.x[2]
prob2 = curve(None, yc, cols=slice(0, 2), fixed=[0, 0, c_fix])
ab_star = sci.x[:2]
ga, gb = np.linspace(-9, 11, 41), np.linspace(-8, 12, 41)


def run(start, method, update="nielsen", keep=False):
    """Solve from start; return (converged, iterations, accepted path, costs)."""
    x, h = opt.solve(prob2, np.array(start, float), method=method, update=update,
                     max_iter=100 if method == "gn" else 200, g_tol=1e-12, keep_path=keep)
    ok = bool(np.all(np.isfinite(x)) and np.linalg.norm(x - ab_star) < 1e-6)
    return ok, len(h["cost"]) - 1, np.array(h["x"]) if keep else None, np.array(h["cost"])


grid = {}
for name, m, u in [("gn", "gn", "nielsen"), ("lm", "lm", "nielsen"), ("lm10", "lm", "marquardt")]:
    ok = np.zeros((41, 41), bool)
    its = np.zeros((41, 41), int)
    for i, a in enumerate(ga):
        for j, b in enumerate(gb):
            ok[i, j], its[i, j], _, _ = run((a, b), m, u)
    grid[name] = (ok, its)
gn_fail = ~grid["gn"][0]
frac_fail = gn_fail.mean()
lm_rescue = grid["lm"][0][gn_fail].mean() if gn_fail.any() else np.nan
R.check("F1 GN fails from at least 10 % of the starts", frac_fail >= 0.10,
        f"GN fails from {gn_fail.sum()} of 1681 starts ({100 * frac_fail:.1f} %)")
R.check("F2 LM converges where GN fails", lm_rescue >= 0.95,
        f"LM (Nielsen) converges from {100 * lm_rescue:.1f} % of them; LM fails from {(~grid['lm'][0]).sum()} starts in all")
both = grid["lm"][0] & grid["lm10"][0]
med_n, med_10 = np.median(grid["lm"][1][both]), np.median(grid["lm10"][1][both])
R.check("D1 Nielsen's damping update against Marquardt's x10",
        grid["lm"][0].sum() >= grid["lm10"][0].sum() and med_n <= med_10,
        f"converged: Nielsen {grid['lm'][0].sum()}, x10 {grid['lm10'][0].sum()}; median iterations {med_n:.0f} and {med_10:.0f}")
# D1 diagnosis (added after D1 failed, ledger.md): split each run at the first iterate within 1e-3 of the minimiser
split = {}
for u in ("nielsen", "marquardt"):
    o_, e_, m_ = [], [], []
    for a in ga:
        for b in gb:
            x_, h_ = opt.solve(prob2, np.array([a, b]), method="lm", update=u, max_iter=200, g_tol=1e-12, keep_path=True)
            dd = np.linalg.norm(np.array(h_["x"]) - ab_star, axis=1)
            k_ = int(np.argmax(dd < 1e-3))
            o_.append(k_); e_.append(len(dd) - 1 - k_); m_.append(h_["mu"][k_ - 1] if k_ > 0 else np.nan)
    split[u] = (np.median(o_), np.median(e_), np.nanmedian(m_))
R["d_open_nielsen"], R["d_open_x10"] = f"{split['nielsen'][0]:.0f}", f"{split['marquardt'][0]:.0f}"
R["d_end_nielsen"], R["d_end_x10"] = f"{split['nielsen'][1]:.0f}", f"{split['marquardt'][1]:.0f}"
R["d_mu_nielsen"], R["d_mu_x10"] = f"{split['nielsen'][2]:.0e}", f"{split['marquardt'][2]:.0e}"
print(f"D1 split at 1e-3: Nielsen {split['nielsen']}, x10 {split['marquardt']} (iterations before, after, mu on entry)")
R["f_gn_fail_pct"], R["f_gn_fail_n"] = f"{100 * frac_fail:.0f}", int(gn_fail.sum())
R["f_lm_rescue_pct"], R["f_lm_fail_n"] = f"{100 * lm_rescue:.1f}", int((~grid["lm"][0]).sum())
R["d_conv_nielsen"], R["d_conv_x10"] = int(grid["lm"][0].sum()), int(grid["lm10"][0].sum())
R["d_med_nielsen"], R["d_med_x10"] = f"{med_n:.0f}", f"{med_10:.0f}"
R["d_med_gn"] = f"{np.median(grid['gn'][1][grid['gn'][0]]):.0f}"


# ---- D1r (registered after the decision of 2026-12-20): Nielsen (2.21) against Marquardt's (2.20) ----
def lm_madsen(prob, x, rule, tau=1e-3, e1=1e-10, e2=1e-12, kmax=200):
    """Madsen et al. 2004, Algorithm 3.16 (pdf p. 14), with the damping update (2.21) 'nielsen' or (2.20) 'marquardt'."""
    def state(x):
        f = prob.residual_fn(x)
        J = prob.jacobian(x)
        return f, J.T @ J, J.T @ f
    f, A, g = state(x)
    k, nu, mu = 0, 2.0, tau * A.diagonal().max()
    found = np.abs(g).max() <= e1
    while not found and k < kmax:
        k += 1
        h = np.linalg.solve(A + mu * np.eye(len(x)), -g)
        if np.linalg.norm(h) <= e2 * (np.linalg.norm(x) + e2):
            break
        fn = prob.residual_fn(x + h)
        rho = (f @ f - fn @ fn) / (h @ (mu * h - g)) if np.all(np.isfinite(fn)) else -1.0
        if rho > 0:
            x = x + h
            f, A, g = state(x)
            found = np.abs(g).max() <= e1
            if rule == "nielsen":
                mu, nu = mu * max(1 / 3, 1 - (2 * rho - 1) ** 3), 2.0
            elif rho < 0.25:
                mu *= 2
            elif rho > 0.75:
                mu /= 3
        elif rule == "nielsen":
            mu, nu = mu * nu, 2 * nu
        else:
            mu *= 2
    return x, k


yc2 = np.exp(V @ th_true) + sig_c * np.random.default_rng(2).standard_normal(len(xc))
sci2 = least_squares(curve(None, yc2).residual_fn, th0, jac=curve(None, yc2).jacobian, method="lm",
                     xtol=1e-15, ftol=1e-15, gtol=1e-15)
prob2r = curve(None, yc2, cols=slice(0, 2), fixed=[0, 0, sci2.x[2]])
ab2 = least_squares(prob2r.residual_fn, sci2.x[:2], jac=prob2r.jacobian, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15).x
d1r = {}
for rule in ("nielsen", "marquardt"):
    ok_, it_ = [], []
    for a in np.arange(-8.75, 10.76, 0.5):
        for b in np.arange(-7.75, 11.76, 0.5):
            xr_, kr_ = lm_madsen(prob2r, np.array([a, b]), rule)
            ok_.append(bool(np.all(np.isfinite(xr_)) and np.linalg.norm(xr_ - ab2) < 1e-6))
            it_.append(kr_)
    d1r[rule] = (np.array(ok_), np.array(it_))
both_r = d1r["nielsen"][0] & d1r["marquardt"][0]
mn_r, mm_r = np.median(d1r["nielsen"][1][both_r]), np.median(d1r["marquardt"][1][both_r])
R.check("D1r (registered after the decision of 2026-12-20) Nielsen's update against Marquardt's (2.20)",
        d1r["nielsen"][0].sum() >= d1r["marquardt"][0].sum() and mn_r <= mm_r,
        f"{len(both_r)} starts: converged Nielsen {d1r['nielsen'][0].sum()}, (2.20) {d1r['marquardt'][0].sum()}; "
        f"median iterations {mn_r:.0f} and {mm_r:.0f}")
R["d1r_conv_nielsen"], R["d1r_conv_220"] = int(d1r["nielsen"][0].sum()), int(d1r["marquardt"][0].sum())
R["d1r_med_nielsen"], R["d1r_med_220"], R["d1r_starts"] = f"{mn_r:.0f}", f"{mm_r:.0f}", len(both_r)
cand = [(np.hypot(a - ab_star[0], b - ab_star[1]), a, b) for i, a in enumerate(ga) for j, b in enumerate(gb)
        if gn_fail[i, j] and grid["lm"][0][i, j]]
_, a_s, b_s = min(cand)
_, it_gn_s, path_gn, cost_gn = run((a_s, b_s), "gn", keep=True)
_, it_lm_s, path_lm, cost_lm = run((a_s, b_s), "lm", keep=True)
R["f_start"], R["f_start_dist"] = f"({a_s:.1f}, {b_s:.1f})", f"{np.hypot(a_s - ab_star[0], b_s - ab_star[1]):.1f}"
R["f_ab_star"] = f"({ab_star[0]:.3f}, {ab_star[1]:.3f})"
R["f_lm_it"], R["f_gn_it"] = it_lm_s, it_gn_s
R["f_gn_end"] = "non-finite" if not np.isfinite(cost_gn[-1]) else f"{cost_gn[-1]:.3g}"

# ================= the KITTI 00 pose graph =================
T = datasets.kitti_poses("00")
if SMOKE:
    T = T[:2500]
G = opt.kitti_pose_graph(T, seed=0)
Xt, fac, loops, X0 = G["X"], G["factors"], G["loops"], G["X0"]
N, Lc = len(Xt), len(loops)
g_fix = opt.PoseGraph(N, fac, fixed=[0])


def ate(X):
    return float(np.sqrt(np.mean(np.sum((X[:, :3, 3] - Xt[:, :3, 3]) ** 2, 1))))


t0 = time.time()
X_lm, h_main = opt.solve(g_fix, X0, method="lm", g_tol=1e-12)
t_lm = time.time() - t0
X_gn, h_main_gn = opt.solve(g_fix, X0, method="gn", g_tol=1e-12)
R["n_kf"], R["n_loops"], R["n_frames"] = N, Lc, len(T)
R["ate_init_m"], R["ate_lm_m"], R["ate_gn_m"] = f"{ate(X0):.2f}", f"{ate(X_lm):.3f}", f"{ate(X_gn):.3f}"
R["main_lm_it"], R["main_lm_fact"], R["main_gn_it"] = len(h_main["cost"]) - 1, h_main["factorisations"], len(h_main_gn["cost"]) - 1
R["main_cost0"], R["main_cost"] = f"{h_main['cost'][0]:.4g}", f"{h_main['cost'][-1]:.1f}"
R["main_m"] = 6 * len(fac)
R["main_n"] = 6 * (N - 1)
R["main_lm_s"] = f"{t_lm:.1f}"
print(f"pose graph: {N} keyframes, {Lc} loops {loops}; ATE init {ate(X0):.2f} m, LM {ate(X_lm):.3f} m "
      f"({len(h_main['cost']) - 1} it), GN {ate(X_gn):.3f} m ({len(h_main_gn['cost']) - 1} it)")

# ---- G1, G2: GTSAM on the same graph with a prior on keyframe 0 ----
Lp = opt.PoseGraph.whitener(1e-6 * np.eye(6))
g_pri = opt.PoseGraph(N, fac, priors=[(0, Xt[0], Lp)])


def gtsam_graph(robust=None):
    gr = gtsam.NonlinearFactorGraph()
    for i, j, Z, L in fac:
        Cv = np.linalg.inv(L.T @ L)
        nm = gtsam.noiseModel.Gaussian.Covariance(P @ Cv @ P.T)
        if robust is not None:
            nm = gtsam.noiseModel.Robust.Create(robust, nm)
        gr.add(gtsam.BetweenFactorPose3(i, j, gtsam.Pose3(Z), nm))
    gr.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(Xt[0]), gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 1e-3))))
    return gr


def values(X):
    v = gtsam.Values()
    for k, Tk in enumerate(X):
        v.insert(k, gtsam.Pose3(Tk))
    return v


def gtsam_lm(gr, X):
    prm = gtsam.LevenbergMarquardtParams()
    prm.setRelativeErrorTol(1e-15)
    prm.setAbsoluteErrorTol(1e-15)
    prm.setMaxIterations(100)
    res = gtsam.LevenbergMarquardtOptimizer(gr, values(X), prm).optimize()
    return np.array([res.atPose3(k).matrix() for k in range(N)])


def pose_diff(A, B):
    return (np.abs(A[:, :3, 3] - B[:, :3, 3]).max(),
            max(np.linalg.norm(lie.log_so3(a.T @ b)) for a, b in zip(A[:, :3, :3], B[:, :3, :3])))


X_pri, h_pri = opt.solve(g_pri, X0, method="lm", g_tol=1e-12)
gr = gtsam_graph()
X_gt = gtsam_lm(gr, X0)
dp, dr = pose_diff(X_pri, X_gt)
c_s, c_g = gr.error(values(X_pri)), gr.error(values(X_gt))
R.check("G1 slamfoundry LM equals GTSAM LM", dp <= 1e-6 and dr <= 1e-8 and abs(c_s - c_g) <= 1e-12 * c_g,
        f"positions {dp:.1e} m, rotations {dr:.1e} rad; cost slamfoundry {c_s:.9f}, GTSAM {c_g:.9f}")
R["g1_dp"], R["g1_dr"] = f"{dp:.0e}", f"{dr:.0e}"
H_pri = opt.hessian(g_pri, X_pri)
S_all = opt.marginal_cov(H_pri, list(range(N)), 6)
mg = gtsam.Marginals(gr, values(X_pri))
g2 = max(np.linalg.norm(P.T @ mg.marginalCovariance(k) @ P - S_all[k]) / np.linalg.norm(S_all[k]) for k in range(N))
R.check("G2 inverse-Hessian blocks equal GTSAM Marginals", g2 <= 1e-6, f"largest relative difference {g2:.1e} over {N} keyframes")
R["g2_max"] = f"{g2:.0e}"
# G1b, G2b (post hoc): GTSAM 4.2's between Jacobian omits Jr^-1(r)
exact_grad = lambda gp, X, K=opt.L2: np.abs(gp.jacobian(X).T @ ((lambda r: np.repeat(K.weight(np.linalg.norm(r, axis=1)), 6)
                                                               * r.ravel())(gp.residual(X)))).max()
gG = exact_grad(g_pri, X_gt)
X_from_g, _ = opt.solve(g_pri, X_gt, method="lm", g_tol=1e-12)
d_from_g = np.abs(X_from_g[:, :3, 3] - X_pri[:, :3, 3]).max()
R.check("G1b (post hoc) GTSAM stops at a point that is not stationary for the exact cost",
        gG > 1e-6 and c_g > c_s and d_from_g <= 1e-6,
        f"exact gradient at GTSAM's answer {gG:.1e}; slamfoundry LM from there ends {d_from_g:.1e} m from slamfoundry's answer")
R["g1b_grad"] = f"{gG:.0e}"
H_apx = opt.hessian(opt.PoseGraph(N, fac, priors=[(0, Xt[0], Lp)], exact=False), X_pri)
S_apx = opt.marginal_cov(H_apx, list(range(N)), 6)
g2b = max(np.linalg.norm(P.T @ mg.marginalCovariance(k) @ P - S_apx[k]) / np.linalg.norm(S_apx[k]) for k in range(N))
R.check("G2b (post hoc) GTSAM Marginals equal the inverse Hessian built with GTSAM's Jacobian", g2b <= 1e-6,
        f"largest relative difference {g2b:.1e}")
R["g2b_max"] = f"{g2b:.0e}"

# ---- G1br (registered after the decision of 2026-12-20): stationarity and cost, on the seed-1 graph ----
G1s = opt.kitti_pose_graph(T, seed=1)
g_pri1 = opt.PoseGraph(N, G1s["factors"], priors=[(0, Xt[0], Lp)])
X_pri1, _ = opt.solve(g_pri1, G1s["X0"], method="lm", g_tol=1e-12)
fac_keep0, fac = fac, G1s["factors"]                 # gtsam_graph() reads fac
gr1 = gtsam_graph()
fac = fac_keep0
X_gt1 = gtsam_lm(gr1, G1s["X0"])
X_b1, _ = opt.solve(g_pri1, X_gt1, method="lm", g_tol=1e-12)
gG1, gB1 = exact_grad(g_pri1, X_gt1), exact_grad(g_pri1, X_b1)
cs1, cg1, cb1 = gr1.error(values(X_pri1)), gr1.error(values(X_gt1)), gr1.error(values(X_b1))
R.check("G1br (registered after the decision of 2026-12-20) GTSAM's answer is not stationary; slamfoundry from it "
        "reaches slamfoundry's cost", gG1 > 1e-5 and cg1 > cs1 * (1 + 1e-12) and gB1 < 1e-5 and abs(cb1 - cs1) <= 1e-12 * cs1,
        f"seed 1: exact gradient at GTSAM's answer {gG1:.1e}, after slamfoundry LM from there {gB1:.1e}; cost GTSAM "
        f"{cg1:.9f}, slamfoundry {cs1:.12f}, slamfoundry from GTSAM {cb1:.12f} (relative {abs(cb1 / cs1 - 1):.1e})")
R["g1br_grad_gtsam"], R["g1br_grad_after"], R["g1br_rel"] = f"{gG1:.0e}", f"{gB1:.0e}", f"{abs(cb1 / cs1 - 1):.0e}"

# ---- S1, S2: sparsity and what it buys ----
H_fix = opt.hessian(g_fix, X_lm)
Hfull = opt.hessian(opt.PoseGraph(N, fac), X_lm)
blk = (np.abs(Hfull.toarray().reshape(N, 6, N, 6)).sum((1, 3)) > 0)
R.check("S1 non-zero blocks equal the hand count 3N - 2 + 2L", blk.sum() == 3 * N - 2 + 2 * Lc,
        f"{blk.sum()} blocks, hand count {3 * N - 2 + 2 * Lc} (N = {N}, L = {Lc}); {N * N} blocks if dense")
R["s1_blocks"], R["s1_dense_blocks"] = int(blk.sum()), N * N
R["s1_fill_pct"] = f"{100 * blk.sum() / N**2:.2f}"
nat = splu(H_fix.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
mmd = splu(H_fix.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
R["s_nnz_H"], R["s_nnz_nat"], R["s_nnz_mmd"] = H_fix.nnz, nat.L.nnz, mmd.L.nnz
R["s_nnz_dense"] = H_fix.shape[0] * (H_fix.shape[0] + 1) // 2


def best_time(f, reps):
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        y = f()
        out.append(time.perf_counter() - t0)
    return min(out), y


tim = []
for stride in (20, 10, 5, 2, 1):
    Gs = opt.kitti_pose_graph(T, stride=stride, seed=0)
    gs = opt.PoseGraph(len(Gs["X"]), Gs["factors"], fixed=[0])
    r0 = gs.residual(Gs["X0"]).ravel()
    J0 = gs.jacobian(Gs["X0"])
    Hs, gv = (J0.T @ J0).tocsc(), J0.T @ r0
    n = Hs.shape[0]
    ts, xs = best_time(lambda: opt._solve(Hs, -gv), 3)
    td = xd = None
    if n <= 14000:
        Hd = Hs.toarray()
        td, xd = best_time(lambda: sla.cho_solve(sla.cho_factor(Hd), -gv), 1 if n > 6000 else 3)
    tim.append((len(Gs["X"]), n, ts, td, None if xd is None else np.abs(xs - xd).max() / np.abs(xd).max()))
    print(f"  stride {stride}: {len(Gs['X'])} keyframes, n = {n}: sparse {ts * 1e3:.1f} ms, dense "
          f"{'-' if td is None else f'{td * 1e3:.0f} ms'}")
tim_d = [t for t in tim if t[3] is not None]
sl_d = np.polyfit(np.log([t[1] for t in tim_d]), np.log([t[3] for t in tim_d]), 1)[0]
sl_s = np.polyfit(np.log([t[1] for t in tim]), np.log([t[2] for t in tim]), 1)[0]
agree = max(t[4] for t in tim_d)
speed = tim_d[-1][3] / tim_d[-1][2]
R.check("S2 sparse against dense solve", agree <= 1e-8 and sl_d >= 2.0 and sl_s <= 1.5 and speed >= 10,
        f"solutions agree to {agree:.1e}; exponents dense {sl_d:.2f}, sparse {sl_s:.2f}; "
        f"at n = {tim_d[-1][1]} sparse {tim_d[-1][2] * 1e3:.1f} ms, dense {tim_d[-1][3]:.2f} s ({speed:.0f}x)")
R["s2_exp_dense"], R["s2_exp_sparse"], R["s2_speedup"] = f"{sl_d:.2f}", f"{sl_s:.2f}", f"{speed:.0f}"
R["s2_n_big"], R["s2_t_dense_s"], R["s2_t_sparse_ms"] = tim_d[-1][1], f"{tim_d[-1][3]:.2f}", f"{tim_d[-1][2] * 1e3:.1f}"
R["s2_n_max"], R["s2_t_sparse_max_ms"] = tim[-1][1], f"{tim[-1][2] * 1e3:.0f}"
R["s2_agree"] = f"{agree:.0e}"

# ---- K1, K2, K3: gauge freedom ----
g_free = opt.PoseGraph(N, fac)
ev = np.linalg.eigvalsh(opt.hessian(g_free, X_lm).toarray())
ev_fix = np.linalg.eigvalsh(H_fix.toarray())
nz = int((ev < 1e-10 * ev.max()).sum())
gap = ev[6] / max(abs(ev[5]), 1e-300)
nz_fix = int((ev_fix < 1e-10 * ev_fix.max()).sum())
R.check("K1 six-dimensional null space without a prior", nz == 6 and gap >= 1e3 and nz_fix == 0,
        f"eigenvalues below 1e-10 lambda_max: {nz} free, {nz_fix} with keyframe 0 fixed; "
        f"lambda_7 / lambda_6 = {gap:.1e}; lambda_6 / lambda_max = {ev[5] / ev.max():.1e}")
R["k1_gap"], R["k1_l6"], R["k1_l7"] = f"{gap:.0e}", f"{abs(ev[5]) / ev.max():.0e}", f"{ev[6] / ev.max():.0e}"
X_free, h_free = opt.solve(g_free, X0, method="lm", g_tol=1e-12)
c_fix_, c_free = h_main["cost"][-1], h_free["cost"][-1]
Gt = X_lm[0] @ inv_T(X_free[0])
k2_dp = np.abs((Gt @ X_free)[:, :3, 3] - X_lm[:, :3, 3]).max()
R.check("K2 without a gauge LM finds the same minimum, moved rigidly",
        abs(c_free - c_fix_) <= 1e-9 * c_fix_ and k2_dp <= 1e-5,
        f"cost {c_free:.9f} against {c_fix_:.9f}; after one rigid transform poses differ by {k2_dp:.1e} m; "
        f"the free solution's keyframe 0 moved {np.linalg.norm(X_free[0, :3, 3] - Xt[0, :3, 3]):.1e} m")
R["k2_dp"], R["k2_move"] = f"{k2_dp:.0e}", f"{np.linalg.norm(X_free[0, :3, 3] - Xt[0, :3, 3]):.1f}"
R["k2_it"] = len(h_free["cost"]) - 1


def rel_cov(fixed, a, b):
    gg = opt.PoseGraph(N, fac, fixed=[fixed])
    Hg = opt.hessian(gg, X_lm)
    Sj = opt.marginal_cov(Hg, [gg.col[a], gg.col[b]], 6, joint=True)
    A = np.hstack([-lie.Ad_se3(inv_T(X_lm[b]) @ X_lm[a]), np.eye(6)])
    sa = np.sqrt(np.trace(X_lm[a, :3, :3] @ Sj[:3, :3] @ X_lm[a, :3, :3].T))
    return A @ Sj @ A.T, sa


ka, kb = 1, N - 2
Sr0, sa0 = rel_cov(0, ka, kb)
Sr1, sa1 = rel_cov(N - 1, ka, kb)
k3 = np.linalg.norm(Sr0 - Sr1) / np.linalg.norm(Sr0)
R.check("K3 a relative pose's covariance does not depend on the gauge", k3 <= 1e-6 and max(sa0, sa1) / min(sa0, sa1) >= 2,
        f"relative covariance differs by {k3:.1e}; position sigma of keyframe {ka}: {sa0:.3f} m (keyframe 0 fixed), "
        f"{sa1:.3f} m (keyframe {N - 1} fixed)")
R["k3_diff"], R["k3_sa0_m"], R["k3_sa1_m"] = f"{k3:.0e}", f"{sa0:.3f}", f"{sa1:.2f}"

# ---- V1, V2: the inverse Hessian against Monte Carlo ----
H_true = opt.hessian(g_fix, Xt)
S_true = opt.marginal_cov(H_true, list(range(N - 1)), 6)      # free index k is keyframe k + 1
psig = np.array([np.sqrt(np.trace(S[:3, :3])) for S in S_true])
kv = sorted({N - 1, int(np.argmax(psig)) + 1})


def mc_draw(s):
    Gk = opt.kitti_pose_graph(T, seed=10_000 + s)
    gk = opt.PoseGraph(N, Gk["factors"], fixed=[0])
    Xk, hk = opt.solve(gk, Xt, method="gn", max_iter=20, g_tol=1e-10)
    Sk = opt.marginal_cov(opt.hessian(gk, Xk), [k - 1 for k in kv], 6)
    e = [lie.log_se3(inv_T(Xt[k]) @ Xk[k]) for k in kv]
    return e, [float(x @ np.linalg.solve(S, x)) for x, S in zip(e, Sk)], 2 * hk["cost"][-1]


with Pool(min(16, os.cpu_count())) as pool:
    out = pool.map(mc_draw, range(NMC))
E = np.array([o[0] for o in out])            # (NMC, len(kv), 6)
NE = np.array([o[1] for o in out])           # (NMC, len(kv))
# twice the converged cost is chi2 with m - n dof (gauge removed by the fixed keyframe): is the main run's a typical draw?
C2 = np.array([o[2] for o in out])
dof, c2_main = 6 * len(fac) - 6 * (N - 1), 2 * h_main["cost"][-1]
R["main_dof"], R["main_chi2"], R["main_chi2_p"] = dof, f"{c2_main:.0f}", f"{chi2.sf(c2_main, dof):.3f}"
R["v_chi2_mean"], R["v_chi2_var"], R["v_chi2_frac"] = f"{C2.mean():.1f}", f"{C2.var(ddof=1):.0f}", f"{np.mean(C2 >= c2_main):.3f}"
R["v_chi2_band"] = f"{3 * np.sqrt(2 * dof / NMC):.1f}"
print(f"2F at the minimum: main {c2_main:.2f} over {dof} dof (p {chi2.sf(c2_main, dof):.4f}); Monte Carlo mean "
      f"{C2.mean():.2f} (chi2: {dof} +- {3 * np.sqrt(2 * dof / NMC):.2f}), var {C2.var(ddof=1):.1f} (chi2: {2 * dof}), "
      f"fraction >= main {np.mean(C2 >= c2_main):.4f}")
k95 = chi2.ppf(0.95, 6)
v1, v2 = [], []
for q, k in enumerate(kv):
    rq = np.diag(np.cov(E[:, q].T)) / np.diag(S_true[k - 1])
    v1.append(rq)
    v2.append((np.mean(NE[:, q] <= k95), NE[:, q].mean()))
    R[f"v_ratio_min_{q}"], R[f"v_ratio_max_{q}"] = f"{rq.min():.3f}", f"{rq.max():.3f}"
    R[f"v_cov_{q}"], R[f"v_nees_{q}"] = f"{v2[-1][0]:.3f}", f"{v2[-1][1]:.2f}"
    R[f"v_kf_{q}"], R[f"v_psig_{q}_m"] = k, f"{psig[k - 1]:.2f}"
R.check("V1 inverse-Hessian variances equal Monte Carlo on the pose graph", all(ratios_in(r) for r in v1),
        "; ".join(f"keyframe {k}: {np.round(r, 3).tolist()}" for k, r in zip(kv, v1)))
R.check("V2 reported covariance covers the truth", all(abs(c - 0.95) <= cov_band and abs(m - 6) <= 3 * np.sqrt(12 / NMC) for c, m in v2),
        "; ".join(f"keyframe {k}: coverage {c:.3f}, mean NEES {m:.2f}" for k, (c, m) in zip(kv, v2)))
R["v_nkf"] = len(kv)
R["nees_band"] = f"{3 * np.sqrt(12 / NMC):.2f}"

# ---- V5: the same graph when the odometry errors share a bias ----
J_true = g_fix.jacobian(Xt)                                       # whitened; odometry factors come first
no = N - 1
SIG_O = np.sqrt(np.diag(G["cov_odo"]))
Bc = np.vstack([np.eye(6)] * no + [np.zeros((6, 6))] * Lc)        # one common bias enters every odometry factor
lu_t = splu(H_true)
Pi_B = J_true @ lu_t.solve(J_true.T @ Bc)
V_b = Bc.T @ (Bc - Pi_B)                                          # covariance of the sum of the fitted residuals, white noise


def mc_bias(a):
    s, f = a
    rng_ = np.random.default_rng(20_000 + s)
    n_o = (np.sqrt(1 - f) * rng_.standard_normal((no, 6)) + np.sqrt(f) * rng_.standard_normal(6)) * SIG_O
    fk = [(i, j, inv_T(Xt[i]) @ Xt[j] @ lie.exp_se3(n_o[k] if k < no else np.linalg.solve(L, rng_.standard_normal(6))), L)
          for k, (i, j, _, L) in enumerate(fac)]
    gk = opt.PoseGraph(N, fk, fixed=[0])
    Xk, hk = opt.solve(gk, Xt, method="gn", max_iter=20, g_tol=1e-10)
    Sk = opt.marginal_cov(opt.hessian(gk, Xk), [k - 1 for k in kv], 6)
    e = [lie.log_se3(inv_T(Xt[k]) @ Xk[k]) for k in kv]
    b = gk.residual(Xk)[:no].sum(0)
    return e, [float(x @ np.linalg.solve(S, x)) for x, S in zip(e, Sk)], 2 * hk["cost"][-1], float(b @ np.linalg.solve(V_b, b))


for f, tag in ((0.0, "w"), (0.05, "b5"), (0.5, "b50")):
    with Pool(min(6, os.cpu_count())) as pool:
        ob = pool.map(mc_bias, [(s, f) for s in range(NMC)], chunksize=20)
    Eb, NEb = np.array([o[0] for o in ob]), np.array([o[1] for o in ob])
    C2b, Tb = np.array([o[2] for o in ob]), np.array([o[3] for o in ob])
    ok5, txt = True, []
    for q, k in enumerate(kv):
        sel = np.zeros((H_true.shape[0], 6)); sel[6 * (k - 1) + np.arange(6), np.arange(6)] = 1
        A_ = J_true @ lu_t.solve(sel)                             # (m, 6): J H^-1 for this keyframe's block
        Ao = A_[:6 * no]
        P_s = A_.T @ A_ - f * Ao.T @ Ao + f * (Bc.T @ A_).T @ (Bc.T @ A_)     # eq-cov-sandwich
        rq = np.diag(np.cov(Eb[:, q].T)) / np.diag(P_s)
        g_ = np.random.default_rng(5).standard_normal((400_000, 6)) @ np.linalg.cholesky(P_s).T
        c_pred = np.mean(np.einsum("ni,ij,nj->n", g_, np.linalg.inv(S_true[k - 1]), g_) <= k95)
        c_mc = np.mean(NEb[:, q] <= k95)
        ok5 &= ratios_in(rq) and abs(c_mc - c_pred) <= 3 * np.sqrt(c_pred * (1 - c_pred) / NMC)
        txt.append(f"keyframe {k}: ratios {rq.min():.3f} to {rq.max():.3f}, coverage {c_mc:.3f} predicted {c_pred:.3f}")
        R[f"{tag}_cov_{q}"], R[f"{tag}_cov_pred_{q}"] = f"{c_mc:.2f}", f"{c_pred:.2f}"
        R[f"{tag}_nees_{q}"] = f"{NEb[:, q].mean():.1f}"
        R[f"{tag}_psig_{q}"] = f"{np.sqrt(np.trace(P_s[:3, :3]) / np.trace(S_true[k - 1][:3, :3])):.2f}"
    c2_pred = dof - f * (6 * no - (J_true[:6 * no].multiply(lu_t.solve(J_true[:6 * no].T.toarray()).T)).sum()) + f * np.trace(V_b)
    ok5 &= abs(C2b.mean() - c2_pred) <= 3 * C2b.std(ddof=1) / np.sqrt(NMC)
    txt.append(f"twice the cost {C2b.mean():.1f} predicted {c2_pred:.1f}")
    R[f"{tag}_chi2"], R[f"{tag}_chi2_pred"] = f"{C2b.mean():.0f}", f"{c2_pred:.0f}"
    R[f"{tag}_pow_chi2"] = f"{100 * np.mean(C2b > chi2.ppf(0.95, dof)):.0f}"
    R[f"{tag}_pow_bias"] = f"{100 * np.mean(Tb > k95):.0f}"
    txt.append(f"flagged by the cost {R.values[f'{tag}_pow_chi2']} %, by the sum of the residuals {R.values[f'{tag}_pow_bias']} %")
    if tag == "b5":
        R.check("V5 5 % of the odometry variance common to the run: the sandwich covariance predicts what the inverse "
                "Hessian misses", ok5, "; ".join(txt))
    else:
        print(f"bias share {f}: " + "; ".join(txt))
R["b_sumsd"] = f"{np.sqrt(0.95 + 0.05 * no):.1f}"

# ---- V3, V4: bearing-only, where the inverse Hessian lies ----
obs = np.array([[-1.0, 0.0], [1.0, 0.0]])
lm_true = np.array([0.0, 20.0])


def bearing(z, s):
    def res(l):
        d = l - obs
        return np.angle(np.exp(1j * (np.arctan2(d[:, 1], d[:, 0]) - z))) / s

    def jac(l):
        d = l - obs
        q = (d**2).sum(1)
        return np.stack([-d[:, 1] / q, d[:, 0] / q], 1) / s
    return opt.VectorProblem(res, jac)


def bearing_mc(s):
    d = lm_true - obs
    z0 = np.arctan2(d[:, 1], d[:, 0])
    Jt_ = bearing(z0, s).jacobian(lm_true)
    St = np.linalg.inv(Jt_.T @ Jt_)
    w, U = np.linalg.eigh(St)                        # U[:, 1]: the long (range) direction
    U = U * np.where(U[1] < 0, -1.0, 1.0)            # both directions with a non-negative y component (sign() gave 0 for U[1] = 0)
    errs, inside, nees, bad = [], [], [], 0
    for k in range(NMC):
        z = z0 + s * np.random.default_rng(5000 + k).standard_normal(2)
        pr = bearing(z, s)
        l, h = opt.solve(pr, lm_true.copy(), method="lm", g_tol=1e-12)
        if not (np.all(np.isfinite(l)) and l[1] > 0):
            bad += 1
            continue
        Jl = pr.jacobian(l)
        e = l - lm_true
        q_ = e @ (Jl.T @ Jl) @ e
        errs.append(e); nees.append(q_); inside.append(q_ <= chi2.ppf(0.95, 2))
    errs = np.array(errs)
    rr = np.var(errs @ U, axis=0, ddof=1) / w
    return dict(cov=float(np.mean(inside)), nees=float(np.mean(nees)), r_cross=rr[0], r_range=rr[1], bad=bad,
                sig_range=float(np.sqrt(w[1])), bias=float(np.median(errs @ U[:, 1])), errs=errs, St=St)


b_lo, b_hi = bearing_mc(1e-3), bearing_mc(2e-2)
R.check("V3 bearing, 1 mrad: the inverse Hessian holds",
        abs(b_lo["cov"] - 0.95) <= cov_band and ratios_in(np.array([b_lo["r_cross"], b_lo["r_range"]])),
        f"coverage {b_lo['cov']:.3f}, mean NEES {b_lo['nees']:.2f}, variance ratios range {b_lo['r_range']:.3f}, "
        f"cross {b_lo['r_cross']:.3f}; failed solves {b_lo['bad']}")
R.check("V4 bearing, 20 mrad: the inverse Hessian is detectably wrong",
        abs(b_hi["cov"] - 0.95) > cov_band or not (lo3 <= b_hi["r_range"] <= hi3),
        f"coverage {b_hi['cov']:.3f}, mean NEES {b_hi['nees']:.2f}, variance ratios range {b_hi['r_range']:.3f}, "
        f"cross {b_hi['r_cross']:.3f}; failed solves {b_hi['bad']}")
for tag, b in (("lo", b_lo), ("hi", b_hi)):
    R[f"b_{tag}_cov"], R[f"b_{tag}_nees"] = f"{b['cov']:.3f}", f"{b['nees']:.2f}"
    R[f"b_{tag}_rr"], R[f"b_{tag}_rc"] = f"{b['r_range']:.2f}", f"{b['r_cross']:.3f}"
    R[f"b_{tag}_sig_m"], R[f"b_{tag}_bias_m"], R[f"b_{tag}_bad"] = f"{b['sig_range']:.2f}", f"{b['bias']:.2f}", b["bad"]

# ---- R1, R2, R3: robust kernels ----
kc = float(np.sqrt(chi2.ppf(0.95, 6)))
KER = {"L2": opt.L2, "Huber": opt.huber(kc), "Cauchy": opt.cauchy(kc), "Geman-McClure": opt.geman_mcclure(kc)}
GK = {"Huber": gtsam.noiseModel.mEstimator.Huber.Create(kc), "Cauchy": gtsam.noiseModel.mEstimator.Cauchy.Create(kc),
      "Geman-McClure": gtsam.noiseModel.mEstimator.GemanMcClure.Create(kc)}
pk = Xt[:, :3, 3]
jf = next(j for j in range(N // 2, N)                 # fixed 2026-12-20: N // 2 itself had no partner near 50 m
          if np.abs(np.linalg.norm(pk[: j - 49] - pk[j], axis=1) - 50.0).min() <= 1.0)
dist = np.linalg.norm(pk - pk[jf], axis=1)
i_f = int(np.argmin(np.abs(dist[: jf - 49] - 50.0)))
fac_out = fac + [(i_f, jf, np.eye(4), fac[-1][3])]
ate_clean = ate(X_lm)
rob = {}
for name, K in KER.items():
    Xr, hr = opt.solve(opt.PoseGraph(N, fac_out, fixed=[0]), X0, method="lm", kernel=K, g_tol=1e-12)
    rob[name] = (Xr, ate(Xr))
    R[f"r_ate_{name.split('-')[0].lower()}_m"] = f"{ate(Xr):.2f}"
R["r_ate_clean_m"], R["r_false_i"], R["r_false_j"] = f"{ate_clean:.3f}", i_f, jf
R["r_false_d_m"] = f"{dist[i_f]:.1f}"
R["r_c"] = f"{kc:.2f}"
# R1 diagnosis (added after R1 failed, ledger.md): the true closures' u at the start, and Geman-McClure from the clean
# least-squares solution
g_out = opt.PoseGraph(N, fac_out, fixed=[0])
u0 = np.linalg.norm(g_out.residual(X0), axis=1)
u_true = sorted((u0[b_] for b_, f_ in enumerate(fac) if abs(f_[1] - f_[0]) > 1), reverse=True)   # true loop closures
R["r1_u_true_max"], R["r1_u_false"] = f"{u_true[0]:.0f}", f"{u0[-1]:.0f}"
R["r1_w_gm_true"] = f"{KER['Geman-McClure'].weight(np.array([u_true[0]]))[0]:.0e}"
X_gm_clean, _ = opt.solve(g_out, X_lm, method="lm", kernel=KER["Geman-McClure"], g_tol=1e-12)
R["r1_ate_gm_from_clean_m"] = f"{ate(X_gm_clean):.2f}"
R.check("R1 one false loop closure",
        rob["L2"][1] > 5 * ate_clean and rob["Cauchy"][1] <= 1.2 * ate_clean and rob["Geman-McClure"][1] <= 1.2 * ate_clean
        and rob["Huber"][1] < rob["L2"][1],
        "ATE " + ", ".join(f"{k} {v[1]:.3f} m" for k, v in rob.items()) + f"; clean L2 {ate_clean:.3f} m")
fac_keep = fac
fac = fac_out                                  # gtsam_graph() reads fac
r2, r2b = {}, {}
for name, GKn in GK.items():
    Xg = gtsam_lm(gtsam_graph(GKn), X0)
    gp = opt.PoseGraph(N, fac_out, priors=[(0, Xt[0], Lp)])
    Xs, hs = opt.solve(gp, X0, method="lm", kernel=KER[name], g_tol=1e-12)
    r2[name] = pose_diff(Xs, Xg)[0]
    Xb, hb = opt.solve(gp, Xg, method="lm", kernel=KER[name], g_tol=1e-12)
    r2b[name] = (np.abs(Xb[:, :3, 3] - Xs[:, :3, 3]).max(), hb["cost"][0], hb["cost"][-1], hs["cost"][-1])
    R[f"r2_{name.split('-')[0].lower()}_m"] = f"{r2[name]:.1g}"
    R[f"r2_cost_gtsam_{name.split('-')[0].lower()}"] = f"{hb['cost'][0]:.2f}"
    R[f"r2_cost_slamfoundry_{name.split('-')[0].lower()}"] = f"{hs['cost'][-1]:.2f}"
fac = fac_keep
R.check("R2 IRLS equals GTSAM's robust noise models", max(r2.values()) <= 1e-5,
        ", ".join(f"{k} {v:.1e} m" for k, v in r2.items()))
R["r2_max"] = f"{max(r2.values()):.0e}"
R.check("R2b (post hoc) slamfoundry LM from GTSAM's robust answer reaches slamfoundry's answer",
        all(v[0] <= 1e-5 and v[2] <= v[1] for v in r2b.values()),
        ", ".join(f"{k} {v[0]:.1e} m, cost {v[1]:.3f} -> {v[2]:.3f} (slamfoundry {v[3]:.3f})" for k, v in r2b.items()))
ip, jp = loops[1] if Lc > 1 else loops[0]
ms = np.array([5.0, 10.0, 20.0, 50.0])
shift, r3_conv = {}, True
for name, K in KER.items():
    gc = opt.PoseGraph(N, fac, fixed=[0])
    Xc, _ = opt.solve(gc, X_lm, method="lm", kernel=K, g_tol=1e-12)
    sh = []
    for m in ms:
        Zm = inv_T(Xt[ip]) @ Xt[jp] @ lie.exp_se3(np.array([m, 0, 0, 0, 0, 0]))
        if name == "Huber" and m == ms[0]:        # IRLS contraction per iteration: ratio of successive cost decreases
            _, hh_ = opt.solve(opt.PoseGraph(N, fac + [(ip, jp, Zm, fac[-1][3])], fixed=[0]), Xc, method="lm", kernel=K,
                               g_tol=1e-12, max_iter=200)
            dc = -np.diff(hh_["cost"])[50:]
            R["r3_huber_rate"] = f"{np.median(dc[1:] / dc[:-1]):.3f}"
        Xm, hm = opt.solve(opt.PoseGraph(N, fac + [(ip, jp, Zm, fac[-1][3])], fixed=[0]), Xc, method="lm", kernel=K,
                           g_tol=1e-12, max_iter=5000)
        r3_conv &= hm["converged"]
        if name == "Huber":
            R[f"r3_it_huber_{m:.0f}"] = len(hm["cost"]) - 1
        sh.append(np.linalg.norm(Xm[:, :3, 3] - Xc[:, :3, 3], axis=1).max())
    shift[name] = np.array(sh)
slope = {k: np.polyfit(np.log(ms), np.log(v), 1)[0] for k, v in shift.items()}
R.check("R3 the shift follows the kernel's influence function",
        abs(slope["Huber"]) <= 0.15 and abs(slope["Cauchy"] + 1) <= 0.15 and abs(slope["Geman-McClure"] + 3) <= 0.3,
        ", ".join(f"{k} slope {v:+.2f}" for k, v in slope.items()) + f"; pair {ip}-{jp}; every solve converged: {r3_conv}")
for k, v in slope.items():
    R[f"r3_slope_{k.split('-')[0].lower()}"] = f"{v:+.2f}"
    R[f"r3_shift50_{k.split('-')[0].lower()}"] = f"{shift[k][-1]:.2g}"
R["r3_pair"] = f"{ip} and {jp}"
R["r3_gap"] = jp - ip
R["r3_conv"] = "yes" if r3_conv else "no"

# ================= exercise.py book values =================
Xe, he = opt.solve(g_fix, X0, method="gn", max_iter=10)
R["ex_gn_cost"], R["ex_gn_ate_m"] = f"{he['cost'][-1]:.6f}", f"{ate(Xe):.6f}"
Xh, hh = opt.solve(opt.PoseGraph(N, fac_out, fixed=[0]), X0, method="gn", kernel=KER["Huber"], max_iter=10)
R["ex_huber_ate_m"] = f"{ate(Xh):.6f}"

# ================= figures =================
# curve fit
f, ax = plt.subplots(1, 2, figsize=(9.5, 3.7))
ax[0].semilogy(xc, yc, ".", ms=4, color="#999999")
ax[0].semilogy(xc, np.exp(V @ th_true), color=REF, lw=3)
ax[0].semilogy(xc, np.exp(V @ th_lm), color=C[0], ls="--")
ax[0].semilogy(xc, np.exp(V @ th0), color=C[1], ls=":", lw=2)
ax[0].text(0.05, 230, "start (2, −1, 5)", color=REF)
ax[0].text(0.57, 7.5, "data, truth (black)\nand fit (blue, dashed)", color=REF, va="top")
ax[0].set_xlabel("x")
ax[0].set_ylabel("y")
for h_, c, ls, mk, lab in ((h_gn, C[1], "--", "o", "Gauss-Newton"), (h_lm, C[0], "-", "s", "Levenberg-Marquardt")):
    d_ = np.array(h_["cost"]) - sci.cost
    ax[1].semilogy(np.arange(len(d_))[d_ > 1e-11], d_[d_ > 1e-11], color=c, ls=ls, marker=mk, ms=4, label=lab)     # below: rounding
ax[1].set_xlabel("iteration")
ax[1].set_ylabel("cost above the minimum")
ax[1].legend()
f.tight_layout()
R.fig(f, "curve-fit")

# 2D surface: basins, the failure, cost against iteration
AA, BB = np.meshgrid(np.linspace(-9, 11, 121), np.linspace(-8, 12, 121), indexing="ij")
CS = np.array([[0.5 * np.sum(prob2.residual_fn(np.array([a, b])) ** 2) for b in BB[0]] for a in AA[:, 0]])
LC = np.log10(np.minimum(CS, 1e30))


def surface(ax_):
    ax_.contour(AA, BB, LC, levels=np.arange(2, 30, 1.0), colors="#bbbbbb", linewidths=0.6)
    ax_.plot(*ab_star, marker="*", color=REF, ms=11, ls="none")
    ax_.set_xlim(-9, 11)
    ax_.set_ylim(-8, 12)
    ax_.set_xlabel("a")


f, ax = plt.subplots(1, 3, figsize=(11, 4.2), layout="constrained")
AG, BG = np.meshgrid(ga, gb, indexing="ij")
for a_, (name, title) in zip(ax[:2], [("gn", "Gauss-Newton"), ("lm", "Levenberg-Marquardt (Nielsen)")]):
    ok, its = grid[name]
    pc = a_.pcolormesh(ga, gb, np.where(ok, its, np.nan).T, cmap="Blues", vmin=0, vmax=30, shading="nearest")
    a_.scatter(AG[~ok], BG[~ok], s=9, color=C[1], marker="x", lw=0.8)
    a_.plot(*ab_star, marker="*", color=REF, ms=11, ls="none")
    a_.grid(False)
    a_.set_xlabel("a")
    a_.set_title(f"{title}:\nfails from {(~ok).sum()} of 1681 starts", fontsize=9)
ax[0].set_ylabel("b")
f.colorbar(pc, ax=ax[:2], orientation="horizontal", extend="max", shrink=0.6, aspect=30, label="iterations until it converged")
surface(ax[2])
ax[2].set_yticks([-5, 0, 5, 10])
f.get_layout_engine().set(w_pad=0.12)
pg = path_gn[np.all(np.isfinite(path_gn), 1)]
ax[2].plot(pg[:, 0], pg[:, 1], color=C[1], ls="--", marker="x", ms=5, label="Gauss-Newton")
ax[2].plot(path_lm[:, 0], path_lm[:, 1], color=C[0], marker="o", ms=3, label="Levenberg-Marquardt")
ax[2].plot(a_s, b_s, marker="s", color=REF, ms=6, ls="none")
ax[2].set_title(f"steps from ({a_s:.1f}, {b_s:.1f}),\ncontours of log10 cost", fontsize=9)
ax[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9)
R.fig(f, "gn-lm-basins")

f, ax = plt.subplots(figsize=(6.5, 3.2))
ax.semilogy(np.arange(len(cost_gn)), np.where(np.isfinite(cost_gn), cost_gn, np.nan), color=C[1], ls="--", marker="x",
            label="Gauss-Newton")
if not np.isfinite(cost_gn[-1]):
    ax.annotate("cost overflows", (len(cost_gn) - 1.5, np.nanmax(np.where(np.isfinite(cost_gn), cost_gn, np.nan))),
                color=C[1], fontsize=8)
ax.semilogy(cost_lm, color=C[0], marker="o", ms=3, label="Levenberg-Marquardt")
ax.axhline(cost_lm[-1], color=REF, lw=0.8, ls=":")
ax.set_xlabel("iteration")
ax.set_ylabel("cost")
ax.legend()
R.fig(f, "gn-lm-cost")

# pose graph: map, sparsity, timing
f = plt.figure(figsize=(12, 4.6))
a0 = f.add_subplot(1, 3, 1)
a0.plot(Xt[:, 0, 3], Xt[:, 2, 3], color=REF, lw=2.6, label="ground truth")
a0.plot(X0[:, 0, 3], X0[:, 2, 3], color=C[1], ls=":", lw=1.6, label="dead reckoning (start)")
a0.plot(X_lm[:, 0, 3], X_lm[:, 2, 3], color=C[0], ls="--", lw=1.2, label="LM solution")
lp = np.array(loops)
a0.plot(Xt[lp[:, 0], 0, 3], Xt[lp[:, 0], 2, 3], "o", color=C[2], ms=11, mfc="none", mew=2, label="loop closure")   # its two ends are metres apart
a0.set_aspect("equal")
a0.set_xlabel("x (m)")
a0.set_ylabel("z (m)")
a0.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1.0)
a1 = f.add_subplot(1, 3, 2)
a1.plot(*np.nonzero(blk)[::-1], "s", ms=1, color=REF)
a1.plot(np.r_[lp[:, 0], lp[:, 1]], np.r_[lp[:, 1], lp[:, 0]], "o", color=C[2], ms=7, mfc="none", mew=1.8)
a1.set_xlim(-12, N + 11)
a1.set_ylim(N + 11, -12)
a1.set_aspect("equal")
a1.set_title(f"non-zero 6x6 blocks of H: {blk.sum()} of {N * N}", fontsize=9)
a1.set_xlabel("keyframe")
a1.set_ylabel("keyframe")
a1.text(N / 2 + 20, N / 2 - 20, "odometry", rotation=-45, ha="center", va="center", color=REF, fontsize=9)
a1.text(20, N - 20, "circles: loop closures", color=REF, fontsize=9)
a2 = f.add_subplot(1, 3, 3)
a2.loglog([t[1] for t in tim_d], [t[3] for t in tim_d], color=C[1], ls="--", marker="s", label=f"dense Cholesky, slope {sl_d:.1f}")
a2.loglog([t[1] for t in tim], [t[2] for t in tim], color=C[0], marker="o", label=f"sparse, slope {sl_s:.1f}")
a2.set_xticks([t[1] for t in tim], [f"{t[1]:,}" for t in tim], rotation=30)
a2.set_xticks([], minor=True)
a2.set_xlabel("unknowns n")
a2.set_ylabel("one linear solve (s)")
a2.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.28))
f.tight_layout()
R.fig(f, "pose-graph")

# gauge: eigenvalues and sigma along the route in two gauges
f, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].semilogy(np.arange(1, 21), np.maximum(np.abs(ev[:20]) / ev.max(), 1e-20), color=C[1], ls="--", marker="x", label="nothing fixed")
ax[0].semilogy(np.arange(1, 21), ev_fix[:20] / ev_fix.max(), color=C[0], marker="o", ms=3, label="keyframe 0 fixed")
ax[0].axhline(1e-10, color=REF, lw=0.8, ls=":")
ax[0].set_xlabel("eigenvalue index (smallest first)")
ax[0].set_ylabel("$\\lambda / \\lambda_{max}$")
ax[0].legend(fontsize=8)
for fixed, c, ls, lab in [(0, C[0], "-", "keyframe 0 fixed"), (N - 1, C[1], "--", f"keyframe {N - 1} fixed")]:
    gg = opt.PoseGraph(N, fac, fixed=[fixed])
    Sg = opt.marginal_cov(opt.hessian(gg, X_lm), list(range(N - 1)), 6)
    sg = [np.sqrt(np.trace(S[:3, :3])) for S in Sg]
    ax[1].plot(gg.free, sg, color=c, ls=ls, label=lab)
for i, j in loops:
    ax[1].axvline(j, color="#dddddd", lw=0.8)
ax[1].set_xlabel("keyframe")
ax[1].set_ylabel("position $\\sigma$ (m)")
ax[1].legend(fontsize=8)
R.fig(f, "gauge")

# covariance: pose graph Monte Carlo and the bearing case
f, ax = plt.subplots(1, 3, figsize=(11, 3.9))
q = len(kv) - 1
e2 = E[:, q][:, [0, 2]]
S2 = S_true[kv[q] - 1][np.ix_([0, 2], [0, 2])]
ang = np.linspace(0, 2 * np.pi, 200)


def ellipse(S, k2):
    w_, U_ = np.linalg.eigh(S)
    return (U_ * np.sqrt(k2 * w_)) @ np.vstack([np.cos(ang), np.sin(ang)])


ax[0].scatter(e2[:, 0], e2[:, 1], s=2, color=REF, alpha=0.5, lw=0, label="errors of 1000 solves")
el = ellipse(S2, chi2.ppf(0.95, 2))
ax[0].plot(el[0], el[1], color=C[0], lw=1.8, label="inverse Hessian, 95 %")
ax[0].set_xlabel("$\\rho_x$ (m)")
ax[0].set_ylabel("$\\rho_z$ (m)")
ax[0].set_title(f"KITTI 00 pose graph, keyframe {kv[q]}", fontsize=9)
for a_, b, title in [(ax[1], b_lo, "bearing-only, 1 mrad"), (ax[2], b_hi, "bearing-only, 20 mrad")]:
    a_.scatter(b["errs"][:, 0], b["errs"][:, 1], s=3, color=REF, alpha=0.5, lw=0)
    el = ellipse(b["St"], chi2.ppf(0.95, 2))
    a_.plot(el[0], el[1], color=C[0], lw=1.8)
    a_.set_title(f"{title}: inside {b['cov']:.3f}", fontsize=9)
    a_.set_xlabel("x error (cross-range, m)")
    if b is b_hi:
        out_ = (np.abs(b["errs"][:, 0]) > 2.6) | (b["errs"][:, 1] > 60)
        a_.set_xlim(-2.6, 2.6)
        a_.set_ylim(-20, 60)
        a_.text(0.97, 0.97, f"{out_.sum()} of {len(out_)}\noutside the frame", transform=a_.transAxes, ha="right", va="top", color=REF, fontsize=9)
    a_.set_ylabel("y error (range, m)")
f.tight_layout()
h_, l_ = ax[0].get_legend_handles_labels()
f.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, markerscale=5)
R.fig(f, "covariance")

# robust kernels: weights, the false closure, the influence slopes
f, ax = plt.subplots(2, 2, figsize=(9.5, 7.6))
ax = ax.ravel()
uu = np.linspace(0, 15, 400)
sty = {"L2": (REF, ":"), "Huber": (C[0], "-"), "Cauchy": (C[1], "--"), "Geman-McClure": (C[2], "-.")}
for name, K in KER.items():
    ax[0].plot(uu, K.weight(uu), color=sty[name][0], ls=sty[name][1], label=name)
ax[0].axvline(kc, color="#bbbbbb", lw=0.8)
ax[0].set_xlabel("Mahalanobis norm u of a residual block")
ax[0].set_ylabel("IRLS weight w(u)")
ax[1].plot(Xt[:, 0, 3], Xt[:, 2, 3], color="#bbbbbb", lw=3, label="truth")
for name in ("L2", "Huber"):
    Xr = rob[name][0]
    ax[1].plot(Xr[:, 0, 3], Xr[:, 2, 3], color=sty[name][0], ls=sty[name][1], lw=1.4)
ax[1].plot(Xt[[i_f, jf], 0, 3], Xt[[i_f, jf], 2, 3], color=C[3], lw=3.5, marker="o", label="false loop closure")
ax[1].set_aspect("equal")
ax[1].set_xlabel("x (m)")
ax[1].set_ylabel("z (m)")
ax[1].legend(fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
for name, (Xr, a_te) in rob.items():
    ax[2].semilogy(np.arange(1, N), np.linalg.norm(Xr[1:, :3, 3] - Xt[1:, :3, 3], axis=1), color=sty[name][0], ls=sty[name][1], lw=1.4)
for k in (i_f, jf):
    ax[2].axvline(k, color=C[3], lw=3, zorder=0)
ax[2].set_ylim(0.1, 200)
ax[2].set_xlabel("keyframe")
ax[2].set_ylabel("distance from the truth (m)")
for name in KER:
    ax[3].loglog(ms, shift[name], color=sty[name][0], ls=sty[name][1], marker="o", ms=4)
    ax[3].text(54, shift[name][-1], f"slope {slope[name]:+.2f}", color=REF, fontsize=9, va="center")
ax[3].set_xlim(4.5, 130)
ax[3].set_xticks(ms, [f"{m:.0f}" for m in ms])
ax[3].set_xticks([], minor=True)
ax[3].set_xlabel("outlier offset m (m)")
ax[3].set_ylabel("largest keyframe shift (m)")
f.tight_layout()
f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.01), ncol=4)
R.fig(f, "robust")

# ================= interactive data and the video =================
R.data("surface", {
    "x": xc.round(4).tolist(), "y": yc.round(6).tolist(), "c": round(float(c_fix), 10), "sigma": sig_c,
    "astar": ab_star.round(6).tolist(), "start": [float(a_s), float(b_s)],
    "grid": {"a": [-9, 11], "b": [-8, 12], "n": 121, "logc": np.round(LC, 2).ravel().tolist()},
    "basin": {"a": ga.tolist(), "b": gb.tolist(), "gn": grid["gn"][0].astype(int).ravel().tolist(),
              "lm": grid["lm"][0].astype(int).ravel().tolist()},
    "py": {"gn_it": it_gn_s, "lm_it": it_lm_s, "lm_cost": float(cost_lm[-1])}})

if not SMOKE:
    from matplotlib.animation import FFMpegWriter
    media = R.out("media")
    fig, a_ = plt.subplots(figsize=(6.4, 5.2))
    writer = FFMpegWriter(fps=2, metadata={"title": "Gauss-Newton and Levenberg-Marquardt steps"})
    nfr = min(max(len(path_gn), len(path_lm)), 30) + 3     # 30 iterations show both; GN's tail adds nothing
    with writer.saving(fig, str(media / "gn-lm.mp4"), dpi=90):
        for k in range(nfr):
            a_.clear()
            surface(a_)
            a_.set_ylabel("b")
            pg_ = path_gn[: k + 1]
            pg_ = pg_[np.all(np.isfinite(pg_), 1)]
            a_.plot(pg_[:, 0], pg_[:, 1], color=C[1], ls="--", marker="x", ms=6, label="Gauss-Newton")
            pl_ = path_lm[: k + 1]
            a_.plot(pl_[:, 0], pl_[:, 1], color=C[0], marker="o", ms=4, label="Levenberg-Marquardt")
            cg = cost_gn[min(k, len(cost_gn) - 1)]
            cl = cost_lm[min(k, len(cost_lm) - 1)]
            a_.set_title(f"iteration {min(k, nfr - 4)}: cost GN {cg:.3g}, LM {cl:.3g}", fontsize=9)
            a_.legend(loc="lower left", fontsize=8)
            writer.grab_frame()
    plt.close(fig)
    R["video_mb"] = f"{(media / 'gn-lm.mp4').stat().st_size / 1e6:.2f}"
R.write()
