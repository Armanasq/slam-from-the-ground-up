"""Chapter 03 lab: Lie group maps and Jacobians against independent answers, two numerical failures, and the shape of
pose uncertainty on KITTI 00.

Criteria, written before the first run (2026-12-17). "Random" means rotation angle uniform in the stated range, axis
uniform, rho ~ N(0, 2^2 m^2) per axis, sigma ~ U(-1, 1); 200 random elements per group plus the edge angles
0, 1e-12, 1e-8, 1e-4, 0.2 (the series switch, from both sides), pi - 1e-9 and pi.
  G1 exp of SO(3), SE(3), Sim(3) equals scipy.linalg.expm of the hat matrix (Pade approximation, no small-angle branch):
     max abs element difference <= 1e-12 * max(1, max |X|); angles in [0, pi]
  G2 SO(3) exp and log equal scipy Rotation from_rotvec / as_rotvec: max abs difference <= 1e-12; angles in
     [0, pi - 1e-6] (at pi the sign of the rotation vector is a free choice)
  G3 GTSAM 4.2 Rot3 Expmap/Logmap and Pose3 Expmap, Logmap, ExpmapDerivative, LogmapDerivative, AdjointMap equal
     slamkit after the tangent order is swapped with GTSAM_PERM: max abs difference <= 1e-9; angles in
     [1e-3, pi - 1e-3]. ExpmapDerivative is compared with jr_se3, so this also tests that GTSAM's derivative is J_r
  G4 every analytic Jacobian (jr, jl, jr_inv, jl_inv, inverse, compose in X and in Y, action in X and in p) of all three
     groups equals central differences (numdiff, h = 1e-6, right retraction): max abs difference
     <= 1e-6 * max(1, max |J|); 50 random elements per group with angles in [0, pi - 0.01] plus the edge angles
     below 0.2 (Log has no derivative at pi)
  G5 the tester can fail: (a) jr_so3 with the sign of its first-order term flipped differs from central differences
     by more than 1e-3 on G4's SO(3) elements with angle > 0.1; (b) the right Jacobian of composition tested with the
     left retraction differs by more than 1e-3 on G4's SE(3) elements; (c) the left Jacobian obtained from the right
     one by Ad(f(X)) J Ad(X)^-1 (Sola eq. 46) passes the left tester within G4's bound
  P1 log near pi, theta = pi - d for d = 1e-10 ... 1 (61 values, log-spaced), R from scipy Rotation:
     lie.log_so3 recovers the rotation vector within 1e-13; the arccos-and-antisymmetric-part formula with no pi
     branch misses by more than 1e-3 somewhere in the range
  P2 SE(3) right Jacobian for |rho| = 1 m and theta = 1e-9 ... 1 rad (91 values), against the defining series
     sum (-ad)^n / (n+1)! evaluated by scipy.linalg.expm of a block matrix: with the course's series threshold
     (0.2 rad) max abs error <= 1e-12; with the threshold set to 1e-8 rad (right for exp_so3) max abs error >= 1e-4
     (predicted from the coefficient (1 - th^2/2 - cos th)/th^4: rounding of about eps / th^2 in the Jacobian)
  KITTI 00, relative motions from ground truth, noise n_k ~ N(0, Q) applied as dT_k Exp(n_k) with Q = diag(sigma_t^2 x3,
  0, sigma_r^2, 0) (heading is about the camera y axis), sigma_t = 0.02 m as in chapter 00; N = 4000 Monte Carlo end
  poses per heading-noise level sigma_r in {0.5, 1, 2, 3, 5, 7, 10, 14, 20} mrad per frame.
  Coverage of a 95 % region: fraction of Monte Carlo end poses inside it. Tangent: Mahalanobis distance of
  (rho_x, rho_z, theta_y) of Log(T_end^-1 T_i) under the first-order covariance, against chi2(3) 95 %. Cartesian:
  Mahalanobis distance of the (x, z) position under the first-order position covariance, against chi2(2) 95 %.
  U0 (answerability, before building) N = 4000 gives a standard error of sqrt(0.95 * 0.05 / N) = 0.0034 on a coverage,
     so 3 SE = 0.010 is the smallest detectable deviation. The banana's second-order displacement relative to its
     first-order spread is about sigma_theta_end / 2. At chapter 00's 1 mrad, sigma_theta_end ~ 0.067 rad over 4540
     frames: a mean shift of ~0.03 sigma, a coverage change far below 0.010, so the run can bound the effect but not
     detect it. Near sigma_theta_end = 0.6 rad the shift is ~0.3 sigma, several percent of coverage: detectable
  U1 sigma_r = 1 mrad: tangent coverage within 0.95 +- 3 SE
  U2 sigma_r = 1 mrad: the first-order tangent covariance (rho_x, rho_z, theta_y block) and the Monte Carlo covariance
     of the tangent vectors differ by <= 10 % in the Frobenius norm
  U3 sigma_r = 1 mrad: Cartesian coverage within 0.95 +- 3 SE (no detectable banana at chapter 00's noise)
  U4 at the level whose sigma_r * sqrt(frames) is closest to 0.6 rad: tangent coverage within 0.95 +- 0.02
  U5 same level: Cartesian coverage differs from 0.95 by at least 0.03
  U6 no NaN or inf in any Monte Carlo pose
Registered after the owner's ruling of 2026-12-20 (G3 is a finding about GTSAM; P2, U5 and P5 retired):
  P2r (registered after the owner's ruling of 2026-12-20) with the series threshold set to 1e-8 rad, the error of
     jr_se3 against the expm reference is the rounding of its closed-form coefficients and nothing else: for every
     angle, J_wrong - J_ref equals sum_k (c_k(float64 closed form) - c_k(series)) M_k, with c_k = B, C, D, E of
     Sola eqs. 145 and 180 written out here and M_k the matrices each multiplies, to 1e-14 absolute (P2 measured the
     reference floor at 6e-16; the products add rounding of the same order). Where a numerator rounds to exactly 0
     this is the dropped term itself (B t / 2 dominates near 1e-8 rad, D t^2 / 24 near 1e-4). Held-out data: 80
     angles from 10^-8.95 to 10^-1.05 rad, half a step off P2's grid, below 0.2 so the series is exact to 3e-15, and
     a new direction (seed 31)
  U5r (registered after the owner's ruling of 2026-12-20) at a fixed 10 mrad per frame, on the whole of KITTI 00 in
     both runs, with seed 3000 (P6 used 2000) and the poses at frames 50, 150, ... (P6 scored multiples of 100): the
     lowest Cartesian coverage over the n poses is below 0.95 - z SE, z = Phi^-1(1 - 0.01 / (2 n)) (Bonferroni: under
     a right ellipse, the chance that any of the n poses falls that low is 1 %), and below the lowest tangent coverage
  P5r (registered after the owner's ruling of 2026-12-20) one claim per noise level, on fixed frame ranges that do
     not change between smoke and full run, new seeds 4020 and 4010:
     (a) 20 mrad over frames 0 to 1000 (where P5's cause was found): with the Monte Carlo's own mean and covariance,
         the tangent 95 % region holds less than 0.95 - 3 SE (the shape is not Gaussian)
     (b) 10 mrad over all of KITTI 00 (where P5 failed): with its own mean and covariance the tangent region holds
         0.95 +- 3 SE, and the largest of the three variance ratios MC / first-order exceeds 1 + 3 sqrt(2 / (N - 1))
         (the first-order covariance is too small, beyond the sampling error of a variance from N runs)
Smoke (--smoke): KITTI frames cut to the first 1000 (not for U5r and P5r, whose frame ranges are fixed); every statistic keeps N = 4000 runs and every other check is
unchanged.
Run: python chapters/03-lie-groups/validate.py [--smoke]
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # 4000 stacked 4x4 products: 20x faster on one thread
import sys
from functools import reduce
from pathlib import Path
import numpy as np
import gtsam
from scipy.linalg import expm
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from scipy.stats import chi2, norm as _norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamkit import datasets, lie, pose


def ch01_R_to_rotvec(R):
    """The arccos version of pose.R_to_rotvec that chapter 01 shipped, kept here as the failure this chapter shows.
    The library now delegates to lie.log_so3."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - th < 1e-6:
        # sin(th) ~ 0: the antisymmetric part vanishes, so use R = 2 a a^T - I (+ small terms)
        B = (R + np.eye(3)) / 2
        a = B[np.argmax(np.diag(B))]
        a = a / np.linalg.norm(a)
        # fix the sign with the remaining antisymmetric part when it is above noise
        s = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if a @ s < 0:
            a = -a
        return th * a
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])

R = Results(__file__)
rng = np.random.default_rng(3)
EDGE = [0.0, 1e-12, 1e-8, 1e-4, 0.2 * (1 - 1e-12), 0.2, np.pi - 1e-9, np.pi]
GROUPS = (lie.SO3, lie.SE3, lie.Sim3)
P = lie.GTSAM_PERM


def rand_tangent(G, th):
    a = rng.normal(size=3)
    w = th * a / np.linalg.norm(a)
    if G.dim == 3:
        return w
    return np.concatenate([2 * rng.normal(size=3), w] + ([[rng.uniform(-1, 1)]] if G.dim == 7 else []))


def hatm(G, x):
    return lie.hat(x) if G.dim == 3 else lie.hat_se3(x) if G.dim == 6 else lie.hat_sim3(x)


def sample(G, lo, hi, n=200, edge=EDGE):
    return [rand_tangent(G, th) for th in list(rng.uniform(lo, hi, n)) + [e for e in edge if lo <= e <= hi]]


# ---- G1: exp against scipy.linalg.expm ----
g1 = {}
for G in GROUPS:
    errs = []
    for x in sample(G, 0, np.pi):
        X = G.exp(x)
        errs.append(np.abs(X - expm(hatm(G, x))).max() / max(1, np.abs(X).max()))
    g1[G.name] = max(errs)
R.check("G1 exp equals scipy expm", max(g1.values()) <= 1e-12, ", ".join(f"{k} {v:.1e}" for k, v in g1.items()))
R["g1_max"] = f"{max(g1.values()):.0e}"

# ---- G2: SO(3) against scipy Rotation ----
e_exp = e_log = 0.0
for w in sample(lie.SO3, 0, np.pi - 1e-6):
    Rw = Rotation.from_rotvec(w)
    e_exp = max(e_exp, np.abs(lie.exp_so3(w) - Rw.as_matrix()).max())
    e_log = max(e_log, np.abs(lie.log_so3(Rw.as_matrix()) - Rw.as_rotvec()).max())
R.check("G2 SO(3) equals scipy Rotation", max(e_exp, e_log) <= 1e-12, f"exp {e_exp:.1e}, log {e_log:.1e}")
R["g2_max"] = f"{max(e_exp, e_log):.0e}"

# ---- G3: GTSAM, tangent order swapped ----
g3 = dict.fromkeys(["Rot3 Expmap", "Rot3 Logmap", "Expmap", "Logmap", "ExpmapDerivative", "LogmapDerivative", "AdjointMap"], 0.0)
for xi in sample(lie.SE3, 1e-3, np.pi - 1e-3, edge=[]):
    T = lie.exp_se3(xi)
    gT = gtsam.Pose3(T)
    pairs = {
        "Rot3 Expmap": (gtsam.Rot3.Expmap(xi[3:]).matrix(), lie.exp_so3(xi[3:])),
        "Rot3 Logmap": (gtsam.Rot3.Logmap(gtsam.Rot3(T[:3, :3])), lie.log_so3(T[:3, :3])),
        "Expmap": (gtsam.Pose3.Expmap(P @ xi).matrix(), T),
        "Logmap": (P.T @ gtsam.Pose3.Logmap(gT), xi),
        "ExpmapDerivative": (P.T @ gtsam.Pose3.ExpmapDerivative(P @ xi) @ P, lie.jr_se3(xi)),
        "LogmapDerivative": (P.T @ gtsam.Pose3.LogmapDerivative(gT) @ P, lie.jr_inv_se3(xi)),
        "AdjointMap": (P.T @ gT.AdjointMap() @ P, lie.Ad_se3(T)),
    }
    for k, (a, b) in pairs.items():
        g3[k] = max(g3[k], np.abs(a - b).max())
R.check("G3 GTSAM agrees after the tangent swap", max(g3.values()) <= 1e-9, ", ".join(f"{k} {v:.0e}" for k, v in g3.items()))
R["g3_max"] = f"{max(g3.values()):.0e}"
# the same comparison without the swap, to show what a silent ordering mistake costs (not a check)
xi = sample(lie.SE3, 0.5, 0.5, n=1, edge=[])[0]
R["g3_noswap_m"] = f"{np.abs(gtsam.Pose3.Expmap(xi).matrix() - lie.exp_se3(xi))[:3, 3].max():.2f}"


# ---- G4: every Jacobian against central differences ----
def jacobian_pairs(G, X, x, p):
    vplus, vminus = (lambda a, d: a + d), (lambda a, b: a - b)
    rp, rm = (lambda A, d: lie.plus(G, A, d)), (lambda B, A: lie.minus(G, B, A))
    lp, lm = (lambda A, d: lie.plus_left(G, A, d)), (lambda B, A: lie.minus_left(G, B, A))
    Y = G.exp(rand_tangent(G, 0.7))
    Jx, Jy = lie.jac_compose(G, X, Y)
    Ja, Jp = lie.jac_act(G, X, p)
    n = G.dim
    return [
        ("jr", G.jr(x), lie.numdiff(G.exp, x, vplus, rm, n)),
        ("jl", G.jl(x), lie.numdiff(G.exp, x, vplus, lm, n)),
        ("jr_inv", G.jr_inv(x), lie.numdiff(G.log, G.exp(x), rp, vminus, n)),
        ("jl_inv", G.jl_inv(x), lie.numdiff(G.log, G.exp(x), lp, vminus, n)),
        ("inverse", lie.jac_inverse(G, X), lie.numdiff(G.inv, X, rp, rm, n)),
        ("compose_X", Jx, lie.numdiff(lambda A: A @ Y, X, rp, rm, n)),
        ("compose_Y", Jy, lie.numdiff(lambda B: X @ B, Y, rp, rm, n)),
        ("act_X", Ja, lie.numdiff(lambda A: lie.act(A, p), X, rp, vminus, n)),
        ("act_p", Jp, lie.numdiff(lambda q: lie.act(X, q), p, vplus, vminus, 3)),
    ]


g4, n4 = {}, 0
elements = {}
for G in GROUPS:
    elements[G.name] = [(G.exp(rand_tangent(G, rng.uniform(0, np.pi - 0.01))), x, rng.normal(size=3))
                        for x in sample(G, 0, np.pi - 0.01, n=50, edge=EDGE[:6])]
    for X, x, p in elements[G.name]:
        for name, A, N in jacobian_pairs(G, X, x, p):
            k = f"{G.name} {name}"
            g4[k] = max(g4.get(k, 0.0), np.abs(A - N).max() / max(1, np.abs(A).max()))
            n4 += 1
worst = max(g4, key=g4.get)
R.check("G4 every Jacobian equals central differences", g4[worst] <= 1e-6,
        f"{n4} comparisons, {len(g4)} Jacobians, worst {worst} {g4[worst]:.1e}")
R["g4_n"], R["g4_kinds"], R["g4_max"], R["g4_worst"] = n4, len(g4), f"{g4[worst]:.0e}", worst

# ---- G5: the tester can fail ----
def jr_so3_broken(w):
    K, th = lie.hat(w), np.linalg.norm(w)
    return np.eye(3) + lie._B(th) * K + lie._C(th) * K @ K      # first-order sign flipped


vp = lambda a, d: a + d
so3_rm = lambda B, A: lie.minus(lie.SO3, B, A)
ga = min(np.abs(jr_so3_broken(x) - lie.numdiff(lie.exp_so3, x, vp, so3_rm, 3)).max()
         for _, x, _ in elements["SO(3)"] if np.linalg.norm(x) > 0.1)
G = lie.SE3
lp, lm = (lambda A, d: lie.plus_left(G, A, d)), (lambda B, A: lie.minus_left(G, B, A))
gb, gc = np.inf, 0.0
for X, x, _ in elements["SE(3)"]:
    Y = lie.exp_se3(x)
    f = lambda A: A @ Y
    num_left = lie.numdiff(f, X, lp, lm, 6)
    J = lie.jac_compose(G, X, Y)[0]
    gb = min(gb, np.abs(J - num_left).max())
    J_left = lie.Ad_se3(X @ Y) @ J @ np.linalg.inv(lie.Ad_se3(X))     # Sola eq. 46
    gc = max(gc, np.abs(J_left - num_left).max() / max(1, np.abs(J_left).max()))
R.check("G5 the tester catches a wrong sign and a wrong side", ga > 1e-3 and gb > 1e-3 and gc <= 1e-6,
        f"(a) broken sign, smallest error {ga:.2f}; (b) right Jacobian on a left tester, smallest error {gb:.2f}; "
        f"(c) converted by eq. 46, {gc:.1e}")
R["g5_sign_err"], R["g5_side_err"] = f"{ga:.2f}", f"{gb:.2f}"

# ---- P1: log near pi ----
a = rng.normal(size=3)
a /= np.linalg.norm(a)
dlist = np.logspace(-10, 0, 61)


def naive_log(Rm):
    th = np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))
    return th / (2 * np.sin(th)) * lie.vee(Rm - Rm.T)


p1 = {"naive": [], "ch01": [], "course": [], "scipy": []}
for d in dlist:
    w = (np.pi - d) * a
    Rm = Rotation.from_rotvec(w).as_matrix()
    for k, est in [("naive", naive_log(Rm)), ("ch01", ch01_R_to_rotvec(Rm)), ("course", lie.log_so3(Rm)),
                   ("scipy", Rotation.from_matrix(Rm).as_rotvec())]:
        p1[k].append(np.linalg.norm(est - w))
p1 = {k: np.array(v) for k, v in p1.items()}
R.check("P1 log near pi", p1["course"].max() <= 1e-13 and p1["naive"].max() > 1e-3,
        f"course max {p1['course'].max():.1e}, naive max {p1['naive'].max():.1e}, "
        f"chapter 01 R_to_rotvec max {p1['ch01'].max():.1e}, scipy max {p1['scipy'].max():.1e}")
R["p1_course_max"], R["p1_naive_max"] = f"{p1['course'].max():.0e}", f"{p1['naive'].max():.0e}"
R["p1_ch01_max"], R["p1_scipy_max"] = f"{p1['ch01'].max():.0e}", f"{p1['scipy'].max():.0e}"
R["p1_ch01_at"] = f"{dlist[np.argmax(p1['ch01'])]:.0e}"


# ---- P2: the series threshold of the SE(3) Jacobian ----
def jr_reference(xi):
    M = np.zeros((12, 12))
    M[:6, :6], M[:6, 6:] = -lie.ad_se3(xi), np.eye(6)
    return expm(M)[:6, 6:]                       # sum (-ad)^n / (n+1)!  (Van Loan's block trick)


tlist = np.logspace(-9, 0, 91)
u = rng.normal(size=3)
u /= np.linalg.norm(u)
rho = rng.normal(size=3)
rho /= np.linalg.norm(rho)
p2 = {"course": [], "wrong": [], "gtsam": []}
for th in tlist:
    xi = np.concatenate([rho, th * u])
    ref = jr_reference(xi)
    p2["course"].append(np.abs(lie.jr_se3(xi) - ref).max())
    p2["gtsam"].append(np.abs(P.T @ gtsam.Pose3.ExpmapDerivative(P @ xi) @ P - ref).max())
    keep, lie.SERIES_BELOW = lie.SERIES_BELOW, 1e-8      # the same code with the threshold of exp_so3
    p2["wrong"].append(np.abs(lie.jr_se3(xi) - ref).max())
    lie.SERIES_BELOW = keep
p2 = {k: np.array(v) for k, v in p2.items()}
R.check("P2 small-angle threshold of the SE(3) Jacobian", p2["course"].max() <= 1e-12 and p2["wrong"].max() >= 1e-4,
        f"threshold 0.2: max {p2['course'].max():.1e}; threshold 1e-8: max {p2['wrong'].max():.1e} "
        f"at {tlist[np.argmax(p2['wrong'])]:.0e} rad; GTSAM: max {p2['gtsam'].max():.1e}")
R["p2_course_max"], R["p2_wrong_max"] = f"{p2['course'].max():.0e}", f"{p2['wrong'].max():.0e}"
R["p2_wrong_at"] = f"{tlist[np.argmax(p2['wrong'])]:.0e}"
R["p2_gtsam_max"], R["p2_gtsam_at"] = f"{p2['gtsam'].max():.0e}", f"{tlist[np.argmax(p2['gtsam'])]:.0e}"
R["p2_wrong_1e5"] = f"{p2['wrong'][np.argmin(np.abs(tlist - 1e-5))]:.0e}"

# ---- P2r (registered after the owner's ruling of 2026-12-20): the error is the coefficients' rounding ----
closed = dict(B=lambda t: (1 - np.cos(t)) / t**2, C=lambda t: (t - np.sin(t)) / t**3,
              D=lambda t: (1 - t**2 / 2 - np.cos(t)) / t**4, E=lambda t: (t - np.sin(t) - t**3 / 6) / t**5)
series = dict(B=lie._B, C=lie._C, D=lie._D, E=lie._E)       # Taylor series below 0.2 rad (the course threshold)


def coef_mats(xi):
    """M_k of J_r(xi) = J_l(-xi) = [[I + B K + C K^2, Q], [0, same]], Q from Sola eq. 180, as 6x6 blocks."""
    Pm, W = lie.hat(-xi[:3]), lie.hat(-xi[3:])
    WP, PW, WPW = W @ Pm, Pm @ W, W @ Pm @ W
    Z = np.zeros((3, 3))
    blk = lambda tl, tr: np.block([[tl, tr], [Z, tl]])
    return dict(B=blk(W, Z), C=blk(W @ W, WP + PW + WPW),
                D=blk(Z, -(W @ WP + PW @ W - 3 * WPW) - 0.5 * (WPW @ W + W @ WPW)),
                E=blk(Z, 1.5 * (WPW @ W + W @ WPW)))


rng_p2r = np.random.default_rng(31)
u_r = rng_p2r.normal(size=3); u_r /= np.linalg.norm(u_r)
rho_r = rng_p2r.normal(size=3); rho_r /= np.linalg.norm(rho_r)
t_r = np.logspace(-8.95, -1.05, 80)
p2r_res, p2r_err, p2r_dom = [], [], []
with np.errstate(all="ignore"):
    for th in t_r:
        xi = np.concatenate([rho_r, th * u_r])
        ref = jr_reference(xi)
        keep, lie.SERIES_BELOW = lie.SERIES_BELOW, 1e-8
        Jw = lie.jr_se3(xi)
        lie.SERIES_BELOW = keep
        M = coef_mats(xi)
        parts = {k: (closed[k](th) - float(series[k](th))) * M[k] for k in M}
        pred = sum(parts.values())
        p2r_res.append(np.abs((Jw - ref) - pred).max())
        p2r_err.append(np.abs(Jw - ref).max())
        p2r_dom.append(max(parts, key=lambda k: np.abs(parts[k]).max()))
p2r_res, p2r_err = np.array(p2r_res), np.array(p2r_err)
kx = int(np.argmax(p2r_err))
R.check("P2r (registered after the owner's ruling of 2026-12-20) the 1e-8 threshold's error is the coefficients' rounding",
        np.isfinite(p2r_res).all() and p2r_res.max() <= 1e-14,
        f"{len(t_r)} angles: largest error {p2r_err.max():.1e} at {t_r[kx]:.1e} rad (largest term {p2r_dom[kx]}); "
        f"measured minus predicted at most {p2r_res.max():.1e}")
R["p2r_err_max"], R["p2r_at"], R["p2r_dom"] = f"{p2r_err.max():.0e}", f"{t_r[kx]:.0e}", p2r_dom[kx]
R["p2r_res_max"] = f"{p2r_res.max():.0e}"

# ---- post hoc, written on 2026-12-17 after G3 and P2 failed in the smoke run (see ledger.md) ----
# P3: the SE(3) log written with V^-1 = I - W/2 + (1 - A / 2B) W^2 / th^2, A = sin th / th, B = (1 - cos th) / th^2,
# switching to its series below 1e-8 rad. 1 - cos th is the subtraction whose rounding nothing cancels.
def log_se3_cos_form(T):
    w = lie.log_so3(T[:3, :3])
    th, W = np.linalg.norm(w), lie.hat(w)
    if th < 1e-8:
        Vi = np.eye(3) - W / 2 + W @ W / 12
    else:
        A, B = np.sin(th) / th, (1 - np.cos(th)) / th**2
        Vi = np.eye(3) - W / 2 + (1 - A / (2 * B)) / th**2 * W @ W
    return np.concatenate([Vi @ T[:3, 3], w])


p3 = {"course": [], "cos": []}
with np.errstate(all="ignore"):                 # B = 0 below about 1.5e-8 rad: the division is the failure measured
    for th in tlist:
        xi = np.concatenate([rho, th * u])
        Tx = expm(lie.hat_se3(xi))              # an exp that shares no code with slamkit
        p3["course"].append(np.abs(lie.log_se3(Tx) - xi).max())
        p3["cos"].append(np.abs(log_se3_cos_form(Tx) - xi).max())
p3 = {k: np.nan_to_num(np.array(v), nan=np.inf) for k, v in p3.items()}
R.check("P3 (post hoc) SE(3) log with 1 - cos th and the 1e-8 threshold",
        p3["course"].max() <= 1e-12 and p3["cos"].max() >= 1e-6,
        f"lie.log_se3 max {p3['course'].max():.1e}; cosine form max {p3['cos'].max():.1e} at "
        f"{tlist[np.argmax(p3['cos'])]:.0e} rad, {p3['cos'][np.argmin(np.abs(tlist - 1e-6))]:.1e} at 1e-6 rad")
R["p3_course_max"], R["p3_cos_max"] = f"{p3['course'].max():.0e}", f"{p3['cos'].max():.0e}"
R["p3_cos_1e6"] = f"{p3['cos'][np.argmin(np.abs(tlist - 1e-6))]:.0e}"
R["p3_cos_1e4"] = f"{p3['cos'][np.argmin(np.abs(tlist - 1e-4))]:.0e}"

# P4: GTSAM's log disagrees only near pi (the test that found G3's cause)
g4n = {"far": 0.0, "near": 0.0}
for key, lo_, hi_ in [("far", 1e-3, np.pi - 0.04), ("near", np.pi - 0.04, np.pi - 1e-3)]:
    for xi in sample(lie.SE3, lo_, hi_, n=300, edge=[]):
        T_ = lie.exp_se3(xi)
        g4n[key] = max(g4n[key], np.abs(P.T @ gtsam.Pose3.Logmap(gtsam.Pose3(T_)) - xi).max(),
                       np.abs(P.T @ gtsam.Pose3.LogmapDerivative(gtsam.Pose3(T_)) @ P - lie.jr_inv_se3(xi)).max())
R.check("P4 (post hoc) GTSAM's log disagrees only within 0.04 rad of pi", g4n["far"] <= 1e-9 and g4n["near"] > 1e-6,
        f"below pi - 0.04: {g4n['far']:.1e}; within 0.04 of pi: {g4n['near']:.1e}")
R["p4_far"], R["p4_near"] = f"{g4n['far']:.0e}", f"{g4n['near']:.0e}"
a_known = (np.pi - 0.03) * a
R["p4_gtsam_known"] = f"{np.linalg.norm(gtsam.Rot3.Logmap(gtsam.Rot3(Rotation.from_rotvec(a_known).as_matrix())) - a_known):.0e}"

# ---- U: pose uncertainty on KITTI 00 ----
T = datasets.kitti_poses("00")
if SMOKE:
    T = T[:1000]
dT = pose.inv_T(T[:-1]) @ T[1:]
K = len(dT)
N, sig_t = 4000, 0.02
levels = [0.5, 1, 2, 3, 5, 7, 10, 14, 20]
se = np.sqrt(0.95 * 0.05 / N)
print(f"U0 answerability: N = {N}, SE = {se:.4f}, 3 SE = {3 * se:.4f}; frames {K}; "
      f"sigma_theta_end at 1 mrad = {1e-3 * np.sqrt(K):.3f} rad")
Tn = reduce(np.matmul, dT, T[0])                # the noise-free end of the same chain
i3 = np.ix_([0, 2, 4], [0, 2, 4])
k2, k3 = chi2.ppf(0.95, 2), chi2.ppf(0.95, 3)
route = T[::10, :3, 3][:, [0, 2]]
s_hi = levels[int(np.argmin([abs(s * 1e-3 * np.sqrt(K) - 0.6) for s in levels]))]   # U4/U5's level, fixed by K alone


def Qof(s_r):
    return np.diag([sig_t**2] * 3 + [0.0, (s_r * 1e-3) ** 2, 0.0])


def score(Tb, S, Tm):
    """Both Gaussians against Monte Carlo poses Tm around the noise-free pose Tb with tangent covariance S."""
    d = np.array([lie.log_se3(pose.inv_T(Tb) @ X) for X in Tm])[:, [0, 2, 4]]
    S3 = S[i3]
    Cc = (Tb[:3, :3] @ S[:3, :3] @ Tb[:3, :3].T)[np.ix_([0, 2], [0, 2])]
    tb = Tb[[0, 2], 3]
    e = Tm[:, [0, 2], 3] - tb
    # the tangent Gaussian pushed through Exp: its 95 % highest-density region in the (x, z) plane
    lam, V = np.linalg.eigh(S)
    dd = np.random.default_rng(7).standard_normal((40000, 6)) @ (V * np.sqrt(np.clip(lam, 0, None))).T
    pt = (Tb @ lie.exp_se3(dd))[:, [0, 2], 3]
    pm = Tm[:, [0, 2], 3]
    lo, hi = np.minimum(pt.min(0), pm.min(0)), np.maximum(pt.max(0), pm.max(0))
    pad = 0.1 * (hi - lo)
    H, xe, ye = np.histogram2d(pt[:, 0], pt[:, 1], bins=160, range=[[lo[0] - pad[0], hi[0] + pad[0]], [lo[1] - pad[1], hi[1] + pad[1]]])
    H = gaussian_filter(H, 3.0)
    lev = np.quantile(H[np.clip(np.searchsorted(xe, pt[:, 0]) - 1, 0, 159), np.clip(np.searchsorted(ye, pt[:, 1]) - 1, 0, 159)], 0.05)
    fig_tmp = plt.figure()
    cs = plt.contour((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, H.T, levels=[lev])
    segs = [sg for sg in cs.allsegs[0] if len(sg) > 5]
    plt.close(fig_tmp)
    lam2, V2 = np.linalg.eigh(Cc)
    ang = np.linspace(0, 2 * np.pi, 121)
    ell = tb[:, None] + (V2 * np.sqrt(k2 * lam2)) @ np.vstack([np.cos(ang), np.sin(ang)])
    return dict(sth=float(np.sqrt(S[4, 4])),
                cov_t=float(np.mean(np.einsum("ni,ij,nj->n", d, np.linalg.inv(S3), d) <= k3)),
                cov_c=float(np.mean(np.einsum("ni,ij,nj->n", e, np.linalg.inv(Cc), e) <= k2)),
                rel=float(np.linalg.norm(np.cov(d.T) - S3) / np.linalg.norm(S3)),
                bias_t=float(np.sqrt(d.mean(0) @ np.linalg.solve(S3, d.mean(0)))),
                bias_c=float(np.sqrt(e.mean(0) @ np.linalg.solve(Cc, e.mean(0)))), bias_c_m=float(np.linalg.norm(e.mean(0))),
                pm=pm, segs=segs, ell=ell.T, d=d, e=e)


# P6 (post hoc, after U5 failed in the full run): score both Gaussians all along the route at the high level
Q = Qof(s_hi)
lamq, Vq = np.linalg.eigh(Q)
Lq = Vq * np.sqrt(np.clip(lamq, 0, None))
rng6 = np.random.default_rng(2000)
X6, Tb, S6, rows = np.broadcast_to(T[0], (N, 4, 4)).copy(), T[0].copy(), np.zeros((6, 6)), []
for k, D in enumerate(dT, 1):
    X6 = X6 @ D @ lie.exp_se3(rng6.standard_normal((N, 6)) @ Lq.T)
    Tb = Tb @ D
    A = lie.Ad_se3(pose.inv_T(D))
    S6 = A @ S6 @ A.T + Q
    if k % 100 == 0 or k == K:
        Cb = (Tb[:3, :3] @ S6[:3, :3] @ Tb[:3, :3].T)[np.ix_([0, 2], [0, 2])]
        eb = X6[:, [0, 2], 3] - Tb[[0, 2], 3]
        db = np.array([lie.log_se3(pose.inv_T(Tb) @ X) for X in X6])[:, [0, 2, 4]]
        Sb = S6[i3]
        rows.append((k, np.mean(np.einsum("ni,ij,nj->n", db, np.linalg.inv(Sb), db) <= k3),
                     np.mean(np.einsum("ni,ij,nj->n", eb, np.linalg.inv(Cb), eb) <= k2),
                     np.sqrt(db.mean(0) @ np.linalg.solve(Sb, db.mean(0))), np.sqrt(eb.mean(0) @ np.linalg.solve(Cb, eb.mean(0)))))
rows = np.array(rows)
spread_t, spread_c = np.ptp(rows[:, 1]), np.ptp(rows[:, 2])
R.check("P6 (post hoc) along the route the Cartesian coverage depends on the place, the tangent one does not",
        spread_c > 0.05 and spread_c >= 2 * spread_t and rows[:, 3].max() < 0.1,
        f"{len(rows)} frames at {s_hi:g} mrad: Cartesian {rows[:, 2].min():.3f} to {rows[:, 2].max():.3f}, tangent "
        f"{rows[:, 1].min():.3f} to {rows[:, 1].max():.3f}; mean offset Cartesian up to {rows[:, 4].max():.2f} sd, tangent up to {rows[:, 3].max():.2f} sd")
R["p6_n"], R["p6_c_min"], R["p6_c_max"] = len(rows), f"{rows[:, 2].min():.3f}", f"{rows[:, 2].max():.3f}"
R["p6_t_min"], R["p6_t_max"] = f"{rows[:, 1].min():.3f}", f"{rows[:, 1].max():.3f}"
R["p6_bias_c_max"], R["p6_bias_t_max"] = f"{rows[:, 4].max():.2f}", f"{rows[:, 3].max():.2f}"
Fw = int(rows[np.argmin(rows[:, 2]), 0])        # the frame where the Cartesian ellipse is worst: the figures show it
R["p6_c_worst_frame"] = Fw
f, ax = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True)
ax[0].axhspan(0.95 - 3 * se, 0.95 + 3 * se, color="#eeeeee", lw=0)
ax[0].axhline(0.95, color=REF, lw=0.8)
ax[0].plot(rows[:, 0], rows[:, 1], color=C[0], marker="o", ms=2.5, label="tangent Gaussian")
ax[0].plot(rows[:, 0], rows[:, 2], color=C[1], ls="--", marker="s", ms=2.5, label="Cartesian Gaussian")
ax[0].set_ylabel("inside the 95 % region")
ax[1].plot(rows[:, 0], rows[:, 3], color=C[0], marker="o", ms=2.5)
ax[1].plot(rows[:, 0], rows[:, 4], color=C[1], ls="--", marker="s", ms=2.5)
ax[1].set_ylabel("mean offset (sd)")
ax[1].set_xlabel("frame")
f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
R.fig(f, "along-route")

# the noise levels: the pre-registered checks use the end pose; the same seed run to frame Fw gives the figures' other place
out, finite = [], True
TFw = reduce(np.matmul, dT[:Fw], T[0])
for s_r in levels:
    seed = 1000 + int(10 * s_r)
    Tm = lie.sample_end_poses(T[0], dT, Qof(s_r), N, np.random.default_rng(seed))
    finite &= bool(np.isfinite(Tm).all())
    o = score(Tn, lie.propagate_cov(dT, Qof(s_r)), Tm)
    o["s_r"] = s_r
    o["w"] = score(TFw, lie.propagate_cov(dT[:Fw], Qof(s_r)),
                   lie.sample_end_poses(T[0], dT[:Fw], Qof(s_r), N, np.random.default_rng(seed)))
    out.append(o)
    print(f"  sigma_r {s_r:5.1f} mrad: sigma_theta_end {np.degrees(o['sth']):6.2f} deg, tangent coverage "
          f"{o['cov_t']:.4f}, Cartesian {o['cov_c']:.4f}, covariance difference {o['rel']:.3f}; "
          f"at frame {Fw}: {o['w']['cov_t']:.4f}, {o['w']['cov_c']:.4f}")
    R[f"cov_t_{s_r:g}"], R[f"cov_c_{s_r:g}"] = f"{o['cov_t']:.3f}", f"{o['cov_c']:.3f}"
    R[f"sth_deg_{s_r:g}"] = f"{np.degrees(o['sth']):.1f}"
    R[f"w_cov_t_{s_r:g}"], R[f"w_cov_c_{s_r:g}"] = f"{o['w']['cov_t']:.3f}", f"{o['w']['cov_c']:.3f}"
    R[f"w_sth_deg_{s_r:g}"] = f"{np.degrees(o['w']['sth']):.1f}"

one = out[levels.index(1)]
hi_o = out[levels.index(s_hi)]
R.check("U1 tangent coverage at 1 mrad", abs(one["cov_t"] - 0.95) <= 3 * se, f"{one['cov_t']:.4f} (bound 0.95 +- {3 * se:.4f})")
R.check("U2 first-order covariance at 1 mrad", one["rel"] <= 0.10, f"relative Frobenius difference {one['rel']:.3f}")
R.check("U3 Cartesian coverage at 1 mrad", abs(one["cov_c"] - 0.95) <= 3 * se, f"{one['cov_c']:.4f}")
R.check("U4 tangent coverage at the high level", abs(hi_o["cov_t"] - 0.95) <= 0.02,
        f"{hi_o['s_r']} mrad, sigma_theta_end {np.degrees(hi_o['sth']):.1f} deg: {hi_o['cov_t']:.4f}")
R.check("U5 Cartesian coverage at the high level is off", abs(hi_o["cov_c"] - 0.95) >= 0.03,
        f"{hi_o['s_r']} mrad: {hi_o['cov_c']:.4f}")
R.check("U6 finite", finite, "no NaN or inf in any Monte Carlo pose")
# P5 (post hoc, after U4 failed in the smoke run): is the first-order covariance wrong, or the shape not Gaussian?
dh, eh = hi_o["d"], hi_o["e"]
var_ratio = np.diag(np.cov(dh.T)) / np.diag(lie.propagate_cov(dT, Qof(s_hi))[i3])


def own_cov(x, k):
    c = x - x.mean(0)
    return np.mean(np.einsum("ni,ij,nj->n", c, np.linalg.inv(np.cov(x.T)), c) <= k)


own_t, own_c = own_cov(dh, k3), own_cov(eh, k2)
c0 = dh[:, 1] - dh[:, 1].mean()
kurt = np.mean(c0**4) / np.mean(c0**2) ** 2 - 3
R.check("P5 (post hoc) at the high level the covariance is right and the shape is not Gaussian",
        np.all(np.abs(var_ratio - 1) <= 0.1) and own_t < 0.95 - 3 * se,
        f"variance ratios MC/first-order {np.round(var_ratio, 3).tolist()}; coverage with the Monte Carlo's own mean and "
        f"covariance: tangent {own_t:.4f}, Cartesian {own_c:.4f}; along-track excess kurtosis {kurt:.2f}")
R["p5_ratio_min"], R["p5_ratio_max"] = f"{var_ratio.min():.2f}", f"{var_ratio.max():.2f}"

# ---- U5r, P5r (registered after the owner's ruling of 2026-12-20): fixed levels and frame ranges, new seeds ----
T_all = datasets.kitti_poses("00")
dT_all = pose.inv_T(T_all[:-1]) @ T_all[1:]
Q10 = Qof(10)
lam10, V10 = np.linalg.eigh(Q10)
L10 = V10 * np.sqrt(np.clip(lam10, 0, None))
rng_u = np.random.default_rng(3000)
Xu, Tbu, Su, u5r = np.broadcast_to(T_all[0], (N, 4, 4)).copy(), T_all[0].copy(), np.zeros((6, 6)), []
for k, D in enumerate(dT_all, 1):
    Xu = Xu @ D @ lie.exp_se3(rng_u.standard_normal((N, 6)) @ L10.T)
    Tbu = Tbu @ D
    A = lie.Ad_se3(pose.inv_T(D))
    Su = A @ Su @ A.T + Q10
    if k % 100 == 50:
        Cb = (Tbu[:3, :3] @ Su[:3, :3] @ Tbu[:3, :3].T)[np.ix_([0, 2], [0, 2])]
        eb = Xu[:, [0, 2], 3] - Tbu[[0, 2], 3]
        db = np.array([lie.log_se3(pose.inv_T(Tbu) @ X) for X in Xu])[:, [0, 2, 4]]
        u5r.append((k, np.mean(np.einsum("ni,ij,nj->n", db, np.linalg.inv(Su[i3]), db) <= k3),
                    np.mean(np.einsum("ni,ij,nj->n", eb, np.linalg.inv(Cb), eb) <= k2)))
u5r = np.array(u5r)
z_u = _norm.ppf(1 - 0.01 / (2 * len(u5r)))
ku = int(np.argmin(u5r[:, 2]))
R.check("U5r (registered after the owner's ruling of 2026-12-20) at 10 mrad the Cartesian coverage is off somewhere "
        "along the route", u5r[:, 2].min() < 0.95 - z_u * se and u5r[:, 2].min() < u5r[:, 1].min(),
        f"{len(u5r)} poses: lowest Cartesian {u5r[:, 2].min():.3f} at frame {int(u5r[ku, 0])} (bound "
        f"{0.95 - z_u * se:.3f}, z = {z_u:.2f}), lowest tangent {u5r[:, 1].min():.3f}")
R["u5r_n"], R["u5r_c_min"], R["u5r_c_frame"] = len(u5r), f"{u5r[:, 2].min():.3f}", int(u5r[ku, 0])
R["u5r_t_min"], R["u5r_bound"] = f"{u5r[:, 1].min():.3f}", f"{0.95 - z_u * se:.3f}"
p5r = {}
for s_r, nfr, seed in [(20, 1000, 4020), (10, len(dT_all), 4010)]:
    dTs = dT_all[:nfr]
    Tm = lie.sample_end_poses(T_all[0], dTs, Qof(s_r), N, np.random.default_rng(seed))
    Tb = reduce(np.matmul, dTs, T_all[0])
    dd = np.array([lie.log_se3(pose.inv_T(Tb) @ X) for X in Tm])[:, [0, 2, 4]]
    vr = np.diag(np.cov(dd.T)) / np.diag(lie.propagate_cov(dTs, Qof(s_r))[i3])
    p5r[s_r] = (own_cov(dd, k3), vr)
r_hi = 1 + 3 * np.sqrt(2 / (N - 1))
ok_a = p5r[20][0] < 0.95 - 3 * se
ok_b = abs(p5r[10][0] - 0.95) <= 3 * se and p5r[10][1].max() > r_hi
R.check("P5r (registered after the owner's ruling of 2026-12-20) one claim per noise level", ok_a and ok_b,
        f"(a) 20 mrad, 1000 frames: own-Gaussian tangent coverage {p5r[20][0]:.4f} (bound < {0.95 - 3 * se:.4f}): "
        f"{'pass' if ok_a else 'fail'}; (b) 10 mrad, {len(dT_all)} frames: own coverage {p5r[10][0]:.4f}, variance "
        f"ratios {np.round(p5r[10][1], 3).tolist()} (largest must exceed {r_hi:.3f}): {'pass' if ok_b else 'fail'}")
R["p5r_a_own"], R["p5r_b_own"] = f"{p5r[20][0]:.3f}", f"{p5r[10][0]:.3f}"
R["p5r_a_ratio_max"], R["p5r_b_ratio_max"] = f"{p5r[20][1].max():.3f}", f"{p5r[10][1].max():.3f}"
R["p5r_r_hi"] = f"{r_hi:.3f}"
R["p5_own_t"], R["p5_own_c"], R["p5_kurt"] = f"{own_t:.3f}", f"{own_c:.3f}", f"{kurt:.2f}"
w_hi = hi_o["w"]
R["w_own_c"] = f"{own_cov(w_hi['e'], k2):.3f}"
# mean offsets (Mahalanobis length of the Monte Carlo mean under each first-order Gaussian), reported, not checked
R["hi_bias_t"], R["hi_bias_c"], R["hi_bias_c_m"] = f"{hi_o['bias_t']:.2f}", f"{hi_o['bias_c']:.2f}", f"{hi_o['bias_c_m']:.0f}"
R["w_bias_t"], R["w_bias_c"], R["w_bias_c_m"] = f"{w_hi['bias_t']:.2f}", f"{w_hi['bias_c']:.2f}", f"{w_hi['bias_c_m']:.0f}"
R["one_bias_c"] = f"{one['bias_c']:.2f}"
R["mc_n"], R["frames"], R["sig_t_cm"] = N, K + 1, f"{100 * sig_t:.0f}"
R["se_cov"], R["se3_cov"] = f"{se:.4f}", f"{3 * se:.3f}"
R["hi_level"], R["hi_sth_deg"] = f"{hi_o['s_r']:g}", f"{np.degrees(hi_o['sth']):.0f}"
R["w_hi_sth_deg"] = f"{np.degrees(w_hi['sth']):.0f}"
R["hi_cov_t"], R["hi_cov_c"] = f"{hi_o['cov_t']:.3f}", f"{hi_o['cov_c']:.3f}"
R["w_hi_cov_t"], R["w_hi_cov_c"] = f"{w_hi['cov_t']:.3f}", f"{w_hi['cov_c']:.3f}"
R["one_cov_t"], R["one_cov_c"], R["one_rel_pct"] = f"{one['cov_t']:.3f}", f"{one['cov_c']:.3f}", f"{100 * one['rel']:.1f}"
R["one_sth_deg"] = f"{np.degrees(one['sth']):.1f}"


def js(o):
    return {"sth_deg": round(float(np.degrees(o["sth"])), 1), "cov_t": round(o["cov_t"], 3), "cov_c": round(o["cov_c"], 3),
            "mc": np.round(o["pm"][:600], 1).tolist(), "ell": np.round(o["ell"], 1).tolist(),
            "tan": [np.round(sg[:: max(1, len(sg) // 150)], 1).tolist() for sg in o["segs"]]}


R.data("banana", {"route": np.round(route, 1).tolist(), "frame_w": Fw, "frames": K + 1,
                  "levels": [{"s_r": o["s_r"], "end": js(o), "w": js(o["w"])} for o in out]})

# ---- exercise.py book values ----
dR = dT[:, :3, :3]
ang = np.array([np.linalg.norm(lie.log_so3(r)) for r in dR])
R["kitti_rot_p5"], R["kitti_rot_p95"] = f"{np.percentile(ang, 5):.0e}", f"{np.percentile(ang, 95):.0e}"
R["ex_total_turn_deg"] = f"{np.degrees(sum(np.linalg.norm(lie.log_so3(r)) for r in dR)):.3f}"
R["ex_roundtrip_max"] = f"{max(np.abs(lie.exp_so3(lie.log_so3(r)) - r).max() for r in dR):.1e}"
wx = np.random.default_rng(7).normal(size=(20, 3))
R["ex_jr_fd_max"] = f"{max(np.abs(lie.jr_so3(w) - lie.numdiff(lie.exp_so3, w, vp, so3_rm, 3)).max() for w in wx):.1e}"

# ---- figures ----
f, ax = plt.subplots(1, 3, figsize=(13, 3.7))
fl = 1e-17
for k, lab, c, ls in [("naive", "arccos and antisymmetric part only", C[1], "--"), ("ch01", "chapter 01 R_to_rotvec", C[2], "-."),
                      ("scipy", "scipy Rotation", REF, ":"), ("course", "lie.log_so3", C[0], "-")]:
    ax[0].loglog(dlist, np.maximum(p1[k], fl), color=c, ls=ls, label=lab)
ax[0].set_xlabel(r"distance from $\pi$, $\pi - \theta$ (rad)")
ax[0].set_ylabel("error of the rotation vector (rad)")
ax[0].set_title(r"Log near $\pi$")
ax[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
for k, lab, c, ls in [("wrong", "series below 1e-8 rad", C[1], "--"), ("gtsam", "GTSAM Pose3::ExpmapDerivative", REF, ":"),
                      ("course", "series below 0.2 rad (lie.jr_se3)", C[0], "-")]:
    ax[1].loglog(tlist, np.maximum(p2[k], fl), color=c, ls=ls, label=lab)
ax[1].set_xlabel(r"rotation angle $\theta$ (rad), $|\rho| = 1$ m")
ax[1].set_ylabel("max error of $J_r$")
ax[1].set_title("SE(3) right Jacobian near zero")
ax[1].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
for k, lab, c, ls in [("cos", "with 1 - cos, series below 1e-8 rad", C[1], "--"), ("course", "lie.log_se3", C[0], "-")]:
    ax[2].loglog(tlist, np.clip(p3[k], fl, 1e3), color=c, ls=ls, label=lab)
ax[2].set_xlabel(r"rotation angle $\theta$ (rad), $|\rho| = 1$ m")
ax[2].set_ylabel(r"error of $\rho$ (m)")
ax[2].set_title("SE(3) log near zero (post hoc)")
ax[2].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
R.fig(f, "numerical-failures")

show = [(one["w"], f"1 mrad/frame, frame {Fw}"), (w_hi, f"{s_hi:g} mrad/frame, frame {Fw}"),
        (hi_o, f"{s_hi:g} mrad/frame, last frame ({K})")]
f, ax = plt.subplots(1, 3, figsize=(11, 4.2))
for a_, (o, title) in zip(ax, show):
    a_.plot(route[:, 0], route[:, 1], color="#bbbbbb", lw=0.8)
    a_.scatter(o["pm"][:1500, 0], o["pm"][:1500, 1], s=1.5, color=REF, alpha=0.35, lw=0, label="Monte Carlo poses")
    a_.plot(o["ell"][:, 0], o["ell"][:, 1], color=C[1], ls="--", lw=1.4, label="Cartesian Gaussian, 95 %")
    for j, sg in enumerate(o["segs"]):
        a_.plot(sg[:, 0], sg[:, 1], color=C[0], lw=1.6, label="tangent Gaussian, 95 %" if j == 0 else None)
    a_.set_title(f"{title}\ninside: tangent {o['cov_t']:.3f}, Cartesian {o['cov_c']:.3f}", fontsize=8.5)
    a_.set_aspect("equal")
    a_.set_xlabel("x (m)")
    z0 = np.r_[o["pm"][:, 1], o["ell"][:, 1]]
    x0 = np.r_[o["pm"][:, 0], o["ell"][:, 0]]
    m = 0.15 * max(np.ptp(x0), np.ptp(z0))
    cx, cz, h = (x0.min() + x0.max()) / 2, (z0.min() + z0.max()) / 2, max(np.ptp(x0), np.ptp(z0)) / 2 + m
    a_.set_xlim(cx - h, cx + h)
    a_.set_ylim(cz - h, cz + h)
ax[0].set_ylabel("z (m)")
f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), markerscale=6)
R.fig(f, "banana")
R.write()
