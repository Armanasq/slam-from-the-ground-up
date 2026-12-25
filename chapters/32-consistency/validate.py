"""Chapter 32 lab: is a covariance honest? NEES and NIS with bounds fixed before the run, marginal covariances
recovered from a solved graph and checked against GTSAM, the exact expected NEES of a linear filter with a wrong
model, and NEES of chapter 20's MSCKF on the course simulator and on EuRoC V2_01.

Development before this script (declared): scratch prototypes of the linear filter (scratch/ch32-work/proto_kf.py,
proto_white.py) chose the constants below. With the bias drawn afresh in every run at 0.05 m/s^2 the bias barely moved
the NEES (2.05 against 2), so its spread was raised to 0.5 m/s^2; at that size a white-noise q tuned on the NEES left
the NEES profile inside the 32-run band, and the prototype showed the innovations correlated instead. K5 below is
written from that.

Answerability (A0), computed before anything else was built. The mean NEES of n independent d-dimensional errors is
chi2(n d)/n; if the true error covariance is lambda P it is lambda chi2(n d)/n, and the 95 % band is left with
probability 0.8 at lambda_up = chi2.ppf(.975, nd)/chi2.ppf(.2, nd) and lambda_dn = chi2.ppf(.025, nd)/chi2.ppf(.8, nd).
  simulator, 32 independent runs, velocity (d = 3): lambda_up 1.49, lambda_dn 0.66; pose (d = 6): 1.33, 0.75
  EuRoC V2_01, one run of 112 s: samples 5 s apart from 2 s after the start, 22 of them, velocity (d = 3):
  lambda_up 1.61, lambda_dn 0.60. Independence of samples 5 s apart is tested (E1), not assumed
  My legged-robot EKF (go2-estimator-policy REPORT.md) had mean velocity NEES/3 of 0.33 to 0.56; a variance
  factor that small is below lambda_dn on both, so a covariance as conservative as that one would be detected four
  times in five by either test. A factor of 1.2 either way would not be

Criteria, written before the first run (2026-12-18). Independent answers in brackets.
  H1 the hand example: NEES of e = (0.3, -0.15) against P = [[0.04, 0.02], [0.02, 0.09]] equals 3.375 to 1e-12, and the
     95 % band on the mean of 3 runs equals [0.4122, 4.8165] to 1e-4 [hand arithmetic in the chapter; the closed-form
     chi2(6) CDF 1 - e^(-x/2)(1 + x/2 + x^2/8)]. Fix, 2026-12-20 (ledger.md): 0.4122 was a slip for 1.2373 / 3 =
     0.41245; the code computes it as chi2.ppf(0.025, 6) / 3. Tolerance unchanged
  A1 power of the bands: 20000 simulated 32-run tests (d = 3) at lambda_up and lambda_dn reject with frequency
     0.80 +- 0.015 [the definition of power; chi2 draws, not the quantile function]
  L1 linear position graph on KITTI 00's keyframes with known rotations: its information matrix equals
     kron(L_w + e0 e0^T / s_p^2, I3), L_w the weighted graph Laplacian, to 1e-9 relative [SLAM Handbook eq. 6.52]
  L2 GTSAM Marginals on the same graph (BetweenFactorPoint3, PriorFactorPoint3) equal the dense inverse, every
     keyframe block, to 1e-9 relative (Frobenius) [GTSAM 4.2]
  L3 2000 noise draws of that graph: mean NEES of the last keyframe inside the 95 % band for 2000 runs of d = 3, and
     mean joint NEES of all keyframes inside the band for d = 3 n [linear Gaussian: the inverse information is the
     exact covariance]
  L4 every factor entered twice: the estimate is unchanged to 1e-6 m and every draw's last-keyframe NEES is twice the
     single-entry value to 1e-6 relative [algebra: H doubles, J^T W z doubles]. 1e-6, not machine precision, because
     the prior (weight 1e6) against edge weights of 100 to 400 makes H ill-conditioned and the two solves round apart.
     Fix, 2026-12-20 (ledger.md): the code had doubled the edges but entered the prior once; it now doubles the prior too
  G1 chapter 05's KITTI 00 pose graph (stride 10, seed 0, prior on keyframe 0) solved by LM: the marginal of every
     keyframe from the Cholesky factor (cov_from_factor) and from opt.marginal_cov equals the dense inverse to 1e-6
     relative (Frobenius, per block: keyframe 0's block is about 1e-6 m^2 against entries of order 1e2 m^2 elsewhere,
     so rounding at 1e-16 of the largest entry is 1e-8 of that block), and every entry cov_from_factor computes equals
     the dense inverse's to 1e-9 relative to the largest entry [numpy dense inverse]
  G2 GTSAM Marginals on that graph equal the inverse of slamfoundry's Hessian built with GTSAM's Jacobian (exact=False)
     to 1e-6 relative [GTSAM 4.2; the difference with exact=True is chapter 05's G2b]
  K1 linear filter (constant velocity, dt 0.1 s, 300 steps, a position fix every 30), model equal to the truth: the
     expected NEES of eq-nees-expected is 2 at every step to 1e-9 [a consistent filter, Barfoot eq. 5.12]
  K2 20000 Monte Carlo runs of each case (matched, q/4, 4q, bias untuned, bias tuned, bias in the state): the mean NEES
     at every step within 5 % (relative) of eq-nees-expected [Monte Carlo]
  K3 q/4: expected NEES at the last step above the 32-run band (d = 2); 4q: below it
  K4 q/4 with the reported P multiplied by the scalar c that makes the mean expected NEES over the second half 2: at
     least one step lies outside the 32-run band [the separating test: a scalar cannot fix a profile]
  K5 acceleration bias, N(0, 0.5^2) m/s^2 per run, not in the model: with q tuned (grid) so that the mean expected NEES
     over the second half is 2, the 20000-run lag-one correlation of normalised innovations at consecutive fixes is
     above 0.3 and the mean NIS above 1.2; with the bias in the state, the correlation is within 0.05 of 0, the NIS
     within 0.05 of 1, and the expected NEES (d = 3) is 3 at every step to 1e-9 [the innovations of the optimal filter
     are uncorrelated and have unit normalised variance]
  M1 simulator (chapter 20's figure eight, 30 s, 32 runs), the FEJ MSCKF with its noise model equal to the
     simulator's: mean pose NEES (d = 6) and mean velocity NEES (d = 3) at the last frame inside the 32-run bands
  M2 the same with every noise density and the pixel sigma of the model at half the truth: both above the band
  M3 the same at twice the truth: both below the band
  R1 EuRoC V2_01, the copied front end and filter (chapter 20's settings): ATE (SE(3), 10 ms pairing) equals chapter
     20's printed v201_msckf_mm within 0.1 mm [chapter 20 results.json; results.smoke.json for the smoke run]
  E1 EuRoC V2_01: for each axis, the correlation of the whitened velocity error (L^-1 e, L L^T = P_vv) with itself
     5 s later, over all frames after the first 2 s, is below 0.3 in magnitude. Reason for 0.3: for Gaussian
     components a correlation rho makes the squares correlated by rho^2 = 0.09, which widens the band on the sum by
     about 9 %
  E2 EuRoC V2_01: the mean velocity NEES (d = 3) over the window samples lies inside the band for that many samples
  W1 no warnings in any run [warnings are findings]
Smoke: simulations of 10 s (same 32 runs, same five noise scales), V2_01's first 600 frames (6 samples); the linear
cases and the graphs in full.
Run: python chapters/32-consistency/validate.py [--smoke]
"""
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import cv2
import gtsam
import scipy.sparse as sp
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import consistency as cs, vio, vo, datasets, repro, opt, lie, features as ft
from slamfoundry.lie import log_so3, exp_so3
from slamfoundry.pose import inv_T

HERE = Path(__file__).resolve().parent
SIM_T = 10.0 if SMOKE else 30.0
N_MC = 32
SCALES = [0.5, 0.71, 1.0, 1.41, 2.0]
NF = 600 if SMOKE else None
DT_WIN, T_SKIP = 5.0, 2.0
P0_SD = np.r_[np.full(3, 1e-3), np.full(3, 1e-3), np.full(3, 1e-2), np.full(3, 1e-3), np.full(3, 1e-2)]   # ch20
SIG_EU = [0.01] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3                                  # ch20
N_INIT = 21
CH20 = json.loads((HERE.parent / "20-visual-inertial" / ("results.smoke.json" if SMOKE else "results.json")).read_text())["values"]


# ---------------------------------------------------------------- jobs (run in parallel)

def job_sim(args):
    """One simulated flight, the FEJ MSCKF with its noise model at `s` times the simulator's."""
    seed, s = args
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim = vio.simulate(SIM_T, seed=100 + seed)
        fr = [(k * sim.dt, ids, z) for k, ids, z in sim.frames]
        ks = [f[0] for f in sim.frames]
        e0 = np.random.default_rng(seed).normal(0, P0_SD)            # the start drawn from P0, as in chapter 20
        xt = vio.sim_state(sim, 0)
        x0 = vio.State(exp_so3(-e0[:3]) @ xt.R, xt.p - e0[3:6], xt.v - e0[6:9], xt.bg - e0[9:12], xt.ba - e0[12:15])
        n0 = vio.Noise()
        noise = vio.Noise(*(s * np.array(n0)))
        cam = sim.cam._replace(sigma=s * sim.cam.sigma)
        _, xs, Ps = cs.run_msckf_cov(fr, cam, x0, np.diag(P0_SD ** 2), (sim.t, sim.gyro, sim.acc), noise)
        npose, nvel = [], []
        for x, k, P in zip(xs, ks, Ps):
            e = np.r_[log_so3(sim.R[k] @ x.R.T), sim.p[k] - x.p]      # truth minus estimate, the filter's left error
            npose.append(cs.nees(e, P[:6, :6]))
            nvel.append(cs.nees(sim.v[k] - x.v, P[6:9, 6:9]))
    return {"seed": seed, "s": s, "pose": np.array(npose), "vel": np.array(nvel), "t": np.array(ks) * sim.dt,
            "warn": sorted({f"{x.category.__name__}: {x.message}" for x in w})}


def euroc_load(seq):
    maps, K, b, T_Br = vo.euroc_rectify(seq)
    t_c, files, _, _ = ft.euroc_camera_poses(seq)
    if NF:
        t_c, files = t_c[:NF], files[:NF]
    return maps, K, b, T_Br, t_c, files


def job_euroc(seq="V2_01_easy", noise=None):
    """Chapter 20's front end, initialisation and FEJ MSCKF on EuRoC (copied from its validate.py, which is not a
    module), keeping the 15 x 15 IMU-state covariance. noise=None is chapter 20's model (sensor.yaml)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        maps, K, b, T_BC, t_c, files = euroc_load(seq)

        def frames():
            for t, f in zip(t_c, files):
                yield (t, cv2.remap(cv2.imread(str(f), 0), *maps[0], cv2.INTER_LINEAR),
                       cv2.remap(cv2.imread(str(f).replace("cam0", "cam1"), 0), *maps[1], cv2.INTER_LINEAR))
        _, L0, R0 = next(frames())
        tracks = vio.klt_tracks(frames(), vo.stereo_row_offset(L0, R0))
        imu = datasets.euroc_imu(seq)
        cam = vio.Cam(K, b, T_BC, 1.0)
        TCB = inv_T(T_BC)
        tv, xv = vio.run_window(tracks[:N_INIT], cam, vio.State(TCB[:3, :3], TCB[:3, 3], np.zeros(3), np.zeros(3),
                                                                 np.zeros(3)), imu=None)
        R_B = np.array([x.R for x in xv])
        pc = np.array([x.R @ T_BC[:3, 3] + x.p for x in xv])
        bg = np.zeros(3)
        for _ in range(2):
            pims = [vio.imu_between(*imu, tv[i], tv[i + 1], bg, np.zeros(3), vio.Noise()) for i in range(len(tv) - 1)]
            bg = vio.gyro_bias(R_B, pims)
        pims = [vio.imu_between(*imu, tv[i], tv[i + 1], bg, np.zeros(3), vio.Noise()) for i in range(len(tv) - 1)]
        al = vio.align(R_B, pc, pims, T_BC[:3, 3], s=1.0)
        Rw = vio.gravity_rotation(al["g"])
        x0 = vio.State(Rw @ xv[0].R, Rw @ xv[0].p, Rw @ al["v"][0], bg, np.zeros(3))
        t0 = time.time()
        ts, xs, Ps = cs.run_msckf_cov(tracks, cam, x0, np.diag(np.asarray(SIG_EU) ** 2), imu, noise or vio.Noise())
    return {"t": ts, "x": xs, "P": Ps, "sec": time.time() - t0,
            "warn": sorted({f"{x.category.__name__}: {x.message}" for x in w})}


# ---------------------------------------------------------------- run the slow parts in the background

t_start = time.time()
POOL = mp.get_context("fork").Pool(30)
a_sim = POOL.map_async(job_sim, [(seed, s) for s in SCALES for seed in range(N_MC)])
a_eu = POOL.apply_async(job_euroc)
# (post hoc, after smoke run 3) the bias random walks of the model x10, a diagnostic run that no check reads
a_eu10 = POOL.apply_async(job_euroc, ("V2_01_easy", vio.Noise()._replace(bg=10 * vio.Noise().bg, ba=10 * vio.Noise().ba)))
# (post hoc, 2026-12-23) only the accelerometer's white noise x10: docs/msckf-diagnosis.md; no check reads it
a_eua = POOL.apply_async(job_euroc, ("V2_01_easy", vio.Noise()._replace(a=10 * vio.Noise().a)))

R = Results(__file__)
WARN = []

# ---- A0, H1, A1: bands, the hand example, power ----
for key, (n, d) in {"sim3": (N_MC, 3), "sim6": (N_MC, 6)}.items():
    up, dn = cs.mde(n, d)
    lo, hi = cs.band(n, d)
    R[f"a_{key}_up"], R[f"a_{key}_dn"] = f"{up:.2f}", f"{dn:.2f}"
    R[f"a_{key}_lo"], R[f"a_{key}_hi"] = f"{lo:.2f}", f"{hi:.2f}"
e_h, P_h = np.array([0.3, -0.15]), np.array([[0.04, 0.02], [0.02, 0.09]])
nh = cs.nees(e_h, P_h)
lo3, hi3 = cs.band(3, 2)
F6 = lambda x: 1 - np.exp(-x / 2) * (1 + x / 2 + x ** 2 / 8)
lo3_hand = chi2.ppf(0.025, 6) / 3                    # the hand bound 1.2373 / 3, computed (was retyped as 0.4122)
R.check("H1 hand example", abs(nh - 3.375) < 1e-12 and abs(lo3 - lo3_hand) < 1e-4 and abs(hi3 - 4.8165) < 1e-4,
        f"NEES {nh:.12f}; band [{lo3:.4f}, {hi3:.4f}], closed-form CDF there {F6(3 * lo3):.5f}, {F6(3 * hi3):.5f}")
R["h_nees"], R["h_nees_diag"] = f"{nh:.3f}", f"{cs.nees(e_h, np.diag(np.diag(P_h))):.3f}"
R["h_lo3"], R["h_hi3"] = f"{lo3:.3f}", f"{hi3:.3f}"
# ---- post hoc, written 2026-12-18 after H1 failed in smoke run 1 (ledger.md): the bound 0.4122 in H1 was my
# arithmetic, and the closed-form CDF at 3 x 0.4122 is 0.02496. H1b records the independent answer. Fixed 2026-12-20:
# H1 computes the bound as chi2.ppf(0.025, 6) / 3 = 0.41245, tolerance unchanged.
h1b = max(abs(F6(3 * lo3) - 0.025), abs(F6(3 * hi3) - 0.975))
R.check("H1b (post hoc) the band ends are where the closed-form CDF is 0.025 and 0.975", h1b <= 1e-9,
        f"largest difference {h1b:.1e}; lower end {lo3:.5f}")
R["h1b_dev"] = f"{h1b:.0e}"
R["h_up3"], R["h_dn3"] = (f"{v:.2f}" for v in cs.mde(3, 2))
R["h_lo1"], R["h_hi1"] = (f"{v:.3f}" for v in cs.band(1, 2))
rng = np.random.default_rng(32)
up3, dn3 = cs.mde(N_MC, 3)
lo, hi = cs.band(N_MC, 3)
f_up = np.mean(up3 * chi2.rvs(3 * N_MC, size=20000, random_state=rng) / N_MC > hi)
f_dn = np.mean(dn3 * chi2.rvs(3 * N_MC, size=20000, random_state=rng) / N_MC < lo)
R.check("A1 the bands have the stated power", abs(f_up - 0.8) <= 0.015 and abs(f_dn - 0.8) <= 0.015,
        f"rejection at lambda_up {f_up:.3f}, at lambda_dn {f_dn:.3f}")
R["a1_up"], R["a1_dn"] = f"{f_up:.3f}", f"{f_dn:.3f}"

# ---- L1-L4: a linear position graph on KITTI 00's keyframes (Handbook eq. 6.52) ----
T00 = datasets.kitti_poses("00")
G = opt.kitti_pose_graph(T00, seed=0)
Xk = G["X"]
nk = len(Xk)
pairs = [(k, k + 1) for k in range(nk - 1)] + list(G["loops"])
w_e = np.array([1 / 0.05 ** 2] * (nk - 1) + [1 / 0.1 ** 2] * len(G["loops"]))     # chapter 05's translation sigmas
s_p = 1e-3
tt = Xk[:, :3, 3]


def lin_graph(pairs, w_e):
    """Jacobian (sparse) and weights of the position graph: rows t_j - t_i per edge, then the prior on keyframe 0."""
    m = len(pairs)
    rows = np.repeat(np.arange(m), 2)
    cols = np.array([[i, j] for i, j in pairs]).ravel()
    A = sp.csr_matrix((np.tile([-1.0, 1.0], m), (rows, cols)), shape=(m, nk))
    A = sp.vstack([A, sp.csr_matrix(([1.0], ([0], [0])), shape=(1, nk))])
    J = sp.kron(A, sp.eye(3)).tocsr()
    W = np.repeat(np.r_[w_e, 1 / s_p ** 2], 3)
    return J, W


J1, W1 = lin_graph(pairs, w_e)
H1 = (J1.T @ sp.diags(W1) @ J1).toarray()
Lw = np.zeros((nk, nk))
for (i, j), w in zip(pairs, w_e):                            # degree minus weighted adjacency
    Lw[i, i] += w; Lw[j, j] += w; Lw[i, j] -= w; Lw[j, i] -= w
Lw[0, 0] += 1 / s_p ** 2
l1 = np.abs(H1 - np.kron(Lw, np.eye(3))).max() / np.abs(H1).max()
R.check("L1 information matrix is the weighted Laplacian", l1 <= 1e-9, f"largest relative difference {l1:.1e}")
Sig1 = np.linalg.inv(H1)
gr = gtsam.NonlinearFactorGraph()
for (i, j), w in zip(pairs, w_e):
    gr.add(gtsam.BetweenFactorPoint3(i, j, tt[j] - tt[i], gtsam.noiseModel.Isotropic.Sigma(3, 1 / np.sqrt(w))))
gr.add(gtsam.PriorFactorPoint3(0, tt[0], gtsam.noiseModel.Isotropic.Sigma(3, s_p)))
vals = gtsam.Values()
for k in range(nk):
    vals.insert(k, tt[k])
mg = gtsam.Marginals(gr, vals)
l2 = max(np.linalg.norm(mg.marginalCovariance(k) - Sig1[3 * k:3 * k + 3, 3 * k:3 * k + 3])
         / np.linalg.norm(Sig1[3 * k:3 * k + 3, 3 * k:3 * k + 3]) for k in range(nk))
R.check("L2 GTSAM Marginals equal the dense inverse (linear graph)", l2 <= 1e-9, f"largest relative difference {l2:.1e}")
R["l2_max"], R["l1_max"], R["l_nk"], R["l_loops"] = f"{l2:.0e}", f"{l1:.0e}", nk, len(G["loops"])
NDRAW = 2000
y_true = (J1 @ tt.ravel())
noise = rng.standard_normal((len(W1), NDRAW)) / np.sqrt(W1)[:, None]
Ldl = np.linalg.cholesky(H1)
solve = lambda Hc, b: np.linalg.solve(Hc.T, np.linalg.solve(Hc, b))
xh = solve(Ldl, J1.T @ (W1[:, None] * (y_true[:, None] + noise)))
E = xh - tt.ravel()[:, None]
Sl = Sig1[-3:, -3:]
n_last = cs.nees(E[-3:].T, np.broadcast_to(Sl, (NDRAW, 3, 3)))
n_joint = np.einsum("in,in->n", E, H1 @ E)
blo, bhi = cs.band(NDRAW, 3)
jlo, jhi = cs.band(NDRAW, 3 * nk)
R.check("L3 linear graph: NEES inside the band",
        blo <= n_last.mean() <= bhi and jlo <= n_joint.mean() <= jhi,
        f"last keyframe {n_last.mean():.3f} in [{blo:.3f}, {bhi:.3f}]; joint {n_joint.mean():.1f} in [{jlo:.1f}, {jhi:.1f}]")
R["l3_last"], R["l3_lo"], R["l3_hi"] = f"{n_last.mean():.3f}", f"{blo:.3f}", f"{bhi:.3f}"
R["l3_joint"], R["l3_jlo"], R["l3_jhi"], R["l3_d"] = f"{n_joint.mean():.1f}", f"{jlo:.1f}", f"{jhi:.1f}", 3 * nk
R["l3_sig_last_m"] = f"{np.sqrt(np.trace(Sl)):.3f}"
# every edge twice and the prior twice, as L4 states (fixed 2026-12-20: the prior had been entered once, ledger.md)
J2 = sp.vstack([J1, J1]).tocsr()
W2 = np.r_[W1, W1]
H2 = (J2.T @ sp.diags(W2) @ J2).toarray()
xh2 = solve(np.linalg.cholesky(H2), J2.T @ (W2[:, None] * np.vstack([y_true[:, None] + noise, y_true[:, None] + noise])))
Sl2 = np.linalg.inv(H2)[-3:, -3:]
n_last2 = cs.nees((xh2 - tt.ravel()[:, None])[-3:].T, np.broadcast_to(Sl2, (NDRAW, 3, 3)))
dx2 = np.abs(xh2 - xh).max()
rat = n_last2 / n_last
R.check("L4 double counting doubles the NEES", dx2 <= 1e-6 and np.abs(rat / 2 - 1).max() <= 1e-6,
        f"estimate moved {dx2:.1e} m; NEES ratio {rat.min():.12f} to {rat.max():.12f}")
R["l4_mean"], R["l4_ratio"] = f"{n_last2.mean():.2f}", f"{rat.mean():.6f}"
# ---- post hoc, written 2026-12-18 after L4 failed in smoke run 1 (ledger.md): the prior on keyframe 0 was entered
# once, so H did not double. L4b doubles the prior as well; since the fix of 2026-12-20 L4 does too.
J3 = sp.vstack([J1, J1]).tocsr()
W3 = np.r_[W1, W1]
Sl3 = np.linalg.inv((J3.T @ sp.diags(W3) @ J3).toarray())[-3:, -3:]
xh3 = solve(np.linalg.cholesky((J3.T @ sp.diags(W3) @ J3).toarray()),
            J3.T @ (W3[:, None] * np.vstack([y_true[:, None] + noise, y_true[:, None] + noise])))
rat3 = cs.nees((xh3 - tt.ravel()[:, None])[-3:].T, np.broadcast_to(Sl3, (NDRAW, 3, 3))) / n_last
R.check("L4b (post hoc) everything entered twice, the prior too: the NEES doubles",
        np.abs(xh3 - xh).max() <= 1e-6 and np.abs(rat3 / 2 - 1).max() <= 1e-6,
        f"estimate moved {np.abs(xh3 - xh).max():.1e} m; NEES ratio {rat3.min():.9f} to {rat3.max():.9f}")
R["l4b_dx"] = f"{np.abs(xh3 - xh).max():.0e}"

# ---- G1, G2: chapter 05's KITTI 00 pose graph ----
Xt0 = G["X"]
fac = G["factors"]
Lp = opt.PoseGraph.whitener(1e-6 * np.eye(6))
g_pri = opt.PoseGraph(nk, fac, priors=[(0, Xt0[0], Lp)])
t0 = time.time()
X_pri, _ = opt.solve(g_pri, G["X0"], method="lm", g_tol=1e-12)
Hn = opt.hessian(g_pri, X_pri)
t0 = time.time()
Sd = np.linalg.inv(Hn.toarray())
t_dense = time.time() - t0
t0 = time.time()
Bc = opt.marginal_cov(Hn, list(range(nk)), 6)
t_cols = time.time() - t0
t0 = time.time()
Rf, order = cs.sqrt_factor(Hn)
Sg = cs.cov_from_factor(Rf)
t_rec = time.time() - t0
Bs, n_ent, n_off = cs.marginals(Hn, list(range(nk)), 6)
blk = lambda k: Sd[6 * k:6 * k + 6, 6 * k:6 * k + 6]
g1a = max(np.linalg.norm(Bs[k] - blk(k)) / np.linalg.norm(blk(k)) for k in range(nk))
g1b = max(np.linalg.norm(Bc[k] - blk(k)) / np.linalg.norm(blk(k)) for k in range(nk))
ok = np.isfinite(Sg)
Sdp = Sd[np.ix_(order, order)]
g1c = np.abs(Sg[ok] - Sdp[ok]).max() / np.abs(Sd).max()
R.check("G1 three routes to the marginals agree", g1a <= 1e-6 and g1b <= 1e-6 and g1c <= 1e-9,
        f"factor recursion {g1a:.1e}, column solves {g1b:.1e}, every recovered entry {g1c:.1e}")
n_s = Hn.shape[0]
R["g_n"], R["g_entries"], R["g_frac_pct"], R["g_off"] = n_s, n_ent, f"{100 * n_ent / n_s ** 2:.1f}", n_off
R["g_nnz_R"] = Rf.nnz
R["g_t_dense_s"], R["g_t_cols_s"], R["g_t_rec_s"] = f"{t_dense:.2f}", f"{t_cols:.2f}", f"{t_rec:.2f}"
R["g1_rec"], R["g1_cols"], R["g1_entry"] = f"{g1a:.0e}", f"{g1b:.0e}", f"{g1c:.0e}"
P6 = lie.GTSAM_PERM
gg = gtsam.NonlinearFactorGraph()
for i, j, Z, L in fac:
    gg.add(gtsam.BetweenFactorPose3(i, j, gtsam.Pose3(Z), gtsam.noiseModel.Gaussian.Covariance(P6 @ np.linalg.inv(L.T @ L) @ P6.T)))
gg.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(Xt0[0]), gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 1e-3))))
gv = gtsam.Values()
for k, Tk in enumerate(X_pri):
    gv.insert(k, gtsam.Pose3(Tk))
mgp = gtsam.Marginals(gg, gv)
H_apx = opt.hessian(opt.PoseGraph(nk, fac, priors=[(0, Xt0[0], Lp)], exact=False), X_pri)
B_apx, _, _ = cs.marginals(H_apx, list(range(nk)), 6)
g2 = max(np.linalg.norm(P6.T @ mgp.marginalCovariance(k) @ P6 - B_apx[k]) / np.linalg.norm(B_apx[k]) for k in range(nk))
g2x = max(np.linalg.norm(P6.T @ mgp.marginalCovariance(k) @ P6 - Bs[k]) / np.linalg.norm(Bs[k]) for k in range(nk))
R.check("G2 GTSAM Marginals equal the inverse of the Hessian with GTSAM's Jacobian", g2 <= 1e-6,
        f"largest relative difference {g2:.1e}; against the exact Jacobian {g2x:.1e}")
R["g2_max"], R["g2_exact"] = f"{g2:.0e}", f"{g2x:.0e}"
zb = lambda Hm: int(sum((Hm[6 * k:6 * k + 6, 6 * k:6 * k + 6].toarray() == 0).sum() for k in range(nk)))
R["g_zero_exact"], R["g_zero_apx"] = zb(Hn.tocsr()), zb(H_apx.tocsr())    # exact zeros inside diagonal blocks
kl = nk - 1
R["g_last_sig_m"] = f"{np.sqrt(np.trace(Bs[kl][:3, :3])):.3f}"
R["g_last_sig_deg"] = f"{np.degrees(np.sqrt(np.trace(Bs[kl][3:, 3:]))):.3f}"

# ---- K1-K5: the linear filter with a wrong model ----
dt, NK, EVERY, r, q, sb = 0.1, 300, 30, 0.25, 0.2, 0.5
F2 = np.array([[1, dt], [0, 1]])
H2m = np.array([[1.0, 0.0]])
Qf = lambda qq: qq * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
meas = np.array([k % EVERY == 0 for k in range(NK)])
P0k = np.diag([0.25, 0.04])
Rm = np.array([[r]])
A3 = np.array([[1, dt, dt ** 2 / 2], [0, 1, dt], [0, 0, 1]])
C3 = np.array([[1.0, 0, 0]])
Q3 = np.zeros((3, 3)); Q3[:2, :2] = Qf(q)
S3 = np.diag([0.25, 0.04, sb ** 2])
T23 = np.hstack([np.eye(2), np.zeros((2, 1))])


def case(name, qm=q):
    """Expected NEES and the filter model of one case. 'bias' and 'aug' run on the truth with a bias state."""
    if name in ("bias", "tuned"):
        return cs.expected_nees(F2, H2m, Qf(qm), Rm, P0k, A3, C3, Q3, Rm, T23, S3, np.zeros(3), np.zeros(2), meas)
    if name == "aug":
        return cs.expected_nees(A3, C3, Q3, Rm, S3, A3, C3, Q3, Rm, np.eye(3), S3, np.zeros(3), np.zeros(3), meas)
    return cs.expected_nees(F2, H2m, Qf(qm), Rm, P0k, F2, H2m, Qf(q), Rm, np.eye(2), P0k, np.zeros(2), np.zeros(2), meas)


half = slice(NK // 2, NK)
qs = np.geomspace(q / 4, 50 * q, 400)
q_tuned = qs[np.argmin([abs(case("bias", qq)["nees"][half].mean() - 2) for qq in qs])]
KF = {"matched": (case("matched"), q, False), "q/4": (case("q/4", q / 4), q / 4, False),
      "4q": (case("4q", 4 * q), 4 * q, False), "bias": (case("bias"), q, True),
      "tuned": (case("tuned", q_tuned), q_tuned, True), "aug": (case("aug"), q, True)}
k1 = np.abs(KF["matched"][0]["nees"] - 2).max()
R.check("K1 matched model: expected NEES is 2 at every step", k1 <= 1e-9, f"largest deviation {k1:.1e}")


def mc_kf(qm, bias, aug, M=20000, seed=7):
    """Monte Carlo of one case: mean NEES per step, normalised innovations at the fixes."""
    g = np.random.default_rng(seed)
    y = g.multivariate_normal(np.zeros(3), S3 if bias else np.diag([0.25, 0.04, 0.0]), M)
    n = 3 if aug else 2
    Fm = A3 if aug else F2
    Qm = Q3 if aug else Qf(qm)
    P = S3.copy() if aug else P0k.copy()
    x = np.zeros((M, n))
    Lq = np.linalg.cholesky(Qf(q))
    ne, inn = [], []
    for k in range(NK):
        if k > 0:
            y[:, :2] = y @ A3[:2].T + g.standard_normal((M, 2)) @ Lq.T
            x, P = x @ Fm.T, Fm @ P @ Fm.T + Qm
        if meas[k]:
            z = y[:, 0] + np.sqrt(r) * g.standard_normal(M)
            S = P[0, 0] + r
            Kg = P[:, 0] / S
            nu = z - x[:, 0]
            inn.append(nu / np.sqrt(S))
            x = x + nu[:, None] * Kg
            IKH = np.eye(n) - np.outer(Kg, np.eye(n)[0])
            P = IKH @ P @ IKH.T + r * np.outer(Kg, Kg)
        ne.append(cs.nees(x - (y if aug else y[:, :2]), P).mean())
    inn = np.array(inn)[1:]                                      # the first fix carries only the prior
    rho = np.mean([np.corrcoef(inn[j], inn[j + 1])[0, 1] for j in range(len(inn) - 1)])
    return np.array(ne), rho, float((inn ** 2).mean())


MCK = {name: mc_kf(qm, b, name == "aug") for name, (_, qm, b) in KF.items()}
k2 = max(np.abs(MCK[n_][0] / KF[n_][0]["nees"] - 1).max() for n_ in KF)
R.check("K2 Monte Carlo equals the expected NEES", k2 <= 0.05, f"largest relative difference {k2:.3f} over 6 cases")
R["k2_max_pct"] = f"{100 * k2:.1f}"
klo, khi = cs.band(N_MC, 2)
nq4, n4q = KF["q/4"][0]["nees"], KF["4q"][0]["nees"]
R.check("K3 q/4 overconfident, 4q over-conservative", nq4[-1] > khi and n4q[-1] < klo,
        f"q/4 {nq4[-1]:.2f}, 4q {n4q[-1]:.2f}, band [{klo:.2f}, {khi:.2f}]")
c_inf = nq4[half].mean() / 2
ninf = nq4 / c_inf
R.check("K4 a scalar inflation leaves steps outside the band", (ninf > khi).any() or (ninf < klo).any(),
        f"c = {c_inf:.2f}; inflated NEES from {ninf.min():.2f} to {ninf.max():.2f}, band [{klo:.2f}, {khi:.2f}]")
nt, na = KF["tuned"][0]["nees"], KF["aug"][0]["nees"]
_, rho_t, nis_t = MCK["tuned"]
_, rho_a, nis_a = MCK["aug"]
R.check("K5 innovations separate tuning from fixing",
        rho_t > 0.3 and nis_t > 1.2 and abs(rho_a) < 0.05 and abs(nis_a - 1) < 0.05 and np.abs(na - 3).max() <= 1e-9,
        f"tuned q = {q_tuned:.3f}: rho {rho_t:.3f}, NIS {nis_t:.3f}; bias in the state: rho {rho_a:.3f}, NIS {nis_a:.3f}, "
        f"NEES max |dev| {np.abs(na - 3).max():.1e}")
R["k_band_lo"], R["k_band_hi"] = f"{klo:.2f}", f"{khi:.2f}"
R["k_q4_last"], R["k_4q_last"], R["k_c"] = f"{nq4[-1]:.2f}", f"{n4q[-1]:.2f}", f"{c_inf:.2f}"
R["k_inf_min"], R["k_inf_max"] = f"{ninf.min():.2f}", f"{ninf.max():.2f}"
R["k_q4_nis"], R["k_4q_nis"] = f"{MCK['q/4'][2]:.2f}", f"{MCK['4q'][2]:.2f}"
R["k_bias_last"], R["k_q_tuned"], R["k_q_ratio"] = f"{KF['bias'][0]['nees'][-1]:.2f}", f"{q_tuned:.3f}", f"{q_tuned / q:.2f}"
R["k_tuned_min"], R["k_tuned_max"] = f"{nt.min():.2f}", f"{nt.max():.2f}"
R["k_rho_t"], R["k_nis_t"], R["k_rho_a"], R["k_nis_a"] = f"{rho_t:.2f}", f"{nis_t:.2f}", f"{rho_a:.3f}", f"{nis_a:.3f}"
R["k_rho_bias"], R["k_nis_bias"] = f"{MCK['bias'][1]:.2f}", f"{MCK['bias'][2]:.2f}"
R["k_q"], R["k_sb"] = q, sb

# ---- M1-M3: the MSCKF on the simulator ----
SIMR = a_sim.get()
for o in SIMR:
    WARN += [f"sim seed {o['seed']} s {o['s']}: {m}" for m in o["warn"]]
ts_sim = SIMR[0]["t"]
mean_curve = {s: {k: np.mean([o[k] for o in SIMR if o["s"] == s], axis=0) for k in ("pose", "vel")} for s in SCALES}
lo6, hi6 = cs.band(N_MC, 6)
lo3s, hi3s = cs.band(N_MC, 3)
last = {s: (mean_curve[s]["pose"][-1], mean_curve[s]["vel"][-1]) for s in SCALES}
inside = lambda v, a, b: a <= v <= b
R.check("M1 matched model inside the bands", inside(last[1.0][0], lo6, hi6) and inside(last[1.0][1], lo3s, hi3s),
        f"pose {last[1.0][0]:.2f} in [{lo6:.2f}, {hi6:.2f}], velocity {last[1.0][1]:.2f} in [{lo3s:.2f}, {hi3s:.2f}]")
R.check("M2 half the noise: above the bands", last[0.5][0] > hi6 and last[0.5][1] > hi3s,
        f"pose {last[0.5][0]:.2f}, velocity {last[0.5][1]:.2f}")
R.check("M3 twice the noise: below the bands", last[2.0][0] < lo6 and last[2.0][1] < lo3s,
        f"pose {last[2.0][0]:.2f}, velocity {last[2.0][1]:.2f}")
for s in SCALES:
    tag = f"{s:.2f}".replace(".", "p")
    R[f"m_pose_{tag}"], R[f"m_vel_{tag}"] = f"{last[s][0]:.2f}", f"{last[s][1]:.2f}"
    R[f"m_vel_mean_{tag}"] = f"{mean_curve[s]['vel'][len(ts_sim) // 3:].mean():.2f}"
R["m_lo6"], R["m_hi6"], R["m_lo3"], R["m_hi3"] = f"{lo6:.2f}", f"{hi6:.2f}", f"{lo3s:.2f}", f"{hi3s:.2f}"
R["m_sim_s"], R["m_runs"] = f"{SIM_T:.0f}", N_MC
R.data("msckf-nees-scale", {
    "t": np.round(ts_sim, 2).tolist(), "scales": SCALES, "runs": N_MC,
    "pose": {str(s): np.round(mean_curve[s]["pose"], 3).tolist() for s in SCALES},
    "vel": {str(s): np.round(mean_curve[s]["vel"], 3).tolist() for s in SCALES},
    "band": {"pose": [round(lo6, 3), round(hi6, 3)], "vel": [round(lo3s, 3), round(hi3s, 3)]}})

# ---- R1, E1, E2: EuRoC V2_01 ----
EU = a_eu.get()
WARN += [f"euroc: {m}" for m in EU["warn"]]
tg, Tg, raw = datasets.euroc_groundtruth()
Te = np.tile(np.eye(4), (len(EU["x"]), 1, 1))
Te[:, :3, :3] = [x.R for x in EU["x"]]
Te[:, :3, 3] = [x.p for x in EU["x"]]
ate = repro.score(tg, Tg, EU["t"], Te, "se3", 0.01)["ate"]
R.check("R1 the copied MSCKF reproduces chapter 20", abs(1000 * ate - float(CH20["v201_msckf_mm"])) <= 0.1,
        f"ATE {1000 * ate:.2f} mm against chapter 20's {CH20['v201_msckf_mm']} mm")
R["e_ate_mm"], R["e_sec"] = f"{1000 * ate:.1f}", f"{EU['sec']:.0f}"
te = EU["t"]
ig = np.clip(np.searchsorted(tg, te), 1, len(tg) - 1)
ig = np.where(np.abs(tg[ig - 1] - te) < np.abs(tg[ig] - te), ig - 1, ig)
dtg = np.abs(tg[ig] - te).max()
# the filter's world against the ground truth's: one rotation, from the orientations over the first 2 s
k2s = te < te[0] + T_SKIP
M_ = sum(Tg[i, :3, :3] @ x.R.T for i, x, keep in zip(ig, EU["x"], k2s) if keep)
U_, _, Vt_ = np.linalg.svd(M_)
R_al = U_ @ np.diag([1, 1, np.linalg.det(U_ @ Vt_)]) @ Vt_
ev_ = np.array([R_al.T @ raw[i, 8:11] - x.v for i, x in zip(ig, EU["x"])])     # truth minus estimate, filter world
Pv = EU["P"][:, 6:9, 6:9]
nv = cs.nees(ev_, Pv)
wh = np.array([np.linalg.solve(np.linalg.cholesky(P), e) for e, P in zip(ev_, Pv)])
after = te >= te[0] + T_SKIP
lag = int(round(DT_WIN / np.median(np.diff(te))))
wa = wh[after]
rho_e = [np.corrcoef(wa[:-lag, a], wa[lag:, a])[0, 1] for a in range(3)]
R.check("E1 samples 5 s apart are close to independent", max(abs(v) for v in rho_e) < 0.3,
        "lag-5 s correlation of the whitened velocity error: " + ", ".join(f"{v:+.2f}" for v in rho_e))
t_samp = np.arange(te[0] + T_SKIP, te[-1] + 1e-9, DT_WIN)
i_samp = np.array([int(np.argmin(np.abs(te - ts_))) for ts_ in t_samp])
n_e = len(i_samp)
elo, ehi = cs.band(n_e, 3)
m_e = nv[i_samp].mean()
R.check("E2 EuRoC velocity NEES inside the band", elo <= m_e <= ehi,
        f"mean of {n_e} samples {m_e:.2f}, band [{elo:.2f}, {ehi:.2f}]")
e_up, e_dn = cs.mde(n_e, 3)
R["e_n"], R["e_mean"], R["e_lo"], R["e_hi"] = n_e, f"{m_e:.2f}", f"{elo:.2f}", f"{ehi:.2f}"
R["e_up"], R["e_dn"] = f"{e_up:.2f}", f"{e_dn:.2f}"
R["e_rho_max"] = f"{max(abs(v) for v in rho_e):.2f}"
R["e_rho"] = ", ".join(f"{v:+.2f}" for v in rho_e)
R["e_all_mean"], R["e_all_median"] = f"{nv[after].mean():.2f}", f"{np.median(nv[after]):.2f}"
R["e_dt_gt_ms"] = f"{1000 * dtg:.1f}"
R["e_gt_start_s"] = f"{tg[0] - te[0]:.2f}"
R["e_nees_dof"] = f"{m_e / 3:.0f}"
R["e_sig_v_med_mms"] = f"{1000 * np.median(np.sqrt(np.trace(Pv[after], axis1=1, axis2=2) / 3)):.1f}"
R["e_err_v_rms_mms"] = f"{1000 * np.sqrt(np.mean(np.sum(ev_[after] ** 2, 1) / 3)):.1f}"
for a, nm in enumerate("xyz"):                                 # per axis, the filter's world (z up)
    R[f"e_nees_{nm}"] = f"{np.mean(ev_[after][:, a] ** 2 / Pv[after][:, a, a]):.2f}"
    R[f"e_bias_{nm}_mms"] = f"{1000 * ev_[after][:, a].mean():.1f}"
R["e_yaw_align_deg"] = f"{np.degrees(np.linalg.norm(log_so3(R_al))):.1f}"
# ---- post hoc, written 2026-12-18 after E1 and E2 failed in smoke run 3 (ledger.md); values, not checks ----
# The ground-truth velocity interpolated to the camera times instead of taken from the nearest 200 Hz sample.
vi = np.stack([np.interp(te, tg, raw[:, 8 + a]) for a in range(3)], 1)
ei = vi @ R_al - np.array([x.v for x in EU["x"]])
nvi = cs.nees(ei, Pv)
whi = np.array([np.linalg.solve(np.linalg.cholesky(P), e) for e, P in zip(ei, Pv)])[after]
R["e_interp_mean"] = f"{nvi[i_samp].mean():.2f}"
R["e_interp_rho"] = ", ".join(f"{np.corrcoef(whi[:-lag, a], whi[lag:, a])[0, 1]:+.2f}" for a in range(3))
dpg = (Tg[2:, :3, 3] - Tg[:-2, :3, 3]) / (tg[2:] - tg[:-2])[:, None] - raw[1:-1, 8:11]
R["e_gt_selfdiff_mms"] = ", ".join(f"{1000 * np.sqrt(np.mean(dpg[:, a] ** 2)):.1f}" for a in range(3))
R["e_sig_axes_mms"] = ", ".join(f"{1000 * np.median(np.sqrt(Pv[after][:, a, a])):.1f}" for a in range(3))
R["e_err_axes_mms"] = ", ".join(f"{1000 * np.sqrt(np.mean(ev_[after][:, a] ** 2)):.1f}" for a in range(3))
EU10 = a_eu10.get()
WARN += [f"euroc x10: {m}" for m in EU10["warn"]]
e10 = np.array([R_al.T @ raw[i, 8:11] - x.v for i, x in zip(ig, EU10["x"])])
n10 = cs.nees(e10, EU10["P"][:, 6:9, 6:9])
R["e10_mean"], R["e10_all_mean"] = f"{n10[i_samp].mean():.2f}", f"{n10[after].mean():.2f}"
R["e10_nees_dof"] = f"{n10[i_samp].mean() / 3:.1f}"
R["e10_err_v_rms_mms"] = f"{1000 * np.sqrt(np.mean(np.sum(e10[after] ** 2, 1) / 3)):.1f}"
R["e10_sig_v_med_mms"] = f"{1000 * np.median(np.sqrt(np.trace(EU10['P'][after][:, 6:9, 6:9], axis1=1, axis2=2) / 3)):.1f}"
EUA = a_eua.get()
WARN += [f"euroc acc x10: {m}" for m in EUA["warn"]]
ea = np.array([R_al.T @ raw[i, 8:11] - x.v for i, x in zip(ig, EUA["x"])])
R["ea_mean"] = f"{cs.nees(ea, EUA['P'][:, 6:9, 6:9])[i_samp].mean():.2f}"
R["ea_err_v_rms_mms"] = f"{1000 * np.sqrt(np.mean(np.sum(ea[after] ** 2, 1) / 3)):.1f}"
for key, o in (("e10", EU10), ("ea", EUA)):
    To = np.tile(np.eye(4), (len(o["x"]), 1, 1))
    To[:, :3, :3], To[:, :3, 3] = [x.R for x in o["x"]], [x.p for x in o["x"]]
    R[f"{key}_ate_mm"] = f"{1000 * repro.score(tg, Tg, o['t'], To, 'se3', 0.01)['ate']:.1f}"

POOL.close()
R.check("W1 no warnings", not WARN, f"{len(WARN)} warnings" + ("" if not WARN else ": " + "; ".join(WARN[:5])))
R["run_min"] = f"{(time.time() - t_start) / 60:.1f}"

# ---- exported for exercise.py (no check reads them) ----
R["ex_last_var_x"] = f"{Sig1[-3, -3]:.9e}"
R["ex_band32_lo"], R["ex_band32_hi"] = f"{lo3s:.6f}", f"{hi3s:.6f}"

# ---- figures ----
tk = np.arange(NK) * dt
f, ax = plt.subplots(1, 2, figsize=(9.8, 3.6), sharey=True)
sty = {"matched": (C[0], "-"), "q/4": (C[1], "--"), "4q": (C[2], "-."), "inflated q/4": (REF, ":"),
       "bias, not modelled": (C[1], "--"), "bias, q tuned": (C[3], "-"), "bias in the state": (C[0], "-")}
for a in ax:
    a.axhspan(klo / 2, khi / 2, color="#dddddd", lw=0)
    a.set_xlabel("time (s)")
for nm, curve in [("matched", KF["matched"][0]["nees"] / 2), ("q/4", nq4 / 2), ("4q", n4q / 2), ("inflated q/4", ninf / 2)]:
    ax[0].plot(tk, curve, color=sty[nm][0], ls=sty[nm][1], label=nm)
for nm, key in [("matched", "matched"), ("q/4", "q/4"), ("4q", "4q")]:
    ax[0].plot(tk[::15], MCK[key][0][::15] / 2, "o", ms=2.5, color=sty[nm][0])
for nm, curve, d in [("bias, not modelled", KF["bias"][0]["nees"], 2), ("bias, q tuned", nt, 2), ("bias in the state", na, 3)]:
    ax[1].plot(tk, curve / d, color=sty[nm][0], ls=sty[nm][1], label=nm)
ax[0].set_ylabel("expected NEES per degree of freedom")
ax[0].set_yscale("log"); ax[0].set_yticks([0.3, 0.5, 1, 2, 4], ["0.3", "0.5", "1", "2", "4"]); ax[0].minorticks_off()
ax[0].set_title("process noise wrong by a factor")
ax[1].set_title("an acceleration bias")
for a in ax:
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, ncol=4, columnspacing=1.2)
ax[0].text(tk[-1], khi / 2, "32-run band", ha="right", va="bottom", fontsize=8, color="#555555")
R.fig(f, "kf-mismatch")

f, ax = plt.subplots(1, 2, figsize=(9.8, 3.6))
for n_, s in enumerate(SCALES):
    st = [":", "--", "-", "-.", (0, (1, 3))][n_]
    col = [C[1], C[3], REF, C[2], C[0]][n_]
    ax[0].plot(ts_sim, mean_curve[s]["pose"] / 6, ls=st, color=col, label=f"model noise × {s}")
    ax[1].plot(ts_sim, mean_curve[s]["vel"] / 3, ls=st, color=col, label=f"model noise × {s}")
ax[0].axhspan(lo6 / 6, hi6 / 6, color="#dddddd", lw=0)
ax[1].axhspan(lo3s / 3, hi3s / 3, color="#dddddd", lw=0)
for a, ttl in zip(ax, ("pose (6 dof)", "velocity (3 dof)")):
    a.set_yscale("log"); a.set_xlabel("time (s)"); a.set_title(ttl)
    a.set_yticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"]); a.minorticks_off(); a.set_ylim(0.18, 24)
ax[0].set_ylabel(f"mean NEES per dof, {N_MC} runs")
f.legend(*ax[1].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=5)
f.tight_layout(rect=(0, 0.07, 1, 1))
R.fig(f, "msckf-nees-static")

f, ax = plt.subplots(1, 2, figsize=(9.8, 3.4), gridspec_kw={"width_ratios": [2.2, 1]})
tr = te - te[0]
ax[0].plot(tr, nv, color=C[0], lw=0.7, label="velocity NEES, every frame")
ax[0].plot(tr[i_samp], nv[i_samp], "o", color=REF, ms=4, label=f"the {n_e} samples 5 s apart")
b1 = chi2.ppf([0.025, 0.975], 3)
ax[0].axhspan(*b1, color="#dddddd", lw=0)
ax[0].axhline(3, color="#777777", lw=0.8, ls="--")
ax[0].set_yscale("log"); ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("NEES (3 dof)")
ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
lags = np.arange(0, int(round(15 / np.median(np.diff(te)))))
for a in range(3):
    ac = [1.0] + [np.corrcoef(wa[:-L, a], wa[L:, a])[0, 1] for L in lags[1:]]
    ax[1].plot(lags * np.median(np.diff(te)), ac, color=C[a], ls=["-", "--", ":"][a], label="xyz"[a])
ax[1].axvline(DT_WIN, color=REF, lw=0.8)
ax[1].axhline(0.3, color="#777777", lw=0.8, ls="--"); ax[1].axhline(-0.3, color="#777777", lw=0.8, ls="--")
ax[1].set_xlabel("lag (s)"); ax[1].set_ylabel("correlation of whitened error"); ax[1].legend(fontsize=8)
f.tight_layout()
R.fig(f, "euroc-nees")

f, ax = plt.subplots(figsize=(4.2, 4.0))
Rc = Rf.tocoo()
ax.plot(Rc.col, Rc.row, ",", color=C[0])
ax.set_xlim(0, n_s); ax.set_ylim(n_s, 0); ax.set_aspect("equal")
ax.set_title(f"pattern of R: {Rf.nnz} of {n_s * (n_s + 1) // 2} upper entries", fontsize=9)
R.fig(f, "factor-pattern")
for wmsg in WARN:
    print("WARNING", wmsg)
if not SMOKE:
    R.add_diagnostic("noise_found")               # the density the MSCKF's innovations ask for (noise_found.py, not a check here)
R.write()
