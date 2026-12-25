"""Chapter 04 lab: recursive estimation checked against batch least squares, closed forms, Monte Carlo and Vicon.

Answerability, worked out before the filter was built (2026-12-17, from the IMU and ground-truth files only):
  in flight the rotors make the per-sample gyro spread 0.04 to 0.07 rad/s against 0.0024 rad/s from sensor.yaml, and
  the accelerometer spread 0.7 to 1.2 m/s^2 against 0.028; the ground-truth accelerometer bias has 0.14 m/s^2 across
  gravity, a 0.8 deg tilt error if not modelled. The ground truth's own attitude error is not published; chapter 01
  bounds gravity-direction disagreement at about 0.5 deg (median), so a filter whose tilt sigma falls well below that
  cannot be judged by NEES on tilt. The run has about 22,000 samples, strongly correlated in time, so a run-average
  NEES band from chi2(3K) is far tighter than the data can support (Barfoot 2nd ed., pdf p. 195); the per-sample band
  is used for the pre-registered check and the run-average band is reported, not tested.

Criteria, written before the first run (2026-12-17):
  L1 constant-velocity chain, K = 100: the Kalman filter's last state equals the last block of numpy lstsq on the
     stacked, whitened batch problem to 1e-9 (absolute, metres and m/s), and its covariance equals the last block of
     (A^T A)^-1 to 1e-9
  L2 the information filter on the same chain equals the Kalman filter to 1e-9 in state and covariance
  L3 the chain's batch information matrix (K = 20) has exactly 3K - 2 non-zero 2x2 blocks (hand count, block
     tridiagonal); its inverse has all K^2 blocks non-zero
  J1 a gain 1.5 times the optimal one (2 states, position measured): the Monte Carlo covariance of the error
     (2e5 draws) agrees with the Joseph form to 2 % (Frobenius, relative) and differs from (I - KH)P by over 10 %
  J2 float32, P = [[1, 0.9], [0.9, 1]], H = [1, 0], R = 1e-9: (I - KH)P is not positive definite (Cholesky fails);
     the Joseph form is, and its P11 is within 10 % of the float64 value R / (1 + R)
  U1 unscented transform (kappa = 2) of y = x^2, x ~ N(5, 1.5^2): mean 27.25 and variance 235.125 to 1e-9, the
     closed forms printed in Barfoot (eqs. 4.55, 4.56d); linearisation gives 25 and 225 (eqs. 4.58, 4.59)
  U2 one update with y = x^2 + n, n ~ N(0, 1), prior N(5, 1.5^2), 1e5 Monte Carlo draws: the UKF's mean NEES is
     1 +- 0.03; the EKF's mean NEES exceeds 5
  P1 1D random walk (q = r = 1, x0 ~ N(0, 1)), 2000 particles, 50 steps, systematic resampling when ESS < N/2: the
     time-averaged |mean_PF - mean_KF| / sigma_KF is below 0.1 and the time-averaged var_PF / var_KF is in
     [0.85, 1.15] (the Kalman filter is the exact posterior here)
  P2 the same without resampling: ESS falls below 0.01 N by step 30
  E1 error-state EKF, tuning B (noise measured from the IMU in flight, no ground truth), EuRoC V2_01: RMS tilt error
     against the ground truth below 1.0 deg and below that of gyro-only integration with the same start
  E2 tuning B: at least 80 % of samples have NEES inside the per-sample 95 % chi2(3) band [0.216, 9.35]
  E3 tuning A (noise densities from sensor.yaml): more than 50 % of samples have NEES above 9.35 (overconfident)
  F1 tuning B started 120 deg away from the truth about the world x axis with sigma0 = 120 deg per axis: the first
     NEES is below 9.35, and within 5 s the NEES exceeds 100 at a time when the smallest standard deviation of the
     attitude block has fallen below sigma0 / 10
  F2 the same with 5 deg and sigma0 = 5 deg: the NEES stays below 100 over the first 5 s
Registered after the decision of 2026-12-20 (F1 retired: it paired the bad start with tuning B's weak
measurement, whose first update leaves the tilt sigma at 22 deg, so P never collapsed and the NEES could not blow up):
  F1r (registered after the decision of 2026-12-20) on EuRoC V2_02_medium and V2_03_difficult (this chapter
     used V2_01 only), first 20 s of each, start 120 deg from the truth about the world y axis (F1 used x), sigma0 =
     120 deg per axis, tuning B's gyro noise from V2_01 and a strong measurement sigma_f = 0.5 m/s^2. Hand value first:
     the first update is linear in the error state, with H = [R^T g]x on the attitude and I on the accelerometer bias
     (prior 0.2 m/s^2), so the tilt sigma after it is (1 / sigma0^2 + 9.81^2 / (sigma_f^2 + 0.2^2))^-1/2 = 3.1 deg,
     below sigma0 / 10 (premise, computed in code). Pass if, on both sequences, the filter's smallest attitude sigma
     after the first update equals the hand value within 1e-6 relative, and within 5 s some sample has NEES > 100
     while the smallest attitude sigma is below sigma0 / 10
Run: python chapters/04-probability/validate.py [--smoke]
"""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, pose
from slamfoundry import eval as ev
from slamfoundry import filters as fl

R = Results(__file__)
HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(4)
BAND = chi2.ppf([0.025, 0.975], 3)


def run_kf(ch, form="joseph"):
    x, P = ch["x0"], ch["P0"]
    for k, z in enumerate(ch["zs"]):
        if k > 0:
            x, P = fl.kf_predict(x, P, ch["F"], ch["Q"])
        x, P = fl.kf_update(x, P, z, ch["H"], ch["R"], form)
    return x, P


# ---- L1, L2: filter against batch least squares and the information form ----
ch = fl.linear_chain(100, seed=0)
xk, Pk = run_kf(ch)
A, b = fl.batch_chain(ch)
xb = np.linalg.lstsq(A, b, rcond=None)[0]
Pb = np.linalg.inv(A.T @ A)
dx, dP = np.abs(xk - xb[-2:]).max(), np.abs(Pk - Pb[-2:, -2:]).max()
R.check("L1 filter equals batch least squares", dx < 1e-9 and dP < 1e-9, f"state {dx:.1e}, covariance {dP:.1e}")
R["l1_dx"], R["l1_dP"] = f"{dx:.0e}", f"{dP:.0e}"
R["ex_kf_last_pos_m"] = f"{xk[0]:.6f}"
R["ex_kf_last_sig_m"] = f"{np.sqrt(Pk[0, 0]):.6f}"
x, P = ch["x0"], ch["P0"]
Y = np.linalg.inv(P); eta = Y @ x
for k, z in enumerate(ch["zs"]):
    if k > 0:
        eta, Y = fl.info_predict(eta, Y, ch["F"], ch["Q"])
    eta, Y = fl.info_update(eta, Y, z, ch["H"], ch["R"])
di = max(np.abs(np.linalg.solve(Y, eta) - xk).max(), np.abs(np.linalg.inv(Y) - Pk).max())
R.check("L2 information filter equals Kalman filter", di < 1e-9, f"max difference {di:.1e}")
R["l2_d"] = f"{di:.0e}"

# ---- L3: sparsity of the chain ----
K3 = 20
A3, _ = fl.batch_chain(fl.linear_chain(K3, seed=1))
Y3 = A3.T @ A3
S3 = np.linalg.inv(Y3)


def nz_blocks(M, tol=1e-12):
    B = np.abs(M).reshape(K3, 2, K3, 2).max(axis=(1, 3))
    return int((B > tol * np.abs(M).max()).sum())


nY, nS = nz_blocks(Y3), nz_blocks(S3)
R.check("L3 information is block tridiagonal, covariance is dense", nY == 3 * K3 - 2 and nS == K3**2,
        f"information {nY} blocks (expected {3 * K3 - 2}), covariance {nS} blocks (expected {K3**2})")
R["l3_K"], R["l3_nY"], R["l3_nS"] = K3, nY, nS
R["l3_cov_ratio"] = f"{np.abs(S3[:2, -2:]).max() / np.abs(S3).max():.2f}"

# ---- J1: a wrong gain, short form against Joseph against Monte Carlo ----
Pj = np.array([[1.0, 0.5], [0.5, 2.0]]); Hj = np.array([[1.0, 0.0]]); Rj = np.array([[0.5]])
Kopt = Pj @ Hj.T @ np.linalg.inv(Hj @ Pj @ Hj.T + Rj)
Kb = 1.5 * Kopt
Aj = np.eye(2) - Kb @ Hj
P_short = Aj @ Pj
P_jos = Aj @ Pj @ Aj.T + Kb @ Rj @ Kb.T
e0 = rng.multivariate_normal(np.zeros(2), Pj, 200000)
n0 = rng.normal(0, np.sqrt(Rj[0, 0]), (200000, 1))
e1 = e0 @ Aj.T + n0 @ Kb.T                     # error after the update: (I - KH) e + K n
Cmc = np.cov(e1.T)
fro = lambda M: np.linalg.norm(M)
rj, rs = fro(Cmc - P_jos) / fro(P_jos), fro(Cmc - P_short) / fro(P_jos)
R.check("J1 Joseph form is the true covariance for a wrong gain", rj < 0.02 and rs > 0.10,
        f"Monte Carlo vs Joseph {100 * rj:.2f} %, vs short form {100 * rs:.1f} %")
R["j1_mc_vs_joseph_pct"], R["j1_mc_vs_short_pct"] = f"{100 * rj:.2f}", f"{100 * rs:.0f}"
R["j1_p11_short"], R["j1_p11_joseph"], R["j1_p11_mc"] = f"{P_short[0, 0]:.3f}", f"{P_jos[0, 0]:.3f}", f"{Cmc[0, 0]:.3f}"
R["j1_p11_opt"] = f"{((np.eye(2) - Kopt @ Hj) @ Pj)[0, 0]:.3f}"

# ---- J2: float32 and a very precise measurement ----
def pd(M):
    try:
        np.linalg.cholesky(M.astype(np.float64)); return True
    except np.linalg.LinAlgError:
        return False


f32 = np.float32
P2 = np.array([[1, 0.9], [0.9, 1]], f32); H2 = np.array([[1, 0]], f32); x2 = np.zeros(2, f32)
r2 = 1e-9
_, Ps2 = fl.kf_update(x2, P2, np.zeros(1, f32), H2, np.array([[r2]], f32), "short")
_, Pj2 = fl.kf_update(x2, P2, np.zeros(1, f32), H2, np.array([[r2]], f32), "joseph")
exact = r2 / (1 + r2)
R.check("J2 float32: short form loses positive definiteness, Joseph keeps it",
        (not pd(Ps2)) and pd(Pj2) and abs(Pj2[0, 0] / exact - 1) < 0.1,
        f"short P11 {Ps2[0, 0]:.2e} (PD {pd(Ps2)}), Joseph P11 {Pj2[0, 0]:.3e} (PD {pd(Pj2)}), exact {exact:.3e}")
R["j2_short_p11"], R["j2_joseph_p11"] = f"{Ps2[0, 0]:.1e}", f"{Pj2[0, 0]:.2e}"
rs_sweep = np.logspace(-12, -1, 23)
sweep = {"short": [], "joseph": []}
for rr in rs_sweep:
    ex = rr / (1 + rr)
    for form in sweep:
        _, Pf = fl.kf_update(x2, P2, np.zeros(1, f32), H2, np.array([[rr]], f32), form)
        sweep[form].append(abs(float(Pf[0, 0]) / ex - 1))

# ---- U1, U2: unscented transform and one strongly nonlinear update ----
mu, s2 = 5.0, 1.5**2
Xs, ws = fl.sigma_points(np.array([mu]), np.array([[s2]]), 2.0)
ym = ws @ Xs[:, 0] ** 2
yv = ws @ (Xs[:, 0] ** 2 - ym) ** 2
R.check("U1 unscented transform of x^2 matches the closed form", abs(ym - 27.25) < 1e-9 and abs(yv - 235.125) < 1e-9,
        f"mean {ym:.12f}, variance {yv:.9f}; linearised {mu**2:.2f} and {4 * mu**2 * s2:.2f}")
R["u1_mean"], R["u1_var"] = f"{ym:.2f}", f"{yv:.3f}"
NU = 100000
xt = rng.normal(mu, np.sqrt(s2), NU)
yt = xt**2 + rng.normal(0, 1, NU)
P0u, Ru = np.array([[s2]]), np.array([[1.0]])
ne_e, ne_u, er_e, er_u = [], [], [], []
for xi, yi in zip(xt, yt):
    xe, Pe = fl.kf_update(np.array([mu]), P0u, np.array([yi - mu**2 + 2 * mu * mu]), np.array([[2 * mu]]), Ru)
    xu, Pu = fl.ukf_update(np.array([mu]), P0u, np.array([yi]), lambda v: v**2, Ru, kappa=2.0)
    er_e.append(xe[0] - xi); er_u.append(xu[0] - xi)
    ne_e.append((xe[0] - xi) ** 2 / Pe[0, 0]); ne_u.append((xu[0] - xi) ** 2 / Pu[0, 0])
mne, mnu = np.mean(ne_e), np.mean(ne_u)
R.check("U2 UKF consistent, EKF overconfident on y = x^2", abs(mnu - 1) < 0.03 and mne > 5,
        f"mean NEES UKF {mnu:.3f}, EKF {mne:.2f}")
R["u2_nees_ukf"], R["u2_nees_ekf"] = f"{mnu:.3f}", f"{mne:.1f}"
R["u2_rmse_ukf"], R["u2_rmse_ekf"] = f"{np.sqrt(np.mean(np.square(er_u))):.3f}", f"{np.sqrt(np.mean(np.square(er_e))):.3f}"
R["u2_sig_ukf"], R["u2_sig_ekf"] = f"{np.sqrt(Pu[0, 0]):.3f}", f"{np.sqrt(Pe[0, 0]):.3f}"
R["u2_bias_ekf"] = f"{np.mean(er_e):.3f}"
# hand derivation (eq-ekf-square): with d = x - mu and K = 2 mu s2 / (4 mu^2 s2 + r), the EKF error is
# d (2 mu K - 1) + K d^2 + K n, so its mean is K s2 and its mean square (2 mu K - 1)^2 s2 + 3 K^2 s2^2 + K^2 r
Kh = 2 * mu * s2 / (4 * mu**2 * s2 + 1.0)
R["u2_bias_pred"] = f"{Kh * s2:.3f}"
R["u2_nees_ekf_pred"] = f"{((2 * mu * Kh - 1) ** 2 * s2 + 3 * Kh**2 * s2**2 + Kh**2) / (s2 * 1.0 / (4 * mu**2 * s2 + 1.0)):.1f}"

# ---- P1, P2: particle filter against the exact Kalman filter ----
def pf_1d(resample, N=2000, steps=50, seed=11):
    g = np.random.default_rng(seed)
    xs = [g.normal()]
    for _ in range(steps - 1):
        xs.append(xs[-1] + g.normal())
    zs = np.array(xs) + g.normal(size=steps)
    p = g.normal(size=N); w = np.full(N, 1.0 / N)
    m, P = 0.0, 1.0
    out = []
    for k, z in enumerate(zs):
        if k > 0:
            p = p + g.normal(size=N); m, P = m, P + 1.0
        w = w * np.exp(-0.5 * (z - p) ** 2); w /= w.sum()
        Kg = P / (P + 1.0); m, P = m + Kg * (z - m), (1 - Kg) * P
        pm = w @ p; pv = w @ (p - pm) ** 2
        out.append((m, P, pm, pv, fl.ess(w)))
        if resample and fl.ess(w) < N / 2:
            p = p[fl.systematic_resample(w, g)]; w = np.full(N, 1.0 / N)
    return np.array(out)


o1, o2 = pf_1d(True), pf_1d(False)
dm = np.mean(np.abs(o1[:, 2] - o1[:, 0]) / np.sqrt(o1[:, 1]))
vr = np.mean(o1[:, 3] / o1[:, 1])
R.check("P1 particle filter matches the exact posterior", dm < 0.1 and 0.85 <= vr <= 1.15,
        f"mean |dm|/sigma {dm:.3f}, mean variance ratio {vr:.3f}")
k_deg = int(np.argmax(o2[:, 4] < 20)) if (o2[:, 4] < 20).any() else -1
R.check("P2 without resampling the weights degenerate", 0 <= k_deg <= 29, f"ESS < 20 first at step {k_deg}; ESS at step 30 {o2[29, 4]:.2f}")
R["p1_dm"], R["p1_vr"] = f"{dm:.3f}", f"{vr:.2f}"
R["p2_step"], R["p2_ess30"] = k_deg, f"{o2[29, 4]:.1f}"
R["p2_ess_min_resampled"] = f"{o1[:, 4].min():.0f}"

# ---- E: error-state EKF for attitude on EuRoC V2_01 ----
tg, Tg, raw = datasets.euroc_groundtruth()
ti, gyro, acc = datasets.euroc_imu()
fs = 1.0 / np.median(np.diff(ti))
span = (ti >= tg[0]) & (ti <= (tg[0] + 30 if SMOKE else tg[-1]))
t, wm, am = ti[span], gyro[span], acc[span]
still = t < t[0] + 2.0                                  # the vehicle sits on the ground for the first 3 s of truth
bg0 = wm[still].mean(0)
ig, ie = ev.associate(tg, t, max_dt=0.0025)
Rgt = Tg[ig, :3, :3]
R0 = Tg[np.argmin(np.abs(tg - t[0])), :3, :3]          # yaw is unobservable from gravity, so the start is given
yaml = dict(sg=1.6968e-4 * np.sqrt(fs), sa=2.0e-3 * np.sqrt(fs), rwg=1.9393e-5, rwa=3.0e-3)
sgB, sfB, parts = fl.flight_noise(wm, am, fs)
P0 = np.diag([np.radians(2.0) ** 2] * 3 + [0.005**2] * 3 + [0.2**2] * 3)
tunings = {"A": ((yaml["sg"], yaml["rwg"], yaml["rwa"]), yaml["sa"]), "B": ((sgB, yaml["rwg"], yaml["rwa"]), sfB)}
ez = np.array([0.0, 0.0, 1.0])


def tilt_deg(Ra, Rb):
    u, v = np.einsum("nji,j->ni", Ra, ez), np.einsum("nji,j->ni", Rb, ez)
    return np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1)))


def yaw_deg(Ra, Rb):
    D = Rb @ np.swapaxes(Ra, 1, 2)                       # world-frame error
    return np.degrees(np.arctan2(D[:, 1, 0], D[:, 0, 0]))


out = {}
big = lambda v: f"{v:,.0f}" if v >= 1000 else f"{v:.2f}"
for name, (q, sf) in tunings.items():
    Rs, Ps, nis = fl.run_attitude(t, wm, am, R0, bg0, P0, q, sf)
    e = fl.attitude_error(Rs[ie], Rgt)
    ne = fl.nees(e, Ps[ie])
    out[name] = dict(R=Rs[ie], P=Ps[ie], nees=ne, tilt=tilt_deg(Rs[ie], Rgt), yaw=yaw_deg(Rs[ie], Rgt), nis=nis)
    o = out[name]
    R[f"e{name}_tilt_rms_deg"] = f"{np.sqrt(np.mean(o['tilt'] ** 2)):.2f}"
    R[f"e{name}_tilt_max_deg"] = f"{o['tilt'].max():.2f}"
    R[f"e{name}_yaw_end_deg"] = f"{o['yaw'][-1]:.2f}"
    R[f"e{name}_nees_mean"] = big(ne.mean())
    R[f"e{name}_nees_median"] = big(np.median(ne))
    R[f"e{name}_in_band_pct"] = f"{100 * np.mean((ne > BAND[0]) & (ne < BAND[1])):.0f}"
    R[f"e{name}_above_pct"] = f"{100 * np.mean(ne > BAND[1]):.0f}"
    R[f"e{name}_below_pct"] = f"{100 * np.mean(ne < BAND[0]):.0f}"
    R[f"e{name}_sig_tilt_end_deg"] = f"{np.degrees(np.sqrt(np.linalg.eigvalsh(o['P'][-1])[0])):.3f}"
    R[f"e{name}_sig_yaw_end_deg"] = f"{np.degrees(np.sqrt(np.linalg.eigvalsh(o['P'][-1])[-1])):.2f}"
    R[f"e{name}_nis_mean"] = big(nis.mean())
    # diagnostic, not a check: split the NEES into tilt (2 dof) and yaw (1 dof) in the world frame
    ew = np.einsum("nij,nj->ni", o["R"], e)
    Pw = o["R"] @ o["P"] @ np.swapaxes(o["R"], 1, 2)
    R[f"e{name}_nees_tilt_mean"] = big(fl.nees(ew[:, :2], Pw[:, :2, :2]).mean())
    R[f"e{name}_nees_yaw_mean"] = f"{(ew[:, 2] ** 2 / Pw[:, 2, 2]).mean():.3f}"
Rgyro = fl.run_attitude(t, wm, am, R0, bg0, np.zeros((9, 9)), (0, 0, 0), 1.0)[0][ie]   # P = 0, so K = 0: gyro only
tilt_g, yaw_g = tilt_deg(Rgyro, Rgt), yaw_deg(Rgyro, Rgt)
rmsB, rmsG = np.sqrt(np.mean(out["B"]["tilt"] ** 2)), np.sqrt(np.mean(tilt_g**2))
R.check("E1 tuning B tilt error", rmsB < 1.0 and rmsB < rmsG, f"RMS tilt {rmsB:.3f} deg, gyro only {rmsG:.3f} deg")
inB = np.mean((out["B"]["nees"] > BAND[0]) & (out["B"]["nees"] < BAND[1]))
R.check("E2 tuning B NEES in the per-sample band", inB >= 0.8,
        f"{100 * inB:.1f} % inside [{BAND[0]:.3f}, {BAND[1]:.2f}]; mean {out['B']['nees'].mean():.2f}")
abA = np.mean(out["A"]["nees"] > BAND[1])
R.check("E3 tuning A (sensor.yaml) is overconfident", abA > 0.5, f"{100 * abA:.1f} % above {BAND[1]:.2f}; mean {out['A']['nees'].mean():.1f}")
Kn = len(out["B"]["nees"])
lo, hi = chi2.ppf([0.025, 0.975], 3 * Kn) / Kn
R["e_run_band"] = f"{lo:.3f} to {hi:.3f}"
R["e_samples"], R["e_duration_s"] = f"{Kn:,}", f"{t[-1] - t[0]:.0f}"
R["gyro_tilt_rms_deg"], R["gyro_yaw_end_deg"] = f"{rmsG:.2f}", f"{yaw_g[-1]:.2f}"
R["sg_yaml"], R["sa_yaml"] = f"{yaml['sg']:.4f}", f"{yaml['sa']:.3f}"
R["sg_B"], R["sf_B"] = f"{sgB:.3f}", f"{sfB:.2f}"
R["vib_B"], R["sdyn_B"], R["tau_B"] = f"{parts['vib']:.2f}", f"{parts['sdyn']:.3f}", f"{parts['tau']:.2f}"
R["bg0"] = ", ".join(f"{v:.4f}" for v in bg0)
gb_dir = R0.T @ ez                                       # gravity direction in the body at the start
ba_gt = raw[np.argmin(np.abs(tg - t[0])), 14:17]
ba_h = np.linalg.norm(ba_gt - (ba_gt @ gb_dir) * gb_dir)
R["ba_gt_horiz"], R["ba_gt_tilt_deg"] = f"{ba_h:.2f}", f"{np.degrees(np.arctan2(ba_h, 9.81)):.1f}"
spd = np.linalg.norm(raw[:, 8:11], axis=1)
R["takeoff_s"] = f"{tg[np.argmax(spd > 0.05)] - t[0]:.1f}"
R["band_lo"], R["band_hi"] = f"{BAND[0]:.3f}", f"{BAND[1]:.2f}"

# ---- F1, F2: linearised at a bad estimate ----
Fn = int(round(20 * fs))
tF, wF, aF = t[:Fn], wm[:Fn], am[:Fn]
iF = ie < Fn
SF_PRECISE = 0.5      # post hoc (see below): a measurement ten times more precise than tuning B's
fail = {}
for deg, sf in [(120.0, sfB), (5.0, sfB), (120.0, SF_PRECISE), (5.0, SF_PRECISE)]:
    Rbad = pose.rotvec_to_R([np.radians(deg), 0, 0]) @ R0
    PF0 = P0.copy(); PF0[:3, :3] = np.radians(deg) ** 2 * np.eye(3)
    Rs, Ps, _ = fl.run_attitude(tF, wF, aF, Rbad, bg0, PF0, tunings["B"][0], sf)
    e = fl.attitude_error(Rs[ie[iF]], Rgt[iF])
    ne = fl.nees(e, Ps[ie[iF]])
    smin = np.degrees(np.sqrt(np.linalg.eigvalsh(Ps[ie[iF]])[:, 0]))
    fail[deg, sf] = dict(t=tF[ie[iF]] - tF[0], nees=ne, smin=smin, err=np.degrees(np.linalg.norm(e, axis=1)))
f1 = fail[120.0, sfB]
w5 = f1["t"] <= 5.0
hit = w5 & (f1["nees"] > 100) & (f1["smin"] < 12.0)
R.check("F1 linearised far from the truth: overconfident while P shrinks", f1["nees"][0] < BAND[1] and hit.any(),
        f"first NEES {f1['nees'][0]:.2f}; max NEES in 5 s {f1['nees'][w5].max():.0f} at {f1['t'][w5][np.argmax(f1['nees'][w5])]:.2f} s, "
        f"smallest sigma then {f1['smin'][w5][np.argmax(f1['nees'][w5])]:.2f} deg")
f2 = fail[5.0, sfB]
m5 = f2["nees"][f2["t"] <= 5.0].max()
R.check("F2 control: a good linearisation point does not blow up", m5 < 100, f"max NEES in 5 s {m5:.1f}")
k1 = np.argmax(f1["nees"][w5])
R["f1_nees0"], R["f1_nees_max"], R["f1_t_max"] = f"{f1['nees'][0]:.2f}", f"{f1['nees'][w5].max():.0f}", f"{f1['t'][w5][k1]:.2f}"
R["f1_smin_at_max"], R["f1_err_at_max"] = f"{f1['smin'][w5][k1]:.2f}", f"{f1['err'][w5][k1]:.0f}"
R["f1_err_5s"], R["f1_err_20s"] = f"{f1['err'][w5][-1]:.1f}", f"{f1['err'][-1]:.2f}"
R["f1_nees_20s"] = f"{f1['nees'][-1]:.1f}"
R["f2_nees_max"] = f"{m5:.1f}"
k100 = np.nonzero(f1["nees"] > 100)[0]
R["f1_over100_s"] = f"{(f1['t'][k100[-1]] - f1['t'][k100[0]]) if len(k100) else 0:.1f}"
R["f1_err_after1"], R["f1_smin_after1"] = f"{f1['err'][0]:.0f}", f"{f1['smin'][0]:.0f}"

# ---- post hoc, written on 2026-12-17 after F1 failed in the smoke run (see ledger.md); not pre-registered ----
# The test that found the cause: with tuning B's sigma_f the first update only shrinks the tilt sigma from 120 to
# about 28 deg, and the error is walked down over ~10 updates at the same pace as P. With sigma_f = 0.5 m/s^2 one
# update collapses sigma to ~3 deg while the error is ~69 deg. These checks record that finding with F1's thresholds.
g1_, g2_ = fail[120.0, SF_PRECISE], fail[5.0, SF_PRECISE]
w5p = g1_["t"] <= 5.0
hitp = w5p & (g1_["nees"] > 100) & (g1_["smin"] < 12.0)
R.check("PF1 (post hoc) precise measurement, 120 deg start: overconfident while P shrinks", hitp.any(),
        f"max NEES in 5 s {g1_['nees'][w5p].max():.0f}; samples with NEES > 100 and sigma < 12 deg: {hitp.sum()}; "
        f"error at 20 s {g1_['err'][-1]:.1f} deg")
R.check("PF2 (post hoc) precise measurement, 5 deg start: no blow-up", g2_["nees"][g2_["t"] <= 5.0].max() < 100,
        f"max NEES in 5 s {g2_['nees'][g2_['t'] <= 5.0].max():.1f}")
kp = np.argmax(g1_["nees"][w5p])
R["pf1_nees_max"], R["pf1_t_max"] = f"{g1_['nees'][w5p].max():.0f}", f"{g1_['t'][w5p][kp]:.2f}"
R["pf1_smin_after1"], R["pf1_err_after1"] = f"{g1_['smin'][0]:.1f}", f"{g1_['err'][0]:.0f}"
R["pf1_err_5s"], R["pf1_err_20s"] = f"{g1_['err'][w5p][-1]:.1f}", f"{g1_['err'][-1]:.1f}"
R["pf1_smin_20s"], R["pf1_nees_20s"] = f"{g1_['smin'][-1]:.2f}", f"{g1_['nees'][-1]:.0f}"
R["pf2_nees_max"] = f"{g2_['nees'][g2_['t'] <= 5.0].max():.1f}"
R["sf_precise"] = f"{SF_PRECISE}"
g3 = g1_["t"] <= 3.0                                     # on the ground: only the linearisation point differs
R["pf_ground_nees120_min"] = f"{g1_['nees'][g3][1:].min():.0f}"
R["pf_ground_nees5_max"] = f"{g2_['nees'][g3].max():.1f}"
R["pf2_err_20s"], R["pf2_nees_20s"] = f"{g2_['err'][-1]:.1f}", f"{g2_['nees'][-1]:.0f}"

# ---- F1r (registered after the decision of 2026-12-20): strong measurement, held-out sequences ----
s0r, sfr = np.radians(120.0), 0.5
s_hand = (1 / s0r**2 + 9.81**2 / (sfr**2 + 0.2**2)) ** -0.5
f1r_ok, f1r_txt = s_hand < s0r / 10, []
for seq in ("V2_02_medium", "V2_03_difficult"):
    tg2, Tg2, _ = datasets.euroc_groundtruth(seq)
    ti2, gy2, ac2 = datasets.euroc_imu(seq)
    sp2 = (ti2 >= tg2[0]) & (ti2 <= tg2[0] + 20)
    t2, w2, a2 = ti2[sp2], gy2[sp2], ac2[sp2]
    R02 = Tg2[np.argmin(np.abs(tg2 - t2[0])), :3, :3]
    bg02 = w2[t2 < t2[0] + 2.0].mean(0)
    ig2, ie2 = ev.associate(tg2, t2, max_dt=0.0025)
    P0r = P0.copy(); P0r[:3, :3] = s0r**2 * np.eye(3)
    Rs2, Ps2, _ = fl.run_attitude(t2, w2, a2, pose.rotvec_to_R([0, s0r, 0]) @ R02, bg02, P0r, tunings["B"][0], sfr)
    ne2 = fl.nees(fl.attitude_error(Rs2[ie2], Tg2[ig2, :3, :3]), Ps2[ie2])
    sm2 = np.sqrt(np.linalg.eigvalsh(Ps2[ie2])[:, 0])
    s1 = np.sqrt(np.linalg.eigvalsh(Ps2[0])[0])
    w5r = t2[ie2] - t2[0] <= 5.0
    hit2 = w5r & (ne2 > 100) & (sm2 < s0r / 10)
    f1r_ok &= bool(abs(s1 / s_hand - 1) <= 1e-6 and hit2.any())
    f1r_txt.append(f"{seq[:5]}: sigma after one update {np.degrees(s1):.4f} deg (hand {np.degrees(s_hand):.4f}), "
                   f"max NEES in 5 s {ne2[w5r].max():.0f}, {hit2.sum()} samples with NEES > 100 and sigma < 12 deg")
    R[f"f1r_{seq[:5].lower()}_nees_max"], R[f"f1r_{seq[:5].lower()}_hits"] = f"{ne2[w5r].max():.0f}", int(hit2.sum())
R.check("F1r (registered after the decision of 2026-12-20) strong measurement, 120 deg start: overconfident "
        "while P shrinks", f1r_ok, "; ".join(f1r_txt))
R["f1r_sig_hand_deg"] = f"{np.degrees(s_hand):.2f}"

# ---- interactive data: a 1D filter the reader tunes ----
g1 = np.random.default_rng(21)
n1 = 150
xt1 = np.cumsum(g1.normal(0, 0.1, n1))
z1 = xt1 + g1.normal(0, 0.5, n1)
R.data("kf1d", {"x": np.round(xt1, 4).tolist(), "z": np.round(z1, 4).tolist(), "q_true": 0.01, "r_true": 0.25})


def kf1d(q, r):
    m, P, ms, ss = 0.0, 1.0, [], []
    for k, z in enumerate(z1):
        if k > 0:
            P += q
        Kg = P / (P + r); m += Kg * (z - m); P *= 1 - Kg
        ms.append(m); ss.append(np.sqrt(P))
    return np.array(ms), np.array(ss), Kg


# ---- figures ----
f, ax = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
for a, (q, label) in zip(ax, [(1e-4, "q 100 times too small"), (1e-2, "q and r as simulated"), (1.0, "q 100 times too large")]):
    m1, s1, Kg = kf1d(q, 0.25)
    a.fill_between(np.arange(n1), m1 - 2 * s1, m1 + 2 * s1, color=C[0], alpha=0.25, lw=0)
    a.plot(z1, ".", color="#999999", ms=2.5, label="measurement")
    a.plot(xt1, color=REF, lw=1.4, label="truth")
    a.plot(m1, color=C[0], lw=1.2, ls="--", label="estimate ± 2σ")
    a.set_title(f"{label}\nsteady gain {Kg:.2f}, inside band {100 * np.mean(np.abs(m1 - xt1) < 2 * s1):.0f} %")
    a.set_xlabel("step")
ax[0].set_ylabel("x")
ax[0].legend(loc="lower left", fontsize=8)
R.fig(f, "kf1d-static")

f, ax = plt.subplots(1, 2, figsize=(7.5, 3.4))
for a, M, title in [(ax[0], Y3, "information matrix (block tridiagonal)"), (ax[1], S3, "covariance (dense)")]:
    a.imshow(np.log10(np.abs(M) + 1e-16), cmap="Greys", vmin=-6, vmax=np.log10(np.abs(M).max()))
    a.set_title(title)
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
R.fig(f, "chain-sparsity")

f, ax = plt.subplots(figsize=(5.8, 3.2))
ax.loglog(rs_sweep, np.maximum(sweep["short"], 1e-9), "o-", color=C[1], ms=3, label="(I − KH)P, float32")
ax.loglog(rs_sweep, np.maximum(sweep["joseph"], 1e-9), "s--", color=C[0], ms=3, label="Joseph form, float32")
ax.axvline(np.finfo(np.float32).eps, color=REF, ls=":", lw=1)
ax.text(np.finfo(np.float32).eps * 1.5, 0.3, "float32 eps", color=REF, fontsize=8)
ax.set_xlabel("measurement variance R (prior variance 1)")
ax.set_ylabel("relative error of posterior P11")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
R.fig(f, "joseph-float32")

tt = t[ie] - t[0]
f, ax = plt.subplots(3, 1, figsize=(8.5, 8.0), sharex=True)
for name, ls, col in [("A", ":", C[1]), ("B", "-", C[0])]:
    ax[0].semilogy(tt, out[name]["tilt"], color=col, ls=ls, lw=1.2, label=f"tuning {name}")
    ax[2].semilogy(tt, np.maximum(out[name]["nees"], 1e-4), color=col, ls=ls, lw=1.0)
sB = np.degrees(np.sqrt(np.linalg.eigvalsh(out["B"]["P"])))
ax[0].semilogy(tt, tilt_g, color=REF, lw=1.2, ls="--", label="gyro only")
ax[0].semilogy(tt, 2 * sB[:, 1], color=C[2], lw=1.4, ls="-.", label="2σ of tuning B")
ax[0].set_ylim(0.1, 60)
ax[0].yaxis.set_major_formatter(lambda v, _: f"{v:g}")
ax[0].set_ylabel("tilt error (deg)")
ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
ax[1].plot(tt, out["B"]["yaw"], color=C[0], lw=1.2)
ax[1].plot(tt, yaw_g, color=REF, lw=1.2, ls="--")
ax[1].fill_between(tt, -2 * sB[:, 2], 2 * sB[:, 2], color=C[0], alpha=0.15, lw=0)
ax[1].text(98, 22, "±2σ of tuning B\n(largest axis)", ha="center", color=REF, fontsize=9)
ax[1].set_ylabel("yaw error (deg)")
ax[2].axhspan(*BAND, color="#dddddd", lw=0, zorder=0)
ax[2].text(tt[-1], BAND[1] * 3, "grey: per-sample 95 % band", ha="right", fontsize=9, color=REF)
ax[2].set_ylabel("NEES")
ax[2].set_xlabel("time (s)")
f.align_ylabels(ax)
R.fig(f, "esekf-euroc")

f, ax = plt.subplots(2, 2, figsize=(9.5, 6.2), sharex=True)
for row, sf, lab in [(0, sfB, f"$\\sigma_f$ = {sfB:.1f} m/s² (tuning B)"), (1, SF_PRECISE, f"$\\sigma_f$ = {SF_PRECISE} m/s²")]:
    for deg, ls, col in [(120.0, "-", C[1]), (5.0, "--", C[0])]:
        d = fail[deg, sf]
        ax[row, 0].semilogy(d["t"], np.maximum(d["nees"], 1e-4), color=col, ls=ls, lw=1.2)
        ax[row, 1].semilogy(d["t"], d["err"], color=col, ls=ls, lw=1.4, label=f"true error, {deg:.0f}° start")
        ax[row, 1].semilogy(d["t"], d["smin"], color=col, ls=":", lw=1.8, label=f"smallest σ, {deg:.0f}° start")
    ax[row, 0].axhspan(*BAND, color="#dddddd", lw=0, zorder=0)
    ax[row, 0].set_ylabel("NEES"); ax[row, 1].set_ylabel("angle (deg)")
    ax[row, 0].set_title(f"NEES, {lab}"); ax[row, 1].set_title(f"error and σ, {lab}")
    ax[row, 1].yaxis.set_major_formatter(lambda v, _: f"{v:g}")
ax[1, 0].set_xlabel("time (s)"); ax[1, 1].set_xlabel("time (s)")
f.tight_layout()
f.legend(*ax[0, 1].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.01), ncol=4)
R.fig(f, "esekf-bad-start")

# ---- video: particles on a 2D range-only problem, with and without resampling ----
if True:                                                # the video is made in the smoke run too
    from matplotlib.animation import FFMpegWriter
    gv = np.random.default_rng(5)
    beacons = np.array([[-5.0, 0.0], [5.0, 0.0]])
    Nv, steps, vel = 1000, 40, np.array([0.25, 0.25])
    truth = np.array([2.0, 3.0]) + np.arange(steps)[:, None] * vel + np.cumsum(gv.normal(0, 0.05, (steps, 2)), 0)
    rng_meas = np.linalg.norm(truth[:, None] - beacons[None], axis=2) + gv.normal(0, 0.3, (steps, 2))
    init = gv.uniform(-10, 10, (Nv, 2))
    sets = {"resampled": [init.copy(), np.full(Nv, 1.0 / Nv)], "never resampled": [init.copy(), np.full(Nv, 1.0 / Nv)]}
    media = R.out("media")
    fig, axs = plt.subplots(1, 2, figsize=(8, 4.2))
    writer = FFMpegWriter(fps=4, metadata={"title": "particle filter, range to two beacons"})
    ess_log = {k: [] for k in sets}
    with writer.saving(fig, str(media / "particles.mp4"), dpi=90):
        for k in range(steps):
            for a, (name, (p, w)) in zip(axs, sets.items()):
                if k > 0:
                    p += vel + gv.normal(0, 0.1, p.shape)
                d = np.linalg.norm(p[:, None] - beacons[None], axis=2)
                w *= np.exp(-0.5 * (((d - rng_meas[k]) / 0.3) ** 2).sum(1)); w /= w.sum()
                e_ = fl.ess(w); ess_log[name].append(e_)
                a.cla()
                a.scatter(p[:, 0], p[:, 1], s=2 + 400 * w, color=C[0], alpha=0.5, lw=0)
                a.plot(*beacons.T, "^", color=REF, ms=8)
                a.plot(*truth[k], "x", color=C[1], ms=10, mew=2.5)
                a.set_xlim(-10, 15); a.set_ylim(-10, 15); a.set_aspect("equal")
                a.set_title(f"{name}: step {k}, ESS {e_:.0f} of {Nv}", fontsize=9)
                if name == "resampled" and e_ < Nv / 2:
                    idx = fl.systematic_resample(w, gv)
                    sets[name] = [p[idx].copy(), np.full(Nv, 1.0 / Nv)]
                else:
                    sets[name] = [p, w]
            writer.grab_frame()
    plt.close(fig)
    R["video_mb"] = f"{(media / 'particles.mp4').stat().st_size / 1e6:.2f}"
    R["video_ess_end_never"] = f"{ess_log['never resampled'][-1]:.1f}"

f, ax = plt.subplots(figsize=(6, 2.8))
ax.semilogy(o1[:, 4], color=C[0], label="systematic resampling when ESS < N/2")
ax.semilogy(o2[:, 4], color=C[1], ls="--", label="never resampled")
ax.axhline(20, color=REF, ls=":", lw=0.8)
ax.text(49, 23, "0.01 N", ha="right", fontsize=8)
ax.set_xlabel("step"); ax.set_ylabel("ESS (before resampling)")
ax.legend(fontsize=8)
R.fig(f, "pf-ess")
R.write()
