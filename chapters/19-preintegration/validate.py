"""Chapter 19 lab: IMU preintegration between keyframes of EuRoC V2_01, against brute-force integration, GTSAM 4.2,
central differences, a Monte Carlo of the noise, and the ground truth; and the bias change that breaks the first-order
correction.

Keyframe intervals: T = 0.1, 0.2, 0.3, 0.4, 0.5 s (20 to 100 samples at 200 Hz), one interval of each length starting
every 1 s from 1 s after take-off to 1 s before landing (take-off and landing as in chapter 18: ground-truth speed
0.1 m/s); an interval is used only if ground-truth samples lie within 0.1 ms of both its ends. Biases b_bar are the
ground-truth biases at the interval start. Noise densities from imu0/sensor.yaml (chapter 18). Smoke (--smoke): only
the starts in the first 10 s of the flight; every statistic keeps its N.

Answerability, worked out before the checks below were written (2026-12-17), from sensor.yaml, g and the raw signal:
  noise level: sqrt(tr Sigma_vv) ~ sqrt(3 sa^2 T + 2 g^2 sg^2 T^3 / 3) = 1.1 mm/s (T = 0.1 s) to 2.5 mm/s (0.5 s);
  the white-noise covariance is tiny next to what the ground truth can resolve, so the ground-truth residual will be
  dominated by model and reference errors, not by the noise (R1, R2 predict how much).
  Monte Carlo: N = 2000 draws per interval resolves a 3 % error in the covariance scale (3 standard errors of the mean
  NEES, sqrt(18 / N) / 9); the first-order (linearisation) error is of the size of the rotation noise, ~1e-4 relative,
  so N1 should pass and N2 must fail by orders of magnitude.
  First-order bias correction: Delta v and Delta p are affine in b_a, so an accelerometer bias change is corrected
  exactly (F4). A gyro bias change s u leaves a second-order velocity error of about |a_perp| s^2 T^3 / 6 (from the
  second-order term of Exp(J dbg) acting on the specific force, with J_ik ~ -t I), which equals the noise level at
  s* ~ 0.11 rad/s (T = 0.5 s) to 0.8 rad/s (T = 0.1 s). EuRoC's gyro bias is 0.085 rad/s, so a VIO that starts from
  zero bias with 0.5 s keyframes sits just below the crossing. Velocity should cross before rotation and position.
  GTSAM 4.2 integrates rotation in its tangent space (TangentPreintegration.cpp: theta += J_r^-1(theta) w dt, R = Exp
  (theta) for p and v). Its rotation differs from the product of exponentials by d_k = Log(Exp(theta_k) Exp(w_k dt))
  - theta_k - J_r^-1(theta_k) w_k dt per step, second order in w dt, so the bounds below are derived from those d_k.

Criteria, written before the first run (2026-12-17):
  H1 (hand calculation) w = b_g and constant specific force a over 100 intervals: Delta R = I, Delta v = a T,
     Delta p = a T^2 / 2 within 1e-12; Sigma_phiphi and Sigma_vv equal the hand calculation within 1e-10 relative.
     Written for the forward hold as sg^2 T I and sa^2 T I + sg^2 dt^3 (n-1) n (2n-1) / 6 (|a|^2 I - a a^T); since
     2026-12-20 (centred hold, 101 samples, end cells dt/2, ledger.md) the hand calculation is sg^2 (T - dt/2) I and
     sa^2 (T - dt/2) I + sg^2 dt^3 (sum_{j<n} j^2 + (n - 1/2)^2 / 4 + 1/16) (|a|^2 I - a a^T) (tests/test_preint.py)
  B1 brute force: predict(state_i, preintegration) equals slamfoundry.imu.strapdown from the ground-truth state over the
     same samples within 1e-10 (rad, m/s, m), at b_bar and again after integrating anew at b_bar + 0.1 rad/s u
  G1 GTSAM PreintegratedImuMeasurements, same samples, biases and hold (since 2026-12-20 two half steps per interval,
     gtsam_steps), the sums below over GTSAM's steps: rotation gap <= 2 D + 1e-10 rad with
     D = sum_k |d_k|; velocity gap <= 2 sum_k |a_k| D_k dt + 1e-10; position gap <= 2 sum_k (Dv_k dt +
     |a_k| D_k dt^2 / 2) + 1e-10 (D_k, Dv_k partial sums)
  G2 GTSAM covariance (gyro and accel covariances sg^2 I, sa^2 I; integration covariance 0), mapped to the course by
     GTSAM_PERM9 and J_r(theta): max |lambda(Sigma_course^-1 Sigma_gtsam) - 1| <= 10 max_k |w_k| dt on every interval
     (a first-order discretisation gap, factor 10 margin), and on the 5 intervals with the largest gap, splitting
     every sample into two halves of dt/2 shrinks it by a factor in [1.6, 2.4]
  G3 the same for PreintegratedCombinedMeasurements with the sensor.yaml bias random walks (initial-bias covariance
     set to zero), 15 x 15, against preint.preintegrate(walk=...), mapped by GTSAM_PERM15 and J_r(theta)
  G2r, G3r (registered 2026-12-21 of that day; ledger.md, g2_like.py) G2 and G3 compared unlike noise
     conventions: gtsam_steps presents every sample as two independent half-step measurements of variance
     sigma^2 / (dt/2) each, so the end samples carry twice the variance the sensor gives them (g2_like.py A: Sigma_phiphi
     sg^2 T against sg^2 (T - dt/2), a gap of dt / (2 T) at zero rate, where G2's bound is zero). Replacement: GTSAM fed
     the course's convention (run_gtsam_like: one step per cell, specific force turned to the stamp, end-cell white-noise
     covariances halved), otherwise G2's and G3's criteria unchanged (bound 10 max|w| dt, the first-order
     discretisation gap with factor 10 margin; halving ratio in [1.6, 2.4] on the 5 largest gaps, a first-order gap
     halves). Data not looked at by the author: the intervals starting 0.5 s after each of the above (starts t_up + 1.5,
     2.5, ...; smoke: first 10 s), sharing at most an end sample with any interval used before. Tested on known outcomes by g2_like.py:
     the hand case (A) passes, the half-step feed fails (gap / bound 11.5)
  G4 the IMU factor: GTSAM ImuFactor.evaluateError on ground-truth states, mapped to the course by
     r_phi = -e_R, r_v = -R_i^T R_j e_v, r_p = -R_i^T R_j e_p, equals preint.residual within G1's bounds
  J1 bias Jacobians against central differences (slamfoundry.lie.numdiff, h = 1e-6, right retraction on Delta R):
     max |difference| <= 1e-6 max(1, max |J|) on every interval
  N1 Monte Carlo at the start 10 s after take-off, one interval per T, N = 2000: the true samples are the IMU samples
     minus the ground-truth biases, each draw adds white noise of std sigma / sqrt(dt); error (Log(dR0^T dR), dv - dv0,
     dp - dp0); mean NEES within 9 +- 3 sqrt(18 / N) and the fraction below chi2_9(0.95) within 0.95 +- 3
     sqrt(0.0475 / N), for every T
  N2 the tester can fail: the same draws scored against a covariance built with the density used as the per-sample
     standard deviation (chapter 18's unit trap) give a mean NEES above 100 for every T
  C1 the covariance barely depends on the bias (Forster and GTSAM keep it fixed; Barfoot recomputes it each
     iteration): max |lambda(Sigma(0)^-1 Sigma(b_bar)) - 1| <= 0.02 on every interval
  R1 ground truth with its biases: at T = 0.5 s the median |r_p| is within a factor 3 of g sin(eps) T^2 / 2 and the
     median |r_v| within a factor 3 of g sin(eps) T, eps = 0.54 deg (chapter 01's median attitude disagreement between
     this IMU and the ground truth; chapter 18 S3 passed with the same prediction at 1 s)
  R2 the white-noise covariance does not explain that residual: median NEES at T = 0.5 s above chi2_9(0.999) = 27.9
  F1 failure: gyro bias change s u (u = direction of the ground-truth gyro bias), s on 41 log-spaced values from 1e-3 to
     1 rad/s; error of the first-order correction against integrating anew. For each T the median |e_v| curve has a
     log-log slope in [1.9, 2.1] over s = 0.003 to 0.03 rad/s
  F2 at s = 0.01 rad/s the median ratio |e_v| / (|a_perp| s^2 T^3 / 6) is in [0.5, 2] for each T, with |a_perp| the
     mean over the interval of |a_k x u|
  F4 an accelerometer bias change alone (same s grid in m/s^2, direction of the ground-truth b_a) leaves a correction
     error below 1e-10 (m/s, m)
  F5 for each T the velocity error reaches its noise level sqrt(tr Sigma_vv) at a smaller s than the rotation and
     position errors reach theirs
Run: python chapters/19-preintegration/validate.py [--smoke]
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import gtsam
from scipy.linalg import eigh
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, imu, lie, preint

R = Results(__file__)
SEQ, DT, G = "V2_01_easy", 0.005, imu.GRAVITY
SG, SA, SBG, SBA = 1.6968e-4, 2.0e-3, 1.9393e-5, 3.0e-3        # imu0/sensor.yaml, checked in chapter 18
TS = [0.1, 0.2, 0.3, 0.4, 0.5]
EPS = np.radians(float(json.loads((Path(__file__).resolve().parents[1] / "01-frames/results.json").read_text())
                       ["values"]["diag_median_deg"]))  # chapter 01's median tilt
S_GRID = np.logspace(-3, 0, 41)
N_MC = 2000
I3 = np.eye(3)


def maxdev(S_ref, S):
    """max |lambda - 1| of the generalised eigenproblem S x = lambda S_ref x: a scale-free covariance difference."""
    return np.abs(eigh(S, S_ref, eigvals_only=True) - 1).max()


def log_batch(Rs):
    return np.array([lie.log_so3(x) for x in Rs.reshape(-1, 3, 3)]).reshape(Rs.shape[:-1])


def pick(p, idx):
    """One interval (or a new axis) out of a stacked Preint; dt is the only field that is not an array."""
    return preint.Preint(*[x[idx] if isinstance(x, np.ndarray) else x for x in p])


def crossing(curve):
    """First s at which a rising curve reaches 1, interpolated in log-log; inf if it never does."""
    k = int(np.argmax(curve >= 1))
    if curve[k] < 1:
        return np.inf
    if k == 0:
        return S_GRID[0]
    x0, x1, y0, y1 = np.log(S_GRID[k - 1]), np.log(S_GRID[k]), np.log(curve[k - 1]), np.log(curve[k])
    return float(np.exp(x0 - y0 * (x1 - x0) / (y1 - y0)))


# ---------------- H1: the hand calculation (synthetic, independent of the data) ----------------
n1, a1, bg1, ba1 = 100, np.array([9.6, 0.4, -1.3]), np.array([-0.002, 0.025, 0.082]), np.array([-0.02, 0.12, 0.07])
p1 = preint.preintegrate(np.tile(bg1, (n1 + 1, 1)), np.tile(a1 + ba1, (n1 + 1, 1)), DT, bg1, ba1, noise=(SG, SA))
T1 = n1 * DT
M2 = (n1 - 1) * n1 * (2 * n1 - 1) / 6 + (n1 - 0.5) ** 2 / 4 + 1 / 16          # centred hold: end cells dt/2
Svv1 = SA ** 2 * (T1 - DT / 2) * I3 + SG ** 2 * DT ** 3 * M2 * (a1 @ a1 * I3 - np.outer(a1, a1))
h_mean = max(np.abs(p1.dR - I3).max(), np.abs(p1.dv - a1 * T1).max(), np.abs(p1.dp - a1 * T1 ** 2 / 2).max())
h_cov = max(np.abs(p1.cov[:3, :3] - SG ** 2 * (T1 - DT / 2) * I3).max() / (SG ** 2 * T1), np.abs(p1.cov[3:6, 3:6] - Svv1).max() / np.abs(Svv1).max())
R.check("H1 a body that does not turn: means and covariance by hand", h_mean <= 1e-12 and h_cov <= 1e-10,
        f"means {h_mean:.1e}, covariance {h_cov:.1e} relative")

# ---------------- data and intervals ----------------
ti, gyro, acc = datasets.euroc_imu(SEQ)
tg, Tg, raw = datasets.euroc_groundtruth(SEQ)
moving = np.nonzero(np.linalg.norm(raw[:, 8:11], axis=1) > 0.1)[0]
t_up, t_down = tg[moving[0]], tg[moving[-1]]
starts = np.arange(t_up + 1.0, (t_up + 11.0) if SMOKE else (t_down - 1.0), 1.0)
R["flight_s"] = f"{t_down - t_up:.0f}"


def gt_index(t):
    j = int(np.argmin(np.abs(tg - t)))
    return j if abs(tg[j] - t) < 1e-4 else None


def intervals(starts):
    """T -> dict of stacked arrays over the intervals of that length starting at `starts`."""
    return {T: one_length(T, starts) for T in TS}


def one_length(T, starts):
    n = int(round(T / DT))
    rows = []
    for t0 in starts:
        k0 = int(np.searchsorted(ti, t0))
        j0, j1 = gt_index(ti[k0]), gt_index(ti[k0 + n])
        if j0 is None or j1 is None:
            continue
        rows.append(dict(w=gyro[k0:k0 + n + 1], a=acc[k0:k0 + n + 1], Ri=Tg[j0, :3, :3], Rj=Tg[j1, :3, :3],
                         pi=raw[j0, 1:4], pj=raw[j1, 1:4], vi=raw[j0, 8:11], vj=raw[j1, 8:11],
                         bg=raw[j0, 11:14], ba=raw[j0, 14:17], t0=ti[k0]))
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    out["n"] = n
    return out


IV = intervals(starts)
R["n_intervals"] = sum(len(IV[T]["t0"]) for T in TS)
R["n_per_T"] = len(IV[0.5]["t0"])
R["bg_norm_mrads"] = f"{1e3 * np.linalg.norm(IV[0.5]['bg'][0]):.0f}"

# ---------------- preintegrate every interval at the ground-truth biases ----------------
P = {T: preint.preintegrate(IV[T]["w"], IV[T]["a"], DT, IV[T]["bg"], IV[T]["ba"], noise=(SG, SA)) for T in TS}

# ---------------- B1: brute force ----------------
b1 = 0.0
for T in TS:
    d, p = IV[T], P[T]
    u = d["bg"] / np.linalg.norm(d["bg"], axis=-1, keepdims=True)
    for bg_use, pim in [(d["bg"], p), (d["bg"] + 0.1 * u, preint.preintegrate(d["w"], d["a"], DT, d["bg"] + 0.1 * u, d["ba"]))]:
        Rs, vs, ps = imu.strapdown(d["Ri"], d["vi"], d["pi"], d["w"], d["a"], DT, bg=bg_use, ba=d["ba"])
        Rj, vj, pj = preint.predict(d["Ri"], d["vi"], d["pi"], pim, bg_use, d["ba"])
        b1 = max(b1, np.abs(log_batch(np.swapaxes(Rs[:, -1], -1, -2) @ Rj)).max(), np.abs(vj - vs[:, -1]).max(),
                 np.abs(pj - ps[:, -1]).max())
R.check("B1 preintegration + predict equals integrating from the ground-truth state", b1 <= 1e-10,
        f"largest difference {b1:.1e} over {R.values['n_intervals']} intervals, at b_bar and at b_bar + 0.1 rad/s")
R["b1_max"] = f"{b1:.0e}"


# ---------------- G1-G4: GTSAM ----------------
def gtsam_params(combined):
    p = (gtsam.PreintegrationCombinedParams if combined else gtsam.PreintegrationParams).MakeSharedU(G)
    p.setGyroscopeCovariance(SG ** 2 * I3)
    p.setAccelerometerCovariance(SA ** 2 * I3)
    p.setIntegrationCovariance(np.zeros((3, 3)))
    if combined:
        p.setBiasOmegaCovariance(SBG ** 2 * I3)
        p.setBiasAccCovariance(SBA ** 2 * I3)
        p.setBiasAccOmegaInit(np.zeros((6, 6)))      # GTSAM 4.2's default is the identity
    return p


PAR, PARC = gtsam_params(False), gtsam_params(True)


def gtsam_steps(w, a, bg, ba, dt):
    """The course's centred hold as GTSAM measurements (a, w, h): per interval, sample k for dt/2, then sample k+1 for
    dt/2 with its specific force turned to its own stamp first by Exp((w_k+1 - bg) dt/2), because GTSAM adds the
    specific force before it rotates. Exact for the biases bg, ba it is built with."""
    out = []
    for k in range(len(w) - 1):
        a1 = imu.so3_exp((w[k + 1] - bg) * dt / 2) @ (a[k + 1] - ba) + ba
        out += [(a[k], w[k], dt / 2), (a1, w[k + 1], dt / 2)]
    return out


def run_gtsam(w, a, bg, ba, dt, combined=False, params=None):
    pim = (gtsam.PreintegratedCombinedMeasurements(params or PARC, gtsam.imuBias.ConstantBias(ba, bg)) if combined else
           gtsam.PreintegratedImuMeasurements(params or PAR, gtsam.imuBias.ConstantBias(ba, bg)))
    for x, y, h in gtsam_steps(w, a, bg, ba, dt):
        pim.integrateMeasurement(x, y, h)
    return pim


def to_course(S_g, theta, perm):
    """GTSAM covariance in (theta, p, v[, b_a, b_g]) to the course's (phi, v, p[, b_g, b_a]): d phi = J_r(theta) d theta."""
    S = perm.T @ S_g @ perm
    L = np.eye(len(S))
    L[:3, :3] = lie.jr_so3(theta)
    return L @ S @ L.T


def gap_bounds(w, a, bg, ba):
    """Bounds on the GTSAM gap from the per-step tangent-space error d_k (see the docstring), for one interval, summed
    over the steps GTSAM is fed (gtsam_steps)."""
    Rk, th = I3, np.zeros(3)
    D = Dv = Dp = 0.0
    for ak, wk, h in gtsam_steps(w, a, bg, ba, DT):
        ws, fa = (wk - bg) * h, np.linalg.norm(ak - ba)
        Rk = Rk @ lie.exp_so3(ws)
        th_next = lie.log_so3(Rk)
        Dp += Dv * h + 0.5 * fa * D * h ** 2
        Dv += fa * D * h
        D += np.linalg.norm(th_next - th - lie.jr_inv_so3(th) @ ws)
        th = th_next
    return D, Dv, Dp


g1 = {"rot": [], "vel": [], "pos": []}
g1_ok, g2_rows, g3_rows, g4_ok, g4_max = True, [], [], True, 0.0
for T in TS:
    d, p = IV[T], P[T]
    p15 = preint.preintegrate(d["w"], d["a"], DT, d["bg"], d["ba"], noise=(SG, SA), walk=(SBG, SBA))
    for i in range(len(d["t0"])):
        D, Dv, Dp = gap_bounds(d["w"][i], d["a"][i], d["bg"][i], d["ba"][i])
        pg = run_gtsam(d["w"][i], d["a"][i], d["bg"][i], d["ba"][i], DT)
        e_r = np.linalg.norm(lie.log_so3(p.dR[i].T @ pg.deltaRij().matrix()))
        e_v, e_p = np.linalg.norm(pg.deltaVij() - p.dv[i]), np.linalg.norm(pg.deltaPij() - p.dp[i])
        ok = e_r <= 2 * D + 1e-10 and e_v <= 2 * Dv + 1e-10 and e_p <= 2 * Dp + 1e-10
        g1_ok &= ok
        g1["rot"].append((e_r, D)); g1["vel"].append((e_v, Dv)); g1["pos"].append((e_p, Dp))
        theta = gtsam.Rot3.Logmap(pg.deltaRij())
        wmax = np.linalg.norm(d["w"][i] - d["bg"][i], axis=1).max()
        g2_rows.append((maxdev(p.cov[i], to_course(pg.preintMeasCov(), theta, preint.GTSAM_PERM9)), 10 * wmax * DT, T, i))
        pc = run_gtsam(d["w"][i], d["a"][i], d["bg"][i], d["ba"][i], DT, combined=True)
        g3_rows.append((maxdev(p15.cov[i], to_course(pc.preintMeasCov(), theta, preint.GTSAM_PERM15)), 10 * wmax * DT, T, i))
        # G4: the factor's error on ground-truth states
        f = gtsam.ImuFactor(1, 2, 3, 4, 5, pg)
        e = f.evaluateError(gtsam.Pose3(gtsam.Rot3(d["Ri"][i]), d["pi"][i]), d["vi"][i],
                            gtsam.Pose3(gtsam.Rot3(d["Rj"][i]), d["pj"][i]), d["vj"][i], gtsam.imuBias.ConstantBias(d["ba"][i], d["bg"][i]))
        M = -d["Ri"][i].T @ d["Rj"][i]
        r_g = np.concatenate([-e[:3], M @ e[6:9], M @ e[3:6]])
        r_c = preint.residual(d["Ri"][i], d["vi"][i], d["pi"][i], d["Rj"][i], d["vj"][i], d["pj"][i],
                              pick(p, i), d["bg"][i], d["ba"][i])
        dif = np.abs(r_g - r_c)
        g4_max = max(g4_max, dif.max())
        g4_ok &= np.linalg.norm(dif[:3]) <= 2 * D + 1e-10 and np.linalg.norm(dif[3:6]) <= 2 * Dv + 1e-10 \
            and np.linalg.norm(dif[6:]) <= 2 * Dp + 1e-10
g1a = {k: np.array(v) for k, v in g1.items()}
R.check("G1 GTSAM preintegrated measurements within the derived discretisation bounds", g1_ok,
        f"largest gaps: rotation {g1a['rot'][:, 0].max():.1e} rad (bound {2 * g1a['rot'][:, 1].max():.1e}), velocity "
        f"{g1a['vel'][:, 0].max():.1e} m/s, position {g1a['pos'][:, 0].max():.1e} m; largest gap / bound "
        f"{max((g1a[k][:, 0] / (2 * g1a[k][:, 1] + 1e-10)).max() for k in g1a):.2f}")
R["g1_rot_max"], R["g1_vel_max"], R["g1_pos_max"] = (f"{g1a['rot'][:, 0].max():.0e}", f"{g1a['vel'][:, 0].max():.0e}",
                                                     f"{g1a['pos'][:, 0].max():.0e}")
R["g1_rot_bound_max"] = f"{2 * g1a['rot'][:, 1].max():.0e}"


def halving(rows, combined):
    out = []
    for gap, _, T, i in sorted(rows, key=lambda r: -r[0])[:5]:
        d = IV[T]
        # every sample twice at dt/2 (2n + 1 samples), course and GTSAM alike; with the centred hold the cells move by
        # dt/4, so the input is close to, not equal to, the one at dt (ledger.md, 2026-12-20)
        w2, a2 = np.repeat(d["w"][i], 2, 0)[:-1], np.repeat(d["a"][i], 2, 0)[:-1]
        pc = preint.preintegrate(w2, a2, DT / 2, d["bg"][i], d["ba"][i], noise=(SG, SA), walk=(SBG, SBA) if combined else None)
        pg = run_gtsam(w2, a2, d["bg"][i], d["ba"][i], DT / 2, combined)
        gap2 = maxdev(pc.cov, to_course(pg.preintMeasCov(), gtsam.Rot3.Logmap(pg.deltaRij()),
                                        preint.GTSAM_PERM15 if combined else preint.GTSAM_PERM9))
        out.append(gap / gap2)
    return np.array(out)


for key, rows, comb, what in [("G2", g2_rows, False, "PreintegratedImuMeasurements covariance, 9 x 9"),
                              ("G3", g3_rows, True, "PreintegratedCombinedMeasurements covariance, 15 x 15")]:
    gaps = np.array([r[0] for r in rows]); bnd = np.array([r[1] for r in rows])
    ratio = halving(rows, comb)
    R.check(f"{key} GTSAM {what}", np.all(gaps <= bnd) and np.all((ratio >= 1.6) & (ratio <= 2.4)),
            f"largest max|lambda - 1| {gaps.max():.1e} (median {np.median(gaps):.1e}), largest gap / bound "
            f"{(gaps / bnd).max():.2f}; halving dt divides it by {ratio.min():.2f} to {ratio.max():.2f}")
    R[f"{key.lower()}_max"], R[f"{key.lower()}_med"] = f"{gaps.max():.1e}", f"{np.median(gaps):.1e}"
    R[f"{key.lower()}_ratio_min"], R[f"{key.lower()}_ratio_max"] = f"{ratio.min():.2f}", f"{ratio.max():.2f}"
R.check("G4 GTSAM ImuFactor error, mapped, equals the course residual", g4_ok, f"largest element difference {g4_max:.1e}")
R["g4_max"] = f"{g4_max:.0e}"


# ---------------- G2r, G3r: GTSAM fed the course's convention, on held-out intervals ----------------
def run_gtsam_like(w, a, bg, ba, dt, combined=False):
    """GTSAM fed the course's convention (g2_like.py): one step per cell, the specific force turned to the sample's
    stamp, and on the two end cells (dt/2) the white-noise covariances halved, since GTSAM holds density^2 / h over h
    and the sensor's sample carries density^2 / dt. GTSAM reads the params live, so they are changed between steps."""
    p = gtsam_params(combined)
    pim = (gtsam.PreintegratedCombinedMeasurements if combined else gtsam.PreintegratedImuMeasurements)(
        p, gtsam.imuBias.ConstantBias(ba, bg))
    n = len(w) - 1
    for k in range(n + 1):
        end = k in (0, n)
        p.setGyroscopeCovariance(SG ** 2 * I3 / (2 if end else 1))
        p.setAccelerometerCovariance(SA ** 2 * I3 / (2 if end else 1))
        ak = a[0] if k == 0 else imu.so3_exp((w[k] - bg) * dt / 2) @ (a[k] - ba) + ba
        pim.integrateMeasurement(ak, w[k], dt / 2 if end else dt)
    return pim


def like_gap(w, a, bg, ba, dt, combined):
    pc = preint.preintegrate(w, a, dt, bg, ba, noise=(SG, SA), walk=(SBG, SBA) if combined else None)
    pg = run_gtsam_like(w, a, bg, ba, dt, combined)
    return maxdev(pc.cov, to_course(pg.preintMeasCov(), gtsam.Rot3.Logmap(pg.deltaRij()),
                                    preint.GTSAM_PERM15 if combined else preint.GTSAM_PERM9))


IVH = intervals(starts + 0.5)              # held out: starts 0.5 s later; at most an end sample shared with the intervals above
R["n_heldout"] = sum(len(IVH[T]["t0"]) for T in TS)
for key, comb, what in [("G2r", False, "9 x 9"), ("G3r", True, "15 x 15")]:
    rows = []
    for T in TS:
        d = IVH[T]
        for i in range(len(d["t0"])):
            wmax = np.linalg.norm(d["w"][i] - d["bg"][i], axis=1).max()
            rows.append((like_gap(d["w"][i], d["a"][i], d["bg"][i], d["ba"][i], DT, comb), 10 * wmax * DT, T, i))
    ratio = []
    for gap, _, T, i in sorted(rows, key=lambda r: -r[0])[:5]:
        d = IVH[T]
        ratio.append(gap / like_gap(np.repeat(d["w"][i], 2, 0)[:-1], np.repeat(d["a"][i], 2, 0)[:-1], d["bg"][i], d["ba"][i], DT / 2, comb))
    gaps, bnd, ratio = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array(ratio)
    R.check(f"{key} GTSAM covariance fed the course's sample convention, {what}, held-out intervals "
            "(registered 2026-12-21)",
            np.all(gaps <= bnd) and np.all((ratio >= 1.6) & (ratio <= 2.4)),
            f"largest max|lambda - 1| {gaps.max():.1e} (median {np.median(gaps):.1e}), largest gap / bound "
            f"{(gaps / bnd).max():.2f} over {len(rows)} intervals; halving dt divides it by {ratio.min():.2f} to {ratio.max():.2f}")
    R[f"{key.lower()}_max"], R[f"{key.lower()}_gb"] = f"{gaps.max():.1e}", f"{(gaps / bnd).max():.2f}"
    R[f"{key.lower()}_ratio_min"], R[f"{key.lower()}_ratio_max"] = f"{ratio.min():.2f}", f"{ratio.max():.2f}"
# what the mapping is worth: the same comparison without J_r(theta), T = 0.5 s (diagnostic, not a check)
nojr, th5 = [], []
d = IV[0.5]
for i in range(len(d["t0"])):
    pg = run_gtsam(d["w"][i], d["a"][i], d["bg"][i], d["ba"][i], DT)
    nojr.append(maxdev(P[0.5].cov[i], preint.GTSAM_PERM9.T @ pg.preintMeasCov() @ preint.GTSAM_PERM9))
    th5.append(np.linalg.norm(pg.preintegrated()[:3]))
R["nojr_med"], R["nojr_max"] = f"{np.median(nojr):.1e}", f"{np.max(nojr):.1e}"
R["theta5_med"], R["theta5_max"] = f"{np.median(th5):.2f}", f"{np.max(th5):.2f}"
# Forster et al. print J_r^-1 with + (1 + cos)/(2 th sin) (printed just below their eq. 9); Sola's eq. 144 and slamfoundry have minus.
# Size of J_r^-1 J_r - I with the printed sign at 0.5 rad about an arbitrary axis (diagnostic, not a check)
phi = 0.5 * np.array([1.0, 2.0, 2.0]) / 3
K, th = lie.hat(phi), 0.5
printed = I3 + 0.5 * K + (1 / th ** 2 + (1 + np.cos(th)) / (2 * th * np.sin(th))) * K @ K
R["forster_sign_err"] = f"{np.abs(printed @ lie.jr_so3(phi) - I3).max():.2f}"
R["course_sign_err"] = f"{np.abs(lie.jr_inv_so3(phi) @ lie.jr_so3(phi) - I3).max():.0e}"
pcd = gtsam.PreintegrationCombinedParams.MakeSharedU(G)          # the default initial-bias covariance (identity)
pcd.setGyroscopeCovariance(SG ** 2 * I3); pcd.setAccelerometerCovariance(SA ** 2 * I3)
pcd.setIntegrationCovariance(np.zeros((3, 3))); pcd.setBiasOmegaCovariance(SBG ** 2 * I3); pcd.setBiasAccCovariance(SBA ** 2 * I3)
d = IV[0.5]
pdef = run_gtsam(d["w"][0], d["a"][0], d["bg"][0], d["ba"][0], DT, combined=True, params=pcd)
R["combined_default_pos_ratio"] = f"{np.sqrt(np.trace(pdef.preintMeasCov()[3:6, 3:6]) / np.trace(P[0.5].cov[0][6:9, 6:9])):.0f}"
p15 = preint.preintegrate(d["w"], d["a"], DT, d["bg"], d["ba"], noise=(SG, SA), walk=(SBG, SBA))
R["walk_pos_pct"] = f"{100 * np.median(np.sqrt(np.trace(p15.cov[:, 6:9, 6:9], axis1=1, axis2=2) / np.trace(P[0.5].cov[:, 6:9, 6:9], axis1=1, axis2=2)) - 1):.1f}"

# ---------------- J1: bias Jacobians ----------------
j1 = 0.0
sp = (lambda X, dd: X + dd)
for T in TS:
    d, p = IV[T], P[T]
    for i in range(len(d["t0"])):
        w, a, bg, ba = d["w"][i], d["a"][i], d["bg"][i], d["ba"][i]
        rot = lambda Y, Y0: lie.log_so3(Y0.T @ Y)
        eu = lambda Y, Y0: Y - Y0
        pairs = [(lie.numdiff(lambda b: preint.preintegrate(w, a, DT, b, ba).dR, bg, sp, rot, 3), p.dR_dbg[i]),
                 (lie.numdiff(lambda b: preint.preintegrate(w, a, DT, b, ba).dv, bg, sp, eu, 3), p.dv_dbg[i]),
                 (lie.numdiff(lambda b: preint.preintegrate(w, a, DT, b, ba).dp, bg, sp, eu, 3), p.dp_dbg[i]),
                 (lie.numdiff(lambda b: preint.preintegrate(w, a, DT, bg, b).dv, ba, sp, eu, 3), p.dv_dba[i]),
                 (lie.numdiff(lambda b: preint.preintegrate(w, a, DT, bg, b).dp, ba, sp, eu, 3), p.dp_dba[i])]
        j1 = max(j1, max(np.abs(nd - an).max() / max(1.0, np.abs(an).max()) for nd, an in pairs))
R.check("J1 bias Jacobians equal central differences", j1 <= 1e-6, f"largest scaled difference {j1:.1e}, 5 Jacobians x {R.values['n_intervals']} intervals")
R["j1_max"] = f"{j1:.0e}"

# ---------------- N1, N2: Monte Carlo ----------------
rng = np.random.default_rng(19)
q95 = chi2.ppf(0.95, 9)
nees_all, n1_ok, n2_ok, n1_rows = {}, True, True, []
for T in TS:
    d = IV[T]
    i = int(np.argmin(np.abs(d["t0"] - (t_up + 10.0))))
    wt, at = d["w"][i] - d["bg"][i], d["a"][i] - d["ba"][i]
    p0 = preint.preintegrate(wt, at, DT, np.zeros(3), np.zeros(3), noise=(SG, SA))
    ptrap = preint.preintegrate(wt, at, DT, np.zeros(3), np.zeros(3), noise=(SG * np.sqrt(DT), SA * np.sqrt(DT)))
    wn = wt + rng.normal(0, imu.white_discrete(SG, DT), (N_MC,) + wt.shape)
    an = at + rng.normal(0, imu.white_discrete(SA, DT), (N_MC,) + at.shape)
    pn = preint.preintegrate(wn, an, DT, np.zeros(3), np.zeros(3))
    e = np.concatenate([log_batch(p0.dR.T @ pn.dR), pn.dv - p0.dv, pn.dp - p0.dp], -1)
    nees = np.einsum("ni,ij,nj->n", e, np.linalg.inv(p0.cov), e)
    trap = np.einsum("ni,ij,nj->n", e, np.linalg.inv(ptrap.cov), e)
    cov_frac = np.mean(nees <= q95)
    n1_ok &= abs(nees.mean() - 9) <= 3 * np.sqrt(18 / N_MC) and abs(cov_frac - 0.95) <= 3 * np.sqrt(0.0475 / N_MC)
    n2_ok &= trap.mean() > 100
    nees_all[T] = nees
    n1_rows.append((T, nees.mean(), cov_frac, trap.mean()))
    R[f"n1_mean_{int(T * 10)}"], R[f"n1_cov_{int(T * 10)}"] = f"{nees.mean():.2f}", f"{cov_frac:.3f}"
R.check("N1 Monte Carlo NEES of the propagated covariance", n1_ok,
        "; ".join(f"T {r[0]}: mean {r[1]:.2f}, inside 95 % {r[2]:.3f}" for r in n1_rows)
        + f" (bounds 9 +- {3 * np.sqrt(18 / N_MC):.2f}, 0.95 +- {3 * np.sqrt(0.0475 / N_MC):.3f})")
R.check("N2 the NEES test fails a covariance built with the unit trap", n2_ok,
        "mean NEES " + ", ".join(f"{r[3]:.0f}" for r in n1_rows))
R["n1_bound"], R["n1_cov_bound"] = f"{3 * np.sqrt(18 / N_MC):.2f}", f"{3 * np.sqrt(0.0475 / N_MC):.3f}"
R["n2_min"], R["n2_max"] = f"{min(r[3] for r in n1_rows):.0f}", f"{max(r[3] for r in n1_rows):.0f}"
R["n_mc"] = N_MC

# ---------------- C1: does the covariance depend on the bias? ----------------
c1 = []
for T in TS:
    d = IV[T]
    pz = preint.preintegrate(d["w"], d["a"], DT, np.zeros(3), np.zeros(3), noise=(SG, SA))
    c1 += [maxdev(pz.cov[i], P[T].cov[i]) for i in range(len(d["t0"]))]
c1 = np.array(c1)
R.check("C1 the covariance at zero bias and at the ground-truth bias differ by at most 2 %", c1.max() <= 0.02,
        f"max|lambda - 1| median {np.median(c1):.1e}, largest {c1.max():.1e}")
R["c1_med_pct"], R["c1_max_pct"] = f"{100 * np.median(c1):.2f}", f"{100 * c1.max():.2f}"

# ---------------- R1, R2: the residual against the ground truth ----------------
res = {}
for T in TS:
    d, p = IV[T], P[T]
    r = preint.residual(d["Ri"], d["vi"], d["pi"], d["Rj"], d["vj"], d["pj"], p, d["bg"], d["ba"])
    nees = np.einsum("ni,nij,nj->n", r, np.linalg.inv(p.cov), r)
    sig = [np.sqrt(np.trace(p.cov[:, s, s], axis1=1, axis2=2)) for s in (slice(0, 3), slice(3, 6), slice(6, 9))]
    res[T] = dict(phi=np.linalg.norm(r[:, :3], axis=1), v=np.linalg.norm(r[:, 3:6], axis=1), p=np.linalg.norm(r[:, 6:], axis=1),
                  sphi=sig[0], sv=sig[1], sp=sig[2], nees=nees)
m5 = {k: np.median(v) for k, v in res[0.5].items()}
pred_p, pred_v = G * np.sin(EPS) * 0.5 ** 2 / 2, G * np.sin(EPS) * 0.5
R.check("R1 ground-truth residual at 0.5 s matches chapter 01's attitude disagreement",
        pred_p / 3 <= m5["p"] <= 3 * pred_p and pred_v / 3 <= m5["v"] <= 3 * pred_v,
        f"median |r_p| {100 * m5['p']:.2f} cm (predicted {100 * pred_p:.2f}), median |r_v| {100 * m5['v']:.2f} cm/s (predicted {100 * pred_v:.2f})")
R.check("R2 the white-noise covariance does not explain the ground-truth residual", m5["nees"] > chi2.ppf(0.999, 9),
        f"median NEES at 0.5 s {m5['nees']:.0f} against {chi2.ppf(0.999, 9):.1f}")
for T in TS:
    m = {k: np.median(v) for k, v in res[T].items()}
    t = int(T * 10)
    R[f"r_p_mm_{t}"], R[f"r_v_mms_{t}"], R[f"r_phi_mrad_{t}"] = f"{1e3 * m['p']:.1f}", f"{1e3 * m['v']:.0f}", f"{1e3 * m['phi']:.2f}"
    R[f"s_p_mm_{t}"], R[f"s_v_mms_{t}"], R[f"s_phi_mrad_{t}"] = f"{1e3 * m['sp']:.2f}", f"{1e3 * m['sv']:.1f}", f"{1e3 * m['sphi']:.3f}"
    R[f"r_nees_{t}"] = f"{m['nees']:.0f}"

# A covariance for that residual (post hoc values, no check: added 2026-12-22, ledger.md). Sizes come from the first half of the
# flight at T = 0.5 s; the scores are for the second half at every T, where a consistent covariance gives a mean NEES of 9.
rms = lambda x: float(np.sqrt((x ** 2).mean()))
nees9 = lambda r, S: np.einsum("ni,nij,nj->n", r, np.linalg.inv(S), r)
RR = {T: preint.residual(*[IV[T][k] for k in ("Ri", "vi", "pi", "Rj", "vj", "pj")], P[T], IV[T]["bg"], IV[T]["ba"]) for T in TS}
first = np.arange(len(RR[0.5])) < len(RR[0.5]) // 2
r0 = RR[0.5][first]
s_rate, s_acc = rms(r0[:, :3]) / 0.5, rms(r0[:, 3:6]) / 0.5              # per axis
s_ref = rms(r0[:, 6:] - r0[:, 3:6] * 0.25) / 0.5                        # what a constant force error leaves out of r_p
c5 = nees9(r0, P[0.5].cov[first]).mean() / 9
R["pc_rate_mrads"], R["pc_acc"], R["pc_ref_mms"] = f"{1e3 * s_rate:.1f}", f"{s_acc:.3f}", f"{1e3 * s_ref:.1f}"
R["pc_c5"], R["pc_n"] = f"{c5:.0f}", int((~first).sum())
for T in TS:
    r, S0, t = RR[T][~first], P[T].cov[~first], int(T * 10)
    S2 = preint.persistent_cov(P[T], s_rate, s_acc)[~first]
    S3 = S2.copy()
    S3[:, 6:, 6:] += (s_ref * T) ** 2 * I3
    blk = [np.einsum("ni,nij,nj->n", r[:, s], np.linalg.inv(S2[:, s, s]), r[:, s]).mean() for s in (slice(0, 3), slice(3, 6), slice(6, 9))]
    R[f"pc_c_{t}"] = f"{nees9(r, S0).mean() / 9:.0f}"
    R[f"pc_one_{t}"], R[f"pc_two_{t}"], R[f"pc_three_{t}"] = (f"{nees9(r, S).mean():.{d}f}" for S, d in ((c5 * S0, 1), (S2, 0), (S3, 1)))
    R[f"pc_blk_{t}"] = f"{max(blk):.1f}"
    R[f"pc_acc_{t}"] = f"{rms(RR[T][:, 3:6]) / T:.3f}"
    print(f"      T {T}: held-out mean NEES white {nees9(r, S0).mean():.0f}, scaled {nees9(r, c5 * S0).mean():.1f}, "
          f"two inputs {nees9(r, S2).mean():.0f} (blocks {np.round(blk, 1)}), three {nees9(r, S3).mean():.1f}")
q0 = RR[0.5][:, 3:6] - RR[0.5][:, 3:6].mean(0)
R["pc_ac1"] = f"{(q0[1:] * q0[:-1]).sum() / (q0 ** 2).sum():.1f}"           # starts are 1 s apart

R["r1_pred_p_cm"], R["r1_pred_v_cms"] = f"{100 * pred_p:.2f}", f"{100 * pred_v:.2f}"

# ---------------- F1-F5: the failure ----------------
fail, ojs = {}, {"s": S_GRID.round(6).tolist(), "T": TS, "bg_norm": float(np.linalg.norm(IV[0.5]["bg"][0])), "curves": {}}
f1_ok = f2_ok = f5_ok = True
f4 = 0.0
sel = (S_GRID >= 0.003 - 1e-12) & (S_GRID <= 0.03 + 1e-12)
for T in TS:
    d, p = IV[T], P[T]
    u = d["bg"] / np.linalg.norm(d["bg"], axis=-1, keepdims=True)
    bg_new = d["bg"][:, None, :] + S_GRID[None, :, None] * u[:, None, :]          # (intervals, s, 3)
    pnew = preint.preintegrate(d["w"][:, None], d["a"][:, None], DT, bg_new, d["ba"][:, None])
    pexp = pick(p, (slice(None), None))
    cR, cv, cp = preint.correct(pexp, bg_new, d["ba"][:, None])
    e_phi = np.linalg.norm(log_batch(np.swapaxes(pnew.dR, -1, -2) @ cR), axis=-1)
    e_v, e_p = np.linalg.norm(cv - pnew.dv, axis=-1), np.linalg.norm(cp - pnew.dp, axis=-1)
    sig = [np.sqrt(np.trace(p.cov[:, s, s], axis1=1, axis2=2))[:, None] for s in (slice(0, 3), slice(3, 6), slice(6, 9))]
    med = {k: np.median(x / s_, axis=0) for k, x, s_ in [("phi", e_phi, sig[0]), ("v", e_v, sig[1]), ("p", e_p, sig[2])]}
    slope = np.polyfit(np.log(S_GRID[sel]), np.log(np.median(e_v, axis=0)[sel]), 1)[0]
    f1_ok &= 1.9 <= slope <= 2.1
    a_perp = np.linalg.norm(np.cross(d["a"] - d["ba"][:, None], u[:, None]), axis=-1).mean(1)
    k01 = int(np.argmin(np.abs(S_GRID - 0.01)))
    ratio = np.median(e_v[:, k01] / (a_perp * 0.01 ** 2 * T ** 3 / 6))
    f2_ok &= 0.5 <= ratio <= 2
    cross = {k: crossing(v) for k, v in med.items()}
    f5_ok &= cross["v"] < cross["phi"] and cross["v"] < cross["p"]
    # accelerometer only
    ua = d["ba"] / np.linalg.norm(d["ba"], axis=-1, keepdims=True)
    ba_new = d["ba"][:, None, :] + S_GRID[None, :, None] * ua[:, None, :]
    pa = preint.preintegrate(d["w"][:, None], d["a"][:, None], DT, d["bg"][:, None], ba_new)
    _, av, ap = preint.correct(pexp, d["bg"][:, None], ba_new)
    f4 = max(f4, np.abs(av - pa.dv).max(), np.abs(ap - pa.dp).max())
    pred_cross = np.median(np.sqrt(6 * sig[1][:, 0] / (a_perp * T ** 3)))
    at_bias = float(np.interp(np.log(ojs["bg_norm"]), np.log(S_GRID), np.log(med["v"])))
    fail[T] = dict(med=med, slope=slope, ratio=ratio, cross=cross, pred=pred_cross, e_v=np.median(e_v, axis=0),
                   sv=np.median(sig[1]), at_bias=np.exp(at_bias))
    ojs["curves"][str(T)] = {k: v.round(8).tolist() for k, v in med.items()}
    t = int(T * 10)
    R[f"f_cross_v_{t}"], R[f"f_pred_{t}"] = f"{cross['v']:.3f}", f"{pred_cross:.3f}"
    R[f"f_cross_p_{t}"] = f"{cross['p']:.3f}" if np.isfinite(cross['p']) else "beyond 1"
    R[f"f_cross_phi_{t}"] = f"{cross['phi']:.3f}" if np.isfinite(cross['phi']) else "beyond 1"
    R[f"f_ratio_{t}"], R[f"f_slope_{t}"] = f"{ratio:.2f}", f"{slope:.2f}"
    R[f"f_at_bias_{t}"] = f"{np.exp(at_bias):.2f}"
R.check("F1 the correction error grows as the square of the gyro bias change", f1_ok,
        "slopes " + ", ".join(f"{fail[T]['slope']:.3f}" for T in TS))
R.check("F2 its size matches |a_perp| s^2 T^3 / 6", f2_ok, "measured / predicted at 0.01 rad/s " + ", ".join(f"{fail[T]['ratio']:.2f}" for T in TS))
R.check("F4 an accelerometer bias change is corrected exactly", f4 <= 1e-10, f"largest error {f4:.1e}")
R.check("F5 velocity is the first block to reach its noise level", f5_ok,
        "; ".join(f"T {T}: v {fail[T]['cross']['v']:.3f}, phi {fail[T]['cross']['phi']:.3f}, p {fail[T]['cross']['p']:.3f} rad/s" for T in TS))
R["f4_max"] = f"{f4:.0e}"
# GTSAM's own first-order correction (linear in its tangent theta), T = 0.5 s, for the figure (not a check)
pz = gtsam.PreintegrationParams.MakeSharedU(0.0)
pz.setGyroscopeCovariance(I3); pz.setAccelerometerCovariance(I3); pz.setIntegrationCovariance(I3)
d = IV[0.5]
eg = np.zeros((len(d["t0"]), len(S_GRID)))
for i in range(len(d["t0"])):
    pg = run_gtsam(d["w"][i], d["a"][i], d["bg"][i], d["ba"][i], DT, params=pz)   # turn built at b_bar
    u = d["bg"][i] / np.linalg.norm(d["bg"][i])
    pnew = preint.preintegrate(d["w"][i], d["a"][i], DT, d["bg"][i] + S_GRID[:, None] * u, d["ba"][i])
    for k, s in enumerate(S_GRID):
        st = pg.predict(gtsam.NavState(), gtsam.imuBias.ConstantBias(d["ba"][i], d["bg"][i] + s * u))
        eg[i, k] = np.linalg.norm(st.velocity() - pnew.dv[k])
gt_med = np.median(eg / np.sqrt(np.trace(P[0.5].cov[:, 3:6, 3:6], axis1=1, axis2=2))[:, None], axis=0)
R["f_gtsam_cross_5"] = f"{crossing(gt_med):.3f}"
R.data("bias", ojs)

# ---------------- cost: operations per keyframe pair per iteration ----------------
# Floating-point operations counted by hand from the code (multiply and add each 1; sin and cos not counted):
# Exp or J_r (Rodrigues: K^2 45, two scaled sums 36) 81; 3x3 product 45; 3x3 times vector 15; vector update 6.
EXP, MM, MV, VU = 81, 45, 15, 6
step_mean = 2 * EXP + 2 * MM + 2 * MV + 4 * VU                  # Exp(w h-), Exp(w H), two dR products, Rc a twice, dv, dp
step_jac = 2 * EXP + 2 * MM + 3 * MM + 5 * 18 + 9              # two J_r, Rc a^ and Em^T dR_dbg, three products with the
#                                                                Jacobians, the 5 updates, dRc_dbg
step_cov = 2 * 2 * 9 ** 3 + (9 * 6 * 6 * 2 + 9 * 9 * 6 * 2)     # A S A^T, B Q B^T, dense
corr = 5 * MV + EXP + MM + 6 * 3                                # J dbg (5 products), Exp, dR Exp, the sums
R["op_mean"], R["op_jac"], R["op_cov"], R["op_corr"] = step_mean, step_jac, step_cov, corr
for T in (0.1, 0.5):
    n = int(round(T / DT))
    R[f"op_re_mean_{int(T * 10)}"] = f"{(n + 1) * step_mean:,}"                       # one step per sample, n + 1
    R[f"op_re_all_{int(T * 10)}"] = f"{(n + 1) * (step_mean + step_jac + step_cov):,}"
    R[f"op_ratio_mean_{int(T * 10)}"] = f"{(n + 1) * step_mean / corr:.0f}"
    R[f"op_ratio_all_{int(T * 10)}"] = f"{(n + 1) * (step_mean + step_jac + step_cov) / corr:,.0f}"
d, i = IV[0.5], 0
t_a = time.perf_counter()
for _ in range(20):
    preint.preintegrate(d["w"][i], d["a"][i], DT, d["bg"][i], d["ba"][i], noise=(SG, SA))
t_re = (time.perf_counter() - t_a) / 20
p_one = preint.preintegrate(d["w"][i], d["a"][i], DT, d["bg"][i], d["ba"][i], noise=(SG, SA))
t_a = time.perf_counter()
for _ in range(2000):
    preint.correct(p_one, d["bg"][i] + 0.01, d["ba"][i])
t_co = (time.perf_counter() - t_a) / 2000
R["t_re_ms"], R["t_corr_us"], R["t_ratio"] = f"{1e3 * t_re:.1f}", f"{1e6 * t_co:.0f}", f"{t_re / t_co:.0f}"

# ---------------- the reader's comparison: first T = 0.5 s interval ----------------
p0 = pick(P[0.5], 0)
for name, x in [("phi", lie.log_so3(p0.dR)), ("dv", p0.dv), ("dp", p0.dp)]:
    for ax, val in zip("xyz", x):
        R[f"ex_{name}_{ax}"] = f"{val:.6f}"
cR, cv, cp = preint.correct(p0, np.zeros(3), p0.ba)               # the bias estimate moves from the truth to zero
pz0 = preint.preintegrate(IV[0.5]["w"][0], IV[0.5]["a"][0], DT, np.zeros(3), p0.ba)
R["ex_corr_err_v_mms"] = f"{1e3 * np.linalg.norm(cv - pz0.dv):.3f}"
R["ex_corr_err_p_mm"] = f"{1e3 * np.linalg.norm(cp - pz0.dp):.3f}"
R["ex_t0"] = f"{IV[0.5]['t0'][0] - ti[0]:.2f}"

# ---------------- figures ----------------
f, ax = plt.subplots(1, 2, figsize=(10, 3.6))
tt = np.linspace(0.08, 0.55, 40)
for j, (key, skey, unit, scale, pred) in enumerate([("v", "sv", "mm/s", 1e3, G * np.sin(EPS) * tt),
                                                    ("p", "sp", "mm", 1e3, G * np.sin(EPS) * tt ** 2 / 2)]):
    a_ = ax[j]
    med = [np.median(res[T][key]) * scale for T in TS]
    q = [np.percentile(res[T][key], [25, 75]) * scale for T in TS]
    a_.errorbar(TS, med, yerr=np.abs(np.array(q).T - med), fmt="o", color=C[0], ms=5, capsize=3,
                label="ground truth (median, quartiles)")
    a_.plot(tt, pred * scale, color=REF, lw=1.2, label=f"tilt of {np.degrees(EPS):.2f}°")
    a_.plot(TS, [np.median(res[T][skey]) * scale for T in TS], color=C[1], ls="--", marker="s", ms=4,
            label="white-noise σ")
    a_.set_yscale("log")
    a_.set_xlabel("keyframe interval T (s)")
    a_.set_ylabel(f"|residual| ({unit})")
    a_.set_title("velocity" if key == "v" else "position")
f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False)
f.subplots_adjust(bottom=0.25)
R.fig(f, "residual")

f, ax = plt.subplots(figsize=(6.5, 3.4))
xx = np.linspace(0, 35, 300)
ax.hist(nees_all[0.5], bins=60, range=(0, 35), density=True, color=C[0], alpha=0.55)
ax.plot(xx, chi2.pdf(xx, 9), color=REF, lw=1.4)
ax.axvline(q95, color=REF, ls=":", lw=1)
ax.text(q95 + 0.5, 0.09, "χ²₉ 95 %", fontsize=8)
ax.text(10.5, 0.106, "χ²₉ density", fontsize=8)
ax.text(20, 0.105, f"{N_MC} noise draws, T = 0.5 s", color=C[0], fontsize=8)
ax.set_xlabel("NEES of the preintegrated noise")
ax.set_ylabel("density")
R.fig(f, "nees")

f, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
for T, ls in zip(TS, ["-", "--", "-.", ":", "-"]):
    ax.loglog(S_GRID, fail[T]["med"]["v"], color=C[0] if T != 0.5 else REF, ls=ls, lw=1.3, label=f"T = {T} s")
ax.loglog(S_GRID, gt_med, color=C[1], ls="--", lw=1.1, label="GTSAM's correction,\nT = 0.5 s")
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
ax.axhline(1, color=REF, lw=0.8)
ax.text(1.3e-3, 1.25, "noise level", fontsize=8)
ax.axvline(ojs["bg_norm"], color="#666666", ls=":", lw=1)
ax.text(ojs["bg_norm"] * 1.06, 3e-7, "EuRoC gyro bias", fontsize=8, color="#666666")
ax.set_xlim(1e-3, 1)
ax.set_ylim(1e-7, 1e3)
ax.set_xlabel(r"gyroscope bias change $|\delta b_g|$ (rad/s)")
ax.set_ylabel(r"velocity correction error / $\sigma_v$")
R.fig(f, "failure")

f, ax = plt.subplots(figsize=(6.5, 3.6))
for key, ls, lab in [("phi", ":", "rotation"), ("v", "-", "velocity"), ("p", "--", "position")]:
    ax.loglog(S_GRID, fail[0.5]["med"][key], color=C[0], ls=ls, lw=1.4)
    ax.text(S_GRID[-1] * 1.08, fail[0.5]["med"][key][-1], lab, fontsize=8, va="center")
ax.axhline(1, color=REF, lw=0.8)
ax.axvline(ojs["bg_norm"], color="#666666", ls=":", lw=1)
ax.set_xlim(1e-3, 2.5)
ax.set_xlabel(r"gyroscope bias change $|\delta b_g|$ (rad/s)")
ax.set_ylabel(r"correction error / $\sigma$, T = 0.5 s")
R.fig(f, "failure-static")
R.write()
