# Run: set -a; source .env.local; set +a; python chapters/19-preintegration/g2_like.py [--smoke]
"""Like-for-like comparison of GTSAM and slamkit.preint under one stated convention, and which convention the truth
supports (owner's direction of 2026-12-21 on G2/G3). Written before the first run, 2026-12-21.

Convention C (the course's, stated): n + 1 samples at t_0 ... t_n = t_0 + T, spacing dt = 5 ms; sample k is the rate and
specific force at its stamp, held over the cell centred on it ([t_k - dt/2, t_k + dt/2] clipped to [t_0, t_n], so the
end cells are dt/2); the specific force is rotated to the stamp; each sample carries one white-noise draw of
variance sigma^2 / dt (sigma: sensor.yaml density), the same draw over its whole cell. Gravity: none inside the
preintegrated quantities (GTSAM MakeSharedU(g), its gravity enters only the factor). Frames: Delta R, Delta v, Delta p in
the body frame at t_0, course order (phi, v, p[, b_g, b_a]); GTSAM's (theta, p, v[, b_a, b_g]) mapped by GTSAM_PERM and
J_r(theta). Initial state: identity, zero velocity and position, zero covariance. Bias: fixed, given.
GTSAM fed C ("like"): one integrateMeasurement per cell: (a_0, w_0, dt/2); (Exp((w_k - b_g) dt/2)(a_k - b_a) + b_a, w_k, dt)
for 0 < k < n; (Exp((w_n - b_g) dt/2)(a_n - b_a) + b_a, w_n, dt/2). GTSAM's step noise is density^2 / h held over h, so on the
two end steps its gyro and accelerometer covariances are set to sigma^2 / 2 (variance sigma^2 / dt held over dt/2 =
(sigma^2 / 2) h with h = dt/2); interior steps keep sigma^2. Bias random walks unchanged (sigma_b^2 h per step in both).
GTSAM fed as in validate.py since 2026-12-20 ("half"): two independent half steps per interval (gtsam_steps), i.e.
each sample presented as two measurements, each of variance sigma^2 / (dt/2): GTSAM's continuous-time convention.

Criteria (each must hold, else work stops):
  A  hand values, a = 0 and w = b_g, T = 0.1 s: Sigma_phiphi = sg^2 (T - dt/2) I and Sigma_vv = sa^2 (T - dt/2) I for the
     course and for GTSAM-like; sg^2 T I and sa^2 T I for GTSAM-half; combined: Sigma_bgbg = sbg^2 T I in all three.
     Each within 1e-10 relative (formulas computed in code).
  B  (diagnostic on already-seen smoke data, V2_01 first 10 s: the starts g2_cause.py used) GTSAM-like against the
     course: max |lambda - 1| <= 10 max|w| dt (G2's bound unchanged) on every interval, 9 x 9 and 15 x 15.
  C  truth: an analytic continuous-time trajectory, constant body rate w = (0.3, -0.6, 0.8) rad/s and constant body
     specific force a = (0.4, -0.3, 9.81) m/s^2; truth Delta R = Exp(w T), Delta v = int_0^T Exp(w s) a ds, Delta p =
     int_0^T (T - s) Exp(w s) a ds by scipy quad_vec and scipy Rotation (no slamkit). The sensor: continuous white noise
     of density sigma simulated on M = 10 sub-steps per dt, each sample the average of it over its own sampling period
     [t_k - dt/2, t_k + dt/2] (integrate-and-dump), plus the exact rate and force. Estimator: slamkit.preint.preintegrate.
     Error e = (Log(dR_true^T dR), dv - dv_true, dp - dp_true), N = 20000 draws.
     C0 the noise-free estimate's error alone has e0^T Sigma_course^-1 e0 < 0.05 (the discretisation cannot move the
        mean NEES by a detectable amount; its standard error is sqrt(18 / N) = 0.03)
     C1 answerability: the GTSAM-half covariance predicts mean NEES tr(Sigma_half^-1 Sigma_course) that differs from 9
        by more than 6 sqrt(18 / N) at T = 0.1 s (the two conventions are separable)
     C2 mean NEES with Sigma_course and with Sigma_like within 9 +- 3 sqrt(18/N) (T = 0.1 s, and 0.5 s in the full run)
     C3 mean NEES with Sigma_half outside 9 +- 3 sqrt(18/N) at T = 0.1 s
  Verdict rule: a convention is supported if its mean NEES is inside 9 +- 3 sqrt(18/N) at every T.
Added 2026-12-21 before its first run, after reading the above (not its results): a factor graph chains intervals
that share their end samples, so a single interval is not the whole truth.
  C4 chain: K = 10 consecutive intervals of T_c = 0.02 s (n_c = 4) on the analytic trajectory, each preintegrated
     separately, sharing end samples; chain rotation error e = Log(Exp(W K T_c)^T prod_k dR_k), N_c = 200000 draws of
     the same sensor model. Truth model S_one: the course's rotation covariance of one interval over K T_c on the same
     samples (each sample used once, weight dt inside, dt/2 at the two outer ends). Chain models, the factors taken as
     independent: S_chain(X) = sum_m Exp(W T_c m)^T S_X Exp(W T_c m), m = 0 .. K-1, X = course, GTSAM-half (rotation
     blocks of one T_c interval). Hand values at zero rate: sg^2 (K T_c - dt/2), sg^2 K (T_c - dt/2), sg^2 K T_c; the
     predicted mean NEES of X is tr(S_chain(X)^-1 S_one) (3.39 course, 2.96 GTSAM-half at zero rate).
     C4a answerability: the course-chain prediction differs from 3 by more than 6 sqrt(6 / N_c)
     C4b for S_one, course-chain and GTSAM-half-chain, the measured mean NEES is within 3 sqrt(6 / N_c) of its prediction
  Verdict for chains: the convention whose predicted chain NEES is nearer 3 at K = 10, and how its error grows with K
  (hand values: the course's chain variance is short by sg^2 (K - 1) dt / 2, GTSAM-half's long by sg^2 dt / 2).
Smoke (--smoke): T = 0.1 s only and the first smoke interval only for B; N unchanged (C4: N_c / 10).
"""
import sys
import numpy as np
import gtsam
from scipy.integrate import quad_vec
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation

from slamkit import preint, imu, datasets, lie

SMOKE = "--smoke" in sys.argv
DT, G = 0.005, imu.GRAVITY
SG, SA, SBG, SBA = 1.6968e-4, 2.0e-3, 1.9393e-5, 3.0e-3
I3, Z3 = np.eye(3), np.zeros(3)
N, M = 20000, 10
SE = np.sqrt(18 / N)
fails = []


def ok(name, cond, msg):
    print(f"{'PASS' if cond else 'FAIL'} {name}: {msg}")
    if not cond:
        fails.append(name)


def params(combined):
    p = (gtsam.PreintegrationCombinedParams if combined else gtsam.PreintegrationParams).MakeSharedU(G)
    p.setGyroscopeCovariance(SG ** 2 * I3); p.setAccelerometerCovariance(SA ** 2 * I3)
    p.setIntegrationCovariance(np.zeros((3, 3)))
    if combined:
        p.setBiasOmegaCovariance(SBG ** 2 * I3); p.setBiasAccCovariance(SBA ** 2 * I3); p.setBiasAccOmegaInit(np.zeros((6, 6)))
    return p


def turn(w, a, bg, ba, h):
    return imu.so3_exp((w - bg) * h) @ (a - ba) + ba


def gtsam_cov(w, a, bg, ba, like, combined=False):
    p = params(combined)
    pim = (gtsam.PreintegratedCombinedMeasurements if combined else gtsam.PreintegratedImuMeasurements)(
        p, gtsam.imuBias.ConstantBias(ba, bg))
    n = len(w) - 1
    if like:                                   # one step per cell; end steps carry sigma^2/dt over dt/2 (GTSAM reads p live)
        for k in range(n + 1):
            end = k in (0, n)
            p.setGyroscopeCovariance(SG ** 2 * I3 / (2 if end else 1)); p.setAccelerometerCovariance(SA ** 2 * I3 / (2 if end else 1))
            pim.integrateMeasurement(a[0] if k == 0 else turn(w[k], a[k], bg, ba, DT / 2), w[k], DT / 2 if end else DT)
    else:                                      # validate.py's gtsam_steps
        for k in range(n):
            pim.integrateMeasurement(a[k], w[k], DT / 2)
            pim.integrateMeasurement(turn(w[k + 1], a[k + 1], bg, ba, DT / 2), w[k + 1], DT / 2)
    S = (preint.GTSAM_PERM15 if combined else preint.GTSAM_PERM9).T @ pim.preintMeasCov() @ (preint.GTSAM_PERM15 if combined else preint.GTSAM_PERM9)
    L = np.eye(len(S)); L[:3, :3] = lie.jr_so3(gtsam.Rot3.Logmap(pim.deltaRij()))
    return L @ S @ L.T


md = lambda A, B: np.abs(eigh(B, A, eigvals_only=True) - 1).max()

# ---- A: hand values ----
T = 0.1; n = int(round(T / DT))
w0, a0 = np.zeros((n + 1, 3)), np.zeros((n + 1, 3))
c9 = preint.preintegrate(w0, a0, DT, Z3, Z3, noise=(SG, SA)).cov
c15 = preint.preintegrate(w0, a0, DT, Z3, Z3, noise=(SG, SA), walk=(SBG, SBA)).cov
rel = lambda X, v: np.abs(X - v * I3).max() / v
hc, hh = (T - DT / 2), T
errs = [rel(c9[:3, :3], SG ** 2 * hc), rel(c9[3:6, 3:6], SA ** 2 * hc), rel(c15[9:12, 9:12], SBG ** 2 * T)]
for like, h in ((True, hc), (False, hh)):
    g9, g15 = gtsam_cov(w0, a0, Z3, Z3, like), gtsam_cov(w0, a0, Z3, Z3, like, True)
    errs += [rel(g9[:3, :3], SG ** 2 * h), rel(g9[3:6, 3:6], SA ** 2 * h), rel(g15[9:12, 9:12], SBG ** 2 * T)]
ok("A", max(errs) <= 1e-10, f"largest relative error to the hand values {max(errs):.1e} (course/like sg^2(T - dt/2), half sg^2 T)")

# ---- B: like-for-like on the smoke intervals ----
ti, gyro, acc = datasets.euroc_imu("V2_01_easy"); tg, Tg, raw = datasets.euroc_groundtruth("V2_01_easy")
mv = np.nonzero(np.linalg.norm(raw[:, 8:11], axis=1) > 0.1)[0]
worst = {9: 0.0, 15: 0.0}; worst_half = 0.0
for T in ([0.1] if SMOKE else [0.1, 0.2, 0.3, 0.4, 0.5]):
    n = int(round(T / DT))
    for t0 in np.arange(tg[mv[0]] + 1, tg[mv[0]] + (2 if SMOKE else 11), 1.0):
        k0 = int(np.searchsorted(ti, t0)); j0 = int(np.argmin(np.abs(tg - ti[k0])))
        w, a, bg, ba = gyro[k0:k0 + n + 1], acc[k0:k0 + n + 1], raw[j0, 11:14], raw[j0, 14:17]
        bnd = 10 * np.linalg.norm(w - bg, axis=1).max() * DT
        worst[9] = max(worst[9], md(preint.preintegrate(w, a, DT, bg, ba, noise=(SG, SA)).cov, gtsam_cov(w, a, bg, ba, True)) / bnd)
        worst[15] = max(worst[15], md(preint.preintegrate(w, a, DT, bg, ba, noise=(SG, SA), walk=(SBG, SBA)).cov,
                                      gtsam_cov(w, a, bg, ba, True, True)) / bnd)
        worst_half = max(worst_half, md(preint.preintegrate(w, a, DT, bg, ba, noise=(SG, SA)).cov, gtsam_cov(w, a, bg, ba, False)) / bnd)
ok("B", max(worst.values()) <= 1, f"largest gap / bound, GTSAM-like 9x9 {worst[9]:.2f}, 15x15 {worst[15]:.2f} (GTSAM-half 9x9 {worst_half:.2f})")

# ---- C: analytic trajectory and Monte Carlo ----
W, A = np.array([0.3, -0.6, 0.8]), np.array([0.4, -0.3, 9.81])
Rs = lambda s: Rotation.from_rotvec(W * s).as_matrix()
rng = np.random.default_rng(2026)
for T in ([0.1] if SMOKE else [0.1, 0.5]):
    n = int(round(T / DT))
    dR_t = Rs(T)
    dv_t = quad_vec(lambda s: Rs(s) @ A, 0, T, epsabs=1e-15, epsrel=1e-13)[0]
    dp_t = quad_vec(lambda s: (T - s) * (Rs(s) @ A), 0, T, epsabs=1e-15, epsrel=1e-13)[0]
    w, a = np.tile(W, (n + 1, 1)), np.tile(A, (n + 1, 1))
    p0 = preint.preintegrate(w, a, DT, Z3, Z3, noise=(SG, SA))
    Sc, Sl, Sh = p0.cov, gtsam_cov(w, a, Z3, Z3, True), gtsam_cov(w, a, Z3, Z3, False)

    def err(p):
        r = Rotation.from_matrix(np.swapaxes(dR_t, -1, -2) @ p.dR).as_rotvec()
        return np.concatenate([r, p.dv - dv_t, p.dp - dp_t], -1)

    e0 = err(p0)
    ok(f"C0 T={T}", e0 @ np.linalg.solve(Sc, e0) < 0.05, f"noise-free estimate's NEES against the analytic truth {e0 @ np.linalg.solve(Sc, e0):.2e}")
    pred_half = np.trace(np.linalg.solve(Sh, Sc))
    if T == 0.1:
        ok("C1", abs(pred_half - 9) > 6 * SE, f"GTSAM-half predicts mean NEES {pred_half:.3f}, 6 se = {6 * SE:.3f}")
    nees = {"course": [], "like": [], "half": []}
    for _ in range(N // 2000):
        def noise(sig):  # continuous white noise on M sub-steps, averaged over each sample's period
            return rng.normal(0, sig * np.sqrt(DT / M), (2000, n + 1, M, 3)).sum(2) / DT
        e = err(preint.preintegrate(w + noise(SG), a + noise(SA), DT, Z3, Z3))
        for k, S in (("course", Sc), ("like", Sl), ("half", Sh)):
            nees[k].append(np.einsum("ni,ij,nj->n", e, np.linalg.inv(S), e))
    m = {k: np.concatenate(v).mean() for k, v in nees.items()}
    ok(f"C2 T={T}", all(abs(m[k] - 9) <= 3 * SE for k in ("course", "like")),
       f"mean NEES course {m['course']:.3f}, GTSAM-like {m['like']:.3f} (9 +- {3 * SE:.3f})")
    print(f"     GTSAM-half mean NEES {m['half']:.3f} (predicted {pred_half:.3f})")
    if T == 0.1:
        ok("C3", abs(m["half"] - 9) > 3 * SE, f"GTSAM-half mean NEES {m['half']:.3f} outside 9 +- {3 * SE:.3f}")

# ---- C4: a chain of intervals sharing end samples ----
K, Tc = 10, 0.02
nc, Nc = int(round(Tc / DT)), (20000 if SMOKE else 200000)
SEc = np.sqrt(6 / Nc)
wc, ac = np.tile(W, (K * nc + 1, 1)), np.tile(A, (K * nc + 1, 1))
S_one = preint.preintegrate(wc, ac, DT, Z3, Z3, noise=(SG, SA)).cov[:3, :3]
s1 = {"course": preint.preintegrate(wc[:nc + 1], ac[:nc + 1], DT, Z3, Z3, noise=(SG, SA)).cov[:3, :3],
      "half": gtsam_cov(wc[:nc + 1], ac[:nc + 1], Z3, Z3, False)[:3, :3]}
Ms = [Rs(Tc * m).T for m in range(K)]
Smod = {"one": S_one, **{k: sum(Mm @ S @ Mm.T for Mm in Ms) for k, S in s1.items()}}
pred = {k: np.trace(np.linalg.solve(S, S_one)) for k, S in Smod.items()}
ok("C4a", abs(pred["course"] - 3) > 6 * SEc, f"predicted chain mean NEES course {pred['course']:.3f}, GTSAM-half {pred['half']:.3f}, one {pred['one']:.3f}; 6 se = {6 * SEc:.3f}")
RT = Rs(K * Tc).T
nees = {k: [] for k in Smod}
for _ in range(Nc // 2000):
    def noise(sig):
        return rng.normal(0, sig * np.sqrt(DT / M), (2000, K * nc + 1, M, 3)).sum(2) / DT
    wn, an = wc + noise(SG), ac + noise(SA)
    dR = np.broadcast_to(I3, (2000, 3, 3)).copy()
    for k in range(K):
        sl = slice(k * nc, (k + 1) * nc + 1)
        dR = dR @ preint.preintegrate(wn[:, sl], an[:, sl], DT, Z3, Z3).dR
    e = Rotation.from_matrix(RT @ dR).as_rotvec()
    for k, S in Smod.items():
        nees[k].append(np.einsum("ni,ij,nj->n", e, np.linalg.inv(S), e))
mc = {k: np.concatenate(v).mean() for k, v in nees.items()}
ok("C4b", all(abs(mc[k] - pred[k]) <= 3 * SEc for k in Smod),
   ", ".join(f"{k} measured {mc[k]:.3f} predicted {pred[k]:.3f}" for k in Smod) + f" (3 se = {3 * SEc:.3f})")
print(f"     zero-rate hand predictions: course {3 * (K * Tc - DT / 2) / (K * (Tc - DT / 2)):.3f}, GTSAM-half {3 * (K * Tc - DT / 2) / (K * Tc):.3f}")
print("ALL PASS" if not fails else f"FAILED: {fails}")
