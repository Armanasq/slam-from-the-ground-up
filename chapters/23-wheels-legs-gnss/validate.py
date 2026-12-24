"""Chapter 23 lab: wheel slip, gauge freedom, and GNSS fixes fused with odometry in a pose graph on KITTI 00.

Every noise is synthetic, so every error has a prediction. Odometry is the ground-truth relative motion composed with
Exp(xi): translation noise sig_t = 2 cm per axis per frame and, in scenario H, heading noise sig_r = 1 mrad per frame
about the vertical (chapter 00's sizes; scenario T has none). GNSS fixes: p + N(0, 1 m^2 I3) at every 10th frame
(1.04 s at 9.65 Hz). Outage: no fixes for frames 800 to 1299; the last fix before it is at 790, the first after it at
1300. Solver: GTSAM 4.2, BetweenFactorPose3 + GPSFactor, Levenberg-Marquardt, no prior when fixes are present.

Answerability, worked out 2026-12-17 before any check below was written (slamkit.fusion closed forms; a timing run
of one graph printed one marginal variance, from which no threshold was set):
  predicted 3D RMS: dead reckoning at the last frame 2.33 m (T) and 16.1 m (H); fused, steady state 0.31 m (T) and
  0.36 m (H); real-time error at the end of the outage 0.89 m (T) and 3.0 m (H). With 200 runs the Monte Carlo RMS
  at one frame has a relative standard deviation of 1/sqrt(2 x 200 x dof), 3 to 5 %; over the steady-state frames
  (2241 frames, correlation length ~160 frames) well under 1 %. Every predicted difference is many times that.
  The smoother's averaging length is sqrt(R / q) = 158 frames, so steady-state frames stay 500 frames (3.2 lengths,
  edge effect < 4 % of the variance) from the ends and from the outage.

Criteria, written before the first run (2026-12-17). RMS means over runs (and frames, where stated) of the 3D error.
  K1 KITTI 00 has 4541 poses and 4541 timestamps (KITTI devkit readme)
  H0 harness: the odometry-only graph with a prior on pose 0 returns the chained odometry, to 1e-6 m
  W1 differential drive on the horizontal KITTI 00 path, b = 1.6 m: the right wheel reading 0.5 % long changes the
     final heading by eps sum(s_R) / b (hand calculation, eq-slip-unequal), to 1e-9 relative
  W2 both wheels slipping 0.5 % change the final heading by -eps (theta_end - theta_0) (eq-slip-equal), to 1e-9 rel.
  G1 gauge: on the 100-frame window with the largest heading change, the nullity of the whitened Jacobian
     (numpy.linalg.matrix_rank's default tolerance) is 6 with odometry only, 3 with one fix, 1 with two, 0 with three
     (frames 0, 50, 99 of the window) and 0 with a prior on the first pose instead of fixes (hand count of the
     transformations that leave every factor unchanged)
  D1 (T) dead reckoning: RMS at the last frame within 10 % of sqrt(3 k) sig_t (chapter 00's hand calculation)
  D2 (H) dead reckoning: RMS at the last frame within 15 % of sqrt(drift_variance), eq-drift-chord
  F1 (T) fused, steady-state frames: RMS within 10 % of sqrt(3 x rw_fix mean), eq-rw-smooth
  F2 (H) fused, steady-state frames: RMS within 15 % of sqrt(a1 + lateral smoother), eq-lat-smooth (continuous
     fixes, constant speed vbar and a straight road are assumed)
  M1 (T) GTSAM Marginals at a fix node mid-way through the steady region and 5 frames later: translation variance
     per axis (trace / 3) within 2 % of the discrete closed forms 1/(2/P- + 1/r) and (P+ + 5 q) / 2
  O1 (T) outage: real-time RMS at frame 1299 within 15 % of sqrt(3 (P+ + q t)); smoother RMS at the gap middle
     within 15 % of sqrt(3 x smoother_gap), eq-gap-smooth
  O2 (H) outage: real-time RMS at frame 1299 within 25 % of sqrt(outage_variance), eq-outage (Monte Carlo 3 sigma
     about 13 %, the continuous-fix and straight-road approximations of the start state up to about 10 %)
  T1 (H) the same stretch as an urban canyon with three satellites in the street's vertical plane (zenith and 30 deg
     elevation ahead and behind, 1 m pseudorange noise, an unknown clock): no fix exists, so loose coupling is the
     outage; the tightly coupled graph (clock-free pseudorange differences, eq-tight) has a lower real-time RMS at
     frame 1299 than the loose one
Post hoc, written 2026-12-17 after M1 and O1 failed in the smoke run (ledger.md), not pre-registered:
  PM1 the first scenario-T graph with the orientation of pose 0 pinned (rotation sigma 1e-8 rad, position free):
      marginals at M1's two nodes and at the gap middle within M1's 2 % of the closed forms
  PM2 (written after PM1 failed in the smoke run) as PM1, with the relative rotation sigma 1e-7 rad instead of 1e-5
Replacement registered after the decision of 2026-12-20 (written that day before its first run; M1 retired by that
ruling and kept in results.json as measured):
  M1r (T) the graph built with the closed form's assumptions, the comparison rule 3 asks for: the orientation of pose 0
      pinned (1e-8 rad, position free) and the relative rotation sigma 1e-7 rad, so that the absolute orientation is
      known, as the closed form assumes. Held-out data: a noise draw with seed 777000 (the Monte Carlo uses 0 to 199,
      1000 to 1199 and 50000 to 50199, the gauge diagnostics 7) and new nodes, the fix nodes nearest a quarter and three quarters
      through the steady region and 5 frames after each (M1, PM1 and PM2 used the middle and the gap middle).
      Per node, translation variance per axis (trace / 3) against 1/(2/P- + 1/r) at a fix node and (P+ + 5 q)/2 at
      5 frames after one, within exp(-D / L): D the node's distance in frames from the nearest end of the sequence or
      of the outage, L = sqrt(R / q) the smoother's averaging length, the edge effect used in the answerability note
      above (4 % at 3.2 lengths); the 1e-7 rad rotation noise contributes about 1e-5 relative (PM2's measurement),
      far below it
Added 2026-12-23 after the review (ledger.md); criteria written before the first run of this block, with a pilot already seen:
  F3 one axis (sig_t, fixes of 1 m every 10 frames, 20001 frames, 600 chains, frames 5000 to 15000), fixes whose errors keep
     the 1 m sigma and are correlated over 300 frames (30 s). (a) control, white fixes: RMS within 10 % of eq-rw-smooth; (b)
     correlated fixes, smoother told they are white: RMS within 10 % of eq-coloured-smooth, while the variance it reports is
     less than a tenth of the true one; (c) the same fixes given the variance that matches their noise density at
     zero frequency, 2 tau / N times r: reported variance within 25 % of the true one. Monte Carlo standard error of the
     RMS about 2 % in (b), and below 5 % in (c)
Real-time ("causal") estimate in the outage: the graph solved with frames 0..790 only, then chained odometry.
Run: python chapters/23-wheels-legs-gnss/validate.py [--smoke]   (--smoke: frames 0..2999, same 200 runs)
"""
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
import gtsam
from scipy.signal import lfilter
from slamkit import datasets, fusion

R = Results(__file__)
T = datasets.kitti_poses("00")
t = datasets.kitti_times("00")
R.check("K1 frame count", len(T) == len(t) == 4541, f"{len(T)} poses, {len(t)} times")
if SMOKE:
    T, t = T[:3000], t[:3000]
n = len(T)
p = T[:, :3, 3]
SIG_T, SIG_R, SIG_G, EVERY, SIG_RHO = 0.02, 0.001, 1.0, 10, 1.0
M1R_SEED = 777000                                   # held-out noise draw for M1r (docstring)
GAP, F0, F1 = (800, 1300), 790, 1300
RUNS, MARGIN = 200, 500
B, EPS = 1.6, 0.005
FPS = (n - 1) / (t[-1] - t[0])
UP = np.array([0.0, -1.0, 0.0])                     # KITTI camera frame: y points down

# ---- predictions (closed forms of the chapter) ----
qc = SIG_T ** 2
vbar = np.sqrt((np.linalg.norm(np.diff(p, axis=0), axis=1) ** 2).mean())
Rc = SIG_G ** 2 * EVERY
rw = fusion.rw_fix(qc, SIG_G ** 2, EVERY)
a1 = np.sqrt(qc * Rc)
lat = fusion.lateral_steady(qc, vbar ** 2 * SIG_R ** 2, Rc)
steady = np.zeros(n, bool)
steady[MARGIN:n - MARGIN] = True
steady[GAP[0] - MARGIN:GAP[1] + MARGIN] = False
G = F1 - F0
pred = {
    "D1": np.sqrt(3 * (n - 1)) * SIG_T,
    "D2": np.sqrt(fusion.drift_variance(p, qc, SIG_R)[-1]),
    "F1": np.sqrt(3 * rw["mean"]),
    "F2": np.sqrt(a1 + lat["smooth"]),
    "O1c": np.sqrt(3 * (rw["Pp"] + qc * (G - 1))),
    "O1s": np.sqrt(3 * fusion.smoother_gap(rw["Pp"], qc, G, G // 2)),
}
ov = fusion.outage_variance(p[:F1], F0, qc, SIG_R, a1, lat, vbar)
pred["O2"] = np.sqrt(ov[-1])
print("predictions:", {k: round(float(v), 3) for k, v in pred.items()})

# ---- W1, W2: wheel slip on the horizontal path ----
yaw = np.unwrap(np.arctan2(T[:, 0, 2], T[:, 2, 2]))           # heading of the camera's forward axis, about y
s = np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1)
dpsi = np.diff(yaw)
sR, sL = s + dpsi * B / 2, s - dpsi * B / 2
P0 = fusion.diff_drive(sR, sL, B)
P1 = fusion.diff_drive(sR * (1 + EPS), sL, B)
P2 = fusion.diff_drive(sR * (1 - EPS), sL * (1 - EPS), B)
w1_meas, w1_pred = P1[-1, 2] - P0[-1, 2], EPS * sR.sum() / B
w2_meas, w2_pred = P2[-1, 2] - P0[-1, 2], -EPS * (P0[-1, 2] - P0[0, 2])
R.check("W1 unequal slip turns the heading by eps sum(s_R) / b", abs(w1_meas / w1_pred - 1) < 1e-9,
        f"{w1_meas:.6f} rad against {w1_pred:.6f} rad")
R.check("W2 equal slip turns the heading by -eps times the net turn", abs(w2_meas / w2_pred - 1) < 1e-9,
        f"{w2_meas:.6f} rad against {w2_pred:.6f} rad")
dist = np.concatenate([[0.0], np.cumsum(s)])
e_w1 = np.linalg.norm(P1[:, :2] - P0[:, :2], axis=1)
e_w2 = np.linalg.norm(P2[:, :2] - P0[:, :2], axis=1)
R["w_b_m"], R["w_eps_pct"] = f"{B:.1f}", f"{100 * EPS:.1f}"
R["w_dist_m"] = f"{dist[-1]:.0f}"
R["w1_heading_deg"], R["w1_end_m"] = f"{np.degrees(w1_meas):.0f}", f"{e_w1[-1]:.0f}"
R["w1_max_m"] = f"{e_w1.max():.0f}"
R["w2_heading_deg"], R["w2_end_m"] = f"{np.degrees(w2_meas):.1f}", f"{e_w2[-1]:.1f}"
R["w_net_turn_deg"] = f"{np.degrees(P0[-1, 2] - P0[0, 2]):.0f}"
R["w1_at100m_deg"] = f"{np.degrees(EPS * 100 / B):.1f}"

# ---- G1: gauge freedom ----
win = 100
dy = np.array([np.ptp(yaw[k:k + win]) for k in range(0, n - win)])
w0 = int(np.argmax(dy))
Tw = T[w0:w0 + win]
odo_w = fusion.noisy_odometry(Tw, SIG_T, SIG_R, np.random.default_rng(7))
sig_w = gtsam.noiseModel.Diagonal.Sigmas(fusion.odo_sigmas(SIG_T, SIG_R))
vals_w = gtsam.Values()
for k, M in enumerate(fusion.dead_reckon(odo_w, Tw[0])):      # linearised at noisy values, not at the truth
    vals_w.insert(k, gtsam.Pose3(M))
gauge = {}
for name, fx, prior in [("none", (), False), ("one fix", (50,), False), ("two fixes", (0, 99), False),
                        ("three fixes", (0, 50, 99), False), ("prior on pose 0", (), True)]:
    g = gtsam.NonlinearFactorGraph()
    for k in range(win - 1):
        g.add(gtsam.BetweenFactorPose3(k, k + 1, odo_w[k], sig_w))
    for k in fx:
        g.add(fusion.gnss_factor(k, Tw[k, :3, 3], SIG_G))
    if prior:
        g.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(Tw[0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))
    nul, sv = fusion.nullity(g, vals_w)
    try:
        gtsam.Marginals(g, vals_w)
        marg = "computed"
    except RuntimeError:
        marg = "fails"
    gauge[name] = (nul, sv, marg)
expect = {"none": 6, "one fix": 3, "two fixes": 1, "three fixes": 0, "prior on pose 0": 0}
R.check("G1 nullity of the information matrix", all(gauge[k][0] == v for k, v in expect.items()),
        ", ".join(f"{k}: {gauge[k][0]} (expected {v})" for k, v in expect.items()))
R["g_window"] = f"{w0} to {w0 + win - 1}"
R["g_turn_deg"] = f"{np.degrees(dy[w0]):.0f}"
for k, key in [("none", "g_marg_none"), ("one fix", "g_marg_one"), ("two fixes", "g_marg_two"), ("three fixes", "g_marg_three")]:
    R[key] = gauge[k][2]
sv3 = gauge["three fixes"][1]
R["g_sv_min_three"] = f"{sv3.min():.2g}"
R["g_sv_max"] = f"{sv3.max():.2g}"
# the same three fixes on the straight start of the sequence (frames 0..99): diagnostic, not a check
Ts = T[:win]
odo_s = fusion.noisy_odometry(Ts, SIG_T, SIG_R, np.random.default_rng(7))
g = gtsam.NonlinearFactorGraph()
for k in range(win - 1):
    g.add(gtsam.BetweenFactorPose3(k, k + 1, odo_s[k], sig_w))
for k in (0, 50, 99):
    g.add(fusion.gnss_factor(k, Ts[k, :3, 3], SIG_G))
vs = gtsam.Values()
for k, M in enumerate(fusion.dead_reckon(odo_s, Ts[0])):
    vs.insert(k, gtsam.Pose3(M))
nul_s, sv_s = fusion.nullity(g, vs)
R["g_straight_nullity"], R["g_sv_min_straight"] = int(nul_s), f"{sv_s.min():.2g}"
c_ = Ts[[0, 50, 99], :3, 3]
d_line = np.linalg.norm(np.cross(c_[1] - c_[0], (c_[2] - c_[0]) / np.linalg.norm(c_[2] - c_[0])))
R["g_straight_offset_m"] = f"{d_line:.2f}"

# ---- Monte Carlo: scenarios T (translation noise) and H (translation and heading noise) ----
lsq = gtsam.LevenbergMarquardtParams()
MC, t0 = {}, time.time()
for si, (name, sig_yaw) in enumerate([("T", 0.0), ("H", SIG_R)]):
    sig = fusion.odo_sigmas(SIG_T, sig_yaw)
    e_dead, e_fused = np.empty((RUNS, n, 3)), np.empty((RUNS, n, 3))
    e_causal, e_tight = np.empty((RUNS, G + 1, 3)), np.empty((RUNS, 3))
    for r in range(RUNS):
        rng = np.random.default_rng(1000 * si + r)
        odo = fusion.noisy_odometry(T, SIG_T, sig_yaw, rng)
        fixes = fusion.gnss_fixes(T, EVERY, SIG_G, rng, gap=GAP)
        dead = fusion.dead_reckon(odo, T[0])
        e_dead[r] = dead[:, :3, 3] - p
        g, v = fusion.build_graph(odo, fixes, sig, SIG_G)
        res = gtsam.LevenbergMarquardtOptimizer(g, v, lsq).optimize()
        est = np.array([res.atPose3(k).translation() for k in range(n)])
        e_fused[r] = est - p
        gc, vc = fusion.build_graph(odo, fixes, sig, SIG_G, upto=F0 + 1)
        ec = fusion.solve(gc, vc)[-1]
        e_causal[r] = fusion.dead_reckon(odo[F0:F1], ec)[:, :3, 3] - p[F0:F1 + 1]
        if r == 0:
            if name == "T":
                g0, v0 = fusion.build_graph(odo, {}, sig, SIG_G, T0=T[0])
                h0 = np.abs(fusion.solve(g0, v0)[:, :3, 3] - dead[:, :3, 3]).max()
                km = int(np.round(np.flatnonzero(steady).mean() / EVERY) * EVERY)
                Mg = gtsam.Marginals(g, res)
                m1 = [np.trace(Mg.marginalCovariance(k)[3:, 3:]) / 3 for k in (km, km + 5)]
                m1_gap = np.trace(Mg.marginalCovariance(F0 + G // 2)[3:, 3:]) / 3
                m1_rot0 = np.sqrt(np.diag(Mg.marginalCovariance(0)[:3, :3]))
                # post hoc (2026-12-17, after M1 and O1 failed in the smoke run; see ledger.md): the same graph with
                # the orientation of pose 0 pinned and its position free, which removes the one thing the closed
                # form assumes known and the graph does not: the orientation of the whole trajectory
                g.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(T[0]),
                                             gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-8] * 3 + [1e6] * 3))))
                Mp = gtsam.Marginals(g, gtsam.LevenbergMarquardtOptimizer(g, res, lsq).optimize())
                pm1 = [np.trace(Mp.marginalCovariance(k)[3:, 3:]) / 3 for k in (km, km + 5, F0 + G // 2)]
                # post hoc (2026-12-17, after PM1 failed in the smoke run): pinned orientation and a relative rotation
                # sigma of 1e-7 rad instead of 1e-5, the last difference between the graph and the closed form
                g2, v2 = fusion.build_graph(odo, fixes, np.r_[[1e-7] * 3, [SIG_T] * 3], SIG_G)
                g2.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(T[0]),
                                              gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-8] * 3 + [1e6] * 3))))
                M2 = gtsam.Marginals(g2, gtsam.LevenbergMarquardtOptimizer(g2, v2, lsq).optimize())
                pm2 = [np.trace(M2.marginalCovariance(k)[3:, 3:]) / 3 for k in (km, km + 5, F0 + G // 2)]
            else:
                Mg = gtsam.Marginals(g, res)
                R["h_graph_sigma_gapmid_m"] = f"{np.sqrt(np.trace(Mg.marginalCovariance(F0 + G // 2)[3:, 3:])):.2f}"
                km_h = int(np.round(np.flatnonzero(steady).mean() / EVERY) * EVERY)
                R["h_graph_sigma_steady_m"] = f"{np.sqrt(np.trace(Mg.marginalCovariance(km_h)[3:, 3:])):.2f}"
                topview = (dead, est)
        if name == "H":
            rng2 = np.random.default_rng(50000 + r)
            extra = []
            for k in range(GAP[0], GAP[1], EVERY):
                th = p[min(k + 1, n - 1)] - p[k - 1]
                th = th - (th @ UP) * UP
                th /= np.linalg.norm(th)
                e30 = np.radians(30)
                los = [UP, np.cos(e30) * th + np.sin(e30) * UP, -np.cos(e30) * th + np.sin(e30) * UP]
                extra.append(fusion.tight_factor(k, p[k], los, SIG_RHO, rng2)[0])
            gt_, vt_ = fusion.build_graph(odo, fixes, sig, SIG_G, upto=F1, extra=extra)
            e_tight[r] = fusion.solve(gt_, vt_)[-1][:3, 3] - p[F1 - 1]
    MC[name] = dict(dead=e_dead, fused=e_fused, causal=e_causal, tight=e_tight)
    print(f"scenario {name}: {RUNS} runs, {time.time() - t0:.0f} s")
R["mc_seconds"] = f"{time.time() - t0:.0f}"


def rms(e, axis=0):
    return np.sqrt((np.linalg.norm(e, axis=-1) ** 2).mean(axis=axis))


R.check("H0 odometry-only graph equals chained odometry", h0 < 1e-6, f"largest difference {h0:.1e} m")
meas = {
    "D1": rms(MC["T"]["dead"][:, -1]), "D2": rms(MC["H"]["dead"][:, -1]),
    "F1": rms(MC["T"]["fused"][:, steady].reshape(-1, 3)), "F2": rms(MC["H"]["fused"][:, steady].reshape(-1, 3)),
    "O1c": rms(MC["T"]["causal"][:, G - 1]), "O1s": rms(MC["T"]["fused"][:, F0 + G // 2]),
    "O2": rms(MC["H"]["causal"][:, G - 1]),
}
ratio = {k: meas[k] / pred[k] for k in meas}
for key, tol, what in [("D1", 0.10, "(T) dead reckoning, last frame"), ("D2", 0.15, "(H) dead reckoning, last frame"),
                       ("F1", 0.10, "(T) fused, steady state"), ("F2", 0.15, "(H) fused, steady state")]:
    R.check(f"{key} {what}", abs(ratio[key] - 1) <= tol,
            f"RMS {meas[key]:.3f} m against {pred[key]:.3f} m predicted, ratio {ratio[key]:.3f}")
m1_pred = [rw["at_fix"], (rw["Pp"] + 5 * qc) / 2]
m1_ratio = [a / b for a, b in zip(m1, m1_pred)]
R.check("M1 (T) GTSAM marginals equal the closed form", all(abs(x - 1) <= 0.02 for x in m1_ratio),
        f"node {km}: {m1[0]:.5f} vs {m1_pred[0]:.5f} m^2; node {km + 5}: {m1[1]:.5f} vs {m1_pred[1]:.5f} m^2")
pm1_pred = m1_pred + [fusion.smoother_gap(rw["Pp"], qc, G, G // 2)]
pm1_ratio = [a / b for a, b in zip(pm1, pm1_pred)]
R.check("PM1 (post hoc) with the orientation of pose 0 pinned, the marginals equal the closed form",
        all(abs(x - 1) <= 0.02 for x in pm1_ratio),
        f"ratios {', '.join(f'{x:.4f}' for x in pm1_ratio)} at nodes {km}, {km + 5}, {F0 + G // 2} (M1's 2 % bound); "
        f"without the pin: {m1_ratio[0]:.4f}, {m1_ratio[1]:.4f}, {m1_gap / pm1_pred[2]:.4f}; "
        f"orientation sigma of pose 0 without the pin {', '.join(f'{x * 1e3:.2f}' for x in m1_rot0)} mrad")
pm2_ratio = [a / b for a, b in zip(pm2, pm1_pred)]
R.check("PM2 (post hoc) pinned orientation and a 1e-7 rad relative rotation sigma: marginals equal the closed form",
        all(abs(x - 1) <= 0.02 for x in pm2_ratio), f"ratios {', '.join(f'{x:.5f}' for x in pm2_ratio)} (M1's 2 % bound)")
R["pm2_ratio_max_pct"] = f"{100 * max(abs(x - 1) for x in pm2_ratio):.2f}"
R["pm1_ratio_fix"], R["pm1_ratio_gap"] = f"{pm1_ratio[0]:.3f}", f"{pm1_ratio[2]:.3f}"
R["m1_ratio_fix"], R["m1_ratio_gap"] = f"{m1_ratio[0]:.3f}", f"{m1_gap / pm1_pred[2]:.3f}"
R["m1_rot0_mrad"] = f"{1e3 * m1_rot0.max():.1f}"
R["m1_rot0_deg"] = f"{np.degrees(m1_rot0.max()):.2f}"

# ---- M1r (registered after the decision of 2026-12-20; docstring): the graph given the closed form's
# assumptions (orientation of pose 0 pinned, relative rotation sigma 1e-7 rad), held-out nodes and noise draw ----
st_ = np.flatnonzero(steady)
q_nodes = [int(np.round((st_[0] + f_ * (st_[-1] - st_[0])) / EVERY) * EVERY) for f_ in (0.25, 0.75)]
m1r_nodes = [k + o for k in q_nodes for o in (0, 5)]
L_sm = np.sqrt(Rc / qc)                                       # the smoother's averaging length, frames
rng = np.random.default_rng(M1R_SEED)
odo = fusion.noisy_odometry(T, SIG_T, 0.0, rng)
fixes = fusion.gnss_fixes(T, EVERY, SIG_G, rng, gap=GAP)
g3, v3 = fusion.build_graph(odo, fixes, np.r_[[1e-7] * 3, [SIG_T] * 3], SIG_G)
g3.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(T[0]), gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-8] * 3 + [1e6] * 3))))
M3 = gtsam.Marginals(g3, gtsam.LevenbergMarquardtOptimizer(g3, v3, lsq).optimize())
m1r = []
for k in m1r_nodes:
    got = np.trace(M3.marginalCovariance(k)[3:, 3:]) / 3
    want = rw["at_fix"] if k % EVERY == 0 else (rw["Pp"] + 5 * qc) / 2
    D_ = min(k, n - 1 - k, abs(k - (F1 - 1)), abs(k - F0))
    m1r.append((k, got / want, np.exp(-D_ / L_sm)))
R.check("M1r (registered after the decision of 2026-12-20) (T) with the closed form's assumptions, GTSAM "
        "marginals equal it", all(abs(r_ - 1) <= b_ for _, r_, b_ in m1r),
        "; ".join(f"node {k}: ratio {r_:.5f}, bound 1 +- {b_:.4f}" for k, r_, b_ in m1r) + f" (noise seed {M1R_SEED})")
R["m1r_dev_max_pct"] = f"{100 * max(abs(r_ - 1) for _, r_, _ in m1r):.3f}"
R["m1r_bound_min_pct"] = f"{100 * min(b_ for *_, b_ in m1r):.2f}"
R["m1r_nodes"] = ", ".join(str(k) for k in m1r_nodes)
R.check("O1 (T) outage, real time and smoother", abs(ratio["O1c"] - 1) <= 0.15 and abs(ratio["O1s"] - 1) <= 0.15,
        f"real time {meas['O1c']:.3f} vs {pred['O1c']:.3f} m; smoother at the gap middle {meas['O1s']:.3f} vs {pred['O1s']:.3f} m")
R.check("O2 (H) outage, real time", abs(ratio["O2"] - 1) <= 0.25,
        f"RMS {meas['O2']:.2f} m against {pred['O2']:.2f} m predicted, ratio {ratio['O2']:.2f}")
tl, tt = rms(MC["H"]["causal"][:, G - 1]), rms(MC["H"]["tight"])
R.check("T1 (H) tight coupling beats loose in the canyon", tt < tl, f"tight {tt:.2f} m, loose {tl:.2f} m at frame {F1 - 1}")

# ---- F3: fixes with correlated errors, one axis ----
TAU, K_C, M_C = 300, 20001, 600                               # frames (30 s), chain length, chains
RM_C = SIG_G ** 2 * 2 * TAU / EVERY                           # white variance with the same density at zero frequency
rng = np.random.default_rng(23)
f3 = {}
for tag, tau, rm in (("w", 0, SIG_G ** 2), ("c", TAU, SIG_G ** 2), ("m", TAU, RM_C)):
    x = np.cumsum(np.vstack([np.zeros(M_C), SIG_T * rng.standard_normal((K_C - 1, M_C))]), 0)
    phi = np.exp(-EVERY / tau) if tau else 0.0
    e_ = rng.standard_normal((K_C // EVERY + 1, M_C))
    e_[1:] *= np.sqrt(1 - phi ** 2)
    z = x[::EVERY] + SIG_G * lfilter([1], [1, -phi], e_, axis=0)          # stationary, standard deviation SIG_G at every fix
    xh = fusion.rw_smooth(z, qc, rm, EVERY, K_C)
    res_ = (z - xh[::EVERY])[500:1501]
    cost2 = ((z - xh[::EVERY]) ** 2).sum(0) / rm + (np.diff(xh, axis=0) ** 2).sum(0) / qc       # 2 F, chi2 with n_fix - 1 dof
    true_, rep_ = fusion.coloured_smoother(qc, SIG_G ** 2, EVERY, tau, rm) if tau else (rw["mean"], rw["mean"])
    f3[tag] = dict(rms=np.sqrt(3 * ((xh - x)[5000:15001] ** 2).mean()), pred=np.sqrt(3 * true_), rep=np.sqrt(3 * rep_),
                   nees=((xh - x)[5000:15001] ** 2).mean() / rep_)
    R[f"f3_{tag}_rms"], R[f"f3_{tag}_pred"], R[f"f3_{tag}_rep"] = (f"{f3[tag][k]:.2f}" for k in ("rms", "pred", "rep"))
    R[f"f3_{tag}_nees"] = f"{f3[tag]['nees']:.1f}"
    R[f"f3_{tag}_res"], R[f"f3_{tag}_lag"] = f"{res_.std():.2f}", f"{(res_[1:] * res_[:-1]).sum() / (res_ ** 2).sum():.2f}"
    R[f"f3_{tag}_cost"] = f"{cost2.mean() / (K_C // EVERY):.2f}"
    print(f"      F3 {tag}: residual std {R.values[f'f3_{tag}_res']}, lag-1 correlation {R.values[f'f3_{tag}_lag']}, 2F/dof {R.values[f'f3_{tag}_cost']}")
R["f3_sig_match"] = f"{np.sqrt(RM_C):.1f}"
R.check("F3 fixes with errors correlated over 30 s",
        abs(f3["w"]["rms"] / f3["w"]["pred"] - 1) <= 0.1 and abs(f3["c"]["rms"] / f3["c"]["pred"] - 1) <= 0.1
        and f3["c"]["nees"] > 10 and abs(f3["m"]["nees"] - 1) <= 0.25,
        "; ".join(f"{k}: RMS {v['rms']:.3f} m, predicted {v['pred']:.3f}, reported {v['rep']:.3f}, true / reported variance {v['nees']:.2f}"
                  for k, v in f3.items()))

# ---- values for the text ----
for k in meas:
    R[f"{k.lower()}_meas_m"], R[f"{k.lower()}_pred_m"], R[f"{k.lower()}_ratio"] = f"{meas[k]:.2f}", f"{pred[k]:.2f}", f"{ratio[k]:.2f}"
R["f1_meas_m"], R["f1_pred_m"] = f"{meas['F1']:.3f}", f"{pred['F1']:.3f}"
R["f2_meas_m"], R["f2_pred_m"] = f"{meas['F2']:.3f}", f"{pred['F2']:.3f}"
R["m1_fix_pred"], R["m1_fix_meas"] = f"{m1_pred[0]:.4f}", f"{m1[0]:.4f}"
R["m1_mid_pred"], R["m1_mid_meas"] = f"{m1_pred[1]:.4f}", f"{m1[1]:.4f}"
R["m1_ratio_max_pct"] = f"{100 * max(abs(x - 1) for x in m1_ratio):.2f}"
R["sig_t_cm"], R["sig_r_mrad"], R["sig_g_m"], R["every"] = f"{100 * SIG_T:.0f}", f"{1000 * SIG_R:.0f}", f"{SIG_G:.0f}", EVERY
R["fix_period_s"], R["fps"] = f"{EVERY / FPS:.2f}", f"{FPS:.2f}"
R["runs"], R["frames"] = RUNS, n
R["gap_first"], R["gap_last"], R["f0"], R["f1"] = GAP[0], GAP[1] - 1, F0, F1
R["gap_s"] = f"{(t[F1] - t[F0]):.0f}"
R["gap_m"] = f"{np.linalg.norm(np.diff(p[F0:F1 + 1], axis=0), axis=1).sum():.0f}"
R["gap_turn_deg"] = f"{np.degrees(abs(yaw[F1] - yaw[F0])):.0f}"
R["vbar_m"] = f"{vbar:.2f}"
R["tau_frames"], R["tau_lat_frames"] = f"{np.sqrt(Rc / qc):.0f}", f"{(Rc / (vbar ** 2 * SIG_R ** 2)) ** 0.25:.0f}"
R["tau_m"] = f"{np.sqrt(Rc / qc) * vbar:.0f}"
R["a1_m"] = f"{np.sqrt(a1):.3f}"
R["heading_sigma_deg"] = f"{np.degrees(np.sqrt(lat['p22']) / vbar):.2f}"
R["lat_filter_m"], R["lat_smooth_m"] = f"{np.sqrt(lat['p11']):.2f}", f"{np.sqrt(lat['smooth']):.3f}"
R["s1_m"] = f"{np.sqrt(a1 / 2):.3f}"
R["rw_pm"], R["rw_pp"], R["rw_fix"], R["rw_mean"] = (f"{rw['Pm']:.4f}", f"{rw['Pp']:.4f}", f"{rw['at_fix']:.4f}", f"{rw['mean']:.4f}")
R["cont_vs_disc_pct"] = f"{100 * abs(np.sqrt(3 * a1 / 2) / pred['F1'] - 1):.2f}"
R["steady_frames"] = int(steady.sum())
bridge = int(round(2 * FPS))
R["bridge_frames"] = bridge
R["bridge_t_m"] = f"{np.sqrt(3 * (rw['Pp'] + qc * bridge)):.2f}"
R["bridge_h_m"] = f"{np.sqrt(ov[bridge]):.2f}"
R["h_filter_start_m"] = f"{np.sqrt(ov[0]):.2f}"
R["h_gapmid_smoother_m"] = f"{rms(MC['H']['fused'][:, F0 + G // 2]):.2f}"
R["dead_ratio_t_h"] = f"{meas['D2'] / meas['D1']:.1f}"
R["fused_gain"] = f"{meas['D2'] / meas['F2']:.0f}"
# loose and tight in the canyon, split along the street, across it and vertically at frame F1 - 1
th = p[F1] - p[F1 - 2]
th = th - (th @ UP) * UP
th /= np.linalg.norm(th)
nn = np.cross(UP, th)
for lab, e in [("loose", MC["H"]["causal"][:, G - 1]), ("tight", MC["H"]["tight"])]:
    R[f"{lab}_along_m"] = f"{np.sqrt(((e @ th) ** 2).mean()):.2f}"
    R[f"{lab}_across_m"] = f"{np.sqrt(((e @ nn) ** 2).mean()):.2f}"
    R[f"{lab}_vert_m"] = f"{np.sqrt(((e @ UP) ** 2).mean()):.2f}"
    R[f"{lab}_rms_m"] = f"{rms(e):.2f}"
# the reader's lab: the first three runs of scenario H, steady-state RMS and the smoother at the gap middle
R["ex_steady_m"] = f"{rms(MC['H']['fused'][:3, steady].reshape(-1, 3)):.4f}"
R["ex_gapmid_m"] = f"{rms(MC['H']['fused'][:3, F0 + G // 2]):.4f}"

# ---- interactive figure data ----
rt = np.arange(0, G + 1, 5)
R.data("outage", {
    "fps": FPS, "qc": qc, "sr": SIG_R, "vbar": vbar, "sig_g": SIG_G, "every": EVERY, "gap_frames": G,
    "path": np.round(p[F0:min(F0 + 1200, n)] - p[F0], 3)[:, [0, 2]].tolist(),
    "meas_t": (rt / FPS).round(2).tolist(),
    "meas_causal": rms(MC["H"]["causal"][:, rt]).round(3).tolist(),
    "meas_smooth": rms(MC["H"]["fused"][:, F0 + rt]).round(3).tolist(),
    "steady_meas": round(float(meas["F2"]), 3),
})

# ---- figures ----
f, ax = plt.subplots(figsize=(6.8, 3.6))
ax.loglog(dist[1:], e_w1[1:], color=C[0])
ax.loglog(dist[1:], e_w2[1:], color=C[1], ls="--")
ax.text(dist[-1] * 1.05, e_w1[-1], f"right wheel\n{100 * EPS:.1f} % long", color=C[0], fontsize=8, va="center")
ax.text(dist[-1] * 1.05, e_w2[-1], f"both wheels\n{100 * EPS:.1f} % slip", color=C[1], fontsize=8, va="center")
ax.set_xlim(10, dist[-1] * 4)
ax.set_ylim(1e-3, 1e4)
ax.set_xlabel("distance driven (m)")
ax.set_ylabel("position error (m)")
R.fig(f, "wheel-slip")

f, ax = plt.subplots(figsize=(6.8, 3.4))
tol_ = None
for i, k in enumerate(expect):
    nul, sv, _ = gauge[k]
    small = np.sort(np.r_[sv, np.zeros(6 * win - len(sv))])[:12]          # fewer rows than unknowns: svd leaves the zeros out
    x = i + 0.07 * (np.arange(nul) - (nul - 1) / 2)                       # the free directions side by side, to be counted
    ax.semilogy(np.r_[x, np.full(12 - nul, i)], np.maximum(small, 1e-17), "o", color=C[0] if i < 4 else C[1], ms=4, mfc="none")
    ax.text(i, 1e3, f"nullity {nul}", ha="center", fontsize=8)
    tol_ = sv.max() * max(len(sv), 6 * win) * np.finfo(float).eps
ax.axhline(tol_, color=REF, ls=":", lw=1)
ax.text(4.45, tol_ * 3, "rank tolerance", fontsize=8, ha="right")
ax.set_xticks(range(len(expect)), [k.replace(" on pose 0", "\non pose 0") for k in expect], fontsize=8)
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(1e-19, 1e5)
ax.text(4.45, 3e-17, "zeros are drawn at 1e-17", fontsize=8, color=REF, ha="right")
ax.set_ylabel("smallest singular values\nof the whitened Jacobian")
R.fig(f, "gauge")

dead_h, est_h = topview
f, ax = plt.subplots(figsize=(6.6, 5.2))
ax.plot(p[:, 0], p[:, 2], color=REF, lw=2.2)
ax.plot(dead_h[:, 0, 3], dead_h[:, 2, 3], color=C[1], lw=1.0, ls="--")
ax.plot(est_h[:, 0], est_h[:, 2], color=C[0], lw=1.0)
ax.plot(p[GAP[0]:GAP[1], 0], p[GAP[0]:GAP[1], 2], color=C[3], lw=5, alpha=0.5, solid_capstyle="butt")
ax.annotate("outage (no fixes)", (p[(GAP[0] + GAP[1]) // 2, 0], p[(GAP[0] + GAP[1]) // 2, 2]), xytext=(12, 8),
            textcoords="offset points", fontsize=8)
ax.text(0.02, 0.98, "thick black: ground truth\nsolid blue: odometry + GNSS (smoother)\ndashed orange: odometry only",
        transform=ax.transAxes, fontsize=8, va="top")
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("z, forward at start (m)")
R.fig(f, "topview")

f, ax = plt.subplots(figsize=(7.2, 3.8))
kk = np.arange(n)
ax.semilogy(kk[1:], rms(MC["H"]["dead"])[1:], color=C[1], lw=1.2)
ax.semilogy(kk[1:], np.sqrt(fusion.drift_variance(p, qc, SIG_R))[1:], color=REF, ls=":", lw=1.0)
ax.semilogy(kk, rms(MC["H"]["fused"]), color=C[0], lw=1.2)
ax.semilogy(kk[F0:F1 + 1], rms(MC["H"]["causal"]), color=C[2], lw=1.4)
ax.semilogy(kk[F0:F1], np.sqrt(ov), color=REF, ls="--", lw=1.0)
ax.axhline(pred["F2"], color=REF, ls="-.", lw=0.8)
ax.axvspan(*GAP, color="#e5e5e5", lw=0)
ax.text(n * 0.98, rms(MC["H"]["dead"])[-1] * 0.6, "odometry only", color=C[1], fontsize=8, ha="right")
ax.text(n * 0.98, pred["F2"] * 1.25, "odometry + GNSS, smoother", color=C[0], fontsize=8, ha="right")
ax.text(F1 + 15, rms(MC["H"]["causal"])[-1], "real time\nin the outage", color=C[2], fontsize=8, va="center")
ax.text(GAP[0] + 5, 0.03, "outage", fontsize=8)
ax.set_xlabel("frame")
ax.set_ylabel(f"RMS position error over\n{RUNS} runs (m)")
ax.set_ylim(0.02, 40)
R.fig(f, "error-time")

f, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
ts = np.arange(G + 1) / FPS
for a, name in zip(ax, ("T", "H")):
    a.plot(ts, rms(MC[name]["causal"]), color=C[2], lw=1.4)
    a.plot(ts, rms(MC[name]["fused"][:, F0:F1 + 1]), color=C[0], lw=1.4)
    if name == "T":
        a.plot(ts, np.sqrt(3 * (rw["Pp"] + qc * np.arange(G + 1))), color=REF, ls="--", lw=1.0)
        a.plot(ts, np.sqrt(3 * fusion.smoother_gap(rw["Pp"], qc, G, np.arange(G + 1))), color=REF, ls=":", lw=1.0)
        a.set_title("translation noise only (T)")
    else:
        a.plot(ts[:-1], np.sqrt(ov), color=REF, ls="--", lw=1.0)
        a.set_title("translation and heading noise (H)")
    a.text(ts[-1] * 0.98, rms(MC[name]["causal"])[-1] * 1.08, "real time", color=C[2], fontsize=8, ha="right", va="bottom")
    a.text(ts[G // 2], rms(MC[name]["fused"][:, F0 + G // 2]) * 0.8, "smoother", color=C[0], fontsize=8, ha="center", va="top")
    a.set_xlabel("time since the last fix (s)")
ax[0].set_ylabel(f"RMS position error, {RUNS} runs (m)")
ax[0].text(0.02, 0.97, "dashed: prediction, real time\ndotted: prediction, smoother", transform=ax[0].transAxes,
           fontsize=8, va="top")
R.fig(f, "outage")

f, ax = plt.subplots(figsize=(6.2, 3.2))
cats = ["along", "across", "vert"]
xx = np.arange(3)
for j, lab in enumerate(["loose", "tight"]):
    vals = [float(R.values[f"{lab}_{c}_m"]) for c in cats]
    ax.bar(xx + (j - 0.5) * 0.36, vals, 0.34, color=C[j], hatch=None if j == 0 else "//", edgecolor="white")
    for x_, v_ in zip(xx, vals):
        ax.text(x_ + (j - 0.5) * 0.36, v_, f"{v_:.2f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(xx, ["along the street", "across the street", "vertical"])
ax.set_ylabel("RMS error at the canyon end (m)")
ax.text(0.98, 0.95, "plain: loose (no fix)\nhatched: tight (3 satellites)", transform=ax.transAxes, ha="right",
        va="top", fontsize=8)
R.fig(f, "tight")

f, ax = plt.subplots(figsize=(6.8, 3.6))                # static version of the interactive figure
tt_ = np.arange(G + 1)
for sg, ev, ls in [(1.0, 10, "-"), (3.0, 10, "--"), (1.0, 50, ":")]:
    Rc_ = sg ** 2 * ev
    l_ = fusion.lateral_steady(qc, vbar ** 2 * SIG_R ** 2, Rc_)
    o_ = fusion.outage_variance(p[:F1 + 1], F0, qc, SIG_R, np.sqrt(qc * Rc_), l_, vbar)
    ax.plot(tt_ / FPS, np.sqrt(o_), color=C[0], ls=ls, lw=1.3)
    ax.text(tt_[-1] / FPS * 1.01, np.sqrt(o_[-1]), f"σ = {sg:.0f} m, every {ev / FPS:.0f} s", fontsize=8, va="center")
ax.plot(rt / FPS, rms(MC["H"]["causal"][:, rt]), "o", color=REF, ms=3)
ax.text(0.02, 0.97, f"dots: measured, σ = 1 m every 1 s, {RUNS} runs", transform=ax.transAxes, fontsize=8, va="top")
ax.set_xlim(0, G / FPS * 1.35)
ax.set_xlabel("time since the last fix (s)")
ax.set_ylabel("predicted RMS error, real time (m)")
R.fig(f, "outage-static")
R.write()
