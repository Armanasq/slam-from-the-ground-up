"""Chapter 22 lab: a cumulative B-spline on SO(3) x R^3 fitted to EuRoC V2_01 Vicon poses, and the IMU signals it
predicts, compared with the real IMU, which the fit never sees.

Answerability, worked out on 2026-12-17 before any check below was written, from the raw files only (no spline fitted
to the data, no IMU compared with the Vicon):
  Vicon noise from 4th differences: rotation 2.1, 2.7, 1.8 mrad per sample (white: 2nd differences give the same),
  [2026-12-20: those are MAD levels; the prediction now uses the standard deviation, 2.8, 3.3, 2.5 mrad, ledger.md]
  position 0.15 mm. Differentiating rotations 10 ms apart would give ~0.3 rad/s of noise, so the spline must smooth.
  The gyroscope in flight carries 40, 61, 36 mrad/s (x, y, z) above 10 Hz: rotor vibration, which neither the Vicon
  nor any smooth trajectory can follow. sensor.yaml white noise is 2.4 mrad/s per sample, 20 times smaller. So the
  TOC's "residual at the level of sensor.yaml noise plus bias" cannot be reached on this data, and the success level
  is instead predicted from the parts the residual is made of (below). Prediction with scipy's B-splines (not
  slamkit): minimum near dt = 0.1 to 0.15 s, about 42, 67, 44 mrad/s, Vicon noise dominating below 0.05 s and model
  error above 0.3 s. The ground-truth body orientation differs from the Vicon one, converted with vicon0/sensor.yaml,
  by a nearly constant 3.3 deg rotation (spread 0.2 to 0.3 deg), which a gyroscope comparison will see.

Definitions. Clocks: t_imu = t_vicon + delta. The spline is fitted to T_RB = T_RS T_BS^-1 (vicon0/sensor.yaml). The IMU
is compared over its samples inside the ground-truth flight (speed > 0.1 m/s, as chapter 18) and at least 1 s inside
the Vicon record for every delta in 0.15 to 0.28 s. Calibration, at dt_ref = 0.1 s only, then frozen: for each delta on
a 1 ms grid, gyro = Q omega_spline + b_g fitted by Umeyama without scale (slamkit.eval.umeyama); delta at the minimum
RMS, refined by a parabola. Predicted floor per axis: sqrt( sum_f E1(f, dt) P_gyro(f) df + sigma_vicon,omega(dt)^2 ),
E1 the relative error of a scipy least-squares cubic spline's derivative on sinusoids sampled like the Vicon, P_gyro
the gyro PSD over the same samples, sigma_vicon,omega the measured rotation noise through the same fit (Monte Carlo);
E2 and the position noise likewise for the accelerometer.

Criteria, written before the first run (2026-12-17):
  D1 slamkit.spline.cumulative_matrix(4) equals the hand-derived (1/6)[[6,0,0,0],[5,3,-3,1],[1,3,3,-2],[0,0,0,1]]
     within 1e-15, and its first row is (1, 0, .., 0) for k = 2..6 (Sommer et al., eq. 20)
  D2 the R^3 part of the fitted spline (dt_ref) equals scipy.interpolate.BSpline on the same control points (x axis):
     position, velocity and acceleration within 1e-9 of the largest value
  D3 the fitted SO(3) spline's omega equals central differences of the spline itself, Log(R(t-h)^T R(t+h)) / 2h with
     h = 1e-5 s, within 1e-6 rad/s; its angular acceleration equals central differences of omega within 1e-3 rad/s^2
     (500 random times, at least 1 ms from a knot)
  L1 clock offset: |delta - 0.215 s| <= 0.005 s (chapter 02's offset between Vicon and ground truth, 5 ms grid)
  L2 extrinsic: the rotation Q^T found from the gyro and the constant rotation between the converted Vicon orientation
     and the ground-truth orientation (chordal mean) agree within 0.5 deg, and Q is more than 1 deg from identity
  L3 gyro bias: |b_g - ground-truth b_g (mean over the same samples)| <= 3 mrad/s per axis (twice chapter 18's largest
     unexplained bias residual, 1.4 mrad/s)
  L4 at dt_ref the RMS gyro residual of each axis is within 0.8 to 1.25 of its predicted floor
  L5 at every dt in the sweep the 3-axis RMS gyro residual is within 0.67 to 1.5 of its prediction (the knee curve)
  L6 below 5 Hz (zero-phase 4th-order Butterworth on both signals), the 3-axis RMS gyro residual at dt_ref is at
     most 1.5 x sqrt(sum_{f<5 Hz} E1 P_gyro df + sigma_vicon,omega^2)
  L7 below 5 Hz, the 3-axis RMS accelerometer residual at dt_ref (accelerometer bias fitted as the mean residual) is
     at most 1.5 x sqrt(sum_{f<5 Hz} E2 P_acc df + 3 sigma_vicon,acc^2 + (g sin 0.54 deg)^2), the last term chapter
     01's median attitude disagreement between this IMU and the ground truth
  L8 accelerometer bias: |b_a - ground-truth b_a (mean)| <= 0.2 m/s^2 per axis (chapter 18: the horizontal part of a
     static accelerometer bias cannot be told from a tilt of up to 1 deg)
Run: python chapters/22-continuous-time/validate.py [--smoke]   (--smoke: the first 40 s of the Vicon record)
"""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline, make_lsq_spline
from scipy.signal import butter, sosfiltfilt, welch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamkit import datasets, pose, spline
from slamkit import eval as ev

R = Results(__file__)
G = spline.GRAVITY
DT_REF = 0.1
SWEEP = [0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
D_GRID = np.round(np.arange(0.150, 0.2805, 0.001), 3)
F_LP = 5.0
FS = 200.0

# ---- data, on one time origin (absolute stamps are 1.4e9 s: 0.2 us resolution, too coarse for h = 1e-5 s) ----
tv, Tv, T_BS = datasets.euroc_vicon()
ti, gyro, acc = datasets.euroc_imu()
tg, Tg, raw = datasets.euroc_groundtruth()
t_origin = tv[0]
tv, ti, tg = tv - t_origin, ti - t_origin, tg - t_origin
T_RB = Tv @ pose.inv_T(T_BS)
if SMOKE:
    keep = tv < 40.0
    tv, T_RB, Tv = tv[keep], T_RB[keep], Tv[keep]
moving = np.nonzero(np.linalg.norm(raw[:, 8:11], axis=1) > 0.1)[0]
flight = (tg[moving[0]], tg[moving[-1]])
ev_mask = (ti >= flight[0]) & (ti <= flight[1]) & (ti - D_GRID[-1] >= tv[0] + 1.0) & (ti - D_GRID[0] <= tv[-1] - 1.0)
te, we, ae = ti[ev_mask], gyro[ev_mask], acc[ev_mask]
assert np.allclose(np.diff(te), 1 / FS, atol=1e-6), "evaluation samples must be contiguous"
R["eval_s"] = f"{te[-1] - te[0]:.0f}"
R["eval_n"] = len(te)

# ---- Vicon noise (4th differences: binomial weights, variance factor 70) ----
rv = spline.log_so3_batch(np.swapaxes(Tv[:-1, :3, :3], 1, 2) @ Tv[1:, :3, :3])     # increments in the marker frame
# standard deviation, not MAD: a least-squares spline passes the full variance, and the noise is heavy-tailed (RMS 1.2-1.4 x MAD)
sd = lambda x: np.std(x, 0)
sig_th = sd(rv[3:] - 3 * rv[2:-1] + 3 * rv[1:-2] - rv[:-3]) / np.sqrt(70)
P_v = Tv[:, :3, 3]
sig_p = sd(P_v[4:] - 4 * P_v[3:-1] + 6 * P_v[2:-2] - 4 * P_v[1:-3] + P_v[:-4]) / np.sqrt(70)
var_wB = np.diag(T_BS[:3, :3] @ np.diag(sig_th ** 2) @ T_BS[:3, :3].T)
R["vicon_rot_mrad"] = ", ".join(f"{1e3 * x:.1f}" for x in sig_th)
R["vicon_pos_mm"] = f"{1e3 * sig_p.mean():.2f}"
h_v = float(np.median(np.diff(tv)))
R["vicon_hz"] = f"{1 / h_v:.0f}"
R["naive_w_noise_rads"] = f"{np.sqrt(2) * np.linalg.norm(sig_th) / h_v:.2f}"     # rotations differenced 10 ms apart


def cam_rate(seq="V2_01_easy"):
    for line in (datasets.euroc_dir(seq) / "cam0" / "sensor.yaml").read_text().splitlines():
        if line.startswith("rate_hz"):
            return float(line.split(":")[1])


# ---- spline fits ----
fits = {}
for dt in SWEEP:
    fits[dt] = spline.fit(tv, T_RB, dt)
s_ref = fits[DT_REF]

# ---- D1: cumulative basis against the hand derivation ----
hand = np.array([[6, 0, 0, 0], [5, 3, -3, 1], [1, 3, 3, -2], [0, 0, 0, 1]]) / 6
d1 = np.abs(spline.cumulative_matrix(4) - hand).max()
row0 = max(np.abs(spline.cumulative_matrix(k)[0] - np.eye(k)[0]).max() for k in range(2, 7))
R.check("D1 cumulative basis matrix equals the hand derivation", d1 <= 1e-15 and row0 <= 1e-15,
        f"max |M - hand| {d1:.1e}; first row against e0, k = 2..6: {row0:.1e}")

# ---- D2: R^3 part against scipy's BSpline ----
n_c = len(s_ref.P)
knots = s_ref.t0 + (np.arange(n_c + 4) - 3) * s_ref.dt
tq = np.linspace(s_ref.t0, s_ref.t_end - 1e-9, 5000)
p, v, a = spline.r3_eval(s_ref.P, s_ref.t0, s_ref.dt, tq)
bs = BSpline(knots, s_ref.P[:, 0], 3)
d2 = max(np.abs(mine[:, 0] - ref).max() / np.abs(ref).max()
         for mine, ref in [(p, bs(tq)), (v, bs.derivative(1)(tq)), (a, bs.derivative(2)(tq))])
R.check("D2 R^3 spline equals scipy BSpline", d2 <= 1e-9, f"largest relative difference {d2:.1e} (value, velocity, acceleration)")

# ---- D3: SO(3) derivatives against central differences of the spline itself ----
rng = np.random.default_rng(22)
tr = rng.uniform(s_ref.t0 + 0.01, s_ref.t_end - 0.01, 3000)
tr = tr[np.abs((tr - s_ref.t0) / s_ref.dt - np.round((tr - s_ref.t0) / s_ref.dt)) * s_ref.dt > 1e-3][:500]
hh = 1e-5
Rp, wp, _ = spline.so3_eval(s_ref.R, s_ref.t0, s_ref.dt, tr + hh)
Rm_, wm, _ = spline.so3_eval(s_ref.R, s_ref.t0, s_ref.dt, tr - hh)
_, w0, al0 = spline.so3_eval(s_ref.R, s_ref.t0, s_ref.dt, tr)
e_w = np.abs(spline.log_so3_batch(np.swapaxes(Rm_, 1, 2) @ Rp) / (2 * hh) - w0).max()
e_a = np.abs((wp - wm) / (2 * hh) - al0).max()
R.check("D3 SO(3) derivatives equal central differences", e_w <= 1e-6 and e_a <= 1e-3,
        f"omega {e_w:.1e} rad/s (largest |omega| {np.abs(w0).max():.2f}), alpha {e_a:.1e} rad/s^2 (largest {np.abs(al0).max():.1f})")
R["d3_w_err"], R["d3_a_err"] = f"{e_w:.0e}", f"{e_a:.0e}"
R["d2_err"] = f"{d2:.0e}"


# ---- L1: clock offset by maximising agreement with the gyro ----
def gyro_fit(s, delta):
    w = spline.so3_eval(s.R, s.t0, s.dt, te - delta)[1]
    _, Q, b = ev.umeyama(w, we, with_scale=False)
    res = we - (w @ Q.T + b)
    return np.sqrt((res ** 2).sum(1).mean()), Q, b, w, res


scan = np.array([gyro_fit(s_ref, d)[0] for d in D_GRID])
kb = int(np.clip(np.argmin(scan), 1, len(scan) - 2))
y0, y1, y2 = scan[kb - 1], scan[kb], scan[kb + 1]
delta = D_GRID[kb] + 0.0005 * (y0 - y2) / (y0 - 2 * y1 + y2)       # vertex of the parabola through three points
_, Q, b_g, w_ref, res_ref = gyro_fit(s_ref, delta)
R.check("L1 IMU-to-Vicon clock offset equals chapter 02's", abs(delta - 0.215) <= 0.005,
        f"delta = {delta:.4f} s (grid minimum {D_GRID[kb]:.3f} s); chapter 02: +0.215 s on a 5 ms grid")
R["offset_s"] = f"{delta:.4f}"
R["offset_ms"] = f"{1e3 * delta:.1f}"
R["scan_rms_at_0"] = f"{1e3 * gyro_fit(s_ref, 0.0)[0]:.0f}"
R["scan_rms_min"] = f"{1e3 * y1:.0f}"

# ---- L2: extrinsic rotation, gyro against ground truth ----
dR_imu = Q.T                                          # gyro = Q omega_B, and omega_B' = dR^T omega_B
i_g, j_v = ev.associate(tg, tv, max_dt=0.0025, offset=delta)
M = np.einsum("nji,njk->ik", T_RB[j_v, :3, :3], Tg[i_g, :3, :3]) / len(i_g)
dR_gt = pose.project_to_SO3(M)
ang_l2 = np.degrees(pose.rotation_angle(dR_imu.T @ dR_gt))
ang_q = np.degrees(pose.rotation_angle(Q))
R.check("L2 extrinsic rotation from the gyro equals the ground truth's", ang_l2 <= 0.5 and ang_q > 1.0,
        f"gyro vs ground truth {ang_l2:.3f} deg; yaml to gyro estimate {ang_q:.2f} deg, yaml to ground truth "
        f"{np.degrees(pose.rotation_angle(dR_gt)):.2f} deg ({len(i_g)} pairs)")
R["extr_deg"] = f"{ang_q:.2f}"
R["extr_gt_deg"] = f"{np.degrees(pose.rotation_angle(dR_gt)):.2f}"
R["extr_diff_deg"] = f"{ang_l2:.2f}"
R["extr_axis_deg"] = ", ".join(f"{x:.2f}" for x in np.degrees(pose.R_to_rotvec(dR_imu)))

# ---- L3: gyro bias ----
gt_at = lambda cols, t: np.stack([np.interp(t, tg, raw[:, c]) for c in cols], -1)
bg_gt = gt_at([11, 12, 13], te).mean(0)
d_bg = np.abs(b_g - bg_gt)
R.check("L3 gyro bias equals the ground-truth bias", np.all(d_bg <= 3e-3),
        f"b_g = ({', '.join(f'{1e3 * x:.1f}' for x in b_g)}) mrad/s, ground truth ({', '.join(f'{1e3 * x:.1f}' for x in bg_gt)}), "
        f"largest difference {1e3 * d_bg.max():.2f} mrad/s")
R["bg_mrads"] = ", ".join(f"{1e3 * x:.1f}" for x in b_g)
R["bg_gt_mrads"] = ", ".join(f"{1e3 * x:.1f}" for x in bg_gt)
R["bg_diff_max_mrads"] = f"{1e3 * d_bg.max():.1f}"

# ---- predicted floors (scipy splines on uniform samples, the IMU spectrum, the Vicon noise) ----
fP, Pg = welch(we - we.mean(0), fs=FS, nperseg=4096 if len(te) > 8192 else 2048, axis=0)
_, Pa = welch(ae - ae.mean(0), fs=FS, nperseg=4096 if len(te) > 8192 else 2048, axis=0)
dfP = fP[1] - fP[0]
xs = np.arange(0, 30.0, h_v)
mid = (xs > 3) & (xs < 27)
fq = np.unique(np.r_[np.geomspace(0.05, 49.0, 70)])


def floors(dt):
    inner = np.arange(0, 30.0 + 1e-9, dt)
    kn = np.r_[[0.0] * 3, inner, [inner[-1]] * 3]
    g1 = g2 = 0.0
    rn = np.random.default_rng(int(dt * 1e4))
    for _ in range(10):
        sp_ = make_lsq_spline(xs, rn.standard_normal(len(xs)), kn, k=3)
        g1 += np.mean(sp_.derivative(1)(xs[mid]) ** 2) / 10
        g2 += np.mean(sp_.derivative(2)(xs[mid]) ** 2) / 10
    E1, E2 = [], []
    for f in fq:
        e1 = e2 = 0.0
        om = 2 * np.pi * f
        for ph in (0.0, 0.7, 1.9):
            sp_ = make_lsq_spline(xs, np.sin(om * xs + ph), kn, k=3)
            c1, s1 = om * np.cos(om * xs[mid] + ph), -om * om * np.sin(om * xs[mid] + ph)
            e1 += np.mean((sp_.derivative(1)(xs[mid]) - c1) ** 2) / np.mean(c1 ** 2) / 3
            e2 += np.mean((sp_.derivative(2)(xs[mid]) - s1) ** 2) / np.mean(s1 ** 2) / 3
        E1.append(e1); E2.append(e2)
    E1 = np.interp(fP, fq, E1, right=1.0)[:, None]
    E2 = np.interp(fP, fq, E2, right=1.0)[:, None]
    lo = fP < F_LP
    return dict(motion=np.sqrt((E1 * Pg).sum(0) * dfP), vicon=np.sqrt(var_wB * g1),
                motion_lo=np.sqrt((E1[lo] * Pg[lo]).sum(0) * dfP),
                acc_motion_lo=np.sqrt((E2[lo] * Pa[lo]).sum(0) * dfP), acc_vicon=sig_p * np.sqrt(g2))


pred = {dt: floors(dt) for dt in SWEEP}
for dt in SWEEP:
    pred[dt]["total"] = np.sqrt(pred[dt]["motion"] ** 2 + pred[dt]["vicon"] ** 2)

# ---- the sweep: calibration frozen at dt_ref ----
meas = {}
for dt in SWEEP:
    w = spline.so3_eval(fits[dt].R, fits[dt].t0, dt, te - delta)[1]
    res = we - (w @ Q.T + b_g)
    meas[dt] = np.sqrt((res ** 2).mean(0))
ratio_ax = meas[DT_REF] / pred[DT_REF]["total"]
R.check("L4 gyro residual at dt_ref equals its predicted floor, per axis", np.all((ratio_ax >= 0.8) & (ratio_ax <= 1.25)),
        f"measured ({', '.join(f'{1e3 * x:.1f}' for x in meas[DT_REF])}) against predicted "
        f"({', '.join(f'{1e3 * x:.1f}' for x in pred[DT_REF]['total'])}) mrad/s, ratios {', '.join(f'{x:.2f}' for x in ratio_ax)}")
n3 = lambda x: float(np.sqrt((np.asarray(x) ** 2).sum()))
ratio_dt = np.array([n3(meas[dt]) / n3(pred[dt]["total"]) for dt in SWEEP])
R.check("L5 gyro residual against knot spacing follows the prediction", np.all((ratio_dt >= 0.67) & (ratio_dt <= 1.5)),
        "measured / predicted: " + ", ".join(f"{dt:g} s {r:.2f}" for dt, r in zip(SWEEP, ratio_dt)))
for dt in SWEEP:
    key = f"{dt:g}".replace(".", "p")
    R[f"g_meas_{key}"] = f"{1e3 * n3(meas[dt]):.0f}"
    R[f"g_pred_{key}"] = f"{1e3 * n3(pred[dt]['total']):.0f}"
R["g_ref_axes"] = ", ".join(f"{1e3 * x:.0f}" for x in meas[DT_REF])
R["g_ref_pred_axes"] = ", ".join(f"{1e3 * x:.0f}" for x in pred[DT_REF]["total"])
R["g_ref_ratio"] = ", ".join(f"{x:.2f}" for x in ratio_ax)
R["g_vib_axes"] = ", ".join(f"{1e3 * x:.0f}" for x in pred[DT_REF]["motion"])
R["g_vicon_axes"] = ", ".join(f"{1e3 * x:.0f}" for x in pred[DT_REF]["vicon"])
R["g_signal"] = f"{1e3 * n3(np.sqrt(((we - we.mean(0)) ** 2).mean(0))):.0f}"
k_best = int(np.argmin([n3(meas[dt]) for dt in SWEEP]))
R["best_dt_meas"] = f"{SWEEP[k_best]:g}"
R["best_dt_pred"] = f"{SWEEP[int(np.argmin([n3(pred[dt]['total']) for dt in SWEEP]))]:g}"
m_min = n3(meas[SWEEP[k_best]])
R["knee_dt"] = f"{next(dt for dt in SWEEP[k_best:] if n3(meas[dt]) > 1.25 * m_min):g}"
R["ratio_range"] = f"{ratio_dt.min():.2f} to {ratio_dt.max():.2f}"
R["n_ctrl_ref"] = len(s_ref.P)
R["n_imu_total"] = len(ti)

# ---- L6: the gyro below 5 Hz ----
sos = butter(4, F_LP, fs=FS, output="sos")
lp = lambda x: sosfiltfilt(sos, x, axis=0)
pred_w = w_ref @ Q.T + b_g
res_lo = lp(we) - lp(pred_w)
g_lo = n3(np.sqrt((res_lo ** 2).mean(0)))
g_lo_pred = np.sqrt(n3(pred[DT_REF]["motion_lo"]) ** 2 + n3(pred[DT_REF]["vicon"]) ** 2)
R.check("L6 gyro residual below 5 Hz", g_lo <= 1.5 * g_lo_pred,
        f"{1e3 * g_lo:.1f} mrad/s against 1.5 x {1e3 * g_lo_pred:.1f} mrad/s predicted; signal below 5 Hz "
        f"{1e3 * n3(np.sqrt(((lp(we) - we.mean(0)) ** 2).mean(0))):.0f} mrad/s")
R["g_lo"], R["g_lo_pred"] = f"{1e3 * g_lo:.1f}", f"{1e3 * g_lo_pred:.1f}"
R["g_lo_signal"] = f"{1e3 * n3(np.sqrt(((lp(we) - we.mean(0)) ** 2).mean(0))):.0f}"

# ---- L7, L8: the accelerometer ----
_, f_pred = spline.predict_imu(s_ref, te - delta)
f_pred = f_pred @ Q.T
b_a = (ae - f_pred).mean(0)
res_a = lp(ae) - lp(f_pred + b_a)
a_lo = n3(np.sqrt((res_a ** 2).mean(0)))
tilt = G * np.sin(np.radians(0.54))
# code fix after the first smoke run (crash, not a threshold): sigma_vicon,acc is per axis, so "3 sigma^2" is its sum
a_lo_pred = np.sqrt(n3(pred[DT_REF]["acc_motion_lo"]) ** 2 + np.sum(pred[DT_REF]["acc_vicon"] ** 2) + tilt ** 2)
sig_a_lo = n3(np.sqrt(((lp(ae) - ae.mean(0)) ** 2).mean(0)))
R.check("L7 accelerometer residual below 5 Hz", a_lo <= 1.5 * a_lo_pred,
        f"{a_lo:.3f} m/s^2 against 1.5 x {a_lo_pred:.3f} predicted; signal below 5 Hz {sig_a_lo:.3f} m/s^2")
R["a_lo"], R["a_lo_pred"], R["a_lo_signal"] = f"{a_lo:.3f}", f"{a_lo_pred:.3f}", f"{sig_a_lo:.2f}"
R["a_lo_explained_pct"] = f"{100 * (1 - a_lo ** 2 / sig_a_lo ** 2):.0f}"
R["a_raw"] = f"{n3(np.sqrt(((ae - f_pred - b_a) ** 2).mean(0))):.2f}"
R["a_tilt_term"] = f"{tilt:.3f}"
R["a_vicon_term"] = f"{n3(pred[DT_REF]['acc_vicon']):.3f}"
ba_gt = gt_at([14, 15, 16], te).mean(0)
d_ba = np.abs(b_a - ba_gt)
R.check("L8 accelerometer bias near the ground-truth bias", np.all(d_ba <= 0.2),
        f"b_a = ({', '.join(f'{x:.3f}' for x in b_a)}), ground truth ({', '.join(f'{x:.3f}' for x in ba_gt)}) m/s^2")
R["ba"], R["ba_gt"] = ", ".join(f"{x:.3f}" for x in b_a), ", ".join(f"{x:.3f}" for x in ba_gt)
R["ba_diff_max"] = f"{d_ba.max():.3f}"

# ---- post hoc, written on 2026-12-17 after L4, L5 and L6 failed in the first smoke run (see ledger.md) ----
# Not pre-registered. It records the test that found the cause: below 5 Hz the Vicon orientation differs from the
# ground truth (which follows this IMU) by more than white noise, and the derivative of that difference is the
# gyro residual in the same band.
e_vg = spline.log_so3_batch(np.swapaxes(T_RB[j_v, :3, :3] @ dR_gt, 1, 2) @ Tg[i_g, :3, :3])
tu = np.arange(tv[j_v][0], tv[j_v][-1], 0.01)
eu = np.stack([np.interp(tu, tv[j_v], e_vg[:, c]) for c in range(3)], -1)
fe, Pe = welch(eu - eu.mean(0), fs=100, nperseg=2048 if len(tu) > 4096 else 1024, axis=0)
fr, Pr = welch(res_ref, fs=FS, nperseg=4096 if len(te) > 8192 else 2048, axis=0)
be, br = (fe >= 0.2) & (fe < 5), (fr >= 0.2) & (fr < 5)
w_from_e = np.sqrt(((2 * np.pi * fe[be, None]) ** 2 * Pe[be]).sum(0) * (fe[1] - fe[0]))
r_band = np.sqrt(Pr[br].sum(0) * (fr[1] - fr[0]))
sig_rms = np.sqrt(np.sum(((rv[3:] - 3 * rv[2:-1] + 3 * rv[1:-2] - rv[:-3]) ** 2).mean(0) / 70) / 3)
white_band = np.sqrt(sig_rms ** 2 * (5 - 0.2) / 50)
e_band = np.sqrt(Pe[be].sum(0) * (fe[1] - fe[0]))
R.check("P1 (post hoc) the 0.2-5 Hz gyro residual is the derivative of the Vicon-minus-ground-truth orientation",
        np.all((r_band / w_from_e >= 0.67) & (r_band / w_from_e <= 1.5)),
        f"residual ({', '.join(f'{1e3 * x:.1f}' for x in r_band)}) mrad/s against 2 pi f x orientation difference "
        f"({', '.join(f'{1e3 * x:.1f}' for x in w_from_e)}); orientation difference in band "
        f"({', '.join(f'{1e3 * x:.2f}' for x in e_band)}) mrad against {1e3 * white_band:.2f} mrad if white")
R["p1_resid_band"] = ", ".join(f"{1e3 * x:.0f}" for x in r_band)
R["p1_from_e"] = ", ".join(f"{1e3 * x:.0f}" for x in w_from_e)
R["p1_e_band"] = ", ".join(f"{1e3 * x:.1f}" for x in e_band)
R["p1_white_band"] = f"{1e3 * white_band:.1f}"
R["vicon_kurtosis"] = ", ".join(f"{x:.1f}" for x in (lambda d: ((d - d.mean(0)) ** 4).mean(0) / d.var(0) ** 2)(
    rv[3:] - 3 * rv[2:-1] + 3 * rv[1:-2] - rv[:-3]))
# post hoc diagnostic values (not checks), after L2 failed in the full run (see ledger.md): the gyro estimate of the
# frame rotation per 20 s chunk against the ground truth's, and the scale factors of an unconstrained linear fit
chunk_diff, chunk_gt = [], []
for c0 in np.arange(te[0], te[-1] - 19.9, 20.0):
    sel, sg = (te >= c0) & (te < c0 + 20), (tg[i_g] >= c0) & (tg[i_g] < c0 + 20)
    _, Qc, _ = ev.umeyama(w_ref[sel], we[sel], with_scale=False)
    Gc = pose.project_to_SO3(np.einsum("nji,njk->ik", T_RB[j_v[sg], :3, :3], Tg[i_g[sg], :3, :3]) / sg.sum())
    chunk_diff.append(np.degrees(pose.rotation_angle(Qc @ Gc)))
    chunk_gt.append(np.degrees(pose.rotation_angle(Gc.T @ dR_gt)))
R["l2_chunk_diff_deg"] = f"{min(chunk_diff):.2f} to {max(chunk_diff):.2f}"
R["l2_chunk_gt_deg"] = f"{max(chunk_gt):.2f}"
R["l2_chunks"] = len(chunk_diff)
A_lin = np.linalg.lstsq(np.c_[w_ref, np.ones(len(w_ref))], we, rcond=None)[0][:3].T
R["l2_scale_sv"] = ", ".join(f"{x:.3f}" for x in np.linalg.svd(A_lin, compute_uv=False))
# P2, post hoc after L7 failed in the second smoke run: the same for position, differentiated twice
ep = T_RB[j_v, :3, 3] - Tg[i_g, :3, 3]
epu = np.stack([np.interp(tu, tv[j_v], ep[:, c]) for c in range(3)], -1)
_, Pp = welch(epu - epu.mean(0), fs=100, nperseg=2048 if len(tu) > 4096 else 1024, axis=0)
a_from_p = np.sqrt(((2 * np.pi * fe[be, None]) ** 4 * Pp[be]).sum(0) * (fe[1] - fe[0]))
p_band = np.sqrt(Pp[be].sum(0) * (fe[1] - fe[0]))
R.check("P2 (post hoc) the Vicon-minus-ground-truth position below 5 Hz, differentiated twice, is most of the L7 residual",
        0.5 <= n3(a_from_p) / a_lo <= 1.5,
        f"{n3(a_from_p):.3f} m/s^2 (axes {', '.join(f'{x:.3f}' for x in a_from_p)}) against the {a_lo:.3f} m/s^2 residual; "
        f"position difference in band ({', '.join(f'{1e3 * x:.2f}' for x in p_band)}) mm, white level "
        f"{1e3 * sig_p.mean() * np.sqrt(4.8 / 50):.2f} mm")
R["p2_a_from_p"], R["p2_p_band_mm"] = f"{n3(a_from_p):.2f}", ", ".join(f"{1e3 * x:.1f}" for x in p_band)
R["p2_white_mm"] = f"{1e3 * sig_p.mean() * np.sqrt(4.8 / 50):.2f}"

# Values, not checks, added 2026-12-22 after the review found the cause of half of the L7 remainder (ledger.md): the spline
# fitted to the ground-truth poses, whose residual below 5 Hz has neither the Vicon's error nor the clock offset in it. A constant
# tilt of the reference's world frame adds a constant world vector d to gravity, so the residual is r = b + R_WB^T d.
kg = (tg >= te[0] - 0.1) & (tg <= te[-1] + 0.1)
s_gt = spline.fit(tg[kg][::2], Tg[kg][::2], 0.05)                   # every second pose, 100 Hz; 0.05 s knots pass 5 Hz
mt = (te > s_gt.t0) & (te < s_gt.t_end)
R_gt = spline.so3_eval(s_gt.R, s_gt.t0, s_gt.dt, te[mt])[0]
r_gt = lp(ae[mt] - spline.predict_imu(s_gt, te[mt])[1])
A_t = np.concatenate([np.broadcast_to(np.eye(3), R_gt.shape), np.swapaxes(R_gt, 1, 2)], 2)     # (n, 3, 6): b, then d


def tilt_fit(m):
    return np.linalg.lstsq(A_t[m].reshape(-1, 6), r_gt[m].ravel(), rcond=None)[0]


all_, h1 = np.ones(len(r_gt), bool), np.arange(len(r_gt)) < len(r_gt) // 2
rms_c = lambda m, x: n3(np.sqrt(((r_gt[m] - A_t[m] @ x - (r_gt[m] - A_t[m] @ x).mean(0)) ** 2).mean(0)))   # constant part removed
x_t, x0 = tilt_fit(all_), np.zeros(6)
sos1 = butter(4, 1.0, fs=FS, output="sos")
R["rem_rms"], R["rem_rms_tilt"] = f"{rms_c(all_, x0):.3f}", f"{rms_c(all_, x_t):.3f}"
r_1, in_ = sosfiltfilt(sos1, r_gt - r_gt.mean(0), axis=0), slice(int(3 * FS), -int(3 * FS))            # 3 s from the ends, where filtfilt rings
R["rem_slow_pct"] = f"{100 * r_1[in_].var(0).sum() / r_gt[in_].var(0).sum():.0f}"
R["rem_tilt_deg"] = f"{np.degrees(np.arctan2(np.hypot(*x_t[3:5]), G)):.2f}"
R["rem_var_pct"] = f"{100 * (1 - rms_c(all_, x_t) ** 2 / rms_c(all_, x0) ** 2):.0f}"
for t_, fit_, score in (("12", h1, ~h1), ("21", ~h1, h1)):
    R[f"rem_x{t_}_before"], R[f"rem_x{t_}_after"] = f"{rms_c(score, x0):.3f}", f"{rms_c(score, tilt_fit(fit_)):.3f}"
print("      ground-truth spline: " + ", ".join(f"{k} {v}" for k, v in R.values.items() if k.startswith("rem_")))

# ---- why discrete poses fail: numbers from this data ----
wn = np.linalg.norm(we - b_g, axis=1)
w95 = np.percentile(wn, 95)
_, vel, _ = spline.r3_eval(s_ref.P, s_ref.t0, s_ref.dt, te - delta)
v95 = np.percentile(np.linalg.norm(vel, axis=1), 95)
fu = 458.654                                           # cam0/sensor.yaml intrinsics[0], px
R["w95"], R["v95"] = f"{w95:.2f}", f"{v95:.2f}"
R["offset_deg_at_w95"] = f"{np.degrees(w95 * delta):.1f}"
R["offset_cm_at_v95"] = f"{100 * v95 * delta:.0f}"
R["rs_px_per_ms"] = f"{w95 * fu * 1e-3:.2f}"
R["cam_hz"] = f"{cam_rate():.0f}"
R["rs_px_full"] = f"{w95 * fu / cam_rate():.0f}"
t_imu_all = ti
jn = np.clip(np.searchsorted(t_imu_all, tv), 1, len(t_imu_all) - 1)
gap = np.minimum(np.abs(tv - t_imu_all[jn - 1]), np.abs(t_imu_all[jn] - tv))
R["vicon_imu_gap_med_ms"] = f"{1e3 * np.median(gap):.2f}"
R["vicon_on_imu_pct"] = f"{100 * np.mean(gap < 1e-6):.1f}"
tc = np.loadtxt(datasets.euroc_dir() / "cam0" / "data.csv", delimiter=",", comments="#", usecols=0) * 1e-9 - t_origin
jc = np.clip(np.searchsorted(t_imu_all, tc), 1, len(t_imu_all) - 1)
gapc = np.minimum(np.abs(tc - t_imu_all[jc - 1]), np.abs(t_imu_all[jc] - tc))
R["cam_on_imu_pct"] = f"{100 * np.mean(gapc < 1e-6):.1f}"

# ---- exercise reference: a 20 s window, fitted by slamkit, omega evaluated by the reader's code ----
kx = (tv >= 20.0) & (tv <= 40.0)
t0x, Rx, _ = spline.fit_so3(tv[kx], T_RB[kx, :3, :3], DT_REF)
dx = float(R.values["offset_s"])          # the rounded offset exercise.py reads; the unrounded one moves omega by ~1e-4 rad/s
mx = (ti - dx >= 21.0) & (ti - dx <= 39.0)
wx = spline.so3_eval(Rx, t0x, DT_REF, ti[mx] - dx)[1]
_, Qx, bx = ev.umeyama(wx, gyro[mx], with_scale=False)
rx = gyro[mx] - (wx @ Qx.T + bx)
for ax_, x in zip("xyz", np.sqrt((rx ** 2).mean(0))):
    R[f"ex_rms_{ax_}"] = f"{1e3 * x:.2f}"
for j_, x in enumerate(spline.lambdas(np.array([0.3]))[0][0]):
    R[f"ex_lam{j_}"] = f"{x:.6f}"
for ax_, x in zip("xyz", wx[1000]):
    R[f"ex_w1000_{ax_}"] = f"{x:.5f}"

# ---- figures ----
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
uu = np.linspace(0, 1, 101)
Bm = (uu[:, None] ** np.arange(4)) @ spline.blending_matrix(4).T
lam = spline.lambdas(uu)[0]
for j, ls in enumerate(["-", "--", "-.", ":"]):
    ax[0].plot(uu, Bm[:, j], color=C[j], ls=ls)
    ax[0].text(uu[[0, 50, 50, 100][j]], Bm[[0, 50, 50, 100][j], j] + [0.03, 0.03, -0.09, 0.03][j],
               f"$B_{j}$", color=C[j], fontsize=9, ha="center")
    ax[1].plot(uu, lam[:, j], color=C[j], ls=ls)
    ax[1].text(1.02, lam[-1, j] - (0.08 if j == 1 else 0), rf"$\lambda_{j}$", color=C[j], fontsize=9, va="center")
ax[0].set_title("ordinary basis (weights of $p_i \\ldots p_{i+3}$)")
ax[1].set_title("cumulative basis (weights of $p_i$ and the differences)")
for a_ in ax:
    a_.set_xlabel("u within the segment")
ax[1].set_xlim(0, 1.1)
R.fig(fig, "basis")

j0 = int(np.argmax([np.sqrt(((we[k:k + 800] - b_g) ** 2).mean()) for k in range(0, len(te) - 800, 100)])) * 100
win = slice(j0, j0 + 800)
pw_wide = spline.so3_eval(fits[1.0].R, fits[1.0].t0, 1.0, te - delta)[1] @ Q.T + b_g
fig, ax = plt.subplots(3, 1, figsize=(8, 6.2), sharex=True)
for i_ax in range(3):
    tt = te[win] - te[win][0]
    ax[i_ax].plot(tt, we[win, i_ax] - b_g[i_ax], color="#9a9a9a", lw=0.7)
    ax[i_ax].plot(tt, pred_w[win, i_ax] - b_g[i_ax], color=C[0], lw=1.6)
    ax[i_ax].plot(tt, pw_wide[win, i_ax] - b_g[i_ax], color=C[1], lw=1.4, ls="--")
    ax[i_ax].set_ylabel(f"{'xyz'[i_ax]} (rad/s)")
ax[0].text(0.01, 0.97, "grey: gyroscope minus bias\nblue: spline, knots 0.1 s apart\norange dashed: knots 1 s apart",
           transform=ax[0].transAxes, va="top", fontsize=8)
ax[2].set_xlabel("time (s)")
R.fig(fig, "gyro-window")

fig, ax = plt.subplots(figsize=(7.2, 3.8))
sw = np.array(SWEEP)
ax.loglog(sw, [1e3 * n3(meas[dt]) for dt in SWEEP], "o", color=REF, ms=5)
ax.loglog(sw, [1e3 * n3(pred[dt]["total"]) for dt in SWEEP], color=C[0], lw=1.6)
ax.loglog(sw, [1e3 * n3(pred[dt]["vicon"]) for dt in SWEEP], color=C[1], ls="--", lw=1.2)
ax.loglog(sw, [1e3 * n3(pred[dt]["motion"]) for dt in SWEEP], color=C[2], ls="-.", lw=1.2)
ax.text(sw[0] * 1.05, 25, "Vicon noise\nthrough the fit", color=C[1], fontsize=8)
ax.text(sw[-1] * 0.98, 1e3 * n3(pred[sw[-1]]["motion"]) * 1.25, "gyro content the spline\ncannot follow", color=C[2],
        fontsize=8, ha="right")
ax.text(0.5, 12, "dots: measured\nsolid line: predicted sum", fontsize=8, ha="center")
ax.axvline(DT_REF, color="#9a9a9a", lw=0.8, ls=":")
ax.set_xlabel("knot spacing (s)")
ax.set_ylabel("gyro residual, 3-axis RMS (mrad/s)")
R.fig(fig, "knee")

fig, ax = plt.subplots(figsize=(6.5, 3.0))
ax.plot(1e3 * D_GRID, 1e3 * scan, color=C[0])
ax.axvline(215, color=REF, ls="--", lw=1)
ax.text(216, 1e3 * scan.max() * 0.95, "chapter 02:\n+215 ms", fontsize=8, va="top")
ax.set_xlabel("assumed offset t_imu − t_vicon (ms)")
ax.set_ylabel("gyro residual (mrad/s)")
R.fig(fig, "offset")

fig, ax = plt.subplots(3, 1, figsize=(8, 5.6), sharex=True)
seg = slice(j0 - 1600 if j0 >= 1600 else 0, (j0 - 1600 if j0 >= 1600 else 0) + 4000)
tt = te[seg] - te[seg][0]
for i_ax in range(3):
    ax[i_ax].plot(tt, lp(ae)[seg, i_ax], color="#9a9a9a", lw=1.6)
    ax[i_ax].plot(tt, lp(f_pred + b_a)[seg, i_ax], color=C[0], lw=1.0, ls="--")
    ax[i_ax].set_ylabel(f"{'xyz'[i_ax]} (m/s²)")
ax[0].text(0.01, 0.95, "grey: accelerometer below 5 Hz\nblue dashed: spline prediction below 5 Hz", transform=ax[0].transAxes,
           va="top", fontsize=8)
ax[2].set_xlabel("time (s)")
R.fig(fig, "accel")

# ---- data for the interactive figure ----
dec = slice(j0, j0 + 800, 2)
R.data("gyro_knots", {
    "t": np.round(te[dec] - te[dec][0], 3).tolist(),
    "meas": [np.round(we[dec, i] - b_g[i], 4).tolist() for i in range(3)],
    "pred": {f"{dt:g}": [np.round((spline.so3_eval(fits[dt].R, fits[dt].t0, dt, te[dec] - delta)[1] @ Q.T)[:, i], 4).tolist()
                         for i in range(3)] for dt in SWEEP},
    "curve": [{"dt": dt, "meas": round(1e3 * n3(meas[dt]), 1), "pred": round(1e3 * n3(pred[dt]["total"]), 1)} for dt in SWEEP],
})
R.write()
