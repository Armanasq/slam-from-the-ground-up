"""Chapter 18 lab: the IMU of EuRoC V2_01..03 (ADIS16448 in the VI-Sensor), its noise, its biases, and strapdown drift.

Answerability, worked out before any of the checks below were written (2026-12-17), from the raw signal only:
  the per-sample standard deviation implied by sensor.yaml at 200 Hz is 2.40e-3 rad/s (gyro) and 0.028 m/s^2 (accel);
  half-second windows while the vehicle stands on the ground show 2-70e-3 rad/s and 0.04-1.0 m/s^2, because the
  rotors spin. No window is quiet, so the white-noise density can only be bounded from above. The random-walk lines
  cross the white-noise lines at tau = 3 N / K = 26 s (gyro) and 2 s (accel); the ground windows are 1.5-3 s long and
  in flight the signal is motion, so neither random walk can be resolved. Bias instability cannot either.

Criteria, written before the first run (2026-12-17). Ground windows: from the first ground-truth sample to 0.5 s
before the ground-truth speed first exceeds 0.1 m/s, and from 0.5 s after it last exceeds 0.1 m/s to the last
ground-truth sample; windows shorter than 1 s are skipped and reported.
  U1 units: imu0 sample spacing is 1/rate_hz = 5 ms within 1 us everywhere; on every ground window the mean |a| is
     within 2 % of 9.81 (m/s^2, not g) and the mean |w| is within a factor 2 of the ground-truth gyro-bias norm
     (rad/s; deg/s would be 57 times larger)
  A1 slamkit.imu.allan_deviation on synthetic white noise at the sensor.yaml densities, as long as V2_01: at every tau
     with at least 9 clusters, |AD / (N / sqrt(tau)) - 1| <= 3 x the IEEE 952 relative error 1 / sqrt(2 (n/m - 1))
  A2 the sensor.yaml white-noise density is at or below the measured upper bound: on every ground window and axis,
     AD(tau = 25 ms) >= N_yaml / sqrt(25 ms) (if it fails, the yaml density is larger than this IMU shows)
  A3 in flight the Allan deviation measures motion: AD(tau = 1 s) over the flight exceeds the sensor.yaml model
     sqrt(N^2 / tau + K^2 tau / 3) by at least 10 on every axis
  B1 static gyro bias: on every ground window and axis, |mean(w) - mean(b_g ground truth)| <= 3 u + 7.3e-5 rad/s,
     where u = AD(T_w / 9) / 3 is the standard error of the window mean read off the window's own Allan deviation
     and 7.3e-5 rad/s bounds the Earth's rotation, which the model ignores
  B2 accelerometer bias along gravity: on every ground window, the component of mean(a) - mean(b_a ground truth)
     along the ground-truth up axis R_RB^T z equals 9.81 within 3 u_a + 0.01 (local g) + 0.0017 (a 1.08 deg tilt,
     chapter 01's 95th percentile) m/s^2
  S1 slamkit.imu.strapdown against GTSAM's PreintegratedImuMeasurements + predict, 1 s segments from ground-truth
     states with ground-truth biases: position within 1 mm, velocity within 1 mm/s, rotation within 1e-4 rad
  S2 a gravity sign error: flipping g changes the position after 1 s by g t^2 = 9.81 m within 1e-9 relative
     (exact for this discretisation; hand calculation in the text)
  S3 baseline drift, a prediction from chapter 01's 0.54 deg median attitude disagreement between the IMU and the
     ground truth: the median position error after 1 s of integration from ground-truth states, with ground-truth
     biases, is within a factor 3 of g sin(0.54 deg) t^2 / 2 = 4.6 cm
  D1 uncompensated gyro bias: the extra position error |p(no gyro bias correction) - p(baseline)|, median over
     windows, grows with a log-log slope in [2.7, 3.3] over t = 0.25 to 4 s, and at t = 2 s is within [0.5, 1.5] of
     g |b_g,tilt| t^3 / 6 (eq-drift-gyro), with b_g,tilt the horizontal part of R_WB b_g at the window start
  D2 uncompensated accelerometer bias: the same with slope in [1.8, 2.2] and ratio at 2 s in [0.5, 1.5] of |b_a| t^2 / 2
Replacement registered after the owner's ruling of 2026-12-20 (written that day before its first run; S1 retired by that
ruling and kept in results.json as measured).
  S1r the rotation gap between slamkit.imu.strapdown and GTSAM's PreintegratedImuMeasurements is a first-order
     discretisation difference: slamkit's product of exponentials is exact for a rate held constant over a sample,
     GTSAM 4.2 integrates theta + J_r^-1(theta) w dt in the tangent space (Euler, first order). Held-out data: 1 s
     segments starting 2.5 s after each of S1's (flight start + 3.5 s, every 5 s; S1's segments end 1.5 s before
     them), every sample split into 2 and 4 equal sub-steps (the same piecewise-constant input). For a gap
     e(h) = c h + d h^2 the ratio e(h) / e(h/2) = 2 + (d/c) h, and the second-order term is relative to the first by
     the rotation of one sample, so (d/c) h ~ w_max h; tolerance on every segment |e(h)/e(h/2) - 2| <= 2 w_max h and
     |e(h/2)/e(h/4) - 2| <= w_max h, w_max the segment's largest bias-corrected rate, h = 5 ms (a factor 2 margin on
     the order estimate)
  B1 was ruled retired as well (2026-12-20); no replacement was registered then, because no data held could answer it
     (on every V2 flight window whose ground-truth rate is below its noise the bound was 1.1 to 22 times the bias).
Replacement registered 2026-12-21 after the owner's direction of that day (B1 retired by the ruling of 2026-12-20; the
owner named the data on 2026-12-21; written that day before its first run; B1 stays in results.json as measured).
  B1r the gyro mean on a still window equals the ground-truth gyro bias. Data: EuRoC V1_01_easy and V1_03_difficult,
     which no check of this chapter has read. Windows: b1_premise.still_windows, chosen from the raw Vicon poses and
     the gyro scatter only (the gyro mean minus the bias was not computed): the ground segments tiled into 1 s blocks,
     merged while the change between the first and last 0.1 s Vicon means stays within 3 x its floor in position and
     rotation (floor from Vicon second differences: 0.14-0.28 mm, 0.4-3.0 mrad), T >= 1 s, and the bound below
     <= |b_g| / 3 on every axis so that an uncorrected gyro fails by 3x. The premise run (2026-12-21, ledger.md) gave
     V1_01 0.0-2.0 s and V1_03 103.5-104.5 s (T_req 0.39 and 0.22 s). Criterion, per window and axis:
     |mean(w) - mean(b_g ground truth)| <= 3 u (1 + 3 e) + 3 s_th / T + Omega_earth, u = AD(T/9) / 3 from the window's
     own Allan deviation, e = 1 / sqrt(2 (9 - 1)) = 0.25 the Allan estimate's relative error at 9 clusters, s_th the
     rotation the Vicon cannot rule out over the window (floor sqrt(2/10)). Not measured: the error of the ground-truth
     bias itself (an estimator output; if B1r fails it is the first candidate). Tested first on synthetic windows of
     the same length and per-sample std: bias + white noise must pass, the same signal against a zero bias must fail.
     --smoke: V1_01 only
Run: python chapters/18-imu/validate.py [--smoke]     (--smoke: V2_01 only)
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamkit import datasets, imu, pose

R = Results(__file__)
SEQS = ["V2_01_easy"] if SMOKE else ["V2_01_easy", "V2_02_medium", "V2_03_difficult"]
YAML = {"N_g": 1.6968e-4, "K_g": 1.9393e-5, "N_a": 2.0e-3, "K_a": 3.0e-3}   # imu0/sensor.yaml, same in all three
FS, DT = 200.0, 0.005
G = imu.GRAVITY
UP = np.array([0.0, 0.0, 1.0])
HORIZON = [0.25, 0.5, 1.0, 2.0, 4.0]


def yaml_values(seq):
    """Read the four densities and the rate from imu0/sensor.yaml, so the constants above are checked, not trusted."""
    out = {}
    for line in (datasets.euroc_dir(seq) / "imu0" / "sensor.yaml").read_text().splitlines():
        k = line.split(":")[0].strip()
        if k in ("gyroscope_noise_density", "gyroscope_random_walk", "accelerometer_noise_density",
                 "accelerometer_random_walk", "rate_hz"):
            out[k] = float(line.split(":")[1].split("#")[0])
    return out


def load(seq):
    ti, gyro, acc = datasets.euroc_imu(seq)
    tg, Tg, raw = datasets.euroc_groundtruth(seq)
    speed = np.linalg.norm(raw[:, 8:11], axis=1)
    moving = np.nonzero(speed > 0.1)[0]
    wins = {"start": (tg[0], tg[moving[0]] - 0.5), "end": (tg[moving[-1]] + 0.5, tg[-1])}
    return dict(ti=ti, gyro=gyro, acc=acc, tg=tg, Tg=Tg, raw=raw, wins=wins, flight=(tg[moving[0]], tg[moving[-1]]))


def gt_at(d, t, cols):
    """Ground-truth columns interpolated to times t (the two clocks share a 5 ms grid; interpolation covers gaps)."""
    return np.stack([np.interp(t, d["tg"], d["raw"][:, c]) for c in cols], -1)


rows_u1, rows_a2, rows_a3, rows_b1, rows_b2 = [], [], [], [], []
ad_plot, skipped, bias_pts, ans = {}, [], [], []
for seq in SEQS:
    y = yaml_values(seq)
    assert np.isclose(y["gyroscope_noise_density"], YAML["N_g"]) and np.isclose(y["accelerometer_random_walk"], YAML["K_a"])
    d = load(seq)
    ti = d["ti"]
    step = np.diff(ti)
    rows_u1.append(np.abs(step - 1 / y["rate_hz"]).max())
    for name, (t0, t1) in d["wins"].items():
        if t1 - t0 < 1.0:
            skipped.append(f"{seq} {name} ({t1 - t0:.2f} s)")
            continue
        k = (ti >= t0) & (ti <= t1)
        w, a, tw = d["gyro"][k], d["acc"][k], ti[k]
        Tw = tw[-1] - tw[0]
        bg_gt, ba_gt = gt_at(d, tw, [11, 12, 13]).mean(0), gt_at(d, tw, [14, 15, 16]).mean(0)
        rows_u1.append(("acc", abs(np.linalg.norm(a.mean(0)) / G - 1), "gyro", np.linalg.norm(w.mean(0)) / np.linalg.norm(bg_gt)))
        # A2: Allan deviation at 25 ms against the yaml white-noise line
        tau, adg, _ = imu.allan_deviation(w, FS, m=[1, 5])
        _, ada, _ = imu.allan_deviation(a, FS, m=[1, 5])
        rows_a2.append((seq, name, adg[1] / (YAML["N_g"] / np.sqrt(tau[1])), ada[1] / (YAML["N_a"] / np.sqrt(tau[1])),
                        adg[0] / (YAML["N_g"] / np.sqrt(tau[0])), ada[0] / (YAML["N_a"] / np.sqrt(tau[0]))))
        # B1, B2: static biases; u = standard error of the window mean, from the Allan deviation at T_w / 9
        mu = max(int(len(w) / 9), 1)
        _, adu_g, _ = imu.allan_deviation(w, FS, m=[mu])
        _, adu_a, _ = imu.allan_deviation(a, FS, m=[mu])
        ug, ua = adu_g[0] / 3, adu_a[0] / 3
        bg_imu = w.mean(0)
        # post hoc diagnostic (2026-12-17, after B1 failed in the smoke run; see ledger.md): the mean body rate over
        # the window according to the ground-truth orientation, which B1 assumed to be zero
        j0, j1 = np.searchsorted(d["tg"], [tw[0], tw[-1]])
        j1 = min(j1, len(d["tg"]) - 1)
        w_gt = pose.R_to_rotvec(d["Tg"][j0, :3, :3].T @ d["Tg"][j1, :3, :3]) / (d["tg"][j1] - d["tg"][j0])
        rows_b1.append((seq, name, bg_imu, bg_gt, np.abs(bg_imu - bg_gt), 3 * ug + imu.OMEGA_EARTH, w_gt, Tw))
        Rw = d["Tg"][np.clip(np.searchsorted(d["tg"], tw), 0, len(d["tg"]) - 1), :3, :3]
        up_b = np.einsum("nji,j->ni", Rw, UP).mean(0)
        up_b /= np.linalg.norm(up_b)
        f = a.mean(0) - ba_gt
        along = f @ up_b
        horiz = f - along * up_b
        rows_b2.append((seq, name, along, 3 * ua.max() + 0.01 + G * (1 - np.cos(np.radians(1.08))),
                        np.linalg.norm(horiz), np.degrees(np.arctan2(np.linalg.norm(horiz), along)), ba_gt,
                        a.mean(0) - G * up_b))
        bias_pts.append((seq, name, bg_imu, bg_gt, 3 * ug + imu.OMEGA_EARTH))
        nb = len(w) // 100
        blk = w[:nb * 100].reshape(nb, 100, 3).std(1)
        ans.append((blk.min(), blk.max(), Tw))
        if seq == "V2_01_easy":
            ad_plot[name] = (imu.allan_deviation(w, FS), imu.allan_deviation(a, FS))
    # A3: the whole flight
    k = (ti >= d["flight"][0]) & (ti <= d["flight"][1])
    tau, adg, _ = imu.allan_deviation(d["gyro"][k], FS, m=[200])
    _, ada, _ = imu.allan_deviation(d["acc"][k], FS, m=[200])
    model = lambda N, K, t: np.sqrt(N ** 2 / t + K ** 2 * t / 3)
    rows_a3.append((seq, adg[0] / model(YAML["N_g"], YAML["K_g"], 1.0), ada[0] / model(YAML["N_a"], YAML["K_a"], 1.0)))
    if seq == "V2_01_easy":
        ad_plot["flight"] = (imu.allan_deviation(d["gyro"][k], FS), imu.allan_deviation(d["acc"][k], FS))
        ad_plot["flight_T"] = d["flight"][1] - d["flight"][0]
    # bias wander of the ground truth over the sequence, against the yaml random walk K sqrt(T)
    rb = d["raw"][:, 11:17]
    T_seq = d["tg"][-1] - d["tg"][0]
    R[f"gtwander_{seq[:5]}"] = (np.abs(rb[-1, :3] - rb[0, :3]).max() / (YAML["K_g"] * np.sqrt(T_seq)),
                                np.abs(rb[-1, 3:] - rb[0, 3:]).max() / (YAML["K_a"] * np.sqrt(T_seq)))

# ---- U1 ----
u_dt = max(r for r in rows_u1 if not isinstance(r, tuple))
u_acc = max(r[1] for r in rows_u1 if isinstance(r, tuple))
u_gyr = [r[3] for r in rows_u1 if isinstance(r, tuple)]
R.check("U1 units and rate", u_dt < 1e-6 and u_acc < 0.02 and all(0.5 < r < 2 for r in u_gyr),
        f"max |dt - 5 ms| {u_dt * 1e9:.0f} ns; max | |a|/9.81 - 1 | {u_acc:.4f}; |w|/|b_g| {min(u_gyr):.2f} to {max(u_gyr):.2f}"
        + (f"; skipped windows: {', '.join(skipped)}" if skipped else ""))

# ---- A1: the Allan deviation on synthetic noise of known density ----
rng = np.random.default_rng(18)
n1 = len(datasets.euroc_imu("V2_01_easy")[0])
worst = 0.0
for N in (YAML["N_g"], YAML["N_a"]):
    x = rng.normal(0, imu.white_discrete(N, DT), (n1, 3))
    tau, ad, nc = imu.allan_deviation(x, FS)
    ok = nc >= 9
    z = np.abs(ad[ok] / (N / np.sqrt(tau[ok]))[:, None] - 1) / imu.adev_rel_error(n1, tau[ok] * FS)[:, None]
    worst = max(worst, z.max())
R.check("A1 Allan deviation recovers a known white-noise density", worst <= 3,
        f"largest deviation {worst:.2f} standard errors over tau = 5 ms to {tau[ok][-1]:.1f} s, n = {n1}")
R["a1_worst_sigma"] = f"{worst:.1f}"
R["a1_tau_max_s"] = f"{tau[ok][-1]:.0f}"
R["a1_err_at_tmax_pct"] = f"{100 * imu.adev_rel_error(n1, tau[ok][-1] * FS):.0f}"

# ---- A2, A3 ----
r_g = np.array([r[2] for r in rows_a2]); r_a = np.array([r[3] for r in rows_a2])
R.check("A2 sensor.yaml white noise lies below the measured upper bound", r_g.min() >= 1 and r_a.min() >= 1,
        f"AD(25 ms) / yaml line: gyro {r_g.min():.2f} to {r_g.max():.1f}, accel {r_a.min():.2f} to {r_a.max():.1f}, "
        f"{len(rows_a2)} windows x 3 axes")
R["a2_gyro_min"], R["a2_gyro_med"], R["a2_gyro_max"] = f"{r_g.min():.1f}", f"{np.median(r_g):.1f}", f"{r_g.max():.0f}"
R["a2_acc_min"], R["a2_acc_med"], R["a2_acc_max"] = f"{r_a.min():.1f}", f"{np.median(r_a):.1f}", f"{r_a.max():.0f}"
r0g = np.array([r[4] for r in rows_a2]); r0a = np.array([r[5] for r in rows_a2])
R["a2_gyro_min_5ms"], R["a2_acc_min_5ms"] = f"{r0g.min():.2f}", f"{r0a.min():.2f}"
R["a2_windows"] = len(rows_a2)
a3g = np.array([r[1] for r in rows_a3]); a3a = np.array([r[2] for r in rows_a3])
R.check("A3 in flight the Allan deviation is motion", a3g.min() >= 10 and a3a.min() >= 10,
        f"AD(1 s) / yaml model: gyro {a3g.min():.0f} to {a3g.max():.0f}, accel {a3a.min():.0f} to {a3a.max():.0f}")
R["a3_gyro_min"], R["a3_acc_min"] = f"{a3g.min():.0f}", f"{a3a.min():.0f}"

# ---- B1, B2 ----
b1_ok = all(np.all(r[4] <= r[5]) for r in rows_b1)
b1_ratio = max((r[4] / r[5]).max() for r in rows_b1)
b1_diff = max(r[4].max() for r in rows_b1)
R.check("B1 static gyro bias equals the ground-truth bias", b1_ok,
        f"largest |difference| {b1_diff * 1e3:.2f} mrad/s, largest difference / bound {b1_ratio:.2f}, {len(rows_b1)} windows x 3 axes")
R["b1_max_diff_mrads"], R["b1_max_ratio"] = f"{b1_diff * 1e3:.2f}", f"{b1_ratio:.2f}"
R["b1_bias_norm_mrads"] = f"{1e3 * np.linalg.norm(rows_b1[0][3]):.1f}"
R["b1_bias_norm_degs"] = f"{np.degrees(np.linalg.norm(rows_b1[0][3])):.1f}"
R["b1_bias_v201"] = ", ".join(f"{1e3 * x:.1f}" for x in rows_b1[0][3])
R["b1_imu_v201"] = ", ".join(f"{1e3 * x:.1f}" for x in rows_b1[0][2])
R["b1_bound_v201"] = ", ".join(f"{1e3 * x:.2f}" for x in rows_b1[0][5])
# post hoc diagnostic values (not checks): rotation seen by the ground truth inside the windows, and what is left
res = [r[2] - r[3] - r[6] for r in rows_b1]
R["b1_gt_rot_deg_max"] = f"{max(np.degrees(np.linalg.norm(r[6]) * r[7]) for r in rows_b1):.2f}"
R["b1_gt_rot_deg_min"] = f"{min(np.degrees(np.linalg.norm(r[6]) * r[7]) for r in rows_b1):.2f}"
R["b1_gt_rate_max_mrads"] = f"{1e3 * max(np.abs(r[6]).max() for r in rows_b1):.1f}"
R["b1_resid_max_mrads"] = f"{1e3 * max(np.abs(x).max() for x in res):.2f}"
R["b1_resid_over"] = sum(int(np.sum(np.abs(x) > r[5])) for x, r in zip(res, rows_b1))
R["b1_resid_over_where"] = "; ".join(f"{r[0][:5]} {r[1]} {'xyz'[i]}" for x, r in zip(res, rows_b1) for i in range(3) if abs(x[i]) > r[5][i])
R["b1_resid_y"] = ", ".join(f"{1e3 * x[1]:.2f}" for x in res)
R["b1_resid_pct"] = f"{100 * max(np.abs(x).max() for x in res) / np.linalg.norm(rows_b1[0][3]):.1f}"
R["b1_n"] = 3 * len(rows_b1)
R["b1_over"] = sum(int(np.sum(r[4] > r[5])) for r in rows_b1)
print("DIAG B1 residual after the ground-truth rotation (mrad/s):", [np.round(1e3 * x, 2).tolist() for x in res])

# ---- B1r (registered 2026-12-21 after the owner's direction; docstring) ----
from b1_premise import still_windows


def b1r_test(w, bg, sth, T):
    """B1r on one window: per-axis |mean(w) - bg| against 3 u (1 + 3 e) + 3 s_th / T + Omega_earth."""
    _, adu, _ = imu.allan_deviation(w, FS, m=[max(int(len(w) / 9), 1)])
    bound = 3 * adu[0] / 3 * (1 + 3 * 0.25) + 3 * sth / T + imu.OMEGA_EARTH
    return np.abs(w.mean(0) - bg), bound


rows_b1r, b1r_self = [], True
rng_b = np.random.default_rng(181)
for seq in (["V1_01_easy"] if SMOKE else ["V1_01_easy", "V1_03_difficult"]):
    ti_, gy_, _ = datasets.euroc_imu(seq)
    tg_, _, raw_ = datasets.euroc_groundtruth(seq)
    for wd in [x for x in still_windows(seq, out=lambda *a: None) if x["suitable"]]:
        k = (ti_ >= wd["w0"]) & (ti_ <= wd["w1"])
        w = gy_[k]
        bg = raw_[(tg_ >= wd["w0"]) & (tg_ <= wd["w1"]), 11:14].mean(0)
        # rule 8: the test on synthetic windows with a known outcome, same length and per-sample std
        syn = bg + rng_b.normal(0, 1, w.shape) * w.std(0)
        dp, bp = b1r_test(syn, bg, wd["sth"], wd["T"])
        df, bf = b1r_test(syn, np.zeros(3), wd["sth"], wd["T"])
        b1r_self &= bool(np.all(dp <= bp)) and not bool(np.all(df <= bf))
        diff, bound = b1r_test(w, bg, wd["sth"], wd["T"])
        rows_b1r.append((seq, wd["t_rel"], diff, bound, np.linalg.norm(bg)))
b1r_ratio = max((r[2] / r[3]).max() for r in rows_b1r)
R.check("B1r (registered 2026-12-21 after the owner's direction) gyro mean on still V1 windows equals the ground-truth bias",
        b1r_self and all(np.all(r[2] <= r[3]) for r in rows_b1r),
        "; ".join(f"{r[0][:5]} {r[1][0]:.1f}-{r[1][1]:.1f} s: |diff| {', '.join(f'{1e3 * x:.2f}' for x in r[2])} against "
                  f"{', '.join(f'{1e3 * x:.2f}' for x in r[3])} mrad/s (|b_g| {1e3 * r[4]:.1f})" for r in rows_b1r)
        + f"; largest diff / bound {b1r_ratio:.2f}; self-test {'PASS' if b1r_self else 'FAIL'}")
R["b1r_max_ratio"], R["b1r_n"] = f"{b1r_ratio:.2f}", 3 * len(rows_b1r)
R["b1r_max_diff_mrads"] = f"{1e3 * max(r[2].max() for r in rows_b1r):.2f}"
R["b1r_bound_min_mrads"] = f"{1e3 * min(r[3].min() for r in rows_b1r):.2f}"
R["b1r_bound_pct_bias"] = f"{100 * max((r[3] / r[4]).max() for r in rows_b1r):.0f}"
b2_err = np.array([abs(r[2] - G) for r in rows_b2]); b2_tol = np.array([r[3] for r in rows_b2])
R.check("B2 accelerometer bias along gravity", np.all(b2_err <= b2_tol),
        f"|f_up - 9.81| {b2_err.min():.4f} to {b2_err.max():.4f} m/s^2 against bounds {b2_tol.min():.4f} to {b2_tol.max():.4f}")
R["b2_err_max"], R["b2_tol_min"] = f"{b2_err.max():.3f}", f"{b2_tol.min():.3f}"
hz = np.array([r[4] for r in rows_b2]); hz_deg = np.array([r[5] for r in rows_b2])
R["b2_horiz_min"], R["b2_horiz_max"] = f"{hz.min():.3f}", f"{hz.max():.3f}"
R["b2_horiz_deg_max"] = f"{hz_deg.max():.2f}"
R["ba_gt_norm_min"] = f"{min(np.linalg.norm(r[6]) for r in rows_b2):.3f}"
R["ba_gt_norm_max"] = f"{max(np.linalg.norm(r[6]) for r in rows_b2):.3f}"
R["tilt_of_ba_deg"] = f"{np.degrees(max(np.linalg.norm(r[6]) for r in rows_b2) / G):.2f}"
d01 = load("V2_01_easy")
k = (d01["ti"] >= d01["wins"]["start"][0]) & (d01["ti"] <= d01["wins"]["start"][1])
R["acc_ground_v201"] = ", ".join(f"{x:.2f}" for x in d01["acc"][k].mean(0))
R["acc_ground_norm_v201"] = f"{np.linalg.norm(d01['acc'][k].mean(0)):.2f}"
R["acc_ground_tilt_deg"] = f"{np.degrees(np.arccos(d01['acc'][k].mean(0)[0] / np.linalg.norm(d01['acc'][k].mean(0)))):.0f}"
R["win_start_v201_s"] = f"{d01['wins']['start'][1] - d01['wins']['start'][0]:.1f}"
R["skipped_windows"] = ", ".join(skipped) if skipped else "none"
R["q_std_min_mrads"], R["q_std_max_mrads"] = f"{1e3 * min(x[0] for x in ans):.0f}", f"{1e3 * max(x[1] for x in ans):.0f}"
R["win_len_min_s"], R["win_len_max_s"] = f"{min(x[2] for x in ans):.1f}", f"{max(x[2] for x in ans):.1f}"
R["win_tau_max_s"] = f"{max(x[2] for x in ans) / 9:.1f}"
gw = [R.values.pop(f"gtwander_{s[:5]}") for s in SEQS]
R["gtwander_gyro_max"], R["gtwander_acc_max"] = f"{max(x[0] for x in gw):.2f}", f"{max(x[1] for x in gw):.2f}"

# ---- strapdown windows: every 5 s through the flight, 4 s each ----
starts, segs = [], []
n_h = int(round(HORIZON[-1] * FS))
for seq in SEQS:
    d = load(seq)
    ti = d["ti"]
    for t0 in np.arange(d["flight"][0] + 1.0, d["flight"][1] - HORIZON[-1], 5.0):
        k0 = int(np.searchsorted(ti, t0))
        j = int(np.argmin(np.abs(d["tg"] - ti[k0])))
        if abs(d["tg"][j] - ti[k0]) > 1e-4:
            continue
        tt = ti[k0:k0 + n_h + 1]
        segs.append(dict(seq=seq, R0=d["Tg"][j, :3, :3], p0=d["raw"][j, 1:4], v0=d["raw"][j, 8:11],
                         bg=d["raw"][j, 11:14], ba=d["raw"][j, 14:17], gyro=d["gyro"][k0:k0 + n_h + 1], acc=d["acc"][k0:k0 + n_h + 1],
                         p_gt=gt_at(d, tt, [1, 2, 3]), t=tt - tt[0]))
B = {key: np.stack([s[key] for s in segs]) for key in ("R0", "p0", "v0", "bg", "ba", "gyro", "acc", "p_gt")}
args = (B["R0"], B["v0"], B["p0"], B["gyro"], B["acc"], DT)
Rb, vb, pb = imu.strapdown(*args, bg=B["bg"], ba=B["ba"])
_, _, p_nog = imu.strapdown(*args, bg=np.zeros_like(B["bg"]), ba=B["ba"])
_, _, p_noa = imu.strapdown(*args, bg=B["bg"], ba=np.zeros_like(B["ba"]))
_, _, p_flip = imu.strapdown(*args, bg=B["bg"], ba=B["ba"], g=-G)
hidx = [int(round(h * FS)) for h in HORIZON]
R["n_windows"] = len(segs)

# ---- S1: against GTSAM ----
import gtsam


def gtsam_steps(s, n, rep=1):
    """slamkit.imu.strapdown's centred hold as GTSAM measurements over n intervals: per interval, sample k for dt/2,
    then sample k+1 for dt/2 with its specific force turned to its own stamp first (GTSAM rotates after it adds the
    specific force, so the turn Exp(w dt/2) is applied to the measurement). rep > 1 splits every half into rep equal
    sub-steps of the same rate (the rotation input is unchanged; the specific force is not turned, since only the
    rotation is compared then)."""
    out, h = [], DT / 2 / rep
    for k in range(n):
        a1 = s["acc"][k + 1]
        if rep == 1:
            a1 = imu.so3_exp((s["gyro"][k + 1] - s["bg"]) * DT / 2) @ (a1 - s["ba"]) + s["ba"]
        out += [(s["acc"][k], s["gyro"][k], h)] * rep + [(a1, s["gyro"][k + 1], h)] * rep
    return out


pim_p = gtsam.PreintegrationParams.MakeSharedU(G)
pim_p.setAccelerometerCovariance(np.eye(3) * 1e-6)
pim_p.setGyroscopeCovariance(np.eye(3) * 1e-8)
pim_p.setIntegrationCovariance(np.eye(3) * 1e-8)
e_p = e_v = e_r = 0.0
n1s = int(FS)
for i, s in enumerate(segs):
    pim = gtsam.PreintegratedImuMeasurements(pim_p, gtsam.imuBias.ConstantBias(s["ba"], s["bg"]))
    for a_, w_, h_ in gtsam_steps(s, n1s):
        pim.integrateMeasurement(a_, w_, h_)
    st = pim.predict(gtsam.NavState(gtsam.Rot3(s["R0"]), gtsam.Point3(*s["p0"]), s["v0"]),
                     gtsam.imuBias.ConstantBias(s["ba"], s["bg"]))
    e_p = max(e_p, np.linalg.norm(st.position() - pb[i, n1s]))
    e_v = max(e_v, np.linalg.norm(st.velocity() - vb[i, n1s]))
    e_r = max(e_r, np.linalg.norm(gtsam.Rot3.Logmap(gtsam.Rot3(Rb[i, n1s]).between(st.attitude()))))
R.check("S1 strapdown equals GTSAM", e_p <= 1e-3 and e_v <= 1e-3 and e_r <= 1e-4,
        f"after 1 s, {len(segs)} segments: position {e_p * 1e3:.3g} mm, velocity {e_v * 1e3:.3g} mm/s, rotation {e_r:.2g} rad")
R["s1_pos_mm"], R["s1_rot_rad"] = f"{e_p * 1e3:.2g}", f"{e_r:.1e}"

# ---- post hoc, written on 2026-12-17 after S1 failed in the full run (see ledger.md); not pre-registered ----
# On the five segments with the largest gap: the gap must halve when dt halves (a first-order discretisation
# difference), and slamkit's rotation must equal scipy's product of the same constant-rate rotations.
from scipy.spatial.transform import Rotation
gaps, sc = [], 0.0
for i in np.argsort([-np.linalg.norm(s["gyro"][:n1s] - s["bg"], axis=1).max() for s in segs])[:5]:
    s, gi = segs[i], []
    Rm, _, _ = imu.strapdown(s["R0"], s["v0"], s["p0"], s["gyro"][:n1s + 1], s["acc"][:n1s + 1], DT, bg=s["bg"], ba=s["ba"])
    for rep in (1, 2):          # slamkit's product of exponentials does not change when a held rate is split
        pim = gtsam.PreintegratedImuMeasurements(pim_p, gtsam.imuBias.ConstantBias(s["ba"], s["bg"]))
        for x, y_, h_ in gtsam_steps(s, n1s, rep):
            pim.integrateMeasurement(x, y_, h_)
        st = pim.predict(gtsam.NavState(gtsam.Rot3(s["R0"]), gtsam.Point3(*s["p0"]), s["v0"]),
                         gtsam.imuBias.ConstantBias(s["ba"], s["bg"]))
        gi.append(np.linalg.norm(gtsam.Rot3.Logmap(gtsam.Rot3(Rm[-1]).between(st.attitude()))))
        if rep == 1:
            Rs = Rotation.from_matrix(s["R0"])
            for x in (s["gyro"][:n1s + 1] - s["bg"]) * DT * np.r_[0.5, np.ones(n1s - 1), 0.5][:, None]:
                Rs = Rs * Rotation.from_rotvec(x)                  # the centred cells: dt/2, dt, ..., dt, dt/2
            sc = max(sc, np.linalg.norm((Rs.inv() * Rotation.from_matrix(Rm[-1])).as_rotvec()))
    gaps.append(gi[0] / gi[1])
R.check("PS1 (post hoc) the S1 gap is first order in dt, and slamkit equals scipy's rotation product",
        all(abs(x - 2) < 0.05 for x in gaps) and sc < 1e-12, f"gap ratio dt : dt/2 {min(gaps):.4f} to {max(gaps):.4f}; slamkit vs scipy {sc:.1e} rad")
R["ps1_ratio"] = f"{np.median(gaps):.3f}"
R["ps1_scipy_rad"] = f"{sc:.0e}"

# ---- S1r (registered after the owner's ruling of 2026-12-20; docstring): held-out 1 s segments, 2.5 s after each of
# S1's, the rotation gap to GTSAM at dt, dt/2 and dt/4 ----
def rot_gap(s, rep):
    Rm, _, _ = imu.strapdown(s["R0"], s["v0"], s["p0"], s["gyro"], s["acc"], DT, bg=s["bg"], ba=s["ba"])
    pim = gtsam.PreintegratedImuMeasurements(pim_p, gtsam.imuBias.ConstantBias(s["ba"], s["bg"]))
    for x, y_, h_ in gtsam_steps(s, len(s["gyro"]) - 1, rep):
        pim.integrateMeasurement(x, y_, h_)
    st = pim.predict(gtsam.NavState(gtsam.Rot3(s["R0"]), gtsam.Point3(*s["p0"]), s["v0"]),
                     gtsam.imuBias.ConstantBias(s["ba"], s["bg"]))
    return np.linalg.norm(gtsam.Rot3.Logmap(gtsam.Rot3(Rm[-1]).between(st.attitude())))


s1r = []
for seq in SEQS:
    d = load(seq)
    for t0 in np.arange(d["flight"][0] + 3.5, d["flight"][1] - 1.0, 5.0):
        k0 = int(np.searchsorted(d["ti"], t0))
        j = int(np.argmin(np.abs(d["tg"] - d["ti"][k0])))
        if abs(d["tg"][j] - d["ti"][k0]) > 1e-4:
            continue
        s = dict(R0=d["Tg"][j, :3, :3], p0=d["raw"][j, 1:4], v0=d["raw"][j, 8:11], bg=d["raw"][j, 11:14],
                 ba=d["raw"][j, 14:17], gyro=d["gyro"][k0:k0 + n1s + 1], acc=d["acc"][k0:k0 + n1s + 1])
        g1, g2, g4 = (rot_gap(s, rep) for rep in (1, 2, 4))
        tol = 2 * np.linalg.norm(s["gyro"] - s["bg"], axis=1).max() * DT
        s1r.append((g1 / g2, g2 / g4, tol, g1))
s1r = np.array(s1r)
s1r_ok = np.all(np.abs(s1r[:, 0] - 2) <= s1r[:, 2]) and np.all(np.abs(s1r[:, 1] - 2) <= s1r[:, 2] / 2)
R.check("S1r (registered after the owner's ruling of 2026-12-20) the rotation gap to GTSAM is first order in dt",
        s1r_ok, f"{len(s1r)} held-out segments: gap ratio dt : dt/2 {s1r[:, 0].min():.4f} to {s1r[:, 0].max():.4f}, "
        f"dt/2 : dt/4 {s1r[:, 1].min():.4f} to {s1r[:, 1].max():.4f}; tolerance 2 w_max dt {s1r[:, 2].min():.4f} to "
        f"{s1r[:, 2].max():.4f} (half of it for the second ratio); gap at dt up to {s1r[:, 3].max():.1e} rad")
R["s1r_n"], R["s1r_r1_min"], R["s1r_r1_max"] = len(s1r), f"{s1r[:, 0].min():.4f}", f"{s1r[:, 0].max():.4f}"
R["s1r_r2_min"], R["s1r_r2_max"] = f"{s1r[:, 1].min():.4f}", f"{s1r[:, 1].max():.4f}"
R["s1r_tol_min"], R["s1r_gap_max"] = f"{s1r[:, 2].min():.4f}", f"{s1r[:, 3].max():.1e}"

# ---- S2: gravity sign ----
dflip = np.linalg.norm(p_flip[:, n1s] - pb[:, n1s], axis=1)
rel = np.abs(dflip / (G * 1.0 ** 2) - 1).max()
R.check("S2 gravity sign error moves the position by g t^2", rel < 1e-9, f"{dflip.mean():.6f} m after 1 s, max relative error {rel:.1e}")
R["s2_flip_1s_m"] = f"{dflip.mean():.2f}"
e_flip_1s = np.linalg.norm(p_flip[:, n1s] - B["p_gt"][:, n1s], axis=1)
R["s2_flip_err_1s_m"] = f"{np.median(e_flip_1s):.2f}"

# ---- S3: baseline error ----
e_base = np.linalg.norm(pb - B["p_gt"], axis=2)
pred_s3 = 0.5 * G * np.sin(np.radians(0.54)) * 1.0 ** 2
m_s3 = np.median(e_base[:, n1s])
R.check("S3 baseline drift after 1 s matches chapter 01's attitude disagreement", pred_s3 / 3 <= m_s3 <= 3 * pred_s3,
        f"median {100 * m_s3:.1f} cm against {100 * pred_s3:.1f} cm predicted, {len(segs)} windows")
R["s3_median_1s_cm"], R["s3_pred_cm"] = f"{100 * m_s3:.1f}", f"{100 * pred_s3:.1f}"
R["s3_p90_1s_cm"] = f"{100 * np.percentile(e_base[:, n1s], 90):.1f}"
R["s3_median_4s_m"] = f"{np.median(e_base[:, -1]):.2f}"
ev = pb[:, -1] - B["p_gt"][:, -1]                  # diagnostic: a tilt error puts the drift in the horizontal plane
R["s3_vert_share_4s"] = f"{np.median(np.abs(ev[:, 2]) / np.linalg.norm(ev, axis=1)):.2f}"

# ---- D1, D2: drift laws ----
Hh = np.array(HORIZON)
bg_w = np.einsum("nij,nj->ni", B["R0"], B["bg"])
bg_tilt = np.linalg.norm(bg_w[:, :2], axis=1)
ba_n = np.linalg.norm(B["ba"], axis=1)
dg = np.linalg.norm(p_nog - pb, axis=2)[:, hidx]
da = np.linalg.norm(p_noa - pb, axis=2)[:, hidx]
pg = np.array([imu.drift_prediction(Hh, b, 0)[0] for b in bg_tilt])
pa = np.array([imu.drift_prediction(Hh, 0, b)[1] for b in ba_n])
out = {}
for key, dm, pr, lo, hi in [("D1", dg, pg, 2.7, 3.3), ("D2", da, pa, 1.8, 2.2)]:
    med = np.median(dm, axis=0)
    slope = np.polyfit(np.log(Hh), np.log(med), 1)[0]
    ratio = np.median(dm[:, 3] / pr[:, 3])
    out[key] = (med, slope, ratio)
    what = "uncompensated gyro bias grows as t^3" if key == "D1" else "uncompensated accelerometer bias grows as t^2"
    R.check(f"{key} {what}", lo <= slope <= hi and 0.5 <= ratio <= 1.5,
            f"slope {slope:.2f}, measured / predicted at 2 s {ratio:.2f} (median of {len(dm)} windows)")
R["d1_slope"], R["d1_ratio"] = f"{out['D1'][1]:.2f}", f"{out['D1'][2]:.2f}"
R["d2_slope"], R["d2_ratio"] = f"{out['D2'][1]:.2f}", f"{out['D2'][2]:.2f}"
R["d1_1s_m"], R["d1_2s_m"], R["d1_4s_m"] = (f"{out['D1'][0][2]:.2f}", f"{out['D1'][0][3]:.2f}", f"{out['D1'][0][4]:.1f}")
R["d2_1s_cm"], R["d2_4s_m"] = f"{100 * out['D2'][0][2]:.1f}", f"{out['D2'][0][4]:.2f}"
R["bg_tilt_med_mrads"], R["ba_med"] = f"{1e3 * np.median(bg_tilt):.1f}", f"{np.median(ba_n):.3f}"
R["t_cross_s"] = f"{3 * np.median(ba_n) / (G * np.median(bg_tilt)):.2f}"
R["d1_pred_2s_m"] = f"{imu.drift_prediction(2.0, np.median(bg_tilt), 0)[0]:.2f}"
R["d1_ratio_p10"], R["d1_ratio_p90"] = f"{np.percentile(dg[:, 3] / pg[:, 3], 10):.2f}", f"{np.percentile(dg[:, 3] / pg[:, 3], 90):.2f}"
R["noise_sigma_d_gyro"] = f"{imu.white_discrete(YAML['N_g'], DT):.2e}"
R["noise_sigma_d_acc"] = f"{imu.white_discrete(YAML['N_a'], DT):.3f}"
R["walk_sigma_d_gyro"] = f"{imu.walk_discrete(YAML['K_g'], DT):.2e}"
R["walk_sigma_d_acc"] = f"{imu.walk_discrete(YAML['K_a'], DT):.1e}"
R["cross_gyro_s"] = f"{np.sqrt(3) * YAML['N_g'] / YAML['K_g']:.0f}"
R["cross_acc_s"] = f"{np.sqrt(3) * YAML['N_a'] / YAML['K_a']:.0f}"

# ---- data for the interactive figure, and the reader's comparison ----
R.data("drift", {"t": HORIZON, "gyro_med": out["D1"][0].round(5).tolist(), "acc_med": out["D2"][0].round(5).tolist(),
                 "bg_tilt": float(np.median(bg_tilt)), "ba": float(np.median(ba_n)), "g": G})
for ax_, x in zip("xyz", pb[0, n1s]):              # first V2_01 window, 1 s: exercise.py recomputes these
    R[f"ex_p1s_{ax_}"] = f"{x:.4f}"
R["ex_p1s"] = ", ".join(f"{x:.2f}" for x in pb[0, n1s])
R["ex_gt1s"] = ", ".join(f"{x:.2f}" for x in B["p_gt"][0, n1s])
k = (d01["ti"] >= d01["wins"]["start"][0]) & (d01["ti"] <= d01["wins"]["start"][1])
for j_, m_ in enumerate([1, 5, 20, 200]):
    kk = k if m_ < 200 else (d01["ti"] >= d01["flight"][0]) & (d01["ti"] <= d01["flight"][1])
    _, adx, _ = imu.allan_deviation(d01["gyro"][kk], FS, m=[m_])
    R[f"ex_ad_m{m_}"] = f"{adx[0, 0]:.4e}"

# ---- figures ----
f, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for j, (lab, N, K, unit) in enumerate([("gyroscope", YAML["N_g"], YAML["K_g"], "rad/s"), ("accelerometer", YAML["N_a"], YAML["K_a"], "m/s²")]):
    a_ = ax[j]
    for name, ls in [("start", "-"), ("end", ":")]:
        if name in ad_plot:
            tau, ad, _ = ad_plot[name][j]
            a_.loglog(tau, ad[:, 0], color=C[0], ls=ls, lw=1.2)
            a_.loglog(tau, ad[:, 1:], color=C[0], ls=ls, lw=0.6, alpha=0.6)
            a_.text(tau[-1] * 1.15, ad[-1, 0] * (2.2 if name == "start" else 0.45), f"on the ground\n({name})",
                    color=C[0], fontsize=8, va="center")
    tau, ad, _ = ad_plot["flight"][j]
    a_.loglog(tau, ad, color=C[1], lw=1.0, ls="--")
    a_.text(tau[-1] * 1.1, ad[-1].max(), "in flight", color=C[1], fontsize=8, va="center")
    tt = np.logspace(np.log10(0.005), np.log10(100), 50)
    a_.loglog(tt, N / np.sqrt(tt), color=REF, lw=1.0, ls="-.")
    a_.loglog(tt, K * np.sqrt(tt / 3), color=REF, lw=1.0, ls=(0, (1, 2)))
    a_.text(0.006, N / np.sqrt(0.006) * 0.45, "sensor.yaml\nwhite noise", color=REF, fontsize=8)
    a_.text(40, K * np.sqrt(40 / 3) * 0.12, "sensor.yaml\nrandom walk", color=REF, fontsize=8, ha="center")
    a_.axvspan(ad_plot["flight_T"] / 9, 100, color="#e5e5e5", alpha=0.6, lw=0)
    a_.set_xlabel("averaging time τ (s)")
    a_.set_ylabel(f"Allan deviation ({unit})")
    a_.set_title(f"{lab}, V2_01 (x axis bold)")
    a_.set_xlim(0.004, 200)
R.fig(f, "allan")

f, ax = plt.subplots(figsize=(6.5, 3.4))
off = {"start": -0.12, "end": 0.12}
for i, (seq, name, bi, bgt, bound) in enumerate(bias_pts):
    for axis in range(3):
        xpos = axis + off[name] + 0.03 * SEQS.index(seq)
        ax.errorbar(xpos, 1e3 * (bi[axis] - bgt[axis]), yerr=1e3 * bound[axis], fmt="o" if name == "start" else "s",
                    color=C[0] if name == "start" else C[1], ms=3.5, capsize=2, lw=0.8)
ax.axhline(0, color=REF, lw=0.8)
ax.set_xticks([0, 1, 2], ["x", "y", "z"])
ax.set_xlabel("gyroscope axis")
ax.set_ylabel("IMU mean − ground-truth bias\n(mrad/s)")
ax.text(0.02, 0.04, "circles: before take-off\nsquares: after landing\nbars: pre-registered bound",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=REF)
R.fig(f, "gyro-bias")

f, ax = plt.subplots(figsize=(6.8, 3.8))
tt = np.linspace(0.2, 4.2, 50)
ax.loglog(Hh, out["D1"][0], "o", color=C[0], ms=5)
ax.loglog(tt, imu.drift_prediction(tt, np.median(bg_tilt), 0)[0], color=C[0], lw=1.2)
ax.text(4.3, out["D1"][0][-1], "gyro bias left in\n(t³)", color=C[0], fontsize=8, va="center")
ax.loglog(Hh, out["D2"][0], "s", color=C[1], ms=5)
ax.loglog(tt, imu.drift_prediction(tt, 0, np.median(ba_n))[1], color=C[1], lw=1.2, ls="--")
ax.text(4.3, out["D2"][0][-1] * 0.45, "accelerometer bias\nleft in (t²)", color=C[1], fontsize=8, va="center")
ax.loglog(Hh, np.median(e_base[:, hidx], axis=0), "^", color=REF, ms=5)
ax.text(4.3, np.median(e_base[:, -1]) * 1.9, "both biases removed\n(error against ground truth)", color=REF, fontsize=8, va="center")
ax.set_xlim(0.2, 12)
ax.set_xlabel("integration time t (s)")
ax.set_ylabel("position error (m)")
R.fig(f, "drift")

f, ax = plt.subplots(figsize=(6.5, 3.2))
tq = segs[0]["t"][:n1s + 1]
ax.plot(tq, B["p_gt"][0, :n1s + 1, 2], color=REF, lw=2.2)
ax.plot(tq, pb[0, :n1s + 1, 2], color=C[0], lw=1.2, ls="--")
ax.plot(tq, p_flip[0, :n1s + 1, 2], color=C[1], lw=1.4)
ax.text(1.02, B["p_gt"][0, n1s, 2], "ground truth and\ncorrect sign (overlap)", fontsize=8, va="center")
ax.text(1.02, p_flip[0, n1s, 2], "gravity sign flipped", color=C[1], fontsize=8, va="center")
ax.set_xlim(0, 1.45)
ax.set_xlabel("time from window start (s)")
ax.set_ylabel("height z (m)")
R.fig(f, "gravity-sign")

f, ax = plt.subplots(figsize=(6.5, 3.4))           # static version of the interactive figure, for the PDF
for bgv, bav, ls in [(np.median(bg_tilt), np.median(ba_n), "-"), (0.01, 0.05, "--"), (0.001, 0.01, ":")]:
    gp, ap = imu.drift_prediction(tt, bgv, bav)
    ax.loglog(tt, gp + ap, color=C[0], ls=ls, lw=1.2)
    ax.text(4.3, gp[-1] + ap[-1], f"b_g {1e3 * bgv:.0f} mrad/s, b_a {bav:.2f} m/s²", fontsize=8, va="center")
ax.set_xlim(0.2, 20)
ax.set_xlabel("integration time t (s)")
ax.set_ylabel("predicted position error (m)")
R.fig(f, "drift-static")
R.write()
