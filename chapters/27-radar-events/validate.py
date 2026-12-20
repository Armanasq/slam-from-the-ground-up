"""Chapter 27 lab: Doppler ego-velocity from simulated radar on KITTI 00, and events from EuRoC frames.

Criteria, written before the first run (2026-12-17):
  R1 no static return aliases: the largest ground-truth radial speed of a static target, |u . v_gt|, stays below
     vmax = lambda / (4 T) (Handbook eq. 9.5 and p. 272) on every frame used
  R2 Doppler RANSAC + least squares against the ground-truth velocity of the Velodyne origin (central differences of
     KITTI poses and times): median 3D error below 0.05 m/s, and plain least squares on all returns has a median
     error at least 5 times larger
  R3 the first-order covariance (eq-doppler-cov) predicts the error: over 20 noise draws per frame, the mean
     normalised error squared e' P^-1 e lies in [2.6, 3.4] (expected 3 for three components)
  R4 RANSAC rejects movers: of the injected mover returns whose own radial speed exceeds 1.0 m/s, at least 99 %
     are outside the consensus set
  R5 yaw rate from one radar, with zero lateral velocity at the rotation centre: the lever arm r_x and the mounting
     yaw psi are fitted on ground truth (v_y = r_x w_z + psi v_x); the RMS error of w = (v_y - psi v_x) / r_x from the
     radar velocity is within a factor 1.5 of the prediction sqrt(mean var(v_y - psi v_x) + s_res^2) / |r_x|, where
     s_res is the RMS residual of the ground-truth fit
  E1 hand case: a pixel whose log intensity rises by 0.55 and falls back to 0.05 above its start, C = 0.2, gives
     events +1, +1, -1 at t = 0.2/0.55, 0.4/0.55 and 1 + 0.35/0.5 frame intervals
  E2 on the EuRoC window, every pixel keeps |L_last - L_first - C sum(p)| < C (the reference never lags by C)
  E3 frame rate: the event count from the same window at 20, 10 and 5 Hz input strictly decreases (the total
     variation of a piecewise-linear path cannot grow when samples are dropped)
  E4 (consistency) the interactive figure's formula, floor(|dL| / C) with dL stored to 1e-3, gives the generator's
     count for its frame pair within 1 % at every C on its grid
Registered after the owner's ruling of 2026-12-20 (R2 retired; derivation at the code):
  R2r on frames 3 + 5 n of KITTI 00 with noise seeds [k, 20261220]: median |v_rs - v_gt| at most the 99th percentile
      of 2000 Monte Carlo medians drawn from each frame's eq-doppler-cov covariance
Added after the smoke run failed (labelled post hoc in the output, see ledger.md):
  P3 the R3 statistic on the same scans with the injected movers and ghosts left out
Run: python chapters/27-radar-events/validate.py [--smoke]
"""
import os
import sys
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # 3x3 solves: threads only add overhead
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C as COL, REF, SMOKE, Results, plt
from slamkit import datasets, exotic as ex

R = Results(__file__)
cfg = ex.RADAR
R["lambda_mm"] = f"{1000 * ex.LAMBDA:.2f}"
R["vmax_ms"] = f"{cfg['vmax']:.1f}"
R["sig_vr_ms"] = f"{cfg['sig_vr']:.2f}"
R["bin_ms"] = f"{cfg['sig_vr'] * np.sqrt(12):.2f}"
R["sig_az_deg"], R["sig_el_deg"] = f"{np.degrees(cfg['sig_az']):.2f}", f"{np.degrees(cfg['sig_el']):.2f}"
R["n_returns"] = cfg["n"]

# ================= radar on KITTI 00 =================
T, t = datasets.kitti_poses("00"), datasets.kitti_times("00")
TV = T @ datasets.kitti_calib("00")["T_cam0_velo"]          # Velodyne poses in the KITTI world frame
step, draws = (100, 20) if SMOKE else (5, 20)
frames = np.arange(step, len(T) - 1, step)
cfg_clean = dict(cfg, p_outlier=0.0, n_movers=0)
cfg_ang = dict(cfg_clean, sig_vr=1e-6)
rows = []
for k in frames:
    v_gt, w_gt = ex.body_rates(TV, t, k)
    P = datasets.kitti_velodyne(int(k))[:, :3].astype(float)
    rr = np.linalg.norm(P, axis=1)
    Pf = P[(np.abs(np.arctan2(P[:, 1], P[:, 0])) < cfg["fov_az"]) & (np.abs(np.arcsin(P[:, 2] / rr)) < cfg["fov_el"])
           & (rr > cfg["r_min"]) & (rr < cfg["r_max"])]     # the same filter radar_scan applies; done once per frame
    rng = np.random.default_rng(int(k))
    s = ex.radar_scan(Pf, v_gt, rng)
    u = ex.unit_rays(s["az"], s["el"])
    v_ls = ex.doppler_ls(u, s["vr"])
    v_rs, inl = ex.doppler_ransac(u, s["vr"], 0.5, 100, rng)
    Pc = ex.doppler_cov(s["az"][inl], s["el"][inl], v_rs)
    u2 = u[:, :2] / np.linalg.norm(u[:, :2], axis=1, keepdims=True)   # a 2+1D radar: elevation not measured
    v_2d, _ = ex.doppler_ransac(u2, s["vr"], 0.5, 100, rng)
    u_true = Pf / np.linalg.norm(Pf, axis=1, keepdims=True)
    nees, nees_c, ez_c, ez_a = [], [], [], []
    for m in range(draws):
        rm = np.random.default_rng([int(k), m + 1])
        sm = ex.radar_scan(Pf, v_gt, rm)
        vm, im = ex.doppler_ransac(ex.unit_rays(sm["az"], sm["el"]), sm["vr"], 0.5, 100, rm)
        e = vm - v_gt
        nees.append(e @ np.linalg.solve(ex.doppler_cov(sm["az"][im], sm["el"][im], vm), e))
    # post hoc (2026-12-17, after R2 and R3 failed in the smoke run; ledger.md): the same draws without the injected
    # movers and ghosts, and without Doppler noise as well, to separate contamination from the covariance model
    for m in range(5):
        for c2, out in [(cfg_clean, "c"), (cfg_ang, "a")]:
            rm = np.random.default_rng([int(k), m + 1])
            sm = ex.radar_scan(Pf, v_gt, rm, c2)
            vm, im = ex.doppler_ransac(ex.unit_rays(sm["az"], sm["el"]), sm["vr"], 0.5, 100, rm)
            e = vm - v_gt
            if out == "c":
                nees_c.append(e @ np.linalg.solve(ex.doppler_cov(sm["az"][im], sm["el"][im], vm, c2), e)); ez_c.append(e[2])
            else:
                ez_a.append(e[2])
    own = np.abs(s["vr_own"])
    rows.append(dict(k=k, v_gt=v_gt, w_gt=w_gt, v_ls=v_ls, v_rs=v_rs, cov=Pc, v_2d=v_2d, nees=nees,
                     nees_c=nees_c, ez_c=ez_c, ez_a=ez_a,
                     n=len(u), n_inl=inl.sum(), max_static=np.abs(u_true @ v_gt).max(),
                     mov_fast=(s["label"] == 1) & (own > 1.0), inl=inl, el=s["el"], scan=s))
    if k == frames[len(frames) // 2]:
        P_fig = P[::6]
        R["velo_pts"] = len(P)

V = np.array([r["v_gt"] for r in rows]); W = np.array([r["w_gt"] for r in rows])
Vrs = np.array([r["v_rs"] for r in rows]); Vls = np.array([r["v_ls"] for r in rows])
e_rs, e_ls = np.linalg.norm(Vrs - V, axis=1), np.linalg.norm(Vls - V, axis=1)
max_static = max(r["max_static"] for r in rows)
R.check("R1 no static return aliases", max_static < cfg["vmax"], f"largest static |vr| {max_static:.2f} m/s, vmax {cfg['vmax']:.2f} m/s")
R.check("R2 Doppler velocity against KITTI ground truth", np.median(e_rs) < 0.05 and np.median(e_ls) >= 5 * np.median(e_rs),
        f"median error RANSAC {np.median(e_rs):.4f} m/s, plain LS {np.median(e_ls):.3f} m/s, {len(rows)} frames")
nees = np.concatenate([r["nees"] for r in rows])
R.check("R3 covariance predicts the error", 2.6 <= nees.mean() <= 3.4, f"mean NEES {nees.mean():.2f} over {len(nees)} draws")
mf = np.concatenate([r["mov_fast"] for r in rows]); mi = np.concatenate([r["inl"] for r in rows])
rej = 1 - mi[mf].mean()
R.check("R4 movers rejected", rej >= 0.99, f"{rej:.4f} of {mf.sum()} fast mover returns rejected")
nc = np.concatenate([r["nees_c"] for r in rows])
R.check("P3 (post hoc) without injected movers and ghosts the covariance predicts the error", 2.6 <= nc.mean() <= 3.4,
        f"mean NEES {nc.mean():.2f} over {len(nc)} draws")
R["nees_clean"] = f"{nc.mean():.2f}"
R["ez_clean_ms"] = f"{np.mean(np.concatenate([r['ez_c'] for r in rows])):.4f}"
R["ez_ang_ms"] = f"{np.mean(np.concatenate([r['ez_a'] for r in rows])):.4f}"
R["frames_radar"], R["step"] = len(rows), int(step)
R["speed_med_ms"], R["speed_max_ms"] = f"{np.median(np.linalg.norm(V, axis=1)):.1f}", f"{np.linalg.norm(V, axis=1).max():.1f}"
R["max_static_ms"] = f"{max_static:.1f}"
R["err_rs_med_ms"], R["err_ls_med_ms"] = f"{np.median(e_rs):.4f}", f"{np.median(e_ls):.3f}"
R["err_rs_p95_ms"], R["err_ls_p95_ms"] = f"{np.percentile(e_rs, 95):.4f}", f"{np.percentile(e_ls, 95):.2f}"
R["nees_mean"], R["nees_n"] = f"{nees.mean():.2f}", len(nees)
R["mover_reject"], R["mover_n"] = f"{100 * rej:.2f}", int(mf.sum())
R["inlier_med"] = int(np.median([r["n_inl"] for r in rows]))
sd = np.sqrt(np.array([np.diag(r["cov"]) for r in rows]))
R["sd_x_ms"], R["sd_y_ms"], R["sd_z_ms"] = (f"{np.median(sd[:, i]):.4f}" for i in range(3))
err_ax = np.abs(Vrs - V)
R["err_x_ms"], R["err_y_ms"], R["err_z_ms"] = (f"{np.median(err_ax[:, i]):.4f}" for i in range(3))
# a 2+1D radar reads elevated returns as if they lay in the plane
V2 = np.array([r["v_2d"] for r in rows])
fast = V[:, 0] > 2.0
bias2 = V2[fast, 0] / V[fast, 0] - 1
cosel = np.array([np.mean(np.cos(r["el"][r["inl"]])) for r in rows])[fast]
R["bias2d_pct"], R["cos_el_pct"] = f"{100 * np.median(bias2):.2f}", f"{100 * np.median(cosel - 1):.2f}"
# exercise subset: every 50th frame
ex_sel = np.array([r["k"] % 50 == 0 for r in rows])
if ex_sel.any():
    R["ex_frames"] = int(ex_sel.sum())
    R["ex_err_rs_med_ms"] = f"{np.median(e_rs[ex_sel]):.6f}"
    R["ex_err_ls_med_ms"] = f"{np.median(e_ls[ex_sel]):.6f}"

# ---- R2r (registered after the owner's ruling of 2026-12-20) ----
# R2 was retired: its 0.05 m/s bound was a guess below the 0.068 m/s vertical floor the returns' geometry allows.
# Claim: the RANSAC velocity is as accurate as the scan geometry allows. Bound, derived from eq-doppler-cov: for each
# frame, P_k = doppler_cov on that frame's consensus set is the first-order covariance of its error. The statistic is
# the median over frames of |v_rs - v_gt|; under the model it is the median of one draw from N(0, P_k) per frame, so
# NB2 = 2000 seeded Monte Carlo replicas of that median give its distribution, and the check passes if the measured
# median is at most the replicas' 99th percentile (one-sided: a 1 % false-failure rate if the model holds). Held-out
# data, declared before the run: frames 3 + 5 n of KITTI 00 (R2 used multiples of 5; smoke and full run alike, since
# with 45 frames the median cannot resolve a factor 1.5, ledger.md) and noise seeds [k, 20261220], which no earlier run drew. The same simulation (movers and ghosts included),
# filter, RANSAC gate and iterations as R2. Rule 8: the statistic on errors drawn from the model itself must pass, and
# on those errors scaled by 1.5 must fail (asserted). The model leaves out what R3 found (slow movers inside the gate,
# the errors-in-variables bias), so R2r can fail for those reasons; it is not adjusted for them.
NB2 = 2000
fr2 = np.arange(3, len(T) - 1, 5)                  # the same in the smoke run: frames are samples of the statistic
e2, P2 = [], []
for k in fr2:
    v_gt, _ = ex.body_rates(TV, t, k)
    P = datasets.kitti_velodyne(int(k))[:, :3].astype(float)
    rr = np.linalg.norm(P, axis=1)
    Pf = P[(np.abs(np.arctan2(P[:, 1], P[:, 0])) < cfg["fov_az"]) & (np.abs(np.arcsin(P[:, 2] / rr)) < cfg["fov_el"])
           & (rr > cfg["r_min"]) & (rr < cfg["r_max"])]
    rng = np.random.default_rng([int(k), 20261220])
    s2 = ex.radar_scan(Pf, v_gt, rng)
    v2r, in2 = ex.doppler_ransac(ex.unit_rays(s2["az"], s2["el"]), s2["vr"], 0.5, 100, rng)
    e2.append(np.linalg.norm(v2r - v_gt))
    P2.append(ex.doppler_cov(s2["az"][in2], s2["el"][in2], v2r))
e2, P2 = np.array(e2), np.array(P2)
L2 = np.linalg.cholesky(P2)
g2 = np.random.default_rng(20261220)


def model_errors():
    return np.linalg.norm(np.einsum("kij,kj->ki", L2, g2.normal(size=(len(P2), 3))), axis=1)


med_mc = np.array([np.median(model_errors()) for _ in range(NB2)])
p99 = float(np.percentile(med_mc, 99))
_ok = model_errors()
assert np.median(_ok) <= p99, "R2r self-test: errors drawn from the model must pass"
assert np.median(1.5 * _ok) > p99, "R2r self-test: errors 1.5 times the model must fail"
R.check("R2r Doppler velocity error within the geometric floor of eq-doppler-cov, held-out frames and seeds "
        "(registered after the owner's ruling of 2026-12-20)", np.median(e2) <= p99,
        f"median error {np.median(e2):.4f} m/s over {len(e2)} frames; model median {np.median(med_mc):.4f} m/s, "
        f"99th percentile {p99:.4f} m/s")
R["r2r_med_ms"], R["r2r_model_ms"], R["r2r_p99_ms"] = f"{np.median(e2):.4f}", f"{np.median(med_mc):.4f}", f"{p99:.4f}"
R["r2r_frames"], R["r2r_ratio"] = len(e2), f"{np.median(e2) / np.median(med_mc):.2f}"

# ---- yaw rate from a single radar ----
A = np.column_stack([W[:, 2], V[:, 0]])
(r_x, psi), *_ = np.linalg.lstsq(A, V[:, 1], rcond=None)
s_res = np.sqrt(np.mean((V[:, 1] - A @ [r_x, psi]) ** 2))
w_rad = (Vrs[:, 1] - psi * Vrs[:, 0]) / r_x
g = np.array([-psi, 1.0, 0.0])
var_lat = np.array([g @ r["cov"] @ g for r in rows])
pred = np.sqrt(var_lat.mean() + s_res ** 2) / abs(r_x)
rms_w = np.sqrt(np.mean((w_rad - W[:, 2]) ** 2))
R.check("R5 yaw rate from one radar matches its prediction", pred / 1.5 <= rms_w <= 1.5 * pred,
        f"RMS {np.degrees(rms_w):.2f} deg/s, predicted {np.degrees(pred):.2f} deg/s, r_x {r_x:.3f} m, psi {np.degrees(psi):.2f} deg")
R["r_x_m"], R["psi_deg"], R["s_res_ms"] = f"{r_x:.2f}", f"{np.degrees(psi):.2f}", f"{s_res:.3f}"
R["r_x_se_m"] = f"{s_res * np.sqrt(np.linalg.inv(A.T @ A)[0, 0]):.2f}"
R["yaw_pred_2m_degs"] = f"{np.degrees(np.sqrt(var_lat.mean() + s_res ** 2) / 2.0):.1f}"
R["yaw_rms_degs"], R["yaw_pred_degs"] = f"{np.degrees(rms_w):.1f}", f"{np.degrees(pred):.1f}"
R["yaw_pred_noslip_degs"] = f"{np.degrees(np.sqrt(var_lat.mean()) / abs(r_x)):.1f}"
R["yaw_gt_p95_degs"] = f"{np.degrees(np.percentile(np.abs(W[:, 2]), 95)):.1f}"

# ================= events on EuRoC V2_01 cam0 =================
cam = datasets.euroc_dir() / "cam0"
names = np.loadtxt(cam / "data.csv", delimiter=",", comments="#", dtype=str)
tc = names[:, 0].astype(np.int64) * 1e-9
ti, gyro, _ = datasets.euroc_imu()
gn = np.interp(tc, ti, np.linalg.norm(gyro, axis=1))
nwin = 13 if SMOKE else 41                                  # 0.6 s or 2.0 s at 20 Hz; both divisible-by-4 spans
roll = np.convolve(gn, np.ones(nwin) / nwin, "valid")
i0 = int(np.argmax(roll))                                   # the window with the fastest mean rotation
idx = np.arange(i0, i0 + nwin)
frames_img = np.array([cv2.imread(str(cam / "data" / names[i, 1].strip()), cv2.IMREAD_GRAYSCALE) for i in idx])
assert frames_img.ndim == 3 and frames_img.shape[1:] == (480, 752), frames_img.shape
L = ex.lin_log(frames_img)
tw = tc[idx] - tc[idx][0]
R["win_start_s"], R["win_len_s"] = f"{tc[i0] - tc[0]:.1f}", f"{tw[-1]:.2f}"
R["win_gyro_rads"] = f"{roll[i0]:.2f}"

# E1 hand case
I = 100.0 * np.exp(np.array([0.0, 0.55, 0.05])).reshape(3, 1, 1)
_, _, th, ph, _ = ex.events_from_frames(np.log(I), np.array([0.0, 1.0, 2.0]), 0.2)
R.check("E1 generator hand case", list(ph) == [1, 1, -1] and np.allclose(th, [0.2 / 0.55, 0.4 / 0.55, 1.7]),
        f"polarities {list(ph)}, times {np.round(th, 4).tolist()}")

C0 = 0.2
x, y, te, p, Lref = ex.events_from_frames(L, tw, C0)
S = np.zeros(L.shape[1:]); np.add.at(S, (y, x), p)
lag = np.abs(L[-1] - L[0] - C0 * S)
R.check("E2 reference stays within C", lag.max() < C0, f"max |L_last - L_first - C sum p| {lag.max():.4f} for C = {C0}")
counts_rate = {}
for sub, hz in [(1, 20), (2, 10), (4, 5)]:
    counts_rate[hz] = len(ex.events_from_frames(L[::sub], tw[::sub], C0)[0])
R.check("E3 fewer frames, fewer events", counts_rate[20] > counts_rate[10] > counts_rate[5],
        f"events at 20, 10, 5 Hz: {counts_rate[20]}, {counts_rate[10]}, {counts_rate[5]}")
R["ev_n"], R["ev_rate_mps"] = len(x), f"{len(x) / tw[-1] / 1e6:.2f}"
R["px_rate_mps"] = f"{752 * 480 * 20 / 1e6:.1f}"
R["ev_n10"], R["ev_n5"] = counts_rate[10], counts_rate[5]
R["ev_lost10_pct"] = f"{100 * (1 - counts_rate[10] / counts_rate[20]):.1f}"
R["ev_lost5_pct"] = f"{100 * (1 - counts_rate[5] / counts_rate[20]):.1f}"
fired = np.zeros(L.shape[1:], bool); fired[y, x] = True
R["ev_active_pct"] = f"{100 * fired.mean():.1f}"
R["ev_pos_pct"] = f"{100 * (p > 0).mean():.1f}"

# what latency the model buys: time for L to move by C at the rate seen between two frames
dL = np.abs(np.diff(L, axis=0)).ravel()
dt_f = np.median(np.diff(tw))
changing = dL >= 0.05
lat = C0 * dt_f / dL[changing]
R["lat_med_ms"] = f"{1000 * np.median(lat):.0f}"
R["lat_faster_pct"] = f"{100 * np.mean(lat < dt_f / 2):.0f}"
R["lat_changing_pct"] = f"{100 * changing.mean():.1f}"
R["frame_dt_ms"] = f"{1000 * dt_f:.0f}"

Cs = np.round(np.arange(0.05, 0.601, 0.05), 2)
counts_C = [len(ex.events_from_frames(L, tw, c)[0]) for c in Cs]
R["ev_n_c01"], R["ev_n_c04"] = counts_C[1], counts_C[7]
R["ev_ratio_c01_c04"] = f"{counts_C[1] / counts_C[7]:.1f}"

# the frame pair for the interactive figure: middle of the window, central 300 x 200 crop
km = nwin // 2
y0, x0 = 140, 226
pair = L[km:km + 2, y0:y0 + 200, x0:x0 + 300]
dq = np.round((pair[1] - pair[0]) * 1000).astype(int)
worst = 0.0
for c in Cs:
    n_js = np.floor(np.abs(dq) / 1000 / c + 1e-9).sum()
    n_py = len(ex.events_from_frames(pair, tw[km:km + 2], c)[0])
    worst = max(worst, abs(n_js - n_py) / max(n_py, 1))
R.check("E4 (consistency) interactive formula equals the generator", worst < 0.01, f"largest relative difference {worst:.4f}")
R.data("events", dict(w=300, h=200, dL=dq.ravel().tolist(), Cs=Cs.tolist(), counts=counts_C,
                      window_s=float(tw[-1]), pair_dt=float(tw[km + 1] - tw[km])))

# ================= figures =================
r0 = rows[len(rows) // 2]
s0 = r0["scan"]
f, ax = plt.subplots(figsize=(7.0, 5.2))
Pv = P_fig
ax.scatter(-Pv[:, 1], Pv[:, 0], s=0.3, color="#bbbbbb", lw=0)
xy = np.column_stack([s0["r"] * np.cos(s0["el"]) * np.cos(s0["az"]), s0["r"] * np.cos(s0["el"]) * np.sin(s0["az"])])
for lab, mk, col, name in [(0, "o", COL[0], "static return"), (1, "^", COL[1], "moving object (injected)"), (2, "x", REF, "ghost Doppler (injected)")]:
    m = s0["label"] == lab
    ax.scatter(-xy[m, 1], xy[m, 0], s=14 if lab else 6, marker=mk, color=col, label=name, lw=0.8 if lab == 2 else 0)
m_out = ~r0["inl"]
ax.scatter(-xy[m_out, 1], xy[m_out, 0], s=60, facecolors="none", edgecolors=REF, lw=0.6, label="rejected by RANSAC")
for sgn in (-1, 1):
    a = sgn * cfg["fov_az"]
    ax.plot([0, -42 * np.sin(a)], [0, 42 * np.cos(a)], color=REF, ls="--", lw=0.8)
ax.set_xlim(-45, 45); ax.set_ylim(-5, 45); ax.set_aspect("equal")
ax.set_xlabel("left (m)"); ax.set_ylabel("forward (m)")
ax.set_xticks([-40, -20, 0, 20, 40]); ax.set_xticklabels(["40", "20", "0", "-20", "-40"])
ax.legend(loc="lower left", fontsize=8, markerscale=1.5)
ax.set_title(f"KITTI 00 frame {r0['k']}: LiDAR points (grey) and simulated radar returns")
R.fig(f, "radar-scene")

tt = t[frames]
f, ax = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
ax[0].plot(tt, V[:, 0], color=REF, lw=2.2, label="ground truth, from poses")
ax[0].plot(tt, Vrs[:, 0], color=COL[0], lw=1.0, ls="--", label="Doppler, RANSAC + least squares")
ax[0].set_ylabel("forward velocity (m/s)"); ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
ax[1].semilogy(tt, e_ls, color=COL[1], lw=0.9, label="plain least squares, all returns")
ax[1].semilogy(tt, e_rs, color=COL[0], lw=0.9, label="RANSAC + least squares")
ax[1].semilogy(tt, np.sqrt(np.array([np.trace(r["cov"]) for r in rows])), color=REF, lw=1.0, ls=":", label="predicted RMS, eq. doppler-cov")
ax[1].set_ylabel("3D velocity error (m/s)"); ax[1].set_xlabel("time (s)"); ax[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, ncol=3)
R.fig(f, "radar-velocity")

f, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
wd = np.degrees(W[:, 2])
ax[0].scatter(wd, V[:, 1], s=4, color=COL[0], lw=0)
ww = np.linspace(wd.min(), wd.max(), 2)
ax[0].plot(ww, r_x * np.radians(ww), color=REF, lw=1.2, ls="--")
ax[0].text(0.05, 0.9, f"slope r_x = {r_x:.2f} m", transform=ax[0].transAxes, fontsize=9)
ax[0].set_xlabel("yaw rate, ground truth (deg/s)"); ax[0].set_ylabel("lateral velocity of\nthe Velodyne (m/s)")
ax[1].plot(tt, np.degrees(w_rad), color=COL[1], lw=0.8, label="from radar velocity and r_x")
ax[1].plot(tt, wd, color=REF, lw=1.6, label="ground truth")
ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("yaw rate (deg/s)"); ax[1].legend(loc="lower left", fontsize=8)
R.fig(f, "radar-yaw")

f, ax = plt.subplots(2, 2, figsize=(7.4, 5.4))
crop = (slice(y0, y0 + 200), slice(x0, x0 + 300))
ax[0, 0].imshow(frames_img[km][crop], cmap="gray", vmin=0, vmax=255)
ax[0, 0].set_title(f"cam0 frame, t = {tw[km]:.2f} s in the window")
d1 = pair[1] - pair[0]
for a, c in zip([ax[0, 1], ax[1, 0], ax[1, 1]], [0.1, 0.2, 0.4]):
    img = np.floor(np.abs(d1) / c + 1e-9) * np.sign(d1)  # same tie tolerance as the generator
    a.imshow(img, cmap="RdBu_r", vmin=-3, vmax=3)
    a.set_title(f"C = {c}: {int(np.abs(img).sum())} events (red +, blue -)")
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
R.fig(f, "event-images")

f, ax = plt.subplots(1, 3, figsize=(11, 3.3), layout="constrained")
ax[0].plot(Cs, np.array(counts_C) / 1e3, color=COL[0], marker="o", ms=3)
ax[0].set_xlabel("contrast threshold C"); ax[0].set_ylabel("events in the window (thousands)")
ax[1].bar(["20 Hz", "10 Hz", "5 Hz"], [counts_rate[h] / 1e3 for h in (20, 10, 5)], color=[COL[0], COL[2], COL[3]])
ax[1].set_ylabel("events, C = 0.2 (thousands)"); ax[1].set_xlabel("frame rate fed to the generator")
ax[2].hist(1000 * lat, bins=np.linspace(0, 200, 41), color=COL[0])
ax[2].axvline(1000 * dt_f / 2, color=REF, ls="--", lw=1); ax[2].text(1000 * dt_f / 2 + 3, ax[2].get_ylim()[1] * 0.85, "mean frame\ndelay", fontsize=8)
ax[2].set_xlabel("time for L to move by C (ms)"); ax[2].set_ylabel("pixel intervals")
R.fig(f, "event-rates")
for c in R.checks:                                    # outcomes for the chapter's check table
    R["chk_" + c["name"].split()[0].lower()] = "pass" if c["pass"] else "FAIL"
R.write()
