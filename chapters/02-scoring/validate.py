"""Chapter 02 lab: scoring a trajectory, on damage of known size and on a real frame mistake.

Criteria, written before the first run (2026-12-17):
  S1 KITTI 00 moved by a known Sim(3) (s = 0.5): Sim(3) alignment recovers c = 1/s within 1e-9 and leaves
     ATE RMSE < 1e-6 m; SE(3) alignment leaves ATE RMSE > 100 m
  S2 a heading drift of 0.01 deg per frame injected into every relative motion: the one-frame RPE rotation error
     equals 0.01 deg for every frame, to 1e-9 rad
  S3 on the S2 trajectory, slamfoundry's KITTI segment metric and the devkit's own C++ (calcSequenceErrors) give the
     same number of segments, and mean t_err and r_err agree to 1e-4 relative (the devkit computes in float)
  S4 estimate timestamps shifted by +0.30 s: the association offset minimising ATE, searched over -0.5 to 0.5 s in
     0.01 s steps, is -0.30 s within 0.01 s
  S5 one pose displaced by 5 m: the largest ATE error is at least 4.9 m, the median ATE error is below 0.05 m, and
     exactly 2 one-frame RPE translation errors exceed 1 m
  S6 EuRoC V2_01, raw Vicon marker poses against the ground-truth body poses, both in the Vicon frame R:
     (a) with no alignment, the median position difference is within 0.01 m of |t_BS| from vicon0/sensor.yaml
     (b) after correcting with T_RB = T_RS T_BS^-1 and SE(3) alignment, ATE RMSE < 0.01 m and below a third of the
         uncorrected SE(3)-aligned ATE RMSE
Registered after the decision of 2026-12-20 (S1 retired: its 100 m bound was guessed, and the ATE equals half
the RMS radius; S4 retired: the estimate was ground truth shifted on the frame grid, so association with max_dt =
0.03 s gave an ATE plateau of 0 and the search returned its edge). Both use EuRoC V2_02_medium's body ground truth, a
trajectory this chapter had not used when S1 and S4 failed (they used KITTI 00), declared before the run:
  S1r (registered after the decision of 2026-12-20) the same Sim(3) (s = 0.5, same rotation and translation)
     applied to V2_02: Sim(3) alignment recovers c = 1/s within 1e-9 and leaves ATE < 1e-6 m; SE(3) alignment leaves
     ATE equal to the hand value |1 - s| sqrt(mean |p_i - mean p|^2), computed in code, within 1e-6 relative.
     Derivation: SE(3) alignment of s R P + t back onto P rotates by R^T and cannot undo the scale, so every centred
     point keeps a residual (1 - s) p_i; 1e-6 relative is far above float64 rounding of the SVD (about 1e-12)
  S4r (registered after the decision of 2026-12-20) V2_02 ground truth (200 Hz) is the reference, read by linear
     interpolation; the estimate is the reference at t_k + delta for estimate times t_k every 10th row (20 Hz), with
     delta = +0.1234 s (off the 0.001 s search grid) and N(0, 0.01^2 m^2) noise per axis (seed 7). The offset o
     minimising the position RMS between the estimate and the reference interpolated at t_k + o, searched over -0.5 to
     0.5 s in 0.001 s steps, is within 0.0005 + 4 sigma_o of delta, where sigma_o = 0.01 / sqrt(sum_k |v_k|^2) (least
     squares on o of p(t_k + o) ~ p(t_k + delta) + v_k (o - delta), v_k the ground-truth velocity). The same search
     with the noise removed must land within 0.0005 s (the test of the check)
Run: python chapters/02-scoring/validate.py [--smoke]
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, pose
from slamfoundry import eval as ev

R = Results(__file__)
HERE = Path(__file__).resolve().parent
T = datasets.kitti_poses("00")
t = datasets.kitti_times("00")
if SMOKE:
    T, t = T[:1200], t[:1200]       # 1200 frames: long enough for every KITTI segment length up to 800 m
dt = np.diff(t)
R["kitti_dt_median_s"] = f"{np.median(dt):.4f}"
R["kitti_dt_min_s"], R["kitti_dt_max_s"] = f"{dt.min():.4f}", f"{dt.max():.4f}"

# ---- S1: a known Sim(3) ----
s0, Rs, ts = 0.5, pose.rotvec_to_R([0.3, -0.2, 1.0]), np.array([10.0, -5.0, 2.0])
E1 = T.copy()
E1[:, :3, :3] = Rs @ T[:, :3, :3]
E1[:, :3, 3] = s0 * T[:, :3, 3] @ Rs.T + ts
A_sim, (c, _, _) = ev.align(T, E1, "sim3")
A_se3, _ = ev.align(T, E1, "se3")
_, ate_sim = ev.ate(T, A_sim)
_, ate_se3 = ev.ate(T, A_se3)
R.check("S1 Sim(3) recovered", abs(c - 1 / s0) < 1e-9 and ate_sim < 1e-6 and ate_se3 > 100,
        f"c = {c:.12f}, ATE sim3 {ate_sim:.2e} m, ATE se3 {ate_se3:.1f} m")
R["s1_ate_se3_m"] = f"{ate_se3:.0f}"

# ---- S2: heading drift ----
delta = np.radians(0.01)
dT = pose.inv_T(T[:-1]) @ T[1:]
E2 = T.copy()
Ry = pose.rotvec_to_R([0.0, delta, 0.0])      # about the camera y axis, which points down
for k in range(len(dT)):
    step = dT[k].copy()
    step[:3, :3] = Ry @ step[:3, :3]
    E2[k + 1] = E2[k] @ step
_, er = ev.rpe(T, E2, 1)
R.check("S2 RPE sees the injected drift", np.abs(er - delta).max() < 1e-9, f"max |rpe - delta| {np.abs(er - delta).max():.1e} rad")
_, ate2_se3 = ev.ate(T, ev.align(T, E2, "se3")[0])
_, ate2_none = ev.ate(T, E2)
R["s2_ate_se3_m"], R["s2_ate_none_m"] = f"{ate2_se3:.1f}", f"{ate2_none:.1f}"
R["s2_heading_total_deg"] = f"{0.01 * len(dT):.1f}"
R["ex_rpe_r_dev_rad"] = f"{np.abs(er - delta).max():.1e}"   # exported for exercise.py (2026-12-18); no check reads it

# ---- S3: KITTI metric against the devkit ----
mine = ev.kitti_segment_errors(T, E2)
bin_ = HERE.parents[1] / "tools" / "kitti_devkit" / "kitti_eval"
if not bin_.exists():
    dk = os.environ["KITTI_DEVKIT"]
    subprocess.run(["g++", "-O2", "-w", f"-I{dk}", "-o", str(bin_), str(bin_.parent / "driver.cpp"), f"{dk}/matrix.cpp"], check=True)
with tempfile.TemporaryDirectory() as d:
    for name, X in [("gt", T), ("est", E2)]:
        np.savetxt(f"{d}/{name}.txt", X[:, :3, :].reshape(len(X), 12), fmt="%.9e")
    subprocess.run([str(bin_), f"{d}/gt.txt", f"{d}/est.txt", f"{d}/err.txt"], check=True, capture_output=True)
    dev = np.loadtxt(f"{d}/err.txt")            # first_frame r_err t_err len speed
rel_t = abs(dev[:, 2].mean() / mine[:, 2].mean() - 1)
rel_r = abs(dev[:, 1].mean() / mine[:, 3].mean() - 1)
R.check("S3 KITTI metric equals the devkit", len(dev) == len(mine) and rel_t < 1e-4 and rel_r < 1e-4,
        f"{len(mine)} vs {len(dev)} segments, relative difference t {rel_t:.1e}, r {rel_r:.1e}")
R["s3_segments"] = len(mine)
R["s3_rel_t"], R["s3_rel_r"] = f"{rel_t:.1e}", f"{rel_r:.1e}"
R["s3_terr_pct"] = f"{100 * mine[:, 2].mean():.2f}"
R["s3_rerr_deg100m"] = f"{np.degrees(mine[:, 3].mean()) * 100:.2f}"

# ---- S4: a time offset ----
offs = np.round(np.arange(-0.5, 0.501, 0.01), 2)
curve = []
for o in offs:
    i, j = ev.associate(t, t + 0.30, max_dt=0.03, offset=o)
    curve.append(ev.ate(T[i], ev.align(T[i], T[j], "se3")[0])[1] if len(i) > 10 else np.nan)
curve = np.array(curve)
best = offs[np.nanargmin(curve)]
R.check("S4 time offset recovered", abs(best + 0.30) <= 0.01 + 1e-9, f"best offset {best:+.2f} s")
i0, j0 = ev.associate(t, t + 0.30, max_dt=0.03)
R["s4_matched_no_offset"], R["s4_frames"] = len(i0), len(t)
R["s4_ate_no_offset_m"] = f"{ev.ate(T[i0], ev.align(T[i0], T[j0], 'se3')[0])[1]:.2f}" if len(i0) > 10 else "no matches"

# ---- S5: one bad pose ----
E5 = T.copy()
k5 = len(T) // 2
E5[k5, :3, 3] += [5.0, 0.0, 0.0]
e5, ate5 = ev.ate(T, ev.align(T, E5, "se3")[0])
rt5, _ = ev.rpe(T, E5, 1)
R.check("S5 one outlier", e5.max() >= 4.9 and np.median(e5) < 0.05 and (rt5 > 1).sum() == 2,
        f"max {e5.max():.3f} m, median {np.median(e5):.4f} m, RMSE {ate5:.3f} m, RPE > 1 m: {(rt5 > 1).sum()}")
R["s5_rmse_m"], R["s5_median_m"], R["s5_max_m"] = f"{ate5:.3f}", f"{np.median(e5):.4f}", f"{e5.max():.2f}"
R["ex_rpe_t_over_1m"] = int((rt5 > 1).sum())                  # exported for exercise.py (2026-12-18)

# ---- S6: EuRoC lever arm ----
tg, Tg, _ = datasets.euroc_groundtruth()
tv, Tv, T_BS = datasets.euroc_vicon()
if SMOKE:
    keep = tv < tv[0] + 20
    tv, Tv = tv[keep], Tv[keep]
i, j = ev.associate(tg, tv, max_dt=0.0025)
lever = np.linalg.norm(T_BS[:3, 3])
d_raw = np.linalg.norm(Tv[j, :3, 3] - Tg[i, :3, 3], axis=1)
TvB = Tv @ pose.inv_T(T_BS)
e_raw, ate_raw = ev.ate(Tg[i], ev.align(Tg[i], Tv[j], "se3")[0])
e_cor, ate_cor = ev.ate(Tg[i], ev.align(Tg[i], TvB[j], "se3")[0])
R.check("S6a lever arm seen without alignment", abs(np.median(d_raw) - lever) < 0.01,
        f"median difference {np.median(d_raw):.4f} m, |t_BS| {lever:.4f} m, {len(i)} pairs")
R.check("S6b lever-arm correction", ate_cor < 0.01 and ate_cor < ate_raw / 3,
        f"ATE se3 uncorrected {ate_raw:.4f} m, corrected {ate_cor:.4f} m")
R["s6_lever_m"], R["s6_raw_median_m"] = f"{lever:.3f}", f"{np.median(d_raw):.3f}"
R["s6_ate_raw_mm"], R["s6_ate_cor_mm"], R["s6_pairs"] = f"{1000 * ate_raw:.1f}", f"{1000 * ate_cor:.1f}", len(i)
offs6 = np.round(np.arange(-0.03, 0.0301, 0.001), 3)
c6 = []
for o in offs6:
    ii, jj = ev.associate(tg, tv, max_dt=0.0025, offset=o)
    c6.append(ev.ate(Tg[ii], ev.align(Tg[ii], TvB[jj], "se3")[0])[1])
c6 = np.array(c6)

# ---- S1r, S4r (registered after the decision of 2026-12-20): EuRoC V2_02 ground truth ----
tq, Tq, rawq = datasets.euroc_groundtruth("V2_02_medium")
if SMOKE:
    keep = tq < tq[0] + 30
    tq, Tq, rawq = tq[keep], Tq[keep], rawq[keep]
Eq = Tq.copy()
Eq[:, :3, :3] = Rs @ Tq[:, :3, :3]
Eq[:, :3, 3] = s0 * Tq[:, :3, 3] @ Rs.T + ts
Aq_sim, (cq, _, _) = ev.align(Tq, Eq, "sim3")
_, ateq_sim = ev.ate(Tq, Aq_sim)
_, ateq_se3 = ev.ate(Tq, ev.align(Tq, Eq, "se3")[0])
Pq = Tq[:, :3, 3] - Tq[:, :3, 3].mean(0)
handq = abs(1 - s0) * np.sqrt((Pq ** 2).sum(1).mean())
R.check("S1r (registered after the decision of 2026-12-20) Sim(3) recovered, SE(3) residual equals the hand value",
        abs(cq - 1 / s0) < 1e-9 and ateq_sim < 1e-6 and abs(ateq_se3 / handq - 1) <= 1e-6,
        f"V2_02, {len(Tq)} poses: c = {cq:.12f}, ATE sim3 {ateq_sim:.2e} m, ATE se3 {ateq_se3:.6f} m against hand "
        f"{handq:.6f} m (relative {abs(ateq_se3 / handq - 1):.1e})")
R["s1r_ate_se3_m"], R["s1r_hand_m"], R["s1r_rel"] = f"{ateq_se3:.4f}", f"{handq:.4f}", f"{abs(ateq_se3 / handq - 1):.0e}"
DELTA, SIG4 = 0.1234, 0.01
te = tq[::10]
te = te[(te - 0.5 >= tq[0]) & (te + 0.5 <= tq[-1])]          # every candidate offset stays inside the reference


def interp_pos(tt):
    return np.stack([np.interp(tt, tq, Tq[:, k, 3]) for k in range(3)], 1)


pe0 = interp_pos(te + DELTA)
pe = pe0 + SIG4 * np.random.default_rng(7).standard_normal(pe0.shape)
offs4 = np.round(np.arange(-0.5, 0.5005, 0.001), 3)


def best_offset(p):
    c4 = [np.sqrt(((p - interp_pos(te + o)) ** 2).sum(1).mean()) for o in offs4]
    return offs4[int(np.argmin(c4))], np.array(c4)


o_hat, curve4 = best_offset(pe)
o_clean, _ = best_offset(pe0)
vq = np.stack([np.interp(te + DELTA, tq, rawq[:, 8 + k]) for k in range(3)], 1)
sig_o = SIG4 / np.sqrt((vq ** 2).sum())
bound4 = 0.0005 + 4 * sig_o
R.check("S4r (registered after the decision of 2026-12-20) time offset recovered by interpolation",
        abs(o_hat - DELTA) <= bound4 and abs(o_clean - DELTA) <= 0.0005 + 1e-12,
        f"V2_02, {len(te)} estimate poses: best offset {o_hat:+.3f} s against {DELTA:+.4f} s (bound {bound4 * 1000:.2f} ms, "
        f"sigma_o {sig_o * 1000:.3f} ms); without noise {o_clean:+.3f} s")
R["s4r_best_s"], R["s4r_bound_ms"], R["s4r_sig_ms"] = f"{o_hat:+.3f}", f"{bound4 * 1000:.2f}", f"{sig_o * 1000:.3f}"
R["s4r_n"] = len(te)

# ---- post hoc, written on 2026-12-17 after S1, S4 and S6b failed in the smoke run (see LEDGER.md) ----
# These are not pre-registered. They record what the failure tests found, and stay labelled "post hoc".
Pc = T[:, :3, 3] - T[:, :3, 3].mean(0)
hand = 0.5 * np.sqrt((Pc ** 2).sum(1).mean())     # SE(3) cannot absorb a scale of 0.5: residual = half the radius
R.check("P1 (post hoc) S1 equals the hand value", abs(ate_se3 / hand - 1) < 1e-6, f"{ate_se3:.4f} m against {hand:.4f} m")
flat = offs[np.abs(curve) < 1e-9]
R.check("P4 (post hoc) the zero-ATE plateau contains -0.30 s and is 2 max_dt wide",
        flat.min() <= -0.30 <= flat.max() and abs((flat.max() - flat.min()) - 0.06) <= 0.01 + 1e-9,
        f"ATE is zero from {flat.min():+.2f} to {flat.max():+.2f} s")
R["s4_plateau"] = f"{flat.min():+.2f} to {flat.max():+.2f}"
ii, _ = ev.associate(t, t + 0.30, max_dt=0.03, offset=flat.min())
R["s4_pairs_at_edge"] = len(ii)
if not SMOKE:
    offsw = np.round(np.arange(-0.3, 0.3001, 0.005), 3)
    cw, cu = [], []
    for o in offsw:
        ii, jj = ev.associate(tg, tv, max_dt=0.0025, offset=o)
        cw.append(ev.ate(Tg[ii], ev.align(Tg[ii], TvB[jj], "se3")[0])[1])
        cu.append(ev.ate(Tg[ii], TvB[jj])[1])
    kb = int(np.argmin(cw))
    ii, jj = ev.associate(tg, tv, max_dt=0.0025, offset=offsw[kb])
    rot = np.degrees([pose.rotation_angle(a.T @ b) for a, b in zip(Tg[ii, :3, :3], TvB[jj, :3, :3])])
    R["p6_offset_s"], R["p6_ate_mm"], R["p6_ate_unaligned_mm"] = f"{offsw[kb]:+.3f}", f"{1000 * cw[kb]:.1f}", f"{1000 * cu[kb]:.1f}"
    e_best, _ = ev.ate(Tg[ii], ev.align(Tg[ii], TvB[jj], "se3")[0])
    t_best = tg[ii] - tg[ii][0]
    R["p6_rot_median_deg"] = f"{np.median(rot):.2f}"
    R["p6_ate_at_zero_mm"] = f"{1000 * cw[int(np.argmin(np.abs(offsw)))]:.1f}"
    offs6, c6 = offsw, np.array(cw)        # the figure shows the wide scan

# ---- interactive figure data (added 2026-12-17 for the revision; no check reads it) ----
# The three damaged copies of KITTI 00 from S1 (half scale), S2 (heading drift) and S5 (one outlier): ATE under each
# alignment, the aligned top view every 10th frame, and the RPE translation RMSE (Sturm eq. 2) against the gap.
deltas = [d for d in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if d < len(T)]
Lgt = ev.path_length(T)
xp = {"step": 10, "deltas": deltas,
      "seg_m": [round(float(np.median(Lgt[d:] - Lgt[:-d])), 2) for d in deltas],
      "gt": {"x": np.round(T[::10, 0, 3], 2).tolist(), "z": np.round(T[::10, 2, 3], 2).tolist()}, "cases": {}}
for key, label, Ex in [("drift", "heading drift, 0.01° per frame (S2)", E2), ("scale", "half scale, moved (S1)", E1),
                       ("outlier", "one pose 5 m off (S5)", E5)]:
    case = {"label": label, "ate": {}, "xz": {}}
    for mode in ("none", "se3", "sim3"):
        Am = ev.align(T, Ex, mode)[0]
        case["ate"][mode] = float(f"{ev.ate(T, Am)[1]:.4g}")
        case["xz"][mode] = {"x": np.round(Am[::10, 0, 3], 2).tolist(), "z": np.round(Am[::10, 2, 3], 2).tolist()}
    rp = [ev.rpe(T, Ex, d) for d in deltas]
    case["rpe_t"] = [float(f"{np.sqrt((a ** 2).mean()):.4g}") for a, _ in rp]
    # a rigid alignment cancels in P_i^-1 P_(i+d) and the scale of a Sim(3) one does not: Am still holds the last mode, sim3
    case["rpe_t_sim3"] = [float(f"{np.sqrt((ev.rpe(T, Am, d)[0] ** 2).mean()):.4g}") for d in deltas]
    case["rpe_r_deg"] = [float(f"{np.degrees(b.mean()):.4g}") for _, b in rp]
    xp["cases"][key] = case
R.data("rpe-ate-explorer", xp)
f, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
for n, (key, case) in enumerate(xp["cases"].items()):
    ax[0].plot(deltas, np.maximum(case["rpe_t"], 1e-6), color=C[n], ls=["-", "--", ":"][n], marker="o", ms=3, label=case["label"])
    ax[1].plot([0, 1, 2], [max(case["ate"][m], 1e-6) for m in ("none", "se3", "sim3")], color=C[n],
               ls=["-", "--", ":"][n], marker="o", label=case["label"])
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel("RPE gap Δ (frames)")
ax[0].set_ylabel("RPE translation RMSE (m), floor 1e-6")
ax[1].set_yscale("log")
ax[1].set_xticks([0, 1, 2], ["none", "SE(3)", "Sim(3)"])
ax[1].set_xlabel("alignment")
ax[1].set_ylabel("ATE RMSE (m), floor 1e-6")
f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13), fontsize=8)
R.fig(f, "rpe-ate-explorer-static")

# ---- figures ----
f, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
ax[0].plot(offs, curve, color=C[0])
ax[0].axvline(-0.30, color=REF, ls="--", lw=1)
ax[0].text(-0.29, np.nanmax(curve) * 0.9, "injected\n−0.30 s", color=REF, fontsize=9)
ax[0].set_xlabel("association offset (s)")
ax[0].set_ylabel("ATE RMSE (m)")
ax[0].set_title("KITTI 00, timestamps shifted by 0.30 s")
ax[1].plot(1000 * offs6, 1000 * c6, color=C[0])
ax[1].set_yscale("log")
ax[1].set_xlabel("association offset (ms)")
ax[1].set_ylabel("ATE RMSE (mm)")
ax[1].set_title("EuRoC V2_01, Vicon against ground truth")
R.fig(f, "time-offset")

f, ax = plt.subplots(figsize=(7.5, 3.0))
tt = tg[i] - tg[i][0]
ax.plot(tt, 1000 * e_raw, color=C[1], lw=1.0, label="marker frame, uncorrected")
ax.plot(tt, 1000 * e_cor, color=C[0], lw=1.0, label=r"body frame, $T_{RS}\,T_{BS}^{-1}$")
ax.set_xlabel("time (s)")
if not SMOKE:
    ax.plot(t_best, 1000 * e_best, color=C[2], lw=1.2, ls="--", label="body frame, timestamps shifted by +0.215 s")
ax.set_ylabel("error after SE(3)\nalignment (mm)")
ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.18), fontsize=8)
R.fig(f, "lever-arm")

f, ax = plt.subplots(1, 2, figsize=(9.5, 4.2))
for a, A, title in [(ax[0], A_se3, "SE(3) alignment"), (ax[1], A_sim, "Sim(3) alignment")]:
    a.plot(T[:, 0, 3], T[:, 2, 3], color=REF, lw=2.2, label="ground truth")
    a.plot(A[:, 0, 3], A[:, 2, 3], color=C[0], lw=1.2, ls="--", label="estimate at half scale, aligned")
    a.set_title(title)
    a.set_xlabel("x (m)")
    a.set_aspect("equal")
ax[0].set_ylabel("z (m)")
f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
R.fig(f, "scale-alignment")

f, ax = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
w = np.arange(k5 - 5, k5 + 6)                      # eleven frames around the displaced pose; the rest is flat
ax[0].plot(w, e5[w], "o", color=C[0])
ax[0].set_title("ATE error of each pose")
ax[0].set_xlabel("frame")
ax[0].set_ylabel("error (m)")
ax[1].hlines(rt5[w[:-1]], w[:-1] + 0.08, w[1:] - 0.08, color=C[1], lw=4)      # one step lasts from its first frame to its second
ax[1].set_title("RPE translation error of each one-frame step")
ax[1].set_xlabel("frame")
for a in ax:
    a.axvline(k5, color=REF, ls=":", lw=1)
    a.set_xticks(w[::2])
f.tight_layout()
R.fig(f, "one-outlier")
R.write()
