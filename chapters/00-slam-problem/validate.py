"""Chapter 00 lab: how dead reckoning drifts on KITTI 00.

Odometry is simulated from the ground-truth relative motions plus noise of known size, then chained.
Criteria, written before the first run (2026-12-17):
  C1 KITTI 00 has 4541 poses and 4541 timestamps (KITTI devkit readme; Geiger et al. 2012)
  C2 translation noise only (sigma_t per frame, isotropic, in the body frame): the position error after k frames is a
     sum of k rotated isotropic Gaussians, so its mean square is 3 k sigma_t^2 (hand calculation). The Monte Carlo RMS
     at the last frame must lie within +-10 % of sqrt(3 k) sigma_t (200 runs: the RMS has a relative standard
     deviation of about 3 %, so 10 % is above 3 standard deviations)
  C3 no NaN in any simulated trajectory
Run: python chapters/00-slam-problem/validate.py [--smoke]
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, pose
from slamfoundry.eval import path_length

R = Results(__file__)
T = datasets.kitti_poses("00")
t = datasets.kitti_times("00")
R.check("C1 frame count", len(T) == len(t) == 4541, f"{len(T)} poses, {len(t)} times")
if SMOKE:
    T, t = T[:200], t[:200]
n_runs = 200   # the C2 bound assumes 200 runs; smoke mode cuts frames, never runs (20 runs gave a 9 % spread)
sig_t, sig_r = 0.02, 0.001          # metres per frame; radians per frame about the vertical axis

dT = pose.inv_T(T[:-1]) @ T[1:]      # relative motion between consecutive frames, in the earlier frame
rng = np.random.default_rng(0)


def dead_reckon(noise_t, noise_yaw):
    out = np.empty_like(T)
    out[0] = T[0]
    for k in range(len(dT)):
        step = dT[k].copy()
        step[:3, 3] += noise_t[k]
        # KITTI camera frame: y points down, so the vertical axis is y
        step[:3, :3] = pose.rotvec_to_R([0.0, noise_yaw[k], 0.0]) @ step[:3, :3]
        out[k + 1] = out[k] @ step
    return out


err_t = np.empty((n_runs, len(T)))
err_r = np.empty((n_runs, len(T)))
runs_t, runs_r = [], []
for i in range(n_runs):
    zt, zr = np.zeros((len(dT), 3)), np.zeros(len(dT))
    A = dead_reckon(rng.normal(0, sig_t, (len(dT), 3)), zr)
    B = dead_reckon(zt, rng.normal(0, sig_r, len(dT)))
    err_t[i] = np.linalg.norm(A[:, :3, 3] - T[:, :3, 3], axis=1)
    err_r[i] = np.linalg.norm(B[:, :3, 3] - T[:, :3, 3], axis=1)
    if i < 3:
        runs_t.append(A)
        runs_r.append(B)

R.check("C3 finite", np.isfinite(err_t).all() and np.isfinite(err_r).all(), "no NaN or inf")
k = len(T) - 1
rms_t = np.sqrt((err_t[:, -1] ** 2).mean())
theory = np.sqrt(3 * k) * sig_t
R.check("C2 translation-noise drift", abs(rms_t / theory - 1) < 0.10,
        f"RMS {rms_t:.3f} m against sqrt(3k) sigma_t = {theory:.3f} m, ratio {rms_t / theory:.3f}")

L = path_length(T)
R["frames"] = len(T)
R["duration_s"] = f"{t[-1] - t[0]:.0f}"
R["length_m"] = f"{L[-1]:.0f}"
R["rate_hz"] = f"{(len(t) - 1) / (t[-1] - t[0]):.2f}"
R["sig_t_cm"] = f"{100 * sig_t:.0f}"
R["sig_r_deg"] = f"{np.degrees(sig_r):.3f}"
R["runs"] = n_runs
R["rms_t_end_m"] = f"{rms_t:.2f}"
R["theory_t_end_m"] = f"{theory:.2f}"
R["rms_r_end_m"] = f"{np.sqrt((err_r[:, -1] ** 2).mean()):.1f}"
R["rms_r_end_pct"] = f"{100 * np.sqrt((err_r[:, -1] ** 2).mean()) / L[-1]:.1f}"
w = slice(2, 31)   # frames 2 to 30: the car drives straight here
kw = np.arange(len(T))[w]
R["slope_t"] = f"{np.polyfit(np.log(kw), np.log(np.sqrt((err_t[:, w] ** 2).mean(0))), 1)[0]:.2f}"
R["slope_r"] = f"{np.polyfit(np.log(kw), np.log(np.sqrt((err_r[:, w] ** 2).mean(0))), 1)[0]:.2f}"
spd = np.linalg.norm(np.diff(T[:32, :3, 3], axis=0), axis=1) / np.diff(t[:32])
R["speed_f0"], R["speed_f30"] = f"{spd[0]:.1f}", f"{spd[30]:.1f}"
rms_t_k, rms_r_k = np.sqrt((err_t ** 2).mean(0)), np.sqrt((err_r ** 2).mean(0))
R["cross_frame"] = int(np.nonzero(rms_r_k[2:] > rms_t_k[2:])[0][0] + 2)
R["sum_noise_t_m"] = f"{sig_t * np.sqrt(3) * k:.0f}"

# Figure 1: top view. KITTI camera frame: x right, z forward, so the ground plane is (x, z).
f, ax = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
for a, runs, title in [(ax[0], runs_t, f"translation noise {100 * sig_t:.0f} cm per frame"),
                       (ax[1], runs_r, f"heading noise {np.degrees(sig_r):.3f}° per frame")]:
    a.plot(T[:, 0, 3], T[:, 2, 3], color=REF, lw=2.0, label="ground truth")
    for j, run in enumerate(runs):
        a.plot(run[:, 0, 3], run[:, 2, 3], color=C[j], lw=1.0, ls=["-", "--", ":"][j], label=f"run {j + 1}")
    a.set_title(title)
    a.set_xlabel("x (m)")
    a.set_aspect("equal")
ax[0].set_ylabel("z, forward at start (m)")
f.legend(*ax[1].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
R.fig(f, "drift-topview")

# Figure 2: RMS error against frame, with the hand-calculated curve for translation noise.
f, a = plt.subplots(figsize=(6.5, 3.6))
kk = np.arange(2, len(T))   # from frame 2: heading noise first moves the position at the second step
a.plot(kk, np.sqrt((err_r[:, 2:] ** 2).mean(0)), color=C[1], label="heading noise, simulated")
a.plot(kk, np.sqrt((err_t[:, 2:] ** 2).mean(0)), color=C[0], label="translation noise, simulated")
a.plot(kk, np.sqrt(3 * kk) * sig_t, color=REF, ls="--", lw=1.2, label=r"$\sqrt{3k}\,\sigma_t$ (hand calculation)")
a.set_xlabel("frame k")
a.set_ylabel(f"RMS position error over {n_runs} runs (m)")
a.set_yscale("log")
a.set_xscale("log")
a.legend()
R.fig(f, "drift-growth")
R.write()
