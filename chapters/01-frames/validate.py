"""Chapter 01 lab: read KITTI and EuRoC frames correctly, and prove it with independent answers.

Criteria, written before the first run (2026-12-17):
  K1 stereo baseline from P1 (-P1[0,3] / P1[0,0]) within 0.54 +- 0.01 m (Geiger et al. 2012: "roughly 54 cm")
  K2 image_0 is 1240 +- 2 by 376 pixels (Geiger et al. 2012: 1240 x 376 after rectification)
  K3 the KITTI pose frame has z forward (devkit readme): for frames moving more than 0.5 m, the median
     forward component of the unit displacement, expressed in the earlier camera frame, exceeds 0.99
  K4 EuRoC V2_01, while the vehicle is still (ground-truth speed < 0.02 m/s and gyro norm < 0.05 rad/s, first
     second of such data): the accelerometer reading minus the ground-truth accelerometer bias points along
     R_RB^T (0, 0, 1) to within 1.0 deg, and its norm is within 0.1 m/s^2 of 9.81 (an independent sensor checks the
     quaternion convention)
  K5 the same test with two wrong conventions (the conjugate quaternion, and the quaternion read as x, y, z, w)
     misses by more than 20 deg, so K4 can tell conventions apart
Registered after the decision of 2026-12-20 (K4 retired: its gyro gate < 0.05 rad/s sat below the parked
vehicle's vibration, so it kept 3 samples, and its 1 deg bound was a guess at the noise floor):
  K4r (registered after the decision of 2026-12-20) on EuRoC V2_02_medium and V2_03_difficult, sequences this
     chapter had not read when K4 failed (K4 and its diagnosis used V2_01 only), declared before the run. Still means
     ground-truth speed < 0.02 m/s, with no gyro gate; the window is the first 2 s of still ground-truth rows, and it
     must hold at least 200 samples (one second at 200 Hz, so the mean of the vibration averages down; fewer is a
     FAIL of the premise). The bound is the reference's own floor on the same sequence, measured in code: the
     predicted specific force R_RB^T (a_R + 9.81 z), with a_R differentiated from the ground-truth velocity, against
     the accelerometer minus the ground-truth bias, in 0.5 s blocks over the whole flight. Pass if the still window's
     angle to R_RB^T z is at most the 95th percentile of the block angles, |a| is within the 95th percentile of the
     blocks' |norm difference| of 9.81, and the conjugate quaternion misses by more than that angle bound (the test
     can fail). Both sequences must pass
Run: python chapters/01-frames/validate.py [--smoke]
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, pose

R = Results(__file__)

# ---- KITTI calibration ----
cal = datasets.kitti_calib("00")
b = -cal["P1"][0, 3] / cal["P1"][0, 0]
R.check("K1 stereo baseline", abs(b - 0.54) <= 0.01, f"{b:.4f} m")
img = datasets.kitti_image(0)
R.check("K2 image size", abs(img.shape[1] - 1240) <= 2 and img.shape[0] == 376, f"{img.shape[1]} x {img.shape[0]}")
R["baseline_m"] = f"{b:.4f}"
R["fx_px"] = f"{cal['P0'][0, 0]:.1f}"
R["img_w"], R["img_h"] = img.shape[1], img.shape[0]
Tcv = cal["T_cam0_velo"]
R["velo_in_cam_m"] = ", ".join(f"{x:.2f}" for x in pose.inv_T(Tcv)[:3, 3])   # origin of cam0 in the Velodyne frame

# ---- KITTI pose frame: z forward ----
T = datasets.kitti_poses("00")
if SMOKE:
    T = T[:300]
dT = pose.inv_T(T[:-1]) @ T[1:]
d = dT[:, :3, 3]
moving = np.linalg.norm(d, axis=1) > 0.5
u = d[moving] / np.linalg.norm(d[moving], axis=1, keepdims=True)
fwd = np.median(u[:, 2])
R.check("K3 z forward", fwd > 0.99, f"median forward component {fwd:.4f} over {moving.sum()} moving frames")
R["fwd_median"] = f"{fwd:.4f}"
R["y_range_m"] = f"{np.ptp(T[:, 1, 3]):.1f}"
R["xz_range_m"] = f"{max(np.ptp(T[:, 0, 3]), np.ptp(T[:, 2, 3])):.0f}"

# ---- EuRoC: gravity in the body frame checks the quaternion convention ----
tg, Tg, raw = datasets.euroc_groundtruth()
ti, gyro, acc = datasets.euroc_imu()
v = np.linalg.norm(raw[:, 8:11], axis=1)
j = np.searchsorted(ti, tg)                       # IMU sample at or after each ground-truth time
ok = j < len(ti)
still = ok.copy()
still[ok] = (v[ok] < 0.02) & (np.linalg.norm(gyro[j[ok]], axis=1) < 0.05)
idx = np.nonzero(still)[0]
idx = idx[tg[idx] < tg[idx[0]] + 1.0]             # the first second of still data
a = (acc[j[idx]] - raw[idx, 14:17]).mean(0)       # specific force minus accelerometer bias
z = np.array([0.0, 0.0, 1.0])


def angle_deg(x, y):
    return np.degrees(np.arccos(np.clip(x @ y / np.linalg.norm(x) / np.linalg.norm(y), -1, 1)))


q = raw[idx, 4:8]
pred = np.mean([pose.quat_to_R(qq).T @ z for qq in q], axis=0)
conj = np.mean([pose.quat_to_R(qq * [1, -1, -1, -1]).T @ z for qq in q], axis=0)
xyzw = np.mean([pose.quat_to_R(np.roll(qq, -1)).T @ z for qq in q], axis=0)  # w,x,y,z read as x,y,z,w
e_ok, e_conj, e_xyzw = angle_deg(a, pred), angle_deg(a, conj), angle_deg(a, xyzw)
R.check("K4 gravity direction and size", e_ok < 1.0 and abs(np.linalg.norm(a) - 9.81) < 0.1,
        f"angle {e_ok:.3f} deg, |a| {np.linalg.norm(a):.3f} m/s^2, {len(idx)} samples from t = {tg[idx[0]] - tg[0]:.2f} s")
R.check("K5 wrong conventions are detected", min(e_conj, e_xyzw) > 20,
        f"conjugate {e_conj:.1f} deg, x-y-z-w reading {e_xyzw:.1f} deg")

# ---- diagnostic added after K4 failed on 2026-12-17 (not a pre-registered check; see LEDGER.md) ----
# K4 selected only a few samples on a vibrating, unmoving vehicle. This compares the predicted specific force
# R_RB^T (a_R + g z), with a_R from the ground-truth velocity, against the accelerometer minus bias in 0.5 s blocks
# over the whole sequence, at time shifts of -20 to +20 ms.
def blocks(tg, Tg, raw, ti, acc, sh=0.0):
    """Angle (deg) and |norm difference| (m/s^2) between predicted and measured specific force, per 0.5 s block."""
    aw = np.gradient(raw[:, 8:11], tg, axis=0)
    jj = np.clip(np.searchsorted(ti, tg + sh), 0, len(ti) - 1)
    fp = np.einsum("nji,nj->ni", Tg[:, :3, :3], aw + [0, 0, 9.81])
    fm = acc[jj] - raw[:, 14:17]
    nb = len(tg) // 100
    P, M = fp[:nb * 100].reshape(nb, 100, 3).mean(1), fm[:nb * 100].reshape(nb, 100, 3).mean(1)
    return angle_rows(P, M), np.abs(np.linalg.norm(M, axis=1) - np.linalg.norm(P, axis=1))


def angle_rows(P, M):
    return np.degrees(np.arccos(np.clip((P * M).sum(1) / np.linalg.norm(P, axis=1) / np.linalg.norm(M, axis=1), -1, 1)))


diag = {}
for sh in (-0.02, 0.0, 0.02):
    ang, _ = blocks(tg, Tg, raw, ti, acc, sh)
    diag[sh] = (np.median(ang), np.percentile(ang, 95), len(ang))
print("DIAG motion-compensated angle (median, p95, blocks):", {k: tuple(round(x, 3) for x in v) for k, v in diag.items()})
R["diag_median_deg"], R["diag_p95_deg"], R["diag_blocks"] = f"{diag[0.0][0]:.2f}", f"{diag[0.0][1]:.2f}", diag[0.0][2]
R["diag_shift_range_deg"] = f"{min(v[0] for v in diag.values()):.2f} to {max(v[0] for v in diag.values()):.2f}"
gn = np.linalg.norm(gyro[j[ok][:200]], axis=1)
R["start_gyro_range"] = f"{gn.min():.2f} to {gn.max():.2f}"
R["g_angle_deg"], R["g_norm"] = f"{e_ok:.2f}", f"{np.linalg.norm(a):.3f}"
R["g_conj_deg"], R["g_xyzw_deg"] = f"{e_conj:.0f}", f"{e_xyzw:.0f}"
R["still_n"] = len(idx)
R["acc_body"] = ", ".join(f"{x:.2f}" for x in a)

# ---- K4r (registered after the decision of 2026-12-20): held-out sequences, speed gate, measured floor ----
k4r_ok, k4r_txt = True, []
for seq in ("V2_02_medium", "V2_03_difficult"):
    tg2, Tg2, raw2 = datasets.euroc_groundtruth(seq)
    ti2, _, acc2 = datasets.euroc_imu(seq)
    j2 = np.searchsorted(ti2, tg2)
    st = np.nonzero((j2 < len(ti2)) & (np.linalg.norm(raw2[:, 8:11], axis=1) < 0.02))[0]
    st = st[tg2[st] < tg2[st[0]] + 2.0] if len(st) else st
    ang_b, dn_b = blocks(tg2, Tg2, raw2, ti2, acc2)
    b_ang, b_norm = np.percentile(ang_b, 95), np.percentile(dn_b, 95)
    a2 = (acc2[j2[st]] - raw2[st, 14:17]).mean(0) if len(st) else np.full(3, np.nan)
    q2 = raw2[st, 4:8]
    e2 = angle_deg(a2, np.mean([pose.quat_to_R(qq).T @ z for qq in q2], axis=0)) if len(st) else np.inf
    e2c = angle_deg(a2, np.mean([pose.quat_to_R(qq * [1, -1, -1, -1]).T @ z for qq in q2], axis=0)) if len(st) else 0.0
    n2 = np.linalg.norm(a2)
    ok2 = len(st) >= 200 and e2 <= b_ang and abs(n2 - 9.81) <= b_norm and e2c > b_ang
    k4r_ok &= bool(ok2)
    k4r_txt.append(f"{seq[:5]}: {len(st)} samples, angle {e2:.3f} deg (bound {b_ang:.3f}), |a| {n2:.3f} m/s^2 "
                   f"(bound 9.81 +- {b_norm:.3f}), conjugate {e2c:.1f} deg")
    key = seq[:5].lower()
    R[f"k4r_{key}_n"], R[f"k4r_{key}_deg"], R[f"k4r_{key}_bound_deg"] = len(st), f"{e2:.2f}", f"{b_ang:.2f}"
    R[f"k4r_{key}_norm"], R[f"k4r_{key}_norm_bound"] = f"{n2:.3f}", f"{b_norm:.3f}"
    R[f"k4r_{key}_conj_deg"] = f"{e2c:.0f}"
R.check("K4r (registered after the decision of 2026-12-20) gravity on held-out sequences, speed gate, "
        "bound from the measured floor", k4r_ok, "; ".join(k4r_txt))

# ---- figure: Velodyne scan projected into the left image ----
P0 = cal["P0"]
X = datasets.kitti_velodyne(0)[:, :3]
Xc = (Tcv[:3, :3] @ X.T).T + Tcv[:3, 3]
front = Xc[:, 2] > 1.0
uvw = (P0 @ np.c_[Xc[front], np.ones(front.sum())].T).T
uv = uvw[:, :2] / uvw[:, 2:]
inside = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
f, ax = plt.subplots(figsize=(10, 3.4))
ax.imshow(img, cmap="gray")
sc = ax.scatter(uv[inside, 0], uv[inside, 1], c=Xc[front][inside, 2], s=0.4, cmap="viridis", vmin=0, vmax=50)
ax.set_axis_off()
cb = f.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("depth z (m)")
R.fig(f, "velodyne-on-image")
R["proj_points"] = int(inside.sum())

# ---- figure: gravity check ----
# up in the body frame, seen in the body's x-z plane: all four directions lie within 1.5 deg of it
f, ax = plt.subplots(figsize=(6.5, 3.2))
for d, c, ls, lw in ((a / np.linalg.norm(a), REF, "-", 5), (pred, C[0], "-", 2), (conj, C[1], "-", 4), (xyzw, C[3], "--", 1.8)):
    ax.plot([0, d[0]], [0, d[2]], color=c, ls=ls, lw=lw, solid_capstyle="butt")
    ax.plot(d[0], d[2], "o", color=c, ms=2 * lw + 3)
ax.plot(0, 0, "o", color="#666666", ms=5)
for xy, txt, ha in (((0.98, -0.44), "accelerometer (black)", "center"), ((1.02, -0.06), "read as w, x, y, z (blue)", "center"),
                    ((-1.02, -0.06), "conjugate (orange)", "center"), ((-0.98, -0.44), "read as x, y, z, w (yellow, dashed)", "center")):
    ax.text(*xy, txt, ha=ha, color=REF, fontsize=9)
ax.set_xlim(-1.75, 1.6)
ax.set_ylim(-0.6, 0.25)
ax.set_aspect("equal")
ax.set_xlabel("body x")
ax.set_ylabel("body z")
R.fig(f, "gravity-convention")
R.write()
