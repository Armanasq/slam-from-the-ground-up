"""Chapter 07 lab: camera models, calibration from a plane, stereo depth scored by the Velodyne, EuRoC distortion.

Criteria, written before the first run (2026-12-17):
  P1 radial-tangential projection (EuRoC cam0 sensor.yaml) of 20,000 random points in front of the camera agrees with
     cv2.projectPoints to 1e-6 px, and the analytic Jacobian d pixel / d point agrees with OpenCV's translation
     Jacobian to 1e-6 of its largest entry
  P2 equidistant projection (TUM-VI cam0 as listed in ORB-SLAM3's TUM-VI.yaml) agrees with cv2.fisheye.projectPoints
     to 1e-6 px for rays up to 85 deg off axis; the Jacobian to 1e-6 of its largest entry
  P3 Newton undistortion of every pixel of the EuRoC cam0 image: re-distorting returns the pixel to 1e-6 px, and the
     result agrees with cv2.undistortPointsIter (200 iterations, eps 1e-14) to 1e-4 px
  P4 the undistortion map built from project() agrees with cv2.initUndistortRectifyMap to 1e-3 px at every pixel
  Z1 Zhang's simulation (Zhang 1998, Sect. 5.1: alpha 1250, beta 900, gamma 1.09083, u0 = v0 = 255, the three planes
     as printed, 10 x 14 corners over 18 x 25 cm, sigma 0.5 px, 100 trials): closed form then refinement gives a mean
     relative error below 0.3 % in alpha and beta (printed: "less than 0.3%") and a mean absolute error below 2 px in
     u0 and v0 (printed: "around 1 pixel")
  C1 15 tilted views (20 to 45 deg) rendered through EuRoC cam0 (true K and distortion), corners found by OpenCV:
     slamfoundry's calibration and cv2.calibrateCamera on the same corners agree to 0.01 px in fx, fy, cx, cy and to 1e-4
     in k1, k2, p1, p2
  C2 that calibration is within 3 sigma of the truth in each of fx, fy, cx, cy, sigma from slamfoundry's covariance
  C3 slamfoundry's standard deviations of fx, fy, cx, cy agree with OpenCV's stdDeviationsIntrinsics within 10 %
  C4 Monte Carlo on the same 15 poses, exact corners plus Gaussian noise of 0.3 px, 200 runs: the spread of fx is
     between 0.8 and 1.25 times the standard deviation predicted by the covariance at the truth
  C5 15 views all parallel to the image plane: at the truth the column-scaled Jacobian has smallest/largest singular
     value below 1e-8 (the tilted views: above 1e-5), and the singular vector of the smallest is parallel
     (|cos| > 0.999) to the direction derived in the text: d fx = fx, d fy = fy, d t_z = t_z, d k1 = 2 k1,
     d k2 = 4 k2, d p1 = p1, d p2 = p2, all else 0
  C6 profile over focal length on the rendered corners: with fx, fy held at 0.8 and at 1.2 times the truth and all
     else refitted, the RMS reprojection error of the parallel views stays within 1 % of the free fit's; for the
     tilted views it rises above 5 times the free fit's
  K1 KITTI 00: baseline of cameras 0 and 1 from P0, P1 within 0.54 +- 0.01 m, and the offset of camera 2 from
     camera 0 within 0.06 +- 0.01 m (Geiger et al. 2012, p. 2: "roughly 54 cm", "6 cm")
  K2 SGBM depth against Velodyne depth (points projected into image_0): median error within +-0.10 m in every bin
     between 5 and 20 m
  K3 the robust spread (1.4826 MAD) of depth error per bin from 10 to 40 m (bins with at least 200 points) grows as
     z^p with p = 2 +- 0.3 (eq-depth-sigma predicts 2)
Note added after the first smoke run stopped with an exception in Z1 (2026-12-17): trials in which the closed form
returns no K are counted and left out of Z1's mean, as Zhang does for their Fig. 3; the thresholds are unchanged.
Answerability of K3, computed before building (Velodyne points of the 51 frames counted per bin): 15,000 to 265,000
points per bin from 10 to 40 m; the predicted spread rises 16 times over that range (0.10 to 0.91 m at 0.25 px); a
change of 0.3 in p changes the 40 m / 12.5 m ratio by 1.4 times, far above a per-bin error of a few percent even if
correlated points cut the effective count a hundredfold.
Registered after the decision of 2026-12-20 (decisions.json), written before it was run:
  Z2r (replaces Z2) in Z2's geometry (every t_z of Zhang's planes divided by 10), the bound comes from the estimator's
     own noise floor instead of Zhang's printed numbers: the covariance 0.5^2 (J^T J)^-1 at the truth (J from a fit to
     the noise-free corners) gives a standard deviation s per parameter, and the mean absolute error of a Gaussian is
     sqrt(2 / pi) s. 100 trials with a new generator (seed 20261220): measured mean error over predicted, for alpha,
     beta (relative) and u0, v0 (px), each within 1 +- 2.5 x 0.756 / sqrt(n), n the trials with a closed form. 0.756
     is the standard deviation of |e| over its mean for a Gaussian, sqrt(1 - 2/pi) / sqrt(2/pi); 2.5 is the two-sided
     5 % point for four parameters (Bonferroni). First order holds here: 0.5 px against a pattern about 450 px wide
Added on 2026-12-22 with the section on rectification, written before it was run:
  S1 rectification of EuRoC V2_01's raw pair from its sensor.yaml files: slamfoundry's two rotations and baseline agree
     with cv2.stereoRectify (through vo.euroc_rectify's own inputs) to 1e-12, and the sampling maps of both cameras
     agree with cv2.initUndistortRectifyMap at every pixel to 6.1e-5 px, one step of float32 at 752 px: both libraries
     round a double to float32, so they can land on neighbouring values and no further apart
  S2 the same rig in simulation: 5000 points 1 to 10 m away projected through both raw lenses, then undistorted and
     rotated: rows equal to 1e-6 px (P3's round-trip tolerance)
Run: python chapters/07-cameras/validate.py [--smoke]    (smoke: 5 KITTI frames instead of 51,
    100 C4 Monte Carlo runs instead of 200, 25 tilt-sweep Monte Carlo runs per tilt instead of 100; everything else equal)
"""
import os
import sys
import time
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # many small matrices: threads only add contention
os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import camera as cam, datasets, pose, vo

R = Results(__file__)
rng = np.random.default_rng(2026)
T0 = time.time()
tick = lambda name: print(f"TIME {name}: {time.time() - T0:.0f} s", flush=True)
CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-14)

# ================================================================ models against OpenCV
K, D, (W, H), model = cam.euroc_camera()
KF = np.array([[190.978477, 0, 254.931706], [0, 190.973307, 256.897442], [0, 0, 1.0]])  # ORB-SLAM3 TUM-VI.yaml
DF = np.array([0.003482389402, 0.000715034845, -0.002053236141, 0.000202936736])

z = rng.uniform(0.3, 30, 20000)
X = np.c_[rng.uniform(-0.9, 0.9, (20000, 2)) * z[:, None], z]
uv_cv, J_cv = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, D)
e_p = np.abs(cam.project(X, K, D) - uv_cv[:, 0]).max()
Jt = J_cv[:, 3:6].reshape(-1, 2, 3)
e_j = np.abs(cam.project_jacobian(X, K, D) - Jt).max() / np.abs(Jt).max()
R.check("P1 radtan projection and Jacobian = OpenCV", e_p < 1e-6 and e_j < 1e-6, f"max {e_p:.1e} px, Jacobian {e_j:.1e}")

th = rng.uniform(0, np.radians(85), 20000)
az = rng.uniform(-np.pi, np.pi, 20000)
XF = np.c_[np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)] * rng.uniform(0.3, 10, (20000, 1))
uvf, Jf = cv2.fisheye.projectPoints(XF[:, None], np.zeros(3), np.zeros(3), KF, DF)
e_pf = np.abs(cam.project(XF, KF, DF, "equidistant") - uvf[:, 0]).max()
Jft = Jf[:, 11:14].reshape(-1, 2, 3)
e_jf = np.abs(cam.project_jacobian(XF, KF, DF, "equidistant") - Jft).max() / np.abs(Jft).max()
R.check("P2 equidistant projection and Jacobian = OpenCV fisheye", e_pf < 1e-6 and e_jf < 1e-6,
        f"max {e_pf:.1e} px, Jacobian {e_jf:.1e}")
R["p_proj_err"], R["p_jac_err"] = f"{max(e_p, e_pf):.0e}", f"{max(e_j, e_jf):.0e}"
uvF = np.stack(np.meshgrid(np.arange(512.0), np.arange(512.0)), -1).reshape(-1, 2)
thF = np.arccos(np.clip(cam.unproject(uvF, KF, DF, "equidistant")[:, 2], -1, 1))
R["tumvi_max_deg"], R["tumvi_beyond90_pct"] = f"{np.degrees(thF.max()):.0f}", f"{100 * np.mean(thF >= np.pi / 2):.1f}"

# ---- undistortion of every EuRoC pixel
uv_all = np.stack(np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float)), -1).reshape(-1, 2)
xd_all = cam.pixel_to_normalised(uv_all, K)
xn_all, _ = cam.undistort(xd_all, D)
back = cam.project(np.c_[xn_all, np.ones(len(xn_all))], K, D)
e_rt = np.abs(back - uv_all).max()
ref = cv2.undistortPointsIter(uv_all[:, None], K, D, None, None, CRIT)[:, 0]
e_cvu = np.abs(xn_all - ref).max() * K[0, 0]
R.check("P3 undistortion round trip and = OpenCV iterative", e_rt < 1e-6 and e_cvu < 1e-4,
        f"round trip {e_rt:.1e} px, against OpenCV {e_cvu:.1e} px")
default5 = cv2.undistortPoints(uv_all[:, None], K, D)[:, 0]          # OpenCV's default: 5 fixed-point iterations
e_def = np.linalg.norm((default5 - xn_all) * [K[0, 0], K[1, 1]], axis=1)
R["cv_default_max_px"], R["cv_default_gt01_pct"] = f"{e_def.max():.2f}", f"{100 * np.mean(e_def > 0.1):.1f}"
newton_curve = []
for it in range(1, 7):
    xi, _ = cam.undistort(xd_all, D, iters=it)
    newton_curve.append(np.linalg.norm((xi - xn_all) * [K[0, 0], K[1, 1]], axis=1).max())
R["newton_iters_1e6"] = int(np.argmax(np.array(newton_curve) < 1e-6)) + 1
mx, my = cam.undistort_map(K, D, (W, H))
cx_, cy_ = cv2.initUndistortRectifyMap(K, D, None, K, (W, H), cv2.CV_32FC1)
e_map = max(np.abs(mx - cx_).max(), np.abs(my - cy_).max())
R.check("P4 undistortion map = OpenCV", e_map < 1e-3, f"max {e_map:.1e} px")

# ---- rectification of EuRoC's raw pair (S1, S2)
K1, D1, _, _ = cam.euroc_camera(cam="cam1")
TB0, TB1 = (datasets.yaml_T(datasets.euroc_dir() / c / "sensor.yaml") for c in ("cam0", "cam1"))
T10 = pose.inv_T(TB1) @ TB0
Rr0, Rr1, br = cam.rectifying_rotations(T10[:3, :3], T10[:3, 3])
cvr = cv2.stereoRectify(K, D, K1, D1, (W, H), T10[:3, :3], T10[:3, 3], alpha=0)
Kn = cvr[2][:, :3]
e_rot = max(np.abs(Rr0 - cvr[0]).max(), np.abs(Rr1 - cvr[1]).max(), abs(br + cvr[3][0, 3] / cvr[3][0, 0]))
maps_cv, Kv, bv, _ = vo.euroc_rectify()                                # what every EuRoC stereo chapter uses
e_rmap = max(np.abs(np.array(cam.rectify_map(Ki, Di, Ri, Kn, (W, H))) - np.array(mc)).max()
             for Ki, Di, Ri, mc in ((K, D, Rr0, maps_cv[0]), (K1, D1, Rr1, maps_cv[1])))
R.check("S1 rectification = OpenCV", e_rot < 1e-12 and e_rmap <= np.spacing(np.float32(W)) and np.array_equal(Kn, Kv),
        f"rotations and baseline {e_rot:.1e}, maps {e_rmap:.1e} px")
rr = np.random.default_rng(20261222)
X0 = np.c_[rr.uniform(-0.6, 0.6, 5000), rr.uniform(-0.4, 0.4, 5000), np.ones(5000)] * rr.uniform(1, 10, (5000, 1))
raw0, raw1 = cam.project(X0, K, D), cam.project(X0 @ T10[:3, :3].T + T10[:3, 3], K1, D1)


def to_rectified(uv, Ki, Di, Ri):
    y = np.c_[cam.undistort(cam.pixel_to_normalised(uv, Ki), Di)[0], np.ones(len(uv))] @ Ri.T
    return y[:, :2] / y[:, 2:] * [Kn[0, 0], Kn[1, 1]] + Kn[:2, 2]


rec0, rec1 = to_rectified(raw0, K, D, Rr0), to_rectified(raw1, K1, D1, Rr1)
dv_raw, dv_rec = raw0[:, 1] - raw1[:, 1], rec0[:, 1] - rec1[:, 1]
R.check("S2 rectified rows are equal", np.abs(dv_rec).max() < 1e-6, f"max {np.abs(dv_rec).max():.1e} px, raw rows up to "
        f"{np.abs(dv_raw).max():.1f} px apart")
R["rect_rot_err"], R["rect_map_err"] = f"{e_rot:.0e}", f"{e_rmap:.0e}"
R["rect_f"], R["rect_b"] = f"{Kn[0, 0]:.1f}", f"{br:.4f}"
R["rect_deg0"], R["rect_deg1"] = (f"{np.degrees(np.linalg.norm(pose.R_to_rotvec(Q))):.2f}" for Q in (Rr0, Rr1))
R["rect_deg10"] = f"{np.degrees(np.linalg.norm(pose.R_to_rotvec(T10[:3, :3]))):.2f}"
R["rect_raw_lo"], R["rect_raw_hi"] = f"{dv_raw.min():.1f}", f"{dv_raw.max():.1f}"

# ---- where EuRoC's distortion matters, in pixels
pix_un = xn_all * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
shift = np.linalg.norm(pix_un - uv_all, axis=1).reshape(H, W)
r_pix = np.linalg.norm(uv_all - K[:2, 2], axis=1).reshape(H, W)
R["eu_shift_max_px"], R["eu_shift_gt1_pct"] = f"{shift.max():.1f}", f"{100 * np.mean(shift > 1):.0f}"
R["eu_shift_gt10_pct"] = f"{100 * np.mean(shift > 10):.0f}"
R["eu_r_at_1px"] = f"{r_pix[shift > 1].min():.0f}"
X_un = np.c_[xn_all, np.ones(len(xn_all))]
tang = np.linalg.norm(cam.project(X_un, K, D) - cam.project(X_un, K, [D[0], D[1], 0, 0]), axis=1)
no_k2 = np.linalg.norm(cam.project(X_un, K, D) - cam.project(X_un, K, [D[0], 0, D[2], D[3]]), axis=1)
R["eu_tangential_max_px"], R["eu_k2_max_px"] = f"{tang.max():.2f}", f"{no_k2.max():.1f}"
R["eu_K"] = f"{K[0, 0]}, {K[1, 1]}, {K[0, 2]}, {K[1, 2]}"
R["eu_D"] = ", ".join(f"{d:g}" for d in D)
R.data("grid", {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "k1": D[0], "k2": D[1], "w": W, "h": H})

tick("models")
# ================================================================ Zhang's own simulation
KZ = np.array([[1250, 1.09083, 255], [0, 900, 255], [0, 0, 1.0]])
gx, gy = np.meshgrid(np.linspace(0, 18, 10), np.linspace(0, 25, 14))
PZ = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
planes = [([20, 0, 0], [-9, -12.5, 500]), ([0, 20, 0], [-9, -12.5, 510]),
          (np.array([-30, -30, -15]) / np.sqrt(5), [-10.5, -12.5, 525])]


def zhang_sim(tz_scale):
    """Zhang's Sect. 5.1 experiment; tz_scale multiplies every t_z. Returns mean errors and closed-form failures."""
    truth = [cam.project(PZ @ pose.rotvec_to_R(np.radians(r)).T + np.multiply(t, [1, 1, tz_scale]), KZ) for r, t in planes]
    errs, n_fail = [], 0
    for _ in range(100):
        obs = np.array([u + rng.normal(0, 0.5, u.shape) for u in truth])
        try:
            Ke = cam.calibrate(PZ, obs, n_dist=0, skew=True, uncertainty=False)["K"]
        except ValueError:                            # the closed form returned no K
            n_fail += 1
            continue
        errs.append([abs(Ke[0, 0] / 1250 - 1), abs(Ke[1, 1] / 900 - 1), abs(Ke[0, 2] - 255), abs(Ke[1, 2] - 255)])
    return np.mean(errs, 0), n_fail, np.ptp(truth[0], axis=0)


errs, z_fail, z_extent = zhang_sim(1.0)
R.check("Z1 Zhang's printed simulation result", errs[0] < 0.003 and errs[1] < 0.003 and errs[2] < 2 and errs[3] < 2,
        f"alpha {100 * errs[0]:.3f} %, beta {100 * errs[1]:.3f} %, u0 {errs[2]:.2f} px, v0 {errs[3]:.2f} px, "
        f"closed form failed in {z_fail} of 100 trials")
R["z_alpha_pct"], R["z_beta_pct"] = f"{100 * errs[0]:.1f}", f"{100 * errs[1]:.1f}"
R["z_u0_px"], R["z_v0_px"], R["z_fail"] = f"{errs[2]:.0f}", f"{errs[3]:.0f}", z_fail
R["z_extent_px"] = f"{z_extent[0]:.0f} x {z_extent[1]:.0f}"
# ---- post hoc, written on 2026-12-17 after Z1's geometry was found to give a 45 px pattern (see ledger.md)
errs10, z_fail10, z_extent10 = zhang_sim(0.1)
R.check("Z2 (post hoc) Zhang's result with every t_z divided by 10",
        errs10[0] < 0.003 and errs10[1] < 0.003 and errs10[2] < 2 and errs10[3] < 2,
        f"alpha {100 * errs10[0]:.3f} %, beta {100 * errs10[1]:.3f} %, u0 {errs10[2]:.2f} px, v0 {errs10[3]:.2f} px, "
        f"closed form failed in {z_fail10} of 100 trials")
R["z10_alpha_pct"], R["z10_beta_pct"] = f"{100 * errs10[0]:.2f}", f"{100 * errs10[1]:.2f}"
R["z10_u0_px"], R["z10_v0_px"], R["z10_fail"] = f"{errs10[2]:.2f}", f"{errs10[3]:.2f}", z_fail10
R["z10_extent_px"] = f"{z_extent10[0]:.0f} x {z_extent10[1]:.0f}"
# ---- Z2r, registered after the decision of 2026-12-20 (docstring): measured over predicted error, new seed
rng_z = np.random.default_rng(20261220)
truth10 = [cam.project(PZ @ pose.rotvec_to_R(np.radians(r)).T + np.multiply(t, [1, 1, 0.1]), KZ) for r, t in planes]
fit0 = cam.calibrate(PZ, np.array(truth10), n_dist=0, skew=True)
sd_z = np.sqrt(np.diag(cam.covariance(fit0["J"], 0.5 ** 2))[:4])
pred_z = np.sqrt(2 / np.pi) * sd_z / np.array([1250, 900, 1, 1])          # E|e| of a Gaussian, alpha and beta relative
ez, nz_fail = [], 0
for _ in range(100):
    obs = np.array([u + rng_z.normal(0, 0.5, u.shape) for u in truth10])
    try:
        Ke = cam.calibrate(PZ, obs, n_dist=0, skew=True, uncertainty=False)["K"]
    except ValueError:
        nz_fail += 1
        continue
    ez.append([abs(Ke[0, 0] / 1250 - 1), abs(Ke[1, 1] / 900 - 1), abs(Ke[0, 2] - 255), abs(Ke[1, 2] - 255)])
ratio_z = np.mean(ez, 0) / pred_z
tol_z = 2.5 * np.sqrt(1 - 2 / np.pi) / np.sqrt(2 / np.pi) / np.sqrt(len(ez))
R.check("Z2r Zhang's geometry with t_z / 10: mean error / covariance prediction (registered after the decision "
        "of 2026-12-20)", bool(np.all(np.abs(ratio_z - 1) <= tol_z)),
        f"ratios alpha {ratio_z[0]:.3f}, beta {ratio_z[1]:.3f}, u0 {ratio_z[2]:.3f}, v0 {ratio_z[3]:.3f} in "
        f"[{1 - tol_z:.3f}, {1 + tol_z:.3f}]; predicted {100 * pred_z[0]:.3f} %, {100 * pred_z[1]:.3f} %, "
        f"{pred_z[2]:.2f} px, {pred_z[3]:.2f} px; closed form failed in {nz_fail} of 100")
R["z2r_ratio"] = ", ".join(f"{q:.2f}" for q in ratio_z)
R["z2r_lo"], R["z2r_hi"] = f"{1 - tol_z:.2f}", f"{1 + tol_z:.2f}"
R["z2r_pred_alpha"], R["z2r_pred_beta"] = f"{100 * pred_z[0]:.3f}", f"{100 * pred_z[1]:.3f}"
R["z2r_pred_u0"], R["z2r_pred_v0"] = f"{pred_z[2]:.2f}", f"{pred_z[3]:.2f}"
fails = {}
for deg in (5, 45):           # Zhang's orientation experiment, closed form only, in the t_z / 10 geometry of Z2
    n_fail = 0
    for _ in range(100):
        Hs = []
        for t in [[-9, -12.5, 50], [-9, -12.5, 51], [-10.5, -12.5, 52.5]]:
            a = rng.normal(size=3); a /= np.linalg.norm(a)
            u = cam.project(PZ @ pose.rotvec_to_R(np.radians(deg) * a).T + t, KZ) + rng.normal(0, 0.5, (len(PZ), 2))
            Hs.append(cam.homography(PZ[:, :2], u))
        n_fail += cam.zhang_closed_form(Hs) is None
    fails[deg] = n_fail
R["z_fail5_pct"], R["z_fail45_pct"] = fails[5], fails[45]

tick("zhang")
# ================================================================ rendered checkerboards through EuRoC cam0
NX, NY, SQ = 9, 6, 0.04
gx, gy = np.meshgrid(np.arange(NX) * SQ, np.arange(NY) * SQ)
PB = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]       # OpenCV's corner order: rows of NX, row by row
SS = 3                                                       # 3 x 3 samples per pixel against aliasing
sub = np.stack(np.meshgrid(np.arange(W * SS) / SS - (SS - 1) / (2 * SS), np.arange(H * SS) / SS - (SS - 1) / (2 * SS)), -1)
rays = cv2.undistortPointsIter(sub.reshape(-1, 1, 2), K, D, None, None, CRIT)[:, 0]   # OpenCV, not slamfoundry
rays = np.c_[rays, np.ones(len(rays))]


def truth_uv(Rb, tb, P=PB):
    return cv2.projectPoints(P, cv2.Rodrigues(Rb)[0], tb, K, D)[0][:, 0]


def render(Rb, tb):
    n, c0 = Rb[:, 2], tb
    lam = (n @ c0) / (rays @ n)
    Pb = (lam[:, None] * rays - c0) @ Rb                     # board coordinates of each ray's hit
    bx, by = Pb[:, 0] / SQ, Pb[:, 1] / SQ
    on_sq = (bx >= -1) & (bx < NX) & (by >= -1) & (by < NY)
    on_board = (bx >= -1.6) & (bx < NX + 0.6) & (by >= -1.6) & (by < NY + 0.6) & (lam > 0)
    val = np.where(on_board, 1.0, 0.35)
    val = np.where(on_sq & ((np.floor(bx) + np.floor(by)) % 2 == 0), 0.0, val)
    img = val.reshape(H, SS, W, SS).mean((1, 3))
    img = cv2.GaussianBlur(img, (0, 0), 0.5)
    return np.clip(25 + 200 * img + rng.normal(0, 2.0, img.shape), 0, 255).round().astype(np.uint8)


def make_pose(tilt_deg):
    for _ in range(1000):
        a = rng.uniform(0, 2 * np.pi)
        Rb = pose.rotvec_to_R(np.radians(tilt_deg) * np.array([np.cos(a), np.sin(a), 0])) @ \
            pose.rotvec_to_R([0, 0, rng.uniform(-0.6, 0.6)])
        target = np.array([rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H])
        ray = cam.unproject(target[None], K, D)[0]
        centre = np.array([(NX - 1) * SQ / 2, (NY - 1) * SQ / 2, 0])
        tb = rng.uniform(0.40, 0.75) * ray / ray[2] - Rb @ centre
        rim = np.array([[x, y, 0] for x in (-1.6 * SQ, (NX + 0.6) * SQ) for y in (-1.6 * SQ, (NY + 0.6) * SQ)])
        u = truth_uv(Rb, tb, rim)
        if (u > 5).all() and (u[:, 0] < W - 5).all() and (u[:, 1] < H - 5).all():
            return Rb, tb
    raise RuntimeError("no pose found")


def detect(img, Rb, tb):
    ok, c = cv2.findChessboardCorners(img, (NX, NY), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    c = cv2.cornerSubPix(img, c, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-6))[:, 0]
    # the board's 180 deg symmetry leaves OpenCV's starting corner ambiguous; the truth only picks the ordering
    g, tru = c.reshape(NY, NX, 2), truth_uv(Rb, tb)
    best = min((g, g[::-1, ::-1], g[::-1], g[:, ::-1]), key=lambda q: np.abs(q.reshape(-1, 2) - tru).max())
    best = best.reshape(-1, 2)
    return best if np.abs(best - tru).max() < 2 else None


def view_set(tilt_lo, tilt_hi, n=15):
    poses, uvs, imgs, dropped = [], [], [], 0
    while len(poses) < n:
        Rb, tb = make_pose(rng.uniform(tilt_lo, tilt_hi))
        img = render(Rb, tb)
        c = detect(img, Rb, tb)
        if c is None:
            dropped += 1
            continue
        poses.append((Rb, tb)); uvs.append(c); imgs.append(img)
    return poses, np.array(uvs), imgs, dropped


tilted, uv_t, img_t, drop_t = view_set(20, 45)
frontal, uv_f, img_f, drop_f = view_set(0, 0)
R["cal_dropped"] = drop_t + drop_f
det_err = np.concatenate([u - truth_uv(*p) for p, u in zip(tilted + frontal, list(uv_t) + list(uv_f))])
R["det_err_rms_px"] = f"{np.sqrt((det_err ** 2).sum(1).mean()):.3f}"
truth_init = lambda ps: (K, D, [pose.R_to_rotvec(Rb) for Rb, _ in ps], [tb for _, tb in ps])
n_int = 8
names = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"]
ptrue = np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], D]

tick("render")
mine = cam.calibrate(PB, uv_t)
obj = [PB.astype(np.float32)] * len(uv_t)
imgp = [u.astype(np.float32)[:, None] for u in uv_t]
cv_out = cv2.calibrateCameraExtended(obj, imgp, (W, H), None, None, flags=cv2.CALIB_FIX_K3,
                                     criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-15))
_, Kc, Dc, _, _, sd_cv, _, _ = cv_out
pc = np.r_[Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2], Dc.ravel()[:4]]
pm = mine["p"][:n_int]
dd = np.abs(pm - pc)
R.check("C1 slamfoundry calibration = cv2.calibrateCamera", (dd[:4] < 0.01).all() and (dd[4:] < 1e-4).all(),
        "differences " + ", ".join(f"{n} {d:.1e}" for n, d in zip(names, dd)))
sd = np.sqrt(np.diag(mine["cov"])[:n_int])
z_true = (pm - ptrue) / sd
R.check("C2 calibration within 3 sigma of the truth", (np.abs(z_true[:4]) < 3).all(),
        ", ".join(f"{n} {e:+.3f} px ({z:+.1f} sigma)" for n, e, z in zip(names[:4], pm[:4] - ptrue[:4], z_true[:4])))
ratio_sd = sd[:4] / sd_cv.ravel()[:4]
R.check("C3 standard deviations = OpenCV's", (np.abs(ratio_sd - 1) < 0.10).all(),
        "slamfoundry / OpenCV: " + ", ".join(f"{n} {r:.3f}" for n, r in zip(names, ratio_sd)))
R["cal_rms_px"], R["cal_cv_rms_px"] = f"{mine['rms']:.3f}", f"{cv_out[0]:.3f}"
for i, n in enumerate(names[:4]):
    R[f"cal_{n}"], R[f"cal_{n}_sd"], R[f"cal_{n}_err"] = f"{pm[i]:.2f}", f"{sd[i]:.2f}", f"{pm[i] - ptrue[i]:+.2f}"
R["cal_max_d_px"] = f"{dd[:4].max():.0e}"
R["cal_sd_ratio"] = f"{ratio_sd.min():.2f} to {ratio_sd.max():.2f}"

tick("C1-C3")
# ---- C4: Monte Carlo against the covariance at the truth
cal_t = cam.Calibration(15)
p_t = cal_t.pack(*truth_init(tilted))
uv_exact = np.array([truth_uv(*p) for p in tilted])
J_t = cal_t.jacobian(p_t, PB, uv_exact)
sd_pred = 0.3 * np.sqrt(np.diag(cam.covariance(J_t)))
mc = np.array([cam.calibrate(PB, uv_exact + rng.normal(0, 0.3, uv_exact.shape), uncertainty=False)["p"][:n_int]
               for _ in range(100 if SMOKE else 200)])
mc_ratio = mc[:, 0].std(ddof=1) / sd_pred[0]
R.check("C4 Monte Carlo spread = covariance", 0.8 < mc_ratio < 1.25,
        f"fx spread {mc[:, 0].std(ddof=1):.3f} px, predicted {sd_pred[0]:.3f} px, ratio {mc_ratio:.3f}")
R["mc_fx_sd"], R["mc_fx_pred"], R["mc_ratio"] = f"{mc[:, 0].std(ddof=1):.3f}", f"{sd_pred[0]:.3f}", f"{mc_ratio:.2f}"

tick("C4")
# ---- C5: the parallel views at the truth
cal_f = cam.Calibration(15)
p_f = cal_f.pack(*truth_init(frontal))
uv_fx = np.array([truth_uv(*p) for p in frontal])
J_f = cal_f.jacobian(p_f, PB, uv_fx)
col_f, col_t = np.linalg.norm(J_f, axis=0), np.linalg.norm(J_t, axis=0)
_, s_f, Vt_f = np.linalg.svd(J_f / col_f)
s_t = np.linalg.svd(J_t / col_t, compute_uv=False)
pred = np.zeros(len(p_f))
pred[:8] = [K[0, 0], K[1, 1], 0, 0, 2 * D[0], 4 * D[1], D[2], D[3]]
pred[8 + 5::6] = p_f[8 + 5::6]                               # t_z of every view
w = pred * col_f
cosn = abs(w @ Vt_f[-1]) / np.linalg.norm(w)
R.check("C5 parallel views: focal length unobservable, in the derived direction",
        s_f[-1] / s_f[0] < 1e-8 and s_t[-1] / s_t[0] > 1e-5 and cosn > 0.999,
        f"sigma_min/sigma_max parallel {s_f[-1] / s_f[0]:.1e}, tilted {s_t[-1] / s_t[0]:.1e}, |cos| {cosn:.6f}")
R["sv_parallel"], R["sv_tilted"], R["sv_parallel_2nd"] = f"{s_f[-1] / s_f[0]:.0e}", f"{s_t[-1] / s_t[0]:.0e}", f"{s_f[-2] / s_f[0]:.0e}"
R["null_cos"] = f"{cosn:.6f}"
R["zhang_parallel"] = "fails" if cam.zhang_closed_form([cam.homography(PB[:, :2], u) for u in uv_f], skew=False) is None else "returns a K"
try:
    cvf = cv2.calibrateCameraExtended(obj, [u.astype(np.float32)[:, None] for u in uv_f], (W, H), None, None,
                                      flags=cv2.CALIB_FIX_K3)
    R["cv_parallel_fx"], R["cv_parallel_fx_sd"] = f"{cvf[1][0, 0]:.0f}", f"{cvf[5][0, 0]:.3f}"
    R["cv_parallel_rms"] = f"{cvf[0]:.3f}"
except cv2.error as ex:
    R["cv_parallel_fx"], R["cv_parallel_fx_sd"], R["cv_parallel_rms"] = "error", "error", str(ex).splitlines()[-1][:60]

# ---- C6: profile over focal length, on the rendered corners


def compensated(ps, s):
    """The derived null direction, followed to a finite scale s: f, t_z, k1, k2, p scale as s, s, s^2, s^4, s."""
    rv = [pose.R_to_rotvec(Rb) for Rb, _ in ps]
    tv = [tb * [1, 1, s] for _, tb in ps]
    return np.array([[s * K[0, 0], 0, K[0, 2]], [0, s * K[1, 1], K[1, 2]], [0, 0, 1]]), \
        np.array([D[0] * s**2, D[1] * s**4, D[2] * s, D[3] * s]), rv, tv


free_f = cam.calibrate(PB, uv_f, init=truth_init(frontal))
R["free_par_fx_sd"] = f"{np.sqrt(free_f['cov'][0, 0]):.0f}"
scales = np.round(np.linspace(0.7, 1.3, 13), 2)
prof = {"tilted": [], "parallel": []}
for s in scales:
    for name, ps, uvs in (("tilted", tilted, uv_t), ("parallel", frontal, uv_f)):
        init = compensated(ps, s)
        prof[name].append(cam.calibrate(PB, uvs, init=init, fixed_f=[s * K[0, 0], s * K[1, 1]], uncertainty=False)["rms"])
prof = {k: np.array(v) for k, v in prof.items()}
i08, i12 = int(np.argmin(np.abs(scales - 0.8))), int(np.argmin(np.abs(scales - 1.2)))
rp = prof["parallel"][[i08, i12]] / free_f["rms"]
rt = prof["tilted"][[i08, i12]] / mine["rms"]
R.check("C6 profile: flat for parallel views, sharp for tilted views", (np.abs(rp - 1) < 0.01).all() and (rt > 5).all(),
        f"parallel RMS ratio at 0.8 f, 1.2 f: {rp[0]:.4f}, {rp[1]:.4f}; tilted {rt[0]:.1f}, {rt[1]:.1f}")
R["prof_par_ratio"] = f"{max(abs(rp - 1)) * 100:.2f}"
R["prof_tilt_ratio"] = f"{rt.min():.0f}"
R["free_par_fx"], R["free_par_rms"] = f"{free_f['K'][0, 0]:.1f}", f"{free_f['rms']:.3f}"

tick("C5-C6")
# ---- the covariance's view of focal length against tilt, and where it stops holding
tilts = [0.5, 1, 2, 5, 10, 20, 30, 45]
sd_curve, mc_curve = [], {}
for tdeg in tilts:
    ps = [make_pose(tdeg) for _ in range(15)]
    cal_s = cam.Calibration(15)
    ps0 = cal_s.pack(*truth_init(ps))
    uv0 = np.array([truth_uv(*p) for p in ps])
    Js = cal_s.jacobian(ps0, PB, uv0)
    sd_curve.append(0.3 * np.sqrt(cam.covariance(Js)[0, 0]))
    if tdeg in (1, 5, 20):
        runs = [cam.calibrate(PB, uv0 + rng.normal(0, 0.3, uv0.shape), init=truth_init(ps), uncertainty=False)
                for _ in range(25 if SMOKE else 100)]
        mc_curve[tdeg] = np.std([o["p"][0] for o in runs], ddof=1)
        R[f"tilt_cap_{tdeg}"] = sum(o["nfev"] >= 200 for o in runs)      # solves stopped by the evaluation cap
R["tilt_sd_1"], R["tilt_sd_5"], R["tilt_sd_20"] = (f"{sd_curve[tilts.index(t)]:.2f}" for t in (1, 5, 20))
R["tilt_mc_1"], R["tilt_mc_5"], R["tilt_mc_20"] = (f"{mc_curve[t]:.2f}" for t in (1, 5, 20))

tick("tilt sweep")
# ================================================================ KITTI stereo against the Velodyne
cal = datasets.kitti_calib("00")
f, b = cam.stereo_from_P(cal["P0"], cal["P1"])
t2 = np.linalg.solve(cal["P2"][:, :3], cal["P2"][:, 3])        # P2 = K [I | t2]
_, b23 = cam.stereo_from_P(cal["P2"], cal["P3"])
R.check("K1 baselines from the projection matrices", abs(b - 0.54) <= 0.01 and abs(np.linalg.norm(t2) - 0.06) <= 0.01,
        f"b01 {b:.4f} m, camera 2 offset {np.linalg.norm(t2):.4f} m, b23 {b23:.4f} m")
R["k_f"], R["k_b"], R["k_fb"], R["k_t2"], R["k_b23"] = f"{f:.3f}", f"{b:.4f}", f"{f * b:.1f}", f"{np.linalg.norm(t2):.3f}", f"{b23:.4f}"
Tcv = cal["T_cam0_velo"]
frames = [0, 900, 1800, 2700, 3600] if SMOKE else list(range(0, 4541, 90))
zv, ds, fr = [], [], []
for i in frames:
    L = (datasets.kitti_image(i, 0) * 255).round().astype(np.uint8)
    Rr = (datasets.kitti_image(i, 1) * 255).round().astype(np.uint8)
    disp = cam.sgbm_disparity(L, Rr)
    Xc = pose.transform(Tcv, datasets.kitti_velodyne(i)[:, :3])
    Xc = Xc[Xc[:, 2] > 1.0]
    u = cam.project(Xc, cal["P0"][:, :3])
    ui, vi = np.round(u[:, 0]).astype(int), np.round(u[:, 1]).astype(int)
    inside = (ui >= 0) & (ui < L.shape[1]) & (vi >= 0) & (vi < L.shape[0])
    zv.append(Xc[inside, 2]); ds.append(disp[vi[inside], ui[inside]]); fr.append(np.full(inside.sum(), i))
    if i == 0:
        ex_img, ex_disp, ex_uv, ex_z = L, disp, u[inside], Xc[inside, 2]
zv, ds, fr = np.concatenate(zv), np.concatenate(ds), np.concatenate(fr)
valid = np.isfinite(ds)
zs = cam.depth_from_disparity(ds, f, b)
err = zs - zv
derr = ds - f * b / zv
edges = np.array([3, 5, 7.5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80])
rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (zv >= lo) & (zv < hi)
    v = m & valid
    e, de = err[v], derr[v]
    rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), nv=int(v.sum()), zmed=np.median(zv[v]) if v.any() else np.nan,
                     med=np.median(e) if v.any() else np.nan,
                     sz=1.4826 * np.median(np.abs(e - np.median(e))) if v.any() else np.nan,
                     sd=1.4826 * np.median(np.abs(de - np.median(de))) if v.any() else np.nan,
                     dmed=np.median(de) if v.any() else np.nan,
                     out=np.mean(np.abs(de) > 3) if v.any() else np.nan))
for r in rows:
    print(f"BIN {r['lo']:5.1f}-{r['hi']:5.1f} m  n {r['n']:7d} valid {r['nv']:7d}  median err {r['med']:+.3f} m  "
          f"spread z {r['sz']:.3f} m  spread d {r['sd']:.3f} px  median d {r['dmed']:+.3f} px  |d err|>3px {r['out']:.3f}")
near = [r for r in rows if r["lo"] >= 5 and r["hi"] <= 20]
R.check("K2 stereo depth unbiased against the Velodyne, 5 to 20 m", all(abs(r["med"]) < 0.10 for r in near),
        ", ".join(f"{r['lo']:g}-{r['hi']:g} m {r['med']:+.3f}" for r in near))
fit = [r for r in rows if r["lo"] >= 10 and r["hi"] <= 40 and r["nv"] >= 200]
p_exp = np.polyfit(np.log([r["zmed"] for r in fit]), np.log([r["sz"] for r in fit]), 1)[0] if len(fit) >= 4 else np.nan
R.check("K3 depth spread grows as z^2", abs(p_exp - 2) <= 0.3, f"p = {p_exp:.2f} over {len(fit)} bins")
sd_pool = 1.4826 * np.median(np.abs(derr[valid & (zv >= 10) & (zv < 20)] - np.median(derr[valid & (zv >= 10) & (zv < 20)])))
R["k_p"], R["k_sigma_d"], R["k_frames"], R["k_points"] = f"{p_exp:.2f}", f"{sd_pool:.2f}", len(frames), int(valid.sum())
R["k_valid_pct"] = f"{100 * valid.mean():.0f}"
R["k_z10pct"] = f"{0.1 * f * b / sd_pool:.0f}"
R["k_zmin"] = f"{f * b / 127:.1f}"                  # SGBM searches disparities 0 to 127 px
for r in rows:
    key = f"{r['lo']:g}_{r['hi']:g}".replace(".", "p")
    R[f"k_sz_{key}"], R[f"k_sd_{key}"], R[f"k_med_{key}"] = f"{r['sz']:.3f}", f"{r['sd']:.2f}", f"{r['med']:+.3f}"
    R[f"k_n_{key}"], R[f"k_out_{key}"] = r["nv"], f"{100 * r['out']:.1f}"
    R[f"k_pred_{key}"] = f"{cam.depth_sigma(r['zmed'], f, b, sd_pool):.3f}"
mid = [r for r in rows if r["lo"] >= 10 and r["hi"] <= 40]
R["k_nall_min"], R["k_nall_max"] = min(r["n"] for r in mid), max(r["n"] for r in mid)
far = [r["dmed"] for r in rows if r["lo"] >= 25]
R["k_dmed_far"] = f"{min(far):+.2f} to {max(far):+.2f}"

tick("kitti")
# ================================================================ numbers the reader's exercise.py reproduces
Xe = np.array([[0.7, 0.45, 1.0]])
R["ex_proj_u"], R["ex_proj_v"] = (f"{v:.6f}" for v in cam.project(Xe, K, D)[0])
xe, _ = cam.undistort(cam.pixel_to_normalised(np.array([[0.0, 0.0]]), K), D)
R["ex_undist_x"], R["ex_undist_y"] = f"{xe[0, 0]:.8f}", f"{xe[0, 1]:.8f}"
R["ex_corner_shift_px"] = f"{np.linalg.norm(xe[0] * [K[0, 0], K[1, 1]] + K[:2, 2]):.6f}"
m0 = (fr == 0) & valid & (zv >= 5) & (zv < 20)
R["ex_k0_n"], R["ex_k0_med_m"] = int(m0.sum()), f"{np.median(err[m0]):.6f}"
R["ex_k0_spread_m"] = f"{1.4826 * np.median(np.abs(err[m0] - np.median(err[m0]))):.6f}"

# ================================================================ figures
f1, ax = plt.subplots(1, 2, figsize=(10, 3.4))
raw = cv2.imread(str(sorted((datasets.euroc_dir() / "cam0" / "data").glob("*.png"))[1000]), cv2.IMREAD_GRAYSCALE)
ax[0].imshow(raw, cmap="gray"); ax[0].set_title("EuRoC V2_01 cam0, as recorded")
ax[1].imshow(cv2.remap(raw, mx, my, cv2.INTER_LINEAR), cmap="gray"); ax[1].set_title("undistorted with the sensor.yaml model")
for a in ax:
    a.set_axis_off()
R.fig(f1, "euroc-undistort")

f2, ax = plt.subplots(figsize=(6.4, 4.0))
im = ax.imshow(shift, cmap="viridis")
cs = ax.contour(shift, levels=[1, 5, 10, 20, 40], colors="white", linewidths=0.8)
ax.clabel(cs, fmt="%g px", fontsize=8)
ax.set_title("pixel shift between raw and undistorted image, EuRoC cam0")
ax.set_axis_off()
f2.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("shift (px)")
R.fig(f2, "euroc-shift")

f3, ax = plt.subplots(2, 3, figsize=(10, 4.6))
for a, img in zip(ax[0], img_t[:3]):
    a.imshow(img, cmap="gray"); a.set_axis_off()
for a, img in zip(ax[1], img_f[:3]):
    a.imshow(img, cmap="gray"); a.set_axis_off()
ax[0, 0].set_title("tilted views (20 to 45°)", loc="left")
ax[1, 0].set_title("parallel views (all facing the camera)", loc="left")
R.fig(f3, "calib-views")

f4, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(scales, prof["tilted"], color=C[0], marker="o", ms=3, label="tilted views")
ax[0].plot(scales, prof["parallel"], color=C[1], ls="--", marker="s", ms=3, label="parallel views")
ax[0].axvline(1.0, color=REF, lw=0.8, ls=":")
ax[0].set_yscale("log"); ax[0].set_xlabel("focal length held at (× truth)"); ax[0].set_ylabel("RMS reprojection error (px)")
ax[0].set_yticks([0.1, 0.2, 0.5, 1.0], ["0.1", "0.2", "0.5", "1"])
ax[0].legend(loc="center left", bbox_to_anchor=(0, 0.22))
ax[1].plot(tilts, sd_curve, color=C[0], marker="o", ms=3, label="covariance, 0.3 px noise")
ax[1].plot(list(mc_curve), list(mc_curve.values()), ls="none", marker="x", ms=8, color=REF, label="Monte Carlo, 100 runs")
ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].set_xticks([0.5, 1, 2, 5, 10, 20, 45], ["0.5", "1", "2", "5", "10", "20", "45"]); ax[1].minorticks_off()
ax[1].set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
ax[1].set_xlabel("tilt of every view (deg)"); ax[1].set_ylabel("standard deviation of fx (px)")
ax[1].legend(loc="upper right")
R.fig(f4, "calib-observability")

f5, ax = plt.subplots(2, 1, figsize=(10, 5.6))
ax[0].imshow(ex_disp, cmap="magma", vmin=0, vmax=64); ax[0].set_axis_off()
ax[0].set_title("SGBM disparity, KITTI 00 frame 0 (black: no match)")
ax[1].imshow(ex_img, cmap="gray"); ax[1].set_axis_off()
sc = ax[1].scatter(ex_uv[:, 0], ex_uv[:, 1], c=ex_z, s=0.3, cmap="viridis", vmin=0, vmax=50)
ax[1].set_title("Velodyne points in the same image, coloured by depth")
f5.colorbar(sc, ax=ax[1], fraction=0.025, pad=0.01).set_label("depth (m)")
R.fig(f5, "kitti-stereo")

f6, ax = plt.subplots(1, 2, figsize=(10, 3.6))
zz = np.array([r["zmed"] for r in rows]); szz = np.array([r["sz"] for r in rows]); sdd = np.array([r["sd"] for r in rows])
zline = np.linspace(3, 80, 200)
ax[0].plot(zz, szz, "o", color=C[0], ms=5, label="measured (1.4826 MAD)")
ax[0].plot(zline, cam.depth_sigma(zline, f, b, sd_pool), color=REF, lw=1.2, ls="--",
           label=f"$z^2\\sigma_d/(fb)$, $\\sigma_d$ = {sd_pool:.2f} px")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Velodyne depth (m)"); ax[0].set_ylabel("spread of depth error (m)")
ax[0].legend(loc="upper left")
ax[1].plot(zz, sdd, "o-", color=C[1], ms=5, label="each depth bin")
ax[1].axhline(sd_pool, color=REF, lw=1, ls="--", label="all points from 10 to 20 m")
ax[1].legend(loc="upper right")
ax[1].set_xscale("log"); ax[1].set_xlabel("Velodyne depth (m)"); ax[1].set_ylabel("spread of disparity error (px)")
ax[1].set_ylim(0, None)
ax[0].set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
for a in ax:
    a.set_xticks([5, 10, 20, 40, 80], ["5", "10", "20", "40", "80"]); a.minorticks_off()
R.fig(f6, "kitti-depth-error")

f7, ax = plt.subplots(1, 3, figsize=(10, 2.6))
gl = np.linspace(-1.0, 1.0, 11)
tt = np.linspace(-1.0, 1.0, 200)
for a, (k1, k2, title) in zip(ax, [(D[0], D[1], "EuRoC cam0: k1, k2"), (D[0], 0, "k2 dropped"), (0.15, 0, "k1 = +0.15")]):
    for g in gl:
        for line in (np.c_[np.full_like(tt, g), tt * 0.75], np.c_[tt, np.full_like(tt, g * 0.75)]):
            a.plot(*(cam.distort(line, [k1, k2]) * [K[0, 0], K[1, 1]] + K[:2, 2]).T, color=C[0], lw=0.7)
    a.add_patch(plt.Rectangle((0, 0), W, H, fill=False, ec=REF, lw=1.2))
    a.set_xlim(-200, W + 200); a.set_ylim(H + 150, -150); a.set_aspect("equal"); a.set_axis_off(); a.set_title(title)
R.fig(f7, "grid-warp")

# rectification: a rig turned in by 20 deg (far more than a real one, so that the page can show it), a board 2 m away
f8, ax = plt.subplots(1, 3, figsize=(11, 3.5))
Rx, Cx = pose.rotvec_to_R(np.radians([0, -20.0, 0])), np.array([0.5, 0, 0.1])
Q0, Q1, bx = cam.rectifying_rotations(Rx.T, -Rx.T @ Cx)
wing = np.array([[0, 0, 0], [-0.12, 0, 0.2], [0.12, 0, 0.2], [0, 0, 0]])
for o, Ra, Rb, name in ((np.zeros(3), np.eye(3), Q0.T, "camera 0"), (Cx, Rx, Rx @ Q1.T, "camera 1")):
    for Rw, col, ls in ((Ra, REF, "--"), (Rb, C[0], "-")):
        q = wing @ Rw.T + o
        ax[0].plot(q[:, 0], q[:, 2], ls, color=col, label=("raw" if ls == "--" else "rectified") if name == "camera 0" else None)
    ax[0].text(o[0], o[2] - 0.07, name, ha="center", fontsize=8)
ax[0].plot([-0.15 * Cx[0], 1.3 * Cx[0]], [-0.15 * Cx[2], 1.3 * Cx[2]], ":", color="#666666", lw=1)
ax[0].legend(fontsize=8, loc="upper left")
ax[0].set(xlabel="x (m)", ylabel="z (m)", aspect="equal", title="from above", ylim=(-0.13, 0.45))
gx, gy = np.meshgrid(np.linspace(-0.45, 0.95, 8), np.linspace(-0.6, 0.6, 7))
Xg = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, 2.0)]
Kg = np.array([[400, 0, 320], [0, 400, 240], [0, 0, 1.0]])
X1g = (Xg - Cx) @ Rx
for a, A0, A1, ttl in ((ax[1], Xg, X1g, "raw"), (ax[2], Xg @ Q0.T, X1g @ Q1.T, "rectified")):
    u0, u1 = cam.project(A0, Kg).reshape(7, 8, 2), cam.project(A1, Kg).reshape(7, 8, 2)
    for r_ in range(7):
        a.plot(*u0[r_].T, "-o", ms=3, lw=1.2, color=C[0], label="camera 0" if r_ == 0 else None)
        a.plot(*u1[r_].T, "--s", ms=3, lw=1.2, color=C[1], label="camera 1" if r_ == 0 else None)
    for r_ in range(7):                                         # the same board point in the two images
        a.plot([u0[r_, -1, 0], u1[r_, -1, 0]], [u0[r_, -1, 1], u1[r_, -1, 1]], ":", color=REF, lw=1.2, zorder=4)
    a.set(xlabel="u (px)", ylabel="v (px)", title=ttl); a.invert_yaxis()
ax[1].legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2)
f8.tight_layout()
R.fig(f8, "rectify")
if not SMOKE:
    R.add_diagnostic("near_stereo")               # the gross errors below 5 m (near_stereo.py, not a check here)
R.write()
