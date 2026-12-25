"""Chapter 09 lab: relative pose from two views on KITTI 00 and EuRoC V2_01, triangulation against the Velodyne, PnP,
and the pure-rotation failure.

Criteria, written before the first run (2026-12-17). Where a threshold rests on the scratch answerability run below,
it says so.
  S1 eight-point + cheirality on exact synthetic matches (KITTI K, 60 points at 6 to 30 m, a known motion): rotation
     and translation direction recovered to 1e-9 rad; exactly one of the four decompositions has every point in front
  S2 planar degeneracy (derived in the text): for exact matches of points on one plane, the eight-point design matrix
     has sigma_7 / sigma_1 < 1e-12 and sigma_6 / sigma_1 > 1e-6 (rank 6); OpenCV's five-point RANSAC on the same
     matches recovers the rotation to 0.001 deg and the translation direction to 0.01 deg
  R1 ransac_iterations reproduces Fischler and Bolles' printed example, w = 0.5, n = 4, z = 0.9: k = 35.7 (pdf p. 4)
  H1 Hartley's bound (his sec. 4, worked for these images in the text): on every real pair, the unnormalised pixel
     design matrix has kappa = d1/d8 >= max diag(A^T A) / (sum v2^2 + N)
  H2 normalisation lowers kappa by at least a factor 1e4 on every real pair (Hartley's Fig. 6 shows about 1e13
     against 1e5 to 1e6)
  C1 the course's eight-point RANSAC against OpenCV's five-point RANSAC (findEssentialMat) on the same matches, pairs
     with a ground-truth baseline of at least 0.15 m: median angle between the two rotations <= 0.05 deg and between
     the two translation directions <= 1 deg, for KITTI and for EuRoC separately
  C2 the course's estimate against ground truth, medians per cell: KITTI gaps 1 to 8, rotation <= 0.2 deg and
     translation direction <= 2 deg; EuRoC gaps 16 and 32, rotation <= 0.3 deg and translation direction <= 3 deg
     (thresholds set from the scratch run below, about 1.5 to 2 times what OpenCV reached there)
  T1 linear and midpoint triangulation exact on synthetic matches (1e-9 relative); linear triangulation equals
     cv2.triangulatePoints on the KITTI gap-1 inliers to 1e-6 relative
  T2 eq-tri-sigma against 4000 Monte Carlo triangulations of one point (z = 20 m, sideways baseline 0.5 m,
     0.5 px noise per axis in each image, KITTI f): spread ratio in [0.9, 1.1]
  T3 triangulated depth (ground-truth pose, KITTI gaps 1, 2, 4) against the Velodyne: the robust spread (1.4826 MAD)
     of the depth error over the predicted sigma lies in [0.67, 1.5] in every bin of predicted sigma holding at least
     30 points; sigma_px for the prediction is the RMS Sampson residual of the pair's own inliers (no Velodyne input);
     the log-log slope of spread against predicted sigma lies in [0.8, 1.2]. Points used: Velodyne depth 3 to 60 m
     and predicted sigma below 0.3 z
  N1 PnP: Gauss-Newton on SE(3) (slamfoundry) and OpenCV's SOLVEPNP_ITERATIVE (Levenberg-Marquardt), both from the
     same EPnP RANSAC start on the same inliers, agree to 1e-6 m and 1e-5 deg on every KITTI pair
  N2 PnP against ground truth, KITTI gap 1 (stereo depth from frame i, pixels in frame i + 1): median translation
     error <= 0.05 m and rotation error <= 0.1 deg
  P1 pure rotation, synthesised: KITTI 00 frame 1000 warped by K R K^-1 (R known, 3.4 deg): both E estimators
     recover R to 0.1 deg and keep at least 90 % of the matches as inliers (the "confident" part)
  P2 the same pair, OpenCV's E over 20 RANSAC seeds: median angle between the translation directions > 20 deg
     (the "meaningless" part: with t = 0 every direction satisfies the constraint)
  P3 the same pair: ORB-SLAM's R_H within 0.02 of eq-rh-rot evaluated at the pixel noise measured from the residuals
     to the true homography; median derotated parallax below 1 px
  P4 the same pair: the Gauss-Newton spread of the translation direction (tdir_sigma) is below 10 deg, i.e. the
     covariance computed at the estimate does not flag the failure (prediction from the text: about 57 deg / sqrt(N))
  M1 KITTI pairs at gaps 4, 8 and 16 (baseline 2.5 m and more): R_H < 0.45 (F chosen) on at least 90 % of them
Added on 2026-12-22 with the section on estimating H, written before it was run:
  G1 the same warped pair, with nothing from OpenCV: R_H from the course's own homography (ransac_homography) and its
     own E is within 0.02 of eq-rh-rot at the measured pixel noise. The bound is P3's, for the same quantity. Reported
     beside it, no bound: how far that H and OpenCV's findHomography put a grid of pixels from the true warp
Answerability, computed before building (scratch run, 10 KITTI and 10 EuRoC reference frames, SIFT + OpenCV
  five-point, 0.5 px): KITTI rotation error medians 0.045, 0.09, 0.12, 0.16, 0.43 deg at gaps 1, 2, 4, 8, 16 and
  translation-direction error medians 1.2, 1.3, 0.9, 0.7, 1.0 deg; EuRoC 0.12 to 0.24 deg and 74, 5.0, 1.9, 1.8 deg
  at gaps 1, 4, 16, 32. Chapter 08's trust statistic over the same pairs grows from 0.7 px (KITTI gap 1) to 4.5 px
  (gap 16), so ground-truth error is of the size of the rotation errors and absolute errors are upper bounds. With 20
  pairs per cell and a per-pair spread of about 1 deg in translation direction, a paired difference between two
  estimators smaller than about 0.45 deg (2 sigma / sqrt n) cannot be resolved; for rotation about 0.02 deg.
  EuRoC gap 1 (1.5 cm baseline) gives a translation direction no better than chance: the failure, on real data.
Registered after the decision of 2026-12-20 (decisions.json), written before they were run. Held-out data:
  KITTI reference frames k_ref + 25 and EuRoC reference frames e_ref - 50, the same gaps; none of these pairs was in
  any earlier run (KITTI pairs end at i + 16 < i + 25; EuRoC pairs end at i - 18 and start after the previous
  reference frame's last pair). Every estimate as in job().
  C1r (replaces C1) OpenCV's E is a five-match minimal model, the course's a refit, so the two need not agree with each
     other; what can be compared like with like is their error against the same ground truth on the same pair, where
     the ground truth's own error enters both and cancels in the difference. Pairs with baseline >= 0.15 m (C1's
     filter), per dataset: the upper end of the 95 % bootstrap interval (2000 resamples, seed 20261220) of the median
     paired difference, course error minus OpenCV error, is at most C1's margins, 0.05 deg in rotation and 1 deg in
     translation direction (the course is no worse than OpenCV by more than C1 allowed the two to differ)
  C2r (replaces C2) C2's cells and limits (KITTI gaps 1 to 8: 0.2 deg and 2 deg; EuRoC gaps 16 and 32: 0.3 deg and
     3 deg), on pairs with baseline >= 0.15 m only (C1's filter; a 1 mm baseline has no direction to estimate). A cell
     fails only when the lower end of the 95 % bootstrap interval of its median exceeds the limit, i.e. when the
     pairs resolve an error above it; the interval is printed so its width shows what the cell can resolve
  T3r (replaces T3) T3b's design, which removes KITTI's ground-truth pose: the stereo pair of each held-out KITTI
     reference frame, pose from the calibration, triangulated and scored against the Velodyne as in T3, with T3's band
     [0.67, 1.5] per bin and slope [0.8, 1.2]
  T3cr (replaces T3c) T3c on the held-out temporal pairs (gaps 1, 2, 4) that pass chapter 08's trust test, keeping
     also only pairs whose scale error, |median(z / z_velodyne) - 1| over the pair's usable points, is at most 0.46
     times the median of sigma / z. Derivation: a pair whose baseline length is off by a fraction e moves every depth
     by e z; across pairs in one bin this adds spread of about |e| z, and below 0.46 sigma it raises the robust spread
     by at most sqrt(1 + 0.46^2) = 1.10, a fifth of the band's upper margin. The trust test cannot see this error
     (it lies along the epipolar lines, ledger smoke run 3). Band and slope as T3
Run: python chapters/09-two-view/validate.py [--smoke]   (smoke: 3 reference frames per dataset instead of 20)
"""
import os
import sys
import json
import time
import multiprocessing as mp
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import camera as cam, datasets, features as ft, lie, pose, twoview as tv

T0 = time.time()
tick = lambda name: print(f"TIME {name}: {time.time() - T0:.0f} s", flush=True)
N_REF = 3 if SMOKE else 20
THR = 1.0                                                                # RANSAC inlier threshold, px
GAPS = {"kitti": [1, 2, 4, 8, 16], "euroc": [1, 4, 16, 32]}

CAL = datasets.kitti_calib("00")
KK = CAL["P0"][:, :3]
F_K, B_K = cam.stereo_from_P(CAL["P0"], CAL["P1"])
TK = datasets.kitti_poses("00")
K0, D0, _, _ = cam.euroc_camera()
TE_T, TE_FILES, TE_POSE, TE_OK = ft.euroc_camera_poses()
k_ref = np.linspace(100, 4400, N_REF).round().astype(int)               # KITTI frames 0 to 13 avoided (chapter 24)
e_lo = int(np.argmax(TE_OK)) + 60
e_hi = int(len(TE_OK) - 1 - np.argmax(TE_OK[::-1])) - 40
e_ref = np.linspace(e_lo, e_hi, N_REF).round().astype(int)
k_ref_r, e_ref_r = k_ref + 25, e_ref - 50                                # held-out frames of C1r, C2r, T3r, T3cr


def kitti_img(i, c=0):
    return cv2.imread(str(datasets.kitti_dir() / f"image_{c}" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)


def euroc_img(i):
    return cv2.imread(str(TE_FILES[i]), cv2.IMREAD_GRAYSCALE)


def und_euroc(u):
    xn, _ = cam.undistort(cam.pixel_to_normalised(np.asarray(u, float).reshape(-1, 2), K0), D0)
    return xn @ K0[:2, :2].T + K0[:2, 2]


def sift_matches(I1, I2, ratio=0.8):
    """SIFT (OpenCV, 2000) with Lowe's ratio test at 0.8, as chapter 08: pixel pairs and image-1 descriptors."""
    s = cv2.SIFT_create(2000)
    k1, d1 = s.detectAndCompute(I1, None)
    k2, d2 = s.detectAndCompute(I2, None)
    nn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    m = [a for a, b in nn if a.distance < ratio * b.distance]
    return np.array([k1[a.queryIdx].pt for a in m]), np.array([k2[a.trainIdx].pt for a in m])


def ang(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def rot_err(Ra, Rb):
    return np.degrees(pose.rotation_angle(Ra.T @ Rb))


def opencv_pose(x1, x2, seed, thr_norm):
    """OpenCV's five-point RANSAC, called with the images swapped (x1^T E x2 = 0), then recoverPose. T_12, mask."""
    cv2.setRNGSeed(int(seed))
    E, m = cv2.findEssentialMat(x2, x1, np.eye(3), cv2.RANSAC, 0.999, thr_norm)
    E = E[:3]
    _, R, t, _ = cv2.recoverPose(E, x2, x1, np.eye(3), mask=m.copy())
    return pose.make_T(R, t.ravel()), m.ravel() > 0, E


def estimate(u1, u2, K, seed):
    """Everything the chapter measures on one pair of undistorted pixel sets."""
    x1, x2 = cam.pixel_to_normalised(u1, K), cam.pixel_to_normalised(u2, K)
    out = dict(n=len(u1))
    T_cv, m_cv, E_cv = opencv_pose(x1, x2, seed, THR / K[0, 0])
    E, inl, k = tv.ransac_essential(x1, x2, K, THR, 0.999, rng=np.random.default_rng(seed))
    T_c, front, counts = tv.relative_pose(E, x1[inl], x2[inl])
    out.update(T_cv=T_cv, inl_cv=m_cv.mean(), T_c=T_c, inl_c=inl.mean(), k=k, counts=sorted(counts)[::-1])
    # post hoc (C1b): matches that OpenCV's E fits exactly, counted once per distinct location pair
    exact = np.abs(tv.sampson(E_cv, x1, x2)) * K[0, 0] < 1e-9
    out["cv_exact"] = len(np.unique(np.round(np.c_[u1, u2][exact], 3), axis=0))
    # Hartley: the fundamental matrix in pixels, with and without normalisation, on the course's inliers
    A = tv.design_matrix(u1[inl], u2[inl])
    An = tv.design_matrix(*[(np.c_[u, np.ones(len(u))] @ tv.hartley_T(u).T)[:, :2] for u in (u1[inl], u2[inl])])
    out["kappa_px"], out["kappa_n"] = tv.kappa(A), tv.kappa(An)
    out["kappa_bound"] = np.max(np.diag(A.T @ A)) / ((u2[inl, 1] ** 2).sum() + inl.sum())
    for tag, nm in (("unnorm", False), ("norm", True)):
        Fp = tv.eight_point(u1[inl], u2[inl], normalise=nm)
        Ep = K.T @ Fp @ K
        out[f"T_{tag}"] = tv.relative_pose(Ep, x1[inl], x2[inl])[0]
        out[f"epi_{tag}"] = np.median(ft.epipolar_distance(Fp, u1[inl], u2[inl]))
    # degeneracy flags
    H, _ = cv2.findHomography(u1, u2, cv2.RANSAC, np.sqrt(5.991))
    Ki = np.linalg.inv(K)
    out["rh"] = tv.orb_scores(H, Ki.T @ E @ Ki, u1, u2)[2] if H is not None else np.nan
    out["parallax"] = np.median(tv.derotated_parallax(T_c[:3, :3], x1[inl], x2[inl], K))
    out["tsig"] = tv.tdir_sigma(E, x1[inl], x2[inl], K)
    out["sampson_rms"] = np.sqrt(np.mean(tv.sampson(Ki.T @ E @ Ki, u1[inl], u2[inl]) ** 2))
    out["inl_mask"], out["x1"], out["x2"] = inl, x1, x2
    return out


def velodyne_depth(i, u):
    """Depth of the Velodyne point nearest to each pixel of KITTI frame i (within 1 px), else NaN."""
    Xc = pose.transform(CAL["T_cam0_velo"], datasets.kitti_velodyne(i)[:, :3])
    Xc = Xc[Xc[:, 2] > 1.0]
    p = cam.project(Xc, KK)
    d, j = cKDTree(p).query(u, distance_upper_bound=1.0)
    z = np.full(len(u), np.nan)
    ok = np.isfinite(d)
    z[ok] = Xc[j[ok], 2]
    return z


def tri_record(T12, x1, x2, u1, i, sig_px):
    """Triangulated depth, the Velodyne depth at the pixel and eq-tri-sigma, for matches with known pose T12."""
    X = tv.triangulate_linear(T12, x1, x2)
    ray = np.c_[x1, np.ones(len(x1))]
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    b_perp = np.linalg.norm(np.cross(ray, T12[:3, 3]), axis=1)
    return dict(z=X[:, 2], zv=velodyne_depth(i, u1), sig=tv.depth_sigma(X[:, 2], b_perp, KK[0, 0], sig_px)), X


def _load_ch08():
    """Chapter 08's lab as a module, for its trust test (post hoc T3c). Its main block does not run on import."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ch08_validate", Path(__file__).resolve().parents[1] / "08-features" / "validate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CH08 = _load_ch08()


def stereo_points(i):
    """3D points of KITTI frame i from left-right SIFT matches (rectified: same row within 1 px, disparity > 1 px),
    with the descriptors of their left keypoints."""
    s = cv2.SIFT_create(3000)
    kl, dl = s.detectAndCompute(kitti_img(i, 0), None)
    kr, dr = s.detectAndCompute(kitti_img(i, 1), None)
    nn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dl, dr, k=2)
    keep = []
    for a, b in nn:
        ul, ur = np.array(kl[a.queryIdx].pt), np.array(kr[a.trainIdx].pt)
        if a.distance < 0.8 * b.distance and abs(ul[1] - ur[1]) < 1.0 and ul[0] - ur[0] > 1.0:
            keep.append((a.queryIdx, ul, ul[0] - ur[0]))
    idx = np.array([q for q, _, _ in keep])
    ul = np.array([u for _, u, _ in keep])
    z = F_K * B_K / np.array([d for _, _, d in keep])
    X = np.c_[cam.pixel_to_normalised(ul, KK) * z[:, None], z]
    return X, dl[idx]


def job(args):
    ds, i, g = args
    cv2.setNumThreads(1)
    if ds == "kitti":
        I1, I2, K, T12 = kitti_img(i), kitti_img(i + g), KK, pose.inv_T(TK[i]) @ TK[i + g]
        u1, u2 = sift_matches(I1, I2)
    else:
        I1, I2, K, T12 = euroc_img(i), euroc_img(i + g), K0, pose.inv_T(TE_POSE[i]) @ TE_POSE[i + g]
        u1, u2 = sift_matches(I1, I2)
        u1, u2 = und_euroc(u1), und_euroc(u2)
    try:
        r = estimate(u1, u2, K, 7919 * i + g)
    except ValueError as e:                                               # no consensus of eight matches: no estimate
        return dict(ds=ds, i=i, g=g, failed=str(e), n=len(u1), b=np.linalg.norm(T12[:3, 3]),
                    rot=np.degrees(pose.rotation_angle(T12[:3, :3])))
    r.update(ds=ds, i=i, g=g, T12=T12, b=np.linalg.norm(T12[:3, 3]), rot=np.degrees(pose.rotation_angle(T12[:3, :3])))
    for tag in ("cv", "c", "unnorm", "norm"):
        r[f"er_{tag}"] = rot_err(r[f"T_{tag}"][:3, :3], T12[:3, :3])
        r[f"et_{tag}"] = ang(r[f"T_{tag}"][:3, 3], T12[:3, 3])
    r["d_rot"] = rot_err(r["T_c"][:3, :3], r["T_cv"][:3, :3])
    r["d_t"] = ang(r["T_c"][:3, 3], r["T_cv"][:3, 3])
    if ds == "kitti" and g in (1, 2, 4):                                   # triangulation against the Velodyne
        inl = r["inl_mask"]
        x1, x2 = r["x1"][inl], r["x2"][inl]
        r["tri"], X = tri_record(T12, x1, x2, u1[inl], i, r["sampson_rms"])
        if g == 1:
            Xh = cv2.triangulatePoints(np.eye(3, 4), np.c_[T12[:3, :3].T, -T12[:3, :3].T @ T12[:3, 3]], x1.T, x2.T)
            r["tri_cv"] = np.max(np.linalg.norm(X - (Xh[:3] / Xh[3]).T, axis=1) / np.linalg.norm(X, axis=1))
            # post hoc (T3b): the same test on the stereo pair of frame i, whose pose is the calibration's
            us1, us2 = sift_matches(I1, kitti_img(i, 1))
            ys1, ys2 = cam.pixel_to_normalised(us1, K), cam.pixel_to_normalised(us2, K)
            Es, ins, _ = tv.ransac_essential(ys1, ys2, K, THR, 0.999, rng=np.random.default_rng(i))
            Ki = np.linalg.inv(K)
            ss = np.sqrt(np.mean(tv.sampson(Ki.T @ Es @ Ki, us1[ins], us2[ins]) ** 2))
            r["tri_st"], _ = tri_record(pose.make_T(np.eye(3), [B_K, 0, 0]), ys1[ins], ys2[ins], us1[ins], i, ss)
        # post hoc (T3c): chapter 08's trust statistic for this pair's ground truth
        r["trust_p90"], r["trust_n"], _ = CH08.trust([I1, I2], T12, K, None, 7919 * i + g)
    if ds == "kitti" and g in (1, 2):                                      # PnP: stereo points of frame i, pixels of i + g
        X, dX = stereo_points(i)
        s = cv2.SIFT_create(3000)
        k2, d2 = s.detectAndCompute(I2, None)
        nn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dX, d2, k=2)
        m = [(a.queryIdx, a.trainIdx) for a, b in nn if a.distance < 0.8 * b.distance]
        Xm = X[[q for q, _ in m]]
        um = np.array([k2[t].pt for _, t in m])
        ok, rv, tvec, pin = cv2.solvePnPRansac(Xm, um, K, None, flags=cv2.SOLVEPNP_EPNP, reprojectionError=2.0,
                                                iterationsCount=1000, confidence=0.999)
        pin = pin.ravel()
        T0 = pose.make_T(cv2.Rodrigues(rv)[0], tvec.ravel())             # EPnP on the RANSAC sample's consensus
        Tg, hist = tv.pnp_gauss_newton(T0, Xm[pin], um[pin], K)
        _, rv2, tv2 = cv2.solvePnP(Xm[pin], um[pin], K, None, rv.copy(), tvec.copy(), True, cv2.SOLVEPNP_ITERATIVE)
        Tl = pose.make_T(cv2.Rodrigues(rv2)[0], tv2.ravel())
        Tgt = pose.inv_T(T12)                                              # T_(i+g) i maps frame-i points into i + g
        rp = lambda T: np.sqrt(np.mean((cam.project(Xm[pin] @ T[:3, :3].T + T[:3, 3], K) - um[pin]) ** 2) * 2)
        r["pnp"] = dict(n=len(pin), dt_cv=np.linalg.norm(Tg[:3, 3] - Tl[:3, 3]), dr_cv=rot_err(Tg[:3, :3], Tl[:3, :3]),
                        et=np.linalg.norm(Tg[:3, 3] - Tgt[:3, 3]), er=rot_err(Tg[:3, :3], Tgt[:3, :3]),
                        et0=np.linalg.norm(T0[:3, 3] - Tgt[:3, 3]), er0=rot_err(T0[:3, :3], Tgt[:3, :3]),
                        etd=ang(pose.inv_T(Tg)[:3, 3], T12[:3, 3]), rp0=rp(T0), rp=rp(Tg), it=len(hist["cost"]) - 1)
    for key in ("inl_mask", "x1", "x2"):
        r.pop(key)
    return r


def synth(n=60, planar=False, seed=0):
    rng = np.random.default_rng(seed)
    T12 = pose.make_T(lie.exp_so3(np.array([0.02, -0.05, 0.01])), np.array([0.3, -0.1, -1.0]))
    X1 = np.c_[rng.uniform(-6, 6, n), rng.uniform(-2, 2, n), rng.uniform(6, 30, n)]
    if planar:
        X1[:, 1] = 1.6
    X2 = (X1 - T12[:3, 3]) @ T12[:3, :3]
    return T12, X1, X1[:, :2] / X1[:, 2:], X2[:, :2] / X2[:, 2:]


def sweep_cell(args):
    """One cell of the interactive figure: scene, baseline, noise -> medians over 30 trials."""
    scene, b, sig, seed = args
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    K = KK if scene == "street" else K0
    W, Hh = (1241, 376) if scene == "street" else (752, 480)
    et, ez, ep = [], [], []
    for _ in range(30):
        if scene == "street":                                          # forward motion along the optical axis
            d = np.array([rng.normal(0, 0.05), rng.normal(0, 0.02), 1.0])
            zr = (5, 50)
        else:                                                          # a room: any direction
            d = rng.normal(size=3)
            zr = (1, 5)
        t = b * d / np.linalg.norm(d)
        R = lie.exp_so3(rng.normal(0, np.radians(1.0), 3))
        T12 = pose.make_T(R, t)
        u = rng.uniform([0, 0], [W, Hh], (300, 2))
        z = rng.uniform(*zr, 300)
        X1 = np.c_[cam.pixel_to_normalised(u, K) * z[:, None], z]
        X2 = (X1 - t) @ R
        v = X2[:, 2] > 0.5
        x1 = X1[v, :2] / X1[v, 2:] + rng.normal(0, sig / K[0, 0], (v.sum(), 2))
        x2 = X2[v, :2] / X2[v, 2:] + rng.normal(0, sig / K[0, 0], (v.sum(), 2))
        Tc, _, _ = opencv_pose(x1, x2, rng.integers(1 << 30), THR / K[0, 0])
        et.append(ang(Tc[:3, 3], t))
        Xt = tv.triangulate_linear(T12, x1, x2)
        ez.append(np.median(np.abs(Xt[:, 2] - X1[v, 2]) / X1[v, 2]))
        ray = np.c_[x1, np.ones(len(x1))] / np.linalg.norm(np.c_[x1, np.ones(len(x1))], axis=1)[:, None]
        ep.append(np.median(0.6745 * tv.depth_sigma(X1[v, 2], np.linalg.norm(np.cross(ray, t), axis=1), K[0, 0], sig) / X1[v, 2]))
    return dict(scene=scene, b=b, sigma=sig, et=float(np.median(et)), ez=float(100 * np.median(ez)),
                ez_pred=float(100 * np.median(ep)))


if __name__ == "__main__":
    R_ = Results(__file__)
    rng = np.random.default_rng(2026)

    # ================================================================ known answers on synthetic data
    T12, X1, x1, x2 = synth()
    E = tv.eight_point(x1, x2, essential=True)
    T, front, counts = tv.relative_pose(E, x1, x2)
    e_r, e_t = pose.rotation_angle(T[:3, :3].T @ T12[:3, :3]), np.radians(ang(T[:3, 3], T12[:3, 3]))
    R_.check("S1 eight-point and cheirality exact",
             e_r < 1e-9 and e_t < 1e-9 and sorted(counts)[-1] == 60 and sorted(counts)[-2] < 60,
             f"rotation {e_r:.1e} rad, direction {e_t:.1e} rad, in-front counts {counts}")
    R_["s1_counts"] = ", ".join(str(c) for c in counts)

    T12p, _, x1p, x2p = synth(80, planar=True)
    sv = np.linalg.svd(tv.design_matrix(x1p, x2p), compute_uv=False)
    cv2.setRNGSeed(1)
    Ep, _ = cv2.findEssentialMat(x2p, x1p, np.eye(3), cv2.RANSAC, 0.999, 1e-6)
    _, Rp, tp, _ = cv2.recoverPose(Ep[:3], x2p, x1p, np.eye(3))
    Tp8, _, cp8 = tv.relative_pose(tv.eight_point(x1p, x2p, essential=True), x1p, x2p)
    s2 = (sv[6] / sv[0], sv[5] / sv[0], rot_err(Rp, T12p[:3, :3]), ang(tp.ravel(), T12p[:3, 3]))
    R_.check("S2 planar scene: design matrix rank 6; five-point exact", s2[0] < 1e-12 and s2[1] > 1e-6 and s2[2] < 1e-3
             and s2[3] < 1e-2, f"sigma7/sigma1 {s2[0]:.1e}, sigma6/sigma1 {s2[1]:.1e}, five-point {s2[2]:.1e} deg, "
             f"{s2[3]:.1e} deg; eight-point {rot_err(Tp8[:3, :3], T12p[:3, :3]):.1f} deg, "
             f"{ang(Tp8[:3, 3], T12p[:3, 3]):.1f} deg with {max(cp8)} of 80 points in front")
    R_["s2_s7"], R_["s2_s6"] = f"{s2[0]:.0e}", f"{s2[1]:.0e}"
    R_["s2_8r"], R_["s2_8t"] = f"{rot_err(Tp8[:3, :3], T12p[:3, :3]):.0f}", f"{ang(Tp8[:3, 3], T12p[:3, 3]):.0f}"
    R_["s2_8front"] = max(cp8)

    k_fb = tv.ransac_iterations(0.5, 4, 0.9)
    R_.check("R1 RANSAC sample count = Fischler and Bolles", abs(k_fb - 35.7) < 0.05, f"k = {k_fb:.2f} (printed 35.7)")

    # chapter 08's measured inlier ratios plugged into eq-ransac-k
    v8 = json.loads((Path(__file__).resolve().parents[1] / "08-features" / "results.json").read_text())["values"]
    w_rows = [("ORB nearest neighbours, KITTI", float(v8["cand_inl_ORB_kitti"]) / 100),
              ("SIFT nearest neighbours, KITTI", float(v8["cand_inl_SIFT_kitti"]) / 100),
              ("SIFT after ratio test, KITTI gap 1", float(v8["inl_SIFT_kitti_1"]) / 100),
              ("SIFT after ratio test, EuRoC gap 16", float(v8["inl_SIFT_euroc_16"]) / 100)]
    for j, (_, w) in enumerate(w_rows):
        R_[f"w{j}"] = f"{100 * w:.0f}"
        for s in (3, 5, 8):
            R_[f"k{j}_{s}"] = f"{np.ceil(tv.ransac_iterations(w, s, 0.99)):.0f}"

    # T1, T2: triangulation exact; sigma formula against Monte Carlo
    e_lin = np.max(np.abs(tv.triangulate_linear(T12, x1, x2) - X1).max(1) / np.linalg.norm(X1, axis=1))
    e_mid = np.max(np.abs(tv.triangulate_midpoint(T12, x1, x2) - X1).max(1) / np.linalg.norm(X1, axis=1))
    Tmc = pose.make_T(np.eye(3), np.array([0.5, 0, 0]))
    Xmc = np.array([[0.0, 0.0, 20.0]])
    xa, xb = Xmc[:, :2] / 20, (Xmc - Tmc[:3, 3])[:, :2] / 20
    sig_n = 0.5 / F_K
    zs = np.array([tv.triangulate_linear(Tmc, xa + rng.normal(0, sig_n, (1, 2)), xb + rng.normal(0, sig_n, (1, 2)))[0, 2]
                   for _ in range(4000)])
    t2 = np.std(zs) / tv.depth_sigma(20.0, 0.5, F_K, 0.5)
    R_["t2_ratio"], R_["t2_pred"] = f"{t2:.3f}", f"{tv.depth_sigma(20.0, 0.5, F_K, 0.5):.2f}"
    tick("synthetic")

    # ================================================================ the pairs
    jobs = [("kitti", int(i), g) for i in k_ref for g in GAPS["kitti"]] + \
           [("euroc", int(i), g) for i in e_ref for g in GAPS["euroc"]]
    with mp.get_context("spawn").Pool(min(16, os.cpu_count())) as pool:      # spawn: OpenCV threads and fork deadlock (ch. 08)
        res = pool.map(job, jobs, chunksize=1)
        jobs_r = [("kitti", int(i), g) for i in k_ref_r for g in GAPS["kitti"]] + \
                 [("euroc", int(i), g) for i in e_ref_r for g in GAPS["euroc"]]
        res_r = pool.map(job, jobs_r, chunksize=1)                       # registered after the ruling of 2026-12-20
        sw_jobs = [(sc, float(b), s, 1000 * k + j) for k, sc in enumerate(("street", "room"))
                   for j, b in enumerate(np.geomspace(0.003, 3.0, 16)) for s in (0.25, 0.5, 1.0, 2.0)]
        sweep = pool.map(sweep_cell, sw_jobs, chunksize=1)
    tick("pairs")

    failed = [r for r in res if "failed" in r]
    res = [r for r in res if "failed" not in r]
    for r in failed:
        print("NO ESTIMATE", r["ds"], r["i"], r["g"], f"{r['n']} matches, baseline {r['b']:.2f} m, rotation {r['rot']:.1f} deg:", r["failed"])
    R_["n_failed"], R_["n_pairs"] = len(failed), len(res)
    R_["failed_list"] = "; ".join(f"{'KITTI' if r['ds'] == 'kitti' else 'EuRoC'} {r['i']} to {r['i'] + r['g']} "
                                  f"({r['rot']:.0f} deg, {r['n']} matches)" for r in failed) or "none"
    cell = lambda ds, g: [r for r in res if r["ds"] == ds and r["g"] == g]
    med = lambda rs, k: float(np.median([r[k] for r in rs]))
    rows = []
    for ds in ("kitti", "euroc"):
        for g in GAPS[ds]:
            rs = cell(ds, g)
            key = f"{ds}_{g}"
            row = dict(ds=ds, g=g, b=med(rs, "b"), rot=med(rs, "rot"))
            for k in ("er_c", "et_c", "er_cv", "et_cv", "er_unnorm", "et_unnorm", "er_norm", "et_norm", "d_rot", "d_t",
                      "inl_c", "inl_cv", "k", "rh", "parallax", "tsig", "sampson_rms", "n"):
                row[k] = med(rs, k)
            rows.append(row)
            R_[f"b_{key}"] = f"{row['b']:.2f}" if row["b"] >= 0.1 else f"{row['b']:.3f}"
            R_[f"rot_{key}"] = f"{row['rot']:.1f}"
            for k in ("er_c", "er_cv", "er_unnorm", "er_norm", "d_rot"):
                R_[f"{k}_{key}"] = f"{row[k]:.3f}"
            for k in ("et_c", "et_cv", "et_unnorm", "et_norm", "d_t", "tsig"):
                R_[f"{k}_{key}"] = f"{row[k]:.1f}" if row[k] < 10 else f"{row[k]:.0f}"
            R_[f"inl_{key}"] = f"{100 * row['inl_c']:.0f}"
            R_[f"k_{key}"] = f"{row['k']:.0f}"
            R_[f"rh_{key}"] = f"{row['rh']:.2f}"
            R_[f"par_{key}"] = f"{row['parallax']:.1f}"
            R_[f"n_{key}"] = f"{row['n']:.0f}"
            R_[f"pairs_{key}"] = len(rs)
            print("CELL", key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    R_["n_ref"] = N_REF

    # H1, H2
    kb = [(r["kappa_px"], r["kappa_bound"], r["kappa_n"]) for r in res]
    R_.check("H1 Hartley's bound on kappa holds", all(a >= b for a, b, _ in kb),
             f"{sum(a >= b for a, b, _ in kb)} of {len(kb)} pairs; kappa/bound from {min(a / b for a, b, _ in kb):.1f}")
    R_.check("H2 normalisation lowers kappa by 1e4 or more", all(a / c >= 1e4 for a, _, c in kb),
             f"factor from {min(a / c for a, _, c in kb):.1e} to {max(a / c for a, _, c in kb):.1e}")
    R_["kappa_px_med"] = f"{np.median([a for a, _, _ in kb]):.0e}"
    R_["kappa_n_med"] = f"{np.median([c for _, _, c in kb]):.0e}"
    R_["kappa_bound_med"] = f"{np.median([b for _, b, _ in kb]):.0e}"
    rk = [r for r in res if r["ds"] == "kitti"]
    R_["unnorm_epi"] = f"{np.median([r['epi_unnorm'] for r in rk]):.2f}"
    R_["norm_epi"] = f"{np.median([r['epi_norm'] for r in rk]):.2f}"

    # C1, C2
    big = {ds: [r for r in res if r["ds"] == ds and r["b"] >= 0.15] for ds in ("kitti", "euroc")}
    c1 = {ds: (np.median([r["d_rot"] for r in v]), np.median([r["d_t"] for r in v]), len(v)) for ds, v in big.items()}
    R_.check("C1 course eight-point RANSAC = OpenCV five-point on the same matches",
             all(a <= 0.05 and b <= 1.0 for a, b, _ in c1.values()),
             ", ".join(f"{ds}: rotation {a:.3f} deg, direction {b:.2f} deg over {n} pairs" for ds, (a, b, n) in c1.items()))
    for ds, (a, b, n) in c1.items():
        R_[f"c1_rot_{ds}"], R_[f"c1_t_{ds}"], R_[f"c1_n_{ds}"] = f"{a:.3f}", f"{b:.2f}", n
    # post hoc, after C1 failed in the smoke run: the test that found one cause (ledger.md)
    ce = [r["cv_exact"] for r in res]
    R_.check("C1b (post hoc) OpenCV's E fits exactly five distinct matches: a minimal-sample model",
             all(c == 5 for c in ce), f"{sum(c == 5 for c in ce)} of {len(ce)} pairs; counts {sorted(set(ce))}")
    c2k = [r for r in rows if r["ds"] == "kitti" and r["g"] <= 8]
    c2e = [r for r in rows if r["ds"] == "euroc" and r["g"] >= 16]
    R_.check("C2 course estimate against ground truth",
             all(r["er_c"] <= 0.2 and r["et_c"] <= 2 for r in c2k) and all(r["er_c"] <= 0.3 and r["et_c"] <= 3 for r in c2e),
             "; ".join(f"{r['ds']} gap {r['g']}: {r['er_c']:.3f} deg, {r['et_c']:.2f} deg" for r in c2k + c2e))

    # T1, T2, T3
    tcv = [r["tri_cv"] for r in res if "tri_cv" in r]
    R_.check("T1 triangulation exact; linear = cv2.triangulatePoints", e_lin < 1e-9 and e_mid < 1e-9 and max(tcv) < 1e-6,
             f"linear {e_lin:.1e}, midpoint {e_mid:.1e} relative; OpenCV difference up to {max(tcv):.1e} over {len(tcv)} pairs")
    R_.check("T2 depth sigma formula = Monte Carlo", 0.9 <= t2 <= 1.1, f"measured / predicted {t2:.3f} over 4000 runs")
    def tri_bins(tris):
        """Bins of predicted sigma (at least 30 points each): robust spread of the depth error against the Velodyne."""
        z = np.concatenate([t["z"] for t in tris]); zv = np.concatenate([t["zv"] for t in tris])
        sg = np.concatenate([t["sig"] for t in tris])
        use = np.isfinite(zv) & (zv > 3) & (zv < 60) & (sg < 0.3 * z) & (z > 0)
        edges = np.geomspace(max(np.percentile(sg[use], 1), 0.02), np.percentile(sg[use], 99.5), 8)
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = use & (sg >= lo) & (sg < hi)
            if m.sum() >= 30:
                e = z[m] - zv[m]
                out.append(dict(lo=lo, hi=hi, n=int(m.sum()), pred=float(np.median(sg[m])),
                                spread=float(1.4826 * np.median(np.abs(e - np.median(e)))), bias=float(np.median(e))))
        ratios = [b["spread"] / b["pred"] for b in out]
        slope = np.polyfit(np.log([b["pred"] for b in out]), np.log([b["spread"] for b in out]), 1)[0] if len(out) > 1 else np.nan
        return out, ratios, slope, use, zv

    tbins, ratios, slope, use, zv = tri_bins([r["tri"] for r in res if "tri" in r])
    R_.check("T3 triangulated depth spread against the Velodyne = eq-tri-sigma",
             all(0.67 <= q <= 1.5 for q in ratios) and 0.8 <= slope <= 1.2,
             f"ratios {', '.join(f'{q:.2f}' for q in ratios)} in {len(tbins)} bins ({sum(b['n'] for b in tbins)} points); "
             f"slope {slope:.2f}")
    # post hoc, written after T3 failed in the smoke run (ledger.md): the same test where the pose is not KITTI's
    # ground truth (T3b, the stereo pair, pose from the calibration) and on pairs whose ground truth passes chapter
    # 08's trust test (T3c, 90th percentile below 1 px); thresholds as T3
    sbins, sratios, sslope, _, _ = tri_bins([r["tri_st"] for r in res if "tri_st" in r])
    R_.check("T3b (post hoc) the same on KITTI stereo pairs", all(0.67 <= q <= 1.5 for q in sratios) and 0.8 <= sslope <= 1.2,
             f"ratios {', '.join(f'{q:.2f}' for q in sratios)} in {len(sbins)} bins ({sum(b['n'] for b in sbins)} points); "
             f"slope {sslope:.2f}")
    trusted = [r for r in res if "tri" in r and r["trust_p90"] < 1.0 and r["trust_n"] >= 30]
    cbins, cratios, cslope, _, _ = tri_bins([r["tri"] for r in trusted])
    R_.check("T3c (post hoc) the same on temporal pairs whose ground truth passes chapter 08's trust test",
             all(0.67 <= q <= 1.5 for q in cratios) and 0.8 <= cslope <= 1.2,
             f"ratios {', '.join(f'{q:.2f}' for q in cratios)} in {len(cbins)} bins ({sum(b['n'] for b in cbins)} points, "
             f"{len(trusted)} of {sum('tri' in r for r in res)} pairs); slope {cslope:.2f}")
    R_["t3b_ratio"] = f"{min(sratios):.2f} to {max(sratios):.2f}"
    R_["t3b_slope"], R_["t3b_n"] = f"{sslope:.2f}", int(sum(b["n"] for b in sbins))
    R_["t3c_ratio"] = f"{min(cratios):.2f} to {max(cratios):.2f}" if cratios else "n/a"
    R_["t3c_slope"], R_["t3c_n"], R_["t3c_pairs"] = f"{cslope:.2f}", int(sum(b["n"] for b in cbins)), len(trusted)
    R_["t3_pairs"] = sum("tri" in r for r in res)
    bias_pair = [np.median((t["z"] - t["zv"])[np.isfinite(t["zv"])] / t["sig"][np.isfinite(t["zv"])]) for t in
                 [r["tri"] for r in res if "tri" in r]]
    R_["t3_pairbias"] = f"{np.percentile(np.abs(bias_pair), 75):.1f}"
    R_["t3_n"] = int(sum(b["n"] for b in tbins))
    R_["t3_ratio"] = f"{min(ratios):.2f} to {max(ratios):.2f}"
    R_["t3_slope"] = f"{slope:.2f}"
    R_["t3_sigpx"] = f"{np.median([r['sampson_rms'] for r in rk if r['g'] <= 4]):.2f}"
    R_["t3_bias"] = f"{np.median([b['bias'] for b in tbins]):+.2f}"
    R_["t3_used_frac"] = f"{100 * use.sum() / max(np.isfinite(zv).sum(), 1):.0f}"

    # N1, N2
    pn = [r["pnp"] for r in res if "pnp" in r]
    R_.check("N1 Gauss-Newton PnP = OpenCV iterative PnP", all(p["dt_cv"] < 1e-6 and p["dr_cv"] < 1e-5 for p in pn),
             f"largest differences {max(p['dt_cv'] for p in pn):.1e} m, {max(p['dr_cv'] for p in pn):.1e} deg over {len(pn)} pairs")
    R_["n1_dt"], R_["n1_dr"] = f"{max(p['dt_cv'] for p in pn):.0e}", f"{max(p['dr_cv'] for p in pn):.0e}"
    pn1 = [r["pnp"] for r in res if "pnp" in r and r["g"] == 1]
    n2 = (np.median([p["et"] for p in pn1]), np.median([p["er"] for p in pn1]))
    R_.check("N2 PnP against ground truth, KITTI gap 1", n2[0] <= 0.05 and n2[1] <= 0.1,
             f"median {n2[0]:.3f} m, {n2[1]:.3f} deg over {len(pn1)} pairs")
    for g in (1, 2):
        pg = [r["pnp"] for r in res if "pnp" in r and r["g"] == g]
        for k in ("et", "er", "et0", "er0", "etd", "rp0", "rp", "n", "it"):
            R_[f"pnp_{k}_{g}"] = f"{np.median([p[k] for p in pg]):.3f}" if k not in ("n", "it") else f"{np.median([p[k] for p in pg]):.0f}"

    # M1
    mk = [r for r in res if r["ds"] == "kitti" and r["g"] >= 4]
    m1 = np.mean([r["rh"] < 0.45 for r in mk])
    R_.check("M1 R_H < 0.45 (F chosen) on KITTI pairs with baselines of 2.5 m and more", m1 >= 0.9,
             f"{100 * m1:.0f} % of {len(mk)} pairs; R_H median {np.median([r['rh'] for r in mk]):.2f}")
    R_["m1_pct"] = f"{100 * m1:.0f}"
    tick("summaries")

    # ================================================================ pure rotation, synthesised by a warp
    I1 = kitti_img(1000)
    Rw = lie.exp_so3(np.radians([0.8, 3.2, 0.6]))                          # X_1 = Rw X_2: camera 2 turned by 3.4 deg
    Hw = KK @ Rw.T @ np.linalg.inv(KK)                                     # u2 ~ K Rw^T K^-1 u1
    I2 = cv2.warpPerspective(I1, Hw, (I1.shape[1], I1.shape[0]), flags=cv2.INTER_LINEAR)
    u1, u2 = sift_matches(I1, I2)
    x1, x2 = cam.pixel_to_normalised(u1, KK), cam.pixel_to_normalised(u2, KK)
    p = np.c_[u1, np.ones(len(u1))] @ Hw.T
    dres = np.linalg.norm(u2 - p[:, :2] / p[:, 2:], axis=1)
    good = dres < 3
    sig_w = np.sqrt(np.mean(dres[good] ** 2) / 4)                          # transfer residual: 2 axes x 2 sigma^2
    pr = estimate(u1, u2, KK, 11)
    p1 = dict(cv=(rot_err(pr["T_cv"][:3, :3], Rw), pr["inl_cv"]), c=(rot_err(pr["T_c"][:3, :3], Rw), pr["inl_c"]))
    R_.check("P1 pure rotation: R recovered, matches confidently inliers", all(a < 0.1 and b >= 0.9 for a, b in p1.values()),
             ", ".join(f"{k}: {a:.3f} deg, {100 * b:.1f} % inliers" for k, (a, b) in p1.items()))
    tds = [opencv_pose(x1, x2, s, THR / F_K)[0][:3, 3] for s in range(20)]
    pair_ang = [ang(a, b) for j, a in enumerate(tds) for b in tds[j + 1:]]
    tds_c = [tv.relative_pose(tv.ransac_essential(x1, x2, KK, THR, rng=np.random.default_rng(s))[0], x1, x2)[0][:3, 3]
             for s in range(20)]
    pair_ang_c = [ang(a, b) for j, a in enumerate(tds_c) for b in tds_c[j + 1:]]
    R_.check("P2 pure rotation: translation direction changes with the RANSAC seed", np.median(pair_ang) > 20,
             f"median angle between 20 seeds' directions {np.median(pair_ang):.0f} deg (OpenCV), "
             f"{np.median(pair_ang_c):.0f} deg (course)")
    # post hoc, after P2 failed in the smoke run: cv2.setRNGSeed does not reach findEssentialMat's sampler (ledger.md),
    # so OpenCV's samples are varied by permuting the input instead
    tds_p = []
    for s in range(20):
        pm = np.random.default_rng(s).permutation(len(x1))
        tds_p.append(opencv_pose(x1[pm], x2[pm], 0, THR / F_K)[0][:3, 3])
    pair_ang_p = [ang(a, b) for j, a in enumerate(tds_p) for b in tds_p[j + 1:]]
    R_.check("P2b (post hoc) the same with OpenCV's samples varied by permuting the matches", np.median(pair_ang_p) > 20,
             f"median angle {np.median(pair_ang_p):.0f} deg over 20 permutations")
    R_["w_spread_p"] = f"{np.median(pair_ang_p):.0f}"

    # ================================================================ registered after the decision of 2026-12-20
    TAG = "(registered after the decision of 2026-12-20)"
    rr = [r for r in res_r if "failed" not in r]
    R_["r_pairs"], R_["r_failed"] = len(rr), len(res_r) - len(rr)
    rng_b = np.random.default_rng(20261220)

    def boot_median(x, n=2000):
        """95 % percentile-bootstrap interval of the median."""
        x = np.asarray(x)
        m = np.median(x[rng_b.integers(0, len(x), (n, len(x)))], axis=1)
        return np.percentile(m, [2.5, 97.5])

    c1r = {}
    for ds in ("kitti", "euroc"):
        v = [r for r in rr if r["ds"] == ds and r["b"] >= 0.15]
        dr = [r["er_c"] - r["er_cv"] for r in v]
        dt = [r["et_c"] - r["et_cv"] for r in v]
        c1r[ds] = (np.median(dr), boot_median(dr), np.median(dt), boot_median(dt), len(v))
        R_[f"c1r_rot_{ds}"], R_[f"c1r_rot_hi_{ds}"] = f"{c1r[ds][0]:+.3f}", f"{c1r[ds][1][1]:+.3f}"
        R_[f"c1r_t_{ds}"], R_[f"c1r_t_hi_{ds}"] = f"{c1r[ds][2]:+.2f}", f"{c1r[ds][3][1]:+.2f}"
        R_[f"c1r_n_{ds}"] = len(v)
    R_.check(f"C1r course no less accurate than OpenCV against ground truth, paired, within C1's margins {TAG}",
             all(c[1][1] <= 0.05 and c[3][1] <= 1.0 for c in c1r.values()),
             ", ".join(f"{ds}: course - OpenCV median {c[0]:+.3f} deg (95 % to {c[1][1]:+.3f}), direction {c[2]:+.2f} deg "
                       f"(95 % to {c[3][1]:+.2f}) over {c[4]} pairs" for ds, c in c1r.items()))
    c2r = []
    for ds, gs, lr, lt in (("kitti", (1, 2, 4, 8), 0.2, 2.0), ("euroc", (16, 32), 0.3, 3.0)):
        for g in gs:
            v = [r for r in rr if r["ds"] == ds and r["g"] == g and r["b"] >= 0.15]
            if not v:
                c2r.append((ds, g, 0, np.nan, [np.nan] * 2, np.nan, [np.nan] * 2, lr, lt))
                continue
            er, et = [r["er_c"] for r in v], [r["et_c"] for r in v]
            c2r.append((ds, g, len(v), np.median(er), boot_median(er), np.median(et), boot_median(et), lr, lt))
            R_[f"c2r_{ds}_{g}"] = f"{np.median(er):.3f} deg, {np.median(et):.2f} deg ({len(v)} pairs)"
    R_.check(f"C2r course estimate against ground truth, baseline 0.15 m or more, bootstrap interval decides {TAG}",
             all(n > 0 and ir[0] <= lr and it[0] <= lt for _, _, n, _, ir, _, it, lr, lt in c2r),
             "; ".join(f"{ds} gap {g}: {mr:.3f} deg [{ir[0]:.3f}, {ir[1]:.3f}], {mt:.2f} deg [{it[0]:.2f}, {it[1]:.2f}] "
                       f"({n} pairs)" for ds, g, n, mr, ir, mt, it, _, _ in c2r))
    rbins, rratios, rslope, _, _ = tri_bins([r["tri_st"] for r in rr if "tri_st" in r])
    R_.check(f"T3r triangulated depth spread on KITTI stereo pairs of held-out frames = eq-tri-sigma {TAG}",
             len(rratios) > 1 and all(0.67 <= q <= 1.5 for q in rratios) and 0.8 <= rslope <= 1.2,
             f"ratios {', '.join(f'{q:.2f}' for q in rratios)} in {len(rbins)} bins ({sum(b['n'] for b in rbins)} points); "
             f"slope {rslope:.2f}")
    R_["t3r_ratio"] = f"{min(rratios):.2f} to {max(rratios):.2f}" if rratios else "n/a"
    R_["t3r_slope"], R_["t3r_n"] = f"{rslope:.2f}", int(sum(b["n"] for b in rbins))

    def depth_ratio_ok(t):
        """T3cr filter: the pair's scale error |median(z / z_velo) - 1| at most 0.46 median(sigma / z)."""
        ok = np.isfinite(t["zv"]) & (t["zv"] > 3) & (t["zv"] < 60) & (t["z"] > 0) & (t["sig"] < 0.3 * t["z"])
        if ok.sum() < 10:
            return False
        return abs(np.median(t["z"][ok] / t["zv"][ok]) - 1) <= 0.46 * np.median(t["sig"][ok] / t["z"][ok])
    trusted_r = [r for r in rr if "tri" in r and r["trust_p90"] < 1.0 and r["trust_n"] >= 30]
    kept_r = [r for r in trusted_r if depth_ratio_ok(r["tri"])]
    crbins, crratios, crslope, _, _ = tri_bins([r["tri"] for r in kept_r]) if kept_r else ([], [], np.nan, None, None)
    R_.check(f"T3cr the same on held-out temporal pairs that pass the trust test and the depth-ratio filter {TAG}",
             len(crratios) > 1 and all(0.67 <= q <= 1.5 for q in crratios) and 0.8 <= crslope <= 1.2,
             f"ratios {', '.join(f'{q:.2f}' for q in crratios)} in {len(crbins)} bins ({sum(b['n'] for b in crbins)} points, "
             f"{len(kept_r)} of {len(trusted_r)} trusted pairs of {sum('tri' in r for r in rr)}); slope {crslope:.2f}")
    R_["t3cr_ratio"] = f"{min(crratios):.2f} to {max(crratios):.2f}" if crratios else "n/a"
    R_["t3cr_slope"], R_["t3cr_pairs"], R_["t3cr_trusted"] = f"{crslope:.2f}", len(kept_r), len(trusted_r)
    rh_pred = tv.rh_pure_rotation(sig_w)
    R_.check("P3 pure rotation: R_H = eq-rh-rot, parallax below 1 px",
             abs(pr["rh"] - rh_pred) <= 0.02 and pr["parallax"] < 1.0,
             f"R_H {pr['rh']:.3f}, predicted {rh_pred:.3f} at sigma {sig_w:.3f} px; parallax {pr['parallax']:.2f} px")
    Hc, inl_h, _ = tv.ransac_homography(u1, u2)                            # u1 ~ Hc u2
    rh_c = tv.orb_scores(np.linalg.inv(Hc), np.linalg.inv(KK).T @ tv.ransac_essential(
        x1, x2, KK, THR, rng=np.random.default_rng(11))[0] @ np.linalg.inv(KK), u1, u2)[2]
    R_.check("G1 pure rotation: R_H from the course's own H and E = eq-rh-rot", abs(rh_c - rh_pred) <= 0.02,
             f"R_H {rh_c:.3f}, predicted {rh_pred:.3f}")
    gu = np.stack(np.meshgrid(np.linspace(100, 1140, 9), np.linspace(40, 340, 5)), -1).reshape(-1, 2)
    g2 = tv.transfer_map(Hw, gu)                                           # where the true warp puts the grid
    R_["g1_rh"], R_["g1_inl"] = f"{rh_c:.3f}", f"{100 * inl_h.mean():.1f}"
    R_["g1_err_c"] = f"{tv.transfer_error(Hc, gu, g2).max():.2f}"
    Hcv = np.linalg.inv(cv2.findHomography(u1, u2, cv2.RANSAC, np.sqrt(5.991))[0])
    R_["g1_err_cv"] = f"{tv.transfer_error(Hcv, gu, g2).max():.2f}"
    R_["g1_turn"] = f"{rot_err(tv.decompose_homography(np.linalg.inv(KK) @ Hc @ KK)[0][0], Rw):.3f}"
    nrm_td = np.linalg.norm(tv.decompose_homography(np.linalg.inv(KK) @ Hc @ KK)[0][1])
    R_["g1_td"] = f"{nrm_td:.4f}"
    R_.check("P4 pure rotation: the covariance at the estimate claims better than 10 deg", pr["tsig"] < 10,
             f"tdir_sigma {pr['tsig']:.2f} deg over {int(pr['inl_c'] * pr['n'])} inliers "
             f"(57.3 / sqrt(N) = {57.3 / np.sqrt(pr['inl_c'] * pr['n']):.2f} deg)")
    R_["w_rot"] = f"{np.degrees(pose.rotation_angle(Rw)):.1f}"
    R_["w_n"], R_["w_inl"] = pr["n"], f"{100 * pr['inl_cv']:.1f}"
    R_["w_inl_c"] = f"{100 * pr['inl_c']:.1f}"
    R_["w_er"] = f"{p1['cv'][0]:.3f}"
    R_["w_spread"], R_["w_spread_c"] = f"{np.median(pair_ang):.0f}", f"{np.median(pair_ang_c):.0f}"
    R_["w_rh"], R_["w_rh_pred"], R_["w_sigma"] = f"{pr['rh']:.3f}", f"{rh_pred:.3f}", f"{sig_w:.2f}"
    R_["w_par"], R_["w_tsig"] = f"{pr['parallax']:.2f}", f"{pr['tsig']:.1f}"
    R_["w_front"] = ", ".join(str(c) for c in pr["counts"])
    R_["rh_sig1"], R_["rh_sig05"] = f"{tv.rh_pure_rotation(1.0):.3f}", f"{tv.rh_pure_rotation(0.5):.3f}"
    sig_cross = [s for s in np.arange(0.3, 1.5, 0.01) if tv.rh_pure_rotation(s, n=100000) < 0.45][0]
    R_["rh_cross"] = f"{sig_cross:.2f}"

    # the real near-rotation pairs: EuRoC gap 1
    eg1 = cell("euroc", 1)
    R_["eg1_et"] = f"{med(eg1, 'et_c'):.0f}"
    R_["eg1_tsig"] = f"{med(eg1, 'tsig'):.1f}"
    R_["eg1_inl"] = f"{100 * med(eg1, 'inl_c'):.0f}"
    R_["eg1_rh"] = f"{med(eg1, 'rh'):.2f}"
    R_["eg1_par"] = f"{med(eg1, 'parallax'):.1f}"
    R_["eg1_flag_rh"] = sum(r["rh"] > 0.45 for r in eg1)
    R_["eg1_flag_par"] = sum(r["parallax"] < 2 for r in eg1)
    R_["eg1_n"] = len(eg1)
    allr = [r for r in res]
    R_["flag_par_bad"] = sum((r["parallax"] < 2) for r in allr if r["et_c"] > 10)
    R_["flag_par_good"] = sum((r["parallax"] < 2) for r in allr if r["et_c"] <= 10)
    R_["n_bad"] = sum(r["et_c"] > 10 for r in allr)
    R_["n_good"] = sum(r["et_c"] <= 10 for r in allr)
    R_["flag_rh_bad"] = sum((r["rh"] > 0.45) for r in allr if r["et_c"] > 10)
    R_["flag_rh_good"] = sum((r["rh"] > 0.45) for r in allr if r["et_c"] <= 10)
    tick("pure rotation")

    # ================================================================ figures and data
    # interactive figure
    real = [dict(ds=r["ds"], g=r["g"], b=r["b"], et=r["et_c"]) for r in rows]
    R_.data("sweep", dict(cells=sweep, real=real))

    # Hartley
    f, ax = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"wspace": 0.3})
    for ds, mk_ in (("kitti", "o"), ("euroc", "^")):
        rr = [r for r in res if r["ds"] == ds]
        ax[0].scatter([r["kappa_px"] for r in rr], [r["kappa_n"] for r in rr], marker=mk_, s=14,
                      facecolor="none", edgecolor=C[0] if ds == "kitti" else C[1], label="KITTI" if ds == "kitti" else "EuRoC")
        ax[1].scatter([r["et_norm"] for r in rr], [r["et_unnorm"] for r in rr], marker=mk_, s=14,
                      facecolor="none", edgecolor=C[0] if ds == "kitti" else C[1], label="KITTI" if ds == "kitti" else "EuRoC")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("kappa, pixel coordinates"); ax[0].set_ylabel("kappa, normalised (Hartley)")
    ax[0].legend()
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    lim = [0.01, 180]
    ax[1].plot(lim, lim, "--", color=REF, lw=1); ax[1].text(0.012, 0.06, "equal", color=REF)
    for a in ax:
        a.set_axisbelow(True)
    ax[1].set_xlabel("direction error, normalised (deg)"); ax[1].set_ylabel("direction error, unnormalised (deg)")
    R_.fig(f, "hartley")

    # error against baseline
    f, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for ds, ls, mk_ in (("kitti", "-", "o"), ("euroc", "--", "^")):
        rr = [r for r in rows if r["ds"] == ds]
        bb = [r["b"] for r in rr]
        nm = "KITTI" if ds == "kitti" else "EuRoC"
        ax[0].plot(bb, [r["er_c"] for r in rr], ls, marker=mk_, color=C[0], label=f"{nm}, course eight-point")
        ax[0].plot(bb, [r["er_cv"] for r in rr], ls, marker=mk_, color=C[1], mfc="none", label=f"{nm}, OpenCV five-point")
        ax[1].plot(bb, [r["et_c"] for r in rr], ls, marker=mk_, color=C[0])
        ax[1].plot(bb, [r["et_cv"] for r in rr], ls, marker=mk_, color=C[1], mfc="none")
    for a in ax:
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("ground-truth baseline (m)")
    ax[0].set_ylabel("rotation error (deg)"); ax[1].set_ylabel("translation direction error (deg)")
    ax[0].legend(fontsize=7)
    R_.fig(f, "baseline")

    # triangulation against the Velodyne
    f, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.plot([b["pred"] for b in tbins], [b["spread"] for b in tbins], "o-", color=C[0])
    lo_, hi_ = tbins[0]["pred"] * 0.8, tbins[-1]["pred"] * 1.25
    ax.plot([lo_, hi_], [lo_, hi_], "--", color=REF, lw=1)
    ax.text(0.4, 0.25, "measured = predicted", color=REF, va="center")
    for b in tbins:
        ax.annotate(f"{b['n']}", (b["pred"], b["spread"]), textcoords="offset points", xytext=(-4, 7), ha="right", color="#666666")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("predicted spread of the depth (m)"); ax.set_ylabel("measured spread of the depth error (m)")
    R_.fig(f, "triangulation")

    # degeneracy flags against translation-direction error
    f, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for ds, mk_, col in (("kitti", "o", C[0]), ("euroc", "^", C[1])):
        rr = [r for r in res if r["ds"] == ds]
        nm = "KITTI" if ds == "kitti" else "EuRoC"
        ax[0].scatter([r["parallax"] for r in rr], [r["et_c"] for r in rr], marker=mk_, s=14, facecolor="none", edgecolor=col, label=nm)
        ax[1].scatter([r["rh"] for r in rr], [r["et_c"] for r in rr], marker=mk_, s=14, facecolor="none", edgecolor=col, label=nm)
    ax[0].scatter([pr["parallax"]], [np.median(pair_ang_p)], marker="*", s=90, color=REF, label="warped pair (seed spread)")
    ax[1].scatter([pr["rh"]], [np.median(pair_ang_p)], marker="*", s=90, color=REF)
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[1].set_yscale("log")
    ax[0].set_xlabel("median derotated parallax (px)"); ax[1].set_xlabel("ORB-SLAM's $R_H$")
    for a in ax:
        a.set_axisbelow(True)
    ax[0].set_ylabel("translation direction error (deg)")
    ax[1].axvline(0.45, color=REF, ls="--", lw=1); ax[1].axvline(0.50, color=REF, ls=":", lw=1)
    for x, ha in ((0.45, "right"), (0.50, "left")):                        # above the frame, clear of the markers
        ax[1].annotate(f"{x:.2f}", (x, 1), xycoords=("data", "axes fraction"), xytext=(3 if ha == "right" else -3, 3),
                       textcoords="offset points", ha=ha, va="bottom", color=REF)
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper left", ncols=3, bbox_to_anchor=(0.11, 1.0))
    R_.fig(f, "flags")

    # static version of the interactive figure
    f, ax = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"wspace": 0.3})
    for sc, ls in (("street", "-"), ("room", "--")):
        cs = sorted([c for c in sweep if c["scene"] == sc and c["sigma"] == 0.5], key=lambda c: c["b"])
        ax[0].plot([c["b"] for c in cs], [c["et"] for c in cs], ls, color=C[0], label=f"{sc}, simulated")
        ax[1].plot([c["b"] for c in cs], [c["ez"] for c in cs], ls, color=C[0], label=f"{sc}, simulated")
        ax[1].plot([c["b"] for c in cs], [c["ez_pred"] for c in cs], ls, color=REF, lw=0.9, label=f"{sc}, formula")
    for r in rows:
        ax[0].scatter(r["b"], r["et_c"], marker="o" if r["ds"] == "kitti" else "^", color=C[1], zorder=3,
                      label={1: "KITTI" if r["ds"] == "kitti" else "EuRoC"}.get(r["g"]))
    for a in ax:
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("baseline (m)")
    ax[0].set_ylabel("translation direction error (deg)"); ax[1].set_ylabel("median depth error (%)")
    ax[0].legend(); ax[1].legend()
    R_.fig(f, "sweep")

    # RANSAC samples against inlier ratio
    f, ax = plt.subplots(figsize=(7, 4.2))
    w = np.linspace(0.3, 0.99, 200)
    for s, ls, c in ((8, "-", C[0]), (5, "--", C[1]), (3, ":", C[2])):
        ax.plot(w, [tv.ransac_iterations(x, s, 0.99) for x in w], ls, color=c, lw=2.2, label=f"{s} matches")
    for (nm, x), top, ha in zip(w_rows, (3e3, 4e4, 4e4, 7e2), ("left", "left", "right", "right")):
        ax.plot([x, x], [1, top], color=REF, lw=0.9)                       # a stem from the axis to its label
        nm = nm.replace(" neighbours, ", "\nneighbours, ").replace(" ratio test, ", " the\nratio test,\n")
        ax.annotate(nm, (x, top), textcoords="offset points", xytext=(4 if ha == "left" else -4, 0), ha=ha, va="top", color=REF)
    ax.set_yscale("log"); ax.set_ylim(1, 1e5); ax.set_xlabel("inlier ratio w"); ax.set_ylabel("samples for p = 0.99")
    ax.legend(title="one sample takes", loc="lower left", alignment="left")
    R_.fig(f, "ransac")
    tick("figures")

    # the reader's lab (exercise.py runs the same steps on the reader's functions)
    cv2.setNumThreads(1)
    u1, u2 = sift_matches(kitti_img(1000), kitti_img(1002))
    x1, x2 = cam.pixel_to_normalised(u1, KK), cam.pixel_to_normalised(u2, KK)
    _, inl, _ = tv.ransac_essential(x1, x2, KK, THR, 0.999, rng=np.random.default_rng(0))
    Fx = tv.eight_point(u1[inl], u2[inl], normalise=True)
    Tx = tv.relative_pose(KK.T @ Fx @ KK, x1[inl], x2[inl])[0]
    Tg = pose.inv_T(TK[1000]) @ TK[1002]
    Xx = tv.triangulate_linear(Tg, x1[inl], x2[inl])
    R_["ex_n_inl"] = int(inl.sum())
    R_["ex_epi"] = f"{np.median(ft.epipolar_distance(Fx, u1[inl], u2[inl])):.6f}"
    R_["ex_rot_err"] = f"{rot_err(Tx[:3, :3], Tg[:3, :3]):.6f}"
    R_["ex_dir_err"] = f"{ang(Tx[:3, 3], Tg[:3, 3]):.6f}"
    R_["ex_tri_z"] = f"{np.median(Xx[:, 2]):.6f}"
    R_["ex_tri_front"] = int(((Xx[:, 2] > 0) & (((Xx - Tg[:3, 3]) @ Tg[:3, :3])[:, 2] > 0)).sum())   # in front of both
    R_.write()
