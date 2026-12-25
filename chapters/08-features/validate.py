"""Chapter 08 lab: corners, descriptors and tracks on KITTI 00 and EuRoC V2_01, every match labelled by known geometry.

Criteria, written before the first run (2026-12-17):
  F1 slamfoundry's FAST segment test (t = 20, n = 9, no suppression) flags exactly the pixels OpenCV's FAST (TYPE_9_16,
     nonmaxSuppression off) returns, on KITTI 00 frame 1000 and EuRoC cam0 frame 700, at every pixel at least 4 px
     from the border
  H1 slamfoundry's smaller eigenvalue and Harris response (block 3, k = 0.04) times the OpenCV scale derived in the text
     equal cv2.cornerMinEigenVal and cv2.cornerHarris on the same two images to 1e-4 of the largest response
  H2 slamfoundry.shi_tomasi(2000, quality 0.01, min distance 7) and cv2.goodFeaturesToTrack with the same settings:
     at least 95 % of slamfoundry's corners are OpenCV corners at the same pixel, and the counts agree within 2 %
  O1 slamfoundry's intensity-centroid angle equals OpenCV's ORB keypoint angle for level-0 keypoints of both images,
     99 % within 0.5 deg (OpenCV's fastAtan2 is good to about 0.3 deg)
  O2 rotating the images by 30 deg (counter-clockwise on screen, cv2.getRotationMatrix2D): the angle of the same
     level-0 keypoints changes by -30 +- 3 deg (median), and with the moment names swapped as in the listing printed
     by Gao and Zhang (pdf p. 155) by +30 +- 3 deg
  M1 slamfoundry's Hamming matcher and cv2.BFMatcher(NORM_HAMMING).knnMatch(k=2) on ORB descriptors of KITTI 1000 and
     1001: the two nearest distances are identical for every query, and the nearest index identical wherever the two
     distances differ
  K1 slamfoundry.klt (pyramidal Gauss-Newton) and cv2.calcOpticalFlowPyrLK (window 21, 3 levels, 30 iterations,
     eps 0.01) on Shi-Tomasi corners of KITTI 1000 -> 1001 and EuRoC 700 -> 701, points OpenCV tracks and that lie
     30 px or more inside the image: median difference below 0.05 px, 95th percentile below 0.25 px
  K2 slamfoundry.klt on KITTI frame 1000 and a copy moved by a Fourier shift of (2.3, -1.6) px (the image mirrored to
     make it periodic first), 300 corners at least 60 px inside: error median below 0.02 px, 95th percentile 0.1 px
  K3 the precision of a Lucas-Kanade track predicted by eq-klt-cov, sqrt(2) sigma_n / sqrt(lambda_min(H)) along the
     weakest direction, against 100 Monte Carlo runs with Gaussian noise sigma_n = 2 grey levels on both images,
     400 corners of each test image: the median ratio measured / predicted lies in [0.8, 1.25]
  E1 the labeller on exact geometry: points projected through EuRoC cam0 (with its distortion) at two ground-truth
     poses, then undistorted by the lab's own path, have epipolar distance below 1e-6 px; the same for KITTI's
     rectified pair projected with P0 and P1
  E2 the labels have power: on every trusted pair the shuffled SIFT matches pass the label test at most 10 % of the
     time
Rules fixed before the first run, not checks:
  label threshold tau = 2 px times the scale of the coarser keypoint (ORB 1.2^level, SIFT 2^octave but at least 1,
  KLT 1); rectified KITTI stereo also needs disparity > -tau. A pair is trusted when SIFT matches (ratio 0.8) fitted
  by RANSAC (OpenCV, 0.5 px) give at least 30 fitted inliers and the 90th percentile of their ground-truth epipolar
  distance is below 1 px (tau / 2). Medians over pairs are reported only for cells with 5 or more trusted pairs.
Answerability, computed before building (scratch runs on 14 KITTI and 25 EuRoC pairs): SIFT keeps 190 to 1100 ratio
  matches per pair (binomial error of an inlier rate about 1 to 3 points); shuffled matches pass a 2 px test 0.7 to
  3.3 % of the time; the ground-truth reference error (P90 above) is 0.4 to 2.5 px at KITTI gap 1 (6 of 12 below
  1 px) and 0.6 to 110 px at gap 8 (1 of 12), against 0.2 to 1.0 px at EuRoC gap 1 (11 of 12). So the KITTI temporal
  cells beyond gap 2 may not be answerable with these labels, and differences between methods smaller than about
  3 points of inlier rate are below the label floor.
Run: python chapters/08-features/validate.py [--smoke]   (smoke: 3 reference frames per dataset instead of 20)
"""
import os
import sys
import time
import multiprocessing as mp
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import camera as cam, datasets, features as ft, pose

T0 = time.time()
tick = lambda name: print(f"TIME {name}: {time.time() - T0:.0f} s", flush=True)
TAU0, RATIO, N_REF = 2.0, 0.8, (3 if SMOKE else 20)
METHODS = ["ORB", "SIFT", "KLT"]
GAPS = {"kitti": [1, 2, 4, 8], "euroc": [1, 2, 4, 8, 16]}
DEGRADE = {"blur": [1, 2, 3, 5], "noise": [4, 8, 16, 32], "gain": [0.25, 0.5, 2, 4], "resolution": [1.5, 2, 3, 4]}
IDENT = {"blur": 0, "noise": 0, "gain": 1, "resolution": 1}

# ================================================================ data
CAL = datasets.kitti_calib("00")
KK = CAL["P0"][:, :3]
F_K, B_K = cam.stereo_from_P(CAL["P0"], CAL["P1"])
TK = datasets.kitti_poses("00")
K0, D0, _, _ = cam.euroc_camera()
TE_T, TE_FILES, TE_POSE, TE_OK = ft.euroc_camera_poses()


def kitti_img(i, c=0):
    return cv2.imread(str(datasets.kitti_dir() / f"image_{c}" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)


def euroc_img(i):
    return cv2.imread(str(TE_FILES[i]), cv2.IMREAD_GRAYSCALE)


def und_euroc(u):
    """Raw EuRoC cam0 pixels to undistorted pixels with the same K (chapter 07's Newton undistortion)."""
    xn, _ = cam.undistort(cam.pixel_to_normalised(np.asarray(u, float).reshape(-1, 2), K0), D0)
    return xn @ K0[:2, :2].T + K0[:2, 2]


def pair(ds, i, gap):
    """Images (all frames from i to i + gap, for chained tracking), T_12, K, undistortion and rectified flag."""
    if ds == "kitti" and gap == 0:                                     # gap 0 = the stereo pair of frame i
        return [kitti_img(i, 0), kitti_img(i, 1)], pose.make_T(np.eye(3), [B_K, 0, 0]), KK, None, True
    if ds == "kitti":
        return [kitti_img(k) for k in range(i, i + gap + 1)], pose.inv_T(TK[i]) @ TK[i + gap], KK, None, False
    return [euroc_img(k) for k in range(i, i + gap + 1)], pose.inv_T(TE_POSE[i]) @ TE_POSE[i + gap], K0, und_euroc, False


k_ref = np.linspace(100, 4400, N_REF).round().astype(int)              # KITTI frames 0 to 13 are avoided (ch. 24)
e_lo = int(np.argmax(TE_OK)) + 60
e_hi = int(len(TE_OK) - 1 - np.argmax(TE_OK[::-1])) - 16
e_ref = np.linspace(e_lo, e_hi, N_REF).round().astype(int)


# ================================================================ methods
def sift_scale(kp):
    o = kp.octave & 255
    return max(1.0, 2.0 ** (o - 256 if o >= 128 else o))


def detect(img, method, n=2000):
    """Keypoints (N, 2), their scale, descriptors."""
    if method == "ORB":
        k, d = cv2.ORB_create(n).detectAndCompute(img, None)
        return np.array([p.pt for p in k]).reshape(-1, 2), np.array([1.2 ** p.octave for p in k]), d
    if method == "SIFT":
        k, d = cv2.SIFT_create(n).detectAndCompute(img, None)
        return np.array([p.pt for p in k]).reshape(-1, 2), np.array([sift_scale(p) for p in k]), d
    p, _ = ft.shi_tomasi(img, n, 0.01, 7)
    return p, np.ones(len(p)), None


def twin_distance(u, d, norm):
    """Distance from each descriptor to the nearest other descriptor of the same image more than 10 px away."""
    nn = cv2.BFMatcher(norm).knnMatch(d, d, k=min(8, len(d)))
    out = np.full(len(d), np.inf)
    for i, row in enumerate(nn):
        for m in row:
            if np.hypot(*(u[m.trainIdx] - u[i])) > 10:
                out[i] = m.distance
                break
    return out


def match(imgs, method, det1=None, img2=None):
    """All candidate matches of image 1 into the last image (or img2): pixels, scale, ratio, accepted, cross-check."""
    I1, I2 = imgs[0], (imgs[-1] if img2 is None else img2)
    u1, s1, d1 = det1 if det1 is not None else detect(I1, method)
    if method == "KLT":
        p, ok = u1.copy(), np.ones(len(u1), bool)
        chain = imgs[1:-1] + [I2] if img2 is None else [I2]
        prev = I1
        for nxt in chain:                                              # frame by frame, as a tracker runs
            p, ok_k = ft.track(prev, nxt, p)
            ok &= ok_k
            prev = nxt
        n = len(u1)
        return dict(u1=u1, u2=p, s=np.ones(n), ratio=np.zeros(n), acc=ok, mut=ok, twin=np.full(n, np.nan), d1=np.zeros(n))
    u2, s2, d2 = detect(I2, method)
    norm = cv2.NORM_HAMMING if method == "ORB" else cv2.NORM_L2
    bf = cv2.BFMatcher(norm)
    nn = bf.knnMatch(d1, d2, k=2)
    q = np.array([m[0].trainIdx for m in nn])
    dist = np.array([[m[0].distance, m[1].distance] for m in nn])
    back = np.array([m[0].trainIdx for m in bf.knnMatch(d2, d1, k=1)])
    ratio = dist[:, 0] / np.maximum(dist[:, 1], 1e-9)
    return dict(u1=u1, u2=u2[q], s=np.maximum(s1, s2[q]), ratio=ratio, acc=ft.ratio_test(dist, RATIO),
                mut=ft.mutual(q, back), twin=twin_distance(u1, d1, norm), d1=dist[:, 0])


def label(m, T12, K, und, rect, scale2=1.0):
    """Epipolar distance (px) and inlier flag of every candidate, by ground-truth geometry only."""
    u1, u2 = (und(m["u1"]), und(m["u2"])) if und else (m["u1"], m["u2"])
    e = ft.epipolar_distance(ft.fundamental(T12, K, K), u1, u2)
    tau = TAU0 * np.maximum(m["s"], scale2)
    inl = e <= tau
    if rect:
        inl &= (u1[:, 0] - u2[:, 0]) > -tau
    return e, tau, inl


def trust(imgs, T12, K, und, seed):
    """The ground truth checked against a second estimate of the same motion: E fitted by RANSAC to SIFT matches.
    Returns the 90th percentile of the ground-truth epipolar distance over the fit's inliers, and their number."""
    m = match(imgs[:1] + imgs[-1:], "SIFT")
    a = m["acc"]
    u1, u2 = (und(m["u1"][a]), und(m["u2"][a])) if und else (m["u1"][a], m["u2"][a])
    if len(u1) < 8:
        return np.inf, 0, np.nan
    x1, x2 = cam.pixel_to_normalised(u1, K), cam.pixel_to_normalised(u2, K)
    cv2.setRNGSeed(seed)
    E, _ = cv2.findEssentialMat(x2, x1, np.eye(3), cv2.RANSAC, 0.999, 0.5 / K[0, 0])
    if E is None or E.shape != (3, 3):
        return np.inf, 0, np.nan
    Fk = np.linalg.inv(K).T @ E @ np.linalg.inv(K)
    fit_in = ft.epipolar_distance(Fk, u1, u2) < 0.5
    e_gt = ft.epipolar_distance(ft.fundamental(T12, K, K), u1, u2)
    rng = np.random.default_rng(seed)
    chance = np.mean(ft.epipolar_distance(ft.fundamental(T12, K, K), u1, u2[rng.permutation(len(u2))]) <= TAU0)
    return (np.percentile(e_gt[fit_in], 90) if fit_in.sum() else np.inf), int(fit_in.sum()), chance


def degrade(img, kind, level):
    I = img.astype(float)
    if kind == "blur" and level > 0:
        I = cv2.GaussianBlur(I, (0, 0), level)
    elif kind == "noise" and level > 0:
        I = I + np.random.default_rng(int(level * 1000) + int(img[10, 10])).normal(0, level, I.shape)
    elif kind == "gain":
        I = I * level
    elif kind == "resolution" and level > 1:
        h, w = img.shape
        I = cv2.resize(cv2.resize(I, (round(w / level), round(h / level)), interpolation=cv2.INTER_AREA), (w, h),
                       interpolation=cv2.INTER_LINEAR)
    return np.clip(np.round(I), 0, 255).astype(np.uint8)


def repeatability(p1, s1, p2, s2):
    """Mikolajczyk et al.'s score for an identity mapping: one-to-one pairs within 1.5 px x scale, over the smaller
    of the two counts."""
    if len(p1) == 0 or len(p2) == 0:
        return 0.0
    # SIFT repeats a location once per dominant orientation; one region, so count it once (ledger: 83 % on identity)
    p1, i1 = np.unique(p1, axis=0, return_index=True)
    p2, i2 = np.unique(p2, axis=0, return_index=True)
    s1, s2 = s1[i1], s2[i2]
    d, j = cKDTree(p2).query(p1)
    i_back = cKDTree(p1).query(p2[j])[1]
    one2one = (i_back == np.arange(len(p1))) & (d <= 1.5 * np.maximum(s1, s2[j]))
    return one2one.sum() / min(len(p1), len(p2))


def job(args):
    """One pair: trust test, every method's labelled candidates, and (for degradation pairs) the degradation sweep."""
    ds, i, gap, sweep = args
    cv2.setNumThreads(1)
    imgs, T12, K, und, rect = pair(ds, i, gap)
    seed = 7919 * i + gap
    p90, n_fit, chance = trust(imgs, T12, K, und, seed)
    out = dict(ds=ds, i=i, gap=gap, p90=p90, n_fit=n_fit, chance=chance, m={})
    dets = {meth: detect(imgs[0], meth) for meth in METHODS}
    for meth in METHODS:
        m = match(imgs, meth, dets[meth])
        m["e"], m["tau"], m["inl"] = label(m, T12, K, und, rect)
        out["m"][meth] = m
    if sweep:
        out["deg"], out["rep"] = {}, {}
        for kind, levels in DEGRADE.items():
            for lev in levels:
                I2 = degrade(imgs[-1], kind, lev)
                I1d = degrade(imgs[0], kind, lev)
                for meth in METHODS:
                    m = match([imgs[0], I2], meth, dets[meth])
                    _, _, inl = label(m, T12, K, und, rect)
                    out["deg"][(kind, lev, meth)] = (int(m["acc"].sum()), int((inl & m["acc"]).sum()))
                    p2, s2, _ = detect(I1d, meth)
                    out["rep"][(kind, lev, meth)] = repeatability(dets[meth][0], dets[meth][1], p2, s2)
        for meth in METHODS:
            p2, s2, _ = dets[meth]
            out["rep"][("none", 0, meth)] = repeatability(p2, s2, p2, s2)
    return out


if __name__ == "__main__":
    R = Results(__file__)
    rng = np.random.default_rng(2026)

    # ================================================================ checks against OpenCV and known answers
    test_imgs = {"KITTI 1000": kitti_img(1000), "EuRoC 700": euroc_img(700)}
    f1 = []
    for name, img in test_imgs.items():
        det = cv2.FastFeatureDetector_create(20, False, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
        cvm = np.zeros(img.shape, bool)
        for k in det.detect(img):
            cvm[int(round(k.pt[1])), int(round(k.pt[0]))] = True
        mine = ft.fast_mask(img, 20, 9)
        f1.append((name, int((mine[4:-4, 4:-4] != cvm[4:-4, 4:-4]).sum()), int(mine.sum())))
    R.check("F1 FAST segment test = OpenCV", all(d == 0 for _, d, _ in f1),
            ", ".join(f"{n}: {d} pixels differ of {c} flagged" for n, d, c in f1))
    R["fast_n_kitti"] = f1[0][2]

    h1, h2 = [], []
    for name, img in test_imgs.items():
        A, B, Cc = ft.structure_tensor(img, 3)
        e_mine, h_mine = ft.min_eig(A, B, Cc) * ft.OPENCV_SCALE(3), ft.harris(A, B, Cc, 0.04) * ft.OPENCV_SCALE(3) ** 2
        e_cv, h_cv = cv2.cornerMinEigenVal(img, 3, 3), cv2.cornerHarris(img, 3, 3, 0.04)
        h1.append((name, np.abs(e_mine - e_cv).max() / np.abs(e_cv).max(), np.abs(h_mine - h_cv).max() / np.abs(h_cv).max()))
        p_m, _ = ft.shi_tomasi(img, 2000, 0.01, 7)
        p_c = cv2.goodFeaturesToTrack(img, 2000, 0.01, 7, blockSize=3)[:, 0]
        same = len(set(map(tuple, p_m.astype(int))) & set(map(tuple, np.round(p_c).astype(int))))
        h2.append((name, same / len(p_m), len(p_m), len(p_c)))
    R.check("H1 min eigenvalue and Harris = OpenCV", all(a < 1e-4 and b < 1e-4 for _, a, b in h1),
            ", ".join(f"{n}: {a:.1e}, {b:.1e}" for n, a, b in h1))
    R.check("H2 Shi-Tomasi selection = goodFeaturesToTrack",
            all(f >= 0.95 and abs(a - b) <= 0.02 * b for _, f, a, b in h2),
            ", ".join(f"{n}: {100 * f:.1f} % same, {a} vs {b} corners" for n, f, a, b in h2))
    R["h1_err"] = f"{max(max(a, b) for _, a, b in h1):.0e}"
    R["h2_same_pct"] = f"{100 * min(f for _, f, _, _ in h2):.1f}"
    R["opencv_scale_3"] = f"{1 / ft.OPENCV_SCALE(3):.0f}"

    o1, o2 = [], []
    for name, img in test_imgs.items():
        kps = [k for k in cv2.ORB_create(2000).detect(img, None) if k.octave == 0]
        pts = np.array([k.pt for k in kps])
        dang = (ft.ic_angle(img, pts) - np.array([k.angle for k in kps]) + 180) % 360 - 180
        o1.append((name, np.mean(np.abs(dang) <= 0.5), len(kps)))
        h, w = img.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
        rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)
        pr = pts @ M[:, :2].T + M[:, 2]
        keep = (np.hypot(*(pts - [w / 2, h / 2]).T) < min(h, w) / 2 - 20) & \
               (pr[:, 0] > 20) & (pr[:, 0] < w - 20) & (pr[:, 1] > 20) & (pr[:, 1] < h - 20)
        ch = lambda sw: np.median((ft.ic_angle(rot, pr[keep], swap=sw) - ft.ic_angle(img, pts[keep], swap=sw) + 180) % 360 - 180)
        o2.append((name, ch(False), ch(True), int(keep.sum())))
    R.check("O1 intensity-centroid angle = OpenCV ORB", all(f >= 0.99 for _, f, _ in o1),
            ", ".join(f"{n}: {100 * f:.2f} % within 0.5 deg of {k}" for n, f, k in o1))
    R.check("O2 a 30 deg rotation: -30 deg (Rublee), +30 deg (printed listing)",
            all(abs(a + 30) <= 3 and abs(b - 30) <= 3 for _, a, b, _ in o2),
            ", ".join(f"{n}: {a:+.1f}, {b:+.1f} deg over {k}" for n, a, b, k in o2))
    R["o1_pct"] = f"{100 * min(f for _, f, _ in o1):.1f}"
    R["o2_rublee"], R["o2_gao"] = (f"{np.mean([x[i] for x in o2]):+.1f}" for i in (1, 2))

    I1, I2 = kitti_img(1000), kitti_img(1001)
    k1_, d1_ = cv2.ORB_create(2000).detectAndCompute(I1, None)
    k2_, d2_ = cv2.ORB_create(2000).detectAndCompute(I2, None)
    idx, dist = ft.knn(ft.hamming(d1_, d2_), 2)
    cvm = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1_, d2_, k=2)
    cd = np.array([[m[0].distance, m[1].distance] for m in cvm])
    ci = np.array([m[0].trainIdx for m in cvm])
    strict = dist[:, 0] < dist[:, 1]
    R.check("M1 Hamming matcher = BFMatcher", (cd == dist).all() and (ci[strict] == idx[strict, 0]).all(),
            f"{len(cd)} queries, {int((cd != dist).any(1).sum())} distance rows differ, "
            f"{int((ci[strict] != idx[strict, 0]).sum())} indices differ where unambiguous")

    tick("checks F, H, O, M")
    k1r = []
    for a, b in ((kitti_img(1000), kitti_img(1001)), (euroc_img(700), euroc_img(701))):
        p, _ = ft.shi_tomasi(a, 500, 0.01, 7)
        mine, lam, _ = ft.klt(a, b, p, 21, 3, 30, 0.01)
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01)
        cvp, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p.astype(np.float32)[:, None], None, winSize=(21, 21),
                                              maxLevel=3, criteria=crit)
        h, w = a.shape
        ok = (st.ravel() == 1) & (cvp[:, 0, 0] > 30) & (cvp[:, 0, 0] < w - 30) & (cvp[:, 0, 1] > 30) & (cvp[:, 0, 1] < h - 30)
        dd = np.linalg.norm(mine[ok] - cvp[ok, 0], axis=1)
        k1r.append((np.median(dd), np.percentile(dd, 95), int(ok.sum())))
    R.check("K1 slamfoundry KLT = OpenCV pyramidal LK", all(m < 0.05 and q < 0.25 for m, q, _ in k1r),
            ", ".join(f"median {m:.3f} px, P95 {q:.3f} px over {n}" for m, q, n in k1r))
    R["k1_median"], R["k1_p95"] = f"{max(m for m, _, _ in k1r):.3f}", f"{max(q for _, q, _ in k1r):.2f}"

    img = kitti_img(1000).astype(float)
    big = np.block([[img, img[:, ::-1]], [img[::-1], img[::-1, ::-1]]])          # mirrored: periodic, no seam
    shift = np.array([2.3, -1.6])
    moved = np.real(np.fft.ifft2(ndimage.fourier_shift(np.fft.fft2(big), shift[::-1])))[:img.shape[0], :img.shape[1]]
    p, _ = ft.shi_tomasi(img.astype(np.uint8), 2000, 0.01, 7)
    p = p[(p[:, 0] > 60) & (p[:, 0] < img.shape[1] - 60) & (p[:, 1] > 60) & (p[:, 1] < img.shape[0] - 60)][:300]
    got, _, _ = ft.klt(img, moved, p, 21, 3, 30, 0.01)
    err = np.linalg.norm(got - p - shift, axis=1)
    R.check("K2 KLT recovers a known shift", np.median(err) < 0.02 and np.percentile(err, 95) < 0.1,
            f"median {np.median(err):.4f} px, P95 {np.percentile(err, 95):.4f} px over {len(p)} corners")
    R["k2_median"], R["k2_p95"] = f"{np.median(err):.3f}", f"{np.percentile(err, 95):.3f}"
    # ---- post hoc, written on 2026-12-17 after K2 failed in the smoke run (see ledger.md): the tests that found the cause
    def shifted(sh):
        return np.real(np.fft.ifft2(ndimage.fourier_shift(np.fft.fft2(big), np.array(sh)[::-1])))[:img.shape[0], :img.shape[1]]
    tight, _, _ = ft.klt(img, moved, p, 21, 3, 300, 1e-6)
    err_t = np.linalg.norm(tight - p - shift, axis=1)
    got_i, _, _ = ft.klt(img, shifted((2.0, -1.0)), p, 21, 3, 300, 1e-6)
    err_i = np.linalg.norm(got_i - p - [2.0, -1.0], axis=1)
    R.check("K2b (post hoc) integer shift exact; tighter stopping changes nothing",
            err_i.max() < 1e-6 and abs(np.median(err_t) - np.median(err)) < 0.002,
            f"integer shift max error {err_i.max():.1e} px; eps 1e-6 and 300 iterations: median {np.median(err_t):.4f} px")
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01)
    cvp, st, _ = cv2.calcOpticalFlowPyrLK(img.astype(np.uint8), np.clip(np.round(moved), 0, 255).astype(np.uint8),
                                          p.astype(np.float32)[:, None], None, winSize=(21, 21), maxLevel=3, criteria=crit)
    err_cv = np.linalg.norm(cvp[st.ravel() == 1, 0] - p[st.ravel() == 1] - shift, axis=1)
    R["k2_cv_median"], R["k2_tight_median"] = f"{np.median(err_cv):.3f}", f"{np.median(err_t):.3f}"
    R["k2_int_max"] = f"{err_i.max():.0e}"

    tick("K1-K2")
    SN = 2.0
    k3 = {}
    for name, im0 in test_imgs.items():
        clean = im0.astype(float)
        p, _ = ft.shi_tomasi(im0, 400, 0.001, 5)
        h, w = im0.shape
        p = p[(p[:, 0] > 15) & (p[:, 0] < w - 15) & (p[:, 1] > 15) & (p[:, 1] < h - 15)]
        _, lam0, _ = ft.klt(clean, clean, p, 21, 0, 1, 0.01)
        X = np.arange(-10, 11.0)
        gx, gy = ft.scharr(clean)
        U, V = p[:, :1] + np.repeat(X, 21)[None], p[:, 1:] + np.tile(X, 21)[None]
        Gx, Gy = ft.bilinear(gx, U, V), ft.bilinear(gy, U, V)
        Hm = np.stack([[(Gx * Gx).sum(1), (Gx * Gy).sum(1)], [(Gx * Gy).sum(1), (Gy * Gy).sum(1)]]).transpose(2, 0, 1)
        evals, evecs = np.linalg.eigh(Hm)
        weak = evecs[:, :, 0]
        runs = []
        for _ in range(100):
            a = clean + rng.normal(0, SN, clean.shape)
            b = clean + rng.normal(0, SN, clean.shape)
            got, _, _ = ft.klt(a, b, p, 21, 0, 30, 0.001)
            runs.append(((got - p) * weak).sum(1))
        meas = np.std(runs, axis=0, ddof=1)
        pred = np.sqrt(2) * SN / np.sqrt(evals[:, 0])                          # eq-klt-cov
        A, B, Cc = ft.structure_tensor(im0, 3)
        hr = ft.harris(A, B, Cc)[np.round(p[:, 1]).astype(int), np.round(p[:, 0]).astype(int)]
        k3[name] = dict(meas=meas, pred=pred, lam=evals[:, 0], harris=hr)
    ratios = {n: np.median(v["meas"] / v["pred"]) for n, v in k3.items()}
    R.check("K3 KLT precision = sqrt(2) sigma_n / sqrt(lambda_min)", all(0.8 <= r <= 1.25 for r in ratios.values()),
            ", ".join(f"{n}: median ratio {r:.3f} over {len(k3[n]['meas'])} corners" for n, r in ratios.items()))
    R["k3_ratio"] = ", ".join(f"{r:.2f}" for r in ratios.values())
    allm = np.concatenate([v["meas"] for v in k3.values()])
    allp = np.concatenate([v["pred"] for v in k3.values()])
    allh = np.concatenate([v["harris"] for v in k3.values()])
    from scipy.stats import spearmanr
    R["k3_rho_lam"] = f"{spearmanr(allp, allm)[0]:.2f}"
    R["k3_rho_harris"] = f"{-spearmanr(allh, allm)[0]:.2f}"
    R["k3_meas_range"] = f"{np.percentile(allm, 5):.3f} to {np.percentile(allm, 95):.2f}"
    R["k3_n"] = len(allm)

    tick("K3")
    # ---- E1: the labeller on exact geometry
    i, j = 700, 704
    X = np.c_[rng.uniform(-3, 3, (500, 2)), rng.uniform(1.5, 8, 500)]          # points in camera j
    T12 = pose.inv_T(TE_POSE[i]) @ TE_POSE[j]
    raw_j = cam.project(X, K0, D0)
    raw_i = cam.project(pose.transform(T12, X), K0, D0)
    e_eu = ft.epipolar_distance(ft.fundamental(T12, K0, K0), und_euroc(raw_i), und_euroc(raw_j)).max()
    Xk = np.c_[rng.uniform(-8, 8, (500, 2)), rng.uniform(3, 60, 500)]
    hom = np.c_[Xk, np.ones(500)]
    uL, uR = (hom @ CAL["P0"].T), (hom @ CAL["P1"].T)
    uL, uR = uL[:, :2] / uL[:, 2:], uR[:, :2] / uR[:, 2:]
    e_k = ft.epipolar_distance(ft.fundamental(pose.make_T(np.eye(3), [B_K, 0, 0]), KK, KK), uL, uR).max()
    R.check("E1 labeller exact on projected points", e_eu < 1e-6 and e_k < 1e-6, f"EuRoC {e_eu:.1e} px, KITTI stereo {e_k:.1e} px")

    # ================================================================ the pairs
    jobs = [("kitti", int(i), g, g == 0) for i in k_ref for g in [0] + GAPS["kitti"]] + \
           [("euroc", int(i), g, g == 1) for i in e_ref for g in GAPS["euroc"]]
    # spawn, not fork: a child forked after OpenCV started its thread pool deadlocks (seen in the first smoke run)
    with mp.get_context("spawn").Pool(min(16, os.cpu_count())) as pool:
        res = pool.map(job, jobs, chunksize=1)
    tick("pairs")
    for r in res:
        r["trusted"] = r["p90"] < TAU0 / 2 and r["n_fit"] >= 30

    def cell(ds, gap, trusted_only=True):
        return [r for r in res if r["ds"] == ds and r["gap"] == gap and (r["trusted"] or not trusted_only)]

    chance_t = [r["chance"] for r in res if r["trusted"]]
    R.check("E2 labels have power: shuffled matches pass at most 10 %", max(chance_t) <= 0.10,
            f"chance pass rate on {len(chance_t)} trusted pairs: median {100 * np.median(chance_t):.1f} %, "
            f"max {100 * max(chance_t):.1f} %")
    R["chance_med"], R["chance_max"] = f"{100 * np.median(chance_t):.1f}", f"{100 * max(chance_t):.1f}"

    # ---- trust table
    rows = []
    for ds, gaps in (("kitti", [0] + GAPS["kitti"]), ("euroc", GAPS["euroc"])):
        for g in gaps:
            allp = cell(ds, g, False)
            tr = [r for r in allp if r["trusted"]]
            p90s = np.array([r["p90"] for r in allp])
            key = f"{ds}_{'s' if g == 0 else g}"
            R[f"n_{key}"], R[f"t_{key}"] = len(allp), len(tr)
            R[f"p90_{key}"] = f"{np.median(p90s):.2f}"
            row = dict(ds=ds, g=g, n=len(allp), t=len(tr), p90=p90s)
            for meth in METHODS:
                acc = [r["m"][meth]["acc"].sum() for r in tr]
                inl = [(r["m"][meth]["acc"] & r["m"][meth]["inl"]).sum() for r in tr]
                rate = [b / a if a else np.nan for a, b in zip(acc, inl)]
                row[meth] = (np.median(rate) if len(tr) >= 5 else np.nan, np.median(acc) if len(tr) >= 5 else np.nan,
                             np.median(inl) if len(tr) >= 5 else np.nan)
                ok = len(tr) >= 5
                R[f"inl_{meth}_{key}"] = f"{100 * row[meth][0]:.0f}" if ok else "n/a"
                R[f"acc_{meth}_{key}"] = f"{row[meth][1]:.0f}" if ok else "n/a"
                R[f"ninl_{meth}_{key}"] = f"{row[meth][2]:.0f}" if ok else "n/a"
                # sensitivity of the label to its threshold
                for fac, tag in ((0.5, "half"), (2.0, "double")):
                    rr = [np.mean(r["m"][meth]["e"][r["m"][meth]["acc"]] <= fac * r["m"][meth]["tau"][r["m"][meth]["acc"]])
                          for r in tr if r["m"][meth]["acc"].any()]
                    R[f"inl{tag}_{meth}_{key}"] = f"{100 * np.median(rr):.0f}" if ok else "n/a"
            rows.append(row)
    for r_ in rows:
        print("CELL", r_["ds"], r_["g"], f"trusted {r_['t']}/{r_['n']}", {m: tuple(np.round(r_[m], 3)) for m in METHODS})

    # ---- accuracy of correct matches: residual of inliers at gap 1 (what tracking buys)
    for ds, g in (("kitti", 1), ("euroc", 1)):
        for meth in METHODS:
            es = np.concatenate([r["m"][meth]["e"][r["m"][meth]["acc"] & r["m"][meth]["inl"]] for r in cell(ds, g)] or [np.array([np.nan])])
            R[f"res_{meth}_{ds}"] = f"{np.median(es):.2f}"

    # ---- ratio test: precision and recall from the labels; Lowe's printed numbers; cross-check; Gao's rule
    thr = np.round(np.arange(0.30, 1.0001, 0.01), 2)
    pr_series = []
    for ds, gaps in (("kitti", [0, 1]), ("euroc", [1])):
        pool_pairs = [r for g in gaps for r in cell(ds, g)]
        for meth in ("ORB", "SIFT"):
            ratio = np.concatenate([r["m"][meth]["ratio"] for r in pool_pairs])
            inl = np.concatenate([r["m"][meth]["inl"] for r in pool_pairs])
            mut = np.concatenate([r["m"][meth]["mut"] for r in pool_pairs])
            for cross in (False, True):
                keep = mut if cross else np.ones(len(ratio), bool)
                P = [float(np.mean(inl[(ratio < t) & keep])) if ((ratio < t) & keep).any() else None for t in thr]
                Rc = [float(((ratio < t) & keep & inl).sum() / inl.sum()) for t in thr]
                N = [int(((ratio < t) & keep).sum()) for t in thr]
                pr_series.append(dict(method=meth, dataset=ds, cross=cross, P=P, R=Rc, N=N))
            hi_in, hi_out = np.histogram(ratio[inl], np.linspace(0, 1, 41))[0], np.histogram(ratio[~inl], np.linspace(0, 1, 41))[0]
            for s_ in pr_series[-2:]:
                s_["hist_in"], s_["hist_out"] = hi_in.tolist(), hi_out.tolist()
            key = f"{meth}_{ds}"
            R[f"lowe_rej_false_{key}"] = f"{100 * np.mean(ratio[~inl] >= 0.8):.0f}"
            R[f"lowe_drop_true_{key}"] = f"{100 * np.mean(ratio[inl] >= 0.8):.0f}"
            R[f"cand_inl_{key}"] = f"{100 * inl.mean():.0f}"
            R[f"p08_{key}"] = f"{100 * np.mean(inl[ratio < 0.8]):.1f}"
            R[f"r08_{key}"] = f"{100 * ((ratio < 0.8) & inl).sum() / inl.sum():.0f}"
            R[f"p08x_{key}"] = f"{100 * np.mean(inl[(ratio < 0.8) & mut]):.1f}"
            R[f"r08x_{key}"] = f"{100 * ((ratio < 0.8) & mut & inl).sum() / inl.sum():.0f}"
            R[f"pmut_{key}"] = f"{100 * np.mean(inl[mut]):.1f}"
            R[f"rmut_{key}"] = f"{100 * (mut & inl).sum() / inl.sum():.0f}"
            if meth == "ORB":
                gp, gr = [], []
                for r in pool_pairs:
                    m = r["m"]["ORB"]
                    a = m["d1"] <= max(2 * m["d1"].min(), 30)                   # Gao and Zhang's rule, pdf p. 154
                    gp.append(np.mean(m["inl"][a]) if a.any() else np.nan)
                    gr.append((a & m["inl"]).sum() / max(m["inl"].sum(), 1))
                R[f"gao_p_{ds}"], R[f"gao_r_{ds}"] = f"{100 * np.nanmedian(gp):.0f}", f"{100 * np.median(gr):.0f}"
                R[f"gao_n_{ds}"] = f"{np.median([(r['m']['ORB']['d1'] <= max(2 * r['m']['ORB']['d1'].min(), 30)).sum() for r in pool_pairs]):.0f}"
    R.data("ratio", dict(thr=thr.tolist(), series=pr_series))

    # ---- repeated texture: confident wrong matches against the query's twin in its own image
    tw = {}
    for ds, gaps in (("kitti", [1, 2]), ("euroc", [1, 2])):
        pool_pairs = [r for g in gaps for r in cell(ds, g)]
        for meth in ("ORB", "SIFT"):
            twin = np.concatenate([r["m"][meth]["twin"][r["m"][meth]["acc"]] for r in pool_pairs])
            wrong = np.concatenate([(r["m"][meth]["e"] > 3 * r["m"][meth]["tau"])[r["m"][meth]["acc"]] for r in pool_pairs])
            ratio = np.concatenate([r["m"][meth]["ratio"][r["m"][meth]["acc"]] for r in pool_pairs])
            q = np.nanpercentile(twin[np.isfinite(twin)], [25, 50, 75])
            b = np.digitize(twin, q)
            rates = [float(np.mean(wrong[b == k])) for k in range(4)]
            tw[(ds, meth)] = dict(rates=rates, q=q, n=len(twin), wrong=int(wrong.sum()))
            R[f"tw_low_{meth}_{ds}"], R[f"tw_high_{meth}_{ds}"] = f"{100 * rates[0]:.1f}", f"{100 * rates[3]:.1f}"
            R[f"tw_x_{meth}_{ds}"] = f"{rates[0] / max(rates[3], 1e-9):.1f}"
            R[f"tw_wrong_{meth}_{ds}"], R[f"tw_n_{meth}_{ds}"] = int(wrong.sum()), len(twin)
            R[f"tw_lowshare_{meth}_{ds}"] = f"{100 * np.mean(b[wrong] == 0):.0f}"
            R[f"tw_ratio_{meth}_{ds}"] = f"{np.median(ratio[wrong]):.2f}" if wrong.any() else "n/a"
            R[f"tw_q1_{meth}_{ds}"] = f"{q[0]:.0f}"

    # ---- the grid that spreads ORB keypoints (trusted gap-1 pairs)
    gridrows = {}
    for ds in ("kitti", "euroc"):
        cov_p, cov_g, inl_p, inl_g, rate_p, rate_g = [], [], [], [], [], []
        for r in cell(ds, 1)[:10]:
            imgs, T12, K, und, rect = pair(ds, r["i"], 1)
            h, w = imgs[0].shape
            cells = lambda p: len(set(map(tuple, (p // 40).astype(int)))) / ((h // 40 + 1) * (w // 40 + 1))
            orb = cv2.ORB_create(10000)
            kp = orb.detect(imgs[0], None)
            sel = ft.grid_select(np.array([k.pt for k in kp]), np.array([k.response for k in kp]), (h, w), 2000)
            kp_g, d_g = orb.compute(imgs[0], [kp[s] for s in sel])
            u_g, s_g = np.array([k.pt for k in kp_g]), np.array([1.2 ** k.octave for k in kp_g])
            for det1, cv_, il_, rt_ in (((None), cov_p, inl_p, rate_p), ((u_g, s_g, d_g), cov_g, inl_g, rate_g)):
                m = match(imgs, "ORB", det1)
                _, _, inl = label(m, T12, K, und, rect)
                cv_.append(cells(m["u1"])); il_.append((inl & m["acc"]).sum()); rt_.append(np.mean(inl[m["acc"]]))
        for tag, v in (("cov_p", cov_p), ("cov_g", cov_g), ("ginl_p", inl_p), ("ginl_g", inl_g)):
            R[f"{tag}_{ds}"] = f"{100 * np.median(v):.0f}" if tag.startswith("cov") else f"{np.median(v):.0f}"
        R[f"grate_p_{ds}"], R[f"grate_g_{ds}"] = f"{100 * np.median(rate_p):.0f}", f"{100 * np.median(rate_g):.0f}"

    # ---- degradation sweep
    deg_pairs = {ds: [r for r in res if r["ds"] == ds and "deg" in r and r["trusted"]] for ds in ("kitti", "euroc")}
    deg = {}
    for ds, rs in deg_pairs.items():
        R[f"deg_n_{ds}"] = len(rs)
        for kind, levels in DEGRADE.items():
            for meth in METHODS:
                xs = sorted([IDENT[kind]] + levels)
                rate, cnt, rep = [], [], []
                for lev in xs:
                    if lev == IDENT[kind]:
                        a = [r["m"][meth]["acc"].sum() for r in rs]
                        b = [(r["m"][meth]["acc"] & r["m"][meth]["inl"]).sum() for r in rs]
                        rep.append(np.median([r["rep"][("none", 0, meth)] for r in rs]) if rs else np.nan)
                    else:
                        a = [r["deg"][(kind, lev, meth)][0] for r in rs]
                        b = [r["deg"][(kind, lev, meth)][1] for r in rs]
                        rep.append(np.median([r["rep"][(kind, lev, meth)] for r in rs]) if rs else np.nan)
                    rr = [y / x for x, y in zip(a, b) if x]                     # no accepted match: no rate (ledger)
                    rate.append(np.median(rr) if rr else np.nan)
                    cnt.append(np.median(b) if rs else np.nan)
                deg[(ds, kind, meth)] = (xs, rate, cnt, rep)
                for lev, rt, cn, rp in zip(xs, rate, cnt, rep):
                    tag = f"{ds}_{kind}_{lev:g}_{meth}".replace(".", "p")
                    R[f"dr_{tag}"], R[f"dc_{tag}"], R[f"rep_{tag}"] = (f"{100 * rt:.0f}" if np.isfinite(rt) else "n/a"), f"{cn:.0f}", f"{100 * rp:.0f}"

    # ---- EuRoC cam0-cam1 with the sensor.yaml extrinsics (a measurement, not used for labels)
    _, _, TE1, _ = ft.euroc_camera_poses(cam="cam1")
    K1c, D1c, _, _ = cam.euroc_camera(cam="cam1")
    files1 = ft.euroc_camera_poses(cam="cam1")[1]
    st_med = []
    for i in e_ref[:3]:
        a, b = euroc_img(i), cv2.imread(str(files1[i]), cv2.IMREAD_GRAYSCALE)
        m = match([a, b], "SIFT")
        u1 = und_euroc(m["u1"][m["acc"]])
        xn, _ = cam.undistort(cam.pixel_to_normalised(m["u2"][m["acc"]], K1c), D1c)
        u2 = xn @ K1c[:2, :2].T + K1c[:2, 2]
        T01 = pose.inv_T(TE_POSE[i]) @ TE1[i]
        st_med.append(np.median(ft.epipolar_distance(ft.fundamental(T01, K0, K1c), u1, u2)))
    R["eu_stereo_med"] = f"{np.min(st_med):.1f} to {np.max(st_med):.1f}"

    tick("summaries")
    # ================================================================ numbers the reader's exercise.py reproduces
    img = kitti_img(1000)
    A, B, Cc = ft.structure_tensor(img, 3)
    Hr = ft.harris(A, B, Cc, 0.04)
    peaks = (Hr > 0.01 * Hr.max()) & (Hr == ndimage.maximum_filter(Hr, 3))
    R["ex_harris_max"], R["ex_harris_n"] = f"{Hr.max():.6e}", int(peaks.sum())
    imgs, T12, K, und, rect = pair("euroc", 700, 1)
    ka, da = cv2.ORB_create(2000).detectAndCompute(imgs[0], None)
    kb, db = cv2.ORB_create(2000).detectAndCompute(imgs[1], None)
    idx, dist = ft.knn(ft.hamming(da, db), 2)
    m = dict(u1=np.array([k.pt for k in ka]), u2=np.array([k.pt for k in kb])[idx[:, 0]],
             s=np.maximum([1.2 ** k.octave for k in ka], np.array([1.2 ** k.octave for k in kb])[idx[:, 0]]))
    _, _, inl = label(m, T12, K, und, rect)
    a = ft.ratio_test(dist, 0.8)
    R["ex_n_cand"], R["ex_n_inl"], R["ex_n_acc"] = len(inl), int(inl.sum()), int(a.sum())
    R["ex_precision"], R["ex_recall"] = f"{np.mean(inl[a]):.6f}", f"{(a & inl).sum() / inl.sum():.6f}"

    # ================================================================ figures
    # 1. responses on a KITTI crop
    crop = (slice(120, 330), slice(380, 900))
    e_r = ft.min_eig(A, B, Cc)
    f, ax = plt.subplots(3, 1, figsize=(9, 7.2))
    im_ = ax[0].imshow(img[crop], cmap="gray"); ax[0].set_title("KITTI 00 frame 1000", loc="left")
    f.colorbar(im_, ax=ax[0], fraction=0.02, pad=0.01).ax.set_visible(False)    # same width as the panels below
    im_ = ax[1].imshow(np.log10(1 + np.maximum(e_r[crop], 0)), cmap="magma")
    ax[1].set_title("smaller eigenvalue of the structure tensor, log10(1 + λmin)", loc="left")
    f.colorbar(im_, ax=ax[1], fraction=0.02, pad=0.01)
    lim = np.percentile(np.abs(Hr[crop]), 99.5)
    im_ = ax[2].imshow(Hr[crop], cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[2].set_title("Harris response det − 0.04 tr²: red corners, blue edges", loc="left")
    f.colorbar(im_, ax=ax[2], fraction=0.02, pad=0.01)
    for a_ in ax:
        a_.set_axis_off()
    R.fig(f, "responses")

    # 2. ORB with and without the grid
    img_g = kitti_img(1000)
    h, w = img_g.shape
    kp_plain = cv2.ORB_create(2000).detect(img_g, None)
    kp_all = cv2.ORB_create(10000).detect(img_g, None)
    sel = ft.grid_select(np.array([k.pt for k in kp_all]), np.array([k.response for k in kp_all]), (h, w), 2000)
    f, ax = plt.subplots(2, 1, figsize=(9, 5.2))
    for a_, kps, title in ((ax[0], [k.pt for k in kp_plain], "ORB, 2000 strongest"),
                           (ax[1], [kp_all[s].pt for s in sel], "ORB, 2000 chosen cell by cell (40 px cells)")):
        a_.imshow(img_g, cmap="gray"); a_.set_axis_off()
        pp = np.array(kps)
        a_.scatter(pp[:, 0], pp[:, 1], s=2, color=C[3], marker="o")
        a_.set_title(title, loc="left")
    R.fig(f, "grid")

    # 3. trust: ground-truth error per pair against gap
    f, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for a_, ds, gaps in ((ax[0], "kitti", [0] + GAPS["kitti"]), (ax[1], "euroc", GAPS["euroc"])):
        for k_, g in enumerate(gaps):
            v = np.array([r["p90"] for r in cell(ds, g, False)])
            tr = np.array([r["trusted"] for r in cell(ds, g, False)])
            xj = k_ + rng.uniform(-0.15, 0.15, len(v))
            a_.scatter(xj[tr], v[tr], s=14, color=C[0], marker="o", label="trusted" if k_ == 0 else None)
            a_.scatter(xj[~tr], np.minimum(v[~tr], 50), s=16, color=C[1], marker="x", label="not trusted" if k_ == 0 else None)
        a_.axhline(TAU0 / 2, color=REF, ls="--", lw=1)
        a_.set_xticks(range(len(gaps)), ["stereo" if g == 0 else str(g) for g in gaps])
        a_.set_yscale("log"); a_.set_xlabel("frame gap"); a_.set_axisbelow(True)
        a_.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
        a_.set_title("KITTI 00" if ds == "kitti" else "EuRoC V2_01", loc="left")
    ax[0].set_ylabel("ground-truth epipolar error,\n90th percentile (px)")
    ax[0].legend(loc="upper left")
    R.fig(f, "trust")

    # 4. inlier rate and count against gap
    styles = {"ORB": dict(color=C[0], marker="o", ls="-"), "SIFT": dict(color=C[1], marker="s", ls="--"),
              "KLT": dict(color=C[2], marker="^", ls=":")}
    f, ax = plt.subplots(2, 2, figsize=(10, 6.0), sharex="col")
    for col, ds in enumerate(("kitti", "euroc")):
        rr = [r_ for r_ in rows if r_["ds"] == ds and r_["g"] > 0]
        xs = [r_["g"] for r_ in rr]
        for meth in METHODS:
            ax[0, col].plot(xs, [100 * r_[meth][0] for r_ in rr], label=meth, **styles[meth])
            ax[1, col].plot(xs, [r_[meth][2] for r_ in rr], label=meth, **styles[meth])
            if ds == "kitti":
                st = [r_ for r_ in rows if r_["ds"] == ds and r_["g"] == 0][0]
                ax[0, col].plot([0.7], [100 * st[meth][0]], color=styles[meth]["color"], marker=styles[meth]["marker"], ls="none", mfc="none")
                ax[1, col].plot([0.7], [st[meth][2]], color=styles[meth]["color"], marker=styles[meth]["marker"], ls="none", mfc="none")
        ax[1, col].set_xscale("log", base=2); ax[1, col].set_xlabel("frame gap (open markers at left: stereo pair)" if ds == "kitti" else "frame gap")
        ax[0, col].set_title("KITTI 00 (10 Hz)" if ds == "kitti" else "EuRoC V2_01 (20 Hz)", loc="left")
        for k_, g in enumerate(xs):
            ax[0, col].annotate(f"{rr[k_]['t']}/{rr[k_]['n']}", (g, 0), xycoords=("data", "axes fraction"),
                                xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7, color="#666666")
    ax[0, 0].set_ylabel("inlier rate of accepted\nmatches (%)"); ax[1, 0].set_ylabel("correct matches per pair")
    ax[0, 1].legend(loc="lower left")
    R.fig(f, "gap")

    # 5. degradations
    xlab = {"blur": "Gaussian blur σ (px)", "noise": "noise σ (grey levels)", "gain": "brightness gain",
            "resolution": "resolution reduced by"}
    for what, idx_, ylab, name in (("rate", 1, "inlier rate (%)", "degrade"), ("rep", 3, "repeatability (%)", "repeat")):
        f, ax = plt.subplots(2, 4, figsize=(11, 5.4), sharey="row")
        for row_, ds in enumerate(("kitti", "euroc")):
            for col, kind in enumerate(DEGRADE):
                for meth in METHODS:
                    xs, *vals = deg[(ds, kind, meth)]
                    ax[row_, col].plot(xs, 100 * np.array(vals[idx_ - 1]), label=meth, **styles[meth])
                if kind == "gain":
                    ax[row_, col].set_xscale("log", base=2)
                ax[1, col].set_xlabel(xlab[kind])
            ax[row_, 0].set_ylabel(("KITTI stereo\n" if ds == "kitti" else "EuRoC gap 1\n") + ylab)
        ax[0, 2].legend(loc="lower left")                               # the gain panel is empty there
        R.fig(f, name)
    f, ax = plt.subplots(2, 4, figsize=(11, 5.4), sharey="row")
    for row_, ds in enumerate(("kitti", "euroc")):
        for col, kind in enumerate(DEGRADE):
            for meth in METHODS:
                xs, rate, cnt, rep = deg[(ds, kind, meth)]
                ax[row_, col].plot(xs, cnt, label=meth, **styles[meth])
            if kind == "gain":
                ax[row_, col].set_xscale("log", base=2)
            ax[1, col].set_xlabel(xlab[kind])
        ax[row_, 0].set_ylabel(("KITTI stereo\n" if ds == "kitti" else "EuRoC gap 1\n") + "correct matches")
    ax[0, 0].legend(loc="upper right")
    R.fig(f, "degrade-count")

    # 6. ratio test, static version of the interactive figure
    f, ax = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for s_ in pr_series:
        if s_["cross"]:
            continue
        lab = f"{s_['method']}, {'KITTI' if s_['dataset'] == 'kitti' else 'EuRoC'}"
        st = dict(color=C[0] if s_["method"] == "ORB" else C[1], ls="-" if s_["dataset"] == "kitti" else "--")
        P = np.array([np.nan if v is None else v for v in s_["P"]])
        ax[0].plot(100 * np.array(s_["R"]), 100 * P, label=lab, **st)
        k8 = int(np.argmin(np.abs(thr - 0.8)))
        ax[0].plot(100 * s_["R"][k8], 100 * P[k8], "o", color=st["color"], ms=5)
    ax[0].set_xlabel("recall (%)"); ax[0].set_ylabel("precision (%)"); ax[0].legend(loc="lower left", fontsize=8)
    ax[0].set_title("dots: ratio 0.8", loc="left")
    for a_, meth in ((ax[1], "ORB"), (ax[2], "SIFT")):
        s_ = [s for s in pr_series if s["method"] == meth and s["dataset"] == "euroc" and not s["cross"]][0]
        bins = np.linspace(0, 1, 41)
        a_.stairs(s_["hist_in"], bins, color=C[2], lw=1.6, label="correct (label)")
        a_.stairs(s_["hist_out"], bins, color=C[1], lw=1.6, ls="--", label="wrong (label)")
        a_.axvline(0.8, color=REF, lw=1, ls=":")
        a_.set_xlabel("ratio of nearest to second distance"); a_.set_title(f"{meth}, EuRoC", loc="left")
    ax[1].set_ylabel("candidate matches"); ax[1].legend(loc="upper left", fontsize=8)
    R.fig(f, "ratio")

    # 7. repeated texture
    best = None
    for ds in ("kitti", "euroc"):
        for r in [r for g in (1, 2) for r in cell(ds, g)]:
            m = r["m"]["ORB"]
            q1 = tw[(ds, "ORB")]["q"][0]
            sel_ = m["acc"] & (m["e"] > 3 * m["tau"]) & (m["twin"] <= q1)
            if best is None or sel_.sum() > best[0]:
                best = (sel_.sum(), ds, r, sel_)
    _, ds_b, r_b, sel_b = best
    imgs_b = pair(ds_b, r_b["i"], r_b["gap"])[0]
    mb = r_b["m"]["ORB"]
    f = plt.figure(figsize=(9, 7.4))
    gs = f.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.24, wspace=0.24)
    a0 = f.add_subplot(gs[0, :])
    a0.imshow(imgs_b[0], cmap="gray", alpha=0.75); a0.set_axis_off()       # image 1, every match drawn as its motion
    good = np.flatnonzero(mb["acc"] & mb["inl"])[::4]
    for k_, col, mk, lab in ((good, C[2], "o", "correct"), (np.flatnonzero(sel_b)[::6], C[1], "s", "wrong")):
        a0.plot(*np.stack([mb["u1"][k_], mb["u2"][k_]], 1).transpose(2, 1, 0), color=col, lw=1.7)
        a0.plot(*mb["u1"][k_].T, mk, color=col, ms=4)
        a0.plot([], [], color=col, lw=2, marker=mk, ms=5, label=lab)
    lo, hi = np.percentile(mb["u1"][sel_b], [1, 99], axis=0)
    a0.set_xlim(lo[0] - 50, hi[0] + 60); a0.set_ylim(min(hi[1] + 20, imgs_b[0].shape[0]), lo[1] - 35)
    a0.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    a0.set_title(f"{'KITTI 00' if ds_b == 'kitti' else 'EuRoC V2_01'} frame {r_b['i']}: marker, where the point is; "
                 f"line, to where it was found in frame {r_b['i'] + r_b['gap']}", loc="left")
    for k_, ds in enumerate(("kitti", "euroc")):
        a_ = f.add_subplot(gs[1, k_])
        for j_, meth in enumerate(("ORB", "SIFT")):
            rates = tw[(ds, meth)]["rates"]
            a_.bar(np.arange(4) + (j_ - 0.5) * 0.38, 100 * np.array(rates), 0.36, color=C[j_], label=meth,
                   hatch=None if j_ == 0 else "//", edgecolor="white")
        a_.set_xticks(range(4), ["nearest\ntwin", "2nd", "3rd", "farthest\ntwin"])
        a_.set_ylabel("wrong among accepted (%)"); a_.set_title("KITTI gaps 1, 2" if ds == "kitti" else "EuRoC gaps 1, 2", loc="left")
        a_.grid(axis="x", visible=False); a_.set_axisbelow(True)
    a_.legend(loc="upper right")
    R.fig(f, "repeated")
    R["rep_example"] = f"{'KITTI 00' if ds_b == 'kitti' else 'EuRoC V2_01'} frames {r_b['i']} and {r_b['i'] + r_b['gap']}"
    R["rep_example_n"] = int(sel_b.sum())

    # 8. KLT precision
    f, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for k_, (name, v) in enumerate(k3.items()):
        ax[0].scatter(v["pred"], v["meas"], s=6, color=C[k_], marker="o" if k_ == 0 else "^", label=name)
        ax[1].scatter(v["harris"], v["meas"], s=6, color=C[k_], marker="o" if k_ == 0 else "^", label=name)
    lo_, hi_ = allm.min() * 0.8, allm.max() * 1.2
    ax[0].plot([lo_, hi_], [lo_, hi_], color=REF, lw=1, ls="--")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("predicted, √2 σn / √λmin (px)"); ax[0].set_ylabel("measured spread of the track (px)")
    ax[0].legend(loc="upper left", fontsize=8, markerscale=2)
    for a_ in ax:
        a_.set_axisbelow(True)
    ax[1].set_xscale("symlog", linthresh=1e4); ax[1].set_yscale("log")
    ax[1].axvline(0, color=REF, lw=0.8, ls=":")                        # left of it: corners Harris scores as edges
    lo_h, hi_h = np.floor(np.log10(max(allh.max(), 1e5))), np.ceil(np.log10(max(-allh.min(), 1e4)))
    ax[1].set_xticks([-10 ** k for k in range(int(hi_h), 3, -2)][:2] * bool(allh.min() < 0) + [0] +
                     [10 ** k for k in range(5, int(lo_h) + 1, 2)])
    ax[1].set_xlabel("Harris response at the corner"); ax[1].set_title("the same tracks against Harris", loc="left")
    R.fig(f, "klt-precision")
    tick("figures")
    R.add_diagnostic("exposure")                  # images of unequal brightness (exposure.py, not a check here)
    R.write()
