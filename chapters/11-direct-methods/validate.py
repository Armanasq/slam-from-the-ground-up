"""Chapter 11 lab: Lucas-Kanade on 2D affine warps (forwards additive against inverse compositional), the basin of
convergence with and without a pyramid, sparse direct alignment on SE(3) with stereo depth and an affine brightness
model, on KITTI 00 and EuRoC V2_02_medium; a frame-to-frame direct odometry against chapter 10's feature-based
odometry and ground truth. (A semi-direct odometry was written and cut, see ledger.md.)

Pre-registration, written 2026-12-17 before the first smoke run of this script. Seen before it was written (prototype,
declared): on KITTI 00 frame pair 1000/1001 the IC and FC alignments differ from ground truth by 8.0 and 8.3 mm and
0.054 deg, OpenCV's RgbdOdometry by 12 mm and 0.053 deg; aligning the left image of frame 1000 to its right image gave
a translation of (-0.540, 0.001, -0.005) m against (-0.537, 0, 0) and a rotation of 0.021 deg; IC took 2.6 ms and FC
9.7 ms per iteration; EuRoC V2_01 to V2_03 hold consecutive frames whose mean grey level changes by more than 15 %
(8, 54 and 123 pairs). Nothing else of the chapter's data had been run through slamfoundry.direct.

Answerability, before the comparisons:
- KITTI 00 ground truth has a per-step error of about 1.3 cm and 17 mdeg (chapter 25, three-cornered hat) and
  defects at frames 0 to 13 and 346 to 360 (chapters 24, 25) and between revisits (chapters 25, 28). The stretch used
  here, frames 1000 to 1299 (chapter 10's exercise stretch, held out from its tuning; smoke: 1000 to 1099), has no
  known defect and no revisit. Chapter 10's one-frame errors are about 3.2 cm and 0.07 deg, so the ground-truth floor
  is a third of the error in translation and a quarter in rotation: a difference between two odometries in median
  one-frame error is resolvable only above the minimum detectable effect, MDE = 2.8 x the bootstrap standard error of
  the median of the paired per-frame differences, computed from the data and reported beside each comparison. Over
  300 frames (about 3 independent 100 m segments) segment errors cannot separate methods closer than a few tenths of
  a percent; they are reported, not tested.
- The gap and degradation sweeps score success as a relative pose within 0.10 m and 0.3 deg of ground truth: 8 times
  the per-step floor in translation and 18 times in rotation at gap 1 (the floor grows at most linearly with the gap,
  to 0.13 m only beyond gap 10, which is not used); 20 pairs per setting resolve success rates to about 0.1.
- EuRoC V2_02's ground truth (Vicon-based, millimetres) is far below the 2 cm and 0.5 deg used to score
  consecutive-frame alignment (motion of 1 to 10 cm per frame at 20 Hz). The exposure pairs are selected by a rule on
  the raw images, |log(mean_j / mean_i)| > log 1.15; control pairs have |log ratio| < 0.02, as many, evenly spaced.

Smoke (--smoke): the KITTI odometry stretch is frames 1000 to 1099; every pair-based statistic (templates, trials,
pairs) is the same as the full run. It passes when every check below passes on it.

Checks (thresholds fixed here; independent answer in brackets):
  L1 FA and IC recover a known affine warp p* (rotation about 1 deg, scales of 2 %, shear, translation (2.3, -1.6) px)
     applied by OpenCV's cubic warpAffine to 20 templates of 96 x 96 px (10 KITTI, 10 EuRoC): median corner RMS
     error below 0.05 px and largest below 0.2 px [p*]
  L2 OpenCV's findTransformECC (affine) on the same 20 templates: median corner RMS error below 0.05 px [p*], and
     the median distance between its warp and IC's below 0.05 px [a second implementation]
  L3 first-order equivalence (Baker and Matthews 3.2.5): one FA and one IC step from p* moved by eps px, the
     difference of the two steps over the FA step has a median below 0.1 for eps <= 1 px, and is larger at 4 px than
     at 0.25 px [the derivation: the steps agree to first order]
  L4 IC costs less per iteration than FA, by at least a factor 1.5 [Baker and Matthews Table 5: 9.2 ms against 127]
  L5 without a pyramid, FA and IC converge (corner error below 0.1 px) equally often: the success rates differ by at
     most 0.1 at every initial offset [Baker and Matthews 3.4.3]
  B1 the offset at which IC's success rate falls to 50 % grows at least 4 times with a 4-level pyramid (levels 0 to 3)
     [a basin measured in pixels of level 3 is 8 times wider at level 0]
  S2 KITTI left image aligned to its right image with SGBM depth (10 frames): median translation within 1 cm of
     (-b, 0, 0) and rotation below 0.03 deg [the calibration; 0.03 deg is twice the 0.18 px row residual chapter 10
     measured, which tilts the pair by 0.014 deg]
  S3 OpenCV's RgbdOdometry (dense photometric, same SGBM depths) on 20 KITTI gap-1 pairs: median difference from IC
     below 1 cm and 0.03 deg [a second implementation]
  S4 IC against FC on the same 20 pairs: median difference below 4 mm and 0.006 deg, a third of the ground-truth
     per-step floor [the derivation of eq-direct-jac-ic]
  S5 a known gain 0.6 and bias +15 applied to the second image of the 20 pairs: with the brightness model, median
     |a - (a0 + log 0.6)| < 0.01, |b - (0.6 b0 + 15)| < 1.5 grey levels, with (a0, b0) estimated on the unmodified
     pair, and the pose within 2 mm and 0.005 deg of the unmodified pair's [the applied gain and bias]
  S6 without the brightness model on the same modified pairs, the median pose change is more than 10 times that of S5
     [the failure the model is for]
  K1 KITTI stretch, frame-to-frame direct odometry (IC, brightness model): median one-frame RPE below 0.05 m and
     0.1 deg [ground truth; chapter 10's V5 bound]
  H1 prediction (SLAM Handbook pdf p. 227; DSO): the direct odometry's median one-frame rotation error is not larger
     than that of chapter 10's frame-to-frame feature odometry by more than the MDE [ground truth]
  G1 prediction (Gao pdf p. 211; SVO 2017 pdf p. 2): over frame gaps 1 to 10 without a motion prior, the pyramid's
     success rate is at least the single level's at every gap, and at the largest gap the direct success rate is
     below the feature-based one [ground truth]
  X1 prediction (SVO 2014 pdf p. 1; DSO pdf p. 4): with the tracked image blurred (Gaussian, sigma 5 px), the direct
     success rate is at least the feature-based one [ground truth]
  X2 prediction (Gao pdf p. 211): with the tracked image's contrast cut to 0.12 and 2 grey levels of noise added,
     the direct success rate is at least the feature-based one [ground truth]
  E1 prediction (DSO pdf p. 13): on the EuRoC exposure pairs the direct success rate with the brightness model exceeds
     the one without by at least 0.2; on the control pairs the two differ by at most 0.1 [ground truth]
  E2 prediction (DSO pdf p. 2): the feature-based success rate on the exposure pairs is at least 0.8 [ground truth]
  W1 no Python warning in any run
  Added after smoke run 2 (post hoc, ledger.md), to record the tests that found the causes of L3 and X2:
  L3b (post hoc) L3's measurement on the same templates after a Gaussian blur of 2 px, which removes the fine texture
     that cubic resampling does not reproduce: same criterion as L3
  X2b (post hoc) X2 with the pyramid starting at level 2 instead of 4: same criterion as X2
  Added after smoke run 3 (post hoc, ledger.md):
  L2b (post hoc) L2 with ECC's Gaussian prefilter switched off (gaussFiltSize 1): same criterion as L2
  Fix, 2026-12-20 (ledger.md): L2 now calls ECC with gaussFiltSize 1, as L2b does; its criterion is unchanged.
  Registered after the decision of 2026-12-20 (L3, X2, X2b retired; written before their first run):
  L3r replaces L3. Claim (Baker and Matthews 3.2.5): the FA and IC steps agree to first order, so their relative
     difference is rel(eps) = a + b eps, where b eps is the second-order term and a a floor from the second image not
     being the template exactly resampled (cubic warpAffine against Scharr gradients plus bilinear sampling; L3 met
     a = 0.14 on sharp templates). Statistic: the log-log slope s of the median rel between eps = 1 and 4 px; s = 1
     when a = 0 and s = 0 when b = 0, and s >= 0.5 holds exactly when 2 b >= a, the second-order term at 2 px (the
     middle of the range) at least the floor. Pass: s >= 0.5 and rel(4) > rel(0.25) on band-limited templates
     (Gaussian blur 2 px, L3b's design). Held-out data, never run through part A: 10 templates of KITTI 00 frame
     1250 and 10 of EuRoC V2_01_easy cam0 frame 1000. Controls on the same code, which must come out as stated or the
     check fails: known pass, 10 templates of an analytic image (sum of sinusoids, periods 23 to 61 px, which cubic
     resampling reproduces), s >= 0.5; known fail, the same held-out templates unblurred (the sharp texture that
     failed L3), s < 0.5
  X2r and X2br replace X2 and X2b. Paired design: on each pair both methods see the same degraded image; exact
     one-sided McNemar test on the discordant pairs (b: features right and direct wrong, c: the reverse; p =
     P(Binomial(b + c, 1/2) >= b)). Answerability first: with n pairs and discordant fraction psi, the smallest deficit
     of direct a one-sided 5 % test finds with 80 % power is delta solving n delta^2 = (1.645 sqrt(psi) + 0.842
     sqrt(psi - delta^2))^2. X2 and X2b each had one discordant pair in 20 (psi 0.05); at n = 200, psi 0.05 gives
     delta 0.04 and a pessimistic psi 0.15 gives 0.07, below the 0.1 the pre-registration claimed for its success
     rates. Held-out data: KITTI 00 start frames 1300 to 3290 in steps of 10 (200 pairs, outside part S's 1000 to
     1299), gap 1, contrast 0.12, 2 grey levels of noise with seed 100000 + frame (X2 used seed = frame); the full
     and smoke runs use the same pairs. Pass: p >= 0.05 and the delta computed from the measured psi at most 0.1.
     X2r uses the pyramid from level 4 (X2), X2br from level 2 (X2b). Known fail control on the same pairs: direct
     with one level (G1 measured 0 % at gap 1) against features must give p < 0.05; known pass control: the rule
     applied to the level-4 direct result against itself gives p = 1
Run: python chapters/11-direct-methods/validate.py [--smoke]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")          # one BLAS thread per worker process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import camera as cam, datasets, direct, features as ft, pose, vo
from slamfoundry import eval as ev

cv2.setNumThreads(1)
R = Results(__file__)
HERE = Path(__file__).resolve().parent
KD = datasets.kitti_dir("00")
CAL = datasets.kitti_calib("00")
K = CAL["P0"][:, :3]
F_PX, B_M = cam.stereo_from_P(CAL["P0"], CAL["P1"])
TG = datasets.kitti_poses("00")
I0, I1 = (1000, 1100) if SMOKE else (1000, 1300)
SEQ = "V2_02_medium"
P_TRUE = np.array([0.02, -0.015, 0.01, -0.02, 2.3, -1.6])
SIZE = 96
RADII = np.array([0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32.0])
EPS = np.array([0.25, 0.5, 1, 2, 4.0])
DIRS = np.radians(np.arange(0, 360, 45))
PAIRS = np.arange(1000, 1300, 15)                   # 20 KITTI start frames (gap-1 and sweep experiments)
OK_T, OK_R = 0.10, 0.3                              # success on KITTI: m, deg
OK_TE, OK_RE = 0.02, 0.5                            # success on EuRoC consecutive frames
t_start = time.time()
_rec = warnings.catch_warnings(record=True)
MAIN_WARN = _rec.__enter__()                         # warnings of the main process, for W1
warnings.simplefilter("always")


def kimg(i, c=0):
    return cv2.imread(str(KD / f"image_{c}" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)


def rel_err(T_gt, T_est):
    E = pose.inv_T(T_gt) @ T_est
    return float(np.linalg.norm(E[:3, 3])), float(np.degrees(pose.rotation_angle(E[:3, :3])))


def kitti_rel(i, j):
    """Ground-truth motion X_j = T X_i between KITTI camera frames i and j."""
    return pose.inv_T(TG[j]) @ TG[i]


# ---------------------------------------------------------------- Part A: 2D Lucas-Kanade on real templates


def template_centers(img, n=10, size=SIZE, margin=40, stride=16):
    """n template centres, greedily by the smaller eigenvalue of the template's structure tensor, at least one
    template apart and margin + size/2 from the border."""
    gx, gy = ft.scharr(img.astype(float))
    A, B, Cc = [cv2.boxFilter(x, -1, (size, size), normalize=False) for x in (gx * gx, gx * gy, gy * gy)]
    lam = ft.min_eig(A, B, Cc)
    h = size // 2 + margin
    cand = [(lam[y, x], x, y) for y in range(h, img.shape[0] - h, stride) for x in range(h, img.shape[1] - h, stride)]
    out = []
    for _, x, y in sorted(cand, reverse=True):
        if all(abs(x - a) >= size or abs(y - b) >= size for a, b in out):
            out.append((x, y))
        if len(out) == n:
            break
    return np.array(out, float)


def warped_image(img, c, p):
    """I with I(c + W(x - c; p)) = img(x), made by OpenCV's cubic warpAffine (an interpolation slamfoundry does not use)."""
    A = direct.affine_matrix(p)
    S = np.array([[1, 0, c[0]], [0, 1, c[1]], [0, 0, 1.0]])
    M = S @ np.linalg.inv(A) @ np.linalg.inv(S)                         # y -> c + W^-1(y - c)
    return cv2.warpAffine(img.astype(np.float32), M[:2].astype(np.float32), img.shape[::-1],
                          flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT).astype(float)


def ecc_warp(T, I, c, size, gauss=5):
    """OpenCV's ECC (affine) for the template, converted to the course's centred parameters."""
    o = np.round(c - size / 2).astype(int)
    tpl = T[o[1]:o[1] + size, o[0]:o[0] + size].astype(np.float32)
    M = np.array([[1, 0, o[0]], [0, 1, o[1]]], np.float32)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-8)
    _, M = cv2.findTransformECC(tpl, I.astype(np.float32), M, cv2.MOTION_AFFINE, crit, None, gauss)
    # ECC: I(M x_t) ~ tpl(x_t), x_t = x - o; the course: I(c + A (x - c)) ~ T(x)
    A = M[:, :2].astype(float)
    t = M[:, 2] - c + A @ (c - o)
    return np.array([A[0, 0] - 1, A[1, 0], A[0, 1], A[1, 1] - 1, t[0], t[1]])


def template_job(arg):
    """Every 2D measurement for one template: recovery (L1, L2), step equivalence (L3), basin (B1, L5)."""
    img, c = arg
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        T = img.astype(float)
        I = warped_image(img, c, P_TRUE)
        out = {}
        for m in ("fa", "ic"):
            p, _ = direct.align_affine(T, I, c, SIZE, np.zeros(6), m, levels=0)
            out[m] = direct.corner_rms(p, P_TRUE, SIZE)
            out[m + "_p"] = p
        # gaussFiltSize 1: ECC's default 5 x 5 prefilter blurs the 96 x 96 crop (its border included) differently
        # from the full image it is matched against (0.083 px at 5 x 5, 0.026 px off; ledger.md, smoke run 3)
        pe = ecc_warp(T, I, c, SIZE, gauss=1)
        out["ecc"], out["ecc_ic"] = direct.corner_rms(pe, P_TRUE, SIZE), direct.corner_rms(pe, out["ic_p"], SIZE)
        pe1 = ecc_warp(T, I, c, SIZE, gauss=1)                            # L2b (post hoc)
        out["ecc1"], out["ecc1_ic"] = direct.corner_rms(pe1, P_TRUE, SIZE), direct.corner_rms(pe1, out["ic_p"], SIZE)
        out["ecc5"] = direct.corner_rms(ecc_warp(T, I, c, SIZE, gauss=5), P_TRUE, SIZE)   # OpenCV default, for the text
        rel = np.zeros((len(EPS), len(DIRS)))
        for a, e in enumerate(EPS):
            for b_, th in enumerate(DIRS):
                p0 = P_TRUE + np.r_[0, 0, 0, 0, e * np.cos(th), e * np.sin(th)]
                pf, _ = direct.align_affine(T, I, c, SIZE, p0, "fa", 0, iters=1)
                pi, _ = direct.align_affine(T, I, c, SIZE, p0, "ic", 0, iters=1)
                rel[a, b_] = direct.corner_rms(pf, pi, SIZE) / direct.corner_rms(pf, p0, SIZE)
        out["rel"] = rel
        Tb = cv2.GaussianBlur(T, (0, 0), 2)                               # L3b (post hoc)
        Ib = warped_image(Tb, c, P_TRUE)
        relb = np.zeros((len(EPS), len(DIRS)))
        for a, e in enumerate(EPS):
            for b_, th in enumerate(DIRS):
                p0 = P_TRUE + np.r_[0, 0, 0, 0, e * np.cos(th), e * np.sin(th)]
                pf, _ = direct.align_affine(Tb, Ib, c, SIZE, p0, "fa", 0, iters=1)
                pi, _ = direct.align_affine(Tb, Ib, c, SIZE, p0, "ic", 0, iters=1)
                relb[a, b_] = direct.corner_rms(pf, pi, SIZE) / direct.corner_rms(pf, p0, SIZE)
        out["relb"] = relb
        succ = {k: np.zeros((len(RADII), len(DIRS)), bool) for k in ("ic0", "ic3", "fa0")}
        for a, r in enumerate(RADII):
            for b_, th in enumerate(DIRS):
                p0 = P_TRUE + np.r_[0, 0, 0, 0, r * np.cos(th), r * np.sin(th)]
                for k, (m, L) in {"ic0": ("ic", 0), "ic3": ("ic", 3), "fa0": ("fa", 0)}.items():
                    p, _ = direct.align_affine(T, I, c, SIZE, p0, m, L, iters=30)
                    succ[k][a, b_] = direct.corner_rms(p, P_TRUE, SIZE) < 0.1
        out["succ"] = succ
    out["warnings"] = [f"{x.category.__name__}: {x.message}" for x in w]
    return out


IMG_K = kimg(1000)
EU_FILES = sorted((datasets.euroc_dir(SEQ) / "cam0" / "data").glob("*.png"))
IMG_E = cv2.imread(str(EU_FILES[500]), cv2.IMREAD_GRAYSCALE)
CEN = [(IMG_K, c) for c in template_centers(IMG_K)] + [(IMG_E, c) for c in template_centers(IMG_E)]
print(f"part A: {len(CEN)} templates")
with mp.get_context("fork").Pool(min(20, mp.cpu_count())) as pool:
    TJ = pool.map(template_job, CEN)
WARN = sorted({x for t in TJ for x in t["warnings"]})

err = {m: np.array([t[m] for t in TJ]) for m in ("fa", "ic", "ecc", "ecc_ic", "ecc1", "ecc1_ic", "ecc5")}
R.check("L1 FA and IC recover a known affine warp",
        max(np.median(err["fa"]), np.median(err["ic"])) < 0.05 and max(err["fa"].max(), err["ic"].max()) < 0.2,
        f"median FA {np.median(err['fa']):.4f}, IC {np.median(err['ic']):.4f} px; largest "
        f"{err['fa'].max():.4f}, {err['ic'].max():.4f} px")
R.check("L2 OpenCV ECC on the same warps", np.median(err["ecc"]) < 0.05 and np.median(err["ecc_ic"]) < 0.05,
        f"ECC median {np.median(err['ecc']):.4f} px; ECC against IC {np.median(err['ecc_ic']):.4f} px")
R.check("L2b (post hoc) ECC without its prefilter", np.median(err["ecc1"]) < 0.05 and np.median(err["ecc1_ic"]) < 0.05,
        f"ECC median {np.median(err['ecc1']):.4f} px; ECC against IC {np.median(err['ecc1_ic']):.4f} px")
R["l2b_ecc_ic"] = f"{np.median(err['ecc1_ic']):.3f}"
for m in ("fa", "ic", "ecc", "ecc1", "ecc5"):
    R[f"l1_{m}_med"], R[f"l1_{m}_max"] = f"{np.median(err[m]):.3f}", f"{err[m].max():.3f}"
R["l2_ecc_ic"] = f"{np.median(err['ecc_ic']):.3f}"

REL = np.median(np.stack([t["rel"] for t in TJ]), axis=(0, 2))           # per eps
R.check("L3 FA and IC steps agree to first order", REL[EPS <= 1].max() < 0.1 and REL[-1] > REL[0],
        "relative step difference " + ", ".join(f"{e:g} px: {x:.3f}" for e, x in zip(EPS, REL)))
RELB = np.median(np.stack([t["relb"] for t in TJ]), axis=(0, 2))
R.check("L3b (post hoc) the same on templates blurred by 2 px", RELB[EPS <= 1].max() < 0.1 and RELB[-1] > RELB[0],
        "relative step difference " + ", ".join(f"{e:g} px: {x:.3f}" for e, x in zip(EPS, RELB)))
for e, x, y in zip(EPS, REL, RELB):
    R[f"l3_rel_{str(e).replace('.', 'p')}"], R[f"l3b_rel_{str(e).replace('.', 'p')}"] = f"{x:.3f}", f"{y:.3f}"
R["l3_slope"] = f"{np.polyfit(np.log(EPS), np.log(REL), 1)[0]:.2f}"


# L3r (registered after the decision of 2026-12-20): slope of the relative step difference in eps
def l3r_job(arg):
    img, c, blur = arg
    T = cv2.GaussianBlur(img.astype(float), (0, 0), 2) if blur else img.astype(float)
    I = warped_image(T, c, P_TRUE)
    rel = np.zeros((len(EPS), len(DIRS)))
    for a, e in enumerate(EPS):
        for b_, th in enumerate(DIRS):
            p0 = P_TRUE + np.r_[0, 0, 0, 0, e * np.cos(th), e * np.sin(th)]
            pf, _ = direct.align_affine(T, I, c, SIZE, p0, "fa", 0, iters=1)
            pi, _ = direct.align_affine(T, I, c, SIZE, p0, "ic", 0, iters=1)
            rel[a, b_] = direct.corner_rms(pf, pi, SIZE) / direct.corner_rms(pf, p0, SIZE)
    return rel


IMG_K3 = kimg(1250)
IMG_E3 = cv2.imread(str(sorted((datasets.euroc_dir("V2_01_easy") / "cam0" / "data").glob("*.png"))[1000]),
                    cv2.IMREAD_GRAYSCALE)
yy, xx = np.mgrid[:376, :1241].astype(float)
IMG_S = 128 + 40 * np.sin(2 * np.pi * xx / 37) * np.cos(2 * np.pi * yy / 29) + 30 * np.sin(2 * np.pi * (xx + yy) / 61) \
    + 20 * np.cos(2 * np.pi * (xx - 2 * yy) / 23)
HO = [(IMG_K3, c) for c in template_centers(IMG_K3)] + [(IMG_E3, c) for c in template_centers(IMG_E3)]
JOBS3 = [(im, c, True) for im, c in HO] + [(im, c, False) for im, c in HO] + \
    [(IMG_S, c, False) for c in template_centers(IMG_S)]
with mp.get_context("fork").Pool(min(20, mp.cpu_count())) as pool:
    RJ = pool.map(l3r_job, JOBS3)
n3 = len(HO)
L3R = {k: np.median(np.stack(v), axis=(0, 2)) for k, v in
       (("bl", RJ[:n3]), ("sharp", RJ[n3:2 * n3]), ("smooth", RJ[2 * n3:]))}
SLOPE = {k: float(np.log(v[EPS == 4][0] / v[EPS == 1][0]) / np.log(4)) for k, v in L3R.items()}
R.check("L3r (registered after the decision of 2026-12-20) FA and IC step difference grows with eps above its "
        "floor, held-out band-limited templates",
        SLOPE["bl"] >= 0.5 and L3R["bl"][-1] > L3R["bl"][0] and SLOPE["smooth"] >= 0.5 and SLOPE["sharp"] < 0.5,
        f"slope 1 to 4 px: band-limited {SLOPE['bl']:.2f}, known pass (analytic) {SLOPE['smooth']:.2f}, known fail "
        f"(sharp) {SLOPE['sharp']:.2f}; band-limited rel " + ", ".join(f"{e:g} px: {x:.3f}" for e, x in
                                                                       zip(EPS, L3R["bl"])))
for k in L3R:
    R[f"l3r_slope_{k}"] = f"{SLOPE[k]:.2f}"
    R[f"l3r_{k}_0p25"], R[f"l3r_{k}_4p0"] = f"{L3R[k][0]:.3f}", f"{L3R[k][-1]:.3f}"

SUCC = {k: np.stack([t["succ"][k] for t in TJ]).mean(axis=(0, 2)) for k in ("ic0", "ic3", "fa0")}


def r50(rate):
    """Offset at which the success rate first falls below 0.5, interpolated in log offset."""
    j = np.flatnonzero(rate < 0.5)
    if not len(j):
        return np.inf
    j = j[0]
    if j == 0:
        return RADII[0]
    x0, x1, y0, y1 = np.log(RADII[j - 1]), np.log(RADII[j]), rate[j - 1], rate[j]
    return float(np.exp(x0 + (0.5 - y0) / (y1 - y0) * (x1 - x0)))


R50 = {k: r50(v) for k, v in SUCC.items()}
R.check("L5 FA and IC converge equally often", np.abs(SUCC["fa0"] - SUCC["ic0"]).max() <= 0.1,
        f"largest difference {np.abs(SUCC['fa0'] - SUCC['ic0']).max():.3f}")
R.check("B1 a 4-level pyramid widens the basin at least 4 times", R50["ic3"] / R50["ic0"] >= 4,
        f"50 % offset {R50['ic0']:.2f} px without, {R50['ic3']:.2f} px with ({R50['ic3'] / R50['ic0']:.1f} times)")
R["b1_r50_flat"], R["b1_r50_pyr"], R["b1_r50_fa"] = f"{R50['ic0']:.1f}", f"{R50['ic3']:.1f}", f"{R50['fa0']:.1f}"
R["b1_ratio"] = f"{R50['ic3'] / R50['ic0']:.1f}"
R["l5_maxdiff"] = f"{np.abs(SUCC['fa0'] - SUCC['ic0']).max():.2f}"
R["n_templates"], R["n_trials"] = len(TJ), len(TJ) * len(DIRS)
for k in ("ic0", "ic3"):
    R[f"b1_{k}_at4"], R[f"b1_{k}_at16"] = f"{100 * SUCC[k][RADII == 4][0]:.0f}", f"{100 * SUCC[k][RADII == 16][0]:.0f}"

# L4: time per iteration, serial, best of 7 (smoke run 2 timed whole calls; the setup dominated, ledger.md)
tpi = {}
for m in ("fa", "ic"):
    best = []
    for img, c in CEN[:5]:
        I = warped_image(img, c, P_TRUE)
        ts = {}
        for n in (1, 11):                       # per iteration: the time of 10 more, without the per-level setup
            ts[n] = []
            for _ in range(7):
                t0 = time.perf_counter()
                direct.align_affine(img.astype(float), I, c, SIZE, np.zeros(6), m, 0, iters=n, eps=0)
                ts[n].append(time.perf_counter() - t0)
        best.append((min(ts[11]) - min(ts[1])) / 10)
    tpi[m] = 1000 * np.median(best)
R.check("L4 IC cheaper per iteration than FA", tpi["fa"] / tpi["ic"] >= 1.5,
        f"FA {tpi['fa']:.2f} ms, IC {tpi['ic']:.2f} ms per iteration ({tpi['fa'] / tpi['ic']:.1f} times)")
R["l4_fa_ms"], R["l4_ic_ms"], R["l4_ratio"] = f"{tpi['fa']:.2f}", f"{tpi['ic']:.2f}", f"{tpi['fa'] / tpi['ic']:.1f}"

# cost surfaces for the interactive figure, KITTI template 0, against the image warped by P_TRUE
c0 = CEN[0][1]
I_w0 = warped_image(IMG_K, c0, P_TRUE)
grid = np.arange(-32, 33, 2.0)
offs = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
SURF = {L: direct.ssd_surface(IMG_K.astype(float), I_w0, c0, SIZE, offs, L) for L in range(4)}
R.data("direct_cost", {"offsets": grid.tolist(), "truth": P_TRUE[4:].tolist(),
                       "levels": [{"level": L, "cost": np.round(np.sqrt(SURF[L]), 2).tolist()} for L in range(4)],
                       "basin": {"r": RADII.tolist(), "flat": SUCC["ic0"].round(3).tolist(),
                                 "pyr": SUCC["ic3"].round(3).tolist(), "fa": SUCC["fa0"].round(3).tolist()}})
print(f"part A done, {time.time() - t_start:.0f} s")

# ---------------------------------------------------------------- Part S: SE(3) on KITTI pairs


def kitti_depth(i):
    return direct.stereo_depth(kimg(i), kimg(i, 1), F_PX, B_M)


def feature_pose(Li, Ri, Lj, Kc, b, row_offset=0.0):
    """Chapter 10's feature machinery for one pair: ORB stereo points of frame i, ORB in frame j matched to them
    without a prior, PnP in RANSAC, robust Gauss-Newton. Returns T (X_j = T X_i) or None."""
    p, d, _ = vo.orb_features(Li)
    iL, z, _ = vo.stereo(p, d, Li, Ri, Kc[0, 0], b, max_depth=Kc[0, 0] * b, row_offset=row_offset)
    X = vo.backproject(p[iL], z, Kc)
    q, e, oq = vo.orb_features(Lj)
    a, c = vo.match(d[iL], e, None, max_dist=50, ratio=0.8)
    T, inl = vo.pnp_ransac(X[a], q[c], Kc)
    if T is None:
        return None
    T, _ = vo.refine_pose(T, X[a][inl], q[c][inl], Kc, 1.2 ** oq[c][inl])
    return T


def pair_job(i):
    """Every KITTI pair measurement for start frame i: S2 to S6, the gap sweep (G1), blur and contrast (X1, X2)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        L, Rr, D = kimg(i), kimg(i, 1), kitti_depth(i)
        u, z = direct.select_points(L, D)
        out = {"n_pts": len(u)}
        Ts, _, _ = direct.align_se3(L, Rr, u, z, K)                        # S2: left to right
        out["stereo"] = (np.linalg.norm(Ts[:3, 3] - [-B_M, 0, 0]), np.degrees(pose.rotation_angle(Ts[:3, :3])))
        L1 = kimg(i + 1)
        Tic, ab0, info = direct.align_se3(L, L1, u, z, K, method="ic")
        Tfc, _, info_fc = direct.align_se3(L, L1, u, z, K, method="fc")
        out["ic"], out["fc"], out["ab0"] = Tic, Tfc, ab0
        out["gt_ic"], out["gt_fc"] = rel_err(kitti_rel(i, i + 1), Tic), rel_err(kitti_rel(i, i + 1), Tfc)
        out["ms_ic"], out["ms_fc"] = 1000 * info["sec_per_iter"], 1000 * info_fc["sec_per_iter"]
        o = cv2.rgbd.RgbdOdometry_create(K.astype(np.float64), 0.5, 80.0, 1.0, [7, 7, 7, 10], [], 0.07)
        o.setMaxTranslation(3.0)
        o.setMaxRotation(30)
        D1 = kitti_depth(i + 1)
        d0, d1 = np.nan_to_num(D, nan=0).astype(np.float32), np.nan_to_num(D1, nan=0).astype(np.float32)
        okc, Rt = o.compute(L, d0, (d0 > 0).astype(np.uint8), L1, d1, (d1 > 0).astype(np.uint8))
        out["cv"] = Rt if okc else None
        # S5, S6: known gain and bias on the second image
        Lg = np.clip(np.round(0.6 * L1.astype(float) + 15), 0, 255).astype(np.uint8)
        out["g_on"] = direct.align_se3(L, Lg, u, z, K)[:2]
        out["g_off"] = direct.align_se3(L, Lg, u, z, K, brightness=False)[0]
        out["gain"] = {}
        for g in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5):
            Lg = np.clip(np.round(g * L1.astype(float)), 0, 255).astype(np.uint8)
            out["gain"][g] = (rel_err(Tic, direct.align_se3(L, Lg, u, z, K)[0]),
                              rel_err(Tic, direct.align_se3(L, Lg, u, z, K, brightness=False)[0]),
                              float((L1.astype(float) * g > 255).mean()))
        # G1: frame gaps, no motion prior
        out["gap"] = {}
        for g in (1, 2, 3, 4, 6, 8, 10):
            Lj, Tg = kimg(i + g), kitti_rel(i, i + g)
            Tf = feature_pose(L, Rr, Lj, K, B_M)
            out["gap"][g] = (rel_err(Tg, direct.align_se3(L, Lj, u, z, K, levels=4)[0]),
                             rel_err(Tg, direct.align_se3(L, Lj, u, z, K, levels=0)[0]),
                             rel_err(Tg, Tf) if Tf is not None else (np.inf, np.inf))
        # X1, X2: the tracked image degraded; depth and reference unchanged
        rng = np.random.default_rng(i)
        Tg = kitti_rel(i, i + 1)
        out["blur"], out["contrast"] = {}, {}
        for s in (0, 1, 2, 3, 5):
            Lb = cv2.GaussianBlur(L1, (0, 0), s) if s else L1
            Tf = feature_pose(L, Rr, Lb, K, B_M)
            out["blur"][s] = (rel_err(Tg, direct.align_se3(L, Lb, u, z, K)[0]),
                              rel_err(Tg, Tf) if Tf is not None else (np.inf, np.inf))
        for cst in (1.0, 0.5, 0.25, 0.12):
            m = L1.mean()
            Lc = np.clip(np.round(cst * (L1 - m) + m + rng.normal(0, 2, L1.shape)), 0, 255).astype(np.uint8)
            Tf = feature_pose(L, Rr, Lc, K, B_M)
            out["contrast"][cst] = (rel_err(Tg, direct.align_se3(L, Lc, u, z, K)[0]),
                                    rel_err(Tg, Tf) if Tf is not None else (np.inf, np.inf))
        out["contrast_l2"] = rel_err(Tg, direct.align_se3(L, Lc, u, z, K, levels=2)[0])   # X2b (post hoc)
    out["warnings"] = [f"{x.category.__name__}: {x.message}" for x in w]
    return out


print(f"part S: {len(PAIRS)} KITTI pairs")
with mp.get_context("fork").Pool(len(PAIRS)) as pool:
    PJ = pool.map(pair_job, PAIRS)
WARN += sorted({x for t in PJ for x in t["warnings"]})

st = np.array([p["stereo"] for p in PJ[:10]])
R.check("S2 left-to-right alignment recovers the baseline", np.median(st[:, 0]) < 0.01 and np.median(st[:, 1]) < 0.03,
        f"median {1000 * np.median(st[:, 0]):.1f} mm, {np.median(st[:, 1]):.4f} deg over 10 frames")
R["s2_mm"], R["s2_deg"] = f"{1000 * np.median(st[:, 0]):.1f}", f"{np.median(st[:, 1]):.3f}"
cvd = np.array([rel_err(p["cv"], p["ic"]) if p["cv"] is not None else (np.inf, np.inf) for p in PJ])
R.check("S3 OpenCV RgbdOdometry agrees with IC", np.median(cvd[:, 0]) < 0.01 and np.median(cvd[:, 1]) < 0.03,
        f"median {1000 * np.median(cvd[:, 0]):.1f} mm, {np.median(cvd[:, 1]):.4f} deg; OpenCV failed on "
        f"{sum(p['cv'] is None for p in PJ)} pairs")
R["s3_mm"], R["s3_deg"] = f"{1000 * np.median(cvd[:, 0]):.1f}", f"{np.median(cvd[:, 1]):.3f}"
gtc = np.array([rel_err(kitti_rel(i, i + 1), p["cv"]) for i, p in zip(PAIRS, PJ) if p["cv"] is not None])
R["s3_cv_gt_mm"], R["s3_cv_gt_deg"] = f"{1000 * np.median(gtc[:, 0]):.1f}", f"{np.median(gtc[:, 1]):.3f}"
icfc = np.array([rel_err(p["fc"], p["ic"]) for p in PJ])
R.check("S4 IC and FC agree", np.median(icfc[:, 0]) < 0.004 and np.median(icfc[:, 1]) < 0.006,
        f"median {1000 * np.median(icfc[:, 0]):.2f} mm, {np.median(icfc[:, 1]):.4f} deg")
R["s4_mm"], R["s4_deg"] = f"{1000 * np.median(icfc[:, 0]):.2f}", f"{np.median(icfc[:, 1]):.4f}"
gti, gtf = np.array([p["gt_ic"] for p in PJ]), np.array([p["gt_fc"] for p in PJ])
R["s4_ic_gt_mm"], R["s4_ic_gt_deg"] = f"{1000 * np.median(gti[:, 0]):.1f}", f"{np.median(gti[:, 1]):.3f}"
R["s4_fc_gt_mm"], R["s4_fc_gt_deg"] = f"{1000 * np.median(gtf[:, 0]):.1f}", f"{np.median(gtf[:, 1]):.3f}"
R["s4_ms_ic"], R["s4_ms_fc"] = f"{np.median([p['ms_ic'] for p in PJ]):.1f}", f"{np.median([p['ms_fc'] for p in PJ]):.1f}"
R["n_pts_med"] = int(np.median([p["n_pts"] for p in PJ]))

ea = np.array([abs(p["g_on"][1][0] - (p["ab0"][0] + np.log(0.6))) for p in PJ])
eb = np.array([abs(p["g_on"][1][1] - (0.6 * p["ab0"][1] + 15)) for p in PJ])
gon = np.array([rel_err(p["ic"], p["g_on"][0]) for p in PJ])
goff = np.array([rel_err(p["ic"], p["g_off"]) for p in PJ])
R.check("S5 the brightness model recovers a known gain and bias",
        np.median(ea) < 0.01 and np.median(eb) < 1.5 and np.median(gon[:, 0]) < 0.002 and np.median(gon[:, 1]) < 0.005,
        f"|a| {np.median(ea):.4f}, |b| {np.median(eb):.2f}; pose change {1000 * np.median(gon[:, 0]):.2f} mm, "
        f"{np.median(gon[:, 1]):.4f} deg")
R.check("S6 without the model the pose moves 10 times more",
        np.median(goff[:, 0]) > 10 * np.median(gon[:, 0]) and np.median(goff[:, 1]) > 10 * np.median(gon[:, 1]),
        f"{1000 * np.median(goff[:, 0]):.1f} mm, {np.median(goff[:, 1]):.3f} deg")
R["s5_a"], R["s5_b"] = f"{np.median(ea):.4f}", f"{np.median(eb):.2f}"
R["s5_mm"], R["s5_deg"] = f"{1000 * np.median(gon[:, 0]):.2f}", f"{np.median(gon[:, 1]):.4f}"
R["s6_mm"], R["s6_deg"] = f"{1000 * np.median(goff[:, 0]):.1f}", f"{np.median(goff[:, 1]):.3f}"
R["a0_med"], R["b0_med"] = f"{np.median([p['ab0'][0] for p in PJ]):+.3f}", f"{np.median([p['ab0'][1] for p in PJ]):+.1f}"
GAINS = list(PJ[0]["gain"])


def rate(rows, t=OK_T, r=OK_R):
    rows = np.asarray(rows, float)
    return float(((rows[:, 0] < t) & (rows[:, 1] < r)).mean())


GAPS = list(PJ[0]["gap"])
gap_rate = {k: [rate([p["gap"][g][j] for p in PJ]) for g in GAPS] for j, k in enumerate(("pyr", "flat", "feat"))}
R.check("G1 (prediction) the pyramid helps; at the largest gap features win",
        all(a >= b for a, b in zip(gap_rate["pyr"], gap_rate["flat"])) and gap_rate["pyr"][-1] < gap_rate["feat"][-1],
        "success by gap " + "; ".join(f"{g}: {a:.2f}/{b:.2f}/{c:.2f}" for g, a, b, c in
                                       zip(GAPS, gap_rate["pyr"], gap_rate["flat"], gap_rate["feat"]))
        + " (pyramid/one level/features)")
for g in GAPS:                                     # medians of the errors behind the success rates (reported)
    for j, k in enumerate(("pyr", "flat", "feat")):
        e = np.array([p["gap"][g][j] for p in PJ])
        R[f"g_{g}_{k}_cm"], R[f"g_{g}_{k}_deg"] = f"{100 * np.median(e[:, 0]):.1f}", f"{np.median(e[:, 1]):.2f}"
for g, a, b, c in zip(GAPS, gap_rate["pyr"], gap_rate["flat"], gap_rate["feat"]):
    R[f"g_{g}_pyr"], R[f"g_{g}_flat"], R[f"g_{g}_feat"] = f"{100 * a:.0f}", f"{100 * b:.0f}", f"{100 * c:.0f}"
BLUR, CONTR = list(PJ[0]["blur"]), list(PJ[0]["contrast"])
blur_rate = {k: [rate([p["blur"][s][j] for p in PJ]) for s in BLUR] for j, k in enumerate(("dir", "feat"))}
con_rate = {k: [rate([p["contrast"][s][j] for p in PJ]) for s in CONTR] for j, k in enumerate(("dir", "feat"))}
R.check("X1 (prediction) blurred image: direct at least as often right", blur_rate["dir"][-1] >= blur_rate["feat"][-1],
        "success by sigma " + "; ".join(f"{s}: {a:.2f}/{b:.2f}" for s, a, b in zip(BLUR, *blur_rate.values()))
        + " (direct/features)")
R.check("X2 (prediction) low contrast: direct at least as often right", con_rate["dir"][-1] >= con_rate["feat"][-1],
        "success by contrast " + "; ".join(f"{s}: {a:.2f}/{b:.2f}" for s, a, b in zip(CONTR, *con_rate.values()))
        + " (direct/features)")
x2b = rate([p["contrast_l2"] for p in PJ])
R.check("X2b (post hoc) low contrast, pyramid from level 2", x2b >= con_rate["feat"][-1],
        f"direct {x2b:.2f}, features {con_rate['feat'][-1]:.2f}")
R["x_con0p12_dir_l2"] = f"{100 * x2b:.0f}"
for s, a, b in zip(BLUR, *blur_rate.values()):
    R[f"x_blur{s}_dir"], R[f"x_blur{s}_feat"] = f"{100 * a:.0f}", f"{100 * b:.0f}"
for s, a, b in zip(CONTR, *con_rate.values()):
    key = str(s).replace(".", "p")
    R[f"x_con{key}_dir"], R[f"x_con{key}_feat"] = f"{100 * a:.0f}", f"{100 * b:.0f}"


# X2r, X2br (registered after the decision of 2026-12-20): paired McNemar on 200 held-out pairs
def mcnemar_mde(n, psi, z_a=1.645, z_b=0.842):
    """Smallest deficit a one-sided 5 % McNemar test finds with 80 % power: n d^2 = (z_a sqrt(psi) + z_b sqrt(psi -
    d^2))^2, solved by bisection."""
    lo, hi = 0.0, np.sqrt(psi)
    for _ in range(60):
        d = (lo + hi) / 2
        lo, hi = (lo, d) if n * d * d >= (z_a * np.sqrt(psi) + z_b * np.sqrt(psi - d * d)) ** 2 else (d, hi)
    return hi


def mcnemar(ok_a, ok_b):
    """One-sided exact McNemar p for 'b better than a': b = b right and a wrong, c = the reverse."""
    from scipy.stats import binom
    b, c = int(np.sum(ok_b & ~ok_a)), int(np.sum(ok_a & ~ok_b))
    return (float(binom.sf(b - 1, b + c, 0.5)) if b + c else 1.0), b, c


X2R_FRAMES = np.arange(1300, 3300, 10)
R["x2r_mde_plan_005"], R["x2r_mde_plan_015"] = (f"{mcnemar_mde(len(X2R_FRAMES), 0.05):.3f}",
                                                f"{mcnemar_mde(len(X2R_FRAMES), 0.15):.3f}")


def x2r_job(i):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        L, Rr, L1, Tg = kimg(i), kimg(i, 1), kimg(i + 1), kitti_rel(i, i + 1)
        u, z = direct.select_points(L, kitti_depth(i))
        rng = np.random.default_rng(100000 + i)
        m = L1.mean()
        Lc = np.clip(np.round(0.12 * (L1 - m) + m + rng.normal(0, 2, L1.shape)), 0, 255).astype(np.uint8)
        Tf = feature_pose(L, Rr, Lc, K, B_M)
        out = {"feat": rel_err(Tg, Tf) if Tf is not None else (np.inf, np.inf)}
        for lv in (4, 2, 0):
            out[lv] = rel_err(Tg, direct.align_se3(L, Lc, u, z, K, levels=lv)[0])
    out["warnings"] = [f"{x.category.__name__}: {x.message}" for x in w]
    return out


with mp.get_context("fork").Pool(20) as pool:
    XJ = pool.map(x2r_job, X2R_FRAMES)
WARN += sorted({x for t in XJ for x in t["warnings"]})
ok = {k: np.array([(t[k][0] < OK_T) and (t[k][1] < OK_R) for t in XJ]) for k in ("feat", 4, 2, 0)}
p_ctl, _, _ = mcnemar(ok[0], ok["feat"])
p_self, _, _ = mcnemar(ok[4], ok[4])
for name, lv, tag in (("X2r", 4, "X2"), ("X2br", 2, "X2b")):
    p_x, b_x, c_x = mcnemar(ok[lv], ok["feat"])
    psi = (b_x + c_x) / len(XJ)
    mde_x = mcnemar_mde(len(XJ), max(psi, 1 / len(XJ)))
    R.check(f"{name} (registered after the decision of 2026-12-20) low contrast, pyramid from level {lv}: "
            "direct not worse than features, paired McNemar on 200 held-out pairs",
            p_x >= 0.05 and mde_x <= 0.1 and p_ctl < 0.05 and p_self == 1.0,
            f"direct {ok[lv].mean():.3f}, features {ok['feat'].mean():.3f}; discordant {b_x} (features only) and {c_x} "
            f"(direct only), p = {p_x:.3f}, MDE {mde_x:.3f}; controls: one level {ok[0].mean():.3f} p = {p_ctl:.2g}, "
            f"self p = {p_self:.0f}")
    k = name.lower()
    R[f"{k}_dir"], R[f"{k}_p"], R[f"{k}_b"], R[f"{k}_c"], R[f"{k}_mde"] = (
        f"{100 * ok[lv].mean():.1f}", f"{p_x:.2f}", b_x, c_x, f"{mde_x:.3f}")
R["x2r_feat"], R["x2r_flat"], R["x2r_p_ctl"], R["x2r_n"] = (f"{100 * ok['feat'].mean():.1f}",
                                                            f"{100 * ok[0].mean():.1f}", f"{p_ctl:.2g}", len(XJ))
R["x2r_load"] = ", ".join(f"{x:.1f}" for x in os.getloadavg())
print(f"part S done, {time.time() - t_start:.0f} s")

# ---------------------------------------------------------------- Part E: EuRoC V2_02 exposure changes


def euroc_job(k):
    """Consecutive EuRoC pair (k, k+1), rectified: direct with and without the brightness model, and features."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rect = lambda f, m: cv2.remap(cv2.imread(str(f), 0), *m, cv2.INTER_LINEAR)
        Li, Ri = rect(EU_FILES[k], MAPS[0]), rect(str(EU_FILES[k]).replace("cam0", "cam1"), MAPS[1])
        Lj = rect(EU_FILES[k + 1], MAPS[0])
        u, z = direct.select_points(Li, direct.stereo_depth(Li, Ri, KE[0, 0], BE, ROW), cell=12)
        Tg = pose.inv_T(TGE[k + 1]) @ TGE[k]
        Ton, ab, _ = direct.align_se3(Li, Lj, u, z, KE)
        Toff, _, _ = direct.align_se3(Li, Lj, u, z, KE, brightness=False)
        Tf = feature_pose(Li, Ri, Lj, KE, BE, ROW)
        out = {"on": rel_err(Tg, Ton), "off": rel_err(Tg, Toff), "feat": rel_err(Tg, Tf) if Tf is not None else
               (np.inf, np.inf), "a": ab[0], "move": (np.linalg.norm(Tg[:3, 3]), np.degrees(pose.rotation_angle(Tg[:3, :3])))}
    out["warnings"] = [f"{x.category.__name__}: {x.message}" for x in w]
    return out


MAPS, KE, BE, T_Br = vo.euroc_rectify(SEQ)
te, fe, T_RC0, oke = ft.euroc_camera_poses(SEQ)
assert [Path(f).name for f in fe] == [f.name for f in EU_FILES]
TGE = T_RC0 @ pose.inv_T(datasets.yaml_T(datasets.euroc_dir(SEQ) / "cam0" / "sensor.yaml")) @ T_Br
rect0 = [cv2.remap(cv2.imread(str(f), 0), *m, cv2.INTER_LINEAR) for f, m in
         ((EU_FILES[0], MAPS[0]), (str(EU_FILES[0]).replace("cam0", "cam1"), MAPS[1]))]
ROW = vo.stereo_row_offset(*rect0)
means = np.array([cv2.imread(str(f), 0).mean() for f in EU_FILES])
lr = np.log(means[1:] / means[:-1])
valid = oke[:-1] & oke[1:]
EXPO = np.flatnonzero(valid & (np.abs(lr) > np.log(1.15)))
ctrl_all = np.flatnonzero(valid & (np.abs(lr) < 0.02))
CTRL = ctrl_all[np.linspace(0, len(ctrl_all) - 1, len(EXPO)).astype(int)]
print(f"part E: {len(EXPO)} exposure pairs, {len(CTRL)} control pairs, row offset {ROW:+.2f} px")
with mp.get_context("fork").Pool(24) as pool:
    EJ = pool.map(euroc_job, np.r_[EXPO, CTRL])
WARN += sorted({x for t in EJ for x in t["warnings"]})
EX, CT = EJ[:len(EXPO)], EJ[len(EXPO):]
er = {g: {k: rate([e[k] for e in grp], OK_TE, OK_RE) for k in ("on", "off", "feat")} for g, grp in (("x", EX), ("c", CT))}
R.check("E1 (prediction) the brightness model rescues exposure pairs",
        er["x"]["on"] - er["x"]["off"] >= 0.2 and abs(er["c"]["on"] - er["c"]["off"]) <= 0.1,
        f"exposure pairs {er['x']['on']:.2f} with, {er['x']['off']:.2f} without; control {er['c']['on']:.2f}, "
        f"{er['c']['off']:.2f}")
R.check("E2 (prediction) features survive exposure pairs", er["x"]["feat"] >= 0.8, f"{er['x']['feat']:.2f}")
for g in ("x", "c"):
    for k in ("on", "off", "feat"):
        R[f"e_{g}_{k}"] = f"{100 * er[g][k]:.0f}"
R["e_n"], R["e_row"] = len(EXPO), f"{ROW:+.2f}"
R["e_ratio_range"] = f"{np.exp(np.abs(lr[EXPO])).min():.2f} to {np.exp(np.abs(lr[EXPO])).max():.2f}"
R["e_move_cm"] = f"{100 * np.median([e['move'][0] for e in EJ]):.1f}"
R["e_med_on_deg"] = f"{np.median([e['on'][1] for e in EX]):.3f}"
R["e_med_off_deg"] = f"{np.median([e['off'][1] for e in EX]):.3f}"
R["e_med_feat_deg"] = f"{np.median([e['feat'][1] for e in EX]):.3f}"
print(f"part E done, {time.time() - t_start:.0f} s")

# ---------------------------------------------------------------- Part K: odometry over the KITTI stretch


def kitti_frames(i0, i1):
    for i in range(i0, i1):
        yield kimg(i), kimg(i, 1)


VO_JOBS = {"dir": ("direct", {}), "dir_nob": ("direct", {"brightness": False}),
           "feat_f2f": ("feat", {"rule": "every", "n_local": 1}), "feat_main": ("feat", {})}


def vo_job(item):
    name, (kind, kw) = item
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        if kind == "direct":
            T, s = direct.direct_vo(kitti_frames(I0, I1), K, B_M, **kw)
        else:
            T, s = vo.stereo_vo(kitti_frames(I0, I1), K, B_M, **kw)
    return name, {"T": T, "st": s, "sec": time.time() - t0, "warnings": [f"{x.category.__name__}: {x.message}" for x in w]}


print(f"part K: frames {I0} to {I1 - 1}")
with mp.get_context("fork").Pool(len(VO_JOBS)) as pool:
    VJ = dict(pool.map(vo_job, VO_JOBS.items()))
WARN += sorted({x for t in VJ.values() for x in t["warnings"]})
TS = TG[I0:I1]
TS = pose.inv_T(TS[0]) @ TS
rpe = {k: ev.rpe(TS, v["T"], 1) for k, v in VJ.items()}
for k, v in VJ.items():
    et, er_ = rpe[k]
    seg = ev.kitti_segment_errors(TS, v["T"], lengths=(100, 200))
    R[f"k_{k}_rpe_mm"], R[f"k_{k}_rpe_deg"] = f"{1000 * np.median(et):.1f}", f"{np.degrees(np.median(er_)):.3f}"
    R[f"k_{k}_terr"] = f"{100 * seg[:, 2].mean():.2f}" if len(seg) else "n/a"
    R[f"k_{k}_rerr"] = f"{np.degrees(seg[:, 3].mean()) * 100:.2f}" if len(seg) else "n/a"
    R[f"k_{k}_ms"] = f"{1000 * v['sec'] / (I1 - I0):.0f}"
et, er_ = rpe["dir"]
R.check("K1 direct odometry one-frame RPE", np.median(et) < 0.05 and np.degrees(np.median(er_)) < 0.1,
        f"{1000 * np.median(et):.1f} mm, {np.degrees(np.median(er_)):.3f} deg")
rng = np.random.default_rng(0)


def mde(x):
    """2.8 bootstrap standard errors of the median of x (paired differences), and the median itself."""
    b = [np.median(rng.choice(x, len(x))) for _ in range(2000)]
    return 2.8 * np.std(b), float(np.median(x))


dr = np.degrees(rpe["dir"][1] - rpe["feat_f2f"][1])
dt = rpe["dir"][0] - rpe["feat_f2f"][0]
mde_r, med_r = mde(dr)
mde_t, med_t = mde(dt)
R.check("H1 (prediction) direct rotation error not above features' by more than the MDE", med_r <= mde_r,
        f"median paired difference {med_r:+.4f} deg, MDE {mde_r:.4f} deg; translation {1000 * med_t:+.1f} mm, "
        f"MDE {1000 * mde_t:.1f} mm")
R["h1_dr"], R["h1_mde_r"], R["h1_dt_mm"], R["h1_mde_t_mm"] = (f"{med_r:+.4f}", f"{mde_r:.4f}", f"{1000 * med_t:+.1f}",
                                                             f"{1000 * mde_t:.1f}")
R["k_frames"], R["k_from"], R["k_to"] = I1 - I0, I0, I1 - 1
R["k_path_m"] = f"{ev.path_length(TS)[-1]:.0f}"
R["k_dir_a_range"] = f"{VJ['dir']['st']['a'].min():+.2f} to {VJ['dir']['st']['a'].max():+.2f}"

# ---------------------------------------------------------------- exercise.py's numbers
EX_T = [(IMG_K, c) for c in template_centers(IMG_K)[:5]]
for n, (img, c) in enumerate(EX_T):
    p, _ = direct.align_affine(img.astype(float), warped_image(img, c, P_TRUE), c, SIZE, np.zeros(6), "ic", levels=3,
                               iters=30)
    R[f"ex_w{n}"] = f"{direct.corner_rms(p, P_TRUE, SIZE):.4f}"
DP_EX = np.array([0.05, -0.03, 0.02, 0.04, 3.0, -2.0])                # one composition, checked exactly
R["ex_upd"] = f"{direct.corner_rms(direct.ic_update(P_TRUE, DP_EX), P_TRUE, SIZE):.4f}"
Lx, Dx = kimg(1000), kitti_depth(1000)
ux, zx = direct.select_points(Lx, Dx)
Lg = np.clip(np.round(0.6 * kimg(1001).astype(float) + 15), 0, 255).astype(np.uint8)
Tx, abx, _ = direct.align_se3(Lx, Lg, ux, zx, K)
R["ex_a"], R["ex_b"] = f"{abx[0]:.4f}", f"{abx[1]:.3f}"
R["ex_tx"], R["ex_ty"], R["ex_tz"] = (f"{1000 * x:.2f}" for x in Tx[:3, 3])
R["ex_rdeg"] = f"{np.degrees(pose.rotation_angle(Tx[:3, :3])):.4f}"

# ---------------------------------------------------------------- figures
FEAT = C[2]                                         # features; near-black stays reserved for ground truth
f, ax = plt.subplots(1, 2, figsize=(9, 3.7), gridspec_kw={"wspace": 0.3})
for k, ls, mk, col in (("ic0", "-", "o", C[0]), ("fa0", ":", "s", C[1]), ("ic3", "--", "^", C[2])):
    ax[0].plot(RADII, 100 * SUCC[k], ls, color=col, marker=mk, ms=4 if k == "ic0" else 5, mfc=None if k == "ic0" else "none")
ax[0].text(34, 103, "IC, levels 0 to 3 (triangles)", color=REF, ha="right", va="bottom")
ax[0].text(9, 30, "one level:\nIC (circles),\nFA (squares)", color=REF, ha="right", va="center")
ax[0].set(xscale="log", xlabel="initial offset (px)", ylabel="converged (%)", ylim=(-3, 113))
ax[0].set_xticks([0.5, 1, 2, 4, 8, 16, 32], ["0.5", "1", "2", "4", "8", "16", "32"]); ax[0].minorticks_off()
ax[1].plot(EPS, REL, "o-", color=C[0])
ax[1].plot(EPS, RELB, "s--", color=C[1])
ax[1].text(EPS[0], REL[0] * 1.3, "templates as cut", color=REF)
ax[1].text(EPS[2], RELB[2] * 0.62, "blurred by 2 px", color=REF)
ax[1].set(xscale="log", yscale="log", ylim=(0.01, 1), xlabel="distance of the start from the solution (px)",
          ylabel="|FA step − IC step| / |FA step|")
ax[1].set_xticks(EPS, [f"{e:g}" for e in EPS]); ax[1].set_yticks([0.01, 0.1, 1], ["0.01", "0.1", "1"]); ax[1].minorticks_off()
R.fig(f, "basin")

f, ax = plt.subplots(1, 4, figsize=(11, 2.9))
for L in range(4):
    S = np.sqrt(SURF[L]).reshape(len(grid), len(grid))
    ax[L].imshow(S, extent=(grid[0], grid[-1], grid[-1], grid[0]), cmap="viridis")
    ax[L].plot(*P_TRUE[4:], "x", color="white", ms=7)
    ax[L].set(title=f"level {L}", xlabel="offset u (px)")
    ax[L].grid(False)
ax[0].set_ylabel("offset v (px)")
R.fig(f, "cost-surface")

f, ax = plt.subplots(1, 3, figsize=(9, 3.5), gridspec_kw={"wspace": 0.34, "width_ratios": (1.15, 1, 1)})
gt_on = np.array([[p["gain"][g][0][1] for p in PJ] for g in GAINS])
gt_off = np.array([[p["gain"][g][1][1] for p in PJ] for g in GAINS])
ax[0].semilogy(GAINS, np.median(gt_on, 1) + 1e-5, "o-", ms=4, color=C[0])
ax[0].semilogy(GAINS, np.median(gt_off, 1) + 1e-5, "s--", ms=4, color=C[1])
ax[0].set(xlabel="gain of the second image", ylabel="rotation change (deg)")
ax[0].set_title("KITTI, gain set by us", loc="left")
ax[0].text(0.76, 0.9, "without (a, b)"); ax[0].text(0.42, 1.5e-4, "with (a, b)"); ax[0].set_xticks([0.4, 0.7, 1, 1.25, 1.5])
for a, grp, name in ((ax[1], EX, "EuRoC, exposure changes"), (ax[2], CT, "EuRoC, exposure steady")):
    for k, col, ls, lab in (("on", C[0], "-", "direct, with (a, b)"), ("off", C[1], "--", "direct, without"), ("feat", FEAT, ":", "features")):
        y = np.sort([e[k][1] for e in grp])                             # share of the pairs with at most this error
        a.step(np.clip(y, 1e-3, 30), 100 * np.arange(1, len(y) + 1) / len(y), where="post", color=col, ls=ls, lw=2, label=lab)
    a.axvline(OK_RE, color="#888888", lw=0.9)
    a.set(xscale="log", xlim=(0.008, 10), ylim=(0, 103), xlabel="rotation error (deg)")
    a.set_title(name, loc="left")
ax[1].set_ylabel("pairs below this error (%)")
h, lab = ax[1].get_legend_handles_labels()
f.legend(h, lab, loc="upper right", ncols=3, bbox_to_anchor=(0.91, 1.07))
R.fig(f, "brightness")

f, ax = plt.subplots(1, 3, figsize=(9, 3.9), sharey=True, gridspec_kw={"wspace": 0.06, "width_ratios": (1.5, 1, 1)})
panels = (("gap", GAPS, "frame gap (0.9 m each)", ((0, "direct", "o", "-", C[0]), (1, "direct, one level", "x", ":", C[1]),
                                                       (2, "features", "^", "--", FEAT))),
          ("blur", BLUR, "blur σ (px)", ((0, "direct", "o", "-", C[0]), (1, "features", "^", "--", FEAT))),
          ("contrast", CONTR, "contrast kept", ((0, "direct", "o", "-", C[0]), (1, "features", "^", "--", FEAT))))
for a, (what, keys, xl, methods) in zip(ax, panels):
    for j, lab, mk, ls, col in methods:
        e = np.array([[p[what][g][j][0] for p in PJ] for g in keys])      # translation error (m), one row per condition
        x = np.arange(len(keys)) + 0.2 * (j - (len(methods) - 1) / 2)
        a.plot(np.repeat(x, e.shape[1]), np.clip(e.ravel(), None, 60), mk, color=col, ms=3.5, mfc="none", mew=0.8, alpha=0.8)
        a.plot(x, np.median(e, 1), ls, color=col, lw=2, label=lab)
    a.axhline(OK_T, color=REF, lw=0.9)
    a.set(yscale="log", xlabel=xl); a.set_xticks(range(len(keys)), [f"{g:g}" for g in keys]); a.grid(axis="x", visible=False)
ax[0].set_ylabel("translation error (m)")
f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncols=3, bbox_to_anchor=(0.5, 0.97)); ax[0].set_ylim(0.002, 90)
R.fig(f, "wins-losses")

f, ax = plt.subplots(figsize=(6, 4))
ax.plot(TS[:, 0, 3], TS[:, 2, 3], color=REF, lw=2.5, alpha=0.35, label="ground truth")
for k, lab, ls, col in (("dir", "direct, frame to frame", "-", C[0]),
                        ("feat_f2f", "features, frame to frame", "--", FEAT), ("feat_main", "features, local map", ":", C[1])):
    ax.plot(VJ[k]["T"][:, 0, 3], VJ[k]["T"][:, 2, 3], ls, color=col, lw=1.2, label=lab)
ax.set(xlabel="x (m)", ylabel="z (m)", aspect="equal")
ax.legend(fontsize=7)
R.fig(f, "kitti-stretch")

# video: the IC alignment of one template, coarse to fine, from a 20 px offset
if not SMOKE:
    from matplotlib.animation import FFMpegWriter
    hist = []
    p_start = P_TRUE + np.r_[0, 0, 0, 0, 20.0, 12.0]
    direct.align_affine(IMG_K.astype(float), I_w0, c0, SIZE, p_start, "ic", levels=3, iters=30, history=hist)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    box = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * SIZE / 2
    wr = FFMpegWriter(fps=4)
    with wr.saving(fig, str(R.out("media") / "direct-pyramid.mp4"), dpi=110):
        for n, (L, p) in enumerate([(3, p_start)] + hist):
            ax.clear()
            ax.imshow(I_w0, cmap="gray", vmin=0, vmax=255)
            ax.plot(*(direct.warp(P_TRUE, box) + c0).T, color="#bbbbbb", lw=2)
            ax.plot(*(direct.warp(p, box) + c0).T, color=C[1], lw=1.5)
            ax.set(xlim=(c0[0] - 160, c0[0] + 160), ylim=(c0[1] + 90, c0[1] - 90), xticks=[], yticks=[],
                   title=f"pyramid level {L}, step {n}, corner error {direct.corner_rms(p, P_TRUE, SIZE):.2f} px")
            wr.grab_frame()
    plt.close(fig)

WARN += sorted({f"{x.category.__name__}: {x.message}" for x in MAIN_WARN})
R.check("W1 no warnings", not WARN, f"{len(WARN)} distinct: {WARN[:3]}")
R["run_minutes"] = f"{(time.time() - t_start) / 60:.1f}"
# chNN.status is written by tools/collect_results.py from the checks
R.write()
