"""The five-point and the three-point solver (slamfoundry.minimal) against known poses, OpenCV and the eight-point driver.

Run: python tools/minimal_solvers.py smoke | exact | real dev | real final | unrelated dev | unrelated final | revisits dev | planar | time
Development data: KITTI 00 and EuRoC V1_01. Final data, not looked at while the code was written: KITTI 05 and EuRoC MH_01.
SLAM_KITTI is the folder that holds the sequence asked for.

Criteria, written before the first run:
  A  10 000 random problems without noise for each solver: the true rotation is among the returned ones to 1e-6 rad in at least
     99.9 % of them. The others are listed and each is explained by a test, not by a guess
  B  every returned E, scaled to unit Frobenius norm, has |det E| and every entry of 2 E E^T E - tr(E E^T) E at most 1e-14. The
     entries are sums of about 20 products of numbers below 1, each rounded to 1.1e-16, so rounding reaches a few 1e-15.
     It also passes through its five matches: |x1^T E x2| / (|x1| |x2|) <= 1e-12. Every returned pose of the three-point
     solver projects its three points to 1e-9 in normalised coordinates (1e-6 px at f = 1000)
  C  real pairs with ground truth, ten seeds, threshold 1 px (E) and 2 px (PnP), confidence 0.999, for each data set and each
     of rotation, translation direction (E), rotation and translation (PnP): the median error over the pairs, averaged over the
     seeds, is above OpenCV's by at most the range (largest minus smallest) of OpenCV's own median over its ten seeds.
     Pairs with a baseline under 0.15 m are left out for E (chapter 09, C1). A refused pair counts as an error of 180 deg
  D  planar scenes. Exact matches: the five-point driver finds one of the poses that explain the plane, taken from
     decompose_homography of the true homography, to 1e-6 rad in at least 99 % of 200 scenes, and the eight-point driver is more than
     1 deg off in at least half. With 0.5 px of noise the median rotation error of the five-point driver is at most 1.2 times that of the
     least-squares pose of all matches started from the truth, which no estimator from these matches beats by much
  E  a pure rotation: image points of KITTI turned by a known rotation, with 0.5 px of noise. The rotation is right to 0.1 deg (chapter
     09, P1), and the median derotated parallax is under 1 px, which tells the caller that the direction of t means nothing
  F  unrelated images. Pairs of KITTI frames more than 50 m apart: the driver gives an answer on at most 1 % (chapter 15's
     strict verifier let through 28 of 4332 beyond 10 m, 0.65 %), and on true pairs (those of C) it refuses at most 1 %
"""
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np

from slamfoundry import camera as cam, datasets, features as ft, minimal, twoview as tv
from slamfoundry.core import lie
from slamfoundry.core.pose import hat, inv_T, make_T

cv2.setNumThreads(1)
SEQ = {"dev": ("00", "V1_01_easy"), "final": ("05", "MH_01_easy")}
MISS = 180.0


def angle(R):
    """Rotation angle (rad) of (..., 3, 3), exact near zero, where arccos of the trace is not."""
    s = np.linalg.norm(np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1), axis=-1)
    return np.arctan2(s, np.trace(R, axis1=-2, axis2=-1) - 1)


def between(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1))


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ---------------------------------------------------------------- A, B: exact problems

def problems(S, n, rng, planar=False):
    """S poses T_12 with n points each in front of both cameras: a turn of up to 45 deg, a baseline of 0.1 to 1 and points 1 to 10 away
    in a view of 90 deg. Returns T_12, X_1 and the two sets of normalised coordinates."""
    T = np.tile(np.eye(4), (S, 1, 1))
    T[:, :3, :3] = lie.exp_so3(unit(rng.normal(size=(S, 3))) * rng.uniform(0, np.pi / 4, (S, 1)))
    T[:, :3, 3] = unit(rng.normal(size=(S, 3))) * rng.uniform(0.1, 1, (S, 1))
    X1 = np.zeros((S, n, 3))
    todo = np.ones((S, n), bool)
    nrm = np.c_[rng.uniform(-0.7, 0.7, (S, 2)), np.ones(S)]                       # the plane nrm . X = d
    d = rng.uniform(2, 6, S)
    while todo.any():
        r = np.concatenate([rng.uniform(-1, 1, (S, n, 2)), np.ones((S, n, 1))], 2)
        z = d[:, None] / np.einsum("snk,sk->sn", r, nrm) if planar else rng.uniform(1, 10, (S, n))
        X = r * z[..., None]
        X1[todo] = X[todo]
        X2 = (X1 - T[:, None, :3, 3]) @ T[:, :3, :3]
        todo = ~((X1[..., 2] > 0.5) & (X1[..., 2] < 50) & (X2[..., 2] > 0.5))
    return T, X1, X1[..., :2] / X1[..., 2:], X2[..., :2] / X2[..., 2:]


def constraints(E):
    """The largest entry of the two constraints for every E (M, 3, 3) of unit norm."""
    EEt = E @ E.swapaxes(1, 2)
    c = 2 * EEt @ E - np.trace(EEt, axis1=1, axis2=2)[:, None, None] * E
    return np.maximum(np.abs(c).max((1, 2)), np.abs(np.linalg.det(E)))


def rotation_errors(E, s, T):
    """For every problem the smallest angle (rad) between its true rotation and the two rotations of each E found for it."""
    U, _, Vt = np.linalg.svd(E)
    U, Vt = U * np.linalg.det(U)[:, None, None], Vt * np.linalg.det(Vt)[:, None, None]
    e = np.minimum(*[angle((U @ W @ Vt).swapaxes(1, 2) @ T[s, :3, :3]) for W in (tv.W, tv.W.T)])
    out = np.full(len(T), np.inf)
    np.minimum.at(out, s, e)
    return out


def exact(S=10000, seed=1):
    rng, ok = np.random.default_rng(seed), True
    for planar in (False, True):
        T, _, x1, x2 = problems(S, 5, rng, planar)
        E, s = minimal.five_point(x1, x2)
        err = rotation_errors(E, s, T)
        h1, h2 = (np.concatenate([x, np.ones((*x.shape[:2], 1))], 2) for x in (x1, x2))
        epi = np.abs(np.einsum("mni,mij,mnj->mn", unit(h1)[s], E, unit(h2)[s])).max()
        c = constraints(E / np.linalg.norm(E, axis=(1, 2), keepdims=True)).max()
        a = (err <= 1e-6).mean()
        good = a >= 0.999 and c <= 1e-14 and epi <= 1e-12
        ok &= good or planar
        print(f"{'points of one plane' if planar else 'five points'}: {100 * a:.2f} % within 1e-6 rad, median {np.median(err):.1e}; "
              f"{len(E) / S:.2f} solutions each; constraints {c:.1e}, epipolar {epi:.1e}  {'PASS' if good else 'FAIL'}")
        print("   missed:", {int(k): f"{err[k]:.1e}" for k in np.flatnonzero(err > 1e-6)[:20]})
    T, X, x, _ = problems(S, 3, rng)
    Tw = np.tile(np.eye(4), (S, 1, 1))
    Tw[:, :3, :3] = lie.exp_so3(rng.normal(size=(S, 3)))
    Tw[:, :3, 3] = rng.normal(size=(S, 3)) * 10
    Xw = X @ Tw[:, :3, :3].swapaxes(1, 2) + Tw[:, None, :3, 3]                       # T_WC, any world frame
    P, s = minimal.p3p(x, Xw)
    e = angle(P[:, :3, :3] @ Tw[s, :3, :3])
    err = np.full(S, np.inf)
    np.minimum.at(err, s, e)
    Y = Xw[s] @ P[:, :3, :3].swapaxes(1, 2) + P[:, None, :3, 3]
    rep, orth = np.abs(Y[..., :2] / Y[..., 2:] - x[s]).max(), np.abs(P[:, :3, :3] @ P[:, :3, :3].swapaxes(1, 2) - np.eye(3)).max()
    a = (err <= 1e-6).mean()
    good = a >= 0.999 and rep <= 1e-9
    print(f"three points: {100 * a:.2f} % within 1e-6 rad, median {np.median(err):.1e}; {len(P) / S:.2f} solutions each; reprojection {rep:.1e}, "
          f"R R^T - I {orth:.1e}, all in front: {(Y[..., 2] > 0).all()}  {'PASS' if good else 'FAIL'}")
    print("   missed:", {int(k): f"{err[k]:.1e}" for k in np.flatnonzero(err > 1e-6)[:20]})
    return ok and good


# ---------------------------------------------------------------- real pairs

_sift = {}


def sift(path):
    if path not in _sift:
        k, d = cv2.SIFT_create(2000).detectAndCompute(cv2.imread(str(path), 0), None)
        _sift[path] = np.array([q.pt for q in k]), d
    return _sift[path]


def match(a, b, ratio=0.8):
    """Lowe's ratio test, as in chapter 09: the indices of the matches."""
    m = [p for p, q in cv2.BFMatcher(cv2.NORM_L2).knnMatch(a[1], b[1], k=2) if p.distance < ratio * q.distance]
    return np.array([p.queryIdx for p in m], int), np.array([p.trainIdx for p in m], int)


class Kitti:
    gaps, pnp_gaps = (1, 2, 4, 8), (1, 2)

    def __init__(self, seq):
        self.name, self.dir, c = f"KITTI {seq}", datasets.kitti_dir(seq), datasets.kitti_calib(seq)
        self.K, self.T = c["P0"][:, :3], datasets.kitti_poses(seq)
        self.right = make_T(np.eye(3), [cam.stereo_from_P(c["P0"], c["P1"])[1], 0, 0])
        self.lo, self.hi = 20, len(self.T) - 20

    def points(self, i, c=0):
        u, d = sift(self.dir / f"image_{c}" / f"{i:06d}.png")
        return cam.pixel_to_normalised(u, self.K), d


class Euroc:
    gaps, pnp_gaps = (8, 16, 32), (4, 8)

    def __init__(self, seq):
        self.name = f"EuRoC {seq[:5]}"
        self.cal = [cam.euroc_camera(seq, c)[:2] for c in ("cam0", "cam1")]
        self.K = self.cal[0][0]
        _, self.files, self.T, ok = ft.euroc_camera_poses(seq)
        T_B = [datasets.yaml_T(datasets.euroc_dir(seq) / c / "sensor.yaml") for c in ("cam0", "cam1")]
        self.right = inv_T(T_B[0]) @ T_B[1]
        self.lo, self.hi = int(np.argmax(ok)) + 60, int(len(ok) - np.argmax(ok[::-1])) - 40

    def points(self, i, c=0):
        u, d = sift(str(self.files[i]).replace("cam0", f"cam{c}"))
        K, dist = self.cal[c]
        return cam.undistort(cam.pixel_to_normalised(u, K), dist)[0], d


def e_pairs(D, n_ref):
    """(x1, x2, T_12) for the pairs of D with a baseline of 0.15 m or more."""
    for i in np.linspace(D.lo, D.hi, n_ref).astype(int):
        for g in D.gaps:
            T12 = inv_T(D.T[i]) @ D.T[i + g]
            if np.linalg.norm(T12[:3, 3]) >= 0.15:
                a, b = D.points(i), D.points(i + g)
                p, q = match(a, b)
                yield a[0][p], b[0][q], T12


def pnp_pairs(D, n_ref):
    """(X, u, T_21): points of the left image i, placed by the calibrated stereo pair, and where the left image i + g shows them."""
    f = D.K[0, 0]
    for i in np.linspace(D.lo, D.hi, n_ref).astype(int):
        l, r = D.points(i), D.points(i, 1)
        p, q = match(l, r)
        X = tv.triangulate_linear(D.right, l[0][p], r[0][q])
        E = hat(D.right[:3, 3]) @ D.right[:3, :3]
        ok = (np.abs(tv.sampson(E, l[0][p], r[0][q])) * f < 1) & (X[:, 2] > 0) & (X[:, 2] < 60 * np.linalg.norm(D.right[:3, 3]))
        X, desc = X[ok], l[1][p[ok]]
        for g in D.pnp_gaps:
            b = D.points(i + g)
            p, q = match((None, desc), b)
            yield X[p], b[0][q] @ D.K[:2, :2].T + D.K[:2, 2], inv_T(D.T[i + g]) @ D.T[i]


def pose_errors(T, T_true):
    return np.degrees(angle(T[:3, :3].T @ T_true[:3, :3])), np.degrees(between(T[:3, 3], T_true[:3, 3]))


def cv_essential(x1, x2, K, seed, thr=1.0):
    """OpenCV's RANSAC starts its own generator from the same number at every call and does not see cv2.setRNGSeed. The order of the
    matches is what a seed changes here."""
    o = np.random.default_rng(seed).permutation(len(x1))
    x1, x2 = x1[o], x2[o]
    E, m = cv2.findEssentialMat(x2, x1, np.eye(3), cv2.RANSAC, 0.999, thr / K[0, 0])
    if E is None or E.shape[0] < 3:
        return None
    R, t = cv2.recoverPose(E[:3], x2, x1, np.eye(3), mask=m.copy())[1:3]
    return make_T(R, t.ravel()), int(m.sum())


def our_essential(driver, x1, x2, K, seed, thr=1.0):
    try:
        E, inl, _ = driver(x1, x2, K, thr, 0.999, 2000, rng=np.random.default_rng(seed))
    except ValueError:
        return None
    T, front, _ = tv.relative_pose(E, x1[inl], x2[inl])
    return T, int(inl.sum())


def cv_p3p(X, u, K, seed, thr=2.0):
    o = np.random.default_rng(seed).permutation(len(X))
    X, u = X[o], u[o]
    ok, r, t, inl = cv2.solvePnPRansac(X, u, K, None, flags=cv2.SOLVEPNP_P3P, reprojectionError=thr, iterationsCount=1000, confidence=0.999)
    return (make_T(cv2.Rodrigues(r)[0], t.ravel()), len(inl)) if ok else None


def our_p3p(X, u, K, seed, thr=2.0):
    try:
        T, inl, _ = minimal.ransac_p3p(X, u, K, thr, 0.999, rng=np.random.default_rng(seed))
    except ValueError:
        return None
    return T, int(inl.sum())


def verdict(name, ours, ref, unit_):
    """Criterion C for arrays (seeds, pairs) of errors."""
    m, r = np.median(ours, 1), np.median(ref, 1)
    ok = m.mean() - r.mean() <= np.ptp(r)
    print(f"   {name:22s} ours {m.mean():.4f} (range {np.ptp(m):.4f}), OpenCV {r.mean():.4f} (range {np.ptp(r):.4f}) {unit_}  {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def real(which="dev", n_ref=20, seeds=10):
    ok = True
    for D in (Kitti(SEQ[which][0]), Euroc(SEQ[which][1])):
        P = list(e_pairs(D, n_ref))
        runs = {k: np.full((seeds, len(P), 2), MISS) for k in ("five", "eight", "cv")}
        for s in range(seeds):
            for j, (x1, x2, T) in enumerate(P):
                for k, r in (("five", our_essential(minimal.ransac_five_point, x1, x2, D.K, s)), ("cv", cv_essential(x1, x2, D.K, s)),
                             ("eight", our_essential(tv.ransac_essential, x1, x2, D.K, s) if s < 2 else None)):
                    if r is not None:
                        runs[k][s, j] = pose_errors(r[0], T)
        refused = (runs["five"][..., 0] == MISS).mean()
        print(f"{D.name}: {len(P)} pairs for E, {seeds} seeds; refused {100 * refused:.2f} % {'PASS' if refused <= 0.01 else 'FAIL'}; eight-point driver "
              f"(two seeds) {np.median(runs['eight'][:2, :, 0]):.4f} deg, {np.median(runs['eight'][:2, :, 1]):.3f} deg")
        ok &= verdict("rotation", runs["five"][..., 0], runs["cv"][..., 0], "deg") & verdict("direction of t", runs["five"][..., 1], runs["cv"][..., 1], "deg")
        ok &= refused <= 0.01
        P = list(pnp_pairs(D, n_ref))
        a, b = np.full((seeds, len(P), 2), MISS), np.full((seeds, len(P), 2), MISS)
        for s in range(seeds):
            for j, (X, u, T) in enumerate(P):
                for out, r in ((a, our_p3p(X, u, D.K, s)), (b, cv_p3p(X, u, D.K, s))):
                    if r is not None:
                        out[s, j] = pose_errors(r[0], T)[0], 1e3 * np.linalg.norm((inv_T(r[0]) @ T)[:3, 3])
        print(f"{D.name}: {len(P)} pairs for PnP; refused {100 * (a[..., 0] == MISS).mean():.2f} %, OpenCV {100 * (b[..., 0] == MISS).mean():.2f} %")
        ok &= verdict("PnP rotation", a[..., 0], b[..., 0], "deg") & verdict("PnP translation", a[..., 1], b[..., 1], "mm")
    return ok


# ---------------------------------------------------------------- D, E, F

def planar(S=200, n=100, seed=3):
    rng = np.random.default_rng(seed)
    K = np.array([[700.0, 0, 700], [0, 700, 700], [0, 0, 1]])
    T, X1, x1, x2 = problems(S, n, rng, True)
    res = {k: [] for k in ("five exact", "eight exact", "five noisy", "eight noisy", "least squares")}
    two = 0
    for k in range(S):
        X2 = (X1[k] - T[k, :3, 3]) @ T[k, :3, :3]
        nd = np.linalg.solve(X2[:3], np.ones(3))                                       # the plane nd . X_2 = 1, from three points
        sols = [make_T(R, t) for R, t, _ in tv.decompose_homography(T[k, :3, :3] + np.outer(T[k, :3, 3], nd), x2[k])]
        two += len(sols) > 1
        err = lambda r: MISS if r is None else min(np.degrees(max(angle(r[0][:3, :3].T @ Q[:3, :3]), 0)) for Q in sols)
        y1, y2 = (x + rng.normal(0, 0.5 / 700, x.shape) for x in (x1[k], x2[k]))
        res["five exact"].append(err(our_essential(minimal.ransac_five_point, x1[k], x2[k], K, k)))
        res["eight exact"].append(err(our_essential(tv.ransac_essential, x1[k], x2[k], K, k)))
        res["five noisy"].append(err(our_essential(minimal.ransac_five_point, y1, y2, K, k)))
        res["eight noisy"].append(err(our_essential(tv.ransac_essential, y1, y2, K, k)))
        res["least squares"].append(err((minimal.refine_essential(make_T(T[k, :3, :3], unit(T[k, :3, 3])), y1, y2, K),)))
    res = {k: np.array(v) for k, v in res.items()}
    print(f"planar: {S} scenes, {two} with two poses that both explain the plane; median rotation error (deg):", {k: float(f"{np.median(v):.2g}") for k, v in res.items()})
    a, b = (np.radians(res["five exact"]) <= 1e-6).mean(), (res["eight exact"] > 1).mean()
    c = np.median(res["five noisy"]) / np.median(res["least squares"])
    ok = a >= 0.99 and b >= 0.5 and c <= 1.2
    print(f"   exact: five-point within 1e-6 rad in {100 * a:.1f} %, eight-point over 1 deg in {100 * b:.1f} %; noisy: {c:.2f} times least squares  {'PASS' if ok else 'FAIL'}")
    return ok & rotation_only()


def rotation_only(seed=4):
    D, rng, worst, par = Kitti("00"), np.random.default_rng(seed), 0, 0
    for i in (500, 1000, 2000, 3000):
        x2 = D.points(i)[0]
        R = lie.exp_so3(rng.normal(size=3) * np.radians(2))
        y = np.c_[x2, np.ones(len(x2))] @ R.T
        x1 = y[:, :2] / y[:, 2:]
        a, b = (x + rng.normal(0, 0.5 / D.K[0, 0], x.shape) for x in (x1, x2))
        E, inl, _ = minimal.ransac_five_point(a, b, D.K, rng=np.random.default_rng(i))
        T, _, _ = tv.relative_pose(E, a[inl], b[inl])
        worst, par = max(worst, np.degrees(angle(T[:3, :3].T @ R))), max(par, np.median(tv.derotated_parallax(T[:3, :3], a[inl], b[inl], D.K)))
    ok = worst <= 0.1 and par < 1
    print(f"pure rotation: largest rotation error {worst:.4f} deg, median parallax at most {par:.2f} px  {'PASS' if ok else 'FAIL'}")
    return ok


def unrelated(which="dev", n=300, seed=5, revisit=False):
    """Criterion F's first half, with SIFT matches as in C and with ORB matches as chapter 15 made them (many of them to one keypoint).
    With revisit the opposite, without a bar: frames within 4 m and 0.5 rad of each other from two visits, where an answer is right."""
    D, rng, ok = Kitti(SEQ[which][0]), np.random.default_rng(seed), True
    p = D.T[:, :3, 3]
    pairs = []
    while len(pairs) < n:
        i, j = rng.integers(len(p), size=2)
        d = np.linalg.norm(p[i] - p[j])
        if d < 4 and abs(i - j) > 300 and angle(D.T[i, :3, :3].T @ D.T[j, :3, :3]) < 0.5 if revisit else d > 50:
            pairs.append((i, j))
    for kind in ("SIFT", "ORB"):
        got, got_cv, m = [], 0, []
        for i, j in pairs:
            if kind == "SIFT":
                a, b = D.points(i), D.points(j)
                q, r = match(a, b)
            else:
                a, b = ((cam.pixel_to_normalised(np.array([q.pt for q in k]), D.K), d) for k, d in (cv2.ORB_create(1000).detectAndCompute(
                    cv2.imread(str(D.dir / "image_0" / f"{f:06d}.png"), 0), None) for f in (i, j)))
                nn, dist = ft.nearest(a[1], b[1])
                q = np.flatnonzero(ft.ratio_test(dist, 0.8))
                r = nn[q, 0]
            m.append(len(q))
            if len(q) < 5:
                continue
            o = our_essential(minimal.ransac_five_point, a[0][q], b[0][r], D.K, 0)
            if o is not None:
                got.append((int(i), int(j), o[1], len(q)))
            o = cv_essential(a[0][q], b[0][r], D.K, 0)
            got_cv += o is not None and o[1] >= 12
        good = len(got) <= 0.01 * n or revisit
        ok &= good
        print(f"{D.name}, {n} pairs {'of two visits within 4 m' if revisit else 'over 50 m apart'}, {kind} ({np.median(m):.0f} matches): answers on {len(got)}, OpenCV has 12 inliers on {got_cv}  "
              f"{'PASS' if good else 'FAIL'}  {got[:8]}", flush=True)
    return ok


def timing(which="dev", n=7):
    """Best of n for a driver call on real pairs, in turn, on one core."""
    for D in (Kitti(SEQ[which][0]), Euroc(SEQ[which][1])):
        P = list(e_pairs(D, 4))
        Q = list(pnp_pairs(D, 4))
        jobs = {"five-point": lambda: [our_essential(minimal.ransac_five_point, *p[:2], D.K, 0) for p in P],
                "eight-point": lambda: [our_essential(tv.ransac_essential, *p[:2], D.K, 0) for p in P],
                "OpenCV five-point": lambda: [cv_essential(*p[:2], D.K, 0) for p in P],
                "three-point": lambda: [our_p3p(*q[:2], D.K, 0) for q in Q], "OpenCV P3P": lambda: [cv_p3p(*q[:2], D.K, 0) for q in Q]}
        t = {k: [] for k in jobs}
        for _ in range(n):
            for k, f in jobs.items():
                t0 = time.perf_counter()
                f()
                t[k].append(time.perf_counter() - t0)
        m = np.median([len(p[0]) for p in P])
        print(f"{D.name}, {m:.0f} matches, ms per call:", {k: round(1e3 * min(v) / (len(Q) if "P3P" in k or "three" in k else len(P)), 2) for k, v in t.items()})


def smoke():
    """A little of everything, on real data and to the final numbers. The planes are all 200 of D: with 10, a correct driver fails the 1.2 in 24 of 100
    draws, and one whose errors are 1.3 times larger passes in 16."""
    return exact(300) & real("dev", 3, 3) & planar() & unrelated("dev", 10)


if __name__ == "__main__":
    what, args = sys.argv[1] if len(sys.argv) > 1 else "smoke", [int(a) if a.isdigit() else a for a in sys.argv[2:]]
    t0 = time.time()
    ok = {"smoke": smoke, "exact": exact, "real": real, "planar": planar, "unrelated": unrelated,
          "revisits": lambda *a: unrelated(*a, revisit=True), "time": timing}[what](*args)
    print(f"{time.time() - t0:.0f} s", "" if ok is None else "PASS" if ok else "FAIL")
