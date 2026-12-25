"""Chapter 15, V1r follow-up (2026-12-21): the convention of OpenCV's essential matrix, and why
OpenCV's five-point RANSAC accepts unrelated KITTI 00 pairs that slamfoundry's eight-point RANSAC rejects.

Part 1, the convention (independent of the run). slamfoundry (twoview.py, chapter 01): T_12 maps camera 2 into camera 1,
X_1 = R X_2 + t, E = [t]x R, so x_1^T E x_2 = 0 with image 1 first; slamfoundry.features.epipolar_distance(F, u1, u2)
takes F with u1^T F u2 = 0. OpenCV's findEssentialMat(u1, u2) returns E with u2^T E u1 = 0, the transpose. The known
answer is E_true = [t]x R written from a known R, t, and the residuals are computed by hand here, not by slamfoundry.

Part 2, the 29 pairs. Hypotheses, written before any of the experiments below ran (2026-12-21):
  (a) the five-point solver: on the same matches, inlier test, threshold and sample budget, a five-point minimal
      sample reaches 12 inliers where an eight-point one does not
  (b) RANSAC: OpenCV's loop (1000 samples at most, confidence 0.999, threshold 1 px divided by the focal length in
      normalised units) searches harder or differently than slamfoundry's 2000 samples
  (c) the correspondences: ratio-test matches without a cross-check, few of them, many-to-one, or bunched in one part
      of the image, so that a consensus of 12 forms without any shared geometry
  (d) degeneracy: the consensus fits a homography (far or planar points, little parallax) as well as it fits E, so
      E is not determined by it (ORB-SLAM's R_H = S_H / (S_H + S_F) > 0.45)
  (e) the inlier threshold: OpenCV selects its E with the Sampson distance <= 1 px, a looser test than both epipolar
      distances <= 1 px, so it optimises for a different consensus
  (f) no validity check after E: the 12 inliers do not triangulate in front of both cameras with parallax
Each experiment changes one factor and holds the rest; the null distribution of inlier counts on matches that carry no
geometry (the same keypoints, their pairing permuted) is the basis of a threshold.
Run: python chapters/15-loop-closure/v1_cause.py [--smoke]   (the smoke run takes the pairs of results.smoke.json's
run and a quarter of the permutations)
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # shared machine: one thread per worker
    os.environ[_v] = "1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slamfoundry import datasets, features, twoview
from slamfoundry.pose import hat

HERE = Path(__file__).resolve().parent
SMOKE = "--smoke" in sys.argv


def proj(K, X):
    h = X @ K.T
    return h[:, :2] / h[:, 2:]


def line_dist(F, u1, u2):
    """Both point-to-line distances for u1^T F u2 = 0, written out here so the test does not lean on slamfoundry."""
    h1, h2 = np.c_[u1, np.ones(len(u1))], np.c_[u2, np.ones(len(u2))]
    r = np.einsum("ni,ij,nj->n", h1, F, h2)
    a, b = F @ h2.T, F.T @ h1.T                         # line in image 1, line in image 2
    return np.maximum(np.abs(r) / np.hypot(a[0], a[1]), np.abs(r) / np.hypot(b[0], b[1]))


def unit_close(A, B):
    A, B = A / np.linalg.norm(A), B / np.linalg.norm(B)
    return min(np.abs(A - B).max(), np.abs(A + B).max())


def convention_test(K, verbose=True):
    """Synthetic pair with a known R, t (10 deg about a tilted axis, t with all three components). Asserts that
    slamfoundry's E and OpenCV's E transposed both equal [t]x R up to scale and give zero epipolar error in slamfoundry's
    convention (u1^T F u2 = 0, image 1 first), and that OpenCV's E untransposed fails. Returns the numbers."""
    rng = np.random.default_rng(21)
    ax = np.array([0.3, 1.0, 0.2]) / np.linalg.norm([0.3, 1.0, 0.2])
    R = cv2.Rodrigues(np.radians(10) * ax)[0]
    t = np.array([0.8, -0.2, 0.5])
    X2 = rng.uniform([-10, -3, 8], [10, 3, 40], (200, 3))
    X1 = X2 @ R.T + t
    assert (X1[:, 2] > 0).all()
    u1, u2 = proj(K, X1), proj(K, X2)
    Ki = np.linalg.inv(K)
    E_true = hat(t) @ R
    to_px = lambda E: Ki.T @ E @ Ki
    x1, x2 = u1 @ Ki[:2, :2].T + Ki[:2, 2], u2 @ Ki[:2, :2].T + Ki[:2, 2]
    E_sk = twoview.eight_point(x1, x2, essential=True)
    E_cv = cv2.findEssentialMat(u1, u2, K, cv2.RANSAC, 0.999, 1.0)[0][:3]
    E_cv_swap = cv2.findEssentialMat(u2, u1, K, cv2.RANSAC, 0.999, 1.0)[0][:3]
    out = dict(
        true_px=float(line_dist(to_px(E_true), u1, u2).max()),
        sk_px=float(line_dist(to_px(E_sk), u1, u2).max()), sk_vs_true=unit_close(E_sk, E_true),
        cvT_px=float(line_dist(to_px(E_cv.T), u1, u2).max()), cvT_vs_true=unit_close(E_cv.T, E_true),
        cv_swap_vs_true=unit_close(E_cv_swap, E_true),
        cv_wrong_med_px=float(np.median(line_dist(to_px(E_cv), u1, u2))),
        cv_wrong_inl=int(np.sum(line_dist(to_px(E_cv), u1, u2) <= 1.0)),
        cvT_inl_slamfoundry=int(np.sum(features.epipolar_distance(to_px(E_cv.T), u1, u2) <= 1.0)),
        slamfoundry_vs_hand=float(np.abs(features.epipolar_distance(to_px(E_cv.T), u1, u2) - line_dist(to_px(E_cv.T), u1, u2)).max()))
    # forward motion only: [t]x with t along z is antisymmetric, E^T = -E, so the wrong convention cannot show
    Xf = X2 + np.array([0, 0, 1.0])
    uf = proj(K, Xf)
    E_f = cv2.findEssentialMat(uf, u2, K, cv2.RANSAC, 0.999, 1.0)[0][:3]
    out["fwd_wrong_inl"] = int(np.sum(line_dist(to_px(E_f), uf, u2) <= 1.0))
    if verbose:
        print("convention test (200 exact matches, R 10 deg, t (0.8, -0.2, 0.5)):", json.dumps(out))
    assert out["true_px"] < 1e-9, "E_true = [t]x R does not satisfy u1^T F u2 = 0: the hand convention is wrong"
    assert out["sk_px"] < 1e-6 and out["sk_vs_true"] < 1e-6, "slamfoundry's E is not [t]x R"
    assert out["cvT_px"] < 1e-3 and out["cvT_vs_true"] < 1e-4, "OpenCV's E transposed is not [t]x R"
    assert out["cv_swap_vs_true"] < 1e-4, "findEssentialMat(u2, u1) is not [t]x R"
    assert out["cv_wrong_med_px"] > 10 and out["cv_wrong_inl"] < 20, "the wrong convention was not caught"
    assert out["cvT_inl_slamfoundry"] == 200 and out["slamfoundry_vs_hand"] < 1e-9, "slamfoundry's distance differs from the hand one"
    return out


K = datasets.kitti_calib("00")["P0"][:, :3]
Ki = np.linalg.inv(K)
TH = 12                                           # DBoW2's acceptance, unchanged
N_PERM = 5 if SMOKE else 20


def to_x(u):
    return u @ Ki[:2, :2].T + Ki[:2, 2]


def sk_count(E_cv, u1, u2):
    """OpenCV's E (u2^T E u1 = 0) scored in slamfoundry's convention: both epipolar distances <= 1 px. Mask."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return features.epipolar_distance(Ki.T @ E_cv.T @ Ki, u1, u2) <= 1.0


def matches(i, j, cross=False):
    """validate.py's matching: ORB 1000 on image_0, Hamming, ratio 0.8. cross=True adds a mutual nearest-neighbour
    test; cross="unique2" keeps only the best match to each image-2 keypoint."""
    o = cv2.ORB_create(1000)
    kd = [o.detectAndCompute(cv2.imread(str(datasets.kitti_dir() / "image_0" / f"{f:06d}.png"), 0), None) for f in (i, j)]
    P = [np.array([q.pt for q in k], np.float32) for k, _ in kd]
    Hd = features.hamming(kd[0][1], kd[1][1])
    nn, dist = features.knn(Hd, 2)
    ok = features.ratio_test(dist, 0.8)
    if cross:
        ok &= cross == "unique2" or features.mutual(nn[:, 0], np.argmin(Hd, axis=0))
    if cross == "unique2":                       # only the many-to-one matches removed: best match per image-2 keypoint
        best = {}
        for k in np.flatnonzero(ok):
            if nn[k, 0] not in best or dist[k, 0] < dist[best[nn[k, 0]], 0]:
                best[nn[k, 0]] = k
        ok = np.zeros(len(ok), bool)
        ok[list(best.values())] = True
    return P[0][ok].astype(float), P[1][nn[ok, 0]].astype(float), nn[ok, 0]


def cv_count(u1, u2, **kw):
    a = dict(prob=0.999, threshold=1.0, maxIters=1000) | kw
    E, m = cv2.findEssentialMat(u1, u2, K, cv2.RANSAC, a["prob"], a["threshold"], a["maxIters"])
    if E is None:
        return 0, None, None
    return int(sk_count(E[:3], u1, u2).sum()), E[:3], m.ravel().astype(bool)


def ransac_max(u1, u2, solver, n_samples, rng, metric="both"):
    """One RANSAC loop for both solvers: fixed number of samples, same matches. Each sample's model is scored by
    `metric` (both epipolar distances or the Sampson distance, <= 1 px); returns the best model's count under slamfoundry's
    metric (both distances <= 1 px), so only the factor under test differs."""
    x1, x2 = to_x(u1), to_x(u2)
    best, best_sk = -1, 0
    s = 5 if solver == 5 else 8
    for _ in range(n_samples):
        idx = rng.choice(len(u1), s, replace=False)
        if solver == 5:
            E5, _ = cv2.findEssentialMat(u1[idx], u2[idx], K, cv2.RANSAC, 0.999, 1.0)
            Es = [] if E5 is None else [E5[3 * k:3 * k + 3].T for k in range(len(E5) // 3)]   # slamfoundry convention
        else:
            Es = [twoview.eight_point(x1[idx], x2[idx], essential=True)]
        for E in Es:
            F = Ki.T @ E @ Ki
            with np.errstate(divide="ignore", invalid="ignore"):
                d = features.epipolar_distance(F, u1, u2) if metric == "both" else np.abs(twoview.sampson(F, u1, u2))
                c = int(np.sum(d <= 1.0))
                if c > best:
                    best, best_sk = c, int(np.sum(features.epipolar_distance(F, u1, u2) <= 1.0))
    return best_sk


def pose_check(E_cv, u1, u2, inl):
    """(f): of the inliers, how many triangulate in front of both cameras, and how many of those with a parallax of
    at least 1 deg (ORB-SLAM's initialisation needs both). OpenCV's recoverPose picks R, t (x2 = R x1 + t)."""
    if inl.sum() < 5:
        return 0, 0, 0.0
    _, Rp, tp, _ = cv2.recoverPose(E_cv, u1[inl], u2[inl], K)
    P1 = K @ np.c_[np.eye(3), np.zeros(3)]
    P2 = K @ np.c_[Rp, tp]
    Xh = cv2.triangulatePoints(P1, P2, u1[inl].T, u2[inl].T)
    X = (Xh[:3] / Xh[3]).T
    X2 = X @ Rp.T + tp.ravel()
    front = (X[:, 2] > 0) & (X2[:, 2] > 0)
    c2 = -Rp.T @ tp.ravel()
    a, b = X, X - c2
    par = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1)))
    return int(front.sum()), int((front & (par >= 1.0)).sum()), float(np.median(par[front])) if front.any() else 0.0


def study(pr):
    """Every experiment on one pair (i, j). Returns a dict of counts; each count is slamfoundry's metric unless named."""
    i, j = pr
    rng = np.random.default_rng(i * 7919 + j)
    u1, u2, nn2 = matches(i, j)
    r = dict(i=i, j=j, n=len(u1))
    if len(u1) < 8:                              # validate.py scores such a pair 0 for both
        return r | dict(sk=0, cv=0)
    x1, x2 = to_x(u1), to_x(u2)
    try:
        r["sk"] = int(twoview.ransac_essential(x1, x2, K, thr=1.0, max_iter=2000, rng=np.random.default_rng(i))[1].sum())
    except ValueError:
        r["sk"] = 0
    r["cv"], E, m = cv_count(u1, u2)
    if E is None:
        return r
    inl = sk_count(E, u1, u2)
    # (b) units: OpenCV divides the pixel threshold by the focal length; normalised points with threshold 1/f must agree
    En, _ = cv2.findEssentialMat(x1, x2, np.eye(3), cv2.RANSAC, 0.999, 1.0 / ((K[0, 0] + K[1, 1]) / 2), 1000)
    r["units_same"] = bool(En is not None and unit_close(En[:3], E) < 1e-6)
    # (a) solver, with RANSAC loop, metric, threshold and budget held: 2000 samples, both distances <= 1 px
    r["h5_2000"] = ransac_max(u1, u2, 5, 2000, rng)
    r["h8_2000"] = ransac_max(u1, u2, 8, 2000, rng)
    r["h8_20000"] = ransac_max(u1, u2, 8, 20000, rng)
    # (a') OpenCV's own loop with another minimal solver: findFundamentalMat (seven-point F, both distances)
    F7, mF = cv2.findFundamentalMat(u1, u2, cv2.FM_RANSAC, 1.0, 0.999, 1000)
    with np.errstate(divide="ignore", invalid="ignore"):
        r["cv_f7"] = int(np.sum(features.epipolar_distance(F7[:3].T, u1, u2) <= 1.0)) if F7 is not None else 0
    # (b) OpenCV's sample budget and confidence
    r["cv_it100"] = cv_count(u1, u2, maxIters=100)[0]
    r["cv_it10000"] = cv_count(u1, u2, maxIters=10000, prob=0.99999)[0]
    # (e) OpenCV's model selected with a stricter Sampson threshold; and the harness's five-point loop scored by Sampson
    r["cv_t05"] = cv_count(u1, u2, threshold=0.5)[0]
    r["cv_t07"] = cv_count(u1, u2, threshold=0.7)[0]
    r["h5_samp"] = ransac_max(u1, u2, 5, 2000, rng, metric="sampson")
    # (c) correspondences: cross-check; distinct image-2 keypoints and spread of OpenCV's inliers
    c1, c2, _ = matches(i, j, cross=True)
    r["n_cross"] = len(c1)
    r["cv_cross"] = cv_count(c1, c2)[0] if len(c1) >= 5 else 0
    r["distinct2"] = int(len(np.unique(nn2[inl])))
    r["distinct2_px"] = int(len(np.unique(np.round(u2[inl]), axis=0)))       # distinct positions, 1 px grid
    r["distinct1_px"] = int(len(np.unique(np.round(u1[inl]), axis=0)))
    d1, d2, _ = matches(i, j, cross="unique2")
    r["n_unique2"] = len(d1)
    r["cv_unique2"] = cv_count(d1, d2)[0] if len(d1) >= 5 else 0
    if len(d1) >= 8:                             # (a) again, on matches without many-to-one: does the solver still matter?
        r["h5_u"], r["h8_u"] = ransac_max(d1, d2, 5, 2000, rng), ransac_max(d1, d2, 8, 2000, rng)
    # how many inliers share their image-2 keypoint with another inlier, and how spread their image-1 partners are
    g = [np.flatnonzero(inl & (nn2 == v)) for v in np.unique(nn2[inl])]
    r["shared"] = int(sum(len(x) for x in g if len(x) > 1))
    r["shared_span"] = float(max((np.ptp(u1[x], axis=0).max() for x in g if len(x) > 1), default=0.0))
    if len(c1) >= 5:
        nc, Ec, _ = cv_count(c1, c2)
        r["cross_front"] = pose_check(Ec, c1, c2, sk_count(Ec, c1, c2))[0] if Ec is not None else 0
    else:
        r["cross_front"] = 0
    if inl.sum() >= 3:
        hull = cv2.convexHull(u1[inl].astype(np.float32))
        r["hull_frac"] = float(cv2.contourArea(hull) / (1241 * 376))
    # null: the same keypoints with their pairing permuted (no geometry), OpenCV and slamfoundry as run
    perm_cv, perm_sk = [], []
    for _ in range(N_PERM):
        q = rng.permutation(len(u2))
        perm_cv.append(cv_count(u1, u2[q])[0])
        try:
            perm_sk.append(int(twoview.ransac_essential(x1, x2[q], K, thr=1.0, max_iter=2000, rng=rng)[1].sum()))
        except ValueError:
            perm_sk.append(0)
    r["perm_cv"], r["perm_sk"] = perm_cv, perm_sk
    # (d) degeneracy: a homography on the same matches, ORB-SLAM's R_H with OpenCV's E as F
    H, mH = cv2.findHomography(u1, u2, cv2.RANSAC, np.sqrt(5.991))
    if H is not None:
        with np.errstate(divide="ignore", invalid="ignore"):     # a wild H can send a match to infinity: chi2 inf, scores 0
            sH, sF, rh = twoview.orb_scores(H, Ki.T @ E.T @ Ki, u1, u2)
        r["h_inf"] = int(np.sum(np.abs(np.c_[u1, np.ones(len(u1))] @ H.T)[:, 2] < 1e-12))
        r["rh"] = float(rh)
        r["h_inl"] = int(mH.sum())
        r["h_of_e"] = int((mH.ravel().astype(bool) & inl).sum())
    # (f) cheirality and parallax
    r["front"], r["front_par"], r["par_med"] = pose_check(E, u1, u2, inl)
    return r


def pmap(fn, items, m=12):
    with ProcessPoolExecutor(m, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        return list(ex.map(fn, items, chunksize=1))


if __name__ == "__main__":
    print("load average at start:", os.getloadavg())
    conv = convention_test(K)
    print("Part 1 PASS")
    cv2.setNumThreads(1)
    base = HERE / "smoke" if SMOKE else HERE
    res = json.loads((HERE / ("results.smoke.json" if SMOKE else "results.json")).read_text())["values"]
    D_F = float(res["d_f"])
    rows = json.loads((base / "data" / "v1r_pairs.json").read_text())
    # columns: i, j, distance, slamfoundry, slamfoundry seed 2, OpenCV Sampson, OpenCV rescored (V1r), the same (V1rb)
    far = [r for r in rows if r[2] > D_F]
    A = [r for r in far if r[6] >= TH and r[3] < TH]               # OpenCV only, unrelated: the 29
    B = [r for r in far if r[3] >= TH and r[6] < TH]               # slamfoundry only, unrelated
    both_far = [r for r in far if r[3] >= TH and r[6] >= TH]
    true_ = [r for r in rows if r[2] <= 4.0 and r[3] >= TH and r[6] >= TH]
    rng = np.random.default_rng(1)
    rej = [far[k] for k in rng.choice(len(far), min(len(far), 40 if SMOKE else 150), replace=False)]
    trs = [true_[k] for k in rng.choice(len(true_), min(len(true_), 20 if SMOKE else 60), replace=False)]
    print(f"D_F {D_F} m; {len(rows)} held-out candidates, {len(far)} beyond D_F: OpenCV only {len(A)}, slamfoundry only "
          f"{len(B)}, both {len(both_far)}; true (<= 4 m, both accept) {len(true_)}")
    # the measured null on real unrelated candidates, from the run itself
    for name, c in (("slamfoundry", 3), ("OpenCV rescored", 6)):
        v = np.array([r[c] for r in far])
        t = np.array([r[c] for r in true_ + [r for r in rows if r[2] <= 4.0 and not (r[3] >= TH and r[6] >= TH)]])
        print(f"  {name}: unrelated (> D_F) inlier counts p50 {np.median(v):.0f}, p99 {np.quantile(v, .99):.0f}, "
              f"p99.9 {np.quantile(v, .999):.0f}, max {v.max()}, >= 12 in {np.mean(v >= TH):.4f}; true (<= 4 m) "
              f"p10 {np.quantile(t, .1):.0f}, p50 {np.median(t):.0f}")
    for lo in (30, 50):                          # beyond the verifier's 12 m reach along one street: no shared view
        f_ = [r for r in rows if r[2] > lo]
        for name, c in (("slamfoundry", 3), ("OpenCV rescored", 6)):
            v = np.array([r[c] for r in f_])
            print(f"  {name}, {len(v)} candidates > {lo} m: p99 {np.quantile(v, .99):.0f}, p99.9 {np.quantile(v, .999):.0f}, "
                  f"max {v.max()}, >= 12 in {int(np.sum(v >= TH))}")
    sets = {"A": A, "B": B, "both_far": both_far, "true": trs, "rejected_far": rej}
    todo = sorted({(r[0], r[1]) for s in sets.values() for r in s})
    out = dict(zip(todo, pmap(study, todo)))
    # reproduction: the recomputed counts must equal the run's (known answer: validate.py's own numbers)
    stored = {(r[0], r[1]): r for r in rows}
    bad = [(k, (o.get("sk"), o.get("cv")), (stored[k][3], stored[k][6])) for k, o in out.items()
           if (o.get("sk"), o.get("cv")) != (stored[k][3], stored[k][6])]
    print(f"reproduction: {len(out) - len(bad)} of {len(out)} pairs give validate.py's counts; differing: {bad[:5]}")
    assert not bad, "the study does not reproduce validate.py's counts: stop"
    assert all(o.get("units_same", True) for o in out.values()), "OpenCV's threshold units are not as stated"

    def tally(name, key, rule):
        line = []
        for s in ("A", "B", "both_far", "true", "rejected_far"):
            o = [out[(r[0], r[1])] for r in sets[s] if key in out[(r[0], r[1])] or key is None]
            line.append(f"{s} {sum(rule(x) for x in o)}/{len(o)}")
        print(f"  {name:<58} " + ", ".join(line))

    print("accepted (>= 12 under slamfoundry's metric) per set; A = OpenCV only, unrelated:")
    tally("as run: OpenCV five-point, rescored", "cv", lambda o: o["cv"] >= TH)
    tally("as run: slamfoundry eight-point, 2000 samples", "sk", lambda o: o["sk"] >= TH)
    tally("(a) harness five-point, 2000 samples, both distances", "h5_2000", lambda o: o["h5_2000"] >= TH)
    tally("(a) harness eight-point, 2000 samples, both distances", "h8_2000", lambda o: o["h8_2000"] >= TH)
    tally("(a)(b) harness eight-point, 20000 samples", "h8_20000", lambda o: o["h8_20000"] >= TH)
    tally("(a') OpenCV loop, seven-point F, both distances", "cv_f7", lambda o: o["cv_f7"] >= TH)
    tally("(b) OpenCV, 100 samples", "cv_it100", lambda o: o["cv_it100"] >= TH)
    tally("(b) OpenCV, 10000 samples, p 0.99999", "cv_it10000", lambda o: o["cv_it10000"] >= TH)
    tally("(e) OpenCV, Sampson threshold 0.7 px", "cv_t07", lambda o: o["cv_t07"] >= TH)
    tally("(e) OpenCV, Sampson threshold 0.5 px", "cv_t05", lambda o: o["cv_t05"] >= TH)
    tally("(e) harness five-point, model chosen by Sampson", "h5_samp", lambda o: o["h5_samp"] >= TH)
    tally("(c) OpenCV on cross-checked matches", "cv_cross", lambda o: o["cv_cross"] >= TH)
    tally("(c) distinct image-2 keypoints among inliers >= 12", "distinct2", lambda o: o["distinct2"] >= TH)
    tally("(c) distinct image-2 positions (1 px) among inliers >= 12", "distinct2_px", lambda o: o["distinct2_px"] >= TH)
    tally("(c) OpenCV, many-to-one removed (best per image-2 point)", "cv_unique2", lambda o: o["cv_unique2"] >= TH)
    tally("(a) harness five-point, many-to-one removed", "h5_u", lambda o: o["h5_u"] >= TH)
    tally("(a) harness eight-point, many-to-one removed", "h8_u", lambda o: o["h8_u"] >= TH)
    tally("(d) R_H > 0.45 (ORB-SLAM would choose H)", "rh", lambda o: o["rh"] > 0.45)
    tally("(f) >= 12 inliers in front of both cameras", "front", lambda o: o["front"] >= TH)
    tally("(f) >= 12 in front with parallax >= 1 deg", "front_par", lambda o: o["front_par"] >= TH)
    tally("(c)+(f) cross-checked, >= 12 in front of both cameras", "cross_front", lambda o: o["cross_front"] >= TH)
    tally("null: observed above every permuted OpenCV count", "perm_cv", lambda o: o["cv"] > max(o["perm_cv"]))
    for s in ("A", "true", "rejected_far"):
        o = [out[(r[0], r[1])] for r in sets[s] if "cv" in out[(r[0], r[1])]]
        med = lambda k: np.median([x[k] for x in o if k in x]) if o else float("nan")
        pc = np.concatenate([x["perm_cv"] for x in o if "perm_cv" in x]) if o else np.zeros(1)
        ps = np.concatenate([x["perm_sk"] for x in o if "perm_sk" in x]) if o else np.zeros(1)
        print(f"  {s}: median matches {med('n'):.0f} (cross-checked {med('n_cross'):.0f}), OpenCV inliers "
              f"{med('cv'):.0f}, distinct {med('distinct2'):.0f}, hull {med('hull_frac'):.3f} of the image, R_H "
              f"{med('rh'):.2f}, parallax {med('par_med'):.2f} deg; permuted null: OpenCV p50 {np.median(pc):.0f} "
              f"p99 {np.quantile(pc, .99):.0f} >= 12 in {np.mean(pc >= TH):.3f}, slamfoundry p50 {np.median(ps):.0f} "
              f"p99 {np.quantile(ps, .99):.0f} >= 12 in {np.mean(ps >= TH):.3f}")
    # null as a function of the number of matches, over every studied pair's permutations
    allo = [o for o in out.values() if "perm_cv" in o]
    for lo, hi in ((8, 30), (30, 50), (50, 80), (80, 2000)):
        g = [o for o in allo if lo <= o["n"] < hi]
        if g:
            pc = np.concatenate([o["perm_cv"] for o in g])
            ps = np.concatenate([o["perm_sk"] for o in g])
            print(f"  permuted null, {lo} to {hi} matches ({len(g)} pairs): OpenCV p99 {np.quantile(pc, .99):.0f}, "
                  f">= 12 in {np.mean(pc >= TH):.3f}; slamfoundry p99 {np.quantile(ps, .99):.0f}, >= 12 in {np.mean(ps >= TH):.3f}")
    Path(base / "data" / "v1_cause.json").write_text(json.dumps(
        {"convention": conv, "sets": {k: [[r[0], r[1]] for r in v] for k, v in sets.items()},
         "pairs": [o for o in out.values()]}, separators=(",", ":")))
    print("per pair (A):")
    for r in A:
        o = out[(r[0], r[1])]
        print(f"  {r[0]:4d}/{r[1]:4d} {r[2]:6.1f} m n {o['n']:3d} cv {o.get('cv')} sk {o.get('sk')} h5 {o.get('h5_2000')} "
              f"h8 {o.get('h8_2000')} h8x10 {o.get('h8_20000')} f7 {o.get('cv_f7')} t07 {o.get('cv_t07')} "
              f"cross {o.get('cv_cross')} uniq {o.get('cv_unique2')} shared {o.get('shared')} span {o.get('shared_span', 0):.0f} distinct {o.get('distinct2')} rh {o.get('rh', 0):.2f} "
              f"front {o.get('front')} par {o.get('front_par')} perm max {max(o.get('perm_cv', [0]))}")
