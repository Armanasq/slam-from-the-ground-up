"""Visual odometry (chapter 10): ORB features spread over the image, stereo matching on rectified rows, a local map of
3D points, tracking by PnP inside RANSAC refined by Gauss-Newton with a Huber kernel, keyframe rules, and monocular
initialisation from two views with ORB-SLAM's choice between a homography and an essential matrix.

Conventions (chapter 01, slamfoundry.twoview): poses are T_WC (camera in world) when stored, T_CW inside PnP. Camera frame
x right, y down, z forward. Pixels (u, v) = (column, row). The map holds world points X (M, 3), their ORB descriptors
and the keyframe that created them. Nothing here reads ground truth.
"""
import functools
import numpy as np
from .. import _native
from ..core._lazy import module as _lazy_module
cv2 = _lazy_module("cv2", on_load=lambda m: m.setNumThreads(1))   # optional; loaded at first use, then one thread
from . import twoview as tv
from .features import grid_select, fundamental, _popcount64
from ..optim.opt import solve, huber
from ..core.pose import inv_T, make_T
from ..core.types import one_of



# ---------------------------------------------------------------- features and matching

def orb_features(img, n=2000, cell=40):
    """ORB (OpenCV, 8 levels, factor 1.2, as ORB-SLAM3's settings) on twice n FAST candidates, thinned to n spread
    over cells of cell x cell pixels (slamfoundry.features.grid_select). Returns pixels (N, 2), descriptors (N, 32) and
    the pyramid level of each keypoint, whose position is quantised to 1.2^level px."""
    gpu = _native.cuda("orb")
    if (gpu is not None and img.ndim == 2 and img.dtype == np.uint8 and n >= 0
            and min(img.shape) > 62 and max(img.shape) < 1 << 15 and img.size <= 1 << 26):      # smaller holds no keypoint
        pts, d, level, response = gpu.orb(img, 2 * n)
        keep = grid_select(pts, response, img.shape, n, cell)
        keep = keep[np.argsort(level[keep], kind="stable")]                    # level by level, as orb.compute gives them
        return pts[keep], d[keep], level[keep]
    orb = cv2.ORB_create(2 * n, 1.2, 8, fastThreshold=7)
    kp = orb.detect(img, None)
    if not kp:
        return np.zeros((0, 2)), np.zeros((0, 32), np.uint8), np.zeros(0, int)
    pts = cv2.KeyPoint_convert(kp).astype(float)
    keep = grid_select(pts, [k.response for k in kp], img.shape, n, cell)
    kp, d = orb.compute(img, [kp[i] for i in keep])
    if d is None:
        return np.zeros((0, 2)), np.zeros((0, 32), np.uint8), np.zeros(0, int)
    return cv2.KeyPoint_convert(kp).astype(float), d, np.array([k.octave for k in kp])


@functools.cache
def _bf():
    return cv2.BFMatcher(cv2.NORM_HAMMING)      # built at first use, so importing vo does not load cv2


def match(d1, d2, mask=None, max_dist=64, ratio=0.9):
    """For each row of d1 its nearest row of d2 among those mask allows (mask (N1, N2) uint8, None = all), kept when
    its Hamming distance is at most max_dist and below ratio times the second nearest. Each d2 row is used once
    (the closest wins). Returns index arrays (i1, i2)."""
    if len(d1) == 0 or len(d2) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    out = _bf().knnMatch(d1, d2, k=2, mask=mask) if mask is not None else _bf().knnMatch(d1, d2, k=2)
    i1, i2, dist = [], [], []
    for m in out:
        if not m or m[0].distance > max_dist or (len(m) > 1 and m[0].distance >= ratio * m[1].distance):
            continue
        i1.append(m[0].queryIdx); i2.append(m[0].trainIdx); dist.append(m[0].distance)
    return _closest_wins(np.array(i1, int), np.array(i2, int), np.array(dist))


def _closest_wins(i1, i2, dist):
    """Of the matches that share an i2, the one with the smallest distance (the first of equals)."""
    if len(i1) == 0:
        return i1, i2
    order = np.lexsort((dist, i2))
    first = np.r_[True, np.diff(i2[order]) != 0]                          # one d1 row per d2 row: the closest
    keep = np.sort(order[first])
    return i1[keep], i2[keep]


# In tracking and stereo only a few of the thousands of keypoints can match a point. The functions below list those pairs
# and give the matches that match() gives with a mask of them, without building the mask.

def _window(p1, p2, x0, x1, dy):
    """Index pairs (i, j), sorted by i, with p2[j] - p1[i] in [x0, x1] x [-dy, dy], and a few pairs outside it (the
    caller tests them). p2 is sorted by row band, then by column, so each band a window touches is one interval."""
    h = dy + 0.01                                                             # a window touches at most 3 bands
    w = 2 * (np.abs(p1[:, 0]).max() + np.abs(p2[:, 0]).max() + abs(x0) + abs(x1)) + 1       # keeps the bands apart
    key = np.floor(p2[:, 1] / h) * w + p2[:, 0]
    order = np.argsort(key)
    left = (np.floor((p1[:, 1] - dy - 0.005) / h)[:, None] + np.arange(3)) * w + p1[:, :1]
    lo = np.searchsorted(key[order], (left + x0 - 0.01).ravel())
    n = np.maximum(np.searchsorted(key[order], (left + x1 + 0.01).ravel()) - lo, 0)
    end = np.cumsum(n)
    return np.repeat(np.repeat(np.arange(len(p1)), 3), n), order[np.arange(end[-1]) - np.repeat(end - n - lo, n)]


def _match_pairs(d1, d2, i, j, max_dist, ratio):
    """match() over the candidate pairs (i, j) alone; i is sorted and no pair comes twice."""
    if len(i) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    a, b = (np.pad(d, ((0, 0), (0, -d.shape[1] % 8))).view(np.uint64) for d in (d1, d2))
    key = _popcount64(a[i] ^ b[j]).sum(1).astype(int) * len(d2) + j            # orders by distance, then by index
    start = np.flatnonzero(np.r_[True, np.diff(i) != 0])
    best = np.minimum.reduceat(key, start)
    key[key == np.repeat(best, np.diff(np.r_[start, len(i)]))] = np.iinfo(int).max
    second = np.minimum.reduceat(key, start)
    dist, i2 = np.divmod(best, len(d2))
    ok = (dist <= max_dist) & ((second == np.iinfo(int).max) | (dist < ratio * (second // len(d2))))
    return _closest_wins(i[start][ok], i2[ok], dist[ok])


def _match_near(u1, d1, u2, d2, radius, max_dist=64, ratio=0.9):
    """match() among the pairs of pixels at most radius apart."""
    if len(u1) == 0 or len(u2) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    i, j = _window(u1, u2, -radius, radius, radius)
    dx, dy = u1[:, 0][i] - u2[:, 0][j], u1[:, 1][i] - u2[:, 1][j]
    k = np.flatnonzero(dx * dx + dy * dy <= radius * radius)
    return _match_pairs(d1, d2, i[k], j[k], max_dist, ratio)


def _match_rows(uL, dL, uR, dR, d0, d1, row_offset, max_dist=64, ratio=0.9):
    """match() among the pairs with v_R within 2 rows of v_L + row_offset and a disparity in [d0, d1]. The tests are
    made in float32, the precision of OpenCV's keypoints."""
    if len(uL) == 0 or len(uR) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    i, j = _window(uL + [0, row_offset], uR, -d1, -d0, 2.0)
    pL, pR = uL.astype(np.float32), uR.astype(np.float32)
    disp, dv = pL[:, 0][i] - pR[:, 0][j], pR[:, 1][j] - pL[:, 1][i]
    k = np.flatnonzero((np.abs(dv - np.float32(row_offset)) <= 2) & (disp >= np.float32(d0)) & (disp <= np.float32(d1)))
    return _match_pairs(dL, dR, i[k], j[k], max_dist, ratio)


def stereo(ptsL, dL, imL, imR, f, b, n=2000, max_depth=40.0, row_offset=0.0):
    """eq-depth-disparity on a rectified pair: right keypoints matched to left ones by descriptor within 2 rows of
    v_L + row_offset and a disparity between f b / max_depth and 1/4 of the width, then refined to sub-pixel by
    Lucas-Kanade on the right image (start at the match, no pyramid) and kept when the refined point lies within 1 row
    of v_L + row_offset and 1.5 px of the match. row_offset is the residual of the rectification (stereo_row_offset).
    Returns the left indices, their depth z (m) and disparity d (px)."""
    ptsR, dR, _ = orb_features(imR, n)
    if len(ptsR) == 0 or len(ptsL) == 0:
        return np.zeros(0, int), np.zeros(0), np.zeros(0)
    iL, iR = _match_rows(ptsL, dL, ptsR, dR, f * b / max_depth, imL.shape[1] / 4, row_offset)
    if len(iL) == 0:                                                           # OpenCV refuses an empty list
        return np.zeros(0, int), np.zeros(0), np.zeros(0)
    p0 = ptsL[iL].astype(np.float32).reshape(-1, 1, 2)
    p1 = ptsR[iR].astype(np.float32).reshape(-1, 1, 2)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01)
    p1r, st, _ = cv2.calcOpticalFlowPyrLK(imL, imR, p0, p1.copy(), winSize=(11, 11), maxLevel=0, criteria=crit,
                                          flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    p0, p1, p1r = p0[:, 0], p1[:, 0], p1r[:, 0]
    ok = (st.ravel() == 1) & (np.abs(p1r[:, 1] - p0[:, 1] - row_offset) < 1.0) & (np.linalg.norm(p1r - p1, axis=1) < 1.5)
    d = (p0[:, 0] - p1r[:, 0]).astype(float)
    ok &= d >= f * b / max_depth
    return iL[ok], f * b / d[ok], d[ok]


def _row_differences(imL, imR, n=2000):
    """v_R - v_L of every match between a rectified pair that stereo_row_offset takes the median of."""
    pL, dL, _ = orb_features(imL, n)
    pR, dR, _ = orb_features(imR, n)
    a, c = match(dL, dR, None, max_dist=40, ratio=0.7)
    if not len(a):
        return np.zeros(0)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(imL, imR, pL[a].astype(np.float32).reshape(-1, 1, 2),
                                         pR[c].astype(np.float32).reshape(-1, 1, 2), winSize=(11, 11), maxLevel=0,
                                         flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    dv = p1[:, 0, 1] - pL[a, 1]
    return dv[(st.ravel() == 1) & (np.abs(dv) < 4)]


def stereo_row_offset(imL, imR, n=2000):
    """The rows a rectified pair still disagrees by: the median of v_R - v_L over descriptor matches (Hamming <= 40,
    ratio 0.7, within 4 rows) refined by Lucas-Kanade on the right image. Zero for a perfect rectification, NaN without a match."""
    dv = _row_differences(imL, imR, n)
    return float(np.median(dv)) if len(dv) else float("nan")


_ROWS_ENOUGH = 80     # matches within half a row of the median, from which a row offset is fixed: fewer can be off by rows (dark, blurred, a bare wall)


def _row_offset_from(pool, imL, imR, n=2000):
    """stereo_row_offset over more than one pair, for a run whose first pair shows little. pool: the differences gathered from the pairs before. A pair
    with _ROWS_ENOUGH agreeing matches of its own is taken alone; else its matches join the pool. Returns (the offset so far, NaN without a match; the
    pool to give the next pair, or None when the offset rests on enough and is final)."""
    def enough(dv):
        return len(dv) >= _ROWS_ENOUGH and np.count_nonzero(np.abs(dv - np.median(dv)) <= 0.5) >= _ROWS_ENOUGH

    dv = _row_differences(imL, imR, n)
    if not enough(dv):
        dv = np.concatenate([pool, dv])
    return float(np.median(dv)) if len(dv) else float("nan"), None if enough(dv) else dv


def backproject(u, z, K):
    """Pixels (N, 2) at depths z (N,) to camera points (N, 3)."""
    x = (u - K[:2, 2]) / np.diag(K)[:2]
    return np.c_[x * z[:, None], z]


# ---------------------------------------------------------------- pose from the local map

class PnP(tv.PnPProblem):
    """slamfoundry.twoview.PnPProblem with the Jacobian of eq-pnp-jac vectorised: R hat(X) = hat(R X) R, so the (N, 3, 6)
    block is [R, -hat(R X) R] without a Python loop over the points."""

    def residual(self, T):
        from ..sensors.camera import project
        return (project(self.X @ T[:3, :3].T + T[:3, 3], self.K) - self.u) / np.reshape(self.s, (-1, 1))

    def jacobian(self, T):
        from ..sensors.camera import project_jacobian
        R = T[:3, :3]
        Xc = self.X @ R.T + T[:3, 3]
        Jp = project_jacobian(Xc, self.K)                                      # (N, 2, 3)
        RX = self.X @ R.T
        H = np.zeros((len(RX), 3, 3))
        H[:, 0, 1], H[:, 0, 2], H[:, 1, 2] = -RX[:, 2], RX[:, 1], -RX[:, 0]
        H -= np.swapaxes(H, 1, 2)
        dX = np.concatenate([np.broadcast_to(R, H.shape), -H @ R], 2)         # (N, 3, 6)
        return (Jp @ dX / np.reshape(self.s, (-1, 1, 1))).reshape(-1, 6)


def refine_pose(T_cw, X, u, K, sigma=1.0, k=2.0, iters=10):
    """eq-vo-robust: Gauss-Newton on the reprojection error, each point's residual divided by its pixel sigma
    (1.2^level for ORB), with a Huber kernel at k sigma (IRLS, slamfoundry.opt.solve), from the RANSAC pose.
    Returns T_CW and the per-point whitened reprojection error at the result."""
    T, _ = solve(PnP(X, u, K, sigma), T_cw, method="gn", kernel=huber(k), max_iter=iters, dx_tol=1e-10)
    return T, np.linalg.norm(PnP(X, u, K, sigma).residual(T), axis=1)


def pnp_ransac(X, u, K, thr=2.0, iters=300):
    """P3P (OpenCV's AP3P) inside RANSAC with a pixel threshold. Returns T_CW (or None) and the inlier mask."""
    if len(X) < 6:
        return None, np.zeros(len(X), bool)
    ok, rv, tv_, inl = cv2.solvePnPRansac(X.astype(np.float64), u.astype(np.float64), K, None, iterationsCount=iters,
                                         reprojectionError=thr, confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
    mask = np.zeros(len(X), bool)
    if not ok or inl is None or len(inl) < 6:
        return None, mask
    mask[inl.ravel()] = True
    return make_T(cv2.Rodrigues(rv)[0], tv_.ravel()), mask


def project_world(Xw, T_cw, K):
    Xc = Xw @ T_cw[:3, :3].T + T_cw[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = Xc[:, :2] / Xc[:, 2:] * np.diag(K)[:2] + K[:2, 2]
    return u, Xc[:, 2]


def _match_projected(Xw, Dw, pts, desc, K, shape, T_cw, radius):
    """The map points that T_cw puts in the image, each matched to a keypoint within radius pixels: map and keypoint indices."""
    u, z = project_world(Xw, T_cw, K)
    vis = np.flatnonzero((z > 0.1) & (u[:, 0] >= 0) & (u[:, 0] < shape[1]) & (u[:, 1] >= 0) & (u[:, 1] < shape[0]))
    if not len(vis):
        return vis, vis
    a, i_k = _match_near(u[vis], Dw[vis], pts, desc, radius)
    return vis[a], i_k


def track(Xw, Dw, pts, desc, oct_, K, shape, T_pred, radius=15.0, thr=2.0, rematch=False):
    """Track one frame against the local map (eq-vo-track): project the map with the predicted pose, match each
    projected point to the keypoints within radius pixels, PnP + RANSAC, then the robust Gauss-Newton refinement.
    If fewer than 30 points match by projection, match against the whole local map instead (no prior).
    rematch: the prediction chose which pairs could be found at all. From the refined pose, match the map again by
    projection and refine on the pairs within 8 px; match once more only while that raised the inliers by over a half (at
    most three matchings after the first). Of all these results and the one without rematch, the pose with the most
    inliers is returned, the later of two with as many: a matching from a better pose can lose pairs to the ratio test,
    where the window now holds two keypoints that look alike. Without rematch, a prediction off by more than radius loses
    every point it moves that far, and RANSAC agrees on what is left, which may be a wrong pose (EuRoC V2_02: 49 inliers,
    0.22 m off). A first pose of None stays None.
    Returns T_CW (or None), map indices and keypoint indices of the inliers, and the number of candidate matches of the
    first matching. With rematch also a fifth value: the number of inliers that the one matching from the prediction gave
    (0 when T_CW is None), which is what need_keyframe is to count then: matching again wins back the points that the
    prediction missed, and a rule that sees only the final count makes its keyframes later."""
    i_m, i_k = np.zeros(0, int), np.zeros(0, int)
    if T_pred is not None:
        i_m, i_k = _match_projected(Xw, Dw, pts, desc, K, shape, T_pred, radius)
    if len(i_m) < 30:
        i_m, i_k = match(Dw, desc, None, max_dist=50, ratio=0.8)
    T, inl = pnp_ransac(Xw[i_m], pts[i_k], K, thr)
    if T is None:
        return (None, i_m[:0], i_k[:0], len(i_m), 0) if rematch else (None, i_m[:0], i_k[:0], len(i_m))
    sig = 1.2 ** oct_

    def error(a, b, T):
        return np.linalg.norm(PnP(Xw[a], pts[b], K, sig[b]).residual(T), axis=1)
    n_m = len(i_m)
    T, _ = refine_pose(T, Xw[i_m[inl]], pts[i_k[inl]], K, sig[i_k[inl]])
    keep = error(i_m, i_k, T) < thr
    best = T, i_m[keep], i_k[keep]
    if not rematch:
        return (*best, n_m)
    n_one, n = len(best[1]), inl.sum()
    for _ in range(3):
        i_m, i_k = _match_projected(Xw, Dw, pts, desc, K, shape, T, radius)
        use = error(i_m, i_k, T) < 8.0
        if use.sum() < 6:
            break
        T, _ = refine_pose(T, Xw[i_m[use]], pts[i_k[use]], K, sig[i_k[use]], iters=3)
        keep = error(i_m, i_k, T) < thr
        if keep.sum() >= len(best[1]):                        # never fewer inliers than what there was before
            best = T, i_m[keep], i_k[keep]
        before, n = n, keep.sum()
        if n <= 1.5 * before:                                  # not much new was found: the first matching had most
            break
    return (*best, n_m, n_one)


# ---------------------------------------------------------------- keyframes and the map

def need_keyframe(rule, n_inl, n_ref, since, b_over_z=np.inf):
    """eq-vo-keyframe. rule: 'every' (each frame), ('ratio', tau) (inliers below tau times those of the first frame
    tracked against the current keyframe, ORB-SLAM's rule with tau = 0.9), ('every_n', n) (a fixed frame count).
    For a single camera b_over_z (baseline to the last keyframe over the median depth of the tracked points) must
    first reach 0.02 (eq-vo-parallax): below it a new keyframe could triangulate little. Then a frame with fewer than
    50 inliers is always a keyframe."""
    if isinstance(rule, str):
        one_of("rule", rule, ("every",))
    else:
        one_of("rule's kind", rule[0], ("ratio", "every_n"))
    if b_over_z < 0.02:
        return False
    if n_inl < 50:
        return True
    if rule == "every":
        return True
    kind, p = rule
    return n_inl < p * n_ref if kind == "ratio" else since >= p


class LocalMap:
    """World points with descriptors and the keyframe that created them; local() is the set created by the last
    n keyframes (the window the tracker searches, Handbook's temporal criterion)."""

    def __init__(self, n_local=10):
        self.X, self.D, self.kf, self.n_local = np.zeros((0, 3)), np.zeros((0, 32), np.uint8), np.zeros(0, int), n_local

    def add(self, X, D, kf):
        self.X, self.D = np.r_[self.X, X], np.r_[self.D, D]
        self.kf = np.r_[self.kf, np.full(len(X), kf)]

    def local(self, kf_now):
        return np.flatnonzero(self.kf > kf_now - self.n_local)


# ---------------------------------------------------------------- stereo odometry

def stereo_vo(frames, K, b, rule=("ratio", 0.7), n=2000, n_local=30, max_depth=None, row_offset=None, trace=None,
              log=None):
    """Stereo VO over an iterable of rectified (left, right) uint8 images. The first frame is the origin and
    initialises the map from its stereo matches (eq-depth-disparity). Every later frame: constant-velocity
    prediction, track(), keyframe rule; a keyframe adds the stereo points of its keypoints that no map point claimed.
    A frame that cannot be tracked takes the prediction, the velocity is reset, and the frame becomes a keyframe
    (counted as lost).
    max_depth None keeps every disparity of at least 1 px (f b). row_offset None measures it on the first pair.
    trace (a list) receives the pixels of each frame's inliers, for drawing. Returns T_WC (N, 4, 4) and per-frame statistics (dict of arrays)."""
    f = K[0, 0]
    max_depth = f * b if max_depth is None else max_depth
    M = LocalMap(n_local)
    poses, st = [], {k: [] for k in ("inliers", "matches", "keyframe", "lost", "stereo")}
    T_cw, v, n_kf, n_ref, since = np.eye(4), np.eye(4), 0, None, 0
    for i, (imL, imR) in enumerate(frames):
        pts, desc, oc = orb_features(imL, n)
        lost, used, n_inl, n_m = False, np.zeros(len(pts), bool), 0, 0
        if i > 0:
            loc = M.local(n_kf)
            T_pred = v @ T_cw
            T, im, ik, n_m = track(M.X[loc], M.D[loc], pts, desc, oc, K, imL.shape, T_pred)
            if T is None or len(im) < 30:
                T, lost = T_pred, True
            else:
                used[ik], n_inl = True, len(im)
                M.D[loc[im]] = desc[ik]                     # a tracked point keeps its latest descriptor
            # a lost frame takes the prediction once; after it the velocity is set to zero, because repeated
            # extrapolation of a velocity from a failing tracker diverged (EuRoC V2_01 landing, first prototype)
            v, T_cw = (np.eye(4) if lost else T @ inv_T(T_cw)), T
            since += 1
            if n_ref is None:
                n_ref = n_inl
        kf = i == 0 or lost or need_keyframe(rule, n_inl, n_ref, since)
        n_st = 0
        if kf:
            if row_offset is None:
                row_offset = stereo_row_offset(imL, imR, n)
            iL, z, _ = stereo(pts, desc, imL, imR, f, b, n, max_depth, row_offset)
            new = ~used[iL]
            Xw = (inv_T(T_cw) @ np.c_[backproject(pts[iL[new]], z[new], K), np.ones(new.sum())].T).T[:, :3]
            n_kf += 1
            M.add(Xw, desc[iL[new]], n_kf)
            n_ref, since, n_st = None, 0, len(iL)
        poses.append(inv_T(T_cw))
        if trace is not None:
            trace.append(pts[used].astype(np.float32))
        for k, x in zip(st, (n_inl, n_m, kf, lost, n_st)):
            st[k].append(x)
        if log and i % 500 == 0:
            log(f"frame {i}: {n_inl} inliers, {n_kf} keyframes, {sum(st['lost'])} lost")
    st["row_offset"] = row_offset
    return np.array(poses), {k: np.array(x) for k, x in st.items()}


# ---------------------------------------------------------------- monocular initialisation and odometry

def two_view_init(u1, u2, K, rh_max=0.45):
    """Monocular initialisation from matched pixels of two frames (chapter 09). Both models are fitted with RANSAC
    (OpenCV's five-point E and its homography); ORB-SLAM's score R_H = S_H / (S_H + S_F) (eq-rh, chapter 09) chooses:
    H when R_H > rh_max, else E. The pose is T_12 (frame 2 into frame 1) with |t| = 1. Returns T_12, the inlier mask
    of the chosen model, R_H and the model's name. T_12 is None when no homography decomposition is a clear winner."""
    x1, x2 = ((u - K[:2, 2]) / [K[0, 0], K[1, 1]] for u in (u1, u2))
    E, mE = cv2.findEssentialMat(x2, x1, np.eye(3), cv2.RANSAC, 0.999, 1.0 / K[0, 0])
    H, mH = cv2.findHomography(u1, u2, cv2.RANSAC, 2.0)
    if E is None or E.shape != (3, 3) or H is None:
        return None, None, np.nan, ""
    F = np.linalg.inv(K).T @ E @ np.linalg.inv(K)       # findEssentialMat(x2, x1): x1^T E x2 = 0, the course's order
    rh = tv.orb_scores(H, F, u1, u2)[2]
    if rh > rh_max:                                                          # planar or rotating: decompose H
        _, Rs, ts, _ = cv2.decomposeHomographyMat(np.linalg.inv(H), K)       # H^-1 maps image 2 to image 1
        inl = mH.ravel() > 0
        good = []                  # points in front of both cameras with a reprojection error below 2 px
        for R, t in zip(Rs, ts):
            T = make_T(R, t.ravel() / max(np.linalg.norm(t), 1e-12))
            good.append((int(triangulate_pair(np.eye(4), T, u1[inl], u2[inl], K, 0.0)[1].sum()), T))
        good.sort(key=lambda g: -g[0])
        # a plane seen from two views has two decompositions that explain it equally well (the twofold ambiguity):
        # without a clear winner, do not initialise (ORB-SLAM3's TwoViewReconstruction: second best < 0.75 best)
        if len(good) > 1 and good[1][0] >= 0.75 * good[0][0]:
            return None, inl, rh, "H"
        return good[0][1], inl, rh, "H"
    _, R, t, mP = cv2.recoverPose(E, x2, x1, np.eye(3), mask=mE.copy())
    return make_T(R, t.ravel()), mP.ravel() > 0, rh, "E"


def epipolar_mask(F, u1, u2, thr=2.0):
    """Candidate pairs for guided matching: (N1, N2) uint8, 1 where u1 lies within thr px of the epipolar line of u2
    (u1^T F u2 = 0)."""
    l = np.c_[u2, np.ones(len(u2))] @ F.T                                   # lines in image 1, (N2, 3)
    l = (l / np.hypot(l[:, 0], l[:, 1])[:, None]).astype(np.float32)
    d = np.abs(u1.astype(np.float32) @ l[:, :2].T + l[:, 2])
    return (d < thr).view(np.uint8)


def triangulate_pair(T_w1, T_w2, u1, u2, K, min_parallax_deg=1.0, max_err=2.0):
    """Points seen by two posed frames: linear triangulation (eq-tri-linear) kept when in front of both, with a
    parallax angle of at least min_parallax_deg and a reprojection error below max_err px in both. World points
    and the mask of kept matches."""
    T12 = inv_T(T_w1) @ T_w2
    x1, x2 = ((u - K[:2, 2]) / [K[0, 0], K[1, 1]] for u in (u1, u2))
    X1 = tv.triangulate_linear(T12, x1, x2)
    z1, z2 = tv.depths(T12, X1)
    r1, r2 = X1, X1 - T12[:3, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (r1 * r2).sum(1) / np.linalg.norm(r1, axis=1) / np.linalg.norm(r2, axis=1)
        e1 = np.linalg.norm(X1[:, :2] / X1[:, 2:] - x1, axis=1) * K[0, 0]
        X2 = (X1 - T12[:3, 3]) @ T12[:3, :3]
        e2 = np.linalg.norm(X2[:, :2] / X2[:, 2:] - x2, axis=1) * K[0, 0]
    ok = (z1 > 0) & (z2 > 0) & (cos < np.cos(np.radians(min_parallax_deg))) & (e1 < max_err) & (e2 < max_err)
    return (X1 @ T_w1[:3, :3].T + T_w1[:3, 3])[ok], ok


def mono_vo(frames, K, rule=("ratio", 0.7), n=2000, n_local=30, min_flow=0.0, min_parallax_deg=1.0, log=None):
    """Monocular VO over an iterable of uint8 images. Initialisation pairs the first frame of a segment with each
    later frame until the median match moves min_flow px, then calls two_view_init and triangulate_pair; |t| = 1
    fixes the segment's unit of length. Tracking is stereo_vo's; a keyframe triangulates its unclaimed keypoints
    against the previous keyframe with the known poses (epipolar distance below 2 px). A frame that cannot be tracked
    ends the segment and the next frames initialise a new one, with a new, unrelated scale.
    Returns T_WC (N, 4, 4) with NaN where no pose exists, the segment id per frame (-1 none) and statistics."""
    poses, seg, st = [], [], {k: [] for k in ("inliers", "keyframe", "rh", "b_over_z")}
    state, n_seg, ref = "init", -1, None

    def none(rh=np.nan):
        poses.append(np.full((4, 4), np.nan)); seg.append(-1)
        for k, x in zip(st, (0, False, rh, np.nan)):
            st[k].append(x)

    for i, img in enumerate(frames):
        pts, desc, oc = orb_features(img, n)
        rh, kf, n_inl, boz = np.nan, False, 0, np.nan
        if state == "init":
            if ref is None:
                ref = (i, pts, desc)
                none()
                continue
            a, c = match(ref[2], desc, None, max_dist=50, ratio=0.8)
            ok_init = False
            if len(a) >= 100 and np.median(np.linalg.norm(ref[1][a] - pts[c], axis=1)) >= min_flow:
                T12, inl, rh, model = two_view_init(ref[1][a], pts[c], K)
                if T12 is not None:
                    Xw, okt = triangulate_pair(np.eye(4), T12, ref[1][a][inl], pts[c][inl], K, min_parallax_deg)
                    ok_init = okt.sum() >= 100
            if not ok_init:
                if i - ref[0] > 30:                                           # no parallax or no consensus: restart
                    ref = (i, pts, desc)
                none(rh)
                continue
            n_seg += 1
            M, n_kf = LocalMap(n_local), 1
            M.add(Xw, ref[2][a][inl][okt], n_kf)
            j0 = len(poses) - (i - ref[0])
            poses[j0], seg[j0] = np.eye(4), n_seg                            # the segment's first frame is its origin
            T_cw, v = inv_T(T12), np.eye(4)
            kf_prev = (T12, pts, desc)
            state, n_ref, since, kf, n_inl, ref = "track", None, 0, True, int(okt.sum()), None
        else:
            loc = M.local(n_kf)
            T, im, ik, _ = track(M.X[loc], M.D[loc], pts, desc, oc, K, img.shape, v @ T_cw)
            if T is None or len(im) < 30:
                state, ref = "init", (i, pts, desc)
                none()
                continue
            v, T_cw, n_inl, since = T @ inv_T(T_cw), T, len(im), since + 1
            M.D[loc[im]] = desc[ik]
            n_ref = n_inl if n_ref is None else n_ref
            Xc = M.X[loc][im] @ T_cw[:3, :3].T + T_cw[:3, 3]
            T_wc = inv_T(T_cw)
            boz = np.linalg.norm(T_wc[:3, 3] - kf_prev[0][:3, 3]) / np.median(Xc[:, 2])
            kf = need_keyframe(rule, n_inl, n_ref, since, boz)
            if kf:
                free = np.ones(len(pts), bool); free[ik] = False
                fk = np.flatnonzero(free)
                F = fundamental(inv_T(kf_prev[0]) @ T_wc, K, K)                 # u_prev^T F u_cur = 0
                a, c = match(kf_prev[2], desc[fk], epipolar_mask(F, kf_prev[1], pts[fk]), max_dist=64, ratio=0.9)
                Xw, okt = triangulate_pair(kf_prev[0], T_wc, kf_prev[1][a], pts[fk[c]], K, min_parallax_deg)
                n_kf += 1
                M.add(Xw, desc[fk[c]][okt], n_kf)
                kf_prev, n_ref, since = (T_wc, pts, desc), None, 0
        poses.append(inv_T(T_cw)); seg.append(n_seg)
        for k, x in zip(st, (n_inl, kf, rh, boz)):
            st[k].append(x)
        if log and i % 500 == 0:
            log(f"frame {i}: segment {n_seg}, {n_inl} inliers")
    return np.array(poses), np.array(seg), {k: np.array(x) for k, x in st.items()}


# ---------------------------------------------------------------- stereo rectification

def stereo_rectify(left, right):
    """Rectification of a stereo pair, two io.kalibr.Camera whose lenses are both radtan or both equidistant. right.T_CC0 gives (R, T) with
    X_cam1 = R X_cam0 + T. Returns remap tables for both cameras, the rectified K and baseline b (m, negative if the second camera sits to the left),
    and T_B_rect, the rectified left camera in the body frame (T_BC R1^T).

    radtan: OpenCV's stereoRectify with alpha = 0 (only valid pixels).

    equidistant: the pinhole image has the size of the source and its principal point at the centre. Its focal length is half the width, so that it
    is 90 deg across, or the lenses' mean focal length if that is longer, so that the centre is never shrunk. The lens may see more, and the rest is
    given up: on TUM-VI rooms 1 and 2 a track is about 0.3 px off at every angle from the axis and at either focal length tried, so a wider view is a
    larger angle off, and the error of StereoInertial grew from 90 to 107 and to 127 deg across. A focal length at which a pixel would come from
    outside the source image is raised in steps of 5 % until none does, because remap fills such pixels with black and the edge of the black is a
    strong corner. A dark rim inside the source image is not in the calibration and is not looked for."""
    if left.model == right.model == "equidistant":
        return _rectify_equidistant(left, right)
    if (left.model, right.model) != ("radtan", "radtan"):
        raise ValueError(f"lens models {left.model} and {right.model}: both must be radtan or both equidistant to be rectified")
    K0, d0, K1, d1, size, T10 = left.K, left.dist, right.K, right.dist, left.size, right.T_CC0
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K0, d0, K1, d1, size, T10[:3, :3], T10[:3, 3], alpha=0)
    maps = [cv2.initUndistortRectifyMap(K, d, R, P[:3, :3], size, cv2.CV_32FC1)
            for K, d, R, P in ((K0, d0, R1, P1), (K1, d1, R2, P2))]
    return maps, P1[:3, :3], -P2[0, 3] / P2[0, 0], left.T_BC @ make_T(R1.T, np.zeros(3))


def _rectify_equidistant(left, right):
    """stereo_rectify for two equidistant lenses. Not cv2.fisheye.stereoRectify: on TUM-VI it takes a focal length of a third of the lens', which
    shrinks the centre of the image threefold. Its rotations are those of camera.rectifying_rotations."""
    from ..sensors.camera import rectify_map, rectifying_rotations
    R1, R2, b = rectifying_rotations(right.T_CC0[:3, :3], right.T_CC0[:3, 3])
    w, h = left.size
    lens = np.mean([c.K[i, i] for c in (left, right) for i in (0, 1)])
    for f in max(lens, w / 2) * 1.05 ** np.arange(30):
        K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
        maps = [rectify_map(c.K, c.dist, R, K, left.size, "equidistant") for c, R in ((left, R1), (right, R2))]
        if all(x.min() >= 0 and x.max() <= w - 1 and y.min() >= 0 and y.max() <= h - 1 for x, y in maps):
            return maps, K, b, left.T_BC @ make_T(R1.T, np.zeros(3))
    raise ValueError("no focal length gives a rectified image that lies inside both source images: is T_CC0 or a principal point wrong?")


def euroc_rectify(seq="V2_01_easy"):
    """stereo_rectify for EuRoC's cam0/cam1 pair (slightly converging), with the calibration of its sensor.yaml files."""
    from ..sensors.camera import euroc_cameras
    cams = euroc_cameras(seq)
    return stereo_rectify(cams["cam0"], cams["cam1"])
