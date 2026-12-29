"""Features and matching (chapter 08): corner responses from the structure tensor, the FAST segment test, the
intensity-centroid orientation, a Hamming matcher with the ratio test, Lucas-Kanade tracking as Gauss-Newton, and
match labels from known epipolar geometry.

Conventions: images are 2D uint8 arrays, pixel (u, v) = (column, row) with integer values at pixel centres, as in
OpenCV. Angles of keypoints are in degrees, measured from +u towards +v (clockwise on screen), as cv2.KeyPoint.angle.
T_12 maps camera-2 coordinates into camera 1 (chapter 01): X_1 = R X_2 + t.
"""
import numpy as np
from scipy import ndimage

from .. import _native

# ---------------------------------------------------------------- corner responses

_D, _S = np.array([-1.0, 0.0, 1.0]), np.array([1.0, 2.0, 1.0])


def gradients(img):
    """Sobel derivatives divided by 8, so a ramp of slope 1 grey level per pixel gives 1. Borders are reflected
    without repeating the edge pixel, OpenCV's BORDER_REFLECT_101 (scipy's "mirror")."""
    I = np.asarray(img, float)
    gx = ndimage.correlate1d(ndimage.correlate1d(I, _D, 1, mode="mirror"), _S, 0, mode="mirror") / 8
    gy = ndimage.correlate1d(ndimage.correlate1d(I, _D, 0, mode="mirror"), _S, 1, mode="mirror") / 8
    return gx, gy


def structure_tensor(img, block=3):
    """eq-structure-tensor: sums of gx^2, gx gy and gy^2 over a block x block window around each pixel (unweighted).
    Units: grey levels^2 per pixel^2. OpenCV's cornerMinEigenVal on 8-bit images equals min_eig of this times
    OPENCV_SCALE(block); cornerHarris equals harris() times OPENCV_SCALE(block)^2."""
    gx, gy = gradients(img)
    box = lambda a: ndimage.uniform_filter(a, block, mode="mirror") * block * block
    return box(gx * gx), box(gx * gy), box(gy * gy)


def OPENCV_SCALE(block):
    """OpenCV scales its 3x3 Sobel by 1 / (4 block) and 8-bit input by 1 / 255: derivative = 2 g / (block 255)."""
    return 4.0 / (block * block * 255.0 ** 2)


def min_eig(A, B, C):
    """eq-min-eig: the smaller eigenvalue of [[A, B], [B, C]] (Shi and Tomasi's criterion)."""
    return (A + C) / 2 - np.sqrt(((A - C) / 2) ** 2 + B * B)


def harris(A, B, C, k=0.04):
    """eq-harris: det - k trace^2 of [[A, B], [B, C]]."""
    return A * C - B * B - k * (A + C) ** 2


def shi_tomasi(img, n=2000, quality=0.01, min_dist=7.0, block=3):
    """Corners by the smaller eigenvalue, selected as OpenCV's goodFeaturesToTrack does: responses at or below
    quality x the best are dropped, the rest must be 3x3 local maxima (image border excluded), then the strongest are
    kept greedily, each at least min_dist from those already kept. Returns (N, 2) pixels (u, v) and responses."""
    e = min_eig(*structure_tensor(img, block))
    e = np.where(e > quality * e.max(), e, 0.0)
    peak = (e > 0) & (e == ndimage.maximum_filter(e, 3, mode="nearest"))
    peak[[0, -1], :] = peak[:, [0, -1]] = False
    v, u = np.nonzero(peak)
    val = e[v, u]
    order = np.lexsort((-(v * e.shape[1] + u), -val))            # strongest first; ties: later pixel first, as OpenCV
    keep, cells, c = [], {}, max(min_dist, 1.0)
    for i in order:
        gu, gv = int(u[i] // c), int(v[i] // c)
        near = [j for a in (-1, 0, 1) for b in (-1, 0, 1) for j in cells.get((gu + a, gv + b), ())]
        if all((u[j] - u[i]) ** 2 + (v[j] - v[i]) ** 2 >= min_dist ** 2 for j in near):
            keep.append(i)
            cells.setdefault((gu, gv), []).append(i)
            if len(keep) == n:
                break
    keep = np.array(keep, int)
    return np.c_[u[keep], v[keep]].astype(float), val[keep]


# ---------------------------------------------------------------- FAST and orientation

# The 16 pixels of a Bresenham circle of radius 3, (du, dv), clockwise on screen from the top (Rosten and Drummond)
CIRCLE = np.array([(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
                   (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)])


def fast_mask(img, t=20, n=9):
    """eq-fast: the segment test without non-maximum suppression. True where at least n contiguous circle pixels are
    all brighter than I_p + t or all darker than I_p - t. Pixels within 3 of the border are False."""
    I = np.asarray(img, np.int16)
    H, W = I.shape
    c = I[3:H - 3, 3:W - 3]
    ring = np.stack([I[3 + dv:H - 3 + dv, 3 + du:W - 3 + du] for du, dv in CIRCLE])
    out = np.zeros((H, W), bool)
    for sign in (1, -1):
        hit = (sign * (ring - c) > t).astype(np.int16)
        cs = np.concatenate([np.zeros((1,) + c.shape, np.int16), np.cumsum(np.concatenate([hit, hit[:n - 1]]), 0)])
        out[3:H - 3, 3:W - 3] |= ((cs[n:n + 16] - cs[:16]) == n).any(0)   # any arc of n, wrapping around
    return out


def _umax(r):
    """Half-widths of OpenCV's circular patch, made symmetric in u and v (features2d/src/orb.cpp)."""
    vmax, vmin = int(np.floor(r * np.sqrt(2) / 2 + 1)), int(np.ceil(r * np.sqrt(2) / 2))
    um = np.zeros(r + 2, int)
    um[:vmax + 1] = [int(np.round(np.sqrt(r * r - v * v))) for v in range(vmax + 1)]
    v0 = 0
    for v in range(r, vmin - 1, -1):
        while um[v0] == um[v0 + 1]:
            v0 += 1
        um[v] = v0
        v0 += 1
    return um[:r + 1]


def ic_angle(img, pts, r=15, swap=False):
    """eq-ic-angle: orientation atan2(m01, m10) of the intensity centroid over a disc of radius r around each
    integer pixel, in degrees in [0, 360). swap=True reproduces the moment names exchanged, as in the listing
    printed in Gao and Zhang (pdf p. 155), which gives 90 deg minus the angle."""
    um = _umax(r)
    du = np.concatenate([np.arange(-um[abs(v)], um[abs(v)] + 1) for v in range(-r, r + 1)])
    dv = np.concatenate([np.full(2 * um[abs(v)] + 1, v) for v in range(-r, r + 1)])
    p = np.round(np.asarray(pts, float)).astype(int)
    vals = np.asarray(img, float)[p[:, 1, None] + dv, p[:, 0, None] + du]
    m10, m01 = vals @ du, vals @ dv
    if swap:
        m10, m01 = m01, m10
    return np.degrees(np.arctan2(m01, m10)) % 360


def grid_select(pts, response, shape, n, cell=40):
    """Spread keypoints over the image: rank them within cells of cell x cell pixels, then keep the best of every
    cell, then the second best of every cell, and so on until n are kept. Returns the indices kept."""
    pts, response = np.asarray(pts, float), np.asarray(response, float)
    ci = (pts[:, 1] // cell).astype(int) * (shape[1] // cell + 1) + (pts[:, 0] // cell).astype(int)
    order = np.lexsort((-response, ci))
    first = np.r_[0, np.flatnonzero(np.diff(ci[order])) + 1]
    rank = np.empty(len(pts), int)
    rank[order] = np.arange(len(pts)) - np.repeat(first, np.diff(np.r_[first, len(pts)]))
    return np.lexsort((-response, rank))[:n]


# ---------------------------------------------------------------- matching

POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.int32)


def _popcount64(x):
    """Number of set bits in each element of a uint64 array: sums over 2, 4 and 8 bits, then a product that adds the
    eight bytes (NumPy 2's bitwise_count)."""
    c1, c2, c4 = np.uint64(0x5555555555555555), np.uint64(0x3333333333333333), np.uint64(0x0F0F0F0F0F0F0F0F)
    x = x - ((x >> np.uint64(1)) & c1)
    x = (x & c2) + ((x >> np.uint64(2)) & c2)
    return (((x + (x >> np.uint64(4))) & c4) * np.uint64(0x0101010101010101)) >> np.uint64(56)


def hamming(d1, d2):
    """eq-hamming: (N1, N2) number of differing bits between rows of two uint8 descriptor arrays."""
    kernel = _native.load("features")
    if kernel is not None:
        return kernel.hamming(d1, d2)
    out = np.empty((len(d1), len(d2)), np.int32)
    for s in range(0, len(d1), 128):
        out[s:s + 128] = POPCOUNT[d1[s:s + 128, None, :] ^ d2[None, :, :]].sum(-1)
    return out


def knn(D, k=2):
    """The k nearest columns of every row of a distance matrix: indices (N, k) and distances (N, k). Of equal distances
    the lower column comes first."""
    D = np.asarray(D)
    n = D.shape[1]
    if D.dtype.kind in "iu" and D.dtype.itemsize <= 4 and k < n:       # Hamming: one integer holds (distance, column),
        key = np.partition(D.astype(np.int64) * n + np.arange(n), k - 1, axis=1)[:, :k]    # so no full sort is needed
        idx = np.sort(key, axis=1) % n
    else:
        idx = np.argsort(D, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(D, idx, 1)


_CUDA_MIN = 128, 128 * 128     # rows of d1 and pairs of rows from which the card is faster than the CPU kernel


def nearest(d1, d2, k=2):
    """knn(hamming(d1, d2), k): the k nearest descriptors of d2 for every one of d1, indices (int64) and distances
    (int32) of shape (N1, k). Of equal distances the lower row of d2 comes first. With fewer than k rows in d2, as many
    columns as d2 has rows. The (N1, N2) matrix is never held: the kernels keep the two best of each row (k <= 2), and
    the NumPy code takes 128 rows of d1 at a time."""
    if k in (1, 2) and len(d2) >= 2:
        gpu = _native.cuda("features")
        if gpu is not None and len(d1) >= _CUDA_MIN[0] and len(d1) * len(d2) >= _CUDA_MIN[1] and d1.shape[1:] == d2.shape[1:] == (32,):
            idx, dist = gpu.nearest(d1, d2)
            return idx[:, :k], dist[:, :k]
        kernel = _native.load("features")
        if kernel is not None:
            idx, dist = kernel.nearest(d1, d2)
            return idx[:, :k], dist[:, :k]
    parts = [knn(hamming(d1[s:s + 128], d2), k) for s in range(0, max(len(d1), 1), 128)]
    return tuple(np.concatenate(a) for a in zip(*parts))


def ratio_test(dist, r=0.8):
    """eq-ratio: keep a match when its nearest distance is below r times the second nearest (Lowe 2004)."""
    return dist[:, 0] < r * dist[:, 1]


def mutual(idx12, idx21):
    """Cross-check: True where the nearest neighbour of i in image 2 has i as its own nearest neighbour in image 1."""
    return idx21[idx12] == np.arange(len(idx12))


# ---------------------------------------------------------------- Lucas-Kanade tracking

def _bilinear(I, x, y):
    """Bilinear samples of I at float coordinates; coordinates are clamped to the image."""
    H, W = I.shape
    x, y = np.clip(x, 0, W - 1.001), np.clip(y, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    a, b = x - x0, y - y0
    return ((1 - a) * (1 - b) * I[y0, x0] + a * (1 - b) * I[y0, x0 + 1]
            + (1 - a) * b * I[y0 + 1, x0] + a * b * I[y0 + 1, x0 + 1])


def _scharr(I):
    """Scharr derivatives divided by 32 (grey levels per pixel), as OpenCV's Lucas-Kanade uses."""
    d, s = np.array([-1.0, 0.0, 1.0]), np.array([3.0, 10.0, 3.0])
    gx = ndimage.correlate1d(ndimage.correlate1d(I, d, 1, mode="mirror"), s, 0, mode="mirror") / 32
    gy = ndimage.correlate1d(ndimage.correlate1d(I, d, 0, mode="mirror"), s, 1, mode="mirror") / 32
    return gx, gy


bilinear, scharr = _bilinear, _scharr     # public names for other modules and chapters


def klt(I1, I2, pts, win=21, levels=3, iters=30, eps=0.01, guess=None):
    """Pyramidal Lucas-Kanade by Gauss-Newton on the photometric error (eq-klt-gn), with the Jacobian taken from the
    first image so the 2x2 normal matrix H is computed once per level (the inverse form; Gao and Zhang, pdf p. 198).
    Returns tracked pixels (N, 2), the smaller eigenvalue of H at level 0 divided by the window area, and the
    number of iterations used at level 0."""
    import cv2
    P1, P2 = [np.asarray(I1, float)], [np.asarray(I2, float)]
    for _ in range(levels):
        P1.append(cv2.pyrDown(P1[-1])); P2.append(cv2.pyrDown(P2[-1]))
    h = win // 2
    ou, ov = [a.ravel() for a in np.meshgrid(np.arange(-h, h + 1.0), np.arange(-h, h + 1.0))]
    pts = np.asarray(pts, float)
    d = np.zeros_like(pts) if guess is None else (np.asarray(guess, float) - pts) / 2 ** levels
    for L in range(levels, -1, -1):
        p = pts / 2 ** L
        gx, gy = _scharr(P1[L])
        X, Y = p[:, :1] + ou, p[:, 1:] + ov                                 # (N, win^2) window coordinates
        T, Gx, Gy = _bilinear(P1[L], X, Y), _bilinear(gx, X, Y), _bilinear(gy, X, Y)
        H = np.stack([np.stack([(Gx * Gx).sum(1), (Gx * Gy).sum(1)], -1),
                      np.stack([(Gx * Gy).sum(1), (Gy * Gy).sum(1)], -1)], 1)
        Hinv = np.linalg.pinv(H)
        active = np.ones(len(p), bool)
        n_it = np.zeros(len(p), int)
        for _ in range(iters):
            if not active.any():
                break
            a = np.flatnonzero(active)
            r = _bilinear(P2[L], X[a] + d[a, :1], Y[a] + d[a, 1:]) - T[a]       # residual I2(x + d) - I1(x)
            b = np.stack([(r * Gx[a]).sum(1), (r * Gy[a]).sum(1)], -1)
            step = -np.einsum("nij,nj->ni", Hinv[a], b)                        # Gauss-Newton: H step = -J^T r
            d[a] += step
            n_it[a] += 1
            active[a] = np.hypot(step[:, 0], step[:, 1]) >= eps
        if L > 0:
            d *= 2
    lam = min_eig(H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]) / win ** 2
    return pts + d, lam, n_it


def track(I1, I2, pts, win=21, levels=3, fb=1.0):
    """OpenCV's pyramidal Lucas-Kanade forward, then backward from the result: a point is kept when both directions
    succeed and the backward track returns within fb pixels of where it started."""
    import cv2
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01)
    p0 = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(I1, I2, p0, None, winSize=(win, win), maxLevel=levels, criteria=crit)
    pb, s2, _ = cv2.calcOpticalFlowPyrLK(I2, I1, p1, None, winSize=(win, win), maxLevel=levels, criteria=crit)
    ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm((pb - p0)[:, 0], axis=1) < fb)
    return p1[:, 0].astype(float), ok


# ---------------------------------------------------------------- labels from known geometry

def fundamental(T_12, K1, K2):
    """eq-essential: F with u1^T F u2 = 0 for undistorted pixels, from the motion X_1 = R X_2 + t. The translation is
    normalised: only its direction enters the epipolar constraint."""
    from ..core.pose import hat
    R, t = T_12[:3, :3], T_12[:3, 3]
    E = hat(t / np.linalg.norm(t)) @ R
    return np.linalg.inv(K1).T @ E @ np.linalg.inv(K2)


def epipolar_distance(F, u1, u2):
    """eq-epi-dist: the larger of the two point-to-epipolar-line distances, in pixels, for (N, 2) pixel pairs."""
    h1, h2 = np.c_[u1, np.ones(len(u1))], np.c_[u2, np.ones(len(u2))]
    l1, l2 = h2 @ F.T, h1 @ F                                            # line in image 1, line in image 2
    s = np.abs((h1 * l1).sum(1))
    return np.maximum(s / np.hypot(l1[:, 0], l1[:, 1]), s / np.hypot(l2[:, 0], l2[:, 1]))


def euroc_camera_poses(seq="V2_01_easy", cam="cam0"):
    """Camera poses T_RC at the camera's image times: ground-truth body poses interpolated (slerp for rotation,
    linear for position) and composed with T_BC from <cam>/sensor.yaml. Returns times (s), image paths, T_RC
    (N, 4, 4) and a mask of images inside the ground-truth time span."""
    from scipy.spatial.transform import Rotation, Slerp
    from ..io.datasets import yaml_T as _yaml_T, euroc_dir, euroc_groundtruth
    d = euroc_dir(seq) / cam
    rows = [l.split(",") for l in (d / "data.csv").read_text().splitlines() if l and not l.startswith("#")]
    t = np.array([int(r[0]) for r in rows]) * 1e-9
    files = [d / "data" / r[1].strip() for r in rows]
    tg, Tg, _ = euroc_groundtruth(seq)
    ok = (t >= tg[0]) & (t <= tg[-1])
    tc = np.clip(t, tg[0], tg[-1])
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = Slerp(tg, Rotation.from_matrix(Tg[:, :3, :3]))(tc).as_matrix()
    T[:, :3, 3] = np.stack([np.interp(tc, tg, Tg[:, k, 3]) for k in range(3)], 1)
    return t, files, T @ _yaml_T(d / "sensor.yaml"), ok
