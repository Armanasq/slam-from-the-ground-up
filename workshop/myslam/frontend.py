"""From a stereo pair to a Frame: keypoints, descriptors and the matching
column in the right image."""

from dataclasses import dataclass
import cv2
import numpy as np

SCALE = 1.2  # ORB pyramid step
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.uint8)


@dataclass
class Frame:
    uv: np.ndarray  # (n, 2) pixel in the left image
    ur: np.ndarray  # (n,) column in the right image, nan without a match
    desc: np.ndarray  # (n, 32) uint8
    # (n,) pixel standard deviation, from the pyramid level
    sigma: np.ndarray

    def z(self, i):
        """Stereo measurements (u, v, ur) of keypoints i."""
        return np.column_stack([self.uv[i], self.ur[i]])


def hamming(a, b):
    """Number of differing bits along the last axis."""
    return POPCOUNT[a ^ b].sum(-1, dtype=np.int32)


def spread(kp, shape, n, cell=40):
    """Indices of at most n keypoints, the strongest of each cell first,
    so one textured corner cannot take them all."""
    uv = np.array([k.pt for k in kp])
    response = np.array([k.response for k in kp])
    col, row = (uv // cell).astype(int).T
    cells = row * (shape[1] // cell + 1) + col
    order = np.lexsort((-response, cells))
    c = cells[order]
    # where each cell starts in the sorted list
    first = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    count = np.diff(np.r_[first, len(c)])
    rank = np.arange(len(c)) - np.repeat(first, count)
    return order[np.argsort(rank, kind="stable")[:n]]


def detect(img, n):
    orb = cv2.ORB_create(4 * n, SCALE, 8, fastThreshold=7)
    kp = orb.detect(img, None)
    if len(kp) == 0:
        return np.zeros((0, 2)), np.zeros((0, 32), np.uint8), np.zeros(0)
    kp = [kp[i] for i in spread(kp, img.shape, n)]
    kp, desc = orb.compute(img, kp)
    octave = np.array([k.octave for k in kp], float)
    return np.array([k.pt for k in kp]), desc, SCALE**octave


def refine_disparity(L, R, uv, ur, half=5, search=3):
    """Sub-pixel right column: slide an 11x11 patch by up to 3 pixels,
    then fit a parabola to the three best costs."""
    h, w = L.shape
    x, y, xr = (np.rint(a).astype(int) for a in (uv[:, 0], uv[:, 1], ur))
    m = half + search
    ok = (x >= half) & (x < w - half) & (y >= half) & (y < h - half)
    ok &= (xr >= m) & (xr < w - m)
    out = np.full(len(uv), np.nan)
    x, y, xr = x[ok], y[ok], xr[ok]
    d = np.arange(-half, half + 1)
    P = L[y[:, None, None] + d[:, None], x[:, None, None] + d].astype(float)
    s = np.arange(-search, search + 1)
    cols = (xr[:, None] + s)[:, :, None, None] + d
    Q = R[y[:, None, None, None] + d[:, None], cols].astype(float)
    # the two cameras differ in brightness
    P -= P.mean((1, 2), keepdims=True)
    Q -= Q.mean((2, 3), keepdims=True)
    # (n, 2 search + 1); squares, because a parabola is fitted
    cost = ((P[:, None] - Q) ** 2).sum((2, 3))
    k = cost.argmin(1)
    # a minimum on the border is not a minimum
    inner = (k > 0) & (k < 2 * search)
    r = np.flatnonzero(inner)
    c0, c1, c2 = cost[r, k[r] - 1], cost[r, k[r]], cost[r, k[r] + 1]
    delta = 0.5 * (c0 - c2) / np.maximum(c0 - 2 * c1 + c2, 1e-9)
    col = np.full(len(x), np.nan)
    # the patch was centred on the rounded pixel
    col[r] = xr[r] + s[k[r]] + delta + (uv[ok][r, 0] - x[r])
    out[ok] = col
    return out


def make_frame(L, R, n=2000, max_disparity=200, max_hamming=64):
    """Detect in both images and match along rows. Rectified images put a
    point on the same row in both."""
    uv, desc, sigma = detect(L, n)
    uv_r, desc_r, sigma_r = detect(R, n)
    ur = np.full(len(uv), np.nan)
    if len(uv) and len(uv_r):
        dv = np.abs(uv[:, None, 1] - uv_r[None, :, 1])
        disp = uv[:, None, 0] - uv_r[None, :, 0]
        steps = np.log(sigma[:, None] / sigma_r[None]) / np.log(SCALE)
        mask = (dv < 2 * sigma[:, None]) & (np.abs(steps) < 1.5)
        mask &= (disp > 0) & (disp < max_disparity)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        for m in matcher.match(desc, desc_r, mask.astype(np.uint8)):
            if m.distance < max_hamming:
                ur[m.queryIdx] = uv_r[m.trainIdx, 0]
        has = np.flatnonzero(~np.isnan(ur))
        ur[has] = refine_disparity(L, R, uv[has], ur[has])
        # no point is behind the camera or beyond 2 f b
        ur[~(uv[:, 0] - ur > 0.5)] = np.nan
    return Frame(uv, ur, desc, sigma)


def backproject(z, K, b):
    """Points in the camera frame from stereo measurements (u, v, ur)."""
    depth = K[0, 0] * b / (z[:, 0] - z[:, 2])
    x = (z[:, 0] - K[0, 2]) / K[0, 0] * depth
    y = (z[:, 1] - K[1, 2]) / K[1, 1] * depth
    return np.column_stack([x, y, depth])


def project(p, K, b):
    """Stereo measurement (u, v, ur) of points in the camera frame, and
    its 3x3 derivative in the point."""
    f, x, y, zi = K[0, 0], p[:, 0], p[:, 1], 1 / p[:, 2]
    fy = K[1, 1]
    u, v = f * x * zi + K[0, 2], fy * y * zi + K[1, 2]
    J = np.zeros((len(p), 3, 3))
    J[:, 0, 0] = J[:, 2, 0] = f * zi
    J[:, 1, 1] = fy * zi
    J[:, 0, 2] = -f * x * zi**2
    J[:, 1, 2] = -fy * y * zi**2
    J[:, 2, 2] = -f * (x - b) * zi**2
    return np.column_stack([u, v, u - f * b * zi]), J
