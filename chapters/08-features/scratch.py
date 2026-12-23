"""Chapter 08 from scratch: Harris corners, an angle, a binary descriptor
and a matcher, on drawn images. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2  # only to check our answers
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

H, W = 240, 320  # image size
MARGIN = 22  # no keypoint this near the edge: patches must fit
# 256 pairs of points (256, 2, 2), drawn once, from the 31 x 31 patch
PATTERN = np.random.default_rng(0).normal(0, 6, (256, 2, 2)).clip(-13, 13)


def harris(I, s=1.5, k=0.04):
    """R = det M - k trace(M)^2 at every pixel, M smoothed over s px."""
    Iv, Iu = np.gradient(gaussian_filter(I, 1.0))
    A, B, C = (gaussian_filter(p, s) for p in (Iu * Iu, Iu * Iv, Iv * Iv))
    return A * C - B * B - k * (A + C) ** 2


def corners(I, n=300, radius=8):
    """The n strongest corners as (u, v), one per neighbourhood."""
    R = harris(I)
    top = (R == maximum_filter(R, 2 * radius + 1)) & (R > 1e-4 * R.max())
    top[:MARGIN] = top[-MARGIN:] = False
    top[:, :MARGIN] = top[:, -MARGIN:] = False
    v, u = np.nonzero(top)
    best = np.argsort(-R[v, u])[:n]
    return np.c_[u, v][best]


def angles(I, kp, r=15):
    """Direction from each keypoint to the centroid of brightness."""
    v, u = np.mgrid[-r : r + 1, -r : r + 1].reshape(2, -1)
    disc = u * u + v * v <= (r + 0.5) ** 2
    u, v = u[disc], v[disc]
    patch = I[kp[:, 1:] + v, kp[:, :1] + u]  # (n, pixels in the disc)
    return np.arctan2(patch @ v, patch @ u)


def describe(I, kp, theta, pattern=PATTERN):
    """(n, 32) bytes: 256 comparisons of the smoothed image, at the
    pattern turned by each keypoint's theta."""
    S = gaussian_filter(I, 2.0)
    c, s = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    u = c * pattern[..., 0] - s * pattern[..., 1]
    v = s * pattern[..., 0] + c * pattern[..., 1]
    u = np.rint(u).astype(int) + kp[:, :1, None]
    v = np.rint(v).astype(int) + kp[:, 1:, None]
    g = S[v, u]  # (n, 256, 2)
    return np.packbits(g[..., 0] < g[..., 1], axis=1)


def choose(X, n=256):
    """n columns of the bits X (samples, candidates): those with a mean
    near 1/2 first, skipping what correlates with a column we have."""
    Z = X - X.mean(0)
    Z /= np.linalg.norm(Z, axis=0) + 1e-9
    C = np.abs(Z.T @ Z)
    order = np.argsort(np.abs(X.mean(0) - 0.5))
    for limit in np.arange(0.1, 1.05, 0.05):  # raised until n are found
        kept = []
        for j in order:
            if C[j, kept].max(initial=0) < limit:
                kept.append(j)
                if len(kept) == n:
                    return kept


def learn(images, candidates=2048):
    """A pattern for steered descriptors, chosen on other images."""
    rng = np.random.default_rng(1)
    all_ = rng.normal(0, 6, (candidates, 2, 2)).clip(-13, 13)
    d = [describe(I, k, angles(I, k), all_) for I in images
         for k in [corners(I)]]
    return all_[choose(np.unpackbits(np.concatenate(d), axis=1))]


def hamming(a, b):
    """All distances (n, m) between descriptors of n and m keypoints."""
    a, b = (np.unpackbits(x, axis=1).astype(np.float32) for x in (a, b))
    return np.rint(a @ (1 - b).T + (1 - a) @ b.T).astype(int)


def clear(D, ratio):
    """For every row its nearest column, and whether it beats the second
    nearest by the ratio."""
    first, second = np.partition(D, 1, axis=1)[:, :2].T
    return D.argmin(1), first < ratio * second


def match(D, ratio=0.8, mutual=True, both_ways=False):
    """Pairs (m, 2) of rows and columns."""
    j, ok = clear(D, ratio)
    back, ok_back = clear(D.T, ratio)
    i = np.arange(len(D))
    if mutual or both_ways:
        ok = ok & (back[j] == i)
    if both_ways:
        ok = ok & ok_back[j]
    return np.c_[i, j][ok]


def far(kp1, kp2, shift, radius=15):
    """(n, m): is the pair further than radius from where a prediction of
    the motion puts it? Add 256 bits to those distances."""
    off = kp1[:, None] + shift - kp2[None]
    return np.linalg.norm(off, axis=2) > radius


def boxes(seed, n=150, size=(-60, 380)):
    """n boxes (x0, y0, x1, y1, grey) that cover each other."""
    rng = np.random.default_rng(seed)
    p, s = rng.uniform(*size, (n, 2)), rng.uniform(6, 40, (n, 2))
    return np.c_[p, p + s, rng.uniform(20, 235, n)]


def twins(seed):
    """Boxes in which one window, 100 px wide, appears twice, 150 px
    apart."""
    w = boxes(seed + 1, 40, (0, 100))
    w = np.r_[[[0, 0, 100, 100, 128]], w]
    w[:, :4] = w[:, :4].clip(0, 100) + [20, 70, 20, 70]
    return np.r_[boxes(seed, 300, (-250, 550)), w, w + [150, 0, 150, 0, 0]]


def warp(p, deg, shift):
    """World points (n, 2) to pixels: a turn about the centre, a shift."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    mid = np.array([W / 2, H / 2])
    return (p - mid) @ np.array([[c, s], [-s, c]]) + mid + shift


def draw(world, deg=0, shift=(0, 0), seed=0):
    """The image of the boxes, 4 samples per pixel, noise of 3 levels."""
    I = np.zeros((H, W))
    v, u = np.mgrid[:H, :W].reshape(2, -1)
    for du, dv in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        p = np.c_[u + du / 4, v + dv / 4] - shift
        x, y = warp(p, -deg, 0).T
        g = np.full(H * W, 128.0)
        for x0, y0, x1, y1, grey in world:
            g[(x0 <= x) & (x < x1) & (y0 <= y) & (y < y1)] = grey
        I += g.reshape(H, W) / 4
    return I + np.random.default_rng(seed).normal(0, 3, I.shape)


def features(I, steer=True, pattern=PATTERN):
    kp = corners(I)
    return kp, describe(I, kp, angles(I, kp) * steer, pattern)


def score(kp1, kp2, pairs, deg, shift):
    """How many pairs are right: within 2 px of where the point went."""
    off = warp(kp1[pairs[:, 0]], deg, shift) - kp2[pairs[:, 1]]
    return int((np.linalg.norm(off, axis=1) < 2).sum())


def test_corners_of_a_square():
    # a bright and a faint box on a grey ground; edges are not corners
    I = draw([[100, 80, 220, 160, 230], [40, 180, 80, 200, 160]])
    want = [[100, 80], [100, 160], [220, 80], [220, 160]]
    kp = sorted(corners(I, 4).tolist())
    np.testing.assert_allclose(kp, want, atol=1.5)
    assert len(corners(I)) == 8
    R = harris(I)
    assert R[120, 100] < 0 < R[80, 100]


def test_angle_by_hand():
    # the patch of KITTI 00 worked out in the text, without its corners
    I = np.array([[0, 73, 72, 83, 0], [185, 93, 165, 238, 146],
                  [199, 182, 255, 255, 158], [223, 252, 255, 255, 127],
                  [0, 238, 185, 102, 0]])
    mid = np.array([[2, 2]])
    a = [angles(J, mid, 2)[0] for J in (I, np.rot90(I))]
    np.testing.assert_allclose(np.degrees(a), [106.30, 16.30], atol=0.01)


def test_descriptor_turns_with_the_image():
    # np.rot90 moves whole pixels, so nothing is interpolated
    I = draw(boxes(1))
    kp = corners(I)
    turned = np.c_[kp[:, 1], W - 1 - kp[:, 0]]
    a = describe(I, kp, angles(I, kp))
    J = np.rot90(I)
    b = describe(J, turned, angles(J, turned))
    assert (hamming(a, b).diagonal() <= 2).mean() > 0.95


def test_choose():
    # column 1 repeats 0, column 2 is its opposite, column 3 is always 1
    X = np.random.default_rng(0).integers(0, 2, (500, 6))
    X[:, 1], X[:, 2], X[:, 3] = X[:, 0], 1 - X[:, 0], 1
    kept = choose(X, 3)
    assert len(set(kept) & {0, 1, 2}) == 1 and {4, 5} <= set(kept)


def test_matcher_against_opencv():
    rng = np.random.default_rng(2)
    a = rng.integers(0, 256, (200, 32), np.uint8)
    x, y, z = rng.integers(0, 256, (3, 200, 32), np.uint8)
    # some rows of a twice, some never, one bit in eight changed
    b = a[rng.integers(0, 200, 200)] ^ (x & y & z)
    D = hamming(a, b)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a, b, k=2)
    ref = np.array([[m.trainIdx, m.distance, n.distance] for m, n in pairs])
    np.testing.assert_array_equal(np.sort(D)[:, :2], ref[:, 1:])
    j, ok = clear(D, 0.8)
    np.testing.assert_array_equal(j, ref[:, 0])
    np.testing.assert_array_equal(ok, ref[:, 1] < 0.8 * ref[:, 2])
    cross = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(a, b)
    want = [[m.queryIdx, m.trainIdx] for m in cross]
    np.testing.assert_array_equal(match(D, 2.0), want)


def main():
    world, shift = boxes(0), (5, -3)
    I = draw(world)
    kp = corners(I)
    print(f"{len(kp)} corners, right / wrong matches after a turn")
    learned = learn([draw(boxes(k), seed=k) for k in range(100, 110)])
    ways = {"with angle": {}, "without": {"steer": False},
            "learned pairs": {"pattern": learned}}
    print("degrees " + "".join(f"{name:>14}" for name in ways))
    for deg in (0, 10, 20, 30, 45, 90, 180):
        J, cells = draw(world, deg, shift, seed=1), ""
        for way in ways.values():
            (p, a), (q, b) = features(I, **way), features(J, **way)
            pairs = match(hamming(a, b))
            good = score(p, q, pairs, deg, shift)
            cells += f"{good:9} / {len(pairs) - good:2}"
        print(f"{deg:7} {cells}")
    for name, way in ways.items():
        d = features(I, **way)[1]
        bits = np.median(hamming(d, d)[np.triu_indices(len(d), 1)])
        print(f"{name}: two different corners are {bits:.0f} bits apart")
    # a window exists twice, 150 px apart; the camera moves sideways
    world, seen = twins(0), {}
    for i, x in enumerate((0, 5, -150, 150)):
        seen[x] = features(draw(world, 0, (x, 0), seed=i))
    print("window seen in image 1 / 2 "
          "   ratio  + mutual  both ways  predicted")
    for name, x, y in (("both  /  both ", 0, 5),
                       ("both  /  right", 0, -150),
                       ("left  /  right", 150, -150)):
        (p, a), (q, b), cells = seen[x], seen[y], []
        for rule in ({"mutual": False}, {}, {"both_ways": True},
                     {"predict": True}):
            D = hamming(a, b)
            if rule.pop("predict", False):  # 5 px wrong
                D = D + 256 * far(p, q, (y - x + 4, 3))
            pairs = match(D, **rule)
            good = score(p, q, pairs, 0, (y - x, 0))
            cells.append(f"{good:3} / {len(pairs) - good:2}")
        print(f"{name:<24}" + "".join(f"{c:>11}" for c in cells))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
