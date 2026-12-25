"""Matching inside a window (slamfoundry.vo._match_near, _match_rows) against OpenCV's brute-force matcher with the full mask,
which is what it replaces, and against matches found by hand."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from slamfoundry import vo


def bits(*n):
    """One 32-byte descriptor per number, with that many bits set (from the first bit on)."""
    return np.packbits(np.arange(256) < np.array(n)[:, None], axis=1)


def same(got, ref):
    assert all(g.dtype == np.int64 and np.array_equal(g, r) for g, r in zip(got, ref)), (got, ref)


def test_near_by_hand():
    u2 = np.array([[10.0, 10], [13, 14], [10, 16], [40, 10], [40, 10]])
    d2 = bits(20, 10, 0, 7, 7)
    # radius 5: from (10, 10) pixel 1 is at distance 5 (in), pixel 2 at 6 (out): distances 20 and 10, 10 < 0.9 * 20
    same(vo._match_near(np.array([[10.0, 10]]), bits(0), u2, d2, 5.0), ([0], [1]))
    # from (40, 10): two equal candidates fail the ratio test, and with the test off the lower index wins
    same(vo._match_near(np.array([[40.0, 10]]), bits(0), u2, d2, 5.0), ([], []))
    same(vo._match_near(np.array([[40.0, 10]]), bits(0), u2, d2, 5.0, ratio=1.1), ([0], [3]))
    # three points want pixel 2: distances 3, 1, 1; the second one has it. A lone candidate needs no ratio test
    same(vo._match_near(np.array([[10.0, 20]] * 3), bits(3, 1, 1), u2, d2, 5.0), ([1], [2]))
    same(vo._match_near(np.array([[10.0, 20]]), bits(9), u2, d2, 5.0, max_dist=8), ([], []))


def test_rows_by_hand():
    uR = np.array([[90.0, 50], [80, 52], [80, 53], [110, 50], [20, 50]])
    # left pixel (100, 50), disparity in [5, 40]: 0 fits (10), 1 fits (20, two rows down), 2 is three rows down, 3 has a
    # negative disparity, 4 has 80
    dR = bits(30, 5, 0, 0, 0)
    same(vo._match_rows(np.array([[100.0, 50]]), bits(0), uR, dR, 5.0, 40.0, 0.0), ([0], [1]))
    same(vo._match_rows(np.array([[100.0, 50]]), bits(0), uR, dR, 5.0, 40.0, 1.0), ([0], [2]))     # rows 49 to 53
    same(vo._match_rows(np.array([[100.0, 50]]), bits(0), uR, dR, 20.0, 80.0, 0.0), ([0], [4]))    # both ends belong


@pytest.mark.parametrize("seed", range(12))
def test_equal_to_opencv_with_the_mask(seed):
    # integer pixels put many pairs on the edge of the window, and descriptors with few random bits give many ties
    rng = np.random.default_rng(seed)
    n1, n2, width = rng.integers(1, 400), rng.integers(1, 400), (32, 61, 7)[seed % 3]
    size = rng.choice([[120, 40], [1241, 376]])
    u1, u2 = (rng.uniform(0, size, (n, 2)).astype(np.float32).astype(float) for n in (n1, n2))
    if seed % 2:
        u1, u2 = u1.round(), u2.round()
    d1, d2 = (rng.integers(0, 256, (n, width), np.uint8) & (3 if seed % 4 < 2 else 255) for n in (n1, n2))
    for kw in (dict(max_dist=64, ratio=0.9), dict(max_dist=width, ratio=1.0), dict(max_dist=64, ratio=1.1)):   # 1.1 keeps ties
        for r in (0.0, 5.0, 15.0, 2000.0):
            mask = np.zeros((n1, n2), np.uint8)
            for i, near in enumerate(cKDTree(u2).query_ball_point(u1, r)):
                mask[i, near] = 1
            same(vo._match_near(u1, d1, u2, d2, r, **kw), vo.match(d1, d2, mask, **kw))
        for lo, hi, off in ((1.0, 310.25, 0.0), (0.0, 30.0, -1.0), (3.3, 60.0, 0.37), (9.0, 2.0, 0.0), (1.0, 50.0, np.nan)):
            pL, pR = u1.astype(np.float32), u2.astype(np.float32)
            disp = pL[:, None, 0] - pR[None, :, 0]
            mask = (np.abs(pR[None, :, 1] - pL[:, None, 1] - off) <= 2) & (disp >= lo) & (disp <= hi)
            same(vo._match_rows(u1, d1, u2, d2, lo, hi, off, **kw), vo.match(d1, d2, mask.view(np.uint8), **kw))


def test_empty_and_strided():
    rng = np.random.default_rng(0)
    u, d = rng.uniform(0, 100, (50, 2)), rng.integers(0, 256, (50, 32), np.uint8)
    for a, b in ((0, 50), (50, 0), (0, 0)):
        for got in (vo._match_near(u[:a], d[:a], u[:b], d[:b], 9.0), vo._match_rows(u[:a], d[:a], u[:b], d[:b], 1.0, 9.0, 0.0)):
            same(got, ([], []))
    same(vo._match_near(u[::2], d[::2], u[::-1], d[::-1], 9.0), (np.arange(25), 49 - 2 * np.arange(25)))
    same(vo._match_near(u + 1e4, d, u - 1e4, d, 9.0), ([], []))
