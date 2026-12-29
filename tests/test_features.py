"""Chapter 08 checks. Independent answers: hand calculations on synthetic images (a ramp, a constructed FAST corner,
a half-plane edge), bit counts by np.unpackbits, OpenCV's FAST and norm(), exact projections through a known pose,
and a Fourier shift of known size."""
import contextlib

import cv2
import numpy as np
import pytest
from scipy import ndimage
from slamfoundry import _native, features as ft, pose

rng = np.random.default_rng(8)


def test_hamming_equals_bit_count_and_opencv():
    d1 = rng.integers(0, 256, (40, 32), dtype=np.uint8)
    d2 = rng.integers(0, 256, (30, 32), dtype=np.uint8)
    D = ft.hamming(d1, d2)
    by_bits = np.unpackbits(d1[:, None, :] ^ d2[None, :, :], axis=-1).sum(-1)
    assert (D == by_bits).all()
    assert D[3, 7] == cv2.norm(d1[3], d2[7], cv2.NORM_HAMMING)


@pytest.mark.parametrize("compiled", [True, False])
def test_nearest_is_the_start_of_a_stable_sort_of_the_bit_counts(compiled):
    """300 rows, more than one block of the NumPy code; one bit set or not in each byte, so most distances repeat."""
    r = np.random.default_rng(1)
    d1, d2 = (r.integers(0, 2, (n, 32), dtype=np.uint8) for n in (300, 70))
    D = np.unpackbits(d1[:, None, :] ^ d2[None, :, :], axis=-1).sum(-1, dtype=np.int32)     # not the library's counts
    with contextlib.nullcontext() if compiled else _native.off():
        for n2 in (70, 2, 1):
            for k in (1, 2, 3):
                idx, dist = ft.nearest(d1, d2[:n2], k)
                ref = np.argsort(D[:, :n2], axis=1, kind="stable")[:, :k]
                assert np.array_equal(idx, ref) and np.array_equal(dist, np.take_along_axis(D[:, :n2], ref, 1))
                assert idx.dtype == np.int64 and dist.dtype == np.int32
        idx, dist = ft.nearest(d1[:0], d2)
        assert idx.shape == dist.shape == (0, 2)


def test_structure_tensor_of_a_ramp_by_hand():
    u, v = np.meshgrid(np.arange(40.0), np.arange(30.0))
    A, B, C = ft.structure_tensor(3 * u + 5 * v, block=5)            # gx = 3, gy = 5 away from the border
    i = (15, 20)
    assert np.allclose([A[i], B[i], C[i]], [9 * 25, 15 * 25, 25 * 25])
    assert abs(ft.min_eig(A, B, C)[i]) < 1e-9                         # a ramp is an edge: one eigenvalue is zero
    assert np.isclose(ft.harris(A, B, C)[i], -0.04 * (34 * 25) ** 2)


def test_fast_needs_n_contiguous_pixels():
    for n_bright, expected in ((9, True), (8, False)):
        img = np.full((15, 15), 100, np.uint8)
        for du, dv in ft.CIRCLE[3:3 + n_bright]:                      # an arc starting mid-circle
            img[7 + dv, 7 + du] = 121                                 # brighter by t + 1
        assert ft.fast_mask(img, t=20, n=9)[7, 7] == expected
        img2 = img.copy()
        img2[img2 == 121] = 120                                       # brighter by exactly t: not enough
        assert not ft.fast_mask(img2, t=20, n=9)[7, 7]


def test_fast_matches_opencv_on_texture():
    img = cv2.GaussianBlur(rng.integers(0, 256, (120, 160)).astype(np.uint8), (0, 0), 1.2)
    det = cv2.FastFeatureDetector_create(20, False, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
    cv_mask = np.zeros(img.shape, bool)
    for k in det.detect(img):
        cv_mask[int(k.pt[1]), int(k.pt[0])] = True
    mine = ft.fast_mask(img, 20, 9)
    assert (mine[4:-4, 4:-4] == cv_mask[4:-4, 4:-4]).all() and mine.sum() > 50


def test_ic_angle_of_a_half_plane():
    u, v = np.meshgrid(np.arange(-40.0, 41), np.arange(-40.0, 41))
    for alpha in (0, 30, 135, 250):
        a = np.radians(alpha)
        img = 50 + 100 * ((u * np.cos(a) + v * np.sin(a)) > 0)       # bright side points along alpha
        ang = ft.ic_angle(img, [[40, 40]])[0]
        assert abs((ang - alpha + 180) % 360 - 180) < 2
        swapped = ft.ic_angle(img, [[40, 40]], swap=True)[0]
        assert abs((swapped - (90 - alpha) + 180) % 360 - 180) < 2


def test_epipolar_distance_is_exact_for_projected_points():
    K = np.array([[700.0, 0, 600], [0, 700, 180], [0, 0, 1]])
    T12 = pose.make_T(pose.rotvec_to_R([0.02, -0.05, 0.01]), [0.1, -0.05, -0.9])
    X2 = np.c_[rng.uniform(-10, 10, (300, 2)), rng.uniform(4, 40, 300)]
    X1 = pose.transform(T12, X2)
    u1 = X1[:, :2] / X1[:, 2:] @ K[:2, :2].T + K[:2, 2]
    u2 = X2[:, :2] / X2[:, 2:] @ K[:2, :2].T + K[:2, 2]
    F = ft.fundamental(T12, K, K)
    assert ft.epipolar_distance(F, u1, u2).max() < 1e-8
    l2 = np.c_[u1, np.ones(300)] @ F                                  # move u2 by 3 px across its own line
    n = l2[:, :2] / np.linalg.norm(l2[:, :2], axis=1, keepdims=True)
    e = ft.epipolar_distance(F, u1, u2 + 3 * n)                      # the larger of the two distances
    d2 = np.abs((l2 * np.c_[u2 + 3 * n, np.ones(300)]).sum(1)) / np.linalg.norm(l2[:, :2], axis=1)
    assert np.allclose(d2, 3, atol=1e-9) and (e >= 3 - 1e-9).all()
    e_rev = ft.epipolar_distance(F.T, u2 + 3 * n, u1)                # the same pair seen from the other side
    assert np.allclose(e, e_rev)


def test_ratio_test_and_cross_check():
    dist = np.array([[10, 20], [18, 20], [5, 5]])
    assert ft.ratio_test(dist, 0.8).tolist() == [True, False, False]
    assert ft.mutual(np.array([1, 0, 2]), np.array([1, 0, 0])).tolist() == [True, True, False]


def test_grid_select_reaches_every_cell():
    pts = np.r_[rng.uniform(0, 40, (500, 2)), rng.uniform(0, 200, (20, 2))]  # a dense cluster and a sparse spread
    resp = np.r_[np.full(500, 10.0), np.ones(20)]
    keep = ft.grid_select(pts, resp, (200, 200), 40, cell=40)
    cells = lambda p: set(map(tuple, (p // 40).astype(int)))
    assert cells(pts[keep]) == cells(pts)


def test_klt_recovers_a_fourier_shift():
    tex = ndimage.gaussian_filter(rng.normal(0, 1, (160, 200)), 2.0)
    img1 = 128 + 40 * tex / tex.std()
    shift = np.array([2.3, -1.6])                                    # (du, dv)
    img2 = np.real(np.fft.ifft2(ndimage.fourier_shift(np.fft.fft2(img1), shift[::-1])))
    pts = np.c_[rng.uniform(50, 150, 40), rng.uniform(50, 110, 40)]
    p2, lam, _ = ft.klt(img1, img2, pts, levels=2)
    assert np.abs(p2 - pts - shift).max() < 0.02


def test_knn_is_the_start_of_a_stable_sort():
    rng = np.random.default_rng(0)
    for shape in ((200, 300), (5, 3), (7, 1), (0, 4)):
        for D in (rng.integers(0, 40, shape).astype(np.int32), rng.integers(-3, 3, shape), rng.normal(size=shape)):
            for k in (1, 2, 3):                                        # small integers, so that most distances repeat
                idx, dist = ft.knn(D, k)
                ref = np.argsort(D, axis=1, kind="stable")[:, :k]
                assert np.array_equal(idx, ref) and idx.dtype == ref.dtype
                assert np.array_equal(dist, np.take_along_axis(D, ref, 1)) and dist.dtype == D.dtype
