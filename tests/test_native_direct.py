"""slamfoundry._native.direct against answers that are not its own (OpenCV, SciPy, differences), against its twins in slamfoundry.direct,
and on input that it has to refuse. Skipped where it was not built."""
import cv2
import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from slamfoundry import _native, direct
from slamfoundry.core.lie_single import exp_se3

kernel = _native.load("direct")
pytestmark = pytest.mark.skipif(kernel is None, reason="slamfoundry._native.direct is not built or is switched off")
K = np.array([[90.0, 0.7, 61.3], [0, 84.0, 44.8], [0, 0, 1]])


def image(seed, shape=(97, 131)):
    """Smooth grey values with 8 bits, as a camera gives them."""
    return np.clip(128 + 900 * cv2.GaussianBlur(np.random.default_rng(seed).normal(size=shape), (0, 0), 3), 0, 255).round()


def scene(seed, n=400):
    """Two images, points in front of the first camera (some of them outside the second image or behind it) and a motion."""
    rng = np.random.default_rng(seed)
    u, z = rng.uniform(-2, [132, 98], (n, 2)), rng.uniform(2, 9, n)
    z[:20] = 0.3
    return image(seed), image(seed + 1), u, direct.backproject(u, z, K), exp_se3(np.r_[0.1, -0.1, -0.5, rng.normal(0, 0.05, 3)])


def close(a, b, scale):
    assert np.shape(a) == np.shape(b) and np.all(np.abs(np.asarray(a) - b) <= 1e-12 * scale)


def test_select_by_opencv_and_by_hand():
    I, rng = image(3), np.random.default_rng(3)
    ok = rng.random(I.shape) < 0.7
    g = np.hypot(*(cv2.Scharr(I, cv2.CV_64F, *o, scale=1 / 32, borderType=cv2.BORDER_REFLECT_101) for o in ((1, 0), (0, 1))))
    want = []
    for y in range(0, 97 - 15, 16):
        for x in range(0, 131 - 15, 16):
            best = max(((g[v, u], -v, -u) for v in range(y, y + 16) for u in range(x, x + 16)
                        if ok[v, u] and g[v, u] > np.median(g[v // 24 * 24:v // 24 * 24 + 24, u // 24 * 24:u // 24 * 24 + 24]) + 20), default=None)
            want += [(-best[2], -best[1])] if best else []
    assert 10 < len(want) < 48
    assert np.array_equal(kernel.select(I, ok, 16, 24, 20.0), want)


def test_select_equals_numpy():
    rng = np.random.default_rng(4)
    for k in range(120):
        shape = tuple(rng.integers(2, 70, 2))
        I = np.round(rng.normal(size=shape)) if k % 2 else rng.normal(0, 8, shape)          # small whole numbers give many ties
        if k % 10 == 0:
            I[0, 0] = np.nan
        a = I, rng.random(shape) < 0.8, int(rng.integers(1, 20)), int(rng.integers(1, 40)), float(rng.normal())
        got, want = kernel.select(*a), direct._select(*a)
        assert got.dtype == want.dtype and got.shape == want.shape and np.array_equal(got, want)


def test_select_where_a_tie_hangs_on_the_last_bit():
    """Whole numbers times 1.3 or 0.4: equal gradients come out a bit apart, and hypot orders them in another way than the sum of squares."""
    rng = np.random.default_rng(4)
    for k in range(1500):
        I = np.round((1 + k % 2) * rng.normal(size=(64, 64))) * (1.3, 0.4)[k % 2]
        a = I, np.ones(I.shape, bool), 8, 16, 0.0
        assert np.array_equal(kernel.select(*a), direct._select(*a))


def test_reference_by_opencv_scipy_and_differences():
    I, _, u, X, _ = scene(5)
    inner = (u > 1).all(1) & (u < [128, 94]).all(1)
    u, X = u[inner], X[inner]
    ref, J = kernel.reference(I, u, X, K)
    at = lambda A: map_coordinates(A, u.T[::-1], order=1)
    close(ref, at(I), 255)
    gx, gy = (at(cv2.Scharr(I, cv2.CV_64F, *o, scale=1 / 32)) for o in ((1, 0), (0, 1)))

    def grey(xi):
        q = X @ exp_se3(xi)[:3, :3].T + exp_se3(xi)[:3, 3]
        v = (q / q[:, 2:]) @ K.T
        return gx * v[:, 0] + gy * v[:, 1]
    D = np.stack([(grey(d) - grey(-d)) / 2e-5 for d in 1e-5 * np.eye(6)], 1)
    assert np.abs(J - D).max() < 1e-6 * np.abs(J).max()


def test_step_by_scipy_and_plain_sums():
    _, I, u, X, T = scene(7)
    ref, J = np.random.default_rng(7).uniform(0, 255, len(X)), np.random.default_rng(8).normal(size=(len(X), 6))
    a, b, k = 0.05, -3.0, 40.0
    q = X @ T[:3, :3].T + T[:3, 3]
    v = (q / q[:, 2:]) @ K.T
    use = (q[:, 2] > 0.1) & (v[:, 0] >= 1) & (v[:, 0] <= 129) & (v[:, 1] >= 1) & (v[:, 1] <= 95)
    r = map_coordinates(I, v[use, 1::-1].T, order=1) - np.exp(a) * ref[use] - b
    w = np.where(np.abs(r) > k, k / np.abs(r), 1)
    A = np.c_[np.exp(a) * J[use], -np.exp(a) * ref[use], -np.ones(use.sum())]
    n, cost, square, H, g = kernel.step(I, ref, J, X, K, T, a, b, k)
    assert 100 < n == use.sum() < len(X) and 0.1 < (w < 1).mean() < 0.9
    huber = np.where(np.abs(r) > k, k * np.abs(r) - k * k / 2, r * r / 2).sum()
    d = np.sqrt((A * A).sum(0))
    close(cost, huber, huber); close(square, r @ r, r @ r); close(H, A.T @ (w[:, None] * A), np.outer(d, d)); close(g, A.T @ (w * r), d * np.sqrt(r @ r))


@pytest.mark.parametrize("seed", range(4))
def test_reference_and_step_equal_numpy(seed):
    I1, I2, u, X, T = scene(20 + seed)
    ref, J = direct._reference(I1, u, X, K)
    r, j = kernel.reference(I1, u, X, K)
    close(r, ref, 255); close(j, J, np.abs(J).max(0))
    n, cost, square, H, g = direct._step(I2, ref, J, X, K, T, 0.1, 2.0, 10.0)
    got = kernel.step(I2, ref, J, X, K, T, 0.1, 2.0, 10.0)
    d = np.sqrt(np.diag(H))
    assert got[0] == n > 50
    close(got[1], cost, cost); close(got[2], square, square); close(got[3], H, np.outer(d, d)); close(got[4], g, d * np.sqrt(square))
    same = kernel.step(np.repeat(I2, 2, 1)[:, ::2], ref, np.asfortranarray(J), X[::-1][::-1], K, T, 0.1, 2.0, 10.0)
    assert all(np.array_equal(x, y) for x, y in zip(got, same))


def test_nothing_to_see():
    I, _, u, X, T = scene(9)
    for bad in (X * [1, 1, -1], X * np.nan, X + [1e9, 0, 0]):
        n, cost, square, H, g = kernel.step(I, *direct._reference(I, u, X, K), bad, K, T, 0.0, 0.0, 10.0)
        assert n == cost == square == 0 and not H.any() and not g.any()
    ref, J = kernel.reference(I, u[:0], X[:0], K)
    assert ref.shape == (0,) and J.shape == (0, 6) and kernel.step(I, ref, J, X[:0], K, T, 0.0, 0.0, 10.0)[0] == 0
    dark = kernel.step(0 * I, np.zeros(len(X)), np.ones((len(X), 6)), X, K, T, 0.0, 0.0, 10.0)            # residuals of exactly zero have weight 1
    assert dark[1] == dark[2] == 0 and dark[3][0, 0] == dark[3][7, 7] == dark[0] > 100
    out = direct.align_se3(I, I, u[:5], np.full(5, 4.0), K, levels=1)
    assert out[2]["lost"] and np.array_equal(out[0], np.eye(4))


@pytest.mark.parametrize("brightness", [True, False])
def test_alignment_with_and_without_the_kernel(brightness):
    """A plane 6 m away. Turning about x and moving along y look nearly the same there, so the pose is judged by where it puts the points:
    OpenCV warps with coordinates in steps of 1/32 pixel, and a twentieth of a pixel is allowed."""
    I, z = image(11, (240, 320)), np.full((240, 320), 6.0)
    C = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    T = exp_se3(np.array([0.03, -0.02, 0.05, 0.002, -0.003, 0.004]))
    H = C @ (T[:3, :3] + np.outer(T[:3, 3], [0, 0, 1 / 6])) @ np.linalg.inv(C)            # the plane z = 6 seen by both cameras
    J = cv2.warpPerspective(I, H, (320, 240), flags=cv2.INTER_CUBIC)
    u, d = direct.select_points(I, z, g_th=1.0)
    got = direct.align_se3(I, J, u, d, C, brightness=brightness)
    with _native.off():
        assert all(np.array_equal(p, q) for p, q in zip((u, d), direct.select_points(I, z, g_th=1.0)))
        ref = direct.align_se3(I, J, u, d, C, brightness=brightness)
    assert np.abs(got[0] - ref[0]).max() < 1e-9 and np.abs(np.subtract(got[1], ref[1])).max() < 1e-7
    assert got[2]["iters"] == ref[2]["iters"] and got[2]["valid"] == ref[2]["valid"]
    X = direct.backproject(u, d, C)
    seen, true = (direct.project(X @ A[:3, :3].T + A[:3, 3], C) for A in (got[0], T))
    assert np.abs(true - u).max() > 2 and np.abs(seen - true).max() < 0.05


def test_refuses():
    I, _, u, X, T = scene(1)
    ref, J = kernel.reference(I, u, X, K)
    ok = np.ones(I.shape, bool)
    nan = u.copy(); nan[3, 1] = np.nan
    for f, a in ((kernel.select, (I[0], ok, 16, 32, 7.0)), (kernel.select, (I, ok[1:], 16, 32, 7.0)), (kernel.select, (I, ok, 0, 32, 7.0)),
                 (kernel.select, (I, ok, 16, 0, 7.0)), (kernel.reference, (I[:1], u, X, K)), (kernel.reference, (I, u, X[1:], K)),
                 (kernel.reference, (I, nan, X, K)), (kernel.reference, (I, u[:, :1], X, K)), (kernel.reference, (I, u, X, K[:2])),
                 (kernel.step, (I[:, :1], ref, J, X, K, T, 0.0, 0.0, 10.0)), (kernel.step, (I, ref[1:], J, X, K, T, 0.0, 0.0, 10.0)),
                 (kernel.step, (I, ref, J[:, :5], X, K, T, 0.0, 0.0, 10.0)), (kernel.step, (I, ref, J, X[:, :2], K, T, 0.0, 0.0, 10.0)),
                 (kernel.step, (I, ref, J, X, K, T[:3], 0.0, 0.0, 10.0))):
        with pytest.raises(ValueError):
            f(*a)
