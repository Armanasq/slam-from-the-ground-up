"""slamfoundry._native.tsdf_cuda, the distance map on the GPU, against the CPU code bit for bit, and against the answers by hand and by formula of
tests/test_tsdf.py. Skipped where the kernel is not built or there is no card."""
import copy
import pickle

import numpy as np
import pytest

from slamfoundry import _native, tsdf
from test_cuda import cuda, usable  # noqa: F401
from test_native_tsdf import PINHOLE, K, scene
from test_tsdf import (test_pixels_that_are_no_measurement, test_plane_at_an_angle, test_scan_by_hand, test_scan_inside_a_ball,  # noqa: F401
                       test_the_nearest_pixel_counts, test_weighted_mean_by_hand)

pytestmark = pytest.mark.skipif(not usable("tsdf"), reason="tsdf_cuda is not built, or there is no card")


@pytest.fixture(autouse=True)
def added(cuda, monkeypatch):  # noqa: F811
    """Everything goes to the GPU, whatever its size, and what it adds is counted."""
    calls, real = [], tsdf.TSDF._add
    monkeypatch.setattr(tsdf, "_GPU_FROM", 0)
    monkeypatch.setattr(tsdf.TSDF, "_add", lambda *a: calls.append(real(*a)) or calls[-1])
    yield calls
    assert calls


def scan(seed, n=3000):
    rng = np.random.default_rng(seed)
    P, normal = rng.normal(size=(n, 3)) * [4, 4, 1], rng.normal(size=(n, 3))
    P[::50], P[7::90], P[9::95] = np.nan, 0, np.inf
    return scene(seed)[1], P, None if seed % 2 else normal / np.linalg.norm(normal, axis=1)[:, None], rng.uniform(-0.1, 1, n)


def image(m, seed, along="normal", size=(61, 83)):
    z, T, w = scene(seed, size)
    m.integrate_depth(T, K, z, along, w)


def state(m):
    return m.blocks, m.at, m.d[m.at], m.w[m.at], *m.voxels(), *m.mesh()


def both(run):
    """The map that run() makes, on the GPU and in NumPy, equal bit for bit."""
    a = run()
    with _native.off():
        b = run()
    for x, y in zip(state(a), state(b), strict=True):
        assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    return a


@pytest.mark.parametrize("along", ["normal", "z"])
def test_images(added, along):
    def run():
        m = tsdf.TSDF(0.02, 0.07)
        for seed in range(6):
            image(m, seed, along)
        z, T, _ = scene(7)
        m.integrate_depth(T, K, z, along)                      # one weight for all
        for size in ((7, 9), (3, 40), (40, 3), (1, 1)):
            image(m, 8, along, size)
        m.integrate_depth(T, K, np.zeros((5, 6)), along)       # nothing measured
        return m
    assert len(both(run).blocks) > 100 and added == [True] * 12


def test_scans(added):
    def run():
        m = tsdf.TSDF(0.1, 0.35)
        for seed in range(4):
            m.integrate_scan(*scan(seed))
        m.integrate_scan(np.eye(4), np.array([[2.0, 0, 0], [0, -2.0, 0], [2.0, 2.0, 2.0], [0.0, 0, 0]]))              # through edges and corners
        m.integrate_scan(np.eye(4), np.array([[0.001, 0, 0]] * 1000))                  # many beams in one voxel
        return m
    assert len(both(run).blocks) > 100 and added == [True] * 6


def test_sums_run_in_the_order_of_the_points():
    """Points in pairs, as far in front of a voxel's centre as others behind it, in any order: the weighted distances sum to 0, and what is left is rounding, which
    another order would change."""
    rng = np.random.default_rng(0)
    off, w = rng.uniform(0, 0.3, 500), 10 ** rng.uniform(0, 8, 500)
    x, w, o = np.r_[1.05 + off, 1.05 - off], np.r_[w, w], rng.permutation(1000)

    def run(o=o):
        m, T = tsdf.TSDF(0.1, 0.35), np.eye(4)
        T[1:3, 3] = 0.05
        m.integrate_scan(T, np.stack([x, 0 * x, 0 * x], 1)[o], weight=w[o])
        return m
    assert (both(run).d != run(o[::-1]).d).any()


def test_a_map_that_is_read_and_changed_in_between(added):
    def run(reads=True):
        m, x = tsdf.TSDF(0.05, 0.2), np.random.default_rng(0).normal(size=(500, 3)) * 2
        for seed in range(6):
            image(m, seed)
            m.integrate_scan(*scan(seed))
            if reads:
                seen.append([a.copy() for a in (*m.query(x), *state(m))])
                m.d[m.at[::3]] *= 0.5                          # by hand, as anybody may
                m.w[m.at[::5], 1] = 0
        return m
    seen = []
    both(run)
    for a, b in zip(seen[:6], seen[6:], strict=True):
        assert all(np.array_equal(p, q, equal_nan=True) for p, q in zip(a, b))
    seen.clear()
    both(lambda: run(False))
    assert added == [True] * 24


def test_switched_off_and_on_in_between():
    def run():
        m = tsdf.TSDF(0.02, 0.07)
        for seed in range(4):
            if seed % 2:
                with _native.off():
                    image(m, seed)
            else:
                image(m, seed)
        m.integrate_scan(np.eye(4), np.zeros((0, 3)))
        return m
    both(run)


def test_copies_are_maps_of_their_own():
    m = tsdf.TSDF(0.02, 0.07)
    image(m, 0)
    before = [x.copy() for x in tsdf.TSDF.voxels(m)]
    a, b = copy.deepcopy(m), pickle.loads(pickle.dumps(m))
    image(m, 1)
    for x in (a, b):
        assert all(np.array_equal(p, q) for p, q in zip(x.voxels(), before))
        image(x, 1)
        assert all(np.array_equal(p, q) for p, q in zip(x.voxels(), m.voxels()))


def test_a_map_over_the_limit_goes_on_without_the_gpu(added, monkeypatch):
    kernel = _native.load("tsdf_cuda")
    monkeypatch.setitem(_native._loaded, "tsdf_cuda", type("Small", (), {"Volume": lambda v, trunc: kernel.Volume(v, trunc, 500)}))

    def run():
        m = tsdf.TSDF(0.02, 0.07)
        for seed in range(6):
            image(m, seed)
        return m
    both(run)
    assert added[0] and added.count(False) == 1 and not added[-1]


def test_a_measurement_that_spreads_too_far_goes_on_without_the_gpu(added):
    far = np.array([[1.0, 1, 1], [-1.0, -1, -1]]) * 500

    def run():
        m = tsdf.TSDF(0.1, 0.35)
        m.integrate_scan(*scan(0))
        m.integrate_scan(np.eye(4), far)
        m.integrate_scan(*scan(1))
        return m
    both(run)
    assert added == [True, False]


def test_a_refused_measurement_leaves_the_map(added):
    m, (z, T, _) = tsdf.TSDF(0.02, 0.07), scene(0)
    image(m, 0)
    before = [x.copy() for x in m.voxels()]
    nan, away = T.copy(), T.copy()
    nan[1, 1], away[0, 3] = np.nan, 1e6
    for bad in (nan, away):
        with pytest.raises(ValueError):
            m.integrate_depth(bad, K, z)
        with pytest.raises(ValueError):
            m.integrate_scan(bad, np.ones((5, 3)))
    with pytest.raises(ValueError):
        m.integrate_depth(T, K, z, weight=np.ones(7))
    assert all(np.array_equal(p, q) for p, q in zip(m.voxels(), before))
    image(m, 1)
    assert added == [True, True]


def test_the_kernel_refuses(added):
    added.append(True)                                         # nothing here goes through a map
    kernel, (z, T, w), P = _native.load("tsdf_cuda"), scene(0), np.ones((5, 3))
    m, store = kernel.Volume(0.02, 0.07), np.zeros((3, 8, 8, 8), np.float32)
    assert m.room(5) and not m.room(1 << 40)
    m.image(z, w, *PINHOLE, 3, 0.17)
    m.image_blocks(T)
    n = np.ones(5)
    for f in (lambda: kernel.Volume(0, 1), lambda: kernel.Volume(1, np.inf), lambda: m.put(store, store[:2], 3), lambda: m.put(store[..., :4], store, 3), lambda: m.get(1 << 20),
              lambda: m.get(-1), lambda: m.image(z[0], w, *PINHOLE, 3, 0.17), lambda: m.image(z, w[1:], *PINHOLE, 3, 0.17), lambda: m.image(z, w, *PINHOLE, 100, 0.17),
              lambda: m.scan(P, P[1:], None, n, n, n[:3]), lambda: m.scan(P, P, P[:, :2], n, n, n[:3]), lambda: m.scan(P, P, None, n[1:], n, n[:3]),
              lambda: m.scan(P, P, None, n, n, n), lambda: m.scan(P[:0], P[:0], None, n[:0], n[:0], n[:3]), lambda: m.scan_blocks(), lambda: m.add_scan([0])):
        with pytest.raises(ValueError):
            f()
    m.image(z, w, *PINHOLE, 3, 0.17)
    with pytest.raises(ValueError):
        m.add_image([0])                                       # before its blocks are known
    blocks = m.image_blocks(T)
    for at in (np.arange(len(blocks) - 1), np.full(len(blocks), -1), np.full(len(blocks), 1 << 30)):
        with pytest.raises(ValueError):
            m.add_image(at)
    m.scan(P, P, None, n, n, n[:3])
    assert m.scan(P * np.nan, P, None, n, n, n[:3])[1].tolist() == [np.inf] * 3
    with pytest.raises(ValueError):
        m.scan_blocks()
    with pytest.raises(ValueError):
        m.image_blocks(T)
