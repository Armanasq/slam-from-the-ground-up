"""The compiled loop of slamfoundry.preint.preintegrate (slamfoundry/_native/preint.cpp) against the NumPy code, on random input
and on the edges. Skipped where it was not built. tests/test_preint.py holds whichever of the two is on to hand-derived
covariances and Forster's batch sums; the closed form below is for the smallest interval."""
import numpy as np
import pytest

from slamfoundry import _native, preint, vio

K = _native.load("preint")
pytestmark = pytest.mark.skipif(K is None, reason="slamfoundry._native.preint is not built or is switched off")
DT, NOISE, WALK = 0.005, (1.7e-4, 2.0e-3), (1.9e-5, 3.0e-3)


def samples(n, rate=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(0, rate, (n + 1, 3)), rng.normal([0, 0, 9.8], 2.0, (n + 1, 3)), DT, rng.normal(0, 0.05, 3),
            rng.normal(0, 0.1, 3))


def both(*a, **k):
    p = preint.preintegrate(*a, **k)
    with _native.off():
        return p, preint.preintegrate(*a, **k)


def equal(p, q):
    for name, x, y in zip(p._fields, p, q):
        assert type(x) is type(y) and np.shape(x) == np.shape(y), name
        if name == "cov":
            d = np.sqrt(np.diag(y))
            assert np.all(np.abs(x - y) <= 1e-12 * np.outer(d, d)), np.nanmax(np.abs(x - y) / np.outer(d, d))
        else:
            assert np.abs(x - y).max() <= 1e-12 * np.abs(y).max(), name


@pytest.mark.parametrize("walk", [None, WALK, (0.0, 0.0)])
@pytest.mark.parametrize("n", [1, 2, 20, 100])
def test_equals_numpy(n, walk):
    for seed in range(5):
        equal(*both(*samples(n, seed=seed), noise=NOISE, walk=walk))


@pytest.mark.parametrize("angle", [0.0, 1e-12, 1e-5, 0.1, np.nextafter(0.2, 0), 0.2, np.nextafter(0.2, 1), 0.39, 0.41, 3.0, 7.0])
def test_both_sides_of_the_small_angle_series(angle):
    """The angle of a full cell; the half cells before a stamp then cross 0.2 rad between 0.39 and 0.41."""
    w, a, dt, bg, ba = samples(6)
    w = w / np.linalg.norm(w, axis=1)[:, None] * angle / dt
    equal(*both(w, a, dt, np.zeros(3), ba, noise=NOISE, walk=WALK))


@pytest.mark.parametrize("noise", [(0.0, 2e-3), (1.7e-4, 0.0), (0.0, 0.0), (0, 0)])
def test_zero_noise(noise):
    equal(*both(*samples(10), noise=noise))
    equal(*both(*samples(10), noise=noise, walk=WALK))


def test_one_interval_by_hand():
    """Two samples dt apart, no turning, specific force a, only accelerometer noise s: each sample holds for dt / 2 with
    variance s^2 / dt. dv = a dt, dp = a dt^2 / 2; var(v) = 2 (dt/2)^2 s^2 / dt; the noise of the two cells moves p by
    dt/2 times 3/4 dt and 1/4 dt, so var(p) = (dt/2)^2 (9 + 1) / 16 dt^2 s^2 / dt and cov(v, p) = (dt/2)^2 dt s^2 / dt."""
    a, dt, s = np.array([1.0, -2.0, 3.0]), 0.1, 0.5
    p = K.preintegrate(np.zeros((2, 3)), np.tile(a, (2, 1)), dt, np.zeros(3), np.zeros(3), [0.0, s])
    dR, dv, dp, S = p[0], p[1], p[2], p[-1]
    assert np.array_equal(dR, np.eye(3)) and np.allclose(dv, a * dt, rtol=1e-15) and np.allclose(dp, a * dt**2 / 2, rtol=1e-15)
    want = np.zeros((9, 9))
    want[3:, 3:] = s**2 * np.kron([[dt / 2, dt**2 / 4], [dt**2 / 4, dt**3 * 10 / 64]], np.eye(3))
    assert np.allclose(S, want, rtol=1e-14, atol=0)


def test_a_nan_shows_where_numpy_shows_it():
    for i, c in ((0, 2), (0, 9), (1, 4), (1, 9)):
        s = samples(9)
        s[i][c, 1] = np.nan
        p, q = both(*s, noise=NOISE, walk=WALK)
        assert np.isnan(p.dv).any()
        for x, y in zip(p, q):
            assert np.array_equal(np.isnan(x), np.isnan(y))


def test_strided_and_other_dtypes():
    w, a, dt, bg, ba = samples(12)
    ref = preint.preintegrate(w, a, dt, bg, ba, noise=NOISE)
    for f in (lambda x: np.repeat(x, 2, 0)[::2], np.asfortranarray, lambda x: x[::-1][::-1], lambda x: x.tolist()):
        p = preint.preintegrate(f(w), f(a), dt, bg.tolist(), ba.tolist(), noise=NOISE)
        assert all(np.array_equal(x, y) for x, y in zip(p, ref))
    equal(*both(w.astype(np.float32), np.round(a).astype(int), np.float64(dt), bg, ba, noise=vio.Noise()))


def test_what_goes_to_the_kernel(monkeypatch):
    """One interval with noise does. No noise, a batch, a longer acc and noise per axis are NumPy's."""
    class Stop(Exception):
        pass

    class Kernel:
        def preintegrate(self, *a):
            raise Stop
    monkeypatch.setitem(_native._loaded, "preint", Kernel())
    w, a, dt, bg, ba = samples(5)
    with pytest.raises(Stop):
        preint.preintegrate(w, a, dt, bg, ba, noise=NOISE)
    assert preint.preintegrate(w, a, dt, bg, ba).cov is None
    assert preint.preintegrate(np.stack([w, w]), a, dt, bg, ba, noise=NOISE).cov.shape == (2, 9, 9)
    assert preint.preintegrate(w, a, dt, bg[None], ba, noise=NOISE).cov.shape == (1, 9, 9)
    assert preint.preintegrate(w, np.r_[a, a], dt, bg, ba, noise=NOISE).cov.shape == (9, 9)
    assert preint.preintegrate(w, a, dt, bg, ba, noise=(np.full(3, 1e-4), 1e-3)).cov.shape == (9, 9)
    with pytest.raises(ZeroDivisionError):
        preint.preintegrate(w, a, 0.0, bg, ba, noise=NOISE)


def test_bad_input_is_refused():
    w, a, dt, bg, ba = samples(5)
    with pytest.raises(ValueError):
        preint.preintegrate(w[:1], a[:1], dt, bg, ba, noise=NOISE)
    good = [w, a, dt, bg, ba, NOISE]
    bad = {0: [w[:1], w[:0], w[:, :2], w[0], w[None]], 1: [a[:-1], a[:, :2], a[0], a[None]], 2: [0.0],
           3: [bg[:2], bg[None]], 4: [ba[:2], ba[None]], 5: [(1.0,), (1.0, 1.0, 1.0), np.ones((2, 1)), ()]}
    for i, values in bad.items():
        for v in values:
            with pytest.raises(ValueError):
                K.preintegrate(*good[:i], v, *good[i + 1:])
