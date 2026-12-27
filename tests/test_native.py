"""Every compiled kernel against its NumPy twin, on random input and on the edges where compiled code goes wrong: empty
arrays, strided views, odd sizes, wrong shapes. Skipped, kernel by kernel, where the kernels were not built.
The known answers that do not come from slamfoundry are marked as such."""
import numpy as np
import pytest

from slamfoundry import _native, features, lie, registration


def built(name):
    if _native.load(name) is None:
        pytest.skip(f"slamfoundry._native.{name} is not built (python setup.py build_ext --inplace) or is switched off")
    return _native.load(name)


def test_off_restores_the_state_and_load_survives_a_missing_module():
    before = _native.load("features")
    with _native.off():
        assert _native.load("features") is None
        with _native.off():
            pass
        assert _native.load("features") is None
    assert _native.load("features") is before
    assert _native.load("no_such_kernel") is None


# ---------------------------------------------------------------- features
def test_hamming_by_hand():
    built("features")
    a = np.array([[0b0, 0b0], [0xFF, 0x0F]], np.uint8)
    b = np.array([[0b1, 0b0], [0xFF, 0xFF], [0, 0]], np.uint8)
    assert features.hamming(a, b).tolist() == [[1, 16, 0], [11, 4, 12]]           # counted by hand


@pytest.mark.parametrize("w", [1, 7, 8, 9, 32, 61])
@pytest.mark.parametrize("n, m", [(0, 5), (5, 0), (1, 1), (130, 77)])
def test_hamming_equals_numpy(w, n, m):
    built("features")
    rng = np.random.default_rng(w)
    a, b = rng.integers(0, 256, (n, w), np.uint8), rng.integers(0, 256, (2 * m, w), np.uint8)[::2]
    got = features.hamming(a, b)
    with _native.off():
        ref = features.hamming(a, b)
    assert got.dtype == ref.dtype and got.shape == ref.shape and np.array_equal(got, ref)


def test_hamming_refuses_what_it_cannot_compare():
    k = built("features")
    with pytest.raises(ValueError):
        k.hamming(np.zeros((2, 32), np.uint8), np.zeros((2, 16), np.uint8))
    with pytest.raises(TypeError):
        k.hamming(np.full((2, 32), 300), np.zeros((2, 32), np.uint8))


# ---------------------------------------------------------------- registration
def _pairs(rng, n=300, m=40):
    """n points, m means with a covariance each, and pairs in no order, some points twice and some never."""
    B = rng.normal(size=(n + m, 3, 3))
    S = B @ B.transpose(0, 2, 1) + 0.1 * np.eye(3)
    P, Mu = rng.normal(size=(n, 3)) * 20, rng.normal(size=(m, 3)) * 20
    j = rng.integers(0, m, n)
    i = rng.integers(0, n, n)
    P[i] = Mu[j] + rng.normal(size=(n, 3))                                       # near a mean, so that the weights are not all 0
    return P, S[:n], Mu, S[n:], i, j


def _relative(H, H0):
    s = np.sqrt(np.diag(H0))
    return np.abs((H - H0) / np.outer(s, s)).max()


@pytest.mark.parametrize("seed", range(5))
def test_registration_sums_equal_numpy(seed):
    k = built("registration")
    P, C, Mu, A, i, j = _pairs(np.random.default_rng(seed))
    R = lie.exp_so3([0.3, -0.2, 0.5])
    q = P[i] - Mu[j]
    w = np.exp(-np.einsum("ni,nij,nj->n", q, A[j], q) / 2)
    for (H, g), M, w in ((k.ndt(P, Mu, A, i, j), A[j], w), (k.gicp(P, C, R, Mu, A, i, j), np.linalg.inv(A[j] + R @ C[i] @ R.T), None)):
        xi, H0 = registration.information_step(P[i], Mu[j], M, w)
        assert _relative(H, H0) < 1e-12 and np.array_equal(H, H.T)
        s = np.sqrt(np.diag(H0))
        assert np.abs((g + H0 @ xi) / s).max() < 1e-12 * max(1.0, np.abs(H0 @ xi / s).max(), np.sqrt(len(i)))


def test_registration_sums_by_hand():
    """One pair: p = (1, 2, 3), mean (0, 2, 3), information diag(2, 1, 1). m = 2, so w = exp(-1); g = w M q and p x (w M q)."""
    k = built("registration")
    z = np.zeros(1, np.int64)
    H, g = k.ndt(np.array([[1., 2, 3]]), np.array([[0., 2, 3]]), np.diag([2., 1, 1])[None], z, z)
    assert np.allclose(g, np.exp(-1) * np.array([2, 0, 0, 0, 6, -4]), atol=1e-15)
    assert np.allclose(np.diag(H), np.exp(-1) * np.array([2, 1, 1, 13, 19, 9]), atol=1e-14)


def test_registration_sums_refuse_what_would_read_outside():
    k = built("registration")
    P, C, Mu, A, i, j = _pairs(np.random.default_rng(0))
    for bad in ((P, Mu, A, i + len(P), j), (P, Mu, A, i, j - len(Mu)), (P, Mu, A[:-1], i, j), (P, Mu, A, i[:-1], j), (P[:, :2], Mu, A, i, j)):
        with pytest.raises(ValueError):
            k.ndt(*bad)
    with pytest.raises(ValueError):
        k.gicp(P, C[:-1], np.eye(3), Mu, A, i, j)
    with pytest.raises(ValueError):
        k.gicp(P, C, np.eye(4), Mu, A, i, j)
    none = np.zeros(0, np.int64)
    H, g = k.ndt(P, Mu, A, none, none)
    assert not H.any() and not g.any()
    assert np.array_equal(k.ndt(P[::2], Mu, A, i // 2, j)[0], k.ndt(P[::2].copy(), Mu, A, i // 2, j)[0])            # a strided view
    assert k.gicp(P, 0 * C, np.eye(3), Mu, 0 * A, i, j) is None                                                     # no inverse


@pytest.mark.parametrize("method", ["ndt", "gicp"])
def test_register_with_and_without_the_kernel(method):
    built("registration")
    rng = np.random.default_rng(3)
    P = np.r_[np.c_[rng.uniform(-10, 10, (1500, 2)), rng.normal(0, .02, 1500)], np.c_[rng.uniform(-10, 10, 1000), rng.normal(5, .02, 1000), rng.uniform(0, 4, 1000)],
              np.c_[rng.normal(-8, .02, 1000), rng.uniform(-10, 10, 1000), rng.uniform(0, 4, 1000)]]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = lie.exp_so3([0, 0, 0.03]), [0.3, -0.2, 0.05]
    src = registration.Cloud((P - T[:3, 3]) @ T[:3, :3])
    tgt = registration.NDTMap(P) if method == "ndt" else registration.Cloud(P)
    got, info = registration.register(src, tgt, method=method)
    with _native.off():
        ref, info0 = registration.register(src, tgt, method=method)
    assert np.abs(got - ref).max() < 1e-9 and info["iterations"] == info0["iterations"] and info["inliers"] == info0["inliers"]
    assert np.abs(got - T).max() < 0.01                                          # the motion that was applied
