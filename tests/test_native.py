"""Every compiled kernel against its NumPy twin, on random input and on the edges where compiled code goes wrong: empty
arrays, strided views, odd sizes, wrong shapes. Skipped, kernel by kernel, where the kernels were not built.
The known answers that do not come from slamfoundry are marked as such."""
import copy
import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from slamfoundry import _native, factors, features, lie, opt, registration, solve
from slamfoundry.core import lie as groups


def built(name):
    if _native.load(name) is None:
        pytest.skip(f"slamfoundry._native.{name} is not built (python setup.py build_ext --inplace) or is switched off")
    return _native.load(name)


def test_off_in_two_threads_that_overlap(monkeypatch):
    """off() of one thread is not seen by another, and two blocks that close in the order they opened leave the kernels on."""
    import contextvars
    import threading
    mine = object()                                             # stands for a built module
    monkeypatch.setitem(_native._loaded, "made_up", mine)
    monkeypatch.setattr(_native, "_on", True)
    first_in, second_in, seen = threading.Event(), threading.Event(), {}

    def first():
        with _native.off():
            first_in.set()
            second_in.wait(10)
            seen["first"] = _native.load("made_up")

    def second():
        first_in.wait(10)
        with _native.off():
            second_in.set()
            a.join(10)                                          # the first block closes while this one is open
            seen["second, after the first closed"] = _native.load("made_up")

    a, b = threading.Thread(target=first), threading.Thread(target=second)
    a.start(), b.start(), b.join(20)
    assert seen == {"first": None, "second, after the first closed": None} and _native.load("made_up") is mine
    with _native.off():
        here = contextvars.copy_context()
        for name, run in (("new thread", lambda f: f()), ("handed the context", here.run)):
            t = threading.Thread(target=run, args=(lambda name=name: seen.update({name: _native.load("made_up")}),))
            t.start(), t.join(10)
    assert seen["new thread"] is mine and seen["handed the context"] is None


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


@pytest.mark.parametrize("w, n, m", [(32, 0, 5), (32, 1, 2), (32, 300, 301), (1, 65, 9), (61, 40, 700)])
def test_nearest_two_equal_numpy_with_ties(w, n, m):
    k = built("features")
    rng = np.random.default_rng(w * 1000 + n + m)
    a, b = (rng.integers(0, 2, (r, w), np.uint8) for r in (n, m))                     # one bit a byte, so many ties
    for x, y in ((a, b), (np.asfortranarray(a), b[:, ::-1][:, ::-1]), (a, np.repeat(b[:1], m, 0))):
        got = k.nearest(x, y)
        with _native.off():
            ref = features.knn(features.hamming(x, y), 2)
        assert all(np.array_equal(p, q) and p.dtype == q.dtype and p.shape == q.shape for p, q in zip(got, ref))


def test_nearest_two_refuse_what_they_cannot_compare():
    k, d = built("features"), np.zeros((4, 32), np.uint8)
    for bad in ((d[0], d), (d, d[0]), (d[:, :8], d), (d, d[:1]), (d, d[:0])):
        with pytest.raises(ValueError):
            k.nearest(*bad)
    with pytest.raises(TypeError):
        k.nearest(d.astype(int), d)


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


# ---------------- pose graphs ----------------

def _spd(rng, n, density, blocks=1):
    """A random sparse positive definite matrix; blocks > 1 gives parts that do not touch."""
    B = sp.block_diag([sp.random(n, n, density, random_state=int(rng.integers(1 << 30))) for _ in range(blocks)])
    A = (B @ B.T + 0.1 * sp.identity(n * blocks)).tocsc()
    A.sort_indices()
    return A


@pytest.mark.parametrize("n, density, blocks", [(1, 0.0, 1), (7, 0.0, 1), (40, 0.05, 1), (60, 0.02, 4), (150, 0.02, 1), (90, 0.5, 1)])
def test_cholesky_equals_lapack(n, density, blocks):
    chol = built("chol")
    rng = np.random.default_rng(n)
    for _ in range(10):
        A = _spd(rng, n, density, blocks)
        b = rng.normal(size=A.shape[0])
        x, ref = chol.Cholesky(A.indptr, A.indices).solve(A.data, b), np.linalg.solve(A.toarray(), b)
        assert np.abs(x - ref).max() <= 1e-12 * np.abs(ref).max()


def test_cholesky_by_hand_and_reads_only_the_lower_triangle():
    c = built("chol").Cholesky([0, 2, 4], [0, 1, 0, 1])
    assert np.array_equal(c.solve([4.0, 2.0, 99.0, 2.0], [8.0, 6.0]), [1.0, 2.0])     # [[4, 2], [2, 2]] x = [8, 6]
    assert np.array_equal(c.solve([1.0, 0.0, 0.0, 4.0], [3.0, 8.0]), [3.0, 2.0])      # the same pattern, other numbers


@pytest.mark.parametrize("bad", [[1.0, 2.0, 2.0, 1.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], [np.nan, 0.0, 0.0, 1.0], [1.0, np.nan, np.nan, 1.0],
                                 [np.inf, 0.0, 0.0, 1.0]])
def test_cholesky_gives_no_answer_for_a_matrix_that_is_not_positive_definite(bad):
    c = built("chol").Cholesky([0, 2, 4], [0, 1, 0, 1])
    assert c.solve(bad, [1.0, 1.0]) is None
    assert c.solve([1.0, 0.0, 0.0, 1.0], [1.0, 1.0]).tolist() == [1.0, 1.0]           # and works again afterwards


def test_cholesky_solves_again_with_the_same_factor_and_no_other():
    c = built("chol").Cholesky([0, 2, 4], [0, 1, 0, 1])
    with pytest.raises(ValueError):
        c.again([8.0, 6.0], 0)                                                        # nothing factorised yet
    c.solve([4.0, 2.0, 99.0, 2.0], [8.0, 6.0])
    first = c.factorisations
    assert np.array_equal(c.again([4.0, 2.0], first), [1.0, 0.0]) and c.factorisations == first
    c.solve([1.0, 0.0, 0.0, 4.0], [3.0, 8.0])
    with pytest.raises(ValueError):
        c.again([4.0, 2.0], first)                                                    # that factor is gone
    with pytest.raises(ValueError):
        c.again([4.0], c.factorisations)


def test_cholesky_gives_each_caller_its_own_factor_or_none():
    """One thread factorises, a second one replaces the factor by one that fails: the first must be told, not given what is left of it."""
    c = built("chol").Cholesky([0, 2, 4], [0, 1, 0, 1])
    assert c.factor([1.0, 2.0, 2.0, 1.0]) == 0                                        # not positive definite: no factor
    for count in (0, c.factorisations):
        with pytest.raises(ValueError):
            c.again([1.0, 1.0], count)
    mine = c.factor([4.0, 2.0, 99.0, 2.0])
    assert mine and np.array_equal(c.again([8.0, 6.0], mine), [1.0, 2.0])
    c.factor([1.0, 2.0, 2.0, 1.0])
    for count in (mine, c.factorisations):
        with pytest.raises(ValueError):
            c.again([8.0, 6.0], count)


def test_threads_that_share_a_cholesky_never_get_each_others_answers():
    """Through solve._cholesky, as the solvers use it: three threads, one of them with a matrix that has no factor."""
    from concurrent.futures import ThreadPoolExecutor
    A, b = _spd(np.random.default_rng(3), 200, 0.03), np.random.default_rng(4).normal(size=200)
    c = built("chol").Cholesky(A.indptr, A.indices)
    x = np.linalg.solve(A.toarray(), b)

    def job(scale):
        own = other = 0
        for _ in range(400):
            try:
                y = solve._cholesky(A.data * scale, A.indices, A.indptr, c)(b)
            except (ValueError, np.linalg.LinAlgError):                               # replaced, or none
                continue
            good = np.abs(y - x / scale).max() < 1e-9 * np.abs(x).max()
            own, other = own + good, other + (not good)
        return own, other
    with ThreadPoolExecutor(3) as pool:
        first, second, none = pool.map(job, (1.0, 3.0, -1.0))
    assert first[0] > 0 and first[1] == second[1] == 0 and none == (0, 0)


def test_cholesky_tells_what_it_will_take_and_takes_it_at_the_first_factor():
    """A full matrix of 6000: 6000^2 numbers in the factor and as many, and 8 rows more, in the front. By hand 576 MB, and none of it before."""
    n = 6000
    code = f"""if True:
        import numpy as np
        from slamfoundry import _native
        ram = lambda: int(open("/proc/self/statm").read().split()[1]) * 4096
        L = np.concatenate([np.arange(j, {n}) for j in range({n})]).astype(np.int32)
        ptr = np.r_[0, np.cumsum(np.arange({n}, 0, -1))].astype(np.int32)
        before = ram()
        c = _native.load("chol").Cholesky(ptr, L)
        print(c.bytes, ram() - before)"""
    built("chol")
    need, taken = map(int, subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split())
    assert need == 8 * (n * n + n * (n + 8) + 2 * n)
    if "san" not in os.environ.get("LD_PRELOAD", ""):                                 # a sanitizer keeps books of its own about every byte
        assert taken < 0.75 * need                                                    # what it holds is the pattern: 12 bytes for each number of A


def test_cholesky_refuses_what_would_read_outside():
    C = built("chol").Cholesky
    for p, i in (([0, 1], [1]), ([0, 1], [-1]), ([0, 2], [0]), ([1, 1], [0]), ([0, 2, 1], [0]), ([], []), ([[0, 1]], [0])):
        with pytest.raises(ValueError):
            C(p, i)
    c = C([0, 1], [0])
    for d, b in (([1.0, 1.0], [1.0]), ([1.0], [1.0, 1.0]), ([[1.0]], [1.0])):
        with pytest.raises(ValueError):
            c.solve(d, b)


def test_cholesky_in_several_threads():
    from concurrent.futures import ThreadPoolExecutor
    A = _spd(np.random.default_rng(3), 200, 0.03)
    c, B = built("chol").Cholesky(A.indptr, A.indices), np.random.default_rng(4).normal(size=(64, 200))
    alone = [c.solve(A.data * (1 + k), b) for k, b in enumerate(B)]
    with ThreadPoolExecutor(8) as pool:
        together = list(pool.map(lambda kb: c.solve(A.data * (1 + kb[0]), kb[1]), enumerate(B)))
    assert np.array_equal(alone, together)


@pytest.mark.parametrize("G", [groups.SE2, groups.SE3], ids=["SE2", "SE3"])
@pytest.mark.parametrize("angle", [0.0, 1e-9, 1e-3, 0.199, 0.201, 1.0, 1.6, 3.0, np.pi - 1e-7])
@pytest.mark.parametrize("exact", [True, False])
def test_between_equals_numpy(G, angle, exact):
    """The error's rotation is `angle`, on both sides of the switch from series to closed form at 0.2 and beyond 90 degrees."""
    built("graph")
    rng = np.random.default_rng(1)
    d = rng.normal(size=(200, G.dim))
    k = 2 if G is groups.SE2 else 3
    d[:, k:] *= angle / np.linalg.norm(d[:, k:], axis=1)[:, None]
    Xi, Z = G.exp(rng.normal(size=d.shape)), G.exp(rng.normal(size=d.shape))
    f = factors.Between(G, "x", np.arange(200), np.arange(200), Z, factors.Noise(np.eye(G.dim)), exact=exact)
    x = Xi, Xi @ Z @ G.exp(d)
    (r, J), alone = f.error(*x), f.error(*x, jac=False)
    with _native.off():
        r0, J0 = f.error(*x)
    assert np.abs(r0[:, k:]).max() == pytest.approx(np.abs(d[:, k:]).max(), abs=1e-7)
    assert np.abs(r - r0).max() <= 1e-12 * max(1, np.abs(r0).max()) and np.array_equal(alone[0], r) and alone[1] is None
    for a, b in zip(J, J0):
        assert (np.abs(a - b).max((1, 2)) <= 1e-12 * np.abs(b).max((1, 2))).all()


def test_between_refuses_other_shapes():
    f = built("graph").between
    X = np.zeros((2, 4, 4))
    for bad in ((X[0], X, X), (X, X[:1], X), (X, X, X[:, :3]), (X[:, :2, :2],) * 3, (np.zeros((2, 5, 5)),) * 3):
        with pytest.raises(ValueError):
            f(*bad, True, True)
    assert [a.shape for a in f(X[:0], X[:0], X[:0], True, True)] == [(0, 6), (0, 6, 6), (0, 6, 6)]


@pytest.mark.parametrize("G", [groups.SE2, groups.SE3], ids=["SE2", "SE3"])
def test_a_pose_graph_with_and_without_the_kernels(G):
    built("chol"), built("graph")
    rng = np.random.default_rng(5)
    n = 60
    X = np.array([np.eye(G.exp(np.zeros(G.dim)).shape[0])] * n)
    for k in range(1, n):
        X[k] = X[k - 1] @ G.exp(0.3 * rng.normal(size=G.dim))
    i = np.r_[np.arange(n - 1), rng.integers(0, n // 2, 30)]
    j = np.r_[np.arange(1, n), rng.integers(n // 2, n, 30)]
    Z = G.inv(X[i]) @ X[j] @ G.exp(0.02 * rng.normal(size=(len(i), G.dim)))
    def problem(kernel):
        return solve.Problem({"x": G}, [factors.Between(G, "x", i, j, Z, factors.Noise.sigmas(np.full(G.dim, 0.02)), kernel)], {"x": [0]})

    P, plain = problem(opt.huber(1.345)), problem(opt.L2)
    start = {"x": np.concatenate([X[:1], X[1:] @ G.exp(0.05 * rng.normal(size=(n - 1, G.dim)))])}
    v, rep = solve.solve(P, start)
    once, rep1 = solve.solve(plain, start)
    again, rep2 = solve.solve(copy.deepcopy(plain), start)                            # a copy holds no compiled object, and is as good
    assert np.array_equal(once["x"], again["x"]) and rep1.chi2 == rep2.chi2 is not None
    with _native.off():
        v0, rep0 = solve.solve(P, start)
        once0, _ = solve.solve(plain, start)
    # no count of steps: with a robust kernel a last-bit change of the start changes it in NumPy as well
    assert rep1.converged and rep1.nullity == 0 and rep.cost[-1] == pytest.approx(rep0.cost[-1], rel=1e-9)
    assert np.abs(once["x"] - once0["x"]).max() < 1e-8
