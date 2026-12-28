"""slamfoundry._native.tree, the nearest neighbours of a registration, against answers that are not slamfoundry's: SciPy's k-d tree, and all distances one by
one, which also settle the rule for ties (of equal squared distances the lower index first)."""
import copy
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.spatial import cKDTree

from slamfoundry import _native, lie, maps, registration as rg
from slamfoundry.core.pose import rotvec_to_R

kernel = _native.load("tree")
pytestmark = pytest.mark.skipif(kernel is None, reason="slamfoundry._native.tree is not built or is switched off")


def by_hand(P, Q, k, ub=np.inf):
    """cKDTree.query from every distance, ordered by (squared distance, index): two squares that differ in the last bit can have the same root"""
    D = (Q[:, None, 0] - P[:, 0]) ** 2 + (Q[:, None, 1] - P[:, 1]) ** 2 + (Q[:, None, 2] - P[:, 2]) ** 2
    D = np.where(D < ub * ub, D, np.inf)
    j = np.lexsort((np.broadcast_to(np.arange(len(P)), D.shape), D), axis=1)[:, :k]
    d = np.sqrt(np.take_along_axis(D, j, 1))
    pad = ((0, 0), (0, k - d.shape[1]))
    d = np.pad(d, pad, constant_values=np.inf)
    return d, np.where(np.isfinite(d), np.pad(j, pad), len(P))


def shape(name, rng, n=900):
    """Clouds that a k-d tree meets: even, thin, dense in places, on a lattice with many equal distances, and all in one place."""
    if name == "even":
        return rng.uniform(-10, 10, (n, 3))
    if name == "wall":
        return np.c_[rng.uniform(0, 20, n), rng.normal(0, 1e-3, n), rng.uniform(0, 5, n)]
    if name == "far apart":
        return np.r_[rng.normal(0, 0.5, (n // 2, 3)), rng.normal(0, 0.5, (n // 2, 3)) + [4e5, 3e5, 0], [[1e7, 0, 0]]]
    if name == "lattice":
        return rng.integers(0, 7, (n, 3)).astype(float)
    return np.full((n, 3), 2.5)


@pytest.mark.parametrize("name", ["even", "wall", "far apart", "lattice", "one place"])
@pytest.mark.parametrize("k, ub", [(1, 2.0), (1, np.inf), (3, 0.7), (20, np.inf), (5, 1.0)])
def test_against_every_distance(name, k, ub):
    """A scan that moves less and less, as in a registration, then jumps: the candidates kept from call to call must never show."""
    rng = np.random.default_rng(0)
    P = shape(name, rng)
    tree, Q = kernel.Tree(P), P[rng.permutation(len(P))[:300]] + (0 if name == "lattice" else rng.normal(0, 0.1, (300, 3)))
    for step in (0, 0, 0.5, 0.1, 0.02, 0.0, 1e-9, 3.0, 0.3, 0):
        Q = Q + step * np.array([0.6, -0.8, 0.1])
        d, j = tree.query(Q, k, ub)
        d0, j0 = by_hand(P, Q, k, ub)
        assert np.array_equal(d.reshape(d0.shape), d0) and np.array_equal(j.reshape(j0.shape), j0)
        assert np.array_equal(d, cKDTree(P).query(Q, k, distance_upper_bound=ub)[0])


def test_a_neighbour_that_was_no_candidate():
    """Two points side by side and one 1 m away: the query walks from the pair to the third, whose turn the bound has to see."""
    P = np.array([[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0], [0.03, 0, 0], [1.0, 0, 0]])
    tree = kernel.Tree(P)
    for x in np.linspace(0, 1, 101):
        d, j = tree.query(np.array([[x, 0, 0]]), 1, np.inf)
        assert (d[0], j[0]) == min((abs(x - p), i) for i, p in enumerate(P[:, 0]))


def test_jumps_and_changing_bounds():
    """Every query somewhere else, at the origin too, with a bound that grows and shrinks between calls"""
    rng = np.random.default_rng(7)
    P = rng.uniform(-3, 3, (500, 3))
    tree, places = kernel.Tree(P), [rng.uniform(-3, 3, (40, 3)), np.zeros((40, 3)), rng.uniform(-3, 3, (40, 3))]
    for n, ub in enumerate((0.4, 0.4, 2.0, 0.1, np.inf, 0.4, 0.05, 1.0, 1.0, np.inf, np.inf, 0.4)):
        for Q in (places[n % 3], places[n % 3] + 1e-3):
            d, j = tree.query(Q, 2, ub)
            d0, j0 = by_hand(P, Q, 2, ub)
            assert np.array_equal(d, d0) and np.array_equal(j, j0)


def test_the_bound_is_open_and_the_shapes_are_scipys():
    P = np.arange(12.0).reshape(4, 3)
    for tree in (kernel.Tree(P), cKDTree(P)):
        for _ in range(3):
            d, j = tree.query(P[:2] + [2.0, 0, 0], 1, distance_upper_bound=2.0)
            assert d.tolist() == [np.inf, np.inf] and j.tolist() == [4, 4]
        assert tree.query(P, 6, distance_upper_bound=np.inf)[1].shape == (4, 6) and tree.query(P, 6, distance_upper_bound=np.inf)[1][0, 4] == 4
        assert tree.query(np.zeros((0, 3)), 2, distance_upper_bound=1.0)[0].shape == (0, 2)
    assert kernel.Tree(np.zeros((0, 3))).query(P, 1, np.inf)[1].tolist() == [0] * 4
    wide = np.random.default_rng(1).normal(size=(50, 6))
    assert np.array_equal(kernel.Tree(wide[::2, ::2]).query(wide[1::2, 1::2], 2, np.inf)[1], cKDTree(wide[::2, ::2]).query(wide[1::2, 1::2], 2)[1])     # strided views


def test_what_is_refused():
    P = np.ones((30, 3))
    tree = kernel.Tree(P)
    for bad in (P[:, :2], P[0], P * np.nan, P * np.inf):
        with pytest.raises(ValueError):
            kernel.Tree(bad)
        with pytest.raises(ValueError):
            tree.query(bad, 1, 1.0)
    for k, ub in ((0, 1.0), (-1, 1.0), (1, np.nan)):
        with pytest.raises(ValueError):
            tree.query(P, k, ub)
    for k in (0, 31):
        with pytest.raises(ValueError):
            tree.covariances(k)


def test_threads_share_a_tree():
    rng = np.random.default_rng(2)
    P = rng.normal(size=(3000, 3))
    tree, Qs = kernel.Tree(P), [rng.normal(size=(2000, 3)) for _ in range(12)]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda Q: tree.query(Q, 2, 1.0), Qs * 3))
    for Q, (d, j) in zip(Qs * 3, got):
        d0, j0 = cKDTree(P).query(Q, 2, distance_upper_bound=1.0)
        assert np.array_equal(d, d0) and np.array_equal(j, j0)


def test_covariances():
    rng = np.random.default_rng(3)
    P = shape("wall", rng)
    S = rg.local_covariances(P, 12)
    j = by_hand(P, P, 12)[1]
    by_numpy = np.array([np.cov(P[i].T, bias=True) for i in j])
    assert np.abs(S - by_numpy).max() < 1e-12 * np.abs(by_numpy).max() and np.array_equal(S, S.transpose(0, 2, 1))
    with _native.off():
        assert np.array_equal(S, rg.local_covariances(P, 12))
    other = cKDTree(P + [0.5, 0, 0])                                                        # a tree over other points is not the kernel's business
    with _native.off():
        want = rg.local_covariances(P, 12, other)
    assert np.array_equal(rg.local_covariances(P, 12, rg.Tree(P + [0.5, 0, 0])), want)


def test_the_tree_of_a_cloud_is_still_scipys():
    rng = np.random.default_rng(4)
    P = rng.normal(size=(400, 3))
    tree, scipys = rg.Cloud(P).tree, cKDTree(P)
    Q = P[:50] + 0.1
    for args in (dict(), dict(k=3), dict(k=[2, 4]), dict(k=2, p=1), dict(k=2, eps=0.1), dict(k=2, workers=2), dict(distance_upper_bound=0.2)):
        for x in (Q, Q[0], Q.reshape(5, 10, 3), Q.tolist()):
            a, b = tree.query(x, **args), scipys.query(x, **args)
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.shape(a[1]) == np.shape(b[1])
    assert tree.query_ball_point(Q[0], 0.5) == scipys.query_ball_point(Q[0], 0.5)
    for twin in (pickle.loads(pickle.dumps(tree)), copy.deepcopy(tree)):
        assert isinstance(twin, rg.Tree) and np.array_equal(twin.query(Q)[1], scipys.query(Q)[1])
    flat = rg.Tree(P[:, :2])                                                                # not in space: SciPy
    assert flat.twin() is None and np.array_equal(flat.query(Q[:, :2])[1], cKDTree(P[:, :2]).query(Q[:, :2])[1])
    with _native.off():
        assert tree.twin() is None


@pytest.mark.parametrize("method", rg.METHODS)
def test_register_is_equal_bit_for_bit(method):
    rng = np.random.default_rng(5)
    P = np.r_[np.c_[rng.uniform(-10, 10, (1500, 2)), rng.normal(0, .02, 1500)], np.c_[rng.uniform(-10, 10, 900), rng.normal(5, .02, 900), rng.uniform(0, 4, 900)],
              np.c_[rng.normal(-8, .02, 900), rng.uniform(-10, 10, 900), rng.uniform(0, 4, 900)]]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = lie.exp_so3([0, 0, 0.03]), [0.3, -0.2, 0.05]
    src, tgt = rg.Cloud((P - T[:3, 3]) @ T[:3, :3]), rg.NDTMap(P) if method == "ndt" else rg.Cloud(P)
    got, info = rg.register(src, tgt, method=method)
    _native._loaded["tree"] = None                                                          # this kernel alone off
    try:
        want, info0 = rg.register(src, tgt, method=method)
    finally:
        _native._loaded["tree"] = kernel
    assert np.array_equal(got, want) and info["iterations"] == info0["iterations"] > 2 and np.abs(got - T).max() < 0.01


def test_chamfer():
    rng = np.random.default_rng(6)
    for A, B in ((rng.normal(size=(500, 3)), rng.normal(size=(300, 3))), (rng.normal(size=(500, 2)), rng.normal(size=(300, 2)))):
        got = maps.chamfer(A, B)
        with _native.off():
            assert got == maps.chamfer(A, B)
    A = np.array([[0.0, 0, 0], [1, 0, 0]])
    assert maps.chamfer(A, A + [0, 0, 0.25]) == (0.25, 0.25, 0.25)


def test_pairs_of_a_point_to_plane_step():
    """Against the search, the gathering and the Jacobian written in NumPy, bit for bit, while the scan settles; then a whole registration with the kernel and without."""
    rng = np.random.default_rng(4)
    B, N = rng.uniform(-10, 10, (4000, 3)), rng.normal(size=(4000, 3))
    tree, M = kernel.Tree(B), B[rng.permutation(len(B))[:1500]] + rng.normal(0, 0.3, (1500, 3))
    for shift in ([0.3, 0, 0], [0.05, 0, 0], [0.01, 0, 0], [0.0, 0, 0], [2.0, 0, 0]):
        P = M + shift
        d, j = cKDTree(B).query(P, distance_upper_bound=0.5)
        i = np.nonzero(np.isfinite(d))[0]
        normal, diff, jac, n = tree.pairs(M, np.array(shift), N, 0.5)
        assert n == len(i) and 0 < n < len(M)
        assert np.array_equal(normal[:n], N[j[i]]) and np.array_equal(diff[:n], P[i] - B[j[i]])
        assert np.array_equal(jac[:n], np.hstack([N[j[i]], np.cross(P[i], N[j[i]])]))
    for bad in ((M, np.zeros(2), N, 1.0), (M, np.zeros(3), N[1:], 1.0), (M, np.zeros(3), N, np.nan), (M, np.full(3, np.inf), N, 1.0)):
        with pytest.raises(ValueError):
            tree.pairs(*bad)
    tgt, src = rg.Cloud(shape("even", rng)), rg.Cloud(shape("even", np.random.default_rng(4))[::2] + 0.05)
    compiled = rg.register(src, tgt)
    with _native.off():
        plain = rg.register(src, tgt)                        # the same normals: NumPy's eigenvectors agree only as far as the matrix fixes them
    assert np.array_equal(compiled[0], plain[0]) and np.array_equal(compiled[1]["H"], plain[1]["H"]) and compiled[1]["iterations"] == plain[1]["iterations"] > 1


def _rotated(values, n=200):
    """n symmetric matrices with these eigenvalues, turned at random; the first few not turned at all."""
    Q = np.array([rotvec_to_R(v) for v in np.random.default_rng(1).normal(size=(n, 3))])
    Q[:5] = np.eye(3)
    C = np.einsum("nij,j,nkj->nik", Q, values, Q)
    return (C + C.transpose(0, 2, 1)) / 2


@pytest.mark.parametrize("scale", [1.0, 1e-300, 1e300])
@pytest.mark.parametrize("values", [(1, 2, 3), (0, 0, 1), (0, 1, 2), (1, 1, 2), (1, 2, 2), (1, 1, 1), (0, 0, 0), (-3, 0, 3), (1e-18, 1e-9, 1),
                                    (1, 1 + 1e-15, 2)])
def test_eigenvectors_of_matrices_built_from_their_eigenvalues(values, scale):
    k = kernel
    C, lam = _rotated(values) * scale, np.array(values, float) * scale           # the answer is what they were built from
    w, V = k.eigh(C)
    size = np.abs(C).max()
    assert np.abs(w - lam).max() <= 1e-14 * size
    assert np.abs(C @ V - V * w[:, None, :]).max() <= 1e-14 * size
    assert np.abs(V.transpose(0, 2, 1) @ V - np.eye(3)).max() < 1e-14


def test_eigenvectors_read_the_lower_triangle_and_leave_what_is_not_finite_to_numpy():
    k = kernel
    S = np.random.default_rng(2).normal(size=(101, 3, 3))                      # not symmetric, as NumPy takes it
    w, V = k.eigh(S)
    low = np.tril(S) + np.tril(S, -1).transpose(0, 2, 1)
    wl, Vl = np.linalg.eigh(S)
    assert np.abs(w - wl).max() < 1e-14 * np.abs(low).max() and np.abs(np.abs(V) - np.abs(Vl)).max() < 1e-9
    assert k.eigh(S[:0])[1].shape == (0, 3, 3)
    for bad in (np.nan, np.inf, -np.inf):
        for where in ((1, 0), (2, 2), (0, 1)):                                   # also above the diagonal, which is not read
            T = S.copy()
            T[(50, *where)] = bad
            assert k.eigh(T) is None
    assert k.eigh(np.zeros((1, 3, 3)))[0].tolist() == [[0, 0, 0]]
