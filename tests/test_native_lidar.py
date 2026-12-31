"""slamfoundry._native.lidar against its twins in slamfoundry.lio. Known answers that are not slamfoundry's: SciPy's k-d tree and brute
force for the neighbours, voxels and ranges counted by hand. Skipped where the kernel was not built."""
import copy
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.spatial import cKDTree

from slamfoundry import _native, lio, pose, registration

pytestmark = pytest.mark.skipif(_native.load("lidar") is None, reason="slamfoundry._native.lidar is not built or is switched off")
O = np.zeros(3)


def grid(P, cell=0.5):
    return _native.load("lidar").update(P, np.zeros((0, 3)), cell, np.inf, O, np.inf)[1]


def scene(rng, n=6000, size=12.0):
    """Walls and a floor with a little noise, and some loose points."""
    P = rng.uniform(-size, size, (n, 3))
    for a, (axis, at) in enumerate(((0, 8.0), (0, -6.0), (1, 7.0), (2, -1.7))):
        P[a * n // 5:(a + 1) * n // 5, axis] = at
    return P + rng.normal(size=P.shape) * 0.01


@pytest.mark.parametrize("k", [1, 5, 9])
@pytest.mark.parametrize("bound", [0.3, 1.0, 2.0, np.inf])
def test_neighbours_equal_scipy_and_brute_force(k, bound):
    rng = np.random.default_rng(k)
    P = scene(rng)
    Q = np.vstack([P[::20] + rng.normal(size=(300, 3)) * 0.3, rng.uniform(-30, 30, (100, 3)), [[1e7, 0, 0], [0, -1e14, 5]]])
    tree, g = cKDTree(P), grid(P)
    for step in (0, 1e-3, 1e-3, 0.05, 0.4, 1e-6, 3.0):     # the queries move: the grid re-uses what still decides them
        Q = Q + rng.normal(size=Q.shape) * step
        d, j = g.query(Q, k, bound)
        dr, jr = tree.query(Q, [*range(1, k + 1)], distance_upper_bound=bound)
        assert np.array_equal(d, dr) and np.array_equal(j[:-1], jr[:-1])     # from 1e14 away many distances are equal
    D = np.linalg.norm(Q[:, None] - P, axis=2)
    jb = np.argsort(D, axis=1)[:, :k]
    near = np.take_along_axis(D, jb, 1) < bound
    assert np.array_equal(j[:-1], np.where(near, jb, len(P))[:-1])


def test_neighbours_on_a_lattice_have_ties_on_faces_and_the_bound_is_strict():
    P = np.stack(np.meshgrid(*[np.arange(-3, 4) * 0.5] * 3, indexing="ij"), -1).reshape(-1, 3)       # on voxel faces
    g = grid(P)
    d, j = g.query(P, 7, 0.5)                                # the six next points are at exactly 0.5: not closer than it
    assert np.array_equal(j[:, 0], np.arange(len(P))) and (d[:, 0] == 0).all() and np.isinf(d[:, 1:]).all()
    d, j = g.query(P[[171]], 7, 0.51)                        # 171 is the middle: neighbours one row, column, layer away
    assert np.array_equal(P[171], O) and j.tolist() == [[171, 122, 164, 170, 172, 178, 220]]        # by hand
    assert np.array_equal(g.query(P + 0.1, 5, 1.0)[0], cKDTree(P).query(P + 0.1, 5, distance_upper_bound=1.0)[0])


def walk(g, Q):
    """What a grid says of queries that move as in a registration, as bytes: neighbours, and normal equations with their planes."""
    out = []
    for step in (0, 1e-3, 1e-3, 0.05, 0.4):
        out += g.query(Q + step, 5, 1.0)
        full, H, b, used = g.normal_equations(Q + step, 5, 1.0, 0.3, O, lio.PLANAR_GATE, lio.LINE_GATE)
        out += [np.array([full, used]), H, b]
    return b"".join(x.tobytes() for x in out)


@pytest.mark.parametrize("threads", ["1", "3"])
def test_two_callers_of_one_map(threads, monkeypatch):
    """One has the kept candidates and the other searches without them. Queries of three sizes, so that what is kept is made anew again and again."""
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "1")
    rng = np.random.default_rng(9)
    P = scene(rng, 20000)
    queries = [P[from_::6][:n] + rng.normal(0, 0.1, (n, 3)) for from_, n in ((0, 3000), (1, 3000), (2, 1700), (3, 400))]
    alone = [walk(grid(P), Q) for Q in queries]
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", threads)
    shared = grid(P)
    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(lambda i: walk(shared, queries[i % 4]) == alone[i % 4], range(64)))


@pytest.mark.parametrize("threads", ["1", "2", "7"])
def test_a_map_that_grows_between_the_searches(threads, monkeypatch):
    """Points are added by making a new grid: the one before stays as it is, also while it is searched and grown from at the same time."""
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", threads)
    rng = np.random.default_rng(10)
    k, E = _native.load("lidar"), np.zeros((0, 3))
    P, g = k.update(scene(rng), E, 0.5, 4, O, 50.0)
    Q = P[::2] + rng.normal(0, 0.1, (len(P[::2]), 3))
    with ThreadPoolExecutor(1) as other:
        for _ in range(4):
            before = walk(g, Q)
            searching = other.submit(lambda: [walk(g, Q) for _ in range(3)])
            P2, g2 = k.update(P, scene(rng, 2000), 0.5, 4, O, 50.0, g)
            assert all(x == before for x in searching.result()) and walk(g, Q) == before and len(P2) > len(P)
            P, g = P2, g2
            d, j = g.query(Q, 5, 1.0)                            # the queries of before, on the map of now: nothing kept is left over
            dr, jr = cKDTree(P).query(Q, 5, distance_upper_bound=1.0)
            assert np.array_equal(d, dr) and np.array_equal(j, jr) and walk(g, Q) == walk(k.update(P, E, 0.5, np.inf, O, np.inf)[1], Q)


@pytest.mark.parametrize("threads", ["1", "2", "7"])
def test_k_larger_than_the_map(threads, monkeypatch):
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", threads)
    rng = np.random.default_rng(12)
    P, Q = rng.uniform(-1, 1, (7, 3)), rng.uniform(-1, 1, (900, 3))
    g = grid(P)
    for k in (7, 9, 300000):                                     # the last is too many to keep candidates for
        for shift in (0, 1e-3):
            d, j = g.query(Q[:3] + shift if k > 9 else Q + shift, k, 1.5)
            dr, jr = cKDTree(P).query(Q[:3] + shift if k > 9 else Q + shift, [*range(1, k + 1)], distance_upper_bound=1.5)
            assert np.array_equal(d, dr) and np.array_equal(j, jr)
    full, H, b, used = g.normal_equations(Q, 9, 1.5, 0.3, O, lio.PLANAR_GATE, lio.LINE_GATE)
    assert full == used == 0 and not H.any() and not b.any()


def test_points_that_share_a_bin_are_told_apart():
    P = np.array([[0, 0, 0], [32.0, 0, 0], [0, 64.0, 0], [-32.0, 0, 0.1], [1000.0, 1000.0, 1000.0]])
    d, j = grid(P).query(np.array([[0.0, 0, 0.2]]), 5, np.inf)
    assert j.tolist() == [[0, 3, 1, 2, 4]] and d[0, 0] == 0.2


def test_few_points_and_no_points():
    d, j = grid(np.zeros((0, 3))).query(np.ones((2, 3)), 3, 1.0)
    assert np.isinf(d).all() and (j == 0).all()              # SciPy: the index that means "none" is the number of points
    d, j = grid(np.ones((2, 3))).query(np.ones((1, 3)), 3, 1.0)
    assert j.tolist() == [[0, 1, 2]] and np.isinf(d[0, 2])
    assert grid(np.ones((2, 3))).query(np.zeros((0, 3)), 3, 1.0)[0].shape == (0, 3)
    assert grid(np.ones((2, 3))).normal_equations(np.zeros((0, 3)), 5, 1.0, 0.3, O, 0.1, 0.05)[0] == 0


def both(f):
    got = f()
    with _native.off():
        return got, f()


@pytest.mark.parametrize("newest", [False, True])
@pytest.mark.parametrize("per_voxel", [0, 1, 2, 7, 200, np.inf])
def test_map_update_equals_numpy(per_voxel, newest):
    rng = np.random.default_rng(3)
    scans = [rng.uniform(-4, 4, (n, 3)) for n in (900, 0, 700, 700)]
    scans[2] = np.round(scans[2] * 4) / 4                    # points on the faces of the voxels, many of them twice
    scans[3] = np.repeat(scans[3], 2, axis=0)[::2]

    def run():
        m = lio.LocalMap(0.5, per_voxel, 4.5, newest)
        out = []
        for k, P in enumerate(scans):
            m.add(P, np.array([0.3 * k, 0, 0]))
            out.append(m.P)
        return out
    a, b = both(run)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not per_voxel or 0 < len(a[-1]) < 2300


def test_the_voxel_filters_equal_numpy():
    rng = np.random.default_rng(4)
    below = np.nextafter(np.arange(-6.0, 7), -9)              # just under a face of the voxels, on it, and just above
    faces = np.stack(np.meshgrid(*[np.r_[below, np.arange(-6.0, 7), np.nextafter(below, 9), -1e-300, -0.0]] * 3), -1).reshape(-1, 3)
    clouds = [rng.uniform(-40, 40, (n, 3)) for n in (0, 1, 255, 256, 257, 50000)]            # the last has nearly as many voxels as points
    clouds += [*(rng.permutation(faces) * f for f in (1, 0.7) for _ in range(5)), rng.permutation(np.repeat(clouds[4], 40, axis=0)), rng.uniform(-1, 1, (999, 3)) * (1 << 20) * 0.7,
               np.asfortranarray(clouds[4]), clouds[5][::-3], clouds[5].astype(np.float32)]
    for P in clouds:
        for size in (0.7, 1, np.float32(1.5)):
            for f in (lio.keep_first_per_voxel, registration.voxel_downsample):
                a, b = both(lambda: f(P, size))
                assert np.array_equal(a, b) and a.dtype == b.dtype and a.shape == b.shape
    for P in clouds:
        for size in (0.7, 1, np.float32(1.5)):
            a, b = both(lambda: lio.keep_central_per_voxel(P, size))
            assert np.array_equal(a, b) and a.dtype == b.dtype and a.shape == b.shape
    central = _native.load("lidar").keep_central
    assert central(np.array([[0.2, 0.5, 0.5], [0.75, 0.5, 0.5], [0.25, 0.5, 0.5], [1.5, 0.5, 0.5]]), 1.0).tolist() == [1, 3]    # by hand: 0.75 and
    assert central(np.array([[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]]), 1.0).tolist() == [0]                  # 0.25 are equally near, the first wins
    assert central(np.array([[0, 0, 0], [0, np.nan, 0]]), 1.0) is None and central(np.ones((2, 3)), 0.0) is None
    made = _native.load("lidar").keep_first
    assert made(np.array([[0.5, 0, 0], [0.9, 0, 0], [-0.1, 0, 0], [1.0, 0, 0], [-1.0, 0, 0], [0, 0, 0]]), 1.0).tolist() == [0, 2, 3]       # by hand
    means = _native.load("lidar").voxel_means
    assert means(np.array([[2.5, 0, 0], [0.5, 1, 0], [0.25, 1, 0.5], [-0.5, 7, 0]]), 1.0).tolist() == [[-0.5, 7, 0], [0.375, 1, 0.25], [2.5, 0, 0]]
    edge = float(1 << 20)
    assert made(np.array([[np.nextafter(edge, 0), 0, 0], [-np.nextafter(edge, 0), 0, 0]]), 1.0).tolist() == [0, 1]
    for bad in (edge, -edge, np.nan, np.inf, -np.inf, 1e300):
        assert made(np.array([[0, 0, 0], [0, bad, 0]]), 1.0) is None and means(np.array([[0, 0, 0], [0, bad, 0]]), 1.0) is None
    assert made(np.ones((2, 3)), np.nan) is None and made(np.ones((2, 3)), 0.0) is None


def test_a_map_that_was_changed_by_hand_is_updated_as_it_is():
    rng = np.random.default_rng(8)
    scans = [rng.uniform(-6, 6, (n, 3)) for n in (3000, 500, 500, 500, 500, 9000, 500)]

    def run():
        m = lio.LocalMap(0.5, 2, 7.0)
        out = []
        for k, P in enumerate(scans):
            if k == 2:
                m.P[5:50, 0] += 0.3                          # in place: the grid does not see it
            if k == 3:
                m.P = m.P[::-1].copy()
            if k == 4:
                m.per_voxel = 1
            m.add(P, np.array([0.2 * k, 0, 0]))              # the sixth makes more columns necessary
            out += [m.P, m.tree.query(scans[0], 3)[0]]
            if _native.load("lidar"):
                assert np.array_equal(m._grid().query(scans[0], 3, np.inf)[0], out[-1])
        return out
    a, b = both(run)
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and len(a[-2]) > 5000


def test_map_update_by_hand():
    m = lio.LocalMap(1.0, 1, 5.0)
    m.add([[0.5, 0.5, 0.5], [0.9, 0.1, 0.0], [1.0, 0.5, 0.5], [-0.1, 0.5, 0.5], [0, 0, 5.0], [0, 0, -4.9]], O)
    assert m.P.tolist() == [[0.5, 0.5, 0.5], [1.0, 0.5, 0.5], [-0.1, 0.5, 0.5], [0, 0, -4.9]]     # 5.0 is not within 5
    m.add([[0.6, 0.6, 0.6], [2.5, 0, 0]], [1.0, 0, 0])       # the first voxel is taken; -4.9 is now 5.001 away
    assert m.P.tolist() == [[0.5, 0.5, 0.5], [1.0, 0.5, 0.5], [-0.1, 0.5, 0.5], [2.5, 0, 0]]


@pytest.mark.filterwarnings("ignore:invalid value encountered in cast")
@pytest.mark.parametrize("bad", [np.nan, np.inf, 1.2e6])
def test_what_the_grid_does_not_take_goes_to_numpy(bad):
    P = np.random.default_rng(0).uniform(-3, 3, (200, 3))
    P[7, 1] = bad                                            # 1.2e6 is beyond the 2^20 voxels of voxel_keys

    def run():
        m = lio.LocalMap(1.0, 2, 1e9)
        m.add(P, O)
        return m.P, m.tree.query(P[:5], 3, distance_upper_bound=1.0)[1], lio.scan_to_map(P[:5], m, np.eye(4))[0]
    a, b = both(run)
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and 0 < len(a[0]) < 200


def two_views():
    rng = np.random.default_rng(5)
    m = lio.LocalMap(0.4, 3, 1e9)
    m.add(scene(rng), O)
    T = pose.make_T(pose.rotvec_to_R([0.01, -0.02, 0.05]), [0.2, -0.1, 0.05])
    return m, pose.transform(pose.inv_T(T), scene(np.random.default_rng(6), 1500)), T


def test_normal_equations_equal_numpy_and_numba():
    pytest.importorskip("numba", reason="the extra `fast` is not installed")
    m, src, _ = two_views()
    o = np.array([0.3, 0.2, 0.1])
    g = m._grid()
    for P in (src, src + 1e-3, src + 1e-3, src[::2]):        # the third call finds every plane already fitted
        full, H, b, used = g.normal_equations(P, 5, 1.0, 0.3, o, lio.PLANAR_GATE, lio.LINE_GATE)
        d, j = m.tree.query(P, 5, distance_upper_bound=1.0)
        ok = np.isfinite(d[:, -1])
        H1, b1, used1 = lio._p2pl_normal_equations(P[ok], m.P[j[ok]], 0.3, o)
        N, C, planar = lio.plane_fit(m.P[j[ok]])
        N, C, X = N[planar], C[planar], P[ok][planar]
        r = np.einsum("ij,ij->i", N, X - C)
        xi, H2, _ = lio.p2pl_weighted_step(X, N, C, lio.gm_weight(r, 0.3), o)
        assert full == ok.sum() and used == used1 == planar.sum() and 100 < used < full
        assert np.abs(H - H1).max() < 1e-12 * np.abs(H).max() and np.abs(b - b1).max() < 1e-12 * np.abs(b).max()
        assert np.abs(H - H2).max() < 1e-9 * np.abs(H).max() and np.abs(np.linalg.solve(H, -b) - xi).max() < 1e-9


def test_registration_lands_on_the_true_pose_and_on_the_numpy_one():
    pytest.importorskip("numba", reason="the extra `fast` is not installed")
    m, src, T_true = two_views()
    (T, a), (Tn, b) = both(lambda: lio.scan_to_map(src, m, np.eye(4)))
    assert a["iterations"] == b["iterations"] > 3 and a["inliers"] == b["inliers"]
    assert np.abs(T - Tn).max() < 1e-12 and np.abs(T - T_true).max() < 0.01       # the scene's noise is 0.01 m
    x, y = both(lambda: lio.p2pl_rows(pose.transform(T, src), src, T[:3, :3], m, 1.0))
    assert all(np.array_equal(u, v) for u, v in zip(x, y))


def test_a_registration_without_matches_stops_as_in_numpy():
    m, src, _ = two_views()
    T, info = lio.scan_to_map(src + 500, m, np.eye(4))
    assert np.array_equal(T, np.eye(4)) and info == dict(iterations=1, inliers=0, H=None, share=0.0, stopped="too_few_pairs")


def test_the_tree_stays_an_attribute_and_the_map_can_be_copied():
    m, src, _ = two_views()
    assert lio.LocalMap().tree is None
    assert m.tree is m.tree and np.array_equal(m.tree.data, m.P)
    before = m.tree
    m.add(np.array([[50.0, 0, 0]]), O)
    assert m.tree is not before and m.tree.n == len(m.P)
    T = lio.scan_to_map(src, m, np.eye(4))[0]
    for other in (copy.deepcopy(m), pickle.loads(pickle.dumps(m))):
        assert np.array_equal(lio.scan_to_map(src, other, np.eye(4))[0], T) and other.tree.n == len(m.P)


def test_views_and_other_types_are_copied_and_wrong_shapes_refused():
    k = _native.load("lidar")
    P = np.random.default_rng(1).uniform(-3, 3, (400, 6))
    Q = np.asfortranarray(P[::3, ::2])
    assert np.array_equal(grid(P[::2, ::-2]).query(Q, 4, 1.0)[1], grid(P[::2, ::-2].copy()).query(Q.copy(), 4, 1.0)[1])
    a, b = both(lambda: (lambda m: m.add(P[:, :3].astype(np.float32), O) or m.P)(lio.LocalMap(0.5)))
    assert np.array_equal(a, b)
    g, E = grid(P[:, :3]), np.zeros((0, 3))
    for call in (lambda: k.update(P, E, 0.5, 2, O, 9.0), lambda: k.update(E, P[0], 0.5, 2, O, 9.0),
                 lambda: k.update(E, E, 0.5, 2, np.zeros(2), 9.0), lambda: k.keep_first(P, 0.5), lambda: k.voxel_means(P, 0.5), lambda: k.update(E, E, 0.0, 2, O, 9.0),
                 lambda: k.update(E, E, np.nan, 2, O, 9.0), lambda: g.query(P, 5, 1.0), lambda: g.query(P[:, :3], 0, 1.0),
                 lambda: g.query(np.full((1, 3), np.nan), 5, 1.0), lambda: g.normal_equations(P, 5, 1.0, 0.3, O, 0.1, 0.05),
                 lambda: g.normal_equations(P[:, :3], 5, 1.0, 0.3, np.zeros(4), 0.1, 0.05)):
        with pytest.raises(ValueError):
            call()
