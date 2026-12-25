"""slamfoundry._native.maps against its twin in slamfoundry.maps. Known answers that are not slamfoundry's: rays counted by hand, dense
sampling of the beams. Skipped where the kernel was not built."""
import numpy as np
import pytest

from slamfoundry import _native, maps

kernel = _native.load("maps")
pytestmark = pytest.mark.skipif(kernel is None, reason="slamfoundry._native.maps is not built or is switched off")
ODDS = maps.L_OCC, maps.L_FREE, maps.L_MIN, maps.L_MAX


def both(o, P, v):
    a = kernel.scan_update(o, P, v)
    with _native.off():
        b = maps.scan_update(o, P, v)
    assert all(x.dtype == y.dtype and np.array_equal(x, y) for x, y in zip(a, b))
    return a


def test_beams_by_hand():
    # one beam ends in voxel 2, the other passes through it to voxel 5; the second point in voxel 5 casts none
    hit, free = both([0.5, 0.5, 0.5], np.array([[2.5, 0.5, 0.5], [5.5, 0.5, 0.5], [5.9, 0.9, 0.1]]), 1.0)
    assert maps.unpack(hit).tolist() == [[2, 0, 0], [5, 0, 0]]
    assert maps.unpack(free).tolist() == [[0, 0, 0], [1, 0, 0], [3, 0, 0], [4, 0, 0]]


@pytest.mark.parametrize("v", [0.05, 0.3, 1.0, 7.0])
def test_equal_to_numpy_on_random_scans(v):
    rng = np.random.default_rng(int(100 * v))
    for scale in ([3, 3, 3], [9, 9, 0.5], [0, 5, 5], [0, 0, 4]):              # also beams in a plane and along an axis
        o = rng.uniform(-3, 3, 3)
        both(o, o + rng.normal(size=(400, 3)) * scale, v)


def test_ties_on_voxel_corners():
    # origin and ends on a lattice of half voxels: beams run through edges and corners, where the first axis goes first
    g = np.arange(-4, 5) * 0.5
    P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    for o in ([0.0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0]):
        both(o, P, 1.0)
        for p in P[::7]:
            both(o, p[None], 1.0)


def test_misses_nothing_that_dense_sampling_finds():
    rng = np.random.default_rng(5)
    o, P, s = np.array([0.1, 0.2, -0.3]), rng.normal(size=(60, 3)) * 4, np.linspace(0, 1, 5001)[:, None]
    known = np.concatenate(both(o, P, 0.3))
    for p in P:
        assert np.isin(maps.voxel_keys(o + s * (p - o), 0.3), known).all()


def test_input_of_other_layouts():
    P = np.random.default_rng(6).normal(size=(50, 6)) * 3
    want = both(np.zeros(3), P[:, ::2].copy(), 0.5)
    for Q in (P[:, ::2], np.asfortranarray(P[:, ::2])):
        assert all(map(np.array_equal, both(np.zeros(3), Q, 0.5), want))
    for x in both(np.zeros(3), np.zeros((0, 3)), 0.5):
        assert x.shape == (0,)


def test_wrong_shapes_are_refused():
    for o, P in ((np.zeros(2), np.zeros((4, 3))), (np.zeros(3), np.zeros((4, 2))), (np.zeros(3), np.zeros(3))):
        with pytest.raises(ValueError):
            kernel.scan_update(o, P, 0.5)


@pytest.mark.parametrize("o, p, v", [(0, np.nan, 1), (0, np.inf, 1), (np.nan, 1, 1), (0, 1, 0), (0, 2.0 ** 20, 1),
                                     (-2.0 ** 20, 0, 1), (0, 1e300, 1), (0, 1000, 0.002), (0, 1, np.nan)])
def test_what_does_not_fit_is_left_to_numpy(o, p, v):
    assert kernel.scan_update(np.full(3, float(o)), np.full((1, 3), float(p)), v) is None


def test_single_precision_goes_to_numpy(monkeypatch):
    # hits are found in float32 and beams in float64, and 0.3 / 0.1 is 3 in one and 2.9999... in the other: the beam of
    # the outermost point may then end one voxel outside the box of the hits
    P = (np.random.default_rng(7).integers(-40, 40, (300, 3)) * 0.1).astype(np.float32)
    parts = [P] + [P[k:k + 1] for k in range(100)]
    got = [maps.scan_update(np.zeros(3), Q, 0.1) for Q in parts]
    monkeypatch.setattr(maps, "_BOX", 0)
    want = [maps.scan_update(np.zeros(3), Q, 0.1) for Q in parts]
    assert all(np.array_equal(a, b) for x, y in zip(got, want) for a, b in zip(x, y))


def test_the_large_box_path_of_numpy(monkeypatch):
    P = np.random.default_rng(8).normal(size=(300, 3)) * 5
    monkeypatch.setattr(maps, "_BOX", 0)                         # sorts the keys of maps.traverse, the plain traversal
    assert len(both(np.ones(3), P, 0.4)[1]) > 1000


def test_tiles_equal_the_plain_map():
    # OccupancyMap.integrate is the reference; keys of every kind of place, a map that grows, and one that is taken over
    rng = np.random.default_rng(3)
    m, a, b = maps.OccupancyMap(1.0), kernel.Tiles(1.0, *ODDS), kernel.Tiles(1.0, *ODDS)
    for k in range(12):
        keys = np.unique(maps.pack(rng.integers(-2 ** 20, 2 ** 20, (50, 3)) if k % 3 == 0 else rng.integers(-9, 9, (900, 3))))
        hit = rng.random(len(keys)) < 0.3
        for x in (m, a, b):
            x.integrate(keys[hit], keys[~hit])
        if k == 5:
            b = kernel.Tiles(1.0, *ODDS)
            b.put(m.keys, m.l)
    for x in (a, b):
        keys, l = x.arrays()
        assert np.array_equal(keys, m.keys) and l.tobytes() == m.l.tobytes()


def test_tiles_refuse_wrong_input():
    m, none = kernel.Tiles(1.0, *ODDS), np.zeros(0, int)
    for f in (lambda: m.integrate(np.array([-1]), none), lambda: m.integrate(none, np.zeros((2, 2), int)),
              lambda: m.put(np.array([3, 4]), np.zeros(1)), lambda: m.put(np.array([-3]), np.zeros(1)),
              lambda: m.add(np.zeros(2), np.zeros((4, 3))), lambda: m.add(np.zeros(3), np.zeros((4, 2)))):
        with pytest.raises(ValueError):
            f()
    assert not m.add(np.zeros(3), np.full((1, 3), np.nan)) and [len(x) for x in m.arrays()] == [0, 0]


def test_the_map_is_the_same():
    rng = np.random.default_rng(9)
    T = np.tile(np.eye(4), (4, 1, 1))
    T[:, :3, 3] = rng.normal(size=(4, 3))
    scans = [rng.normal(size=(500, 3)) * 5 for _ in T]
    a = maps.build(T, scans, 0.4, 1.0, 12.0)
    with _native.off():
        b = maps.build(T, scans, 0.4, 1.0, 12.0)
    assert np.array_equal(a.keys, b.keys) and np.array_equal(a.l, b.l)
