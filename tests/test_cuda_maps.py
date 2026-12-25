"""slamfoundry._native.maps_cuda, the occupancy map built on the GPU, against the CPU code. Known answers that are not slamfoundry's:
beams counted by hand, dense sampling of the beams. Skipped where the kernel is not built or there is no card."""
from types import SimpleNamespace

import numpy as np
import pytest

from slamfoundry import _native, maps
from test_cuda import cuda, usable  # noqa: F401

pytestmark = pytest.mark.skipif(not usable("maps"), reason="maps_cuda is not built, or there is no card")
ODDS = maps.L_OCC, maps.L_FREE, maps.L_MIN, maps.L_MAX


def tiles(v, *most):
    return _native.load("maps_cuda").Tiles(v, *ODDS, *most)


def both(poses, scans, v, *ranges):
    """build on the GPU, whatever the size, and with the NumPy code; keys and log-odds equal bit for bit."""
    a = maps.build(poses, scans, v, *ranges)
    with _native.off():
        b = maps.build(poses, scans, v, *ranges)
    assert a.keys.dtype == b.keys.dtype and a.keys.tobytes() == b.keys.tobytes()
    assert a.l.dtype == b.l.dtype and a.l.tobytes() == b.l.tobytes()
    return a


def drive(n, points, spread, seed=0):
    """n random scans from random poses."""
    from slamfoundry.pose import rotvec_to_R
    rng = np.random.default_rng(seed)
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = [rotvec_to_R(w) for w in rng.normal(size=(n, 3))]
    T[:, :3, 3] = rng.normal(size=(n, 3)) * 3
    return T, [rng.normal(size=(points, 3)) * spread for _ in T]


@pytest.fixture
def always(cuda, monkeypatch):  # noqa: F811
    monkeypatch.setattr(maps, "_GPU_FROM", 0)


@pytest.fixture
def no_cpu(monkeypatch):
    """The C++ kernel is hidden, so a build that leaves the GPU ends in _Rows.integrate, which is counted."""
    calls, real = [], maps._Rows.integrate
    monkeypatch.setattr(maps._Rows, "integrate", lambda *a: calls.append(1) or real(*a))
    monkeypatch.setitem(_native._loaded, "maps", None)
    return calls


def test_beams_by_hand():
    # one beam ends in voxel 2, the other passes through it to voxel 5; the second point in voxel 5 casts none
    m = tiles(1.0)
    P = np.array([[2.5, 0.5, 0.5], [5.5, 0.5, 0.5], [5.9, 0.9, 0.1]])
    for _ in range(6):
        assert m.add(np.full(3, 0.5), P)
    keys, l = m.arrays()
    assert maps.unpack(keys).tolist() == [[i, 0, 0] for i in range(6)]
    assert l.tolist() == [-2, -2, 3.5, -2, -2, 3.5]              # 6 times -0.4 and 0.85, clamped


@pytest.mark.parametrize("v", [0.05, 0.3, 1.0, 7.0])
def test_equal_to_numpy_on_random_scans(always, no_cpu, v):
    for spread in ([3, 3, 3], [9, 9, 0.5], [0, 5, 5], [0, 0, 4]):              # also beams in a plane and along an axis
        T, scans = drive(5, 700, spread, int(100 * v))
        both(T, scans, v)
        assert len(no_cpu) == 5                                  # those of the NumPy build: none left the GPU
        no_cpu.clear()


def test_ties_on_voxel_corners(always):
    # origin and ends on a lattice of half voxels: beams run through edges and corners, where the first axis goes first
    g = np.arange(-4, 5) * 0.5
    P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    T = np.tile(np.eye(4), (3, 1, 1))
    T[:, :3, 3] = [0.0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0]
    both(T, [P] * 3, 1.0)
    for p in P[::29]:
        both(T, [p[None]] * 3, 1.0)


def test_misses_nothing_that_dense_sampling_finds():
    rng = np.random.default_rng(5)
    o, P, s = np.array([0.1, 0.2, -0.3]), rng.normal(size=(60, 3)) * 4, np.linspace(0, 1, 5001)[:, None]
    m = tiles(0.3)
    assert m.add(o, P)
    for p in P:
        assert np.isin(maps.voxel_keys(o + s * (p - o), 0.3), m.arrays()[0]).all()


def test_order_of_scans_matters_and_is_kept(always):
    # hits then misses, and the other way round, end apart because of the clamping
    T, near, far = np.tile(np.eye(4), (20, 1, 1)), np.array([[2.5, 0.5, 0.5]]), np.array([[5.5, 0.5, 0.5]])
    T[:, :3, 3] = 0.5
    ends = [both(T, x, 1.0).l[2] for x in ([near - 0.5] * 10 + [far - 0.5] * 10, [far - 0.5] * 10 + [near - 0.5] * 10)]
    assert ends == [pytest.approx(-0.5), 3.5]


def test_a_growing_map(monkeypatch):
    T, scans = drive(30, 2000, [20, 20, 2])
    T[:, 0, 3] += 25 * np.random.default_rng(0).permutation(30)  # new tiles before, between and after the old ones
    m = tiles(0.2)
    assert all(m.add(S[:3, 3], maps._in_map(S, X, 2.0, 60.0)) for S, X in zip(T, scans))
    monkeypatch.setattr(_native, "_cuda", False)                 # against the C++ code, which test_native_maps checks
    ref, (keys, l) = maps.build(T, scans, 0.2, 2.0, 60.0), m.arrays()
    assert keys.tobytes() == ref.keys.tobytes() and l.tobytes() == ref.l.tobytes()
    assert len(keys) > 64 * 2 ** 16                              # more than one piece of device memory


def test_two_builds_give_the_same_bits(always):
    T, scans = drive(6, 5000, [20, 20, 2])
    a, b = (maps.build(T, scans, 0.1) for _ in range(2))
    assert a.keys.tobytes() == b.keys.tobytes() and a.l.tobytes() == b.l.tobytes()


def test_other_input(always, no_cpu):
    T, scans = drive(3, 400, [5, 5, 1])
    want = both(T, scans, 0.3)
    m = tiles(0.3)
    for S, X in zip(T, scans):                                   # strided and Fortran order
        assert m.add(np.repeat(S[:3, 3], 2)[::2], np.asfortranarray(maps._in_map(S, X, 0, np.inf)))
    assert np.array_equal(m.arrays()[0], want.keys) and np.array_equal(m.arrays()[1], want.l)
    empty = np.zeros((0, 3))
    both(T, [scans[0], empty, scans[2]], 0.3)
    assert len(both(T, [empty] * 3, 0.3).keys) == 0 and len(both(T[:0], [], 0.3).keys) == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e300, 2.0 ** 20, -2.0 ** 20 - 1, 5e5])      # the last: too large a box
def test_a_scan_that_does_not_fit_leaves_the_map_as_it_was(bad):
    T, scans = drive(2, 300, [5, 5, 1])
    m = tiles(1.0)
    assert m.add(T[0, :3, 3], scans[0])
    was = m.arrays()
    P = scans[1].copy()
    P[7] = bad, -bad if abs(bad) < 1e6 else 0, bad if bad == 5e5 else 0
    assert not m.add(T[1, :3, 3], P)
    assert all(np.array_equal(a, b) for a, b in zip(m.arrays(), was))
    assert not tiles(0.0).add(np.zeros(3), P) and not tiles(np.nan).add(np.zeros(3), P)


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("most", [1, 300, 700])
def test_a_map_that_does_not_fit_is_finished_on_the_cpu(always, monkeypatch, most, compiled):
    if not compiled:
        monkeypatch.setitem(_native._loaded, "maps", None)
    T, scans = drive(8, 300, [6, 6, 1])
    whole = both(T, scans, 0.3)
    answers, real = [], _native.load("maps_cuda").Tiles

    class Small:
        def __init__(self, v, *odds):
            self.t = real(v, *odds, most)
            self.arrays = self.t.arrays

        def add(self, o, P):
            answers.append(self.t.add(o, P))
            return answers[-1]
    monkeypatch.setitem(_native._loaded, "maps_cuda", SimpleNamespace(Tiles=Small))
    m = both(T, scans, 0.3)
    assert answers[-1] is False and sum(answers) == len(answers) - 1 < 8
    assert np.array_equal(m.keys, whole.keys)


def test_scans_from_a_generator_survive_the_change(always, monkeypatch):
    T, scans = drive(5, 300, [6, 6, 1])
    scans[2] = scans[2].astype(np.float32)                       # not for the GPU, nor for the C++ code
    a = maps.build(T, (X for X in scans), 0.3)
    b = both(T, scans, 0.3)
    assert np.array_equal(a.keys, b.keys) and np.array_equal(a.l, b.l)


def test_small_scans_stay_on_the_cpu(cuda, monkeypatch):  # noqa: F811
    def never(*a):
        raise AssertionError("on the GPU")
    monkeypatch.setitem(_native._loaded, "maps_cuda", SimpleNamespace(Tiles=never))
    T, scans = drive(2, 900, [5, 5, 1])
    maps.build(T, scans, 0.2)
    with pytest.raises(AssertionError):
        maps.build(T, [np.tile(X, (2, 1)) for X in scans], 0.2)


def test_wrong_shapes_are_refused():
    m = tiles(0.5)
    for o, P in ((np.zeros(2), np.zeros((4, 3))), (np.zeros(3), np.zeros((4, 2))), (np.zeros(3), np.zeros(3))):
        with pytest.raises(ValueError):
            m.add(o, P)
