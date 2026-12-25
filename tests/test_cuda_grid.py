"""slamfoundry._native.grid_cuda, a whole scan match on the GPU, against the CPU code and against poses scored one by one. Skipped
where it is not built or there is no card."""
import numpy as np
import pytest

from slamfoundry import _native, grid
from test_cuda import cuda, usable                            # cuda: a fixture that switches the CUDA kernels on

pytestmark = pytest.mark.skipif(not usable("grid"), reason="grid_cuda is not built, or there is no card")
kernel = _native.load("grid_cuda")


def room(rng, n, half=(7.0, 4.0)):
    """n points on the walls of a room and on a bar inside it."""
    s, t = rng.integers(0, 5, n), rng.uniform(-1, 1, n)
    x = np.choose(s, [t * half[0], t * half[0], np.full(n, -half[0]), np.full(n, half[0]), 1 + t])
    return np.c_[x, np.choose(s, [np.full(n, -half[1]), np.full(n, half[1]), t * half[1], t * half[1], 1 + t / 2])]


def seen_from(x, P):
    return grid.transform(grid.between(x, np.zeros(3)), P)


def both(calls, monkeypatch, *a, **kw):
    """grid.match on the GPU and on the CPU, which must agree in every bit; the result, and whether the GPU did it."""
    out = []
    monkeypatch.setitem(_native._loaded, "grid_cuda", type("Spy", (), {
        "match": staticmethod(lambda *b: out.append(kernel.match(*b)) or out[-1])}))
    got = grid.match(*a, **kw)
    monkeypatch.setattr(_native, "_cuda", False)
    want = grid.match(*a, **kw)
    monkeypatch.setattr(_native, "_cuda", True)
    calls.append(out[-1] is not None if out else False)
    assert np.array_equal(got[0], want[0]) and got[2].keys() == want[2].keys()
    assert (got[1] is None) == (want[1] is None) and (want[1] is None or np.array_equal(got[1], want[1]))
    for k in want[2]:
        assert np.array_equal(got[2][k], want[2][k]), k
    return got


def test_by_hand(cuda):
    # two points in the middle of cells, moved by 3 and -2 cells: both fall on a reference point, at distance 0
    ref = np.array([[5.05, 2.05], [25.05, 2.05]])
    pose, _, info = grid.match(ref, ref - [0.3, -0.2], np.zeros(3), refine=False)
    assert np.allclose(pose, [0.3, -0.2, 0], atol=1e-12) and info["score"] == 0 and info["index"][1:] == (3, -2)
    # one of the two has no reference point near it: it scores the floor, -0.6^2 / (2 0.2^2)
    lone = kernel.match(ref[:1], ref, [0.0], np.zeros(3), np.zeros(2), (300, 100), 0.1, 0.01, grid._stamp(6, 0.1, 0.2, 0.6)[0],
                        -4.5, 0, 1, 2)
    assert lone[:3] == ((0, 0, 0), -4.5, 2) and lone[4][1, 1, 1] == -4.5
    # a step of one cell moves the other point 0.1 m away from its reference: -0.1^2 / (2 0.2^2) = -0.125
    assert np.allclose(lone[4][1, [0, 2, 1, 1], [1, 1, 0, 2]], -4.625, atol=1e-7)


@pytest.mark.parametrize("n, kw", [
    (400, {}), (400, {"refine": False}), (1, {}), (40, {"coarse": 1, "win_xy": 0.5}), (40, {"coarse": 100}),
    (300, {"coarse": 5, "win_xy": 3.3}), (300, {"win_xy": 0.0}), (200, {"win_xy": 0.1, "coarse": 3, "d_max": 1.6}),
    (200, {"win_th": np.pi, "dth": 0.05}), (200, {"res": 0.25, "sigma": 0.3, "d_max": 1.0}), (200, {"d_max": 0.05})])
def test_match_equals_the_cpu(cuda, monkeypatch, n, kw):
    # d_max 1.6 with a small window: the values reach the edge of the table. win_th pi: points leave the table
    rng, used = np.random.default_rng(n + len(kw)), []
    for x in ([0.33, -0.21, 0.03], [-1.2, 0.8, -0.06]):
        ref = room(rng, 3 * n)
        both(used, monkeypatch, ref, seen_from(x, ref[::3]), np.array([0.1, -0.05, 0.01]), **kw)
    assert all(used)                                              # the GPU did them


def test_finds_the_known_motion(cuda):
    ref, x = room(np.random.default_rng(1), 1500), np.array([0.33, -0.21, 0.03])
    assert np.abs(grid.match(ref, seen_from(x, ref[::3]), np.zeros(3))[0] - x).max() < 0.05      # half a cell


def test_equal_scores_give_the_same_pose(cuda, monkeypatch):
    rng, used = np.random.default_rng(2), []                      # a few points: many poses tie, and the order decides
    for k in range(40):
        ref, P = rng.uniform(-3, 3, (2, 2)), rng.uniform(-3, 3, (1 + k % 3, 2))
        both(used, monkeypatch, ref, P, np.zeros(3), coarse=1 + k % 9, d_max=0.1 + 0.1 * (k % 4))
    assert all(used)


def test_equals_every_pose_scored_one_by_one(cuda):
    rng = np.random.default_rng(3)
    ref, P, x0 = room(rng, 60), room(rng, 15), np.array([0.2, 0.1, 0.3])
    pose, _, info = grid.match(ref, P, x0, win_xy=0.4, win_th=0.05, dth=0.01, coarse=3)
    lo = np.minimum(ref.min(0), grid.transform(x0, P).min(0)) - 1.4
    o = np.floor(lo / 0.1) * 0.1 - 0.2
    cell = lambda X: np.floor((X - o) / 0.1)

    def one(t, a, b):
        c = cell(grid.transform((x0[0], x0[1], x0[2] + 0.01 * (t - 5)), P)) + [a, b]
        d = np.linalg.norm(c[:, None] - cell(ref), axis=2).min(1) * 0.1
        return np.maximum(-d ** 2 / 0.08, -4.5).sum()
    S = {(t, a, b): one(t, a, b) for t in range(11) for a in range(-4, 5) for b in range(-4, 5)}
    assert info["full"] == len(S) and np.isclose(max(S.values()), info["score"], rtol=1e-6)
    assert np.isclose(S[info["index"]], info["score"], rtol=1e-6)


def test_a_point_on_the_edge_of_a_cell_goes_to_the_cpu(cuda, monkeypatch):
    # the scan point (0, 0) stays at x0, on the corner of a cell, at every angle: rounding would decide
    used, ref = [], room(np.random.default_rng(4), 200)
    both(used, monkeypatch, ref, np.r_[seen_from([0.2, 0.1, 0.02], ref), [[0.0, 0.0]]], np.zeros(3), res=0.125)
    assert used == [False]


def test_what_does_not_fit_goes_to_the_cpu(cuda, monkeypatch):
    used, ref = [], room(np.random.default_rng(5), 100)
    both(used, monkeypatch, ref, ref, np.zeros(3), d_max=3.0, sigma=0.21, win_xy=0.5)      # from -102 to -0.11: 34 bits
    both(used, monkeypatch, ref, ref, np.zeros(3), d_max=7.0, win_xy=0.5)
    both(used, monkeypatch, ref, ref, np.zeros(3), coarse=None, win_xy=0.5)
    assert used == [False] * 3


GOOD = dict(ref=np.ones((3, 2)), scan=np.ones((4, 2)) * 1.03, angles=np.array([0.0, 0.1]), x0=np.zeros(3), origin=np.zeros(2),
            shape=(40, 50), res=0.1, dth=0.1, values=grid._stamp(6, 0.1, 0.2, 0.6)[0], floor=-4.5, w=3, f=2, pad=2)


def test_not_finite_or_empty_is_left_to_the_cpu():
    assert kernel.match(**GOOD) is not None
    for k in ("ref", "scan", "angles", "x0", "origin", "values"):
        for v in (np.nan, np.inf, -np.inf):
            bad = GOOD[k].copy()
            bad[(1,) * bad.ndim] = v
            assert kernel.match(**{**GOOD, k: bad}) is None, k
    for bad in ({"scan": np.zeros((0, 2))}, {"angles": np.zeros(0)}, {"shape": (4, 50)}, {"shape": (1 << 20, 1 << 20)},
                {"w": 1 << 20}, {"f": 1 << 20}, {"values": -GOOD["values"]}):
        assert kernel.match(**{**GOOD, **bad}) is None, bad
    assert kernel.match(**{**GOOD, "ref": np.zeros((0, 2))})[1] == -4.5 * 4
    assert kernel.match(**{**GOOD, "ref": np.full((3, 2), 1e300), "scan": GOOD["scan"] * 1e9}) is not None


def test_wrong_input_is_refused():
    for bad in ({"ref": np.ones(2)}, {"ref": np.ones((3, 3))}, {"scan": np.ones((4, 3))}, {"angles": np.ones((2, 1))},
                {"x0": np.ones(1)}, {"origin": np.ones(3)}, {"values": np.zeros((4, 4), np.float32)},
                {"values": np.zeros((3, 5), np.float32)}, {"w": -1}, {"f": 0}, {"pad": 0}, {"res": 0.0}, {"res": np.nan},
                {"w": 1 << 40}):
        with pytest.raises(ValueError):
            kernel.match(**{**GOOD, **bad})
    with pytest.raises(TypeError):
        kernel.match(**{**GOOD, "values": GOOD["values"].astype(float)})


def test_other_layouts_and_repeated_runs(cuda):
    rng = np.random.default_rng(6)
    ref = room(rng, 900)
    P = seen_from([0.2, -0.3, 0.02], ref[::3])
    first = grid.match(ref, P, np.zeros(3))
    for a, b in ((ref, P),) * 5 + ((np.asfortranarray(ref), np.repeat(P, 2, 0)[::2]),):
        again = grid.match(a, b, np.zeros(3))
        assert all(np.array_equal(again[k], first[k]) for k in (0, 1)) and again[2]["score"] == first[2]["score"]
