"""slamfoundry._native.grid against its twin in slamfoundry.grid, and both against every pose scored one by one. Skipped where the
kernel was not built."""
import numpy as np
import pytest
from scipy import ndimage

from slamfoundry import _native, grid

kernel = _native.load("grid")
native = pytest.mark.skipif(kernel is None, reason="slamfoundry._native.grid is not built or is switched off")


def table(rng, shape=(60, 47), n=25):
    """A log-likelihood table with its floor at the edge, made without grid.Table."""
    hit = np.ones(shape, bool)
    hit[rng.integers(8, shape[0] - 8, n), rng.integers(8, shape[1] - 8, n)] = False
    return np.maximum(-(ndimage.distance_transform_edt(hit) * 0.1) ** 2 / 0.08, -4.5).astype(np.float32)


def every_pose(L, cells, w):
    """The score of every pose, one table read at a time, an index beyond the table reading its nearest cell."""
    sh = np.arange(-w, w + 1)
    return np.array([[[sum(float(L[min(max(i + a, 0), L.shape[0] - 1), min(max(j + b, 0), L.shape[1] - 1)]) for i, j in c)
                       for b in sh] for a in sh] for c in cells])


@native
@pytest.mark.parametrize("w, f", [(0, 1), (0, 4), (3, 1), (3, 2), (4, 3), (5, 8), (4, 9), (3, 100)])
def test_search_equals_numpy_and_every_pose(w, f):
    rng = np.random.default_rng(10 * w + f)
    for spread in (0, 30):                                       # 30: many cells fall outside the table
        L = table(rng)
        cells = rng.integers([-spread, -spread], [60 + spread, 47 + spread], (5, 17, 2))
        got = kernel.search(L, cells, w, f)
        with _native.off():
            assert got == grid._two_level(L, cells, w, f)
        S = every_pose(L, cells, w)
        (t, a, b), score, n, broken = got
        assert score == S.max() == S[t, a + w, b + w] and broken == 0 and n >= 5 * (-(-(2 * w + 1) // f)) ** 2


@native
def test_equal_scores_give_the_same_pose():
    # few distinct values: many blocks and poses tie, and the order of the search decides
    rng = np.random.default_rng(1)
    for _ in range(50):
        L = -rng.integers(0, 2, (30, 30)).astype(np.float32)
        cells = rng.integers(0, 30, (6, 3, 2))
        with _native.off():
            want = grid._two_level(L, cells, 6, 4)
        assert kernel.search(L, cells, 6, 4) == want


@native
def test_cells_far_away_and_other_layouts():
    rng = np.random.default_rng(2)
    L = table(rng)
    cells = rng.integers(0, 47, (3, 10, 2))
    cells[1, 2], cells[2, 3] = [np.iinfo(np.int64).min, 5], [7, np.iinfo(np.int64).max]
    want = kernel.search(L, cells, 4, 3)
    assert kernel.search(np.asfortranarray(L), cells[:, ::-1][:, ::-1], 4, 3) == want
    far = np.clip(cells, -1000, 1000)                            # NumPy's index would overflow
    with _native.off():
        assert grid._two_level(L, far, 4, 3) == want


@native
def test_what_does_not_fit_is_left_to_numpy():
    L, cells = np.zeros((5, 5), np.float32), np.zeros((1, 1, 2), np.int64)
    for x in (np.nan, 0.5, -np.inf):
        bad = L.copy()
        bad[4, 4] = x
        assert kernel.search(bad, cells, 1, 1) is None
    assert kernel.search(L[:0], cells, 1, 1) is None and kernel.search(L, cells[:, :0], 1, 1) is None


@native
def test_wrong_input_is_refused():
    L, cells = np.zeros((5, 5), np.float32), np.zeros((1, 1, 2), np.int64)
    for a in ((L[0], cells, 1, 1), (L, cells[0], 1, 1), (L, np.zeros((1, 1, 3), np.int64), 1, 1), (L, cells, -1, 1),
              (L, cells, 1, 0), (L, cells, 1 << 40, 1)):
        with pytest.raises(ValueError):
            kernel.search(*a)
    with pytest.raises(TypeError):
        kernel.search(L, cells.astype(float), 1, 1)


@native
def test_match_is_the_same():
    rng = np.random.default_rng(3)
    ref = np.r_[np.c_[rng.uniform(-9, 9, 300), np.full(300, 5.0)], np.c_[np.full(200, -7.0), rng.uniform(-5, 5, 200)]]
    x = np.array([0.33, -0.21, 0.03])
    P = grid.transform(grid.between(x, np.zeros(3)), ref[::3])
    a = grid.match(ref, P, np.zeros(3))
    with _native.off():
        b = grid.match(ref, P, np.zeros(3))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and all(np.array_equal(a[2][k], b[2][k]) for k in b[2])
    assert np.abs(a[0] - x).max() < 0.1                          # the known motion, to one cell of the table


# The NumPy side has a faster path too: against the plain definition

@pytest.mark.parametrize("d_max, n", [(0.6, 40), (0.05, 40), (3.0, 40), (0.6, 0)])
def test_table_is_the_distance_transform(d_max, n):
    ref = np.random.default_rng(4).uniform(-4, 4, (n, 2))        # 3.0: too wide to stamp, the distance transform itself
    t = grid.Table(ref, 0.1, 0.2, d_max, [-3, -4, 3, 5])         # some points lie outside the box
    ij = t.index(ref)
    ij = ij[((ij >= 2) & (ij < np.array(t.L.shape) - 2)).all(1)]
    g = np.stack(np.meshgrid(*map(np.arange, t.L.shape), indexing="ij"), -1)
    d = np.sqrt(((g[:, :, None] - ij) ** 2).sum(-1).min(-1, initial=1 << 40).astype(float)) * 0.1
    want = np.maximum(-d ** 2 / 0.08, -d_max ** 2 / 0.08).astype(np.float32)
    want[:2], want[-2:], want[:, :2], want[:, -2:] = (np.float32(t.floor),) * 4
    assert np.array_equal(t.L, want)
