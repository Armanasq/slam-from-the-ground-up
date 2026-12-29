"""slamfoundry.maps against answers that do not come from its own code: hand-built rays, brute-force sampling of the
segment, OctoMap's printed parameters, Open3D's VoxelGrid, and a hand-counted octree."""
import contextlib

import numpy as np
import pytest
from slamfoundry import _native, maps


def test_pack_roundtrip():
    ijk = np.array([[0, 0, 0], [-1, 2, -3], [1000, -1000, 7], [-(1 << 20) + 1, (1 << 20) - 1, 0]])
    assert (maps.unpack(maps.pack(ijk)) == ijk).all()


def test_axis_ray_by_hand():
    # v = 0.1: from the centre of voxel (0,0,0) to the centre of voxel (3,0,0) crosses (0,0,0), (1,0,0), (2,0,0)
    k = maps.traverse([0.05, 0.05, 0.05], [[0.35, 0.05, 0.05]], 0.1)
    assert sorted(map(tuple, maps.unpack(k))) == [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
    # backwards, through negative indices
    k = maps.traverse([0.05, 0.05, 0.05], [[-0.25, 0.05, 0.05]], 0.1)
    assert sorted(map(tuple, maps.unpack(k))) == [(-2, 0, 0), (-1, 0, 0), (0, 0, 0)]


def test_diagonal_ray_by_hand():
    # 2D diagonal off the corners: (0.1, 0.3) -> (2.9, 1.7) in unit voxels crosses x = 1, y = 1 (at x = 1.5), x = 2
    k = maps.traverse([0.1, 0.3, 0.5], [[2.9, 1.7, 0.5]], 1.0)
    assert [tuple(c) for c in maps.unpack(k)] == [(0, 0, 0), (1, 0, 0), (1, 1, 0)]


def test_end_in_start_voxel_gives_nothing():
    assert len(maps.traverse([0.1, 0.1, 0.1], [[0.2, 0.3, 0.4]], 1.0)) == 0


def brute(o, p, v, n=50001):
    s = np.linspace(0, 1, n)[:, None]
    cells = np.unique(np.floor((o + s * (p - o)) / v).astype(np.int64), axis=0)
    end = np.floor(p / v).astype(np.int64)
    return {tuple(c) for c in cells if tuple(c) != tuple(end)}


def test_random_rays_against_dense_sampling():
    rng = np.random.default_rng(1)
    v, n_same, n = 0.3, 0, 200
    for _ in range(n):
        o = rng.uniform(-2, 2, 3)
        p = o + rng.normal(0, 3, 3)
        got = {tuple(c) for c in maps.unpack(maps.traverse(o, [p], v))}
        ref = brute(o, p, v)
        if got == ref:
            n_same += 1
        else:
            # sampling can only miss a voxel the segment barely clips; it can never add one the segment misses
            assert ref <= got and len(got - ref) <= 2
    assert n_same >= 0.98 * n


def test_logodds_by_hand():
    # OctoMap's numbers: 0.85 per hit, -0.4 per miss, clamp [-2, 3.5]. Three hits from unknown: 2.55 (p = 0.928);
    # five hits clamp at 3.5; from there nine misses are needed to cross zero (3.5 - 9 * 0.4 = -0.1)
    m = maps.OccupancyMap(1.0)
    key = maps.pack([[0, 0, 0]])
    none = np.empty(0, np.int64)
    for _ in range(3):
        m.integrate(key, none)
    assert m.l[0] == pytest.approx(2.55, abs=1e-6)
    assert 1 / (1 + np.exp(-m.l[0])) == pytest.approx(0.9276, abs=1e-4)
    for _ in range(2):
        m.integrate(key, none)
    assert m.l[0] == pytest.approx(3.5)
    for i in range(9):
        assert m.state(key)[0] == 1
        m.integrate(none, key)
    assert m.state(key)[0] == -1 and m.l[0] == pytest.approx(-0.1, abs=1e-6)


def test_hit_takes_precedence_within_a_scan():
    # two beams in one scan: one ends in voxel 2, the other passes through it to voxel 5
    hit, free = maps.scan_update([0.5, 0.5, 0.5], np.array([[2.5, 0.5, 0.5], [5.5, 0.5, 0.5]]), 1.0)
    assert set(map(tuple, maps.unpack(hit))) == {(2, 0, 0), (5, 0, 0)}
    assert set(map(tuple, maps.unpack(free))) == {(0, 0, 0), (1, 0, 0), (3, 0, 0), (4, 0, 0)}


def test_voxel_keys_match_open3d():
    o3d = pytest.importorskip("open3d")
    rng = np.random.default_rng(2)
    X = rng.uniform(-20, 20, (20000, 3))
    v = 0.25
    mn = np.floor(X.min(0) / v) * v
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))
    vg = o3d.geometry.VoxelGrid.create_from_point_cloud_within_bounds(pc, v, mn, mn + 200 * v)
    ref = np.array([vx.grid_index for vx in vg.get_voxels()]) + np.round(mn / v).astype(np.int64)
    assert set(maps.voxel_keys(X, v)) == set(maps.pack(ref))


def test_iou_and_chamfer_by_hand():
    a, b = np.arange(10), np.arange(5, 15)
    assert maps.iou(a, b) == pytest.approx(5 / 15)
    A = np.zeros((1, 3))
    B = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
    c, ab, ba = maps.chamfer(A, B)
    assert ab == pytest.approx(1.0) and ba == pytest.approx(3.0) and c == pytest.approx(2.0)


def test_octree_counts_by_hand():
    # one full block of 8 equal voxels prunes to one leaf; the chain to the root is 15 inner nodes (depth 16)
    ijk = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    n_inner, n_leaf = maps.octree_nodes(maps.pack(ijk), np.full(8, -2.0))
    assert (n_inner, n_leaf) == (15, 1)
    # the same block with one different value cannot prune: 8 leaves under 16 inner nodes
    l = np.full(8, -2.0); l[0] = 3.5
    assert maps.octree_nodes(maps.pack(ijk), l) == (16, 8)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, int])
def test_build_equals_the_plain_loop(dtype):
    # what chapter 28 prints, step by step: the same keys and the same log-odds, bit for bit
    rng = np.random.default_rng(4)
    T = np.tile(np.eye(4), (9, 1, 1))
    T[:, :3, 3] = rng.normal(size=(9, 3)) * 4
    scans = [(rng.normal(size=(300 * (k != 3), 3)) * [9, 9, 2]).astype(dtype) for k in range(9)]     # one scan is empty
    want = maps.OccupancyMap(0.4)
    for S, X in zip(T, scans):
        r = np.linalg.norm(X, axis=1)
        P = X[(r > 2.0) & (r < 20.0)] @ S[:3, :3].T + S[:3, 3]
        assert P.tobytes() == maps._in_map(S, X, 2.0, 20.0).tobytes()
        want.integrate(*maps.scan_update(S[:3, 3], P, 0.4))
    got = maps.build(T, scans, 0.4, 2.0, 20.0)
    assert got.keys.tobytes() == want.keys.tobytes() and got.l.tobytes() == want.l.tobytes() and got.l.dtype == want.l.dtype
    rows = maps._Rows()                                          # a map taken over halfway
    rows.put(got.keys, got.l)
    hit, free = maps.scan_update(T[0, :3, 3], T[1:, :3, 3], 0.4)
    rows.integrate(hit, free)
    want.integrate(hit, free)
    assert np.array_equal(rows.arrays()[0], want.keys) and np.array_equal(rows.arrays()[1], want.l)
    with pytest.raises(ValueError, match="too small"):           # the key of an index of 2^20, which pack refuses to make
        rows.integrate(np.array([-1 << 63]), hit[:0])


def test_a_voxel_too_far_for_its_key_is_refused_with_and_without_kernels():
    edge = (1 << 20) - 1                                          # by hand: y = 2^21 more than p's would land on the key of its neighbour in x
    p, q = np.array([[1, 0, 0]]), np.array([[0, 1 << 21, 0]])
    assert maps.pack([[edge, edge, edge], [-edge - 1, 0, 0]]).min() >= 0 and len(maps.pack(np.zeros((0, 3), int))) == 0
    with pytest.raises(ValueError, match="too small"):
        maps.pack(np.vstack([p, q]))
    far = np.array([[1.0, 0.5, 0.5], [0.5, (1 << 21) + 0.5, 0.5]])
    for ctx in (contextlib.nullcontext, _native.off):
        with ctx(), pytest.raises(ValueError, match="too small"):
            maps.scan_update(np.zeros(3), far, 1.0)
