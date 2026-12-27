"""slamfoundry.tsdf against answers that are not its own: spheres and planes whose distance is a formula, rendered here by intersecting
rays; weighted means worked out by hand; the area, volume and Euler number of a sphere; Open3D's reader of PLY. Open3D's voxels and
meshes on real recordings are in tools/check_tsdf.py.

The check of accuracy, written before its first run. At the voxel centres that the map has seen and whose true distance is less than
trunc = 4 v, the RMS error of the distance is at most v / 4. Floors, v = 1 cm:
- plane: the distance to the tangent plane is exact, so what is left is the rounding of the depth to 0.2 mm as in TUM's files,
  0.2 / sqrt(12) = 0.06 mm or 0.006 v
- sphere of 50 v seen from all sides: the tangent plane is off by (d tan a)^2 / 2R. Averaged over cameras spread evenly at 3R with the
  weight cos^2 a (quadrature, no code of slamfoundry): RMS 0.058 v. The same quadrature gives 0.88 v for a distance along
  the ray, so the projective conventions have to fail this check, and "z" is run to show that the check can fail

A voxel at depth d behind the sphere is measured by a camera that sees it at an angle a only if d < trunc cos a. With 40 cameras
at 3R the best view of the worst place has cos a = 0.81, so the band has to be complete down to 0.8 trunc behind the surface."""
import numpy as np
import pytest

from slamfoundry import maps, tsdf
from slamfoundry.core.pose import rotvec_to_R

K = np.array([[267.7, 0, 159.8], [0, 255.0, 123.3], [0, 0, 1]])         # fx and fy differ by 5 %
SIZE = 240, 320
CENTRE, R = np.array([0.103, -0.204, 0.311]), 0.5


def look(eye, at):
    """T_WC of a camera at eye that looks at a point."""
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, [0.3, 0.2, 0.93])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.stack([x, np.cross(z, x), z], 1), eye
    return T


def around(n):
    """n directions spread evenly (Fibonacci)."""
    k = np.arange(n) + 0.5
    z, a = 1 - 2 * k / n, np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)


def rays(T, K=K, size=SIZE):
    v, u = np.indices(size)
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(size)], -1) @ T[:3, :3].T


def tum(z):
    return np.rint(np.nan_to_num(z) * 5000) / 5000


def sphere_depth(T, K=K, size=SIZE):
    r, c = rays(T, K, size), T[:3, 3] - CENTRE
    a, b = (r * r).sum(-1), r @ c
    disc = b * b - a * (c @ c - R * R)
    return tum(np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / a, 0))


def sphere_map(v=0.01, n=40, **how):
    m = tsdf.TSDF(v, 4 * v)
    for e in around(n):
        T = look(CENTRE + 3 * R * e, CENTRE)
        m.integrate_depth(T, K, sphere_depth(T), **how)
    return m


def error(m, truth):
    """RMS over the band in voxels, and the share of the band that was seen."""
    keys, d, _ = m.voxels()
    true = truth(maps.centres(keys, m.v))
    band = np.abs(true) < m.trunc
    return np.sqrt(np.mean((d[band] - true[band]) ** 2)) / m.v, band.sum()


def ball(x):
    return np.linalg.norm(x - CENTRE, axis=1) - R


@pytest.fixture(scope="module")
def globe():
    return sphere_map()


def test_sphere_from_all_sides(globe):
    rms, seen = error(globe, ball)
    n = int((R + globe.trunc) / globe.v) + 2
    keys = maps.pack(np.indices((2 * n,) * 3).reshape(3, -1).T - n + np.floor(CENTRE / globe.v).astype(int))
    true = ball(maps.centres(keys, globe.v))
    assert rms <= 0.25 and seen > 200000, rms
    assert np.isin(keys[(true > -0.8 * globe.trunc) & (true < globe.trunc)], globe.voxels()[0]).all()


def test_a_projective_distance_fails_the_same_check():
    assert error(sphere_map(along="z"), ball)[0] > 0.5


@pytest.mark.parametrize("tilt", [0, 30, 60, 75])
def test_plane_at_an_angle(tilt):
    a = np.radians(tilt)
    n, p, m = np.array([np.sin(a), 0.0, -np.cos(a)]), np.array([0.02, 0.01, 1.2]), tsdf.TSDF(0.01, 0.04)
    for T in (np.eye(4), look(np.array([0.1, 0.2, 0.0]), np.array([0.05, 0, 1.2]))):
        r = rays(T)
        z = (p - T[:3, 3]) @ n / (r @ n)
        m.integrate_depth(T, K, tum(np.where((z > 0) & (z < 3), z, 0)))
    rms, seen = error(m, lambda x: (x - p) @ n)
    assert rms <= 0.25 and seen > 10000, rms


def edges(F):
    e = np.sort(F[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    return np.unique(e, axis=0, return_counts=True)


def area_volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2, np.einsum("ij,ij->", a, np.cross(b, c)) / 6


def test_a_closed_sphere_gives_a_closed_mesh(globe):
    V, F = globe.mesh()
    e, n = edges(F)
    assert (n == 2).all() and len(V) - len(e) + len(F) == 2 and len(np.unique(F)) == len(V)
    area, volume = area_volume(V, F)                           # a negative volume: triangles seen from inside
    assert area == pytest.approx(4 * np.pi * R ** 2, rel=0.01) and volume == pytest.approx(4 / 3 * np.pi * R ** 3, rel=0.01)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    out = np.cross(b - a, c - a)
    big = np.linalg.norm(out, axis=1) > 1e-3 * globe.v ** 2
    assert big.mean() > 0.95 and (np.einsum("ij,ij->i", out, a - CENTRE)[big] > 0).all()
    assert np.abs(ball(V)).max() < globe.v / 4


def test_query_between_the_voxels(globe):
    x = CENTRE + around(500) * np.linspace(R - 0.015, R + 0.02, 500)[:, None]
    d, g = globe.query(x)
    assert np.abs(d - ball(x)).max() < globe.v / 4
    size = np.linalg.norm(g, axis=1)
    assert np.abs(size - 1).max() < 0.1 and ((g * (x - CENTRE)).sum(1) > np.cos(np.radians(3)) * size * np.linalg.norm(x - CENTRE, axis=1)).all()


def one_block(f, v=0.5):
    """A map of 2 x 2 x 2 blocks around the origin whose voxels hold f of their centres."""
    m = tsdf.TSDF(v, 100.0)
    at = m._places(np.sort(maps.pack(np.indices((2, 2, 2)).reshape(3, 8).T - 1)))
    x = (np.indices((8, 8, 8)).transpose(1, 2, 3, 0) + 8 * maps.unpack(m.blocks)[:, None, None, None] + 0.5) * v
    m.d[at], m.w[at] = f(x), 1
    return m


def test_a_linear_field_comes_back_exactly():
    n = np.array([0.5, -2.0, 0.25])
    m, x = one_block(lambda x: x @ n + 0.125), np.random.default_rng(0).uniform(-3.7, 3.7, (200, 3))
    d, g = m.query(x)
    assert np.allclose(d, x @ n + 0.125, atol=1e-6) and np.allclose(g, n, atol=1e-5)


def test_what_was_never_seen_is_nan():
    m = one_block(lambda x: x[..., 0])
    far = [[3.76, 0, 0], [0, -3.76, 0], [50, 0, 0], [1e30, 0, 0], [np.nan, 0, 0]]       # beyond the outermost centres, at 3.75
    d, g = m.query(far + [[3.74, 0, 0]])
    assert np.isnan(d[:5]).all() and np.isnan(g[:5]).all() and d[5] == pytest.approx(3.74)
    m.w[:, 0, 0, 0] = 0                                        # one voxel of each block unseen: its eight cells go
    assert np.isnan(m.query([[0.01, 0.01, 0.01]])[0]).all() and len(m.voxels()[0]) == 8 * 511
    empty = tsdf.TSDF(0.1, 0.3)
    assert np.isnan(empty.query([[0, 0, 0]])[0]).all() and [len(x) for x in empty.mesh()] == [0, 0] and len(empty.voxels()[0]) == 0


def at_axis(m, z):
    keys, d, w = m.voxels()
    i = np.searchsorted(keys, maps.voxel_keys([[0.005, 0.005, z]], m.v))[0]
    return (d[i], w[i]) if i < len(keys) and keys[i] == maps.voxel_keys([[0.005, 0.005, z]], m.v)[0] else None


def test_weighted_mean_by_hand():
    # walls at 1.00 m with weight 1 and at 1.02 m with weight 3, trunc 0.04: at 0.995 (0.005 + 3 x 0.025) / 4 = 0.02, at 1.035
    # (-0.035 - 3 x 0.015) / 4 = -0.02; 1.055 is too far behind the first wall, 1.075 behind both; at 0.965 the second is cut off,
    # (0.035 + 3 x 0.04) / 4 = 0.03875; no ray comes within trunc of the block that holds 0.875
    m = tsdf.TSDF(0.01, 0.04)
    for z, w in ((1.0, 1.0), (1.02, 3.0)):
        m.integrate_depth(np.eye(4), K, np.full(SIZE, z), along="z", weight=w)
    for z, want in ((0.995, (0.02, 4)), (1.035, (-0.02, 4)), (1.055, (-0.035, 3)), (0.965, (0.03875, 4))):
        assert at_axis(m, z) == pytest.approx(want, abs=1e-6)
    assert at_axis(m, 1.075) is None and at_axis(m, 0.875) is None


def test_scan_by_hand():
    # two beams along x end at 1.00 with weight 1 and at 1.02 with weight 3, trunc 0.032. At 0.995 (0.005 + 3 x 0.025) / 4; at 0.965, which
    # the first beam enters at 0.968, 0.035 is cut off; 1.035 is 0.035 behind the first end and 0.015 behind the second
    m, T = tsdf.TSDF(0.01, 0.032), np.eye(4)
    T[1:3, 3] = 0.005
    m.integrate_scan(T, [[1.0, 0, 0], [1.02, 0, 0]], weight=[1.0, 3.0])
    keys, d, w = m.voxels()
    assert maps.unpack(keys).tolist() == [[i, 0, 0] for i in range(96, 105)]
    assert d[[0, 3, 7]] == pytest.approx([0.032, 0.02, -0.015], abs=1e-6) and w[[0, 3, 7]].tolist() == [1, 4, 3]


def test_the_nearest_pixel_counts():
    z = np.random.default_rng(2).uniform(1.0, 1.03, SIZE)      # every pixel another depth
    m = tsdf.TSDF(0.005, 0.04)
    m.integrate_depth(np.eye(4), K, z, along="z")
    keys, d, _ = m.voxels()
    x = maps.centres(keys, m.v)
    u, v = (np.rint(K[a, a] * x[:, a] / x[:, 2] + K[a, 2]).astype(int) for a in (0, 1))
    assert len(d) > 100000 and np.allclose(d, np.minimum(z[v, u] - x[:, 2], m.trunc), atol=1e-6)


def test_pixels_that_are_no_measurement():
    z = np.full(SIZE, 1.0)
    z[:, :40], z[:, 40:80], z[:, 80:120], z[:, 120:160] = 0, np.nan, np.inf, -1
    w = np.ones(SIZE)
    w[:120] = 0
    for along in ("z", "normal"):
        m = tsdf.TSDF(0.01, 0.04)
        m.integrate_depth(np.eye(4), K, z, along, w)
        x = maps.centres(m.voxels()[0], m.v)
        u, v = K[0, 0] * x[:, 0] / x[:, 2] + K[0, 2], K[1, 1] * x[:, 1] / x[:, 2] + K[1, 2]
        assert len(x) and u.min() >= 159.5 and v.min() >= 119.5
    for z in (np.zeros(SIZE), np.zeros((0, 0))):
        m.integrate_depth(np.eye(4), K, z)                     # nothing to add, no error


def test_scan_inside_a_ball():
    """A LiDAR in a hollow ball of 5 m, turned and off its centre, voxels of 0.1 m. It sees the wall at up to asin(2.06 / 5) = 24 degrees, so the
    distance along the beam is up to 9 % too large, and the one with normals off by (d tan a)^2 / 2R < 0.02 v."""
    T, n, up = np.eye(4), around(200000), np.random.default_rng(3).choice([-1.0, 1.0], 200000)
    T[:3, :3] = rotvec_to_R([0.3, -0.5, 1.1])
    truth = lambda x: 5 - np.linalg.norm(x, axis=1)
    m, b = tsdf.TSDF(0.1, 0.3), tsdf.TSDF(0.1, 0.3)
    for t in ([2.0, 0, 0.5], [-1.0, 1.7, 0]):
        T[:3, 3] = t
        p = (5 * n - t) @ T[:3, :3]
        m.integrate_scan(T, p, normals=n @ T[:3, :3] * up[:, None])
        b.integrate_scan(T, p)
    (good, seen), (along, _) = error(m, truth), error(b, truth)
    assert good < 0.02 < along < 0.25 and seen > 0.9 * 4 / 3 * np.pi * (5.3 ** 3 - 4.7 ** 3) / 0.1 ** 3
    V, F = m.mesh()
    area, volume = area_volume(V, F)                           # free space is inside, so the triangles face inwards
    assert (edges(F)[1] == 2).all() and area == pytest.approx(100 * np.pi, rel=0.01) and volume == pytest.approx(-500 / 3 * np.pi, rel=0.01)


def test_the_mesh_has_no_cracks_whatever_the_signs():
    rng = np.random.default_rng(1)
    for share in (0.1, 0.5, 0.9):
        def noise(x):
            d = rng.uniform(0.1, 1, x.shape[:-1])
            inner = (np.abs(x) < 3.5).all(-1)                  # the outermost layer is free space
            return np.where(inner & (rng.random(d.shape) < share), -d, d)
        V, F = one_block(noise).mesh()
        half = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        assert (edges(F)[1] == 2).all() and len(np.unique(half, axis=0)) == len(half)         # each edge once in each direction
        assert area_volume(V, F)[1] > 0


def test_one_corner_by_hand():
    # the voxel at the origin's upper side holds -1, all others +3: an octahedron with its corners a quarter of a voxel away
    m = one_block(lambda x: np.where((np.floor(x / 0.5) == 0).all(-1), -1.0, 3.0))
    V, F = m.mesh()
    assert len(V) == 6 and len(F) == 8
    assert np.allclose(np.sort(np.abs(V - 0.25), 1), [0, 0, 0.125]) and area_volume(V, F)[1] == pytest.approx(4 / 3 * 0.125 ** 3)


def test_weights_below_the_limit_make_no_mesh():
    m = one_block(lambda x: x[..., 2])
    assert len(m.mesh(0.5)[1]) == 2 * 15 * 15 and len(m.mesh(1.0)[1]) == 0


def test_ply_is_read_by_open3d(globe, tmp_path):
    o3d = pytest.importorskip("open3d")
    V, F = globe.mesh()
    tsdf.save_ply(tmp_path / "globe.ply", V, F)
    got = o3d.io.read_triangle_mesh(str(tmp_path / "globe.ply"))
    assert np.array_equal(np.asarray(got.vertices), V.astype(np.float32)) and np.array_equal(np.asarray(got.triangles), F)
    # not is_watertight: its test for intersections reports 6 pairs of slivers here, and exact arithmetic finds that none of them meet
    assert got.is_edge_manifold(False) and got.is_vertex_manifold() and got.is_orientable()
    with pytest.raises(ValueError):
        tsdf.save_ply(tmp_path / "bad.ply", V[:5], F)


def test_refused_input():
    m, T = tsdf.TSDF(0.01, 0.04), np.eye(4)
    for bad in (lambda: tsdf.TSDF(0.1, 0.1), lambda: tsdf.TSDF(0, 1), lambda: m.integrate_depth(T, K, np.ones(5)),
                lambda: m.integrate_depth(T, K, np.ones(SIZE), along="ray"), lambda: m.integrate_depth(T * np.nan, K, np.ones(SIZE)),
                lambda: m.integrate_depth(T, K, np.full(SIZE, 2e4)), lambda: m.integrate_scan(T, np.ones((4, 2))),
                lambda: m.integrate_scan(T, np.ones((4, 3)), np.ones((3, 3))), lambda: m.integrate_scan(T, [[0, 0, 2e4]]),
                lambda: m.integrate_scan(T * np.nan, np.ones((4, 3)))):
        with pytest.raises(ValueError):
            bad()
    assert len(m.blocks) == 0                                  # and nothing has changed
    m.integrate_scan(T, [[0, 0, 0], [np.nan, 0, 1], [np.inf, 1, 1]], normals=np.ones((3, 3)))         # no direction, no return
    m.integrate_scan(T, [[0, 0, 1.0]], normals=[[0, np.nan, 1]])
    assert len(m.blocks) == 0
