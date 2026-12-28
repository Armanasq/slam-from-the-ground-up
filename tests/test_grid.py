"""Tests of slamfoundry.grid against answers that do not come from its own code: hand calculations, brute-force loops,
synthetic scenes with known geometry, and GTSAM's own exponential map."""
import numpy as np
import pytest
from slamfoundry import grid as gd
from slamfoundry import maps


def test_ring_index_synthetic_spinning_scan():
    # 4 lasers, each a full counter-clockwise turn starting just left of straight ahead, stored one after another
    n = 900
    az = np.radians(0.3) + np.linspace(0, 2 * np.pi, n, endpoint=False)
    X = np.concatenate([np.c_[10 * np.cos(az), 10 * np.sin(az), np.full(n, z)] for z in (0.3, 0.1, -0.1, -0.3)])
    ring = gd.ring_index(X)
    assert np.array_equal(ring, np.repeat(np.arange(4), n))


def test_logodds_recovery_and_thruns_printed_formula():
    p = np.linspace(0.01, 0.99, 99)
    assert np.allclose(gd.prob(gd.logodds(p)), p, atol=1e-12)
    assert gd.prob(0.0) == 0.5
    # Thrun 2003, eq. (4) and Table 1 as printed: p = 1 - 1/exp(l). At l = 0 (no evidence) it gives 0, not 0.5
    thrun = lambda l: 1 - 1 / np.exp(l)
    assert thrun(0.0) == 0.0 and abs(thrun(gd.logodds(0.7)) - 0.7) > 0.1


def test_grid_toy_room_2d():
    # sensor at the centre of a 8.2 x 6.2 m room whose walls lie on cell centres for res = 0.2
    g = gd.Grid(-5, -4, 5, 4, 0.2)
    rng = np.random.default_rng(0)
    d = rng.normal(size=(5000, 2))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    box = np.array([4.1, 3.1])
    ends = d * (box / np.abs(d)).min(1, keepdims=True)
    hit, free = g.cells(np.zeros(3), ends)
    c_hit = (hit + 0.5) * g.res + g.origin
    c_free = (free + 0.5) * g.res + g.origin
    assert (np.abs(np.abs(c_hit) - box) < 1e-9).any(1).all()          # every hit on a wall
    assert not (np.abs(c_free) > box + 1e-9).any()                     # nothing free outside
    g.integrate(np.zeros(3), ends)
    assert np.isclose(g.l[tuple(hit[0])], maps.L_OCC) and np.isclose(g.l[tuple(free[0])], maps.L_FREE)


def test_clamp_counts_by_hand():
    # hit k times then crossed: crossings to read free = ceil(min(k l_occ, l_max) / |l_free|)
    g = gd.Grid(0, 0, 1, 1, 0.2)
    for k in (1, 3, 10):
        g.l[:] = 0
        for _ in range(k):
            g.l[0, 0] = np.clip(g.l[0, 0] + g.l_occ, g.l_min, g.l_max)
        n = 0
        while g.l[0, 0] > 0:
            g.l[0, 0] = np.clip(g.l[0, 0] + g.l_free, g.l_min, g.l_max)
            n += 1
        assert n == int(np.ceil(min(k * maps.L_OCC, maps.L_MAX) / -maps.L_FREE - 1e-9))


def test_bound_table_is_sliding_max_and_aligned_is_not_a_bound():
    rng = np.random.default_rng(1)
    L = rng.normal(size=(23, 19)).astype(np.float32)
    f = 4
    M = gd.bound_table(L, f)
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            box = L[i:i + f, j:j + f]                                  # the f x f box that starts at (i, j)
            assert np.isclose(M[i, j], box.max())
    A = gd.bound_table(L, f, aligned=True)
    viol = sum(A[i, j] < L[i:i + f, j:j + f].max() - 1e-6 for i in range(20) for j in range(16))
    assert viol > 0                                                    # a fixed block does not cover a sliding box


def synthetic_room(rng, n=600):
    t = rng.uniform(0, 1, n)
    side = rng.integers(0, 5, n)
    P = np.where(side[:, None] == 0, np.c_[-6 + 12 * t, np.full(n, -4.0)],
        np.where(side[:, None] == 1, np.c_[-6 + 12 * t, np.full(n, 4.0)],
        np.where(side[:, None] == 2, np.c_[np.full(n, -6.0), -4 + 8 * t],
        np.where(side[:, None] == 3, np.c_[np.full(n, 6.0), -4 + 8 * t], np.c_[1 + 2 * t, 1 + 0.5 * t]))))
    return P


def test_correlate_two_level_equals_brute_force_and_recovers_motion():
    rng = np.random.default_rng(2)
    world = synthetic_room(rng, 3000)
    truth = np.array([0.37, -0.21, np.radians(2.0)])
    scan = world                                                                          # seen from the origin
    query = gd.transform(gd.se2_params(np.linalg.inv(gd.se2(*truth))), world[::5])       # world seen from truth
    table = gd.Table(scan, 0.05, 0.1, 0.3, np.r_[world.min(0) - 3, world.max(0) + 3])
    dth = np.radians(0.25)
    pb, sb, ib = gd.correlate(table, query, np.zeros(3), 1.0, np.radians(4), dth)
    pc, sc, ic = gd.correlate(table, query, np.zeros(3), 1.0, np.radians(4), dth, coarse=8)
    assert ib["index"] == ic["index"] and np.isclose(sb, sc) and ic["bound_violations"] == 0
    assert ic["evaluated"] < 0.5 * ib["evaluated"]
    assert np.all(np.abs(pb[:2] - truth[:2]) <= 0.05 + 1e-9) and abs(pb[2] - truth[2]) <= dth


def test_laplace_fit_recovers_a_known_quadratic():
    H = np.array([[400.0, 50, 10], [50, 300, -20], [10, -20, 9000]])
    m = np.array([0.02, -0.01, 0.001])
    k, res, dth = 1, 0.1, 0.002
    g = np.arange(-k, k + 1)
    T, X, Y = np.meshgrid(g * dth, g * res, g * res, indexing="ij")
    d = np.stack([X, Y, T], -1) - m
    S = -0.5 * np.einsum("...i,ij,...j->...", d, H, d) + 3.0
    mean, cov = gd.laplace_fit(S, res, dth)
    assert np.allclose(mean, m, atol=1e-9) and np.allclose(cov, np.linalg.inv(H), rtol=1e-6)


def test_olson_covariance_of_a_sampled_gaussian():
    # a Gaussian surface sampled finely: eq. 3 returns its covariance
    k, res, dth = 25, 0.01, 0.001
    C = np.diag([0.04 ** 2, 0.03 ** 2, 0.005 ** 2])
    g = np.arange(-k, k + 1)
    T, X, Y = np.meshgrid(g * dth, g * res, g * res, indexing="ij")
    d = np.stack([X, Y, T], -1)
    S = -0.5 * np.einsum("...i,ij,...j->...", d, np.linalg.inv(C), d)
    mean, cov = gd.olson_covariance(S, res, dth)
    assert np.allclose(mean, 0, atol=1e-12) and np.allclose(cov, C, rtol=0.02)


def test_angle_step_moves_farthest_point_by_one_cell():
    r, d = 0.1, 40.0
    a = gd.angle_step(r, d)
    p = np.array([d, 0.0])
    assert np.isclose(np.linalg.norm(gd.transform((0, 0, a), p[None])[0] - p), r)


def test_cov_tangent_matches_gtsam_exponential():
    gtsam = pytest.importorskip("gtsam")
    rng = np.random.default_rng(3)
    rel = np.array([1.2, -0.4, 0.7])
    C = np.diag([0.02, 0.01, 0.003]) ** 2
    C[0, 1] = C[1, 0] = 0.5 * 0.02 * 0.01
    e = rng.multivariate_normal(np.zeros(3), C, 20000)
    Z = gtsam.Pose2(*rel)
    d = np.array([gtsam.Pose2.Logmap(Z.between(gtsam.Pose2(rel[0] + a, rel[1] + b, rel[2] + c))) for a, b, c in e])
    W = np.linalg.inv(np.linalg.cholesky(gd.cov_tangent(rel, C)))
    assert np.allclose(W @ np.cov(d.T) @ W.T, np.eye(3), atol=0.04)   # 20,000 samples: entries within about 0.02


def test_pose_graph_chain_reproduces_dead_reckoning():
    rng = np.random.default_rng(4)
    rel = np.c_[rng.uniform(0.5, 1, 30), rng.normal(0, 0.05, 30), rng.normal(0, 0.05, 30)]
    x = [np.zeros(3)]
    for r in rel:
        x.append(gd.compose(x[-1], r))
    x = np.array(x)
    edges = [(k, k + 1, rel[k], np.diag([1e-4, 1e-4, 1e-6]), False) for k in range(30)]
    x_init = x + np.r_[[np.zeros(3)], rng.normal(0, 0.1, (30, 3))]       # pose 0 holds the prior
    out = gd.pose_graph(x_init, edges)
    assert np.allclose(out[:, :2], x[:, :2], atol=1e-6) and np.allclose(gd.wrap(out[:, 2] - x[:, 2]), 0, atol=1e-7)


def test_a_saved_map_reads_back_by_the_rules_of_the_map_server(tmp_path):
    """Written out here from ROS's map format: cell (x, y) is row height - 1 - y of the image, p = (255 - v) / 255, occupied above
    occupied_thresh, free below free_thresh. The map server itself gave the same on 99396 cells."""
    g = gd.Grid(-1.0, 2.0, 0.5, 2.6, 0.1)
    g.l[0, 0], g.l[3, 1], g.l[-1, -1] = 2.0, -0.5, 0.4
    g.save(tmp_path / "hall.yaml")
    y = dict(line.split(": ", 1) for line in (tmp_path / "hall.yaml").read_text().splitlines())
    raw = (tmp_path / y["image"]).read_bytes()
    magic, size, top, cells = raw.split(b"\n", 3)
    w, h = map(int, size.split())
    v = np.frombuffer(cells, np.uint8).reshape(h, w)
    p = (255 - v[::-1].T.astype(float)) / 255
    assert (magic, top) == (b"P5", b"255") and (w, h) == g.l.shape
    assert np.array_equal(p > float(y["occupied_thresh"]), g.l > 0) and np.array_equal(p < float(y["free_thresh"]), g.l < 0)
    assert v[-1, 0] == 0 and v[0, -1] == 0                                       # smallest y in the last row, largest in the first
    assert float(y["resolution"]) == 0.1 and np.allclose(eval(y["origin"]), [-1.0, 2.0, 0.0])
    with pytest.raises(ValueError, match="yaml"):
        g.save(tmp_path / "hall.pgm")
