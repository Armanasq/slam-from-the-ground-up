"""What holds for every input of a kind, on made data with fixed seeds: a common motion of both clouds, another numbering of points or
landmarks, another choice of the world, time run backwards, a filter applied twice, an interval cut in two.

No bound is fitted to a result. Where rounding decides, it is a number of eps times the size of the numbers times the condition of the
system solved; where an iteration stops by itself, ten times its stopping step is added."""
import numpy as np
import pytest

from slamfoundry import _native, ba, lio, preint, registration as rg
from slamfoundry.core import lie
from slamfoundry.evaluation import eval as ev
from slamfoundry.optim import factors as fa, solve
from slamfoundry.pose import inv_T, make_T, rotvec_to_R

EPS = np.finfo(float).eps


def pose(rng, angle=1.0, reach=1.0):
    w = rng.normal(size=3)
    return make_T(rotvec_to_R(angle * w / np.linalg.norm(w)), rng.uniform(-reach, reach, 3))


def moved(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def corner(rng, n=600):
    """Three walls of a room, 8 by 6 by 3 m, with 1 cm of noise: a cloud that fixes all of a pose."""
    a, b = rng.uniform(0, 1, (2, n))
    floor = np.c_[8 * a, 6 * b, np.zeros(n)]
    wall = np.c_[8 * a, np.zeros(n), 3 * b]
    side = np.c_[np.zeros(n), 6 * a, 3 * b]
    return np.vstack([floor, wall, side]) + rng.normal(0, 0.01, (3 * n, 3))


def scene(seed):
    rng = np.random.default_rng(seed)
    target = corner(rng)
    source = moved(inv_T(pose(rng, 0.02, 0.05)), corner(rng))
    return rng, source, target


def condition(H):
    """Of the Hessian of a registration; point to point has none, and its closed form is that of three walls."""
    return 1e4 if H is None else np.linalg.cond(H)


# ---------------------------------------------------------------- registration

@pytest.mark.parametrize("method", ["point_to_point", "point_to_plane", "gicp"])
def test_a_common_motion_of_both_clouds_moves_the_pose_with_it(method):
    """register(M src, M tgt) = M register(src, tgt) M^-1. A step of the solver is not equivariant to second order, its end is."""
    rng, source, target = scene(1)
    M, stop = pose(rng, 2.0, 5.0), 1e-12
    T, info = rg.register(rg.Cloud(source), rg.Cloud(target), method=method, tol=stop, max_iter=200)
    T2, info2 = rg.register(rg.Cloud(moved(M, source)), rg.Cloud(moved(M, target)), method=method, tol=stop, max_iter=200)
    assert info["stopped"] == info2["stopped"] == "tol" and info["inliers"] == info2["inliers"] > 1000
    size = np.abs(moved(M, target)).max()
    assert np.abs(T2 - M @ T @ inv_T(M)).max() < 10 * stop + condition(info["H"]) * EPS * size


def test_ndt_moves_with_a_shift_by_whole_cells():
    """NDT's cells are fixed to the axes, so this is all it can promise."""
    _, source, target = scene(2)
    M, stop = make_T(np.eye(3), [4.0, -6.0, 2.0]), 1e-12                     # cells of 2 m, and exact in binary
    T, info = rg.register(rg.Cloud(source), rg.NDTMap(target, 2.0), method="ndt", tol=stop, max_iter=300)
    T2, info2 = rg.register(rg.Cloud(moved(M, source)), rg.NDTMap(moved(M, target), 2.0), method="ndt", tol=stop, max_iter=300)
    assert info["stopped"] == info2["stopped"] == "tol" and info["inliers"] == info2["inliers"] > 500
    assert np.abs(T2 - M @ T @ inv_T(M)).max() < 10 * stop + condition(info["H"]) * EPS * 14.0


@pytest.mark.parametrize("method", ["point_to_point", "point_to_plane", "gicp", "ndt"])
def test_the_order_of_the_scan_points_does_not_matter(method):
    rng, source, target = scene(3)
    tgt = rg.NDTMap(target, 2.0) if method == "ndt" else rg.Cloud(target)
    T, info = rg.register(rg.Cloud(source), tgt, method=method, max_iter=8)
    T2, info2 = rg.register(rg.Cloud(source[rng.permutation(len(source))]), tgt, method=method, max_iter=8)
    assert info["inliers"] == info2["inliers"]
    assert np.abs(T2 - T).max() < condition(info["H"]) * EPS * np.abs(target).max()


# ---------------------------------------------------------------- voxel filters

@pytest.mark.parametrize("kernels", [True, False])
@pytest.mark.parametrize("which", ["mean", "first", "central"])
def test_a_voxel_filter_applied_twice_is_applied_once(which, kernels):
    keep = {"mean": lambda P: rg.voxel_downsample(P, 0.7), "first": lambda P: P[lio.keep_first_per_voxel(P, 0.7)],
            "central": lambda P: P[lio.keep_central_per_voxel(P, 0.7)]}[which]
    P = np.random.default_rng(4).normal(0, 5, (5000, 3))                      # both signs, so that floor and truncation differ
    with _native.off() if not kernels else _nothing():
        once = keep(P)
        assert 1000 < len(once) < 4900 and np.array_equal(keep(once), once)


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ---------------------------------------------------------------- pose graphs

def graph(G, rng, n=12):
    """A made pose graph on SE(2) or SE(3): poses that drifted from their measurements, a chain and some closures."""
    X = [G.exp(np.zeros(G.dim))]
    for _ in range(n - 1):
        X.append(X[-1] @ G.exp(rng.normal(0, 0.4, G.dim)))
    X = np.array(X)
    i = np.r_[np.arange(n - 1), np.arange(n - 3)]
    j = np.r_[np.arange(1, n), np.arange(3, n)]
    Z = np.array([G.inv(X[a]) @ X[b] @ G.exp(rng.normal(0, 0.03, G.dim)) for a, b in zip(i, j)])
    start = np.array([x @ G.exp(rng.normal(0, 0.05, G.dim)) for x in X])
    noise = fa.Noise(np.linspace(5, 20, G.dim), True)
    return start, solve.Problem({"x": G}, [fa.Between(G, "x", i, j, Z, noise)], {"x": [0]})


@pytest.mark.parametrize("G", [lie.SE2, lie.SE3], ids=["SE2", "SE3"])
def test_the_cost_of_a_pose_graph_does_not_hang_on_the_world(G):
    rng = np.random.default_rng(5)
    X, prob = graph(G, rng)
    M = G.exp(rng.normal(0, 2.0, G.dim))
    a, b = (np.concatenate([f.residual({"x": x}) for f in prob.factors]) for x in (X, M @ X))
    size = np.abs(M @ X).max()
    assert np.abs(a - b).max() < 100 * EPS * size * 20 and prob.cost({"x": X}) > 1        # 20: the largest whitener


@pytest.mark.parametrize("G", [lie.SE2, lie.SE3], ids=["SE2", "SE3"])
def test_a_pose_graph_solved_in_another_world_is_the_same_graph(G):
    """The first pose is held. Started from M times the poses, the solver ends at M times its end."""
    rng = np.random.default_rng(6)
    X, prob = graph(G, rng)
    M, step = G.exp(rng.normal(0, 2.0, G.dim)), 1e-10                                  # solve.solve's dx_tol
    a, b = (solve.solve(prob, {"x": x}, dx_tol=step)[0]["x"] for x in (X, M @ X))
    assert np.abs(M @ a - b).max() < 10 * step * max(1.0, np.abs(M @ a).max())


# ---------------------------------------------------------------- bundle adjustment

def camera_frame(T, X):
    return np.einsum("cij,pj->cpi", T[:, :3, :3], X) + T[:, None, :3, 3]


@pytest.mark.parametrize("stereo", [False, True])
def test_the_numbering_of_the_landmarks_does_not_matter(stereo):
    sc = ba.synthetic_scene(n_cams=5, n_pts=60, stereo=stereo, seed=7)
    prob, s = sc["prob"], sc["init"]
    rng = np.random.default_rng(7)
    new = rng.permutation(len(s.X))                                   # point k becomes point new[k]
    rows = rng.permutation(len(prob.ci))                              # and the observations come in another order
    X = np.empty_like(s.X)
    X[new] = s.X
    other = ba.BA(prob.ci[rows], new[prob.pj[rows]], prob.z[rows], prob.s[rows], prob.K, prob.b)
    a, _ = ba.solve(prob, s, fixed=[0, 1], max_iter=3)
    b, _ = ba.solve(other, ba.State(s.T, X), fixed=[0, 1], max_iter=3)
    U, V, W, *_ = ba.normal_blocks(prob, a)
    free = np.r_[ba.free_mask(len(s.T), 6, [0, 1]), np.ones(3 * len(s.X), bool)]
    bound = np.linalg.cond(ba.full_hessian(U, V, W, prob.ci, prob.pj).toarray()[np.ix_(free, free)]) * EPS * np.abs(s.X).max()
    assert np.abs(b.X[new] - a.X).max() < bound and np.abs(b.T - a.T).max() < bound and np.abs(a.X - s.X).max() > 1e3 * bound


@pytest.mark.parametrize("stereo", [False, True])
def test_reprojection_does_not_hang_on_the_world(stereo):
    """Points moved by a similarity and cameras with them: the same pixels. A stereo pair fixes the scale, so there it stays 1."""
    sc = ba.synthetic_scene(n_cams=4, n_pts=50, stereo=stereo, seed=8)
    prob, s = sc["prob"], sc["init"]
    rng = np.random.default_rng(8)
    M, k = pose(rng, 2.0, 30.0), 1.0 if stereo else 3.7
    T = s.T @ inv_T(M)                                                # R_cw R^T
    T[:, :3, 3] = k * T[:, :3, 3]
    X = k * moved(M, s.X)
    assert np.allclose(camera_frame(T, X), k * camera_frame(s.T, s.X), rtol=0, atol=100 * EPS * k * 60)
    r, r2 = prob.residual(s), prob.residual(ba.State(T, X))
    depth = camera_frame(s.T, s.X)[prob.ci, prob.pj, 2].min()
    assert np.abs(r2 - r).max() < 100 * EPS * 60 / depth * np.abs(prob.z[np.isfinite(prob.z)]).max() * prob.s.max()


# ---------------------------------------------------------------- trajectories

@pytest.mark.parametrize("seed", range(20))
def test_pairing_times_run_backwards_gives_the_same_pairs(seed):
    """Random times, so that no two differences are equal: of equals the earlier one is taken, which has no mirror image."""
    rng = np.random.default_rng(seed)
    ref, est = np.sort(rng.uniform(0, 10, 40)), np.sort(rng.uniform(0, 10, 55))
    i, j = ev.associate(ref, est, 0.3, offset=0.05)
    i2, j2 = ev.associate(-ref[::-1], -est[::-1], 0.3, offset=-0.05)
    assert len(i) > 10
    assert set(zip(i.tolist(), j.tolist())) == set(zip((len(ref) - 1 - i2).tolist(), (len(est) - 1 - j2).tolist()))


@pytest.mark.parametrize("mode", ["se3", "sim3"])
def test_the_error_of_a_trajectory_does_not_hang_on_the_world_of_the_estimate(mode):
    rng = np.random.default_rng(9)
    ref = np.array([pose(rng, 1.0, 20.0) for _ in range(50)])
    est = ref.copy()
    est[:, :3, 3] += rng.normal(0, 0.1, (50, 3))
    other = pose(rng, 2.0, 50.0) @ est
    if mode == "sim3":
        other[:, :3, 3] *= 2.5
    a, b = (ev.ate(ref, ev.align(ref, x, mode)[0])[1] for x in (est, other))
    assert 0.1 < a < 0.3 and abs(a - b) < 100 * EPS * np.abs(other[:, :3, 3]).max()


# ---------------------------------------------------------------- preintegration

@pytest.mark.parametrize("kernels", [True, False])
def test_an_imu_interval_cut_in_two_composes_to_the_whole(kernels):
    """At any sample: the midpoint rule gives each half its side of that sample, so the composition is exact, not of some order."""
    rng = np.random.default_rng(10)
    gyro, acc = rng.normal(0, 0.5, (101, 3)), rng.normal([0, 0, 9.8], 1.0, (101, 3))
    bg, b_a, dt, noise = rng.normal(0, 0.01, 3), rng.normal(0, 0.05, 3), 0.005, (1.7e-4, 2e-3)
    with _native.off() if not kernels else _nothing():
        whole = preint.preintegrate(gyro, acc, dt, bg, b_a, noise)
        for m in (1, 37, 99):
            a = preint.preintegrate(gyro[:m + 1], acc[:m + 1], dt, bg, b_a, noise)
            b = preint.preintegrate(gyro[m:], acc[m:], dt, bg, b_a, noise)
            bound = 101 * EPS * 10.0                                  # 101 steps of numbers below 10
            assert np.abs(a.dR @ b.dR - whole.dR).max() < bound
            assert np.abs(a.dv + a.dR @ b.dv - whole.dv).max() < bound
            assert np.abs(a.dp + a.dv * b.dt + a.dR @ b.dp - whole.dp).max() < bound
            assert abs(a.dt + b.dt - whole.dt) < bound
