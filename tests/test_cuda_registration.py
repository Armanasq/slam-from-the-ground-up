"""slamfoundry._native.registration_cuda, the steps of a registration on the GPU, against the CPU code and against pairs found and summed one by one."""
import numpy as np
import pytest

from slamfoundry import _native, lie, registration as rg
from test_cuda import cuda, usable  # noqa: F401
from test_native_tree import by_hand

pytestmark = pytest.mark.skipif(not usable("registration") or _native.load("tree") is None, reason="registration_cuda or tree is not built, or there is no card")
PLACE = {"point_to_plane": "N", "gicp": "C", "ndt": "info"}


def scene(seed=5, n=1500, noise=0.02):
    """Two samplings of a floor and two walls, and the motion between them"""
    def walls(rng):
        return np.r_[np.c_[rng.uniform(-10, 10, (n, 2)), rng.normal(0, noise, n)], np.c_[rng.uniform(-10, 10, n), rng.normal(5, noise, n), rng.uniform(0, 4, n)],
                     np.c_[rng.normal(-8, noise, n), rng.uniform(-10, 10, n), rng.uniform(0, 4, n)]]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = lie.exp_so3([0.01, -0.02, 0.03]), [0.3, -0.2, 0.05]
    return walls(np.random.default_rng(seed)), (walls(np.random.default_rng(seed + 1)) - T[:3, 3]) @ T[:3, :3], T


def match(method, src, tgt, **swap):
    given = dict(P=src.P, C=src.C if method == "gicp" else None, tree=tgt.tree.twin(), A=getattr(tgt, PLACE[method]), reach=2.0)
    return _native.load("registration_cuda").Match(method, **{**given, **swap})


@pytest.mark.parametrize("method", PLACE)
def test_a_step_from_its_definition(method):
    """The pairs from every distance, the sums from J^T M J written out: NumPy only."""
    A, B, T = scene(n=300)
    src, tgt = rg.Cloud(B), rg.NDTMap(A) if method == "ndt" else rg.Cloud(A)
    Mu = tgt.mu if method == "ndt" else tgt.P
    T = T.copy()
    T[:3, 3] += [0.1, 0.05, -0.02]
    P = B @ T[:3, :3].T + T[:3, 3]
    d, j = by_hand(Mu, P, 3 if method == "ndt" else 1, 2.0)
    i, c = np.nonzero(np.isfinite(d))
    j = j[i, c]
    q, J = P[i] - Mu[j], np.concatenate([np.tile(np.eye(3), (len(i), 1, 1)), -np.array([rg.hat(p) for p in P[i]])], 2)
    if method == "point_to_plane":
        M = np.einsum("ni,nj->nij", tgt.N[j], tgt.N[j])
    elif method == "gicp":
        M = np.linalg.inv(tgt.C[j] + T[:3, :3] @ src.C[i] @ T[:3, :3].T)
    else:
        M = tgt.info[j] * np.exp(-0.5 * np.einsum("ni,nij,nj->n", q, tgt.info[j], q))[:, None, None]
    H0, g0 = np.einsum("nki,nkl,nlj->ij", J, M, J), np.einsum("nki,nkl,nl->i", J, M, q)
    step = match(method, src, tgt)
    H, g, n = step.sums(T)
    s = np.sqrt(np.diag(H0))
    terms = np.abs(np.einsum("nki,nkl,nl->ni", J, M, q)).sum(0)                              # g is a small sum of large terms
    assert n == len(i) > 500 and np.abs((H - H0) / np.outer(s, s)).max() < 1e-12 and np.all(np.abs(g - g0) < 1e-12 * terms) and np.array_equal(H, H.T)
    again = step.sums(T)
    assert np.array_equal(H, again[0]) and np.array_equal(g, again[1])


@pytest.mark.parametrize("method", PLACE)
def test_register_equals_the_processor(method, cuda, monkeypatch):  # noqa: F811
    A, B, T = scene()
    src, tgt = rg.Cloud(B), rg.NDTMap(A) if method == "ndt" else rg.Cloud(A)
    past, past0 = [], []
    got, info = rg.register(src, tgt, method=method, history=past)
    assert rg._on_card(src, tgt, method, 2.0) is not None
    monkeypatch.setattr(_native, "_cuda", False)
    want, info0 = rg.register(src, tgt, method=method, history=past0)
    assert np.abs(got - want).max() < 1e-9 and np.abs(got - T).max() < 0.02 and len(past) == len(past0)
    assert all(info[k] == info0[k] for k in ("iterations", "inliers", "stopped")) and abs(info["weakest"][0] / info0["weakest"][0] - 1) < 1e-9


@pytest.mark.parametrize("method", PLACE)
def test_no_overlap_gives_the_guess_back(method, cuda):  # noqa: F811
    A, B, _ = scene()
    src, tgt, T0 = rg.Cloud(B + [500.0, 0, 0]), rg.NDTMap(A) if method == "ndt" else rg.Cloud(A), np.eye(4)
    T0[0, 3] = 1.0
    T, info = rg.register(src, tgt, T0, method)
    assert np.array_equal(T, T0) and info["stopped"] == "too_few_pairs" and info["inliers"] == 0 and info["H"] is None


def test_what_goes_to_the_processor(cuda, monkeypatch):  # noqa: F811
    A, B, _ = scene()
    src, tgt = rg.Cloud(B), rg.Cloud(A)
    assert rg._on_card(src, tgt, "point_to_point", 2.0) is None and rg._on_card(rg.Cloud(B[:1000]), tgt, "gicp", 2.0) is None
    flat = rg.Cloud(B)
    flat.C = flat.C * 0
    tgt.C = tgt.C * 0
    assert match("gicp", flat, tgt).sums(np.eye(4)) is None                                  # no inverse
    monkeypatch.setitem(_native._loaded, "registration_cuda", None)
    with pytest.raises(ImportError, match="registration_cuda"):
        rg.register(src, tgt)


def test_what_is_refused():
    A, B, _ = scene(n=200)
    src, tgt = rg.Cloud(B), rg.Cloud(A)

    class Fake:
        def view(self):
            return np.zeros(3).__array_struct__                                              # a capsule of something else
    for method, bad in (("icp", {}), ("gicp", dict(C=None)), ("gicp", dict(C=src.C[1:])), ("gicp", dict(A=tgt.N)), ("point_to_plane", dict(A=tgt.N[1:])),
                        ("point_to_plane", dict(P=src.P[:, :2])), ("point_to_plane", dict(P=src.P[:0])), ("point_to_plane", dict(P=src.P * np.nan)),
                        ("point_to_plane", dict(tree=Fake()))):
        with pytest.raises((ValueError, TypeError)):
            match(method, src, tgt, **bad) if method in PLACE else _native.load("registration_cuda").Match(method, src.P, None, tgt.tree.twin(), tgt.N, 2.0)
    with pytest.raises(ValueError):
        match("point_to_plane", src, tgt).sums(np.eye(3))


def test_a_loop_of_lidar_slam_is_the_same(monkeypatch):
    """lidar_slam's registration of two local maps, with its clouds kept from the first time: card and processor."""
    from slamfoundry import lidar_slam
    from test_lidar_slam import Given, pose, scan, town
    rng = np.random.default_rng(5)
    world, T = town(rng), np.array([pose(x, -40.0, 0.0) for x in (0.0, 1.0)])
    slam = lidar_slam.LidarSLAM(odometry=Given(T))
    for t in T:
        slam.step(scan(world, t, rng))
    slam.key, slam.scans, slam.way = [0, 1], [slam.scans[0], scan(world, T[1], rng)], [0.0, 100.0]
    plain = slam._register(0, 1, slam._cloud(1, 1.0), 0, 0.1)
    monkeypatch.setattr(_native, "_cuda", True)
    monkeypatch.setattr(rg, "_CUDA_FROM", 0)
    card = slam._register(0, 1, slam._cloud(1, 1.0), 0, 0.1)
    assert isinstance(plain, lidar_slam.Loop) and isinstance(card, lidar_slam.Loop), (plain, card)
    assert np.abs(card.T - plain.T).max() < 1e-9 and np.allclose(card.cov, plain.cov, rtol=1e-6, atol=0) and card.overlap == plain.overlap
