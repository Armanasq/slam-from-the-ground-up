"""Chapter 26 checks of slamfoundry.lio. Known answers: LAPACK's eigh, a brute-force voxel filter, the exact inverse of the
sensor model, the second-order term of a constant twist worked out by hand, chapter 18's strapdown step, finite
differences, the textbook Kalman update, and the Gauss-Newton solution of the same point-to-plane problem."""
import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree
from slamfoundry import _native, imu, lio, lie, pose
from slamfoundry import registration as rg

rng = np.random.default_rng(26)


def test_smallest_eigvec_against_lapack():
    pytest.importorskip("numba", reason="the extra `fast` is not installed")
    for scale in ([1, 1, 1], [1, 1, 1e-3], [1, 1e-3, 1e-6], [5, 5, 5]):
        for _ in range(200):
            V = pose.rotvec_to_R(rng.normal(size=3))
            S = V @ np.diag(np.array(scale) * rng.uniform(0.5, 1.5, 3)) @ V.T
            n = np.array(lio._smallest_eigvec(S[0, 0], S[0, 1], S[0, 2], S[1, 1], S[1, 2], S[2, 2])[:3])
            ref = np.linalg.eigh(S)[1][:, 0]
            assert abs(abs(n @ ref) - 1) < 1e-6


def test_fused_kernel_equals_numpy():
    pytest.importorskip("numba", reason="the extra `fast` is not installed")
    Q = rng.normal(size=(400, 5, 3)) * [1, 1, 0.05] + rng.normal(size=(400, 1, 3)) * 3
    P = Q.mean(1) + rng.normal(size=(400, 3)) * 0.1
    Q[:100] = Q[:100] * [1, 0.01, 1]                            # some lines and blobs, which eq-planar rejects
    Q[100:150] = Q[100:150] * [1, 1, 20]
    o = np.array([3.0, -2.0, 1.0])
    H, g, used = lio._p2pl_normal_equations(P, Q, 0.3, o)
    N, C, planar = lio.plane_fit(Q)
    N, C, Pp = N[planar], C[planar], P[planar]
    r = np.einsum("ij,ij->i", N, Pp - C)
    xi, H2, _ = lio.p2pl_weighted_step(Pp, N, C, lio.gm_weight(r, 0.3), o)
    assert used == planar.sum() and 150 < used < 400
    assert np.abs(H - H2).max() < 1e-9 and np.abs(np.linalg.solve(H, -g) - xi).max() < 1e-9


def test_keep_first_per_voxel_brute_force():
    P = rng.uniform(-3, 3, (3000, 3))
    for n in (1, 3):
        seen, keep = {}, []
        for i, p in enumerate(P):
            key = tuple(np.floor(p / 0.7).astype(int))
            seen[key] = seen.get(key, 0) + 1
            if seen[key] <= n:
                keep.append(i)
        assert np.array_equal(lio.keep_first_per_voxel(P, 0.7, n), keep)


def _first_of(P, size, n=1):
    seen, keep = {}, []
    for i, p in enumerate(P):
        key = tuple(int(np.floor(c / size)) for c in p)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= n:
            keep.append(i)
    return keep


def test_voxels_far_from_the_origin_do_not_collide():
    """21 bits per axis end 2^20 voxels from the origin, and map coordinates lie further out. By hand: at 1 m the point 2^21 m north fell into
    the voxel of the point 1 m east of the origin."""
    assert list(lio.keep_first_per_voxel(np.array([[1.5, 0.5, 0.5], [0.5, 2097152.5, 0.5]]), 1.0)) == [0, 1]
    utm = rng.uniform(-3, 3, (3000, 3)) + [500_000.0, 5_000_000.0, 100.0]               # easting, northing, height: 10^7 voxels of 0.5 m
    wide = np.r_[utm[:50], -utm[:50] * 1000, utm[:50]]                                  # a box of more voxels than int64 counts
    edge = np.array([[-1048576.0, 0, 0], [1048575.0, 0, 0], [1048576.0, 0, 0], [-1048577.0, 0, 0], [0, 1048576.0, 0], [0, 0, 1048576.0]])
    for P, size in ((utm, 0.5), (wide, 0.5), (edge, 1.0), (np.zeros((0, 3)), 0.5)):
        for n in (1, 3):
            assert list(lio.keep_first_per_voxel(P, size, n)) == _first_of(P, size, n)
    assert len(_first_of(utm, 0.5)) > 100 and list(lio.keep_central_per_voxel(edge, 1.0)) == [0, 1, 2, 3, 4, 5]


def test_keep_central_per_voxel_brute_force_in_any_order():
    """One point per voxel, the one nearest its centre: the same points whatever order they come in (no two are equally near here), which the first
    point in array order is not. Odometry and LIO take their registration points so with src_central."""
    rng = np.random.default_rng(3)
    P = rng.uniform(-3, 3, (400, 3))
    near = {}
    for i, p in enumerate(P):
        cell = tuple(np.floor(p / 0.7).astype(int))
        d = np.sum((p - (np.array(cell) + 0.5) * 0.7) ** 2)
        if cell not in near or d < near[cell][0]:
            near[cell] = d, i
    keep = np.sort([i for _, i in near.values()])
    assert np.array_equal(lio.keep_central_per_voxel(P, 0.7), keep) and len(keep) < len(P)
    order = rng.permutation(len(P))
    assert np.array_equal(np.sort(order[lio.keep_central_per_voxel(P[order], 0.7)]), keep)
    assert not np.array_equal(np.sort(order[lio.keep_first_per_voxel(P[order], 0.7)]), lio.keep_first_per_voxel(P, 0.7))
    for make in (lambda **kw: lio.Odometry(voxel_src=0.7, **kw), lambda **kw: lio.LIO([0, 0, -9.81], np.eye(12), np.eye(15), voxel_src=0.7, **kw)):
        assert np.array_equal(make(src_central=True)._source(P), P[keep])
        assert np.array_equal(make()._source(P), P[lio.keep_first_per_voxel(P, 0.7)])


def test_skew_and_deskew_are_inverse():
    P = rng.uniform(-30, 30, (2000, 3))
    s = rng.uniform(0, 1, 2000)
    v, w = np.array([9.0, 0.5, 0.1]), np.array([0.02, -0.01, 0.6])
    assert np.abs(rg.deskew(lio.skew(P, s, v, w), s, v, w) - P).max() < 1e-12


def test_deskew_of_a_constant_twist_error_is_second_order():
    # A sensor moving with a constant body twist (SE(3) exponential): the decoupled model of eq-deskew misses the
    # translation term (1 - cos)/theta^2 [w]x v tau^2, so its error is |w x v| tau^2 / 2 to leading order (by hand).
    v, w = np.array([10.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.5])
    P = rng.uniform(-20, 20, (500, 3))
    s = rng.uniform(0, 1, 500)
    tau = (s - 0.5) * 0.1
    meas = np.array([pose.transform(pose.inv_T(lie.exp_se3(np.r_[v, w] * t)), p[None])[0] for p, t in zip(P, tau)])
    err = np.linalg.norm(rg.deskew(meas, s, v, w) - P, axis=1)
    bound = np.linalg.norm(np.cross(w, v)) * tau ** 2 / 2
    assert np.all(err <= 1.01 * bound + 1e-12) and err.max() > 0.9 * bound.max()


def test_deskew_cv_error_from_the_mean_velocity_of_a_frame():
    # t_delta / dt is v + (w x v) dt / 2, so the error is |w x v| |tau^2 - tau dt| / 2: three times the bound above at
    # the start of the sweep (by hand: 0.5 * 5 * 0.0075 = 18.75 mm)
    v, w, dt = np.array([10.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.5]), 0.1
    s = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    P = rng.uniform(-20, 20, (5, 3))
    tau = (s - 0.5) * dt
    meas = np.array([pose.transform(pose.inv_T(lie.exp_se3(np.r_[v, w] * t)), p[None])[0] for p, t in zip(P, tau)])
    err = np.linalg.norm(lio.deskew_cv(meas, s, lie.exp_se3(np.r_[v, w] * dt)) - P, axis=1)
    assert np.allclose(err, 2.5 * np.abs(tau**2 - tau * dt), rtol=0.03, atol=1e-9)
    assert abs(err[0] - 0.01875) < 2e-4


def test_deskew_cv_uses_the_frame_motion():
    D = pose.make_T(pose.rotvec_to_R([0, 0, 0.05]), [0.9, 0.02, 0.0])
    P = rng.uniform(-30, 30, (100, 3))
    s = rng.uniform(0, 1, 100)
    ref = rg.deskew(P, s, D[:3, 3] / 0.1, lie.log_so3(D[:3, :3]) / 0.1, 1.0, 0.5, 0.1)
    assert np.abs(lio.deskew_cv(P, s, D) - ref).max() < 1e-12


def _state():
    return (pose.rotvec_to_R(rng.normal(size=3)), rng.normal(size=3), rng.normal(size=3) * 5,
            rng.normal(size=3) * 1e-2, rng.normal(size=3) * 0.1)


def test_propagation_mean_equals_chapter_18_and_F_by_finite_differences():
    x, g, dt = _state(), np.array([0, 0, -9.81]), 0.01
    wm, am = np.array([0.1, -0.3, 0.8]), np.array([0.5, 0.2, 9.9])
    (R1, p1, v1, _, _), _ = lio.imu_propagate(x, np.zeros((15, 15)), wm, am, dt, np.zeros((12, 12)), g)
    Rr, vr, pr = imu.strapdown_step(x[0], x[2], x[1], wm - x[3], am - x[4], dt, g=9.81)
    assert np.allclose(R1, Rr, atol=1e-14) and np.allclose(p1, pr) and np.allclose(v1, vr)
    # F: perturb the error state, propagate both, and difference
    Pz = np.eye(15)
    _, FPF = lio.imu_propagate(x, Pz, wm, am, dt, np.zeros((12, 12)), g)
    F = np.zeros((15, 15))
    x1, _ = lio.imu_propagate(x, Pz, wm, am, dt, np.zeros((12, 12)), g)
    h = 1e-7
    for k in range(15):
        d = np.zeros(15); d[k] = h
        xk, _ = lio.imu_propagate(lio.boxplus(x, d), Pz, wm, am, dt, np.zeros((12, 12)), g)
        F[:, k] = lio.boxminus(xk, x1) / h
    assert np.allclose(F @ F.T, FPF, atol=1e-6)


def test_iekf_one_step_equals_kalman_filter_for_a_linear_measurement():
    x0 = _state()
    P0 = np.diag(rng.uniform(0.1, 2, 15))
    H = rng.normal(size=(8, 15)); H[:, 0:3] = 0          # linear in the vector part of the state
    y, Rm = rng.normal(size=8), 0.3

    def res(x):
        return H @ lio.boxminus(x, x0) - y, H, Rm
    x, Pp, _ = lio.iekf_update(x0, P0, res)
    K = P0 @ H.T @ np.linalg.inv(H @ P0 @ H.T + Rm * np.eye(8))
    assert np.allclose(lio.boxminus(x, x0), K @ y, atol=1e-10)
    assert np.allclose(Pp, (np.eye(15) - K @ H) @ P0, atol=1e-10)


def _planes_scene():
    # three walls and a floor, sampled densely: the map; a sparse sample in a moved sensor frame: the scan
    pts = []
    for ax, off in ((0, 8.0), (0, -6.0), (1, 7.0), (2, -1.7)):
        q = rng.uniform(-10, 10, (4000, 3)); q[:, ax] = off
        pts.append(q)
    M = np.vstack(pts)
    return M


def test_iekf_with_a_flat_prior_is_point_to_plane_gauss_newton():
    if _native.load("lidar") is None:
        pytest.importorskip("numba", reason="neither the compiled kernel nor the extra `fast`")
    M = _planes_scene()
    lmap = lio.LocalMap(0.2, 4, 1e9)
    lmap.add(M, np.zeros(3))
    T_true = pose.make_T(pose.rotvec_to_R([0.01, -0.02, 0.05]), [0.3, -0.2, 0.05])
    src = pose.transform(pose.inv_T(T_true), M[::7])
    x0 = (np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))

    def res(x):
        z, Hx, _ = lio.p2pl_rows(src @ x[0].T + x[1], src, x[0], lmap, 1.0)
        return z, Hx, 1e-4
    x, _, _ = lio.iekf_update(x0, np.eye(15) * 1e8, res, max_iter=30, tol=1e-10)
    T_gn, _ = lio.scan_to_map(src, lmap, np.eye(4), max_dist=1.0, tol=1e-10)
    T_ie = pose.make_T(x[0], x[1])
    assert rg.pose_error(T_ie, T_gn)[0] < 1e-3 and rg.pose_error(T_ie, T_true)[0] < 1e-2


def test_p2pl_rows_jacobian_by_finite_differences():
    M = _planes_scene()
    lmap = lio.LocalMap(0.2, 4, 1e9)
    lmap.add(M, np.zeros(3))
    src = M[::50] + rng.normal(size=(len(M[::50]), 3)) * 0.02
    x = (pose.rotvec_to_R([0.001, 0.002, -0.001]), np.array([0.01, 0.0, 0.0]), np.zeros(3), np.zeros(3), np.zeros(3))
    z0, H, _ = lio.p2pl_rows(src @ x[0].T + x[1], src, x[0], lmap, 1.0)
    h = 1e-7
    for k in range(6):
        d = np.zeros(15); d[k] = h
        xk = lio.boxplus(x, d)
        # same associations: re-use the planes of the base point by evaluating with a tiny step
        zk, _, _ = lio.p2pl_rows(src @ xk[0].T + xk[1], src, xk[0], lmap, 1.0)
        assert len(zk) == len(z0)
        assert np.allclose((zk - z0) / h, H[:, k], atol=1e-4)


def test_scan_to_map_step_equals_the_compiled_loop():
    if _native.load("lidar") is None:
        pytest.importorskip("numba", reason="neither the compiled kernel nor the extra `fast`")
    M = _planes_scene()
    lmap = lio.LocalMap(0.2, 4, 1e9)
    lmap.add(M, np.zeros(3))
    src = M[::9] + [0.2, -0.1, 0.03]
    T0 = pose.make_T(np.eye(3), [5.0, 1.0, 0.0])
    xi, n = lio.scan_to_map_step(pose.transform(T0, src), lmap, 1.0, T0[:3, 3])
    T, info = lio.scan_to_map(src, lmap, T0, max_dist=1.0, max_iter=1)
    assert np.allclose(T, lio.apply_about(xi, T0), atol=1e-12) and n == info["inliers"]


def test_update_about_the_sensor_has_the_same_first_order_motion():
    # rotating about o and translating by rho moves p by phi x (p - o) + rho to first order: the Jacobian above
    T = pose.make_T(pose.rotvec_to_R([0.1, 0.2, -0.3]), [400.0, -250.0, 3.0])
    P = rng.normal(size=(20, 3)) * 30 + T[:3, 3]
    xi = np.r_[0.01, -0.02, 0.005, 1e-4, -2e-4, 3e-4] * 1e-3
    moved = pose.transform(lio.apply_about(xi, T) @ pose.inv_T(T), P)
    assert np.allclose(moved - P, np.cross(xi[3:], P - T[:3, 3]) + xi[:3], atol=1e-12)


def test_loam_curvature_by_hand():
    # one ring: a straight wall (c = 0 inside) with a right-angle corner; a corner point has c > 0
    ang = np.linspace(-np.pi + 0.01, np.pi - 0.01, 400)
    P = np.c_[np.cos(ang), np.sin(ang), np.zeros(400)]           # a circle around the sensor: neighbours symmetric
    c = lio.loam_curvature(P * 10)
    # on a circle of radius R with spacing d, |sum| = 2 sum_k R (1 - cos(k d)) -> c = sum_k (1 - cos(k d)) / half
    d = ang[1] - ang[0]
    ref = sum(1 - np.cos(k * d) for k in range(1, 6)) / 5
    assert np.allclose(c[10:-10], ref, rtol=1e-9) and np.isnan(c[:5]).all()


def test_apply_about_keeps_rotation_orthonormal_under_cv_chaining():
    """Regression (ledger D3): T0 = T_k-1 inv_T(T_k-2) T_k-1 without projection doubles the deviation of R from
    SO(3) every frame (1e-16 -> 1e-3 in about 36 frames). apply_about must keep R orthonormal."""
    rng = np.random.default_rng(0)
    poses, delta = [np.eye(4)], np.eye(4)
    for _ in range(80):
        T = lio.apply_about(np.r_[rng.normal(0, 1e-3, 3), rng.normal(0, 1e-4, 3)], poses[-1] @ delta)
        delta = pose.inv_T(poses[-1]) @ T
        poses.append(T)
    R = poses[-1][:3, :3]
    assert np.abs(R @ R.T - np.eye(3)).max() < 1e-12
    assert abs(np.linalg.det(R) - 1) < 1e-12


def room(n, seed):
    """Points on the floor and four walls of a 20 x 20 x 4 m room, seen from its middle, 1 cm of noise."""
    rng = np.random.default_rng(seed)
    P, k = np.c_[rng.uniform(-10, 10, (n, 2)), rng.uniform(-2, 2, n)], rng.integers(0, 5, n)
    P[k == 0, 2] = -2
    for w, (a, s) in enumerate(((0, -10), (0, 10), (1, -10), (1, 10)), 1):
        P[k == w, a] = s
    return P + rng.normal(0, 0.01, P.shape)


def test_odometry_says_which_scans_it_could_not_register():
    """The sensor stands still in a room; scans 6 to 8 are blocked (all returns 0.5 m from the lens, matching nothing).
    Known answer: the pose stays at the origin, the three scans are flagged and none of their points enters the map."""
    od = lio.Odometry()
    for i in range(12):
        blocked = np.random.default_rng(i).normal(size=(4000, 3))
        P = room(20000, i) if i not in (6, 7, 8) else 0.5 * blocked / np.linalg.norm(blocked, axis=1)[:, None]
        T = od.step(P)
        assert np.linalg.norm(T[:3, 3]) < 0.02, i
    assert [i for i, x in enumerate(od.lost) if x] == [6, 7, 8] and len(od.lost) == len(od.poses) == 12
    assert np.linalg.norm(od.lmap.P, axis=1).min() > 1.0


@pytest.mark.parametrize("first", ["blocked", "empty"])
def test_odometry_starts_over_when_its_first_scan_was_useless(first):
    """The first scan shows nothing of the room, then the sensor moves 1.3 m per scan. Known answer: between scan 1, the first good one,
    and scan 6 it moves 6.5 m, and the map begins with scan 1. A blocked scan 0 makes a map that scan 1 throws away, and both are marked: one saw
    nothing, the other had nothing to match. An empty scan 0 starts nothing and has no pose, and scan 1 is a first scan like any other."""
    d = np.random.default_rng(0).normal(size=(4000, 3))
    od = lio.Odometry()
    od.step(0.5 * d / np.linalg.norm(d, axis=1)[:, None] if first == "blocked" else np.zeros((0, 3)))
    T = [od.step(room(20000, i) - [1.3 * i, 0, 0]) for i in range(1, 7)]
    assert np.abs(T[5][:3, 3] - T[0][:3, 3] - [6.5, 0, 0]).max() < 0.02
    assert [i for i, x in enumerate(od.lost) if x] == ([0, 1] if first == "blocked" else []) and len(od.poses) == (7 if first == "blocked" else 6)


def test_the_share_counts_the_points_that_match():
    """A share f of the scan's points is moved 300 m away, where the map has none: the share drops from s to (1 - f) s, by hand. The
    default limit lies between the two mixtures, although the pose is still right in both."""
    m = lio.LocalMap()
    m.add(room(40000, 0), np.zeros(3))
    src = room(3000, 1)
    full = lio.scan_to_map(src, m, np.eye(4))[1]["share"]
    assert full > 0.9                                    # the rest lies in the corners, on no single plane
    for f, lost in ((0.3, False), (0.6, True)):
        far = src + np.where(np.arange(3000) < f * 3000, 300.0, 0)[:, None]
        assert abs(lio.scan_to_map(far, m, np.eye(4))[1]["share"] - (1 - f) * full) < 0.02
        od = lio.Odometry()
        od.step(room(20000, 2))
        od.step(far, src=far)
        assert od.lost[1] == lost, (f, od.share)


def _shell(seed):
    d = np.random.default_rng(seed).normal(size=(4000, 3))
    return 0.5 * d / np.linalg.norm(d, axis=1)[:, None]


def _filter(v0):
    q = np.diag([1e-6] * 3 + [1e-4] * 3 + [1e-12] * 6)
    return lio.LIO([0, 0, -9.81], q, np.diag([1e-8] * 6 + [1e-4] * 3 + [1e-8] * 6), v0=np.array(v0, float))


def test_lio_flies_on_its_imu_through_blocked_scans_and_says_so():
    """The sensor moves at 5 m/s along x, 0.5 m per scan, and scans 4 to 6 are blocked. Known answer: x = 0.5 i at every scan. In the blocked
    ones the state and its covariance are the ones that the IMU alone gives, and no blocked point enters the map."""
    f, w, a = _filter([5, 0, 0]), np.zeros((10, 3)), np.tile([0, 0, 9.81], (10, 1))
    for i in range(10):
        P = _shell(i) if i in (4, 5, 6) else room(20000, i) - [0.5 * i, 0, 0]
        x, cov = f.x, f.P
        T = f.step(P, w, a, 0.01)
        assert np.abs(T[:3, 3] - [0.5 * i, 0, 0]).max() < 0.02, i
        if i in (4, 5, 6):
            for _ in range(10):
                x, cov = lio.imu_propagate(x, cov, w[0], a[0], 0.01, f.Q, f.g)
            assert np.allclose(f.P, cov, rtol=1e-9, atol=1e-18) and np.allclose(f.x[1], x[1], atol=1e-12)
    assert [i for i, s in enumerate(f.lost) if s] == [4, 5, 6] and len(f.share) == len(f.poses) == 10
    assert np.linalg.norm(f.lmap.P - [2.5, 0, 0], axis=1).min() > 1.0


def test_lio_starts_its_map_over_when_the_first_scan_was_blocked():
    """The first scan is blocked, the rest see the room from a sensor at rest. The map begins again with scan 1, and both are marked."""
    f, w, a = _filter([0, 0, 0]), np.zeros((10, 3)), np.tile([0, 0, 9.81], (10, 1))
    for i in range(5):
        T = f.step(_shell(0) if i == 0 else room(20000, i), w, a, 0.01)
    assert np.abs(T[:3, 3]).max() < 0.02 and [i for i, s in enumerate(f.lost) if s] == [0, 1]


@pytest.mark.parametrize("compiled", [True, False])
def test_a_registration_that_gives_up_returns_the_guess(compiled):
    """Ten points of the floor alone leave x, y and yaw to the noise: the first step throws the scan 13.6 m, out of the
    room, and the second finds nothing to match. Known answer: "too_few_pairs" promises the guess itself."""
    r = np.random.default_rng(8)
    src = np.c_[r.uniform(-3, 3, (10, 2)), -1.8 + r.normal(0, 0.05, 10)]
    m = lio.LocalMap(0.2, 5)
    m.add(room(20000, 1), np.zeros(3))
    with contextlib.nullcontext() if compiled else _native.off():
        T, info = lio.scan_to_map(src, m, np.eye(4))
    assert info["stopped"] == "too_few_pairs" and info["iterations"] == 2 and info["share"] == 0
    assert np.array_equal(T, np.eye(4))


@pytest.mark.parametrize("compiled", [True, False])
def test_a_perfect_floor_fixes_no_pose(compiled):
    """All normals are exactly vertical, so the normal equations are singular: no pose, and no crash either."""
    x, y = np.meshgrid(np.arange(-3, 3, 0.25), np.arange(-3, 3, 0.25))
    m = lio.LocalMap(0.2, 5)
    m.add(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)], np.zeros(3))
    src = np.c_[np.random.default_rng(0).uniform(-2, 2, (50, 2)), np.full(50, 0.1)]
    with contextlib.nullcontext() if compiled else _native.off():
        T, info = lio.scan_to_map(src, m, np.eye(4))
    assert info["stopped"] == "too_few_pairs" and info["share"] == 0 and np.array_equal(T, np.eye(4))


def test_a_correction_after_a_blind_stretch_is_no_speed():
    """The sensor moves 0.25 m per scan, is covered for ten scans and stands still meanwhile, so the prediction ends 2.5 m
    too far (by hand). The first good scan must find the map again, and the 2.5 m must not become the speed."""
    def seen(x, seed):
        return room(20000, seed) - [x, 0, 0]
    od = lio.Odometry(voxel_src=0.5, voxel_merge=0.2, lmap=lio.LocalMap(0.2, 5))
    for i in range(6):
        od.step(seen(0.25 * i, i))
    speed = od.delta.copy()
    assert np.abs(speed[:3, 3] - [0.25, 0, 0]).max() < 0.02
    for i in range(10):
        od.step(_shell(i))
    assert abs(od.poses[-1][0, 3] - 1.25 - 2.5) < 0.1 and all(od.lost[6:])
    for i in range(3):
        T = od.step(seen(1.25, 20 + i))
        assert np.abs(T[:3, 3] - [1.25, 0, 0]).max() < 0.02
        if i == 0:
            assert np.array_equal(od.delta, speed)
    assert np.abs(od.delta[:3, 3]).max() < 0.02


def _three_walls(n, seed):
    """Two walls and a floor that meet at a corner, seen from 3 m away from each."""
    r = np.random.default_rng(seed)
    P = r.uniform(0, 9, (n, 3))
    P[np.arange(n), np.arange(n) % 3] = 0
    return P + r.normal(0, 0.005, P.shape) - 3


@pytest.mark.parametrize("make", [lambda: lio.Odometry(), lambda: _filter([0, 0, 0])], ids=["Odometry", "LIO"])
def test_a_larger_scan_that_matches_nothing_does_not_replace_the_map(make):
    """Something has matched the map, so it is good. Then comes a scan with more points than the map holds, all of them 60 m away. Known answer: the
    map stays to the last bit, the scan is lost, and the next good scan is at the origin again."""
    od, imu = make(), (np.zeros((10, 3)), np.tile([0, 0, 9.81], (10, 1)), 0.01)
    step = (lambda P: od.step(P, *imu)) if isinstance(od, lio.LIO) else od.step
    for i in range(3):
        step(_three_walls(20000, i))
    before, far = od.lmap.P.copy(), np.random.default_rng(9).uniform(40, 80, (20000, 3))
    assert not any(od.lost) and min(od.share[1:]) > 0.8 and len(far[lio.keep_first_per_voxel(far, 0.5)]) > len(before)
    step(far)
    assert np.array_equal(od.lmap.P, before) and od.start == 0 and od.lost == [False] * 3 + [True] and od.share[-1] == 0
    T = step(_three_walls(20000, 5))
    assert np.abs(T[:3, 3]).max() < 0.02 and not od.lost[-1]


def test_a_map_that_was_handed_over_is_never_thrown_away():
    """The caller's map holds a room; the first scans see nothing of it and have more points than it holds."""
    m = lio.LocalMap()
    m.add(room(20000, 0), np.zeros(3))
    before, far = m.P.copy(), np.random.default_rng(9).uniform(40, 80, (20000, 3))
    od = lio.Odometry(lmap=m)
    for x in (0, 200):
        od.step(far + x)
    assert set(map(tuple, before)) <= set(map(tuple, od.lmap.P)) and od.lost[1]


@pytest.mark.parametrize("n", [1, 5])
def test_lio_learns_nothing_from_a_few_points(n):
    """A map of a room, then a scan of n points 0.2 m above its floor, without IMU samples. A point finds a plane near it wherever the sensor is, so this
    is no evidence. Known answer: state and covariance stay to the last bit, the scan is lost, and its points are not in the map."""
    f, w, a = _filter([0, 0, 0]), np.zeros((10, 3)), np.tile([0, 0, 9.81], (10, 1))
    for i in range(3):
        f.step(room(20000, i), w, a, 0.01)
    f.P[5, 5] = 0.04                                     # the height is known to 0.2 m
    x, P, m = f.x, f.P.copy(), f.lmap.P.copy()
    f.step(np.c_[np.linspace(-3, 3, n), np.linspace(2, 4, n), np.full(n, -1.8)], np.zeros((0, 3)), np.zeros((0, 3)), 0.01)
    assert f.share[-1] == 0 and f.lost[-1] and len(f.weak[-1]) == 6
    assert all(np.array_equal(u, v) for u, v in zip(f.x, x)) and np.array_equal(f.P, P) and np.array_equal(f.lmap.P, m)


def test_lio_keeps_its_doubt_along_what_the_scan_does_not_hold():
    """Two walls y = -2 and 2, a floor and a ceiling, all without an end: nothing holds x. The noise of the points tilts the fitted planes, so the normal
    equations hold x a little all the same. Known answer: x and its variance are those of the IMU alone, while y, z and the angles become better known."""
    def tube(seed):
        r = np.random.default_rng(seed)
        P = r.uniform([-25, -2, -2], [25, 2, 2], (30000, 3))
        k = np.arange(len(P)) % 4
        P[k == 0, 1], P[k == 1, 1], P[k == 2, 2], P[k == 3, 2] = -2, 2, -2, 2
        return P + r.normal(0, 0.02, P.shape)
    f, w, a = _filter([0, 0, 0]), np.zeros((10, 3)), np.tile([0, 0, 9.81], (10, 1))
    f.step(tube(0))
    f.P[:6, :6] = np.diag([1e-2] * 3 + [0.04] * 3)
    x, P = f.x, f.P
    for _ in range(10):
        x, P = lio.imu_propagate(x, P, w[0], a[0], 0.01, f.Q, f.g)
    f.step(tube(1), w, a, 0.01)
    assert len(f.weak[1]) == 1 and abs(abs(f.weak[1][0, 0]) - 1) < 0.02 and f.lost[1] and f.share[1] > 0.7
    assert abs(f.P[3, 3] / P[3, 3] - 1) < 0.01 and abs(f.x[1][0] - x[1][0]) < 0.005
    assert (np.diag(f.P)[[0, 1, 2, 4, 5]] < 0.05 * np.diag(P)[[0, 1, 2, 4, 5]]).all()


@pytest.mark.parametrize("scene, free", [("floor", [0, 1, 5]), ("tower", [5]), ("room", [])])
def test_weak_directions_are_the_free_ones(scene, free):
    """By hand: a floor leaves x, y and the turn about z free, the inside of a round tower the turn about its axis, a room nothing."""
    def scan(seed):
        r = np.random.default_rng(seed)
        P = np.c_[r.uniform(-15, 15, (20000, 2)), np.full(20000, -1.7)]
        if scene == "tower":
            P, u = P[np.linalg.norm(P[:, :2], axis=1) < 8], r.uniform(0, 2 * np.pi, 15000)
            P = np.concatenate([P, np.c_[8 * np.cos(u), 8 * np.sin(u), r.uniform(-1.7, 6, 15000)]])
        return room(20000, seed) if scene == "room" else P + r.normal(0, 0.02, P.shape)
    od = lio.Odometry()
    od.step(scan(0))
    od.step(scan(1))
    W = od.weak[1]
    assert od.weak[0].shape == (0, 6) and W.shape == (len(free), 6) and od.lost[1] == bool(free)
    if free:
        Q = np.linalg.qr(W.T)[0]
        assert np.linalg.norm(Q[free], axis=0).min() > 0.95              # they span the free axes and nothing else


def test_points_on_one_line_or_in_one_place_leave_their_turns_free():
    """The points move with the pose as by hand: those on a line that two planes hold leave the way along it and the turn about it free, one place that
    three planes hold leaves three turns, and so does the sensor's own. The turns that move no point come as 1 rad."""
    x, d = np.linspace(1, 60, 60), np.array([1, 2, 0.5]) / np.linalg.norm([1, 2, 0.5])
    a = np.cross(d, [1, 0, 0]) / np.linalg.norm(np.cross(d, [1, 0, 0]))
    for q, planes, free in ((x[:, None] * [1, 0, 0], np.eye(3)[1:], 2), (x[:, None] * d, [a, np.cross(d, a)], 2), (x[:, None] * [1, 0, 0] + [0, 2, 1], np.eye(3)[1:], 2),
                            (np.tile([3.0, 1, 2], (60, 1)), np.eye(3), 3), (np.zeros((60, 3)), np.eye(3), 3)):
        J = np.concatenate([np.c_[np.tile(n, (60, 1)), np.cross(q, n)] for n in planes])
        weak, keep = lio.weak_directions(J.T @ J / len(planes), q, np.zeros(3), SimpleNamespace(tree=cKDTree(q)), 1000.0)
        assert len(weak) == free and np.allclose(keep @ keep, keep, atol=1e-9) and np.linalg.matrix_rank(keep, 1e-6) == 6 - free
        assert np.abs(keep @ weak.T).max() < 1e-7 and np.linalg.norm(weak[:, 3:], axis=1).max() < 1 + 1e-9
        still = [w for w in weak if np.abs(w[:3] + np.cross(w[3:], q)).max() < 1e-9]
        assert len(still) == (1 if free == 2 else 3) and np.allclose([np.linalg.norm(w[3:]) for w in still], 1)


def _street_corner():
    """A town of box-shaped houses beside two streets that cross, and poses of a car that drives 1 m per scan and turns left with a radius of 8 m,
    7.2 degrees per scan from one scan to the next. Returns scan(i) and the poses."""
    r, P = np.random.default_rng(1), []
    for x in range(-60, 61, 20):
        for y in range(-60, 61, 20):
            c, s, h = np.array([x + 10, y + 10]) + r.uniform(-1, 1, 2), r.uniform(4, 6, 2), r.uniform(3, 8)
            for a in (0, 1):
                for side in (-1, 1):
                    q = r.uniform(-1, 1, (int(60 * h), 3))
                    q[:, a], q[:, 2] = side, (q[:, 2] + 1) / 2 * h - 1.7
                    P.append(q * [*s, 1] + [*c, 0])
    P = np.concatenate([*P, np.c_[r.uniform(-60, 60, (30000, 2)), np.full(30000, -1.7)]])
    yaw = np.r_[np.zeros(12), np.arange(1, 12) / 8, np.full(6, 11 / 8)]
    T = [np.eye(4)]
    for a, b in zip(yaw, yaw[1:]):                       # along the chord of the arc
        T.append(pose.make_T(pose.rotvec_to_R([0, 0, b]), T[-1][:3, 3] + [np.cos((a + b) / 2), np.sin((a + b) / 2), 0]))

    def scan(i):
        near = P[(np.linalg.norm(P[:, :2] - T[i][:2, 3], axis=1) < 45) & (np.random.default_rng(i).random(len(P)) < 0.5)]
        return pose.transform(pose.inv_T(T[i]), near) + np.random.default_rng(100 + i).normal(0, 0.02, near.shape)
    return scan, T


def test_odometry_follows_a_turn_that_begins_from_one_scan_to_the_next():
    """At the onset the prediction is 7.2 degrees off, 5 m at 40 m of range, and the registration looks 1 m far. Known answer: the poses."""
    scan, T = _street_corner()
    od = lio.Odometry()
    for i in range(len(T)):
        E = pose.inv_T(T[i]) @ od.step(scan(i))
        assert np.linalg.norm(E[:3, 3]) < 0.1 and np.degrees(np.linalg.norm(lie.log_so3(E[:3, :3]))) < 0.3, (i, od.share[-2:])
    assert not any(od.lost)


def test_lio_with_an_axis_stuck_or_out_of_range_lets_the_scans_decide():
    """The car drives at 5 m/s along x and is at 0.5 i at scan i. The accelerometer's x is held at 6 m/s^2 for 0.3 s, or reads its full scale of 50 for one sample.
    Checked, the poses stay right and health() names the sensor; unchecked, the held axis pulls the pose away. Without a fault the bits are the same."""
    rng = np.random.default_rng(0)
    w, clean = 1e-6 * rng.standard_normal((10, 10, 3)), [0, 0, 9.81] + 1e-6 * rng.standard_normal((10, 10, 3))
    stuck, full = clean.copy(), clean.copy()
    stuck[4:7, :, 0], full[4, 3, 0] = 6.0, 50.0

    def fly(a, ranges):
        f, said = _filter([5, 0, 0]), []
        f = lio.LIO(f.g, f.Q, f.P, v0=f.x[2], imu_range=ranges)
        for i in range(10):
            f.step(room(20000, i) - [0.5 * i, 0, 0], w[i], a[i], 0.01)
            said.append(f.health())
        return f, said, np.abs(np.array(f.poses)[:, :3, 3] - np.c_[0.5 * np.arange(10), np.zeros((10, 2))]).max()
    ranges = 10.0, 50.0
    f, said, err = fly(stuck, ranges)
    assert err < 0.03 and [str(x) for x in f.imu_faults] == ["acc x is stuck at 6 m/s^2, 10 samples or more, from 0.300000 s"]
    assert [h.state for h in said] == ["ok"] * 4 + ["weak"] * 3 + ["ok"] * 3 and said[5].why == "the acc has a stuck or saturated axis"
    assert fly(stuck, None)[2] > 2 * err
    f, said, err = fly(full, ranges)
    assert err < 0.02 and [x.kind for x in f.imu_faults] == ["range"] and said[4].state == "weak" and said[5].state == "ok"
    assert np.array_equal(fly(clean, ranges)[0].poses, fly(clean, None)[0].poses)
    with pytest.raises(ValueError, match="NaN"):
        f.step(room(20000, 0), np.full((10, 3), np.nan), clean[0], 0.01)


def test_lio_takes_a_time_for_every_sample():
    """No scan matches, so the IMU decides. By hand: accelerations of 1, 2 and -1 m/s^2 along x held for 0.1, 0.3 and 0.05 s give v = 0.1, 0.7, 0.65 and
    x = 0.005, 0.125, 0.15875. White noise of density s gives the velocity a variance of s^2 times the 0.45 s, however they are cut up."""
    s, dt, a = 0.02, np.array([0.1, 0.3, 0.05]), np.array([[1, 0, 9.81], [2, 0, 9.81], [-1, 0, 9.81]])
    Q = np.zeros((12, 12))
    Q[3:6, 3:6] = np.eye(3) * s**2 / np.median(dt)
    f = lio.LIO([0, 0, -9.81], Q, np.zeros((15, 15)) + 1e-12 * np.eye(15))
    f.step(room(20000, 0))
    f.step(_shell(0), np.zeros((3, 3)), a, dt)
    assert np.allclose(f.x[2], [0.65, 0, 0], atol=1e-12) and np.allclose(f.x[1], [0.15875, 0, 0], atol=1e-12)
    assert np.allclose(np.diag(f.P)[6:9], s**2 * 0.45, rtol=1e-6)
    for bad in (dt[:2], [0.1, 0, 0.1], [0.1, np.nan, 0.1]):
        with pytest.raises(ValueError, match="dt"):
            f.step(_shell(0), np.zeros((3, 3)), a, bad)


def test_lio_with_the_lidar_somewhere_else_on_the_imu():
    """The IMU turns by 0.5 rad/s about z on the spot, and the LiDAR sits 0.8 m in front of it, turned by a quarter and tilted. By hand: after 1 s the IMU is at the
    origin, turned by 0.5 rad, and the LiDAR has gone from (0.8, 0) to 0.8 (cos 0.5, sin 0.5). The same filter with the points given in the IMU's frame is the
    case of one frame, and equals it. With the mount left out the pose is wrong by far more."""
    M = pose.make_T(pose.rotvec_to_R([0, 0, np.pi / 2]) @ pose.rotvec_to_R([0.3, 0, 0]), [0.8, 0.0, 0.2])
    w, a, err = np.tile([0, 0, 0.5], (10, 1)), np.tile([0, 0, 9.81], (10, 1)), {}
    for name, T_IL in (("right", M), ("one frame", None), ("left out", None)):
        f = _filter([0, 0, 0])
        f = lio.LIO(f.g, f.Q, f.P, T_IMU_LIDAR=T_IL)
        for i in range(11):
            P = pose.transform(pose.inv_T(pose.make_T(pose.rotvec_to_R([0, 0, 0.05 * i]), np.zeros(3))), room(20000, i))
            T = f.step(P if name == "one frame" else pose.transform(pose.inv_T(M), P), w, a, 0.01)
        want = pose.make_T(pose.rotvec_to_R([0, 0, 0.5]), np.zeros(3))
        err[name] = np.linalg.norm(T[:3, 3]), np.linalg.norm(lie.log_so3(want[:3, :3].T @ T[:3, :3]))
        if name == "right":
            assert np.abs((T @ M)[:3, 3] - [0.8 * np.cos(0.5), 0.8 * np.sin(0.5), 0.2]).max() < 0.02 and not any(f.lost)
    assert max(err["right"]) < 0.02 and np.allclose(err["right"], err["one frame"], atol=1e-6)
    assert max(err["left out"]) > 10 * max(err["right"])
    with pytest.raises(ValueError, match="T_IMU_LIDAR"):
        lio.LIO(f.g, f.Q, f.P, T_IMU_LIDAR=2 * np.eye(4))


def test_lio_finds_the_speed_it_was_not_told():
    """The car drives at 10 m/s when the filter starts, which takes it for standing, known to 10 m/s. Known answer: the poses, 1 m apart. The planes ahead are 1 m off at first
    and have hardly any weight, so what the scan holds must not be judged before the pose has settled."""
    scan, T = _street_corner()
    q = np.diag([1e-6] * 3 + [1e-4] * 3 + [1e-12] * 6)
    f = lio.LIO([0, 0, -9.81], q, np.diag([1e-8] * 6 + [100.0] * 3 + [1e-4] * 3 + [1e-2] * 3))
    for i in range(6):
        E = pose.inv_T(T[i]) @ f.step(scan(i), np.zeros((10, 3)), np.tile([0, 0, 9.81], (10, 1)), 0.01)
        assert np.linalg.norm(E[:3, 3]) < 0.03, i
    assert not any(f.lost) and np.linalg.norm(f.x[2] - [10, 0, 0]) < 0.3


def test_a_scan_from_elsewhere_stays_out_of_the_map_until_the_map_is_the_wrong_one():
    """Another room with the same floor: longer and wider by 1.6, seen from off its middle. Some of its floor matches, its walls do not. Known answer: the map stays to the last bit
    and the next scan of the first room is at the origin. After three such scans in a row the robot must be in the other room, and the fourth begins its map."""
    od = lio.Odometry()
    for i in range(3):
        od.step(room(20000, i))
    before = od.lmap.P.copy()

    def other(seed):
        return room(20000, seed) * [1.6, 1.6, 1] + [1.5, 0.7, 0]
    od.step(other(5))
    assert 0.1 < od.share[-1] < 0.49 and od.lost[-1] and np.array_equal(od.lmap.P, before)
    T = od.step(room(20000, 6))
    assert np.abs(T[:3, 3]).max() < 0.02 and not od.lost[-1]
    before = od.lmap.P.copy()
    for i in range(3):
        od.step(other(10 + i))
        assert np.array_equal(od.lmap.P, before), i
    for i in range(3):
        od.step(other(20 + i))
    assert all(od.lost[5:9]) and not od.lost[-1] and od.piece == 1 and set(map(tuple, before)).isdisjoint(map(tuple, od.lmap.P))


def test_slipped_is_a_share_that_has_fallen_not_one_that_is_only_low_or_weak():
    """Shares by hand, limit 0.49: 0.483 after 0.60 is above four fifths (0.48), as in the one flagged scan of KITTI 00, whose pose is right. 0.38 after that is
    under four fifths of 0.483, 0.386. A weak direction is lost and has not slipped. Nothing matched has."""
    judge = lio._ScanToMap()
    judge._begin(None, 0.49)
    judge.patience = 3
    P, none, along = np.random.default_rng(0).uniform(-5, 5, (50, 3)), np.zeros((0, 6)), np.eye(6)[:1]
    for share, weak in ((1.0, none), (0.60, none), (0.483, none), (0.38, none), (0.60, none), (0.60, along), (0.0, none)):
        judge._finish(np.eye(4), P, share, weak)
    assert judge.lost == [False, False, True, True, False, True, True]
    assert judge.slipped == [False, False, False, True, False, False, True]


def test_health_says_what_the_lists_say_and_counts_the_places_that_nothing_measured():
    """The same shares, limit 0.49, and three scans in a row that may stay out of the map. The fourth begins a new map, piece 1, and the last scan matches it."""
    P, none, along = np.random.default_rng(0).uniform(-5, 5, (50, 3)), np.zeros((0, 6)), np.eye(6)[:1]
    judge = lio._ScanToMap()
    judge._begin(None, 0.49)
    assert judge.health() == ("lost", 0, "no scan yet")
    said = []
    for share, weak in ((1.0, none), (0.60, none), (0.60, along), (0.0, none), (0.2, none), (0.2, none), (0.2, none), (0.2, none), (0.6, none)):
        judge._finish(np.eye(4), P, share, weak)
        said.append(judge.health())
    assert [h.state for h in said] == ["ok", "ok", "weak", "lost", "lost", "lost", "lost", "lost", "ok"] and [h.piece for h in said] == [0, 0, 0, 0, 0, 0, 0, 1, 1]
    assert (said[2].why, said[3].why, said[4].why, said[8].why) == ("the scan does not hold 1 of the 6 directions of the pose", "the scan could not be registered",
                                                                    "20% of the scan match the map, 49% are asked", "")


def test_the_prediction_covers_the_time_since_the_scan_before():
    """The sensor drives and turns by the same step D every 0.1 s. Then four intervals pass before the next scan, which is blocked, so its pose is the prediction.
    Known answer: with the times it is the pose before times D four times; without them, once. The sweep is corrected with the same motion."""
    D = pose.make_T(pose.rotvec_to_R([0, 0, 0.03]), [0.2, 0.05, 0.0])
    od, seen = lio.Odometry(voxel_src=0.5, voxel_merge=0.2, lmap=lio.LocalMap(0.2, 5)), np.eye(4)
    other = lio.Odometry(voxel_src=0.5, voxel_merge=0.2, lmap=lio.LocalMap(0.2, 5))
    for i in range(4):
        P = pose.transform(pose.inv_T(seen), room(20000, i))
        od.step(P, t=0.1 * i)
        other.step(P)
        seen = seen @ D
    before, plain = od.poses[-1].copy(), other.poses[-1].copy()
    assert np.abs(od.delta - D).max() < 0.01
    used = []
    keep, od.deskew = lio.deskew_cv, 1.0
    try:
        lio.deskew_cv = lambda P, s, motion, **kw: used.append(motion) or P
        T = od.step(_shell(0), np.zeros(4000), t=0.3 + 0.4)
    finally:
        lio.deskew_cv = keep
    assert np.allclose(T, before @ np.linalg.matrix_power(od.delta, 4), atol=1e-9) and np.allclose(used[0], np.linalg.matrix_power(od.delta, 4), atol=1e-9)
    assert np.array_equal(other.step(_shell(0)), plain @ other.delta)
    again = od.step(_shell(1), np.zeros(4000), t=0.8)                  # one interval after a scan that nothing matched: the motion still spans 0.1 s
    assert np.allclose(again, T @ od.delta, atol=1e-9)


def test_evenly_spaced_times_change_nothing_and_a_time_that_does_not_increase_is_refused():
    """Times in whole nanoseconds, so every ratio is exactly one: the same poses, to the last bit. A time that does not come after the one before, or that is not
    a number, raises and leaves the odometry as it was."""
    a, b = lio.Odometry(), lio.Odometry()
    for i in range(4):
        P = room(20000, i) - [0.2 * i, 0, 0]
        assert np.array_equal(a.step(P), b.step(P, t=10**18 + i * 10**8))
    for t in (10**18 + 3 * 10**8, 10**18, np.nan, np.inf):
        with pytest.raises(ValueError, match="time"):
            b.step(room(20000, 4), t=t)
    assert len(b.poses) == 4 and b.last_t == 10**18 + 3 * 10**8
    assert np.array_equal(a.step(room(20000, 4)), b.step(room(20000, 4), t=10**18 + 4 * 10**8))


def _tube(seed):
    """Two walls y = -2 and 2, a floor and a ceiling, all without an end, 2 cm of noise: nothing holds x."""
    r = np.random.default_rng(seed)
    P = r.uniform([-25, -2, -2], [25, 2, 2], (30000, 3))
    k = np.arange(len(P)) % 4
    P[k == 0, 1], P[k == 1, 1], P[k == 2, 2], P[k == 3, 2] = -2, 2, -2, 2
    return P + r.normal(0, 0.02, P.shape)


@pytest.mark.parametrize("speed", [0.0, 0.3])
def test_odometry_keeps_its_prediction_along_what_the_scan_does_not_hold(speed):
    """A tunnel without an end, the speed measured before (set by hand). Known answer: the sensor is at speed x i along x, and nothing but the prediction can say
    so. A full Gauss-Newton step follows the noise there, 0.17 m after five scans at rest."""
    od, plain = lio.Odometry(hold_weak=True), lio.Odometry()
    for o in (od, plain):
        o.step(_tube(0))
        o.delta = pose.make_T(np.eye(3), [speed, 0, 0])
    for i in range(1, 6):
        T = od.step(_tube(i))
        plain.step(_tube(i))
        assert len(od.weak[-1]) == 1 and od.lost[-1] and abs(T[0, 3] - speed * i) < 0.005 and np.abs(T[1:3, 3]).max() < 0.01, (i, T[:3, 3])
    assert len(plain.weak[-1]) == 1 and abs(plain.poses[-1][0, 3] - speed * 5) > 0.05       # off unless asked for: the direction is named, and the full step taken


def test_a_registration_along_the_seen_directions_stays_where_it_started_in_the_others():
    """From a guess 0.2 m off along the tunnel and 0.1 m across: across it comes back, along it stays. The Hessian says that nothing was measured along."""
    m = lio.LocalMap()
    m.add(_tube(0), np.zeros(3))
    src = _tube(1)[::21]                             # every fourth point lies on the same side: 21 and 4 have no common factor
    T0 = pose.make_T(np.eye(3), [0.2, 0.1, 0.0])
    _, full = lio.scan_to_map(src, m, T0)
    weak, keep = lio.weak_directions(full["H"], pose.transform(T0, src), T0[:3, 3], m, 1.0)
    T, info = lio.scan_to_map(src, m, T0, keep=keep)
    assert len(weak) == 1 and abs(T[0, 3] - 0.2) < 0.003 and np.abs(T[1:3, 3]).max() < 0.01
    w = np.linalg.eigvalsh(info["H"])
    assert w[0] < 1e-9 * w[-1] and w[1] > 1e-6 * w[-1]
    weak, keep = lio.weak_directions(full["H"], src + 500, T0[:3, 3], m, 1.0)        # no point near the map: nothing is held, and the pose is the guess
    assert len(weak) == 6 and np.array_equal(lio.scan_to_map(src, m, T0, keep=keep)[0], T0)


def test_a_wall_to_one_side_says_nothing_of_where_along_it_the_sensor_is():
    """A room, then a scan that shows only the wall 10 m to the left, from a guess that is turned by 1 deg and 0.1 m off towards the wall. Known answer: the wall gives
    the turn and the distance back, and the place along it and the height stay those of the guess. A turn about the wall's middle would move them by 0.17 m."""
    m = lio.LocalMap()
    m.add(room(40000, 0), np.zeros(3))
    W = room(40000, 1)
    src = W[(np.abs(W[:, 1] - 10) < 0.05) & (np.abs(W[:, 0]) < 9) & (W[:, 2] > -1.5)]
    T0 = pose.make_T(pose.rotvec_to_R([0, 0, np.radians(1)]), [0.0, 0.1, 0.0])
    _, full = lio.scan_to_map(src, m, T0)
    weak, keep = lio.weak_directions(full["H"], pose.transform(T0, src), T0[:3, 3], m, 1.0)
    T, _ = lio.scan_to_map(src, m, T0, keep=keep)
    assert len(weak) == 3 and abs(T[0, 3]) < 0.005 and abs(T[2, 3]) < 0.005 and abs(T[1, 3]) < 0.01
    assert np.degrees(np.linalg.norm(lie.log_so3(T[:3, :3]))) < 0.1


# ---------- the judgement of a scan, the start, the IMU ----------

def _elsewhere(seed):
    """Another room with the same floor: longer and wider by 1.6, seen from off its middle."""
    return room(20000, seed) * [1.6, 1.6, 1] + [1.5, 0.7, 0]


def _both():
    """An Odometry and a LIO at rest, each with its step."""
    od, f = lio.Odometry(), _filter([0, 0, 0])
    w, a = np.zeros((10, 3)), np.tile([0, 0, 9.81], (10, 1))
    return (od, od.step), (f, lambda P: f.step(P, w, a, 0.01))


def test_a_lost_scan_never_enters_the_map_that_judged_it():
    """A map of one scan, then a scan of which 3 % lie in that room and the rest in a room 45 m away. Known answer: the scan is lost and the map stays to the
    last bit. The next scan is all of the far room: nothing matches and it holds more than the map, so the map begins anew with it, a new piece, lost."""
    far = np.random.default_rng(1).uniform(-1, 1, (20000, 3))
    far[np.arange(20000), np.arange(20000) % 3] = np.sign(far[np.arange(20000), np.arange(20000) % 3])
    far = far * [9, 11, 6] + [45, 0, 0]
    for od, step in _both():
        step(room(3000, 0))
        before = od.lmap.P.copy()
        step(np.vstack([room(200, 1), far[:6000]]))
        assert od.share[-1] < 0.49 and od.lost[-1] and np.array_equal(od.lmap.P, before)
        step(far[6000:])
        assert od.health().state == "lost" and od.piece == 1 and np.linalg.norm(od.lmap.P, axis=1).min() > 30


def test_after_patience_a_new_map_begins_and_the_old_one_is_not_mixed_into_it():
    """Three scans of a room, then scans from another place. Three are refused and the map stays; the fourth begins a new map that holds its points and none
    of the old ones, and the state is lost until the fifth has matched it."""
    for od, step in _both():
        for i in range(3):
            step(room(20000, i))
        m, before = od.lmap, od.lmap.P.copy()
        for i in range(3):
            step(_elsewhere(10 + i))
            assert od.piece == 0 and np.array_equal(od.lmap.P, before) and od.health().state == "lost", i
        step(_elsewhere(13))
        assert od.piece == 1 and od.health().state == "lost" and od.health().piece == 1
        assert np.array_equal(m.P, before) and set(map(tuple, before)).isdisjoint(map(tuple, od.lmap.P))
        step(_elsewhere(14))
        assert od.health() == ("ok", 1, "") and set(map(tuple, before)).isdisjoint(map(tuple, od.lmap.P))


@pytest.mark.parametrize("imu", [False, True])
def test_shares_that_fall_a_little_at_every_scan_do_not_take_the_limit_with_them(imu):
    """The sensor at rest in a room, and of every scan 3 % more than of the last is clutter that never matches itself. Each scan is within a fifth of the
    one before. Known answer: none goes into the map with a share a fifth below min_share."""
    rng = np.random.default_rng(0)

    def scan(part):
        clutter = rng.uniform(-1, 1, (int(6000 * part), 3)) * [30, 30, 10]
        return np.vstack([room(6000 - len(clutter), int(rng.integers(1 << 30))), clutter])

    od = lio.LIO([0, 0, -9.81], np.diag([1e-6] * 3 + [1e-4] * 3 + [1e-12] * 6), np.diag([1e-8] * 6 + [1e-4] * 3 + [1e-8] * 6), voxel_src=0.5,
                 voxel_merge=0.25) if imu else lio.Odometry(voxel_src=0.5, voxel_merge=0.25)
    step = (lambda P: od.step(P, np.zeros((10, 3)), np.tile([0, 0, 9.81], (10, 1)), 0.01)) if imu else od.step
    step(scan(0))
    step(scan(0))
    entered = []
    for i in range(1, 31):
        before, piece = od.lmap.P.copy(), od.piece
        step(scan(min(0.03 * i, 1)))
        if od.piece == piece and not np.array_equal(before, od.lmap.P):
            entered.append(od.share[-1])
    assert len(entered) > 3 and min(entered) >= 0.8 * od.min_share, np.round(entered, 2)


def test_a_limit_that_no_scan_reaches_begins_the_map_anew_only_once():
    od = lio.Odometry(min_share=1.01)
    for i in range(12):
        od.step(room(20000, i))
    assert od.piece == 1 and not any(od.slipped[5:]) and all(od.lost)


def test_a_pose_far_from_the_prediction_is_in_doubt_whatever_its_share():
    """A room seen from one place, then from one 1.5 m or 6 deg away: the registration finds the true pose with a good share, and only the motion is unusual. Known answers: the
    pose; weak in health() where the motion changes by more than 1 m or 4 deg and not at 0.5 m or 2 deg; never at the first motion, which nothing predicted; and never lost."""
    for move, turn, doubt in ((1.5, 0, True), (0.5, 0, False), (0, 6, True), (0, 2, False)):
        R = lie.exp_so3(np.radians([0, 0, turn]))
        there = (room(20000, 3) - [move, 0, 0]) @ R
        od = lio.Odometry()
        for i in range(3):
            od.step(room(20000, i))
        T = od.step(there)
        assert np.linalg.norm(T[:3, 3] - [move, 0, 0]) < 0.03 and np.linalg.norm(T[:3, :3] - R) < 0.01, (move, turn)
        assert od.jumped == doubt and od.health().state == ("weak" if doubt else "ok") and not any(od.lost), (move, turn)
        od = lio.Odometry()
        od.step(room(20000, 0))
        od.step(there)
        assert not od.jumped and od.health().state == "ok", (move, turn)


def test_the_map_that_was_set_aside_is_taken_up_again():
    """The new map has been matched by nothing yet, and the robot is back in the first room: that scan finds the old map, with its piece, its points and the
    pose at the origin. Once the new map has been matched the old one is gone."""
    for od, step in _both():
        for i in range(3):
            step(room(20000, i))
        before = od.lmap.P.copy()
        for i in range(4):
            step(_elsewhere(10 + i))
        assert od.piece == 1
        T = step(room(20000, 5))
        assert od.piece == 0 and od.health().state == "ok" and np.abs(T[:3, 3]).max() < 0.02
        assert set(map(tuple, before)) <= set(map(tuple, od.lmap.P))
        for i in range(5):
            step(_elsewhere(20 + i))
        assert od.piece == 2                              # a number is not given twice
        step(room(20000, 6))                              # the floors are alike, so it may pass as weak, but the first room's map is gone
        assert od.piece == 2 and od.health().state != "ok" and set(map(tuple, before)).isdisjoint(map(tuple, od.lmap.P))


@pytest.mark.parametrize("n", [0, 3])
def test_a_first_scan_with_too_few_points_starts_nothing(n):
    """Known answer: no pose, no map, nothing in any list, lost with the reason; the next scan starts the map at the origin and the one after matches it."""
    for od, step in _both():
        assert step(room(n, 0)) is None
        assert od.health().state == "lost" and "too few points" in od.health().why and len(od.lmap.P) == 0
        assert od.poses == od.share == od.lost == od.slipped == od.weak == []
        for i in (1, 2):
            T = step(room(20000, i))
            assert od.health().state == "ok" and od.piece == 0 and np.abs(T[:3, 3]).max() < 0.02
        assert od.lost == [False, False] and len(od.poses) == 2


def test_lio_runs_on_its_imu_before_the_map_has_begun():
    """By hand: at 1 m/s along x, an empty first scan, then 0.1 s of IMU and the first scan that has points. The map starts where the IMU says, 0.1 m on."""
    f, w, a = _filter([1, 0, 0]), np.zeros((10, 3)), np.tile([0, 0, 9.81], (10, 1))
    assert f.step(np.zeros((0, 3))) is None
    T = f.step(room(20000, 0), w, a, 0.01)
    assert np.allclose(T[:3, 3], [0.1, 0, 0], atol=1e-9) and len(f.states) == 1 and f.iters == []


def test_a_scan_that_holds_less_than_a_plane_is_not_used():
    """A room, then three scans of a shell 0.7 m around the sensor. The first matches nothing; the wide search after it can lay the shell against a wall,
    metres away, where most of its points match and 4 or more directions are held by nothing. Known answer: none of them is used (share 0, the pose stays
    the prediction at the origin, the map stays to the last bit), and the next room scan is ok at the origin. A floor alone holds 3 directions and is used."""
    od = lio.Odometry(voxel_src=0.5, voxel_merge=0.5)
    for i in range(3):
        od.step(room(20000, i))
    before = od.lmap.P.copy()
    for i in range(3):
        T = od.step(_shell(i) * 1.4)
        assert od.share[-1] == 0 and len(od.weak[-1]) == 6 and od.health().state == "lost" and np.abs(T[:3, 3]).max() < 0.02, (i, T[:3, 3])
    assert np.array_equal(od.lmap.P, before)
    T = od.step(room(20000, 5))
    assert od.health().state == "ok" and np.abs(T[:3, 3]).max() < 0.02
    floor = room(20000, 6)
    floor = floor[floor[:, 2] < -1.9]
    od.step(floor)
    assert od.share[-1] > 0.8 and len(od.weak[-1]) == 3 and od.health().state == "weak"


def _snapshot(f):
    return [np.array(v) for v in (*f.x, f.P, f.lmap.P, f.poses, f.share, f.lost, f.slipped, f.weak, f.iters)] + [
        (len(f.states), f.good, f.best, f.reached, f.refused, f.start, f.piece, f.fresh, f._t, len(f.imu_faults), f._hid, f.Q_dt, f._rate is None)]


def _same(a, b):
    return all(np.array_equal(u, v) if isinstance(u, np.ndarray) else u == v for u, v in zip(a, b))


@pytest.mark.parametrize("where", ["imu_propagate", "p2pl_rows", "iekf_update", "weak_directions", "add"])
def test_lio_is_left_as_it_was_by_a_failure_in_the_middle_of_a_step(where, monkeypatch):
    f = _filter([0, 0, 0])
    f = lio.LIO(f.g, f.Q, f.P, imu_range=(10.0, 50.0))
    rng = np.random.default_rng(0)
    w, a = 1e-6 * rng.standard_normal((3, 10, 3)), [0, 0, 9.81] + 1e-6 * rng.standard_normal((3, 10, 3))
    f.step(room(20000, 0))
    f.step(room(20000, 1), w[0], a[0], 0.01)
    before, watch = _snapshot(f), (f._watch.blind(), len(f._watch.__dict__))

    def fail(*args, **kw):
        raise RuntimeError("injected")
    with monkeypatch.context() as m:
        m.setattr(*((lio.LocalMap, "add") if where == "add" else (lio, where)), fail)
        with pytest.raises(RuntimeError, match="injected"):
            f.step(room(20000, 2), w[1], a[1], 0.01)
    assert _same(before, _snapshot(f)) and watch == (f._watch.blind(), len(f._watch.__dict__))
    T = f.step(room(20000, 2), w[1], a[1], 0.01)                     # and it goes on as one that never failed
    g = lio.LIO(f.g, f.Q, np.diag([1e-8] * 6 + [1e-4] * 3 + [1e-8] * 6), imu_range=(10.0, 50.0))
    g.step(room(20000, 0))
    for i in (1, 2):
        U = g.step(room(20000, i), w[i - 1], a[i - 1], 0.01)
    assert np.array_equal(T, U) and np.array_equal(f.P, g.P)


@pytest.mark.parametrize("bad", ["scan", "gyro", "acc", "dt inf", "dt nan", "overflow", "shape"])
def test_lio_checks_its_input_before_anything_changes(bad):
    f, w, a = _filter([0, 0, 0]), np.zeros((2, 3)), np.tile([0, 0, 9.81], (2, 1))
    f.step(room(20000, 0))
    f.step(room(20000, 1), w, a, 0.05)
    before = _snapshot(f)
    P, gyro, acc, dt = room(20000, 2), w.copy(), a.copy(), [0.05, 0.05]
    if bad == "scan":
        P[5, 1] = np.nan
    elif bad in ("gyro", "acc"):
        (gyro if bad == "gyro" else acc)[1, 0] = np.inf
    elif bad.startswith("dt"):
        dt[1] = np.inf if bad == "dt inf" else np.nan
    elif bad == "overflow":
        acc[0, 0] = 1e308
    else:
        gyro = w[:, :2]
    with np.errstate(all="ignore"), pytest.raises(ValueError):
        f.step(P, gyro, acc, dt)
    assert _same(before, _snapshot(f))


def test_lio_without_an_imu_sample_says_so_and_does_not_move():
    f, w, a = _filter([1, 0, 0]), np.zeros((10, 3)), np.tile([0, 0, 9.81], (10, 1))
    f.step(room(20000, 0))
    f.step(room(20000, 1) - [0.1, 0, 0], w, a, 0.01)
    x, P, m = f.x, f.P.copy(), f.lmap.P.copy()
    f.step(room(20000, 2) - [0.2, 0, 0], np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))
    h = f.health()
    assert h.state == "lost" and "no IMU sample" in h.why and f.lost[-1] and f.share[-1] == 0
    assert all(np.array_equal(u, v) for u, v in zip(f.x, x)) and np.array_equal(f.P, P) and np.array_equal(f.lmap.P, m) and len(f.poses) == 3


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.1])
def test_lio_noise_over_a_second_does_not_depend_on_the_rate(dt):
    """Nothing matches, so P is the IMU's alone. By hand, with densities s: after T s the biases have the variance s_w^2 T, and without gyro noise the
    velocity has s_a^2 T (and what the walk of the accelerometer bias adds, here none). Q is made for samples of 0.005 s."""
    g, d0 = [0, 0, -9.81], 0.005
    walk, white = np.zeros((12, 12)), np.zeros((12, 12))
    walk[6:9, 6:9], walk[9:, 9:], white[3:6, 3:6] = np.eye(3) * 0.03**2 * d0, np.eye(3) * 0.02**2 * d0, np.eye(3) * 0.1**2 / d0
    n = round(1 / dt)
    for Q, at, want in ((walk, [9, 12], [0.03**2, 0.02**2]), (white, [6, 8], [0.1**2, 0.1**2])):
        f = lio.LIO(g, Q, np.zeros((15, 15)) + 1e-12 * np.eye(15), Q_dt=d0)
        f.step(room(20000, 0))
        f.step(_shell(0), np.zeros((n, 3)), np.tile([0, 0, 9.81], (n, 1)), dt)
        assert np.allclose(f.P[at, at], want, rtol=1e-4)


def test_lio_keeps_the_interval_of_its_first_samples():
    """Without Q_dt, Q is for the median dt of the first batch and stays so: 1 s of the walk after that grows as much at 10 Hz as at 100 Hz."""
    Q, grown = np.zeros((12, 12)), []
    Q[6:9, 6:9] = np.eye(3) * 1e-4
    f = lio.LIO([0, 0, -9.81], Q, 1e-12 * np.eye(15))
    f.step(room(20000, 0))
    for n, dt in ((100, 0.01), (10, 0.1)):
        s = f.P[9, 9]
        f.step(_shell(0), np.zeros((n, 3)), np.tile([0, 0, 9.81], (n, 1)), dt)
        grown.append(f.P[9, 9] - s)
    assert f.Q_dt == 0.01 and np.allclose(grown, 1e-4 * 100, rtol=1e-9)
    with pytest.raises(ValueError, match="Q_dt"):
        lio.LIO([0, 0, -9.81], Q, np.eye(15), Q_dt=0.0)
