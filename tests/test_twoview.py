"""slamfoundry.twoview against independent answers: the pose that generated the data, OpenCV, Fischler and Bolles'
printed numbers, and the exact value of ORB-SLAM's score for an exact homography."""
import numpy as np
import cv2
from slamfoundry import twoview as tv, lie, pose

K = np.array([[718.856, 0, 607.193], [0, 718.856, 185.216], [0, 0, 1.0]])     # KITTI 00 P0


def scene(n=60, planar=False, seed=0):
    rng = np.random.default_rng(seed)
    T12 = pose.make_T(lie.exp_so3(np.array([0.02, -0.05, 0.01])), np.array([0.3, -0.1, -1.0]))
    X1 = np.c_[rng.uniform(-6, 6, n), rng.uniform(-2, 2, n), rng.uniform(6, 30, n)]
    if planar:
        X1[:, 1] = 1.6                                                      # the road, 1.6 m below the camera
    X2 = (X1 - T12[:3, 3]) @ T12[:3, :3]
    return T12, X1, X1[:, :2] / X1[:, 2:], X2[:, :2] / X2[:, 2:]


def ang(a, b):
    """Angle between two vectors in degrees, as atan2(|a x b|, a.b).

    Not arccos of the normalised dot product: near 0 that reads arccos(1 - eps) = 1.2e-6 deg for any angle below it
    (the instrument floor that failed test_relative_pose_picks_the_true_solution under the system Python). atan2 keeps
    full relative precision at every angle, because |a x b| = |a||b| sin(angle) is computed without cancellation."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))


def test_ang_instrument_resolves_small_angles():
    """The instrument itself, on known angles: rotating a vector by a known angle about a perpendicular axis must read
    that angle back to 1e-9 relative, from 1e-12 rad to near pi. So a translation error of 1e-9 rad (5.7e-8 deg, under
    the 1e-7 deg bound) passes and one of 1e-8 rad (5.7e-7 deg) fails, which arccos could not tell apart from 0."""
    a = np.array([0.3, -0.1, -1.0])
    axis = np.cross(a, [1.0, 0, 0])
    axis /= np.linalg.norm(axis)
    for th in (1e-12, 1e-9, 1e-8, 1e-6, 1e-3, 1.0, 3.0, np.pi - 1e-6):
        b = lie.exp_so3(th * axis) @ a
        assert abs(np.radians(ang(a, b)) - th) <= 1e-9 * th + 1e-15
    b = lie.exp_so3(1e-8 * axis) @ a
    assert ang(a, b) > 1e-7                                     # a real 1e-8 rad error fails the check below


def test_eight_point_exact():
    T12, _, x1, x2 = scene()
    E = tv.eight_point(x1, x2, essential=True)
    E0 = pose.hat(T12[:3, 3]) @ T12[:3, :3]
    E0 /= np.linalg.norm(E0)
    assert min(np.abs(E - E0).max(), np.abs(E + E0).max()) < 1e-10
    assert np.abs(np.r_[[(np.c_[x1, np.ones(len(x1))][i] @ E @ np.r_[x2[i], 1]) for i in range(len(x1))]]).max() < 1e-12


def test_relative_pose_picks_the_true_solution():
    T12, _, x1, x2 = scene()
    T, front, counts = tv.relative_pose(tv.eight_point(x1, x2, essential=True), x1, x2)
    assert sorted(counts)[-1] == len(x1) and sorted(counts)[-2] < len(x1)
    assert pose.rotation_angle(T[:3, :3].T @ T12[:3, :3]) < 1e-9
    assert ang(T[:3, 3], T12[:3, 3]) < 1e-7


def test_decomposition_four_distinct_and_all_factor_E():
    T12, _, x1, x2 = scene()
    E = tv.eight_point(x1, x2, essential=True)
    sols = tv.decompose_essential(E)
    for R, t in sols:
        assert abs(np.linalg.det(R) - 1) < 1e-12
        M = pose.hat(t) @ R
        assert min(np.abs(M / np.linalg.norm(M) - E).max(), np.abs(M / np.linalg.norm(M) + E).max()) < 1e-10


def test_triangulation_exact_and_equal_to_opencv():
    T12, X1, x1, x2 = scene()
    for f in (tv.triangulate_linear, tv.triangulate_midpoint):
        assert np.abs(f(T12, x1, x2) - X1).max() < 1e-9
    rng = np.random.default_rng(3)
    y1, y2 = x1 + rng.normal(0, 1e-3, x1.shape), x2 + rng.normal(0, 1e-3, x2.shape)
    R, t = T12[:3, :3], T12[:3, 3]
    Xh = cv2.triangulatePoints(np.eye(3, 4), np.c_[R.T, -R.T @ t], y1.T, y2.T)
    assert np.abs(tv.triangulate_linear(T12, y1, y2) - (Xh[:3] / Xh[3]).T).max() < 1e-8


def test_hartley_T():
    x = np.random.default_rng(1).uniform(0, 1241, (100, 2))
    y = (np.c_[x, np.ones(100)] @ tv.hartley_T(x).T)[:, :2]
    assert np.abs(y.mean(0)).max() < 1e-12 and abs(np.linalg.norm(y, axis=1).mean() - np.sqrt(2)) < 1e-12


def test_ransac_iterations_fischler_bolles():
    # Fischler and Bolles 1981, pdf p. 4: w = 0.5, n = 4, z = 0.9 -> k = log(0.1) / log(15/16) = 35.7; E(k) = 1/b = 16
    assert abs(tv.ransac_iterations(0.5, 4, 0.9) - 35.7) < 0.05
    assert tv.ransac_iterations(1.0, 8) == 1.0


def test_ransac_finds_inliers():
    T12, _, x1, x2 = scene(200)
    rng = np.random.default_rng(5)
    x2 = x2.copy()
    bad = rng.choice(200, 60, replace=False)
    x2[bad] += rng.uniform(-0.05, 0.05, (60, 2))
    E, inl, k = tv.ransac_essential(x1, x2, K, 1.0, rng=rng)
    # the answer: matches within 1 px of the true epipolar lines. A displaced match that stays within 1 px of its
    # line is an inlier by definition and pulls the fit by a fraction of a pixel, so exactness is checked on the
    # exact matches alone
    from slamfoundry.features import epipolar_distance
    Kx = lambda x: x @ K[:2, :2].T + K[:2, 2]
    truth = epipolar_distance(np.linalg.inv(K).T @ pose.hat(T12[:3, 3]) @ T12[:3, :3] @ np.linalg.inv(K), Kx(x1), Kx(x2)) <= 1.0
    assert (inl != truth).sum() <= 2
    exact = ~np.isin(np.arange(200), bad)
    T, _, _ = tv.relative_pose(tv.eight_point(x1[exact], x2[exact], essential=True), x1[exact], x2[exact])
    assert ang(T[:3, 3], T12[:3, 3]) < 1e-6


def test_planar_design_matrix_has_rank_six():
    _, _, x1, x2 = scene(80, planar=True)
    s = np.linalg.svd(tv.design_matrix(x1, x2), compute_uv=False)
    assert s[5] / s[0] > 1e-6 and s[6] / s[0] < 1e-12


# ---- homographies
def plane_scene(seed, n=80, sigma=0.0):
    """Points on a random visible plane n^T X2 = d in camera 2, and their pixels in both images."""
    r = np.random.default_rng(seed)
    nrm = np.array([*r.uniform(-0.6, 0.6, 2), 1.0]); nrm /= np.linalg.norm(nrm)
    d, R, t = r.uniform(3, 8), lie.exp_so3(r.uniform(-0.15, 0.15, 3)), r.uniform(-0.8, 0.8, 3)
    u2 = r.uniform([150, 50], [1100, 330], (n, 2))
    ray = np.c_[(u2 - K[:2, 2]) / K[0, 0], np.ones(n)]
    X2 = ray * (d / (ray @ nrm))[:, None]
    X1 = X2 @ R.T + t
    assert X2[:, 2].min() > 0 and X1[:, 2].min() > 0
    u1 = X1[:, :2] / X1[:, 2:] * K[0, 0] + K[:2, 2]
    return R, t / d, nrm, u1 + sigma * r.standard_normal((n, 2)), u2 + sigma * r.standard_normal((n, 2))


def test_homography_by_hand():
    """Chapter 09's example: a wall 2 m away, camera 2 half a metre to the right: H = [[1, 0, 1/4], [0, 1, 0], [0, 0, 1]]."""
    from slamfoundry.camera import homography
    x2 = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    H = homography(x2, x2 + [0.25, 0])
    assert np.abs(H - [[1, 0, 0.25], [0, 1, 0], [0, 0, 1]]).max() < 1e-12
    sols = tv.decompose_homography(H)
    nz = np.array([s[2] for s in sols])
    assert len(sols) == 4 and np.abs(np.abs(nz) - [0, 0, 1]).max(1).min() < 1e-12
    other = [s for s in sols if abs(s[2][0]) > 0.5][0]                    # normal (8, 0, 1) / sqrt(65), a turn of 2 atan(1/8)
    assert np.abs(other[2] * np.sign(other[2][0]) - np.array([8, 0, 1]) / np.sqrt(65)).max() < 1e-12
    assert abs(pose.rotation_angle(other[0]) - 2 * np.arctan(1 / 8)) < 1e-12
    both = np.array([[-0.4, 0], [-0.3, 0.2], [0.0, 0.1]])                  # points left of x = -1/8 rule it out
    left = tv.decompose_homography(H, both)
    assert len(left) == 1 and np.abs(left[0][1] - [0.25, 0, 0]).max() < 1e-12


def test_homography_decomposition_recovers_the_pose_and_matches_opencv():
    for seed in range(20):
        R, td, n, u1, u2 = plane_scene(seed)
        H, inl, _ = tv.ransac_homography(u1, u2)
        Ht = K @ (R + np.outer(td, n)) @ np.linalg.inv(K)
        assert inl.all() and np.abs(H - Ht / Ht[2, 2]).max() / np.abs(Ht).max() < 1e-9
        Hn = np.linalg.inv(K) @ H @ K
        sols = tv.decompose_homography(Hn, (u2 - K[:2, 2]) / K[0, 0])
        assert 1 <= len(sols) <= 2
        assert min(np.abs(np.r_[(Rs - R).ravel(), ts - td, ns - n]).max() for Rs, ts, ns in sols) < 1e-7
        _, Rc, tc, nc = cv2.decomposeHomographyMat(H, K)
        for Rs, ts, ns in tv.decompose_homography(Hn):
            assert min(np.abs(np.r_[(Rs - a).ravel(), ts - b.ravel(), ns - c.ravel()]).max() for a, b, c in zip(Rc, tc, nc)) < 1e-6


def test_ransac_homography_with_outliers_and_noise():
    R, td, n, u1, u2 = plane_scene(3, 200, sigma=0.5)
    bad = np.random.default_rng(1).choice(200, 80, replace=False)
    u1[bad] += np.random.default_rng(2).uniform(30, 200, (80, 2))
    H, inl, _ = tv.ransac_homography(u1, u2)
    assert not inl[bad].any() and inl.sum() >= 105              # both transfer errors pass at chi2_2: at least 0.9 of 120
    Hc, _ = cv2.findHomography(u2, u1, cv2.RANSAC, np.sqrt(5.991))
    Ht = K @ (R + np.outer(td, n)) @ np.linalg.inv(K)
    grid = np.array([[200, 80], [1000, 80], [1000, 300], [200, 300.0], [600, 190]])
    e = lambda A: np.sqrt(np.mean(((tv.transfer_map(A, grid) - tv.transfer_map(Ht, grid)) ** 2).sum(1)))
    assert e(H) < 0.5 and e(Hc) < 0.5


def test_pure_rotation_homography_and_score():
    rng = np.random.default_rng(5)
    R = lie.exp_so3(np.array([0.01, 0.05, -0.02]))
    H12 = K @ R @ np.linalg.inv(K)
    u2 = rng.uniform([0, 0], [1241, 376], (3000, 2))
    u1 = tv.transfer_map(H12, u2) + rng.normal(0, 0.5, (3000, 2))
    u2 = u2 + rng.normal(0, 0.5, u2.shape)
    H, inl, _ = tv.ransac_homography(u1, u2)
    F = np.linalg.inv(K).T @ pose.hat([1.0, 0, 0]) @ R @ np.linalg.inv(K)
    rh = tv.orb_scores(np.linalg.inv(H), F, u1, u2)[2]
    assert abs(rh - tv.rh_pure_rotation(0.5)) < 0.005
    assert len(tv.decompose_homography(R)) == 1


def test_orb_score_exact_homography_is_one_half():
    rng = np.random.default_rng(2)
    R = lie.exp_so3(np.array([0.01, 0.05, -0.02]))
    H = K @ R @ np.linalg.inv(K)
    u1 = rng.uniform([0, 0], [1241, 376], (100, 2))
    p = np.c_[u1, np.ones(100)] @ H.T
    u2 = p[:, :2] / p[:, 2:]
    F = np.linalg.inv(K).T @ pose.hat([1.0, 0, 0]) @ R.T @ np.linalg.inv(K)      # any t: u1^T F u2 = 0 holds
    sH, sF, rh = tv.orb_scores(H, F, u1, u2)
    assert abs(rh - 0.5) < 1e-9 and abs(sH - 2 * 100 * 5.991) < 1e-6
    assert abs(tv.rh_pure_rotation(1e-6) - 0.5) < 1e-6


def test_pnp_gauss_newton_converges_and_matches_opencv():
    rng = np.random.default_rng(4)
    X = np.c_[rng.uniform(-5, 5, 50), rng.uniform(-2, 2, 50), rng.uniform(5, 25, 50)]
    T = pose.make_T(lie.exp_so3(np.array([0.03, 0.1, -0.02])), np.array([0.2, 0.1, -0.8]))
    from slamfoundry.camera import project
    u = project(X @ T[:3, :3].T + T[:3, 3], K)
    T0 = T @ lie.exp_se3(np.array([0.05, -0.03, 0.1, 0.01, -0.02, 0.015]))
    Tg, hist = tv.pnp_gauss_newton(T0, X, u, K)
    assert np.abs(Tg - T).max() < 1e-9
    un = u + rng.normal(0, 0.5, u.shape)
    Tg, _ = tv.pnp_gauss_newton(T0, X, un, K)
    ok, rv, tvec = cv2.solvePnP(X, un, K, None, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].copy(), True, cv2.SOLVEPNP_ITERATIVE)
    assert np.abs(cv2.Rodrigues(rv)[0] - Tg[:3, :3]).max() < 1e-6 and np.abs(tvec.ravel() - Tg[:3, 3]).max() < 1e-6


def test_ransac_iterations_tiny_inlier_ratio():
    # found by the first smoke run: w = 1/132, s = 8 gives w^s = 1e-17, and log(1 - w^s) rounded to 0 (k = -inf)
    k = tv.ransac_iterations(1 / 132, 8, 0.999)
    assert np.isfinite(k) and k > 1e16


def test_ransac_never_returns_fewer_inliers_than_its_best_sample():
    # found by the full run on KITTI stereo pairs: the refit kept 7 of 316 inliers (chapter 09 ledger)
    T12 = pose.make_T(np.eye(3), np.array([0.54, 0, 0]))
    rng = np.random.default_rng(9)
    X = np.c_[rng.uniform(-8, 8, 300), rng.uniform(-2, 2, 300), rng.uniform(4, 40, 300)]
    x1 = X[:, :2] / X[:, 2:] + rng.normal(0, 0.4 / 718.856, (300, 2))
    X2 = X - T12[:3, 3]
    x2 = X2[:, :2] / X2[:, 2:] + rng.normal(0, 0.4 / 718.856, (300, 2))
    x2[:, 1] *= 1.004                                                    # a refit-hostile small vertical scale
    E, inl, k = tv.ransac_essential(x1, x2, K, 1.0, rng=rng)
    from slamfoundry.features import epipolar_distance
    Kx = lambda x: x @ K[:2, :2].T + K[:2, 2]
    assert inl.sum() == (epipolar_distance(np.linalg.inv(K).T @ E @ np.linalg.inv(K), Kx(x1), Kx(x2)) <= 1.0).sum()
    assert inl.sum() >= 8
