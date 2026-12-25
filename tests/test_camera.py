"""Chapter 07 checks. Independent answers: OpenCV (projectPoints, fisheye, undistortPointsIter, initUndistortRectifyMap),
a hand calculation for KITTI's depth, and the known truth for Zhang's closed form."""
import cv2
import numpy as np
import pytest
from slamfoundry import camera as cam, pose

rng = np.random.default_rng(7)
K = np.array([[458.654, 0, 367.215], [0, 457.296, 248.375], [0, 0, 1.0]])   # EuRoC cam0 sensor.yaml
D = np.array([-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05])
KF = np.array([[190.978477, 0, 254.931706], [0, 190.973307, 256.897442], [0, 0, 1.0]])  # TUM-VI, ORB-SLAM3 TUM-VI.yaml
DF = np.array([0.003482389402, 0.000715034845, -0.002053236141, 0.000202936736])


def _points(n, half_fov=0.9):
    xy = rng.uniform(-half_fov, half_fov, (n, 2))
    z = rng.uniform(0.5, 20, n)
    return np.c_[xy * z[:, None], z]


def test_radtan_projection_and_jacobian_match_opencv():
    X = _points(500)
    uv_cv, J_cv = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, D)
    assert np.abs(cam.project(X, K, D) - uv_cv[:, 0]).max() < 1e-9
    J = cam.project_jacobian(X, K, D)
    Jt = J_cv[:, 3:6].reshape(-1, 2, 3)                # columns 3..5: d pixel / d translation = d pixel / d point
    assert np.abs(J - Jt).max() < 1e-7 * np.abs(Jt).max()


def test_equidistant_projection_and_jacobian_match_opencv_fisheye():
    th = rng.uniform(0, np.radians(85), 500)
    az = rng.uniform(-np.pi, np.pi, 500)
    X = np.c_[np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)] * rng.uniform(0.5, 10, (500, 1))
    uv_cv, J_cv = cv2.fisheye.projectPoints(X[:, None], np.zeros(3), np.zeros(3), KF, DF)
    assert np.abs(cam.project(X, KF, DF, "equidistant") - uv_cv[:, 0]).max() < 1e-9
    Jt = J_cv[:, 11:14].reshape(-1, 2, 3)              # fisheye layout: f(2) c(2) k(4) om(3) T(3) alpha(1)
    assert np.abs(cam.project_jacobian(X, KF, DF, "equidistant") - Jt).max() < 1e-6 * np.abs(Jt).max()


def test_undistort_matches_opencv_iterative_and_round_trips():
    uv = np.c_[rng.uniform(0, 752, 2000), rng.uniform(0, 480, 2000)]
    xn, res = cam.undistort(cam.pixel_to_normalised(uv, K), D)
    assert res < 1e-14
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-14)
    ref = cv2.undistortPointsIter(uv[:, None], K, D, None, None, crit)[:, 0]
    assert np.abs(xn - ref).max() * K[0, 0] < 1e-4         # in pixels


def test_fisheye_undistort_matches_opencv():
    # The first version of this test failed: the TUM-VI lens sees rays up to about 114 deg off axis, and pixels
    # beyond 90 deg have no normalised coordinates. A bisection on theta found every failing pixel at >= 90.0015 deg
    # and every other pixel within 1e-7 px of OpenCV. Those pixels now return NaN, and unproject() covers them.
    uv = np.c_[rng.uniform(0, 512, 2000), rng.uniform(0, 512, 2000)]
    xn, res = cam.undistort(cam.pixel_to_normalised(uv, KF), DF, "equidistant")
    ok = ~np.isnan(xn[:, 0])
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-14)
    ref = cv2.fisheye.undistortPoints(uv[:, None], KF, DF, criteria=crit)[:, 0]
    assert res < 1e-12 and np.abs(xn[ok] - ref[ok]).max() * KF[0, 0] < 1e-4
    assert 0 < (~ok).sum() < len(uv) // 4                  # some corner pixels look beyond 90 deg
    ray = cam.unproject(uv, KF, DF, "equidistant")          # every pixel, including those
    assert np.abs(cam.project(ray, KF, DF, "equidistant") - uv).max() < 1e-8


def test_radtan_unproject_round_trip():
    uv = np.c_[rng.uniform(0, 752, 2000), rng.uniform(0, 480, 2000)]
    assert np.abs(cam.project(cam.unproject(uv, K, D), K, D) - uv).max() < 1e-8


def test_undistort_map_matches_opencv():
    mx, my = cam.undistort_map(K, D, (752, 480))
    cx, cy = cv2.initUndistortRectifyMap(K, D, None, K, (752, 480), cv2.CV_32FC1)
    assert max(np.abs(mx - cx).max(), np.abs(my - cy).max()) < 1e-3


# ---- rectification
def _pair(seed):
    """A side-by-side rig: camera 1 about 0.1 to 0.5 m to the right (left for odd seeds), up to 0.1 rad off, X1 = R X0 + t."""
    r = np.random.default_rng(seed)
    R01, C1 = pose.rotvec_to_R(r.uniform(-0.1, 0.1, 3)), r.uniform(-0.05, 0.05, 3)
    C1[0] = r.uniform(0.1, 0.5) * (-1) ** seed
    return R01.T, -R01.T @ C1, C1


def test_rectifying_rotations_match_opencv():
    for seed in range(20):
        R10, t10, C1 = _pair(seed)
        R0, R1, b = cam.rectifying_rotations(R10, t10)
        c0, c1, P0, P1, *_ = cv2.stereoRectify(K, D, K, D, (752, 480), R10, t10, alpha=0)
        assert max(np.abs(R0 - c0).max(), np.abs(R1 - c1).max()) < 1e-12
        assert abs(b + P1[0, 3] / P1[0, 0]) < 1e-12 and abs(abs(b) - np.linalg.norm(C1)) < 1e-12


def test_rectified_pair_shares_rows_and_depth():
    X0 = np.c_[rng.uniform(-2, 2, 500), rng.uniform(-1, 1, 500), rng.uniform(2, 10, 500)]
    for seed in range(20):
        R10, t10, _ = _pair(seed)
        R0, R1, b = cam.rectifying_rotations(R10, t10)
        assert np.abs((X0 @ R10.T + t10) @ R1.T + [b, 0, 0] - X0 @ R0.T).max() < 1e-12


def test_rectification_by_hand():
    """Chapter 07's plane example: camera 1 at (0.50, 0, 0.05) m, turned in by 6 deg."""
    R01, C1 = pose.rotvec_to_R(np.radians([0, -6.0, 0])), np.array([0.5, 0, 0.05])
    R0, R1, b = cam.rectifying_rotations(R01.T, -R01.T @ C1)
    assert np.allclose(R0, [[0.995037, 0, 0.099504], [0, 1, 0], [-0.099504, 0, 0.995037]], atol=1e-6)
    assert np.allclose(R1, pose.rotvec_to_R(np.radians([0, np.degrees(np.arctan(0.1)) - 6.0, 0])), atol=1e-12)
    assert abs(b - np.hypot(0.5, 0.05)) < 1e-15


def test_rectify_map_matches_opencv():
    R10, t10, _ = _pair(4)
    R0, _, P0, *_ = cv2.stereoRectify(K, D, K, D, (752, 480), R10, t10, alpha=0)
    mx, my = cam.rectify_map(K, D, R0, P0[:, :3], (752, 480))
    cx, cy = cv2.initUndistortRectifyMap(K, D, R0, P0[:, :3], (752, 480), cv2.CV_32FC1)
    assert max(np.abs(mx - cx).max(), np.abs(my - cy).max()) <= np.spacing(np.float32(752))


def test_rectifying_rotations_refuses_a_vertical_pair():
    with pytest.raises(ValueError):
        cam.rectifying_rotations(np.eye(3), np.array([0.01, -0.1, 0]))


def test_kitti_depth_by_hand():
    f, b = cam.stereo_from_P(np.array([[718.856, 0, 607.1928, 0.0]]), np.array([[718.856, 0, 607.1928, -386.1448]]))
    assert abs(b - 386.1448 / 718.856) < 1e-12
    assert abs(cam.depth_from_disparity(38.61448, f, b) - 10.0) < 1e-9      # f b / d = 386.1448 / 38.61448
    assert abs(cam.depth_sigma(10.0, f, b, 0.25) - 100 * 0.25 / 386.1448) < 1e-12
    assert np.isnan(cam.depth_from_disparity(0.0, f, b))


def test_zhang_closed_form_recovers_truth_without_noise():
    K0 = np.array([[1250, 1.09083, 255], [0, 900, 255], [0, 0, 1.0]])   # Zhang 1998, Sect. 5.1
    gx, gy = np.meshgrid(np.linspace(0, 18, 10), np.linspace(0, 25, 14))
    P = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    Hs = []
    for r, t in [([20, 0, 0], [-9, -12.5, 500]), ([0, 20, 0], [-9, -12.5, 510]),
                 (np.array([-30, -30, -15]) / np.sqrt(5), [-10.5, -12.5, 525])]:
        uv = cam.project(P @ pose.rotvec_to_R(np.radians(r)).T + t, K0)
        Hs.append(cam.homography(P[:, :2], uv))
    assert np.abs(cam.zhang_closed_form(Hs) - K0).max() < 1e-6


def test_covariance_keeps_a_near_null_direction():
    # two columns of very different scale, nearly parallel after scaling: variance must be large, not dropped
    rng2 = np.random.default_rng(3)
    a = rng2.normal(size=200)
    J = np.c_[1e6 * a, 1e-3 * (a + 1e-9 * rng2.normal(size=200)), rng2.normal(size=200)]
    cov = cam.covariance(J)
    naive = np.linalg.pinv(J.T @ J, rcond=1e-15)
    assert cov[1, 1] > 1e6 * naive[1, 1]          # the unscaled pseudo-inverse hides it


def test_unproject_gives_nan_where_no_ray_lands():
    """k1 = -0.3 alone: r (1 - 0.3 r^2) has its largest value 0.7027 at r = 1.0541 (by hand: r^2 = 1 / 0.9), so a pixel at
    0.70 has a ray and one at 0.71 or 1.2 has none."""
    K = np.array([[330.0, 0, 376], [0, 330, 240], [0, 0, 1]])
    uv = K[:2, 2] + 330 * np.array([[0.70, 0], [0.71, 0], [0, 1.2], [0, 0], [-0.5, 0.1]])
    v = cam.unproject(uv, K, (-0.3, 0, 0, 0))
    assert np.isnan(v[1:3]).all() and np.isfinite(v[[0, 3, 4]]).all() and np.array_equal(v[3], [0, 0, 1])
    assert np.abs(cam.project(v[[0, 3, 4]], K, (-0.3, 0, 0, 0)) - uv[[0, 3, 4]]).max() < 1e-8
    # the fisheye theta (1 - 0.1 theta^2) has its largest value 1.2172 at theta = 1.8257 (by hand: theta^2 = 1 / 0.3)
    v = cam.unproject(K[:2, 2] + 330 * np.array([[1.20, 0], [1.23, 0], [0, 2.5]]), K, (-0.1, 0, 0, 0), "equidistant")
    assert np.isfinite(v[0]).all() and np.arccos(v[0, 2]) < 1.8257 and np.isnan(v[1:]).all()


def test_unproject_refuses_the_branch_beyond_the_fold():
    """With two terms the image radius can fall and rise again, and a pixel beyond the first maximum then has a solution on the outer
    branch, which no lens shows. By hand: r (1 - 0.4 r^2 + 0.06 r^4) peaks at 0.6643 (r^2 = (1.2 - sqrt 0.24) / 0.6), and
    theta (1 - 0.2 theta^2 + 0.015 theta^4) at 0.9396 (theta^2 = (0.6 - sqrt 0.06) / 0.15). On the third lens Newton's method ends
    0.07 away from the pixel, on the right side of the fold."""
    K = np.array([[330.0, 0, 376], [0, 330, 240], [0, 0, 1]])
    at = lambda *r: K[:2, 2] + 330 * np.array([[x, 0] for x in r])
    v = cam.unproject(at(0.66, 0.70, 1.0), K, (-0.4, 0.06, 0, 0))
    assert np.isfinite(v[0]).all() and np.isnan(v[1:]).all()
    v = cam.unproject(at(0.93, 1.0, 1.3), K, (-0.2, 0.015, 0, 0), "equidistant")
    assert np.isfinite(v[0]).all() and np.isnan(v[1:]).all()
    assert np.isnan(cam.unproject(at(0.656), K, (-0.42, 0.021, 0, 0, -0.036))).all()
