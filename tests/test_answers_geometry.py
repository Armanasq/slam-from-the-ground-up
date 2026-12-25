"""Checks of the geometry and least-squares modules whose answers come from hand calculation, SciPy, OpenCV, or a scene with
known truth. Each one covers a mistake that the other tests let through."""
import cv2
import numpy as np
import pytest
from scipy.linalg import expm

from slamfoundry import ba, camera, factors, graph, opt, robust, vo
from slamfoundry.core.frames import StaleDataError, TransformBuffer


def motion(xi):
    """exp of the 4x4 twist matrix of (rho, theta), by SciPy."""
    x, y, z = xi[3:]
    return expm(np.array([[0, -z, y, xi[0]], [z, 0, -x, xi[1]], [-y, x, 0, xi[2]], [0, 0, 0, 0.0]]))


# ---------------- covariances and the Jacobian check ----------------

@pytest.mark.parametrize("kernel, weight", [
    (opt.huber(1.345), lambda u: np.minimum(1.0, 1.345 / u)),
    (opt.cauchy(2.0), lambda u: 1 / (1 + u**2 / 4)),
    (opt.geman_mcclure(2.0), lambda u: 1 / (1 + u**2 / 4) ** 2)])
def test_robust_hessian_is_the_sum_of_the_weights(kernel, weight):
    """For the mean of scalar readings, r_i = x - z_i and J_i = 1, so J^T W J = sum of w(|r_i|), each weight once."""
    z = np.array([0.1, -0.7, 1.9, 4.0, -11.0])
    p = opt.VectorProblem(lambda x: x[0] - z, lambda x: np.ones((5, 1)))
    assert abs(opt.hessian(p, np.array([0.2]), kernel)[0, 0] - weight(np.abs(0.2 - z)).sum()) < 1e-12


def test_the_jacobian_check_sees_an_error_in_a_small_column():
    """r = A x with a second column 100 times smaller than the first, as a bias or a focal length is next to a rotation. Its
    Jacobian is given 1 % too large. The error relative to that column is 0.01 / 1.01; relative to the largest column it
    would be 1e-4 and pass for a good Jacobian."""
    A = np.array([[1.0, 0.01], [0.5, -0.01]])

    class Linear(factors.Factor):
        def error(self, x, jac=True):
            return x @ A.T, [(A * [1.0, 1.01])[None]] if jac else None

    f = Linear([("x", [0])], factors.Noise.sigmas(np.ones(2)))
    assert abs(factors.check_factor(f, {"x": np.array([[0.3, -0.2]])}, {"x": 2}) - 0.01 / 1.01) < 1e-6


def test_calibration_noise_estimate_has_no_bias():
    """3 views of 12 corners give 72 residuals for 4 + 3 * 6 = 22 parameters. The least-squares estimate of the pixel
    variance has mean 1 (in units of the truth) and relative standard deviation sqrt(2 / 50) = 0.2 per run, 0.045 for the
    mean of 20 runs; the bound is 4 of those. Dividing by 72 instead of 50 gives 0.69."""
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    g = np.stack(np.meshgrid(np.arange(4), np.arange(3)), -1).reshape(-1, 2) * 0.05
    P = np.c_[g - g.mean(0), np.zeros(12)]
    exact = []
    for q in range(3):
        X = P @ motion([0, 0, 0, 0.5 * np.cos(2 * q), 0.5 * np.sin(2 * q), 0.1 * q])[:3, :3].T + [0, 0, 0.8]
        exact.append(600 * X[:, :2] / X[:, 2:] + [320, 240])
    rng = np.random.default_rng(0)
    s2 = [camera.calibrate(P, np.array(exact) + rng.normal(0, 0.3, (3, 12, 2)), n_dist=0)["sigma2"] / 0.09 for _ in range(20)]
    assert abs(np.mean(s2) - 1) < 4 * np.sqrt(2 / 50 / 20)


# ---------------- cameras and streams ----------------

def test_projection_jacobian_with_the_third_radial_coefficient():
    """All five coefficients non-zero, against cv2.projectPoints: at rotation 0, d(pixel)/d(translation) is
    d(pixel)/d(point)."""
    K, D = np.array([[600.0, 0, 640], [0, 600, 480], [0, 0, 1]]), np.array([-0.35, 0.15, 1e-3, -2e-3, -0.05])
    X = np.c_[np.stack(np.meshgrid(np.linspace(-0.9, 0.9, 5), np.linspace(-0.7, 0.7, 5)), -1).reshape(-1, 2), np.ones(25)] * 2
    J = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, D)[1][:, 3:6].reshape(-1, 2, 3)
    assert np.abs(camera.project_jacobian(X, K, D) - J).max() < 1e-9 * np.abs(J).max()


def test_baseline_of_the_kitti_colour_pair():
    """KITTI 00's P2 and P3 are both offset from camera 0 (fourth column 45.38225 and -337.2877 px m), so the baseline is
    their difference over f: (45.38225 + 337.2877) / 718.856 = 0.532332 m. P3 alone would give 0.469 m."""
    P2, P3 = (np.array([[718.856, 0, 607.1928, c]]) for c in (45.38225, -337.2877))
    f, b = camera.stereo_from_P(P2, P3)
    assert f == 718.856 and abs(b - 382.66995 / 718.856) < 1e-12


def test_a_streamed_edge_keeps_its_gap_limit():
    """The limit is given with the first sample. Later samples do not repeat it, and it must still refuse a lookup inside
    the 2 s hole of a 10 Hz stream."""
    tf = TransformBuffer()
    for k, ms in enumerate([0, 100, 200, 2200, 2300]):
        tf.add("map", "body", ms * 10**6, np.eye(4), 200 * 10**6 if k == 0 else None)
    assert tf.lookup("map", "body", 150 * 10**6).shape == (4, 4)
    with pytest.raises(StaleDataError):
        tf.lookup("map", "body", 1200 * 10**6)


# ---------------- robust back end ----------------

@pytest.mark.parametrize("phi", [0.1, 1.0, 10.0])
def test_switch_at_the_optimum_is_the_closed_form(phi):
    """min over s of s^2 u^2 + Phi (1 - s)^2 is s = Phi / (Phi + u^2). Ten poses on a line, odometry of 1 m, and one loop
    closure that is 0.5 m wrong: the switch the solver returns must satisfy it at the answer, for any Phi."""
    L, step = np.diag([10.0, 10, 30]), graph.exp_se2_params(1, 0, 0)
    X = np.array([graph.exp_se2_params(k, 0, 0) for k in range(10)])
    fac = [(k, k + 1, step, L) for k in range(9)] + [(0, 9, graph.exp_se2_params(9.5, 0, 0), L)]
    g = graph.PoseGraph(graph.SE2, 10, fac, fixed=[0])
    (Y, s), _ = opt.solve(robust.Switchable(g, np.arange(10) == 9, phi), (X, np.ones(1)))
    u2 = 100 * (Y[9, 0, 2] - 9.5) ** 2
    assert u2 > 0.1 and abs(s[0] - phi / (phi + u2)) < 1e-6


# ---------------- bundle adjustment ----------------

K = np.array([[700.0, 0, 600], [0, 700, 180], [0, 0, 1]])


def free_directions(T, X):
    """Number of directions no pixel sees once ba.gauge_fix holds its coordinates, from the singular values of the Jacobian
    with unit columns (a true zero is near 1e-16, the weakest real direction of these scenes above 1e-5)."""
    n, m = len(T), len(X)
    p, s = ba.BA(np.repeat(np.arange(n), m), np.tile(np.arange(m), n), np.zeros((n * m, 2)), 1.0, K), ba.State(T, X)
    J = ba.FullProblem(p, n, m, ba.gauge_fix(p, s)).jacobian(s).toarray()
    sv = np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False)
    return int((sv < 1e-10 * sv[0]).sum())


def turned_pair():
    """Camera 0 at the origin looking along z, camera 1 on its right, 12 m along x and turned by 90 deg, camera 2 between."""
    def cam(C, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        T = np.eye(4)
        T[:3, :3] = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        T[:3, 3] = -T[:3, :3] @ np.array(C, float)
        return T
    rng = np.random.default_rng(3)
    X = np.c_[rng.uniform(-4, 4, 40), rng.uniform(-2, 2, 40), rng.uniform(8, 16, 40)]
    return np.array([cam((0, 0, 0), 0), cam((12, 0, 0), -np.pi / 2 + 0.2), cam((4, 0, 0), -0.3)]), X


def test_gauge_fix_removes_every_free_direction():
    """With camera 0 held, only the scale about its centre is left: it moves camera 1 along the baseline. The held
    coordinate must lie on it also when camera 1 is turned by about 90 deg, where the axes of the camera and the world swap."""
    assert free_directions(*turned_pair()) == 0


def drive(rng, n, noise):
    """Stereo keyframes 1 m apart on a gentle curve, and what each one measures: per keyframe the visible landmarks and
    (u_L, v, u_R) with Gaussian noise. Returns the poses T_WC, the landmarks and a list of (indices, pixels)."""
    T = [np.eye(4)]
    for _ in range(n - 1):
        T.append(T[-1] @ motion([0, 0, 1, 0, 0.01, 0]))
    X = np.concatenate([np.c_[rng.uniform(-8, 8, 14), rng.uniform(-2, 2, 14), rng.uniform(5, 25, 14)] @ t[:3, :3].T + t[:3, 3] for t in T])
    seen = []
    for t in T:
        P = (X - t[:3, 3]) @ t[:3, :3]
        z = np.where(P[:, 2] > 3, P[:, 2], np.inf)
        uv = np.c_[700 * P[:, 0] / z + 600, 700 * P[:, 1] / z + 180, 700 * (P[:, 0] - 0.54) / z + 600]
        i = np.flatnonzero((z < 30) & (uv[:, 0] > 0) & (uv[:, 0] < 1200) & (uv[:, 1] > 0) & (uv[:, 1] < 370))
        seen.append((i, uv[i] + rng.normal(0, noise, (len(i), 3))))
    return np.array(T), X, seen


def test_local_ba_frees_its_window_and_marks_the_outliers():
    """Exact stereo pixels from 8 keyframes. In every third landmark seen at least 6 times one observation is moved by 5 px at
    sigma 1: its first, taken from the farthest, so the 5 or more nearer ones fix the landmark. Huber's threshold of 2
    spreads over them, 2 / 5 = 0.4 px at most, so the bad one keeps an error near 4.6: above the 95 % bound of a stereo
    residual's norm, sqrt(7.815) = 2.8, and below 7.8. These observations and no others must be marked.
    The poses of the last 4 keyframes start wrong by 3 cm and 2 mrad per axis, the older ones are right. window=4 must bring
    all 4 back to the truth, up to the small pull of the outliers (bounded by a tenth of the start error), and must not
    move the others."""
    rng = np.random.default_rng(1)
    Tw, X, seen = drive(rng, 8, 0.0)
    count, first, last = np.zeros((3, len(X)), int)
    for k, (i, _) in enumerate(seen):
        first[i[count[i] == 0]] = k
        count[i] += 1
        last[i] = k
    hit = np.flatnonzero((count >= 6) & (last >= 4))[::3]
    ob, bad = ba._Obs(), []
    for k, (i, z) in enumerate(seen):
        bad.append(np.isin(i, hit) & (first[i] == k))
        ob.add(k, i, z + np.outer(bad[-1] * np.where(i % 2, 5.0, -5.0), [0, 1, 0]), np.ones(len(i)))
    bad = np.concatenate(bad)
    assert bad.sum() >= 5
    true = np.linalg.inv(Tw)
    kfT = [T @ motion(np.r_[rng.choice([-1, 1], 3) * 0.03, rng.choice([-1, 1], 3) * 0.002]) if k >= 4 else T.copy()
           for k, T in enumerate(true)]
    ba.local_ba(kfT, X, ob, K, 0.54, window=4, iters=30)
    assert np.array_equal(ob.good[:ob.n], ~bad)
    assert np.array_equal(kfT[:4], true[:4])
    assert max(np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(kfT[4:], true[4:])) < 0.003


def test_the_adjusted_pose_reaches_the_trajectory(monkeypatch):
    """stereo_vo_ba on exact pixels, with the feature extractor replaced by the known projections and the tracker's pose
    made wrong by 5 cm and 3 mrad on every frame. Every frame is a keyframe and the adjustment sees exact data, so it removes
    the tracker's error, and the returned trajectory must be the true one to 1 cm. Going on from the tracker's pose
    after the adjustment leaves the 5 cm in."""
    Tw, X, seen = drive(np.random.default_rng(5), 8, 0.0)
    D = np.random.default_rng(6).integers(0, 256, (len(X), 32)).astype(np.uint8)
    track = vo.track

    def features(image, n=0):
        i, z = seen[int(image[0, 0])]
        return z[:, :2], D[i], np.zeros(len(i), int)

    def stereo(pts, desc, image, *_):
        z = seen[int(image[0, 0])][1]
        d = z[:, 0] - z[:, 2]
        return np.arange(len(pts)), 700 * 0.54 / d, d

    def shaken(*a):
        T, im, ik, n = track(*a)
        return T @ motion([0.03, -0.02, 0.035, 0.002, -0.002, 0.001]), im, ik, n

    monkeypatch.setattr(vo, "orb_features", features)
    monkeypatch.setattr(vo, "stereo", stereo)
    monkeypatch.setattr(vo, "track", shaken)
    frames = [(np.full((370, 1200), k, np.uint8),) * 2 for k in range(8)]
    T, st = ba.stereo_vo_ba(frames, K, 0.54, window=5, rule="every", row_offset=0.0)
    assert st["keyframe"].all() and not st["lost"].any()
    assert np.linalg.norm(T[:, :3, 3] - Tw[:, :3, 3], axis=1).max() < 0.01
