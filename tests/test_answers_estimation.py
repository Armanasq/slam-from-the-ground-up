"""Checks of the estimators against answers from outside slamfoundry: hand calculations, closed forms, SciPy, simulated truth and
symmetries that hold exactly. Each one covers a place where a wrong sign, unit or stale value left all other tests green."""
import cv2
import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from slamfoundry import assoc, calib, consistency, filters, lio, registration as rg, vio, vo

PRIOR = np.r_[[1e-3] * 6, [0.05] * 3, [5e-3] * 3, [0.05] * 3]
rot = lambda w: Rotation.from_rotvec(w).as_matrix()


# ---------- the sliding window ----------

def test_marginalised_window_gives_the_answer_of_the_batch():
    """Every landmark is seen by two consecutive keyframes and no others, so marginalisation drops nothing: in a linear problem
    the newest state of a window of 3 is exactly that of the batch. What is left is the second order: the factors that went
    into the prior keep the linearisation point they had when they left (0.012 sigma in the state, 0.1 % in the deviations here)."""
    sim = vio.simulate(2.0, seed=3, sigma_px=0.5)
    rng, fr = np.random.default_rng(0), sim.frames[::2]
    rows = [[] for _ in fr]
    for i in range(len(fr) - 1):
        both, a, b = np.intersect1d(fr[i][1], fr[i + 1][1], return_indices=True)
        for n in rng.choice(len(both), 40, replace=False):
            rows[i].append((1000 * i + n, fr[i][2][a[n]]))
            rows[i + 1].append((1000 * i + n, fr[i + 1][2][b[n]]))
    x0 = vio.sim_state(sim, 0)
    x0 = vio.State(x0.R, x0.p, x0.v + 0.05, x0.bg - 0.005, x0.ba + 0.05)          # one sigma of the prior away
    end = []
    for n_win in (3, 100):
        w = vio.Window(sim.cam, vio.Noise(), n_win, huber=1e9, iters=10)
        for i, (k, _, _) in enumerate(fr):
            pim = vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[fr[i - 1][0]], sim.t[k], x0.bg, x0.ba, vio.Noise()) if i else None
            w.add(sim.t[k], [r[0] for r in rows[i]], np.array([r[1] for r in rows[i]]), pim, None if i else x0)
            if i == 0:
                w.set_prior(PRIOR)
        end.append((w.X[-1], w.covariance()))
    (x, P), (y, C) = end
    d = np.r_[Rotation.from_matrix(x.R.T @ y.R).as_rotvec(), y.p - x.p, y.v - x.v, y.bg - x.bg, y.ba - x.ba]
    k = fr[-1][0]
    e = np.r_[Rotation.from_matrix(x.R.T @ sim.R[k]).as_rotvec(), sim.p[k] - x.p, sim.v[k] - x.v, sim.bg[k] - x.bg, sim.ba[k] - x.ba]
    assert np.abs(d / np.sqrt(np.diag(C))).max() < 0.05
    assert np.abs(np.sqrt(np.diag(P) / np.diag(C)) - 1).max() < 0.02
    lo, hi = chi2.ppf([0.001, 0.999], 15)                      # and the error against the simulated truth is what P says
    assert lo < e @ np.linalg.solve(P, e) < hi


def test_the_window_stops_at_the_minimum():
    """After up to 30 iterations no step is left: the Newton step H^-1 g of the normal equations is below 0.01 of the standard
    deviations, whatever has been marginalised before. A step is accepted when the cost falls, so the cost that is compared must hold
    every term that the equations hold. Without the prior in it 0.1 to 0.6 sigma are left, here less than 0.001.
    fej=False: with first estimates the step is not along the slope of the cost, and up to 0.08 sigma stay because the cost would rise."""
    sim = vio.simulate(2.0, seed=2, n_landmarks=200)
    x, left = vio.sim_state(sim, 0), []
    w = vio.Window(sim.cam, vio.Noise(), 4, iters=30, huber=1e9, fej=False)
    marginalize, w.marginalize = w.marginalize, lambda: None               # looked at before the oldest keyframe goes
    for i, (k, ids, z) in enumerate(sim.frames):
        pim = vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[i - 1][0]], sim.t[k], w.X[-1].bg, w.X[-1].ba, vio.Noise()) if i else None
        w.add(sim.t[k], ids, z, pim, None if i else vio.State(x.R, x.p, x.v + 0.05, x.bg - 0.005, x.ba + 0.05))
        if i == 0:
            w.set_prior(PRIOR)
            continue
        H, g, _, _ = w._reduced()
        C = np.linalg.inv(H)
        left.append(np.abs(C @ g / np.sqrt(np.diag(C))).max())
        if len(w.X) > w.n_win:
            marginalize()
    assert max(left) < 0.01


def test_imu_factor_of_a_camera_whose_period_is_no_multiple_of_the_imu():
    """200 Hz and 30 images per second: 6.67 samples per interval. A body without rotation under a constant specific force f: the
    factor spans T, with dv = f T and dp = f T^2 / 2."""
    t, f, T = np.arange(200) / 200, np.array([0.3, -0.2, 9.81]), 1 / 30
    m = vio.imu_between(t, np.zeros((200, 3)), np.tile(f, (200, 1)), 0.1, 0.1 + T, np.zeros(3), np.zeros(3), vio.Noise())
    assert np.isclose(m.dt, T, rtol=1e-12)
    assert np.allclose(m.dv, f * T, rtol=1e-12) and np.allclose(m.dp, f * T ** 2 / 2, rtol=1e-12)


def test_bias_variance_grows_with_the_walk():
    """Two keyframes, one IMU factor, one landmark seen once: nothing measures the bias, because the second pose and velocity are
    free. Its variance is the prior's plus density^2 T, the variance of a random walk over T."""
    sim = vio.simulate(1.0, seed=0, noise=None, sigma_px=0.0)
    noise, z = vio.Noise(bg=2e-3, ba=5e-2), sim.frames[0][2][:1]
    w = vio.Window(sim.cam, noise, 5)
    w.add(0.0, [1], z, None, vio.sim_state(sim, 0))
    w.set_prior(PRIOR)
    w.add(0.5, [], np.zeros((0, 3)), vio.imu_between(sim.t, sim.gyro, sim.acc, 0.0, 0.5, sim.bg[0], sim.ba[0], noise))
    want = PRIOR[9:] ** 2 + np.repeat([noise.bg, noise.ba], 3) ** 2 * 0.5
    assert np.allclose(np.diag(w.covariance())[9:], want, rtol=1e-4)


# ---------- the MSCKF ----------

def _msckf(duration):
    sim = vio.simulate(duration, seed=1, n_landmarks=200)
    x = vio.sim_state(sim, 0)
    x0 = vio.State(x.R, x.p, x.v + 0.05, x.bg - 0.005, x.ba + 0.05)
    fr = [(sim.t[k], i, z) for k, i, z in sim.frames]
    return fr, sim.cam, x0, np.diag(PRIOR ** 2), (sim.t, sim.gyro, sim.acc)


def test_first_estimates_leave_yaw_and_position_unobservable():
    """Cameras and an IMU cannot see the yaw about gravity nor the position. With first estimates the linearised filter agrees: the
    four directions, written here at the first state, are in the null space of its observability matrix up to rounding. The
    filter that relinearises gains yaw information (0.013 instead of 1e-15), which shows that this run is rough enough to tell."""
    g, got = np.array([0, 0, -9.81]), {}
    for fej in (True, False):
        args = _msckf(3.0)
        x0 = args[2]
        f = vio.run_msckf(*args, fej=fej, record_until=3.0)[3]
        M = vio.obs_matrix(f.Phi, f.meas)
        N = np.zeros((M.shape[1], 4))
        N[3:6, :3], N[:3, 3], N[3:6, 3], N[6:9, 3] = np.eye(3), g, np.cross(g, x0.p), np.cross(g, x0.v)
        for i, (_, X, _) in enumerate(f.meas):
            N[15 + 3 * i:18 + 3 * i, :3], N[15 + 3 * i:18 + 3 * i, 3] = np.eye(3), np.cross(g, X)
        got[fej] = np.abs(M @ N).max() / np.abs(M).max()
    assert got[True] < 1e-9 and got[False] > 1e-4


def test_every_observation_of_a_long_track_is_used_once():
    """Six landmarks in view of all 12 images and a window of 5 clones. At the sixth image the first clone goes, so the tracks (6
    observations) are used; they start again at the seventh image and are used at the twelfth: all 6 x 12 observations."""
    sim = vio.simulate(1.2, seed=1, kind="const", n_landmarks=300)
    seen = set.intersection(*(set(i) for _, i, _ in sim.frames))
    ids = np.sort(list(seen))[:6]
    assert len(ids) == 6 and len(sim.frames) == 12
    f = vio.Filter(vio.sim_state(sim, 0), np.diag(PRIOR ** 2), vio.Noise(), sim.cam, n_clones=5, chi2_p=1 - 1e-12)
    for n, (k, i, z) in enumerate(sim.frames):
        for s in vio.imu_steps(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[n - 1][0]], sim.t[k]) if n else ():
            f.propagate_interval(*s)
        f.camera(n, ids, z[np.searchsorted(i, ids)], keep_meas=True)
    assert sum(len(blocks) for _, _, blocks in f.meas) == 6 * 12


def test_run_msckf_cov_passes_its_options_on():
    """The same run as vio.run_msckf, with and without first estimates: the 6 x 6 pose covariance is the same number for number."""
    P = {}
    for fej in (True, False):
        args = _msckf(1.5)
        P[fej] = consistency.run_msckf_cov(*args, vio.Noise(), fej=fej)[2][:, :6, :6]
        assert np.array_equal(P[fej], vio.run_msckf(*args, fej=fej)[2])
    assert not np.allclose(P[True], P[False], rtol=1e-6)


# ---------- initialisation and the front end ----------

def test_gyro_bias_from_a_preintegration_at_another_bias():
    """A body turns at a constant rate; the gyroscope reads rate + bias. The estimate is the bias itself whatever bias the
    preintegration used. First order in the difference d: the error is about |w T| |d|, 0.05 x 2e-3 rad/s."""
    w, b, b0 = np.array([0.3, -0.2, 0.4]), np.array([0.02, -0.03, 0.01]), np.array([0.021, -0.031, 0.0085])
    t = np.arange(101) / 200
    R = np.array([rot(w * s) for s in t[::20]])
    pims = [vio.imu_between(t, np.tile(w + b, (101, 1)), np.zeros((101, 3)), t[i], t[i + 20], b0, np.zeros(3), vio.Noise())
            for i in range(0, 100, 20)]
    assert np.abs(vio.gyro_bias(R, pims) - b).max() < 1e-4


def test_stereo_without_a_single_match_returns_nothing():
    """The cameras swapped: every true match has a negative disparity, so none is left. OpenCV raises on an empty list of points; until December 2026 so did stereo()."""
    rng = np.random.default_rng(0)
    left = cv2.GaussianBlur(rng.uniform(0, 255, (376, 1241)).astype(np.float32), (0, 0), 1.5)
    left = ((left - left.min()) / np.ptp(left) * 255).astype(np.uint8)
    p, d, _ = vo.orb_features(left, 2000)
    out = vo.stereo(p, d, left, np.roll(left, 30, 1), 718.0, 0.537, 2000, 386.0)
    assert len(p) > 1000 and [len(x) for x in out] == [0, 0, 0]


def test_stereo_match_with_an_offset_between_the_rows():
    """The right image is the left one moved by 20 px of disparity and 4 rows down: a point at row y is at row y + 4 there."""
    I = cv2.GaussianBlur(np.random.default_rng(0).uniform(0, 255, (240, 320)).astype(np.float32), (0, 0), 3)
    I = cv2.normalize(I, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    right = cv2.warpAffine(I, np.float32([[1, 0, -20], [0, 1, 4]]), (320, 240))
    z = vio.klt_tracks([(0.0, I, right)], row_offset=4.0)[0][2]
    inside = (z[:, 0] > 40) & (z[:, 1] < 220) & (z[:, 1] > 20) & (z[:, 0] < 300)
    assert inside.sum() > 20 and np.isfinite(z[inside, 2]).mean() > 0.5
    assert np.abs(z[inside, 0] - z[inside, 2] - 20)[np.isfinite(z[inside, 2])].max() < 0.2


# ---------- LiDAR ----------

def _corner(step=0.2, size=8.0):
    a, b = (x.ravel() for x in np.meshgrid(np.arange(0.1, size, step), np.arange(0.1, size, step)))
    o = 0 * a
    return np.concatenate([np.c_[a, b, o], np.c_[a, o, b], np.c_[o, a, b]])          # three walls that meet at the origin


def test_lio_covariance_scales_with_the_square_of_sigma():
    """With a prior that says nothing the covariance of the pose is (J^T J)^-1 sigma^2: twice the sigma, four times the variance."""
    P, c, var = _corner(), np.array([3.0, 3.0, 2.0]), []
    for sigma in (0.02, 0.04):
        e = lio.LIO([0, 0, -9.81], np.zeros((12, 12)), np.eye(15) * 1e4, sigma=sigma, voxel_src=0.4, voxel_merge=0.2)
        e.step(P - c)
        e.step(P - c, np.zeros((1, 3)), np.array([[0, 0, 9.81]]), 0.1)
        var.append(np.diag(e.P)[:6])
    assert np.allclose(var[1] / var[0], 4, rtol=1e-3)


# ---------- registration ----------

def test_gicp_step_does_not_depend_on_the_frame_of_the_source():
    """The source given in a frame turned by 90 degrees, with the start turned back: the same points in the same places, so the
    same step to rounding."""
    rng = np.random.default_rng(0)
    A = _corner(0.4)
    B = A + rng.normal(0, 0.02, A.shape)
    T0, Q = np.eye(4), np.eye(4)
    T0[:3, :3], T0[:3, 3], Q[:3, :3] = rot([0.01, 0.02, -0.03]), [0.05, -0.03, 0.04], rot([0.5, 0.4, 1.4])
    one = lambda S, T: rg.register(rg.Cloud(S), rg.Cloud(A), T, "gicp", max_iter=1)[0]
    assert np.abs(one(B @ Q[:3, :3], T0 @ Q) - one(B, T0) @ Q).max() < 1e-9


def test_voxels_on_both_sides_of_zero():
    """Voxels of 1 m: -0.4 and 0.4 are in two of them, -0.4 and -0.6 in one."""
    P = np.array([[-0.4, 0.5, 0.5], [0.4, 0.5, 0.5], [-0.6, 0.5, 0.5]])
    assert np.allclose(rg.voxel_downsample(P, 1.0), [[-0.5, 0.5, 0.5], [0.4, 0.5, 0.5]])


# ---------- filters and 2D SLAM ----------

def test_accelerometer_sigma_of_a_correlated_error():
    """The low-frequency error is a first-order Gauss-Markov process of std s and correlation time tau. The mean of N samples then
    has the variance s^2 2 tau fs / N, so the white noise with the same information has the variance s^2 2 tau fs."""
    rng, fs, tau, s = np.random.default_rng(0), 200.0, 0.5, 0.3
    a = np.exp(-1 / (fs * tau))
    d = lfilter([s * np.sqrt(1 - a * a)], [1, -a], rng.normal(size=int(fs * 400)))
    acc = np.c_[np.zeros((len(d), 2)), 9.81 + d]
    got = filters.flight_noise(np.zeros_like(acc), acc, fs)[1]
    assert abs(got / (s * np.sqrt(2 * tau * fs)) - 1) < 0.2


def test_odometry_noise_turns_with_the_robot():
    """Heading 90 degrees, one step of zero length with 0.3 m of noise along the body and 0.1 m across: 0.1 m in x, 0.3 m in y."""
    _, P = assoc.ekf_predict(np.array([0, 0, np.pi / 2]), np.zeros((3, 3)), np.zeros(3), np.diag([0.09, 0.01, 0.0]))
    assert np.allclose(P, np.diag([0.01, 0.09, 0.0]), atol=1e-15)


def test_particles_weigh_the_same_after_resampling():
    """Resampling at every step (threshold above M): a particle's weight became its number of copies, so all weights are 1 / M."""
    sim = assoc.simulate(assoc.make_world(seed=1)[0], n_steps=20, seed=0)
    assert np.allclose(assoc.run_fastslam(sim, 50, resample_below=2.0)["w"], 1 / 50, rtol=1e-12)


def test_joint_gate_counts_two_dimensions_per_pairing():
    """Two landmarks of a certain map: their squared distances add. 5 + 5 is inside chi2(0.99, 4) = 13.28 but outside chi2(0.99, 2)
    = 9.21, and 8 + 8 is outside both though each 8 passes its own gate."""
    mu = np.array([0, 0, 0, 5, 0, 0, 5.0])
    Z, R = np.array([[5, 0], [5, np.pi / 2]]), np.diag([0.01, 1e-4])
    for d2, n in ((5.0, 2), (8.0, 1)):
        h, _ = assoc.jcbb(mu, np.eye(7) * 1e-14, Z + [0.1 * np.sqrt(d2), 0], R)
        assert (h >= 0).sum() == n


# ---------- calibration, consistency, attitude ----------

def test_transfer_residual_with_unequal_focal_lengths():
    """Exact pixels of exact poses, fx = 460 and fy = 520: nothing is left behind."""
    K, T = np.array([[460.0, 0, 376], [0, 520, 240], [0, 0, 1]]), np.eye(4)
    X = np.random.default_rng(0).uniform([-2, -1.5, 4], [2, 1.5, 8], (50, 3))
    R, p, tr = np.array([np.eye(3), rot([0.02, 0.05, 0.03])]), np.array([[0, 0, 0], [0.3, 0.1, 0.5]]), []
    for i in range(2):
        x = (X - p[i]) @ R[i]
        u = x @ K.T / x[:, 2:]
        tr.append((0.1 * i, np.arange(50), np.c_[u[:, :2], u[:, 0] - 460 * 0.11 / x[:, 2]]))
    assert calib.transfer_residual(tr, K, 0.11, T, np.array([0.0, 0.1]), R, p)[1][0] < 1e-9


def test_expected_nees_with_a_wrong_measurement_noise():
    """One measurement of a constant with prior variance 1 assumed and true, noise 1 assumed and 4 true. K = 1/2 and P = 1/2;
    the error is e0 / 2 + n / 2, variance (1 + 4) / 4, so E[NEES] = 5/4 / (1/2) = 2.5."""
    I = np.eye(1)
    # x_hat_0 is fixed at the mean, so the first error is the truth's own spread
    o = consistency.expected_nees(I, I, 0 * I, I, I, I, I, 0 * I, 4 * I, I, I, np.zeros(1), np.zeros(1), [True])
    assert np.isclose(o["nees"][0], 2.5)


def test_attitude_variance_of_integrated_gyro_noise():
    """White noise of sigma per sample, held for dt and summed over 400 samples: the angle has the variance 400 (sigma dt)^2."""
    P = np.zeros((9, 9))
    for _ in range(400):
        _, P = filters.att_predict(np.eye(3), np.zeros(3), P, np.zeros(3), 0.005, (0.02, 0.0, 0.0))
    assert np.allclose(P[:3, :3], 400 * (0.02 * 0.005) ** 2 * np.eye(3), rtol=1e-12)
