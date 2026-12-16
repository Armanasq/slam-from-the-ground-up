"""Chapter 18 checks of slamkit.imu against answers that do not come from slamkit: closed-form Allan deviations of
white noise and a random walk (IEEE Std 952 via Hou 2004), a hand-computed Allan variance, scipy's rotations, and
closed-form motions."""
import numpy as np
from scipy.spatial.transform import Rotation
from slamkit import imu

rng = np.random.default_rng(18)


def test_discrete_conversion_units():
    # 200 Hz: a 1.6968e-4 rad/s/sqrt(Hz) density gives 2.40e-3 rad/s per sample; a walk of 1.9393e-5 gives 1.37e-6 per step
    assert np.isclose(imu.white_discrete(1.6968e-4, 0.005), 1.6968e-4 * np.sqrt(200))
    assert np.isclose(imu.walk_discrete(1.9393e-5, 0.005), 1.9393e-5 * np.sqrt(0.005))


def test_allan_by_hand():
    # x = 1, 3, 2, 6 with m = 1: differences 2, -1, 4, Allan variance (4 + 1 + 16) / (2 * 3) = 3.5
    _, ad, _ = imu.allan_deviation(np.array([1.0, 3.0, 2.0, 6.0]), fs=1.0, m=[1])
    assert np.isclose(ad[0], np.sqrt(3.5))
    # m = 2 on 1, 3, 2, 4, 4, 6: cluster means 2, 2.5, 3, 4, 5 at starts 0..4; overlapping differences
    # 3 - 2, 4 - 2.5, 5 - 3 = 1, 1.5, 2 -> Allan variance (1 + 2.25 + 4) / 6
    _, ad, _ = imu.allan_deviation(np.array([1.0, 3.0, 2.0, 4.0, 4.0, 6.0]), fs=1.0, m=[2])
    assert np.isclose(ad[0], np.sqrt((1 + 2.25 + 4) / 6))


def test_allan_white_noise_slope_and_level():
    fs, N = 200.0, 2.0e-3
    x = rng.normal(0, imu.white_discrete(N, 1 / fs), (200_000, 3))
    tau, ad, nc = imu.allan_deviation(x, fs)
    ok = nc >= 9
    rel = ad[ok] / (N / np.sqrt(tau[ok]))[:, None] - 1
    assert np.all(np.abs(rel) <= 3 * imu.adev_rel_error(len(x), (tau[ok] * fs))[:, None] + 1e-3)


def test_allan_rate_random_walk_level():
    fs, K, n = 100.0, 1e-3, 100_000
    taus = []
    for _ in range(30):                              # mean over realisations: a random walk varies a lot
        x = np.cumsum(rng.normal(0, imu.walk_discrete(K, 1 / fs), n))
        tau, ad, _ = imu.allan_deviation(x, fs, m=[100, 1000])
        taus.append(ad)
    ad = np.mean(taus, axis=0)
    assert np.allclose(ad, K * np.sqrt(tau / 3), rtol=0.15)


def test_so3_exp_against_scipy():
    w = np.vstack([Rotation.random(100, random_state=4).as_rotvec(), [[1e-12, 0, 0], [0, 0, 0]]])
    assert np.allclose(imu.so3_exp(w), Rotation.from_rotvec(w).as_matrix(), atol=1e-12)


def test_resting_imu_stays_put_and_free_fall():
    n, dt = 400, 0.005
    R0 = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    f = R0.T @ np.array([0, 0, imu.GRAVITY])         # at rest the accelerometer reads +g up, in the body frame
    _, v, p = imu.strapdown(R0, np.zeros(3), np.zeros(3), np.zeros((n, 3)), np.tile(f, (n, 1)), dt)
    assert np.abs(p).max() < 1e-12 and np.abs(v).max() < 1e-12
    _, _, p = imu.strapdown(R0, np.zeros(3), np.zeros(3), np.zeros((n, 3)), np.zeros((n, 3)), dt)
    t = n * dt
    assert np.allclose(p[-1], [0, 0, -0.5 * imu.GRAVITY * t ** 2], atol=1e-12)   # free fall reads zero


def test_constant_rate_rotation_and_bias_removal():
    n, dt, w = 1000, 0.005, np.array([0.1, -0.4, 0.7])
    bg = np.array([0.01, 0.02, -0.03])
    R, _, _ = imu.strapdown(np.eye(3), np.zeros(3), np.zeros(3), np.tile(w + bg, (n, 1)), np.zeros((n, 3)), dt, bg=bg)
    assert np.allclose(R[-1], Rotation.from_rotvec(w * n * dt).as_matrix(), atol=1e-10)


def test_batched_equals_single():
    n, dt = 50, 0.005
    g, a = rng.normal(0, 0.5, (2, n, 3)), rng.normal(0, 1.0, (2, n, 3)) + [0, 0, 9.81]
    R0 = np.stack([np.eye(3)] * 2)
    Rb, vb, pb = imu.strapdown(R0, np.zeros((2, 3)), np.zeros((2, 3)), g, a, dt, bg=np.ones((2, 3)) * 0.01)
    R1, v1, p1 = imu.strapdown(np.eye(3), np.zeros(3), np.zeros(3), g[1], a[1], dt, bg=np.ones(3) * 0.01)
    assert np.allclose(pb[1], p1) and np.allclose(Rb[1], R1)


def test_accel_bias_gives_exact_half_t_squared():
    n, dt, ba = 200, 0.005, np.array([0.1, 0.0, 0.0])
    f = np.tile([0, 0, imu.GRAVITY], (n, 1))
    _, _, p = imu.strapdown(np.eye(3), np.zeros(3), np.zeros(3), np.zeros((n, 3)), f + ba, dt)
    assert np.isclose(p[-1, 0], imu.drift_prediction(n * dt, 0.0, 0.1)[1])
