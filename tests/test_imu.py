"""Chapter 18 checks of slamfoundry.imu against answers that do not come from slamfoundry: closed-form Allan deviations of
white noise and a random walk (IEEE Std 952 via Hou 2004), a hand-computed Allan variance, scipy's rotations, and
closed-form motions."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from slamfoundry import imu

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
    t = (n - 1) * dt                                 # n samples span n - 1 intervals
    assert np.allclose(p[-1], [0, 0, -0.5 * imu.GRAVITY * t ** 2], atol=1e-12)   # free fall reads zero


def test_constant_rate_rotation_and_bias_removal():
    n, dt, w = 1000, 0.005, np.array([0.1, -0.4, 0.7])
    bg = np.array([0.01, 0.02, -0.03])
    R, _, _ = imu.strapdown(np.eye(3), np.zeros(3), np.zeros(3), np.tile(w + bg, (n, 1)), np.zeros((n, 3)), dt, bg=bg)
    assert np.allclose(R[-1], Rotation.from_rotvec(w * (n - 1) * dt).as_matrix(), atol=1e-10)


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
    assert np.isclose(p[-1, 0], imu.drift_prediction((n - 1) * dt, 0.0, 0.1)[1])


def _turn_and_accelerate(t, R0, v0, p0, aW):
    """Closed form: the body turns about the fixed axis U at the rate 1 + 0.8 sin 3t (angle t - 0.8/3 (cos 3t - 1))
    while the world acceleration aW stays constant. Returns gyro, specific force and the true R, v, p at t."""
    U = np.array([2.0, -1.0, 2.0]) / 3.0
    ang = t - 0.8 / 3.0 * (np.cos(3.0 * t) - 1.0)
    R = R0 @ Rotation.from_rotvec(ang[:, None] * U).as_matrix()
    f = np.einsum("nji,j->ni", R, aW - np.array([0, 0, -imu.GRAVITY]))      # R^T (a_W - g_W)
    return (1.0 + 0.8 * np.sin(3.0 * t))[:, None] * U, f, R, v0 + aW * t[:, None], p0 + v0 * t[:, None] + 0.5 * aW * t[:, None] ** 2


def test_strapdown_is_second_order_against_closed_form():
    """A sample is the rate (and specific force) at its own stamp. Holding it over the interval centred on the stamp
    (midpoint rule) errs by O(dt^2): rotation below 2 dt^2 rad (as tests/test_calib.py bounds it), and with a constant
    world acceleration position and velocity err only through the rotation, |a - g| T^2 / 2 times it, below 20 dt^2.
    A forward hold over [t_k, t_k+1) lags by half a sample: an O(dt) error that fails both the bound and the ratio."""
    R0, v0, p0, aW = Rotation.from_rotvec([0.2, -0.4, 0.3]).as_matrix(), np.array([0.5, 0, -0.2]), np.ones(3), np.array([0.3, -0.2, 0.1])
    errs = []
    for dt in (0.005, 0.0025):
        n = int(round(1.0 / dt))
        t = np.arange(n + 1) * dt
        w, f, Rt, vt, pt = _turn_and_accelerate(t, R0, v0, p0, aW)
        R, v, p = imu.strapdown(R0, v0, p0, w, f, dt)
        e = (np.linalg.norm(Rotation.from_matrix(Rt[n].T @ R[n]).as_rotvec()), np.linalg.norm(v[n] - vt[n]),
             np.linalg.norm(p[n] - pt[n]))
        assert e[0] < 2 * dt ** 2 and e[1] < 20 * dt ** 2 and e[2] < 20 * dt ** 2, (dt, e)
        errs.append(e)
    assert all(a / b > 3.0 for a, b in zip(*errs)), errs                   # halving dt quarters the error


def test_imu_faults_names_each_fault_once_with_its_time():
    """By hand, 200 Hz: noise of a flying sensor, then one fault of each kind, with ADIS16448's ranges of 1000 deg/s and 18 g."""
    rng = np.random.default_rng(3)
    t = np.arange(1000) / 200
    gyro = rng.normal(0, 2.4e-3, (1000, 3))
    acc = rng.normal(0, 0.028, (1000, 3)) + [0, 0, 9.81]
    ranges = np.radians(1000), 18 * 9.81
    assert imu.imu_faults(t, gyro, acc, *ranges) == []
    acc[100, 0] = 18 * 9.81                                     # full scale; the step there and back is not a second report
    gyro[200:400, 1] = gyro[200, 1]                             # held for 1 s
    acc[500, 2] += 55                                           # one sample
    gyro[600, 0] -= 10
    acc[700:, 1] += 45                                          # a step that stays
    keep = np.r_[0:800, 810:1000]                               # 10 samples are missing
    got = imu.imu_faults(t[keep], gyro[keep], acc[keep], *ranges)
    assert [(f.kind, f.sensor, f.axis, f.t) for f in got] == [("range", "acc", "x", 0.5), ("stuck", "gyro", "y", 1.0), ("jump", "acc", "z", 2.5),
                                                              ("jump", "gyro", "x", 3.0), ("jump", "acc", "y", 3.5), ("gap", None, None, t[799])]
    assert np.isclose(got[-1].value, 0.055) and str(got[0]).startswith("acc x reads 176.6 m/s^2, the end of its range, from 0.500000 s")
    assert [f.kind for f in imu.imu_faults(t, gyro, acc)][0] == "jump"          # without ranges, full scale is only a jump
    later = np.r_[0:100, 110:200]                                                 # across a gap the two samples are no neighbours
    step = acc[:200] + np.outer(np.arange(200) >= 110, [0, 0, 45.0])
    assert [f.kind for f in imu.imu_faults(t[later], gyro[later], step[later])] == ["gap"]


def test_imu_faults_one_by_one_finds_gaps_before_the_spacing_is_known():
    t = np.r_[np.arange(10), np.arange(15, 70)] / 200          # 5 samples missing early on
    check = imu.ImuCheck()
    got = [f for k in range(len(t)) for f in check.step(t[k], [1e-6 * k] * 3, [0, 0, 9.81 + 1e-6 * k])]
    assert [f.kind for f in got if f.kind == "gap"] == ["gap"] and got[-1].t == t[9]


@pytest.mark.parametrize("t, acc, says", [([0, 0.005, 0.005], np.zeros((3, 3)), "do not increase"), ([0, 0.005, 0.01], np.full((3, 3), np.nan), "NaN"),
                                          ([0, 0.005], np.zeros((3, 3)), "are needed")])
def test_imu_faults_refuses_what_is_not_a_recording(t, acc, says):
    with pytest.raises(ValueError, match=says):
        imu.imu_faults(t, np.zeros((3, 3)), acc)
