"""Chapter 18 from scratch: an IMU simulated from a smooth flight, the
integration of its samples, its noise, and what each error costs.
Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])  # in the world, z up
# densities of EuRoC's sensor.yaml: gyroscope, accelerometer
WHITE = np.array([1.6968e-4, 2.0e-3])
WALK = np.array([1.9393e-5, 3.0e-3])


def Exp(v):
    """(..., 3) rotation vectors to (..., 3, 3) rotations."""
    x, y, z = np.moveaxis(v, -1, 0)
    o = np.zeros_like(x)
    K = np.stack([o, -z, y, z, o, -x, -y, x, o], -1)
    K = K.reshape(v.shape + (3,))
    a = np.linalg.norm(v, axis=-1)[..., None, None]
    # np.sinc(x) is sin(pi x) / (pi x), and safe at zero
    b, c = np.sinc(a / np.pi), np.sinc(a / 2 / np.pi) ** 2 / 2
    return np.eye(3) + b * K + c * K @ K


def flight(t):
    """The true R_WB (n, 3, 3), position, velocity and acceleration in the
    world, and the angular rate in the body, all in closed form."""
    size, w = np.array([2.0, 1.5, 0.5]), np.array([0.7, 0.9, 1.3])
    s, c = np.sin(np.outer(t, w)), np.cos(np.outer(t, w))
    p, v, a = size * s, size * w * c, -size * w * w * s
    # roll, pitch and yaw swing too: R = Rz(yaw) Ry(pitch) Rx(roll)
    size, w = np.array([0.3, 0.2, 0.8]), np.array([1.1, 0.8, 0.5])
    s, c = np.sin(np.outer(t, w)), np.cos(np.outer(t, w))
    angle, rate = size * s, size * w * c
    x, y, z = np.eye(3)
    roll, pitch, yaw = angle.T[:, :, None]
    R_roll, R_pitch = Exp(roll * x), Exp(pitch * y)
    R = Exp(yaw * z) @ R_pitch @ R_roll
    # the yaw axis as seen after pitch and roll, the pitch axis after roll
    omega = rate[:, :1] * x + rate[:, 1:2] * (y @ R_roll)
    omega += rate[:, 2:] * (z @ (R_pitch @ R_roll))
    return R, p, v, a, omega


def imu(R, a, omega):
    """Perfect samples: the rate and the specific force in the body."""
    return omega, ((a - GRAVITY)[:, None] @ R)[:, 0]


def noise(shape, dt, rng):
    """White noise and a bias walk (runs, n, 3) for both sensors."""
    out = []
    for white, walk in zip(WHITE, WALK):
        n = white / np.sqrt(dt) * rng.normal(size=shape)
        steps = walk * np.sqrt(dt) * rng.normal(size=shape)
        out += [n, np.cumsum(steps, axis=-2)]
    return out


def strapdown(gyro, acc, dt, R, v, p, g=GRAVITY, centred=True):
    """Integrate samples (..., n, 3) from the state at the first one.
    Returns R, v and p at the last sample."""
    v, p = v + 0 * acc[..., 0, :], p + 0 * acc[..., 0, :]
    for k in range(gyro.shape[-2] - 1):
        w0, w1 = gyro[..., k, :], gyro[..., k + 1, :]
        f0, f1 = acc[..., k, :, None], acc[..., k + 1, :, None]
        if centred:
            R1 = R @ Exp((w0 + w1) / 2 * dt)
            a = ((R @ f0 + R1 @ f1) / 2)[..., 0] + g
        else:  # hold sample k until the next one arrives
            R1 = R @ Exp(w0 * dt)
            a = (R @ f0)[..., 0] + g
        p = p + v * dt + a * dt**2 / 2
        v = v + a * dt
        R = R1
    return R, v, p


def allan(x, dt, m):
    """Overlapping Allan deviation of x (n,) for clusters of m samples."""
    S = np.r_[0, np.cumsum(x)]
    mean = (S[m:] - S[:-m]) / m
    return np.sqrt(np.mean((mean[m:] - mean[:-m]) ** 2) / 2)


def end_error(T, dt, centred):
    """Position error after T seconds of perfect samples."""
    t = np.arange(round(T / dt) + 1) * dt
    R, p, v, a, omega = flight(t)
    out = strapdown(*imu(R, a, omega), dt, R[0], v[0], p[0],
                    centred=centred)
    return np.linalg.norm(out[2] - p[-1])


def level(f):
    """The attitude without yaw in which a sensor at rest reads f (3,)."""
    axis = np.cross(f, [0, 0, 1])
    s = np.linalg.norm(axis)
    return Exp(axis * np.arctan2(s, f[2]) / max(s, 1e-12))


def bias_left(T, dt, runs, rng):
    """What remains of the gyroscope bias at take-off when the mean of T
    seconds at rest is subtracted. The bias itself cancels."""
    white, walk, _, _ = noise((runs, round(T / dt), 3), dt, rng)
    return walk[:, -1] - (white + walk).mean(1)


def drift(T, dt, dg=0.0, da=0.0, moving=True, levelled=False, **options):
    """How far dg on the gyroscope, da on the accelerometer or an option
    of strapdown moves the position after T seconds."""
    R, p, v, a, omega = flight(np.arange(round(T / dt) + 1) * dt)
    if not moving:  # a body that lies still and level
        R, v, a, omega = np.eye(3) + 0 * R, 0 * v, 0 * a, 0 * omega
    gyro, acc = imu(R, a, omega)
    start = R[0], v[0], p[0]
    good = strapdown(gyro, acc, dt, *start)[2]
    if levelled:  # the flight starts level and without acceleration
        start = level((acc + da)[0]), v[0], p[0]
    return strapdown(gyro + dg, acc + da, dt, *start, **options)[2] - good


def test_exp_against_scipy():
    from scipy.spatial.transform import Rotation

    v = np.random.default_rng(0).normal(size=(50, 3))
    v[0], v[1] = 0, 1e-9
    np.testing.assert_allclose(Exp(v), Rotation.from_rotvec(v).as_matrix(),
                               atol=1e-14)


def test_flight_is_consistent():
    t, h = np.linspace(0, 10, 40), 1e-5
    R, p, v, a, omega = flight(t)
    R1, p1, v1, *_ = flight(t + h)
    R0, p0, v0, *_ = flight(t - h)
    np.testing.assert_allclose((p1 - p0) / (2 * h), v, atol=1e-8)
    np.testing.assert_allclose((v1 - v0) / (2 * h), a, atol=1e-8)
    # R' = R [omega]x, so the rate stands in R^T R'
    W = R.transpose(0, 2, 1) @ (R1 - R0) / (2 * h)
    np.testing.assert_allclose(W[:, [2, 0, 1], [1, 2, 0]], omega, atol=1e-8)


def test_sample_at_rest():
    # lying on its side, x up: the table pushes along +x
    R = Exp(np.array([[0, -np.pi / 2, 0]]))
    _, f = imu(R, np.zeros((1, 3)), np.zeros((1, 3)))
    np.testing.assert_allclose(f, [[9.81, 0, 0]], atol=1e-12)


def test_order_of_convergence():
    for centred, ratio in ((False, 2), (True, 4)):
        e = [end_error(4, dt, centred) for dt in (0.01, 0.005, 0.0025)]
        assert abs(e[0] / e[1] - ratio) < 0.1
        assert abs(e[1] / e[2] - ratio) < 0.1


def test_allan_by_hand():
    x = np.tile([0.0, 2.0], 50)
    assert np.isclose(allan(x, 1, 1), np.sqrt(2))  # neighbours differ by 2
    assert np.isclose(allan(x, 1, 2), 0)  # all pairs have the mean 1


def test_noise_against_its_densities():
    n, dt = 400_000, 0.005
    parts = noise((n, 3), dt, np.random.default_rng(1))
    for i in range(2):
        white, walk = parts[2 * i][:, 0], parts[2 * i + 1][:, 0]
        for m in (20, 200, 2000):
            tau, error = m * dt, 1 / np.sqrt(2 * (n / m - 1))
            r = allan(white, dt, m) / (WHITE[i] / np.sqrt(tau))
            assert abs(r - 1) < 3 * error
            r = allan(walk, dt, m) / (WALK[i] * np.sqrt(tau / 3))
            assert abs(r - 1) < 3 * error


def test_drift_of_a_still_body():
    # white noise integrated twice is t^1.5 / sqrt(3), and in the rate it
    # turns gravity on the way: g t^2.5 / sqrt(20)
    T, dt, runs = 2, 0.01, 1000
    shape, rng = (runs, round(T / dt) + 1, 3), np.random.default_rng(2)
    ng, _, na, _ = noise(shape, dt, rng)
    want = WHITE[1] * T**1.5 / np.sqrt(3)
    p = drift(T, dt, da=na, moving=False)[:, :2]
    assert abs(p.std() / want - 1) < 3 / np.sqrt(4 * runs)
    want = 9.81 * WHITE[0] * T**2.5 / np.sqrt(20)
    p = drift(T, dt, dg=ng, moving=False)[:, :2]
    assert abs(p.std() / want - 1) < 3 / np.sqrt(4 * runs)
    # a wrong sign of gravity: g t^2, also in flight
    p = drift(T, dt, g=-GRAVITY)
    np.testing.assert_allclose(p, [0, 0, 9.81 * T**2], atol=1e-9)


def test_level():
    for f in ([9.81, 0, 0], [3.0, -4, 5], [0, 0, 9.81]):
        up = [0, 0, np.linalg.norm(f)]
        np.testing.assert_allclose(level(np.array(f)) @ f, up, atol=1e-12)
    # at rest the tilt hides the bias, except for the length of the sum
    p = drift(4, 0.01, da=[0.05, 0, 0], moving=False, levelled=True)
    up = (np.hypot(9.81, 0.05) - 9.81) * 4**2 / 2
    np.testing.assert_allclose(p, [0, 0, up], atol=1e-9)


def test_bias_left():
    # the mean of the noise, and the end of a walk minus its mean
    for T in (2, 60):
        left = bias_left(T, 0.01, 1000, np.random.default_rng(5))
        want = np.sqrt(WHITE[0] ** 2 / T + WALK[0] ** 2 * T / 3)
        assert abs(left.std() / want - 1) < 3 / np.sqrt(2 * 3000)


def main():
    dt = 0.005
    print("perfect samples, error after 4 s (mm)")
    print("  rate (Hz)  hold  centred")
    for hz in (50, 100, 200, 400):
        e = [1000 * end_error(4, 1 / hz, c) for c in (False, True)]
        print(f"  {hz:9} {e[0]:5.1f} {e[1]:8.3f}")

    n = 720_000
    white, walk, _, _ = noise((n, 3), dt, np.random.default_rng(3))
    x = (white + walk)[:, 0]
    print("one hour of gyroscope noise (mrad/s)")
    print("  tau (s)   Allan  white   walk  clusters")
    for m in (20, 200, 2000, 20000, 60000):
        tau = m * dt
        lines = WHITE[0] / np.sqrt(tau), WALK[0] * np.sqrt(tau / 3)
        print(f"  {tau:7.1f}  {1000 * allan(x, dt, m):6.4f}"
              f" {1000 * lines[0]:6.4f} {1000 * lines[1]:6.4f} {n // m:9}")

    print("in flight, position error (m), in brackets as predicted")
    print("  t (s)  noise   acc 0.05 m/s^2  levelled     gyro 1 mrad/s"
          "   gravity +")
    x = np.array([1.0, 0, 0])
    for T in (1, 2, 4, 8, 16):
        shape = 100, round(T / dt) + 1, 3
        ng, bg, na, ba = noise(shape, dt, np.random.default_rng(4))
        p = drift(T, dt, ng + bg, na + ba)
        rms = np.sqrt((p**2).sum(1).mean())
        acc, tilt, gyro, sign = (np.linalg.norm(p) for p in (
            drift(T, dt, da=0.05 * x),
            drift(T, dt, da=0.05 * x, levelled=True),
            drift(T, dt, dg=0.001 * x), drift(T, dt, g=-GRAVITY)))
        print(f"  {T:5} {rms:6.3f} {acc:7.3f} ({0.05 * T**2 / 2:5.3f})"
              f" {tilt:9.3f} {gyro:9.3f} ({9.81e-3 * T**3 / 6:5.3f})"
              f" {sign:9.2f}")

    print("still before take-off, in brackets as predicted")
    print("  for (s)  gyro bias left (mrad/s)  position after 16 s (m)")
    for T in (1, 4, 15, 60, 240):
        left = bias_left(T, dt, 100, np.random.default_rng(6))
        p = drift(16, dt, left[:, None])
        want = np.sqrt(WHITE[0] ** 2 / T + WALK[0] ** 2 * T / 3)
        print(f"  {T:7} {1000 * left.std():10.3f} ({1000 * want:5.3f})"
              f" {np.sqrt((p**2).sum(1).mean()):19.2f}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
