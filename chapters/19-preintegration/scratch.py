"""Chapter 19 from scratch: IMU samples between two keyframes summed once,
with their covariance and their dependence on the biases.
Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])
# densities of EuRoC's sensor.yaml: gyroscope, accelerometer
WHITE = np.array([1.6968e-4, 2.0e-3])


def skew(v):
    x, y, z = np.moveaxis(v, -1, 0)
    o = np.zeros_like(x)
    K = np.stack([o, -z, y, z, o, -x, -y, x, o], -1)
    return K.reshape(v.shape + (3,))


def Exp(v):
    # below 1e-8 the terms are zero to machine precision, and 0/0 is not
    a = np.maximum(np.linalg.norm(v, axis=-1), 1e-8)[..., None, None]
    K = skew(v)
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a**2 * K @ K


def right_jacobian(v):
    """Exp(v + d) = Exp(v) Exp(J d) for small d."""
    a = np.maximum(np.linalg.norm(v, axis=-1), 1e-8)[..., None, None]
    K = skew(v)
    J = np.eye(3) - (1 - np.cos(a)) / a**2 * K
    return J + (a - np.sin(a)) / a**3 * K @ K


def Log(R):
    """The rotation vector, for angles well below pi."""
    W = R - np.swapaxes(R, -1, -2)
    v = np.stack([W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]], -1) / 2
    s = np.maximum(np.linalg.norm(v, axis=-1), 1e-12)
    a = np.arctan2(s, (np.trace(R, axis1=-2, axis2=-1) - 1) / 2)
    return (a / s)[..., None] * v


def preintegrate(gyro, acc, dt, bias=np.zeros(6)):
    """Samples (..., n, 3) at the stamps 0, dt, ..., T. bias is (gyro, acc).
    Returns dR, dv, dp, their covariance P and derivative J in the bias."""
    shape = gyro.shape[:-2]
    dR = np.broadcast_to(np.eye(3), shape + (3, 3))
    dv, dp = np.zeros((2,) + shape + (3,))
    P, J = np.zeros(shape + (9, 9)), np.zeros(shape + (9, 6))
    Q = np.diag(np.repeat(WHITE**2 / dt, 3))
    A, B = np.zeros((9, 9)) + P, np.zeros((9, 6)) + J
    A[..., 3:6, 3:6] = A[..., 6:, 6:] = np.eye(3)
    n = gyro.shape[-2]
    for k in range(n):
        # a sample counts half a step before its stamp and half after it
        h, H = (k > 0) * dt / 2, ((k > 0) + (k < n - 1)) * dt / 2
        w, a = gyro[..., k, :] - bias[:3], acc[..., k, :] - bias[3:]
        turn, half = Exp(w * H), Exp(w * h)
        Rk = dR @ half  # the rotation at the stamp
        tilt = -Rk @ skew(a)
        half, whole = np.swapaxes(half, -1, -2), np.swapaxes(turn, -1, -2)
        A[..., :3, :3] = whole
        A[..., 3:6, :3] = tilt @ half * H
        A[..., 6:, :3] = tilt @ half * H**2 / 2
        A[..., 6:, 3:6] = np.eye(3) * H
        B[..., :3, :3] = right_jacobian(w * H) * H
        B[..., 3:6, :3] = tilt @ right_jacobian(w * h) * h * H
        B[..., 6:, :3] = B[..., 3:6, :3] * H / 2
        B[..., 3:6, 3:] = Rk * H
        B[..., 6:, 3:] = Rk * H**2 / 2
        P = A @ P @ np.swapaxes(A, -1, -2) + B @ Q @ np.swapaxes(B, -1, -2)
        J = A @ J - B
        f = (Rk @ a[..., None])[..., 0]
        dp = dp + dv * H + f * H**2 / 2
        dv = dv + f * H
        dR = dR @ turn
    return dR, dv, dp, P, J


def correct(pre, db):
    """The increments after the bias has moved by db, to first order."""
    dR, dv, dp, _, J = pre
    d = J @ db
    return dR @ Exp(d[:3]), dv + d[3:6], dp + d[6:]


def update(pre, db, gyro, acc, dt, limit=0.1):
    """The increments after the bias has moved by db from the one that pre
    was summed with, here zero. Sums again when the second order would be
    more than `limit` standard deviations of the velocity."""
    T = (len(gyro) - 1) * dt
    turn, push = np.linalg.norm(db[:3]) * T, np.linalg.norm(db[3:]) * T
    # |a| T is about |dv|, and the part of it across db is at most that
    second = np.linalg.norm(pre[1]) * turn**2 / 6 + push * turn / 2
    if second > limit * np.sqrt(np.trace(pre[3][3:6, 3:6])):
        return preintegrate(gyro, acc, dt, db)[:3]
    return correct(pre, db)


def predict(state, increments, T):
    R, v, p = state
    dR, dv, dp = increments
    return (R @ dR, v + GRAVITY * T + R @ dv,
            p + v * T + GRAVITY * T**2 / 2 + R @ dp)


def difference(one, two):
    """How far increments `one` are from `two`, as (..., 9) numbers."""
    turn = Log(np.swapaxes(two[0], -1, -2) @ one[0])
    return np.concatenate([turn, one[1] - two[1], one[2] - two[2]], -1)


def residual(start, end, increments, T):
    """What the states say about the increments, minus the increments."""
    (Ri, vi, pi), (Rj, vj, pj) = start, end
    seen = (Ri.T @ Rj, Ri.T @ (vj - vi - GRAVITY * T),
            Ri.T @ (pj - pi - vi * T - GRAVITY * T**2 / 2))
    return difference(seen, increments)


def flight(t):
    """True attitude, velocity, position, rate and specific force."""
    size, w = np.array([2.0, 1.5, 0.5]), np.array([0.7, 0.9, 1.3])
    s, c = np.sin(np.outer(t, w)), np.cos(np.outer(t, w))
    p, v, a = size * s, size * w * c, -size * w * w * s
    size, w = np.array([0.3, 0.2, 0.8]), np.array([1.1, 0.8, 0.5])
    s, c = np.sin(np.outer(t, w)), np.cos(np.outer(t, w))
    angle, rate = size * s, size * w * c
    x, y, z = np.eye(3)
    roll, pitch, yaw = angle.T[:, :, None]
    R_roll, R_pitch = Exp(roll * x), Exp(pitch * y)
    R = Exp(yaw * z) @ R_pitch @ R_roll
    omega = rate[:, :1] * x + rate[:, 1:2] * (y @ R_roll)
    omega += rate[:, 2:] * (z @ (R_pitch @ R_roll))
    return R, v, p, omega, ((a - GRAVITY)[:, None] @ R)[:, 0]


def interval(T=0.5, dt=0.005, start=1.0):
    """The true states at both keyframes and the perfect samples."""
    R, v, p, gyro, acc = flight(start + np.arange(round(T / dt) + 1) * dt)
    return (R[0], v[0], p[0]), (R[-1], v[-1], p[-1]), gyro, acc


def nees(e, P):
    return (e * np.linalg.solve(P, e[..., None])[..., 0]).sum(-1)


def test_three_samples_by_hand():
    gyro, acc = np.tile([0, 0, 0.5], (3, 1)), np.tile([2, 0, 9.81], (3, 1))
    dR, dv, dp, _, J = preintegrate(gyro, acc, 0.1)
    np.testing.assert_allclose(dv, [0.399250, 0.019979, 1.962], atol=1e-6)
    np.testing.assert_allclose(dp, [0.039963, 0.001249, 0.1962], atol=1e-6)
    np.testing.assert_allclose(Log(dR), [0, 0, 0.1], atol=1e-12)
    # a larger gyroscope bias about z: less turn, by T times the change
    assert np.isclose(J[2, 2], -0.2)
    np.testing.assert_allclose(0.01 * J[3:6, 2], [3e-5, -3.99e-4, 0],
                               atol=1e-6)


def test_prediction_reaches_the_truth():
    def error(dt):
        start, end, gyro, acc = interval(2.0, dt)
        out = predict(start, preintegrate(gyro, acc, dt)[:3], 2.0)
        return np.linalg.norm(difference(out, end))

    assert error(0.005) < 1e-4
    assert abs(error(0.01) / error(0.005) - 4) < 0.1


def test_bias_derivative():
    *_, gyro, acc = interval()
    bias, h = np.array([0.01, -0.02, 0.03, 0.1, 0.2, -0.1]), 1e-5
    J = preintegrate(gyro, acc, 0.005, bias)[4]
    for k in range(6):
        d = h * np.eye(6)[k]
        plus, minus = (preintegrate(gyro, acc, 0.005, b)
                       for b in (bias + d, bias - d))
        np.testing.assert_allclose(difference(plus, minus) / (2 * h),
                                   J[:, k], atol=1e-8)


def test_correction():
    *_, gyro, acc = interval()
    pre = preintegrate(gyro, acc, 0.005)

    def error(db):
        again = preintegrate(gyro, acc, 0.005, db)
        return difference(correct(pre, db), again)

    # what is left is second order in the gyroscope bias, in every block
    d = np.array([0.02, 0.01, -0.02, 0, 0, 0])
    for i in range(0, 9, 3):
        one, half = (np.linalg.norm(error(x)[i : i + 3])
                     for x in (d, d / 2))
        assert abs(one / half - 4) < 0.05
    # and nothing is left for the accelerometer, however large the change
    assert np.abs(error(np.array([0, 0, 0, 1.0, -1, 1]))).max() < 1e-13


def test_update_stays_inside_its_limit():
    *_, gyro, acc = interval()
    pre, rng = preintegrate(gyro, acc, 0.005), np.random.default_rng(1)
    s, kept = np.sqrt(np.trace(pre[3][3:6, 3:6])), 0
    for size in np.geomspace(0.001, 0.5, 100):
        d = rng.normal(size=3)
        db = np.r_[size * d / np.linalg.norm(d), rng.normal(0, 0.1, 3)]
        out = update(pre, db, gyro, acc, 0.005)
        again = preintegrate(gyro, acc, 0.005, db)
        assert np.linalg.norm(out[1] - again[1]) < 0.1 * s
        kept += np.any(out[1] != again[1])
    assert 0 < kept < 100  # both ways were taken


def test_covariance_against_draws():
    e, P = draws(2000)
    # chi-square with 9 degrees of freedom: mean 9, variance 18
    assert abs(nees(e, P).mean() - 9) < 3 * np.sqrt(18 / 2000)
    # each block by itself, so that errors cannot cancel
    for i in range(0, 9, 3):
        q = nees(e[:, i : i + 3], P[i : i + 3, i : i + 3]).mean()
        assert abs(q - 3) < 3 * np.sqrt(6 / 2000)


def test_residual():
    start, end, gyro, acc = interval(0.5, 0.0005)
    pre = preintegrate(gyro, acc, 0.0005)[:3]
    assert np.abs(residual(start, end, pre, 0.5)).max() < 1e-7
    # turn about gravity and move the whole world: no IMU can tell
    Z, d = Exp(np.array([0, 0, 1.0])), np.array([5.0, -3, 2])
    one, two = ((Z @ R, Z @ v, Z @ p + d) for R, v, p in (start, end))
    assert np.abs(residual(one, two, pre, 0.5)).max() < 1e-7
    # tilt it, and gravity is in the wrong place
    X = Exp(np.array([0.01, 0, 0]))
    one, two = ((X @ R, X @ v, X @ p) for R, v, p in (start, end))
    r = np.linalg.norm(residual(one, two, pre, 0.5)[3:6])
    assert np.isclose(r, 2 * np.sin(0.005) * 9.81 * 0.5)


def draws(n, T=0.5, dt=0.005):
    """Errors (n, 9) of n noisy preintegrations, and the covariance."""
    *_, gyro, acc = interval(T, dt)
    rng, s = np.random.default_rng(0), WHITE / np.sqrt(dt)
    noisy = [x + a * rng.normal(size=(n,) + x.shape)
             for x, a in zip((gyro, acc), s)]
    clean = preintegrate(gyro, acc, dt)
    return difference(preintegrate(*noisy, dt), clean), clean[3]


def main():
    e, P = draws(2000)
    print(f"mean NEES {nees(e, P).mean():.2f}, should be 9")
    print(f"density used per sample: {nees(e, P * 0.005).mean():.0f}")

    T, dt = 0.5, 0.005
    start, end, gyro, acc = interval(T, dt)
    pre = preintegrate(gyro, acc, dt)
    sigma = np.sqrt(np.trace(pre[3][3:6, 3:6]))
    u = np.array([1.0, 0, 0])
    across = np.linalg.norm(np.cross(u, acc.mean(0)))
    print("bias moved by  velocity error (mm/s)  predicted  in sigma"
          "  updated")
    for s in (0.01, 0.02, 0.04, 0.08, 0.16, 0.32):
        db = np.r_[s * u, 0, 0, 0]
        again = preintegrate(gyro, acc, dt, db)
        e = np.linalg.norm(difference(correct(pre, db), again)[3:6])
        new = update(pre, db, gyro, acc, dt)
        print(f"{s:7.2f} rad/s {1000 * e:17.3f}"
              f" {1000 * across * s**2 * T**3 / 6:14.3f} {e / sigma:9.2f}"
              f" {np.linalg.norm(new[1] - again[1]) / sigma:8.2f}")

    # gravity put into the sum, with an attitude that is 1 degree wrong
    R, v = Exp(np.radians([1.0, 0, 0])) @ start[0], start[1]
    dv = pre[1] + R.T @ GRAVITY * T
    print("velocity error (m/s)          gravity in the sum  in predict")
    for name, R in (("attitude 1 degree off", R), ("corrected", start[0])):
        inside = v + R @ dv - end[1]
        outside = predict((R, v, start[2]), pre[:3], T)[1] - end[1]
        print(f"{name:25} {np.linalg.norm(inside):22.5f}"
              f" {np.linalg.norm(outside):11.5f}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
