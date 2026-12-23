"""Chapter 20 from scratch: the smallest visual-inertial estimator, one
camera and one IMU, and which directions of its state nobody measures.
Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])
WHITE = np.array([1.6968e-4, 2.0e-3])  # gyroscope, accelerometer
PIXEL = 1 / 450  # one pixel, as a tangent
BIAS = np.array([0.01, -0.02, 0.015, 0.05, -0.08, 0.06])


def skew(v):
    x, y, z = np.moveaxis(v, -1, 0)
    o = np.zeros_like(x)
    K = np.stack([o, -z, y, z, o, -x, -y, x, o], -1)
    return K.reshape(v.shape + (3,))


def Exp(v):
    a = np.maximum(np.linalg.norm(v, axis=-1), 1e-8)[..., None, None]
    K = skew(v)
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a**2 * K @ K


def Log(R):
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = max(np.linalg.norm(v) / 2, 1e-12)
    return np.arctan2(s, (np.trace(R) - 1) / 2) / s * v / 2


def preintegrate(gyro, acc, dt):
    """dR, dv, dp of one interval, their covariance and their derivative
    in the bias (gyro, acc), in the order rotation, velocity, position."""
    I, dR, dv, dp = np.eye(3), np.eye(3), np.zeros(3), np.zeros(3)
    P, J = np.zeros((9, 9)), np.zeros((9, 6))
    Q = np.diag(np.repeat(WHITE**2 / dt, 3))
    halves, last = Exp(gyro * dt / 2), len(gyro) - 1
    S, G = skew(acc), skew(gyro) / 2
    for k, a in enumerate(acc):
        # half a step before the stamp and half a step after it, but the
        # first sample has no "before" and the last one no "after"
        before, h = (halves[k], dt / 2) if k > 0 else (I, 0)
        after, h2 = (halves[k], dt / 2) if k < last else (I, 0)
        H, Rk = h + h2, dR @ before
        A, B = np.eye(9), np.zeros((9, 6))
        A[:3, :3], A[6:, 3:6] = (before @ after).T, I * H
        A[3:6, :3] = -Rk @ S[k] @ before.T * H
        # J_r of a small turn: the identity minus half its skew matrix
        B[:3, :3], B[3:6, 3:] = (I - G[k] * H) * H, Rk * H
        B[3:6, :3] = -Rk @ S[k] @ (I - G[k] * h) * h * H
        A[6:, :3], B[6:] = A[3:6, :3] * H / 2, B[3:6] * H / 2
        P, J = A @ P @ A.T + B @ Q @ B.T, A @ J - B
        dp = dp + dv * H + Rk @ a * H**2 / 2
        dv, dR = dv + Rk @ a * H, Rk @ after
    return dR, dv, dp, P, J


def imu_factor(xi, xj, b, pre, T):
    """Residual (9,) and its derivatives in the pose and velocity of both
    keyframes (9, 9) each and in the bias (9, 6)."""
    (Ri, pi, vi), (Rj, pj, vj) = xi, xj
    dR, dv, dp, _, J = pre
    d = J @ b
    v = Ri.T @ (vj - vi - GRAVITY * T)
    p = Ri.T @ (pj - pi - vi * T - GRAVITY * T**2 / 2)
    r = np.r_[Log((dR @ Exp(d[:3])).T @ Ri.T @ Rj),
              v - dv - d[3:6], p - dp - d[6:]]
    A, B, C, I = np.zeros((9, 9)), np.zeros((9, 9)), -J, np.eye(3)
    # exact where the rotation residual is zero, close enough elsewhere
    A[:3, :3], B[:3, :3] = -Rj.T @ Ri, I
    C[:3] = (I - skew(d[:3]) / 2) @ C[:3]
    A[3:6, :3], A[3:6, 6:], B[3:6, 6:] = skew(v), -Ri.T, Ri.T
    A[6:, :3], A[6:, 3:6], A[6:, 6:] = skew(p), -Ri.T, -Ri.T * T
    B[6:, 3:6] = Ri.T
    return r, A, B, C


def camera(R, p, X):
    """The camera looks along the body x axis. Returns the tangents (n, 2)
    and their derivatives in the pose (n, 2, 6) and the point (n, 2, 3)."""
    q = ((X - p)[:, None] @ R)[:, 0]
    D = np.zeros((len(q), 2, 3))
    D[:, 0, 1] = D[:, 1, 2] = 1 / q[:, 0]
    D[:, :, 0] = -q[:, 1:] / q[:, :1] ** 2
    by_point = D @ np.swapaxes(R, 1, 2)
    by_pose = np.concatenate([D @ skew(q), -by_point], 2)
    return q[:, 1:] / q[:, :1], by_pose, by_point


def linearise(x, data):
    """Whitened residuals and the dense Jacobian of the whole window. The
    columns are rotation, position, velocity per keyframe, bias, points."""
    (R, p, v, b, X), (pres, T, k, l, z) = x, data
    n, m = len(R), len(k)
    J = np.zeros((9 * (n - 1) + 2 * m, 9 * n + 6 + 3 * len(X)))
    r = np.zeros(len(J))
    for i, pre in enumerate(pres):
        W = np.linalg.inv(np.linalg.cholesky(pre[3]))
        xi, xj = ((R[j], p[j], v[j]) for j in (i, i + 1))
        e, A, B, C = imu_factor(xi, xj, b, pre, T)
        row, col = slice(9 * i, 9 * i + 9), 9 * i
        r[row], J[row, col : col + 9] = W @ e, W @ A
        J[row, col + 9 : col + 18], J[row, 9 * n : 9 * n + 6] = W @ B, W @ C
    h, P, L = camera(R[k], p[k], X[l])
    row = 9 * (n - 1) + np.arange(2 * m).reshape(m, 2, 1)
    r[row[:, :, 0]] = (h - z) / PIXEL
    J[row, 9 * k[:, None, None] + np.arange(6)] = P / PIXEL
    J[row, 9 * n + 6 + 3 * l[:, None, None] + np.arange(3)] = L / PIXEL
    return r, J


def plus(x, d):
    R, p, v, b, X = x
    n = len(R)
    s = d[: 9 * n].reshape(n, 9)
    return (R @ Exp(s[:, :3]), p + s[:, 3:6], v + s[:, 6:],
            b + d[9 * n : 9 * n + 6], X + d[9 * n + 6 :].reshape(-1, 3))


def solve(x, data, iters=100):
    """Levenberg-Marquardt. Nothing is held still: the damping decides
    where the window lies, and no measurement cares."""
    (r, J), mu = linearise(x, data), 1e-3
    for _ in range(iters):
        H = J.T @ J
        d = np.linalg.solve(H + mu * np.diag(np.diag(H)), -J.T @ r)
        new = plus(x, d)
        r_new, J_new = linearise(new, data)
        if r_new @ r_new < r @ r:
            done = r @ r - r_new @ r_new < 1e-9 * (r @ r)
            x, r, J, mu = new, r_new, J_new, max(mu / 10, 1e-9)
            if done:
                break
        else:
            mu *= 10
    return x, r, J


def flight(t, motion):
    """True attitude, position, velocity, rate and specific force. The
    camera turns in the same way in every motion."""
    o, x, y = 0 * t, t - 2, np.array([0.5, 0.2, 0.1])
    if motion == "swinging":
        w = np.array([1.7, 2.1, 1.3])
        s, c = np.sin(np.outer(t, w)), np.cos(np.outer(t, w))
        p, v, a = y * s, y * w * c, -y * w * w * s
    else:
        push = {"constant velocity": (o, o, o),
                "constant push": (o + 0.5, x / 2, x**2 / 4)}
        late = x.clip(0)  # it grows from the middle of the window on
        push["late push"] = late / 2, late**2 / 4, late**3 / 12
        a, v, p = (np.outer(q, [0, 1, 0]) for q in push[motion])
        v, p = v + y, p + np.outer(x, y)
    # yaw first, then a turn about the axis u of the body
    z, u = np.array([0, 0, 1.0]), np.array([0.6, 0.8, 0])
    R1 = Exp(np.outer(0.3 * np.sin(1.5 * t), z))
    R2 = Exp(np.outer(0.2 * np.sin(2.2 * t), u))
    rate = np.outer(0.45 * np.cos(1.5 * t), z)[:, None] @ R2
    rate = rate[:, 0] + np.outer(0.44 * np.cos(2.2 * t), u)
    R = R1 @ R2
    return R, p, v, rate, ((a - GRAVITY)[:, None] @ R)[:, 0]


def world(motion, noise=1.0, seed=0, T=0.4, n=11, dt=0.01):
    """The true state of n keyframes, and what the sensors deliver."""
    rng, m = np.random.default_rng(seed), round(T / dt)
    t = np.arange((n - 1) * m + 1) * dt
    R, p, v, gyro, acc = flight(t, motion)
    s = noise * WHITE / np.sqrt(dt)
    gyro = gyro + BIAS[:3] + s[0] * rng.normal(size=gyro.shape)
    acc = acc + BIAS[3:] + s[1] * rng.normal(size=acc.shape)
    pres = [preintegrate(gyro[i : i + m + 1], acc[i : i + m + 1], dt)
            for i in range(0, len(t) - 1, m)]
    R, p, v = R[::m], p[::m], v[::m]
    X = rng.uniform([6, -5, -4], [14, 5, 4], (40, 3))
    k, l = (a.ravel() for a in np.mgrid[:n, :40])
    z = camera(R[k], p[k], X[l])[0]
    seen = np.abs(z).max(1) < 0.8
    k, l, z = k[seen], l[seen], z[seen]
    z = z + noise * PIXEL * rng.normal(size=z.shape)
    return (R, p, v, BIAS, X), (pres, T, k, l, z)


def first_guess(truth, data):
    """The IMU alone, from a start that is 3 degrees and 0.3 m/s wrong,
    without biases. Every point lies 8 m along its first sighting."""
    pres, T, k, l, z = data
    R = [truth[0][0] @ Exp(np.radians([2, -2, 1]))]
    p, v = [truth[1][0]], [truth[2][0] + [0.2, -0.2, 0.1]]
    for dR, dv, dp, *_ in pres:
        p.append(p[-1] + v[-1] * T + GRAVITY * T**2 / 2 + R[-1] @ dp)
        v.append(v[-1] + GRAVITY * T + R[-1] @ dv)
        R.append(R[-1] @ dR)
    R, p, X = np.array(R), np.array(p), np.zeros((l.max() + 1, 3))
    for i in range(len(X)):
        j = np.flatnonzero(l == i)[0]
        X[i] = p[k[j]] + 8 * R[k[j]] @ np.r_[1, z[j]]
    return R, p, np.array(v), np.zeros(6), X


def errors(x, truth):
    """What does not depend on where the window lies: the path as seen
    from its first keyframe (m), tilt (degrees), scale, bias errors."""
    seen, true = ((p - p[0]) @ R[0] for R, p, *_ in (x, truth))
    path = np.sqrt(((seen - true) ** 2).sum(1).mean())
    up = (x[0][:, 2] * truth[0][:, 2]).sum(1).clip(-1, 1)
    scale = np.sqrt(np.var(x[1], 0).sum() / np.var(truth[1], 0).sum())
    return path, np.degrees(np.arccos(up)).max(), scale, x[3] - truth[3]


def zeros(J):
    """How many directions of the state change no measurement."""
    s = np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False)
    return int((s < 1e-12 * s[0]).sum())


def scale_sigma(x, J):
    """Relative standard deviation of the scale, free directions out."""
    size, n = np.linalg.norm(J, axis=0), len(x[1])
    _, s, V = np.linalg.svd(J / size, full_matrices=False)
    p = x[1] - x[1].mean(0)
    by_scale = np.zeros(J.shape[1])
    by_scale[: 9 * n].reshape(n, 9)[:, 3:6] = p / (p**2).sum()
    return np.linalg.norm((V @ (by_scale / size) / s)[:-4])


def move(x, shift=np.zeros(3), turn=np.zeros(3), scale=0.0):
    """The step that shifts, turns and stretches the whole window."""
    R, p, v, b, X = x
    per = np.hstack([turn @ R, np.cross(turn, p) + scale * p + shift,
                     np.cross(turn, v) + scale * v])
    X = np.cross(turn, X) + scale * X + shift
    return np.r_[per.ravel(), np.zeros(6), X.ravel()]


def test_three_samples_by_hand():
    gyro, acc = np.tile([0, 0, 0.5], (3, 1)), np.tile([2, 0, 9.81], (3, 1))
    dR, dv, dp, *_ = preintegrate(gyro, acc, 0.1)
    np.testing.assert_allclose(dv, [0.399250, 0.019979, 1.962], atol=1e-6)
    np.testing.assert_allclose(dp, [0.039963, 0.001249, 0.1962], atol=1e-6)
    np.testing.assert_allclose(Log(dR), [0, 0, 0.1], atol=1e-12)


def test_truth_fits_perfect_data():
    for motion in ("swinging", "constant velocity", "constant push",
                   "late push"):
        x, data = world(motion, noise=0)
        # steps of 10 ms and a first-order bias leave a tenth of a sigma
        assert np.abs(linearise(x, data)[0]).max() < 0.1


def test_jacobian():
    x, data = world("swinging", noise=0, n=3)
    J, h = linearise(x, data)[1], 1e-6
    for i in range(J.shape[1]):
        d = h * np.eye(J.shape[1])[i]
        N = linearise(plus(x, d), data)[0] - linearise(plus(x, -d), data)[0]
        np.testing.assert_allclose(N / (2 * h), J[:, i], rtol=0,
                                   atol=1e-4 * np.abs(J[:, i]).max())


def test_directions_nobody_measures():
    x, y, z = np.eye(3)
    always = [{"shift": x}, {"shift": y}, {"shift": z}, {"turn": z}]
    for motion, more in (
        ("swinging", []),
        ("constant velocity", [{"scale": 1.0}]),
        # a push of 0.5 m/s^2 along y looks like gravity turned about x
        ("constant push", [{"scale": 1.0, "turn": -0.5 / 9.81 * x}]),
    ):
        state, data = world(motion, noise=0)
        J = linearise(state, data)[1]
        for how in always + more:
            d = move(state, **how)
            assert np.linalg.norm(J @ d) < 1e-9 * np.linalg.norm(J * d)
        assert zeros(J) == len(always + more)
    # a tilt alone is seen
    d = move(state, turn=x)
    assert np.linalg.norm(J @ d) > 1e-3 * np.linalg.norm(J * d)


def test_noise_is_weighted_as_it_was_drawn():
    # at the truth the whitened residuals are standard normal numbers
    r = linearise(*world("swinging"))[0]
    for part in (r[:90], r[90:]):  # IMU, camera
        n = len(part)
        assert abs(part @ part - n) < 3 * np.sqrt(2 * n)


def test_solution_against_its_own_statistics():
    truth, data = world("swinging")
    x, r, J = solve(first_guess(truth, data), data)
    # chi-square: as many as there are rows more than measured directions
    n = J.shape[0] - J.shape[1] + 4
    assert abs(r @ r - n) < 3 * np.sqrt(2 * n)
    # and the bias within its covariance, 6 numbers: 99.9 % below 22.5
    size = np.linalg.norm(J, axis=0)
    C = np.linalg.pinv(J / size, rcond=1e-12) / size[:, None]
    C = (C @ C.T)[99:105, 99:105]
    e = x[3] - truth[3]
    assert e @ np.linalg.solve(C, e) < 22.5


def test_scale_sigma_against_draws():
    # one step from the truth in each of 60 worlds, errors in sigmas
    e = []
    for seed in range(60):
        truth, data = world(("swinging", "late push")[seed % 2], seed=seed)
        r, J = linearise(truth, data)
        size = np.linalg.norm(J, axis=0)
        d = np.linalg.lstsq(J / size, -r, rcond=1e-12)[0] / size
        scale = errors(plus(truth, d), truth)[2]
        e.append((scale - 1) / scale_sigma(truth, J))
    assert abs(np.std(e) - 1) < 3 / np.sqrt(2 * 60)


def main():
    truth, data = world("swinging")
    path, tilt, scale, _ = errors(first_guess(truth, data), truth)
    print(f"IMU alone, 4 s: path {path:.2f} m, tilt {tilt:.1f} degrees")
    print("motion, start            zeros  cost/n  path (m)  tilt  scale"
          "  sigma")
    for motion, start in (
        ("swinging", "guess"),
        ("constant velocity", "guess"), ("constant velocity", "truth"),
        ("constant push", "guess"), ("constant push", "truth"),
        ("late push", "guess"), ("late push", "truth"),
    ):
        free = zeros(linearise(*world(motion, noise=0))[1])
        truth, data = world(motion)
        x = first_guess(truth, data) if start == "guess" else truth
        x, r, J = solve(x, data)
        path, tilt, scale, bias = errors(x, truth)
        n = J.shape[0] - J.shape[1] + free
        print(f"{motion:17}, {start:5} {free:5} {r @ r / n:7.2f}"
              f" {path:9.3f} {tilt:5.1f} {scale:6.2f}"
              f" {scale_sigma(x, J):6.3f}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
