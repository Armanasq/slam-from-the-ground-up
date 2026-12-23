"""Chapter 23 from scratch: calibrate a differential-drive robot, then
fuse its wheels with GNSS fixes. Run it: python scratch.py"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

# what the robot really is, and what its software believes
TRUE = np.array([1.002, 0.999, 0.405])  # scale right, scale left, base (m)
BOOK = np.array([1.0, 1.0, 0.40])
SLIP = 0.001  # m per square root of a metre, random, each wheel
TAPE = 0.01  # m, reading the end position on the floor
ARM = np.array([0.8, 0.3])  # antenna in the body frame, m
FIX = 0.5  # m per axis
GYRO = 1e-4  # rad per step


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def steps(ticks, p):
    """(n, 3) chord and turn of every step: forward, left (zero) and
    turn, in the frame at the middle of the step. ticks (n, 2) are the
    metres that the right and the left encoder report."""
    right, left = ticks[:, 0] * p[0], ticks[:, 1] * p[1]
    turn = (right - left) / p[2]
    chord = (right + left) / 2 * np.sinc(turn / (2 * np.pi))
    return np.c_[chord, 0 * chord, turn]


def drive(d, start=(0, 0, 0)):
    """Poses (n + 1, 3) from the steps d (n, 3)."""
    a = start[2] + np.r_[0, np.cumsum(d[:, 2])]
    mid = a[:-1] + d[:, 2] / 2
    xy = np.cumsum((rot(mid) @ d[:, :2, None])[..., 0], 0)
    return np.c_[np.r_[[start[:2]], start[:2] + xy], a]


def encoders(motion, rng, noise=1.0):
    """What the encoders report while the robot makes the true steps
    motion (n, 2): metres forward and radians."""
    half = motion[:, 1] * TRUE[2] / 2
    s = np.c_[motion[:, 0] + half, motion[:, 0] - half]
    s = s + noise * SLIP * np.sqrt(np.abs(s)) * rng.normal(size=s.shape)
    return s / TRUE[:2]


def square(side, sign):
    """Four sides, with a turn on the spot after each: sign 1 is left."""
    line = np.tile([0.1, 0], (int(side / 0.1), 1))
    corner = np.tile([0, sign * np.pi / 40], (20, 1))
    return np.vstack([line, corner] * 4)


def end_cov(ticks, p):
    """Covariance (2, 2) of the end position, from the random slip of
    every step and the reading of the tape."""
    X, d = drive(steps(ticks, p)), np.abs(ticks)
    mid = (X[1:, 2] + X[:-1, 2]) / 2
    ahead = np.c_[np.cos(mid), np.sin(mid)] / 2
    # a turn at this step swings all the way that is left sideways
    rest = X[-1, :2] - (X[1:, :2] + X[:-1, :2]) / 2
    swing = np.c_[-rest[:, 1], rest[:, 0]] / p[2]
    C = TAPE**2 * np.eye(2)
    for wheel, G in ((0, ahead + swing), (1, ahead - swing)):
        C += SLIP**2 * (G * d[:, wheel, None]).T @ G
    return C


def calibrate(runs, p=BOOK):
    """runs is a list of (ticks, measured end position from the start).
    Returns the three parameters and their covariance."""
    p, h = p.copy(), 1e-6
    W = [np.linalg.inv(np.linalg.cholesky(end_cov(t, p))) for t, _ in runs]

    def res(q):
        return np.concatenate([w @ (drive(steps(t, q))[-1, :2] - z)
                               for w, (t, z) in zip(W, runs)])

    for _ in range(10):
        J = [(res(p + h * e) - res(p - h * e)) / (2 * h) for e in np.eye(3)]
        J = np.array(J).T
        p = p - np.linalg.pinv(J, rcond=1e-9) @ res(p)
    return p, np.linalg.pinv(J.T @ J, rcond=1e-14)


def graph(X, d, sd, at, z, arm):
    """Whitened residuals and Jacobian of all poses X (n, 3): the steps
    d (n - 1, 3) between them and the fixes z on the poses `at`."""
    n, m, mid = len(X), len(at), (X[1:, 2] + X[:-1, 2]) / 2
    RT, dX = rot(-mid), np.diff(X, axis=0)
    move = (RT @ dX[:, :2, None])[..., 0]
    r1 = (np.c_[move, dX[:, 2]] - d) / sd
    A = np.zeros((n - 1, 3, 6))  # pose k, then pose k + 1
    A[:, :2, :2], A[:, :2, 3:5] = -RT, RT
    A[:, :2, 2] = A[:, :2, 5] = 0.5 * np.c_[move[:, 1], -move[:, 0]]
    A[:, 2, 2], A[:, 2, 5] = -1, 1
    lever = (rot(X[at, 2]) @ arm[:, None])[..., 0]
    r2 = (X[at, :2] + lever - z) / FIX
    B = np.zeros((m, 2, 3))
    B[:, 0, 0] = B[:, 1, 1] = 1
    B[:, :, 2] = np.c_[-lever[:, 1], lever[:, 0]]
    J = sp.vstack([blocks(A / sd[:, :, None], np.arange(n - 1), 3 * n),
                   blocks(B / FIX, at, 3 * n)])
    return r1, r2, J


def blocks(A, first, width):
    """Sparse matrix from the blocks A (m, a, b); block i begins in the
    column of pose first[i]."""
    m, a, b = A.shape
    row = np.arange(m * a).reshape(m, a, 1) + np.zeros(b, int)
    col = 3 * first[:, None, None] + np.arange(b) + np.zeros((a, 1), int)
    at = row.ravel(), col.ravel()
    return sp.csr_matrix((A.ravel(), at), (m * a, width))


def shared(X, sd, at):
    """Jacobian of the same residuals in what all of them share: the two
    numbers of the lever arm and the bias of the gyro, rad per step."""
    A, B = np.zeros((*sd.shape, 3)), np.zeros((len(at), 2, 3))
    A[:, 2, 2], B[:, :, :2] = 1 / sd[:, 2], rot(X[at, 2]) / FIX
    return np.vstack([A.reshape(-1, 3), B.reshape(-1, 3)])


def fuse(d, sd, at, z, arm, start, doubt="", free=(), rounds=20):
    """All poses from the steps and the fixes. doubt names the sensors
    under a Cauchy kernel: "fixes", "wheels". free are the columns of
    `shared` to estimate too. Returns poses, residuals, (arm, bias)."""
    X, w1, w2 = drive(d, start), np.ones(len(d)), np.ones(len(at))
    s, free = np.r_[arm, 0.0], list(free)
    for k in range(rounds):
        r1, r2, J = graph(X, d - [0, 0, s[2]], sd, at, z, s[:2])
        J = sp.hstack([J, shared(X, sd, at)[:, free]]).tocsr()
        if k > 2 and "wheels" in doubt:
            w1 = 1 / (1 + (r1**2).sum(1) / 2.8**2)
        if k > 2 and "fixes" in doubt:
            w2 = 1 / (1 + (r2**2).sum(1) / 2.4**2)
        W = np.r_[np.repeat(w1, 3), np.repeat(w2, 2)]
        g = J.T @ (W * np.r_[r1.ravel(), r2.ravel()])
        e = spsolve((J.T @ sp.diags(W) @ J).tocsc(), g)
        X, s[free] = X - e[: X.size].reshape(-1, 3), s[free] - e[X.size :]
    return X, r2, s


def test_step_by_hand():
    # the step of the chapter: 1.000 m and 0.960 m, base 1.6 m
    end = drive(steps(np.array([[1, 0.96]]), np.array([1, 1, 1.6])))[-1]
    np.testing.assert_allclose(end, [0.979898, 0.012249, 0.025], atol=1e-6)


def test_calibration_without_noise():
    runs = tape(np.random.default_rng(0), 0)
    np.testing.assert_allclose(calibrate(runs)[0], TRUE, atol=1e-9)


def test_end_covariance_against_runs():
    rng, m = np.random.default_rng(0), square(4, 1)[:100]
    ends = [drive(steps(encoders(m, rng), TRUE))[-1, :2]
            for _ in range(2000)]
    C = end_cov(encoders(m, rng, 0), TRUE) - TAPE**2 * np.eye(2)
    np.testing.assert_allclose(np.cov(np.array(ends).T), C,
                               atol=0.1 * C.max())


def test_graph():
    rng = np.random.default_rng(0)
    X, d = rng.normal(size=(6, 3)), rng.normal(size=(5, 3))
    sd, at, z = np.full((5, 3), 0.7), np.array([1, 4]), np.ones((2, 2))

    def f(x):
        r1, r2, _ = graph(x.reshape(6, 3), d, sd, at, z, ARM)
        return np.r_[r1.ravel(), r2.ravel()]

    x, h = X.ravel(), 1e-6
    N = [(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(18)]
    J = graph(X, d, sd, at, z, ARM)[2].toarray()
    np.testing.assert_allclose(J, np.array(N).T, atol=1e-7)


def test_fusion_without_noise():
    # start 5 m away and turned by a radian; the antenna is on the left
    X = drive(np.insert(square(4, 1), 1, 0, 1), (3, 2, 1))
    at, arm = np.arange(0, len(X), 10), np.array([0, 0.5])
    z = X[at, :2] + 0.5 * np.c_[-np.sin(X[at, 2]), np.cos(X[at, 2])]
    d = np.insert(square(4, 1), 1, 0, 1)
    out = fuse(d, np.full(d.shape, 0.01), at, z, arm, (8, 2, 2))[0]
    np.testing.assert_allclose(out, X, atol=1e-8)
    # arm and gyro bias unknown: they come out of the same data
    out, _, s = fuse(d + [0, 0, 0.002], np.full(d.shape, 0.01), at, z,
                     0 * arm, (8, 2, 2), free=(0, 1, 2))
    np.testing.assert_allclose(out, X, atol=1e-8)
    np.testing.assert_allclose(s, [*arm, 0.002], atol=1e-8)


def tape(rng, noise=1.0, signs=(1, -1), line=True):
    """Five squares per sign and one straight line; at the end somebody
    measures with a tape where the robot stands."""
    runs = [square(4, s) for s in signs for _ in range(5)]
    runs += [np.tile([0.1, 0], (80, 1))] * line
    out = []
    for m in runs:
        end = drive(np.insert(m, 1, 0, 1))[-1, :2]
        out.append((encoders(m, rng, noise),
                    end + noise * rng.normal(0, TAPE, 2)))
    return out


def with_gyro(d, sd, turn):
    """Check the turn of the wheels against a gyro before it is used.
    turn (n,) are the turns of the gyro, with an unknown constant bias.
    Returns better steps, their deviations, and which steps slipped."""
    d, sd, turn = d.copy(), sd.copy(), turn - np.median(turn - d[:, 2])
    slipped = np.abs(turn - d[:, 2]) > 4 * np.hypot(sd[:, 2], GYRO)
    w = np.where(slipped, 0, GYRO**2 / (GYRO**2 + sd[:, 2] ** 2))
    d[:, 2] = (1 - w) * turn + w * d[:, 2]
    sd[:, 2] = GYRO * np.sqrt(1 - w)
    sd[slipped, 0] = 0.1  # the way is unknown too, up to a whole step
    return d, sd, slipped


def test_gyro_finds_the_slip():
    m = np.insert(square(4, 1), 1, 0, 1) + [0, 0, 0.01]
    bad, sd = m.copy(), np.full(m.shape, 0.01)
    bad[50:53, 2] += 0.2
    d, sd, slipped = with_gyro(bad, sd, m[:, 2] + 0.03)
    np.testing.assert_array_equal(np.flatnonzero(slipped), [50, 51, 52])
    np.testing.assert_allclose(d, m, atol=1e-9)
    # two readings of one angle: the weights add
    np.testing.assert_allclose(sd[0, 2] ** -2, 0.01**-2 + GYRO**-2)


def main():
    rng = np.random.default_rng(1)
    print("calibration          right    left     base     sd of each")
    for name, kw in (("squares only", dict(line=False)),
                     ("left, and line", dict(signs=(1,))),
                     ("both, and line", {})):
        p, C = calibrate(tape(rng, **kw))
        print(f"{name:14s}" + "%9.4f" * 3 % tuple(p) + "   "
              + "%8.4f" * 3 % tuple(np.sqrt(np.diag(C))))
    # 300 m on a road that bends both ways, a step every 0.1 m
    s = np.arange(3000) * 0.1
    motion = np.c_[0 * s + 0.1, 0.03 * np.sin(s / 9) + 0.001]
    X = drive(np.insert(motion, 1, 0, 1))
    ticks = encoders(motion, rng)
    for name, q in ("book", BOOK), ("calibrated", p):
        e = drive(steps(ticks, q))[-1] - X[-1]
        print(f"wheels, {name}: end {np.hypot(*e[:2]):.1f} m off, "
              f"heading {np.degrees(e[2]):.1f} deg")
    at = np.arange(0, 3001, 10)
    z = X[at, :2] + (rot(X[at, 2]) @ ARM[:, None])[..., 0]
    z = z + rng.normal(0, FIX, z.shape)

    d = steps(ticks, p)
    sd = np.tile([SLIP * np.sqrt(0.05), 1e-4, SLIP * np.sqrt(0.2) / p[2]],
                 (len(d), 1))

    def error(d, z, arm=ARM, doubt="", sd=sd, free=()):
        Y, r, s = fuse(d, sd, at, z, arm, X[0], doubt, free)
        e = np.sqrt(((Y - X)[:, :2] ** 2).sum(1).mean())
        return e, np.sqrt((r**2).mean()), *s[:2]

    text = "lever arm %-8s %.2f m, fix residual %.2f, arm (%.2f, %.2f)"
    print(text % ("known:", *error(d, z)))
    print(text % ("ignored:", *error(d, z, 0 * ARM)))
    print(text % ("found:", *error(d, z, 0 * ARM, free=(0, 1))))
    burst, slow, slip = z.copy(), z.copy(), ticks.copy()
    burst[140:160, 0] += 6
    slow[100:200, 0] += 6 * np.sin(np.arange(100) * np.pi / 100)
    slip[1500:1530, 0] *= 1.3
    doubts = "nobody", "fixes", "wheels", "fixes and wheels"
    print("rms error in m; doubt:" + "%9s" * 5
          % (*doubts[:3], "both", "gyro"))
    turn = motion[:, 1] + 0.001 + rng.normal(0, GYRO, len(d))
    for name, a, b in (("no fault", d, z), ("20 fixes 6 m off", d, burst),
                       ("slow bias to 6 m", d, slow),
                       ("wheel spins for 3 m", steps(slip, p), z)):
        e = [error(a, b, ARM, x)[0] for x in doubts]
        a, better, _ = with_gyro(a, sd, turn)
        e.append(error(a, b, ARM, "fixes", better, (2,))[0])
        print(f"{name:22s}" + "%9.2f" * 5 % tuple(e))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
