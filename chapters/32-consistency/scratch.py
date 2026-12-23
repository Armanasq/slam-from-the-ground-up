"""Chapter 32 from scratch: a consistency test and what it can detect, then
an EKF-SLAM that learns its heading from nothing, and the repair.
Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.stats import chi2

PRIOR = np.array([0.2, 0.2, np.radians(5)])  # start: x, y (m), heading
ODOMETRY = np.array([0.05, 0.05, np.radians(1)])  # per step
SENSOR = np.array([0.1, np.radians(1)])  # range (m), bearing
STEP = np.array([0.5, 0, 0.25])  # drives a circle of 2 m radius
MARKS = np.array([[6.0, 1], [2, 7], [-5, 4], [-3, -5], [4, -4]])


def nees(E, P):
    """Squared length of errors E (n, d) under covariances P (n, d, d)."""
    return (E * np.linalg.solve(P, E[..., None])[..., 0]).sum(-1)


def band(n, d, p=0.95):
    """Where the mean of n independent values lies with probability p."""
    return chi2.ppf([(1 - p) / 2, (1 + p) / 2], n * d) / n


def detectable(n, d, p=0.95, power=0.8):
    """The errors in variance that leave the band with this probability:
    true over reported at least the first, or at most the second."""
    lo, hi = chi2.ppf([(1 - p) / 2, (1 + p) / 2], n * d)
    return hi / chi2.ppf(1 - power, n * d), lo / chi2.ppf(power, n * d)


def runs_needed(factor, d):
    """The fewest runs that find this factor in four of five tries."""
    n = 1
    while detectable(n, d)[0] > factor:
        n += 1
    return n


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def move(x, u):
    """Poses x (n, 3) followed by odometry u (n, 3)."""
    c, s = np.cos(x[:, 2]), np.sin(x[:, 2])
    dx, dy = c * u[:, 0] - s * u[:, 1], s * u[:, 0] + c * u[:, 1]
    return np.c_[x[:, 0] + dx, x[:, 1] + dy, wrap(x[:, 2] + u[:, 2])]


def move_jacobians(a, b, size):
    """Derivatives of the move from a to b in the state and in u."""
    F = np.tile(np.eye(size), (len(a), 1, 1))
    F[:, 0, 2], F[:, 1, 2] = a[:, 1] - b[:, 1], b[:, 0] - a[:, 0]
    G = np.zeros((len(a), size, 3))
    c, s = np.cos(a[:, 2]), np.sin(a[:, 2])
    G[:, 0, 0], G[:, 0, 1], G[:, 1, 0], G[:, 1, 1] = c, -s, s, c
    G[:, 2, 2] = 1
    return F, G


def observe(x, l):
    """Ranges and bearings (n, 2 m) of landmarks l (n, m, 2)."""
    d = l - x[:, None, :2]
    bearing = wrap(np.arctan2(d[..., 1], d[..., 0]) - x[:, 2:])
    return np.stack([np.hypot(*d.T).T, bearing], -1).reshape(len(x), -1)


def look(state):
    """The same from whole states: a pose, then the landmarks."""
    n = len(state)
    return observe(state[:, :3], state[:, 3:].reshape(n, -1, 2))


def observe_jacobian(x, l):
    """(n, 2 m, 3 + 2 m) derivatives in the pose and all landmarks."""
    n, m, _ = l.shape
    H = np.zeros((n, 2 * m, 3 + 2 * m))
    for j in range(m):
        dx, dy = (l[:, j] - x[:, :2]).T
        r = np.hypot(dx, dy)
        D = np.stack([dx / r, dy / r, -dy / r**2, dx / r**2], -1)
        D = D.reshape(n, 2, 2)
        H[:, 2 * j : 2 * j + 2, :2] = -D
        H[:, 2 * j : 2 * j + 2, 3 + 2 * j : 5 + 2 * j] = D
        H[:, 2 * j + 1, 2] = -1
    return H


def start(x, l, z, P0, R):
    """Covariance of pose and landmarks after the first look z: each
    landmark is solved for, l = H_l^-1 (z - H_x x)."""
    H = observe_jacobian(x, l)
    A = -np.linalg.solve(H[:, :, 3:], H[:, :, :3])
    B = np.linalg.inv(H[:, :, 3:])
    AT, BT = A.swapaxes(1, 2), B.swapaxes(1, 2)
    P = np.empty((len(x), H.shape[2], H.shape[2]))
    P[:, :3, :3], P[:, 3:, :3], P[:, :3, 3:] = P0, A @ P0, P0 @ AT
    P[:, 3:, 3:] = A @ P0 @ AT + B @ R @ BT
    return P


def slam(points, runs=200, steps=100, seed=0, noise=1.0, uses=1):
    """EKF-SLAM in `runs` worlds at once, all landmarks always in sight.
    points: where the derivatives are taken, "latest", "first" or "true".
    uses: how often each measurement is used. Returns the true states, the
    estimates, P, the last H, the observability matrix of the first world,
    and the mean NIS of each use."""
    rng = np.random.default_rng(seed)
    n, size = runs, 3 + MARKS.size
    P0, Q = (np.diag((noise * s) ** 2) for s in (PRIOR, ODOMETRY))
    s = noise * np.tile(SENSOR, len(MARKS))
    R = np.diag(s**2)
    marks = np.tile(MARKS, (n, 1, 1))
    x = noise * PRIOR * rng.normal(size=(n, 3))
    z = observe(x, marks) + s * rng.normal(size=(n, len(s)))
    mu = np.zeros((n, size))
    r, b = z[:, ::2], z[:, 1::2]
    first = np.stack([r * np.cos(b), r * np.sin(b)], -1)
    mu[:, 3:] = first.reshape(n, -1)
    at = (x, marks) if points == "true" else (mu[:, :3], first)
    P = start(*at, z, P0, R)
    before, Phi, M, nis = mu[:, :3].copy(), np.eye(size), [], []
    for _ in range(steps):
        u = STEP + noise * ODOMETRY * rng.normal(size=(n, 3))
        x_old, x = x, move(x, np.tile(STEP, (n, 1)))
        old = mu[:, :3].copy()
        mu[:, :3] = move(old, u)
        new = mu[:, :3].copy()
        a, b = {"true": (x_old, x), "latest": (old, new),
                "first": (before, new)}[points]
        before = new
        F, G = move_jacobians(a, b, size)
        P = F @ P @ F.swapaxes(1, 2) + G @ Q @ G.swapaxes(1, 2)
        z = observe(x, marks) + s * rng.normal(size=(n, len(s)))
        l = {"true": marks, "latest": mu[:, 3:].reshape(n, -1, 2),
             "first": first}[points]
        H = observe_jacobian(b, l)
        HT = H.swapaxes(1, 2)
        for _ in range(uses):
            nu = z - look(mu)
            nu[:, 1::2] = wrap(nu[:, 1::2])
            nis.append(nees(nu, H @ P @ HT + R).mean())
            K = np.linalg.solve(H @ P @ HT + R, H @ P).swapaxes(1, 2)
            mu = mu + (K @ nu[..., None])[..., 0]
            P = P - K @ H @ P
            P = (P + P.swapaxes(1, 2)) / 2
        mu[:, 2] = wrap(mu[:, 2])
        Phi = F[0] @ Phi
        M.append(H[0] @ Phi)
    nis = np.reshape(nis, (steps, uses)).mean(0)
    return np.c_[x, marks.reshape(n, -1)], mu, P, H, np.concatenate(M), nis


def pose_nees(truth, mu, P):
    """NEES (runs,) of the last pose, in the world frame."""
    e = (mu - truth)[:, :3]
    e[:, 2] = wrap(e[:, 2])
    return nees(e, P[:, :3, :3])


def view_nees(truth, mu, P, H):
    """The same for what the robot sees: the ranges and bearings of all
    landmarks from its last pose, whose derivatives are H."""
    e = look(mu) - look(truth)
    e[:, 1::2] = wrap(e[:, 1::2])
    return nees(e, H @ P @ H.swapaxes(1, 2))


def test_nees_and_band_by_hand():
    P = np.array([[[0.04, 0.02], [0.02, 0.09]]])
    E = np.array([[0.3, -0.15], [-0.1, -0.2], [0.1, 0.1]])
    np.testing.assert_allclose(nees(E, P), [3.375, 0.53125, 0.28125])
    x = 3 * band(3, 2)  # chi-square with 6 degrees, in closed form
    F = 1 - np.exp(-x / 2) * (1 + x / 2 + x**2 / 8)
    np.testing.assert_allclose(F, [0.025, 0.975])


def test_detectable_by_drawing():
    rng = np.random.default_rng(0)
    for factor in detectable(8, 3):
        draws = factor * rng.chisquare(3, (100000, 8)).mean(1)
        lo, hi = band(8, 3)
        assert abs(np.mean((draws < lo) | (draws > hi)) - 0.8) < 0.006


def test_runs_needed_from_the_text():
    # 32 runs of three numbers find a factor of 1.48, and 31 do not
    assert runs_needed(detectable(32, 3)[0] + 1e-9, 3) == 32
    assert abs(detectable(32, 3)[0] - 1.48) < 0.005


def test_jacobians():
    x, l = np.array([[0.3, -0.2, 0.4]]), MARKS[None]
    v, u = np.c_[x, l.reshape(1, -1)], STEP[None]

    def slope(f, v):
        d = 1e-6 * np.eye(v.size)
        return (f(v + d) - f(v - d)).T / 2e-6

    H = observe_jacobian(x, l)[0]
    np.testing.assert_allclose(H, slope(look, v), atol=1e-8)
    F, G = move_jacobians(x, move(x, u), 3)
    Fn = slope(lambda x: move(x, np.tile(u, (3, 1))), x)
    Gn = slope(lambda u: move(np.tile(x, (3, 1)), u), u)
    np.testing.assert_allclose(F[0], Fn, atol=1e-8)
    np.testing.assert_allclose(G[0], Gn, atol=1e-8)


def test_small_noise_is_consistent():
    # with a twentieth of the noise the models are straight lines
    for points in ("latest", "first", "true"):
        truth, mu, P, *_ = slam(points, 400, 20, noise=0.05)
        lo, hi = band(400, truth.shape[1], 0.999)
        assert lo < nees(mu - truth, P).mean() < hi
        # no sensor here measures the heading of the whole world
        assert np.all(P[:, 2, 2] > (0.05 * PRIOR[2]) ** 2)


def test_directions_nobody_sees():
    shift, turn = np.zeros((2, 3 + MARKS.size)), np.zeros(3 + MARKS.size)
    shift[0, 0] = shift[0, 3::2] = shift[1, 1] = shift[1, 4::2] = 1
    turn[2], turn[3::2], turn[4::2] = 1, -MARKS[:, 1], MARKS[:, 0]
    for points, free in [("true", 3), ("latest", 2), ("first", 3)]:
        M = slam(points, 1, 20, noise=1e-5)[4]
        np.testing.assert_allclose(M @ np.c_[shift.T, turn], 0, atol=1e-3)
        s = np.linalg.svd(slam(points, 1, 20)[4], compute_uv=False)
        assert np.sum(s < 1e-12 * s[0]) == free


def main():
    print("200 worlds, 100 steps   free  heading sigma  NEES pose  view")
    kept = {}
    for points in ("true", "latest", "first"):
        truth, mu, P, H, M, nis = slam(points)
        s = np.linalg.svd(M, compute_uv=False)
        sigma = np.degrees(np.sqrt(np.median(P[:, 2, 2])))
        kept[points] = pose_nees(truth, mu, P)
        once = nis
        print(f"derivatives at {points:6s}   {np.sum(s < 1e-12 * s[0])}",
              f"{sigma:11.1f} deg {kept[points].mean():10.1f}",
              f"{view_nees(truth, mu, P, H).mean():6.1f}")
    truth, mu, P, H, _, twice = slam("first", uses=2)
    print("every measurement twice           ",
          f"{pose_nees(truth, mu, P).mean():12.1f}",
          f"{view_nees(truth, mu, P, H).mean():6.1f}")
    (a, b), (c, d) = band(200, 3), band(200, 10)
    print(f"95 % band: pose {a:.1f} to {b:.1f}, view {c:.1f} to {d:.1f}")
    for n in (3, 10, 20):
        means = kept["latest"][: 200 // n * n].reshape(-1, n).mean(1)
        lo, hi = band(n, 3)
        miss = np.mean((means > lo) & (means < hi))
        print(f"{n:3d} runs see a factor of {detectable(n, 3)[0]:.1f};",
              f"the EKF passes in {100 * miss:.0f} % of {len(means)} tries")
    print("NIS, no truth needed, 10 expected:",
          f"once {once[0]:.1f}, twice {twice[0]:.1f}, {twice[1]:.1f}")
    for factor in (3, 1.5, 1.2):
        n = runs_needed(factor, 3)
        print(f"a factor of {factor} in the pose needs {n} runs")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
