"""Chapter 04 from scratch: a Kalman filter, an extended one for a robot
that sees landmarks, and the two tests that tell whether a filter's
covariance is honest. Run it: python scratch.py"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

# the linear chain of the chapter: position and velocity, 0.1 s apart
F = np.array([[1, 0.1], [0, 1]])
Q = 0.5 * np.array([[0.1**3 / 3, 0.1**2 / 2], [0.1**2 / 2, 0.1]])
H, R = np.array([[1.0, 0]]), np.array([[0.04]])
X0, P0 = np.array([0.0, 1]), np.diag([1, 0.25])

# the robot: noise of speed (m/s), turn rate (rad/s), range (m), bearing
MOVE = np.diag([0.05, 0.01]) ** 2
SEE = np.diag([0.1, 0.02]) ** 2
MARKS = np.array([[0, -4], [14, 2], [9, 14], [-6, 10]])


def update(x, P, r, H, R):
    """Correct x and P with the innovation r = z - prediction. Returns the
    normalised innovation squared as well."""
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T
    A = np.eye(len(x), dtype=P.dtype) - K @ H
    P = A @ P @ A.T + K @ R @ K.T
    return x + K @ r, P, r @ np.linalg.solve(S, r)


def filter_chain(zs):
    """The Kalman filter on the linear chain. Returns the last x and P."""
    x, P = X0, P0
    for k, z in enumerate(zs):
        if k > 0:
            x, P = F @ x, F @ P @ F.T + Q
        x, P, _ = update(x, P, z - H @ x, H, R)
    return x, P


def batch_chain(zs):
    """All states of the chain at once, by least squares."""
    n = len(zs)
    A, b = [], []

    def add(blocks, value, cov):
        W = np.linalg.inv(np.linalg.cholesky(cov))
        row = np.zeros((len(cov), 2 * n))
        for k, B in blocks:
            row[:, 2 * k : 2 * k + 2] = B
        A.append(W @ row)
        b.append(W @ value)

    add([(0, np.eye(2))], X0, P0)
    for k, z in enumerate(zs):
        if k > 0:
            add([(k - 1, -F), (k, np.eye(2))], np.zeros(2), Q)
        add([(k, H)], z, R)
    A, b = np.vstack(A), np.concatenate(b)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    return x[-2:], np.linalg.inv(A.T @ A)[-2:, -2:]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def move(x, u):
    """Drive for one second. x is (x, y, heading), u is (speed, turn).
    Returns the new pose and the derivatives in x and in u."""
    c, s = np.cos(x[2]), np.sin(x[2])
    new = np.array([x[0] + u[0] * c, x[1] + u[0] * s, wrap(x[2] + u[1])])
    Fx = np.array([[1, 0, -u[0] * s], [0, 1, u[0] * c], [0, 0, 1]])
    return new, Fx, np.array([[c, 0], [s, 0], [0, 1]])


def see(x, mark):
    """Range and bearing of a landmark, and the derivative in x."""
    dx, dy = mark - x[:2]
    q = dx**2 + dy**2
    d = np.sqrt(q)
    z = np.array([d, wrap(np.arctan2(dy, dx) - x[2])])
    return z, np.array([[-dx / d, -dy / d, 0], [dy / q, -dx / q, -1]])


def band(dof, runs):
    """Where the mean of `runs` independent values lies in 95 % of cases,
    if each of them is chi-square with dof degrees of freedom."""
    return chi2.ppf([0.025, 0.975], dof * runs) / runs


def simulate(rng, scale=1.0, wrapped=True, gate=np.inf, slip=1.0):
    """100 s in a circle, one landmark per second. The filter uses MOVE *
    scale and skips a sighting whose NIS is above the gate. The robot
    really drives slip times as fast as the filter is told. Returns the
    position error, NEES, NIS and log det S of each step."""
    P = np.diag([0.2, 0.2, 0.05]) ** 2
    x, u = np.zeros(3), np.array([1.0, 0.15])
    true, out = rng.normal(x, np.sqrt(np.diag(P))), []
    for k in range(100):
        v = u * [slip, 1]
        true, _, _ = move(true, rng.normal(v, np.sqrt(np.diag(MOVE))))
        x, Fx, Fu = move(x, u)
        P = Fx @ P @ Fx.T + Fu @ (scale * MOVE) @ Fu.T
        mark = MARKS[k % len(MARKS)]
        z = rng.normal(see(true, mark)[0], np.sqrt(np.diag(SEE)))
        predicted, J = see(x, mark)
        r = z - predicted
        if wrapped:
            r[1] = wrap(r[1])
        S = J @ P @ J.T + SEE
        nis = r @ np.linalg.solve(S, r)
        if nis < gate:
            x, P, _ = update(x, P, r, J, SEE)
        e = true - x
        e[2] = wrap(e[2])
        nees = e @ np.linalg.solve(P, e)
        out.append([np.hypot(*e[:2]), nees, nis, np.log(np.linalg.det(S))])
    return np.array(out)


def learn_scale(drives=5, **options):
    """The scale of MOVE under which the innovations of some drives are
    most likely. The true path is not used."""

    def cost(exponent):
        total = 0
        for seed in range(100, 100 + drives):
            rng = np.random.default_rng(seed)
            out = simulate(rng, 10**exponent, **options)
            total += out[:, 2:].sum()  # NIS + log det S
        return total

    best = minimize_scalar(cost, bounds=(-3, 3), method="bounded")
    return 10**best.x


def test_update_is_bayes_rule():
    # prior times likelihood on a fine grid, with no filter formula
    x, P = np.array([1.0, -0.5]), np.array([[0.5, 0.2], [0.2, 0.3]])
    h, var, z = np.array([[1.0, 2]]), np.array([[0.4]]), np.array([0.8])
    axis = np.linspace(-6, 6, 301)
    X = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    d = X - x
    prior = np.exp(-0.5 * np.einsum("ni,ij,nj->n", d, np.linalg.inv(P), d))
    p = prior * np.exp(-0.5 * (z - X @ h[0]) ** 2 / var[0, 0])
    mean = p @ X / p.sum()
    cov = (X - mean).T @ ((X - mean) * p[:, None]) / p.sum()
    ours = update(x, P, z - h @ x, h, var)
    np.testing.assert_allclose(ours[0], mean, atol=1e-9)
    np.testing.assert_allclose(ours[1], cov, atol=1e-9)


def test_two_steps_by_hand():
    x, P = filter_chain(np.array([[0.2538], [0.29372]]))
    np.testing.assert_allclose(x, [0.3185, 0.9829], atol=1e-4)
    by_hand = [[0.02028, 0.01356], [0.01356, 0.2907]]
    np.testing.assert_allclose(P, by_hand, atol=5e-5)


def test_filter_equals_batch():
    zs = np.random.default_rng(0).normal(size=(60, 1))
    for ours, ref in zip(filter_chain(zs), batch_chain(zs)):
        np.testing.assert_allclose(ours, ref, atol=1e-10)


def test_covariance_survives_float32():
    # a very good measurement: the variance left is 1e-9, not zero
    f = np.float32
    P, h = np.array([[1, 0.9], [0.9, 1]], f), np.array([[1, 0]], f)
    P = update(np.zeros(2, f), P, np.zeros(1, f), h, f([[1e-9]]))[1]
    assert P.dtype == f
    np.testing.assert_allclose(P[0, 0], 1e-9, rtol=1e-5)
    assert np.linalg.eigvalsh(P)[0] > 0


def test_models():
    # at (1, 0), facing +y; the mark is 1 m to the left and 2 m ahead
    z, _ = see(np.array([1, 0, np.pi / 2]), np.array([0, 2]))
    np.testing.assert_allclose(z, [5**0.5, np.arctan(0.5)])
    x, u, h = np.array([1.0, 2, 0.7]), np.array([1.5, 0.3]), 1e-6

    def slope(f, at):
        E = h * np.eye(len(at))
        return np.transpose([(f(at + e) - f(at - e)) / (2 * h) for e in E])

    _, Fx, Fu = move(x, u)
    N = slope(lambda a: move(a, u)[0], x), slope(lambda a: move(x, a)[0], u)
    np.testing.assert_allclose(Fx, N[0], atol=1e-8)
    np.testing.assert_allclose(Fu, N[1], atol=1e-8)
    N = slope(lambda a: see(a, MARKS[1])[0], x)
    np.testing.assert_allclose(see(x, MARKS[1])[1], N, atol=1e-8)


def test_band_by_hand():
    # for two degrees of freedom the distribution is 1 - exp(-x / 2)
    by_hand = [-2 * np.log(0.975), -2 * np.log(0.025)]
    np.testing.assert_allclose(band(2, 1), by_hand)
    # a printed table has 3.247 and 20.48 for ten degrees of freedom
    np.testing.assert_allclose(5 * band(2, 5), [3.247, 20.48], atol=5e-3)


def test_learned_noise_is_the_true_one():
    # the drives are made with scale 1
    assert 0.7 < learn_scale() < 1.4


def table(rows, runs=50):
    """Each row is a name and the options of simulate. Returns the numbers
    of the last row."""
    bands = band(3, runs), band(2, runs)
    for name, options in rows:
        rng = np.random.default_rng(0)
        out = np.array([simulate(rng, **options) for _ in range(runs)])
        rms = np.sqrt((out[..., 0] ** 2).mean())
        print(f"{name:14} {rms:6.3f} m", end="")
        for k, (low, high) in enumerate(bands, 1):
            mean = out[..., k].mean(0)
            inside = ((mean > low) & (mean < high)).mean()
            print(f" {mean.mean():8.2f} {100 * inside:4.0f} %", end="")
        print()
    return out


def main():
    print("50 runs        position NEES (3)   in   NIS (2)   in")
    text = "95 % band               {:.2f}-{:.2f}       {:.2f}-{:.2f}"
    print(text.format(*band(3, 50), *band(2, 50)))
    out = table([
        ("right", {}),
        ("Q / 100", {"scale": 0.01}),
        ("Q * 100", {"scale": 100}),
        ("no wrap", {"wrapped": False}),
    ])
    spike = (out[..., 2] > 100).any(1)
    print(f"no wrap: NIS above 100 in {spike.sum()} of 50 runs")

    print("repaired")
    learned, gate = learn_scale(), chi2.ppf(0.999, 2)
    print(f"Q learned from innovations: {learned:.2f} of the true one")
    table([
        ("Q learned", {"scale": learned}),
        ("no wrap, gate", {"wrapped": False, "gate": gate}),
        ("Q / 100, gate", {"scale": 0.01, "gate": gate}),
    ])
    slip = {"slip": 1.1}
    learned = learn_scale(**slip)
    print(f"wheels slip by 10 %: Q learned is {learned:.1f} of the true")
    table([("slip", slip), ("slip, learned", {"scale": learned, **slip})])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
