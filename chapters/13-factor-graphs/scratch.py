"""Chapter 13 from scratch: a small factor-graph library that solves by
eliminating one variable at a time. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def turn(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def prior(k, z, sigma):
    """A factor is a function of the poses x (n, 3). It returns its
    derivative by each pose it touches, {k: (3, 3)}, and its residual,
    both divided by the noise."""
    def factor(x):
        r = x[k] - z
        return {k: np.diag(1 / sigma)}, np.r_[r[:2], wrap(r[2])] / sigma
    return factor


def between(i, j, z, sigma):
    """Pose j was measured from pose i as z = (x, y, heading)."""
    def factor(x):
        Rt = turn(-x[i, 2])
        p = Rt @ (x[j] - x[i])[:2]
        r = np.r_[p - z[:2], wrap(x[j, 2] - x[i, 2] - z[2])]
        A, B = np.zeros((3, 3)), np.eye(3)
        A[:2], A[2, 2] = np.c_[-Rt, [p[1], -p[0]]], -1
        B[:2, :2] = Rt
        w = 1 / sigma[:, None]
        return {i: w * A, j: w * B}, r / sigma
    return factor


def eliminate(rows, order):
    """Least squares |J d + r|^2 one variable at a time. rows is a list
    of ({variable: block}, r). Returns, in the order of elimination,
    (v, blocks, y): R_vv d_v + sum of R_vs d_s = y."""
    net = []
    for v in order:
        mine = [f for f in rows if v in f[0]]
        rows = [f for f in rows if v not in f[0]]
        size = {k: B.shape[1] for J, _ in mine for k, B in J.items()}
        keys = [v] + sorted(set(size) - {v})
        M = np.vstack([np.column_stack(
            [J.get(k, np.zeros((len(r), size[k]))) for k in keys] + [-r])
            for J, r in mine])
        R, at = np.linalg.qr(M, "r"), size[v]
        cols = np.split(R[:, :-1], np.cumsum([size[k] for k in keys])[:-1],
                        axis=1)
        net.append((v, {k: C[:at] for k, C in zip(keys, cols)}, R[:at, -1]))
        if len(keys) > 1:
            # what the rows of v say about its neighbours: a new factor
            rest = {k: C[at:] for k, C in zip(keys[1:], cols[1:])}
            rows.append((rest, -R[at:, -1]))
    return net


def back_substitute(net):
    """The last variable depends on nothing, so begin there."""
    d = {}
    for v, R, y in reversed(net):
        y = y - sum(R[k] @ d[k] for k in R if k != v)
        d[v] = np.linalg.solve(R[v], y)
    return d


def fill(net):
    return sum(len(R) - 1 for _, R, _ in net)  # blocks off the diagonal


def by_degree(rows, pick=min):
    """An elimination order: next the variable with the fewest
    neighbours that are left, or with pick=max the most."""
    near = {k: set() for J, _ in rows for k in J}
    for J, _ in rows:
        for k in J:
            near[k] |= set(J) - {k}
    order = []
    while near:
        v = pick(near, key=lambda k: (len(near[k]), k))
        order.append(v)
        nb = near.pop(v)
        for k in nb:
            near[k] = (near[k] | nb) - {k, v}
    return order


def marginal(rows, v):
    """Covariance of v: eliminate it last, and its R is all there is."""
    order = [k for k in by_degree(rows) if k != v] + [v]
    R = np.linalg.inv(eliminate(rows, order)[-1][1][v])
    return R @ R.T


def optimise(x, factors, order, iters=20, tol=1e-9):
    """Gauss-Newton: linearise all, eliminate, step."""
    for _ in range(iters):
        d = back_substitute(eliminate([f(x) for f in factors], order))
        x = x + np.array([d[k] for k in range(len(x))])
        if max(np.abs(v).max() for v in d.values()) < tol:
            break
    return x


def add_factor(R, y, blocks, r):
    count = 0
    for m in range(len(r)):
        a = np.zeros(len(y))
        for k, B in blocks.items():
            a[3 * k : 3 * k + 3] = B[m]
        count += add_row(R, y, a, -r[m])
    return count


def fluid(x, factors, order, limit=0.1, rounds=20):
    """Gauss-Newton that linearises again only the factors of poses that
    have moved by more than limit since they were last linearised.
    Returns the poses and how many factors were linearised."""
    x, rows, count = x.copy(), [f(x) for f in factors], len(factors)
    for _ in range(rounds):
        d = back_substitute(eliminate(rows, order))
        d = np.array([d[k] for k in range(len(x))])
        moved = np.abs(d).max(1) > limit
        if not moved.any():
            break
        x[moved] += d[moved]
        for m, (J, _) in enumerate(rows):
            if any(moved[k] for k in J):
                rows[m] = factors[m](x)
                count += 1
    return x + d, count


def cost(x, factors):
    return 0.5 * sum(r @ r for _, r in (f(x) for f in factors))


def add_row(R, y, a, b):
    """Add one equation a d = b to the triangular system R d = y, in
    place, by Givens rotations. Returns how many it took."""
    a, count = a.copy(), 0
    for k in range(len(a)):
        if a[k] == 0:
            continue
        h = np.hypot(R[k, k], a[k])
        c, s = R[k, k] / h, a[k] / h
        R[k], a = c * R[k] + s * a, c * a - s * R[k]
        y[k], b = c * y[k] + s * b, c * b - s * y[k]
        a[k] = 0
        count += 1
    return count


def lawn(heading=0.03, seed=0, noise=1, lanes=8, n=12):
    """A robot mows a lawn, lane beside lane, and in every lane it
    recognises the places beside it. Returns the true poses, odometry
    factors, loop factors and dead reckoning."""
    rng = np.random.default_rng(seed)
    lane, u = np.divmod(np.arange(lanes * n), n)
    back = lane % 2 == 1
    X = np.c_[np.where(back, n - 1 - u, u), lane, np.pi * back]
    sigma = np.array([0.05, 0.05, heading])

    def measure(i, j):
        p = turn(-X[i, 2]) @ (X[j] - X[i])[:2]
        error = noise * rng.normal(size=3) * sigma
        return np.r_[p, X[j, 2] - X[i, 2]] + error

    zs = [measure(k, k + 1) for k in range(len(X) - 1)]
    x = [X[0]]
    for z in zs:
        x.append(x[-1] + np.r_[turn(x[-1][2]) @ z[:2], z[2]])
    odo = [between(k, k + 1, z, sigma) for k, z in enumerate(zs)]
    loops = []
    for k in range(n, len(X), 2):
        i = 2 * n * (k // n) - 1 - k  # the same column one lane back
        if k - i > 1:
            loops.append(between(i, k, measure(i, k), sigma))
    start = prior(0, X[0], np.array([0.01, 0.01, 0.01]))
    return X, [start] + odo, loops, np.array(x)


def scalar_graph(pairs):
    """Numbers instead of poses, with a prior on the first."""
    one = np.ones((1, 1))
    return [({0: one}, np.zeros(1))] + [
        ({i: -one, j: one}, np.zeros(1)) for i, j in pairs]


def dense(rows, n):
    """The whole Jacobian (m, 3 n) and residual, to check against."""
    J = np.zeros((3 * len(rows), 3 * n))
    for m, (blocks, _) in enumerate(rows):
        for k, B in blocks.items():
            J[3 * m : 3 * m + 3, 3 * k : 3 * k + 3] = B
    return J, np.concatenate([r for _, r in rows])


def test_four_poses_by_hand():
    rows = scalar_graph([(0, 1), (1, 2), (2, 3), (3, 1)])
    a, b = eliminate(rows, [0, 1, 2, 3]), eliminate(rows, [1, 0, 2, 3])
    assert fill(a) == 4 and fill(b) == 6
    # order B: a block between 0 and 2 that no factor put there
    np.testing.assert_allclose(b[1][1][2] / b[1][1][0], -0.2, atol=1e-12)
    for net in (a, b):
        R = np.array([[net[2][1][2][0, 0], net[2][1][3][0, 0]],
                      [0, net[3][1][3][0, 0]]])
        np.testing.assert_allclose(R.T @ R, [[1.6, -1.4], [-1.4, 1.6]])
    assert by_degree(rows) == [0, 1, 2, 3] and by_degree(rows, max)[0] == 1


def test_order_of_a_ring_by_hand():
    # without 0 its neighbours 2 and 3 are joined, so they still have two
    ring = scalar_graph([(0, 3), (3, 1), (1, 4), (4, 2), (2, 0)])
    assert by_degree(ring) == [0, 1, 2, 3, 4]


def test_derivatives_numerically():
    rng, h = np.random.default_rng(0), 1e-6
    x, s = rng.normal(size=(2, 3)), np.array([0.1, 0.2, 0.3])
    for f in (between(0, 1, rng.normal(size=3), s), prior(1, x[0], s)):
        for k, B in f(x)[0].items():
            for c in range(3):
                d = np.zeros((2, 3))
                d[k, c] = h
                N = (f(x + d)[1] - f(x - d)[1]) / (2 * h)
                np.testing.assert_allclose(B[:, c], N, atol=1e-7)
    # from a heading of 3 to one of -3 rad is a turn of 0.28 to the left
    x = np.array([[0, 0, 3.0], [0, 0, -3]])
    r = between(0, 1, np.array([0, 0, 2 * np.pi - 6]), s)(x)[1]
    np.testing.assert_allclose(r, 0, atol=1e-12)


def test_every_order_gives_the_same_step():
    X, odo, loops, x = lawn()
    rows, n = [f(x) for f in odo + loops], len(X)
    J, r = dense(rows, n)
    want = np.linalg.lstsq(J, -r, rcond=None)[0].reshape(n, 3)
    for order in (range(n), by_degree(rows),
                  np.random.default_rng(0).permutation(n)):
        d = back_substitute(net := eliminate(rows, order))
        d = np.array([d[k] for k in range(n)])
        np.testing.assert_allclose(d, want, atol=1e-8)
        # numpy's factor of the reordered H has the same blocks
        P = (3 * np.array(order)[:, None] + np.arange(3)).ravel()
        L = np.linalg.cholesky((J.T @ J)[np.ix_(P, P)]).reshape(n, 3, n, 3)
        assert fill(net) == (np.abs(L).max((1, 3)) > 1e-9).sum() - n


def test_marginal_is_a_block_of_the_inverse():
    X, odo, loops, x = lawn()
    rows = [f(x) for f in odo + loops]
    J = dense(rows, len(X))[0]
    C = np.linalg.inv(J.T @ J)
    for v in (0, 40, 95):
        at = slice(3 * v, 3 * v + 3)
        np.testing.assert_allclose(marginal(rows, v), C[at, at], atol=1e-11)


def test_one_factor_at_a_time_equals_all_at_once():
    X, odo, loops, x = lawn()
    rows, n = [f(x) for f in odo + loops], len(X)
    R, y = np.zeros((3 * n, 3 * n)), np.zeros(3 * n)
    for blocks, r in rows:
        add_factor(R, y, blocks, r)
    (J, r), tol = dense(rows, n), 1e-8 * R.max() ** 2
    np.testing.assert_allclose(R.T @ R, J.T @ J, atol=tol)
    np.testing.assert_allclose(R.T @ y, -J.T @ r, atol=tol)
    assert np.abs(np.tril(R, -1)).max() < 1e-12


def test_perfect_measurements_give_the_truth():
    X, odo, loops, x = lawn(noise=0)
    x[1:] += np.random.default_rng(1).normal(0, 0.1, (len(X) - 1, 3))
    for out in (optimise(x, odo + loops, range(len(X))),
                fluid(x, odo + loops, range(len(X)), limit=1e-9)[0]):
        out[:, 2] = wrap(out[:, 2] - X[:, 2])
        np.testing.assert_allclose(out, X * [1, 1, 0], atol=1e-9)


def main():
    X, odo, loops, x = lawn()
    n, rows = len(X), [f(x) for f in odo + loops]
    print(f"{n} poses, {len(loops)} loop closures, blocks in the factor")
    for name, order in (("pose order", range(n)),
                        ("fewest neighbours", by_degree(rows)),
                        ("most neighbours", by_degree(rows, max))):
        print(f"  {name:20}{fill(eliminate(rows, order)):5d}")
    print(f"  {'all there could be':20}{n * (n - 1) // 2:5d}")
    for name, use in (("odometry", rows[:n]), ("and loops", rows)):
        s = np.sqrt(np.diag(marginal(use, n - 1)))
        print(f"last pose, {name:9}: x {s[0]:.2f} m, y {s[1]:.2f} m, "
              f"heading {np.degrees(s[2]):.1f} deg")

    R, y, count = np.zeros((3 * n, 3 * n)), np.zeros(3 * n), ([], [])
    for J, r in sorted(rows, key=lambda f: max(f[0])):
        count[max(J) - min(J) > 1].append(add_factor(R, y, J, r))
    print(f"rotations for an odometry factor: {np.median(count[0]):.0f}, "
          f"for a loop: {min(count[1])} to {max(count[1])}")

    print("cost by noise per turn   linearised once, if moved, always")
    for heading in (0.003, 0.03, 0.1):
        c = []
        for seed in range(8):
            X, odo, loops, x = lawn(heading, seed)
            f = odo + loops
            order = by_degree([g(x) for g in f])
            y, count = fluid(x, f, order)
            c.append([cost(optimise(x, f, order, 1), f), cost(y, f),
                      cost(optimise(x, f, order), f), count / len(f)])
        m = np.median(c, 0)
        print(f"  {heading:5} rad{m[0]:29.1f}{m[1]:10.1f}{m[2]:8.1f}   "
              f"(if moved: {m[3]:.1f} times per factor)")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
