"""Chapter 05 from scratch: a nonlinear least-squares solver, then a
robust 2-D pose graph on top of it. Run it: python scratch.py"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def numeric_jacobian(f, x, plus, n, h=1e-6):
    """Central differences of f(plus(x, d)) in the n numbers of d."""
    J = []
    for k in range(n):
        d = np.zeros(n)
        d[k] = h
        J.append((f(plus(x, d)) - f(plus(x, -d))) / (2 * h))
    return np.column_stack(J)


def gn_step(r, J):
    """The step that minimises |r + J d|^2."""
    H, g = J.T @ J, J.T @ r
    if sp.issparse(H):
        return spsolve(H.tocsc(), -g)
    return np.linalg.solve(H, -g)


def levenberg(fun, x, plus, mu=1e-3, iters=100, tol=1e-10):
    """Minimise |r|^2 / 2. fun(x) returns r and a sparse J, plus(x, d)
    applies a step. Returns x and the cost after every accepted step."""
    r, J = fun(x)
    costs = [0.5 * r @ r]
    for _ in range(iters):
        H, g = (J.T @ J).tocsc(), J.T @ r
        d = spsolve(H + mu * sp.diags(H.diagonal()), -g)
        x_new = plus(x, d)
        r_new, J_new = fun(x_new)
        cost = 0.5 * r_new @ r_new
        # "not better" is also true when the cost is nan
        if not cost < costs[-1]:
            mu *= 10
            if np.abs(d).max() < tol or mu > 1e12:
                break
            continue
        x, r, J, mu = x_new, r_new, J_new, mu / 10
        costs.append(cost)
        if np.abs(d).max() < tol:
            break
    return x, costs


def wrap(a):
    """An angle, or many, to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(a):
    """(n,) angles to (n, 2, 2) rotations."""
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def between(Xi, Xj):
    """Pose j seen from pose i, for (n, 3) arrays of (x, y, heading)."""
    t = (rot(-Xi[:, 2]) @ (Xj - Xi)[:, :2, None])[..., 0]
    return np.column_stack([t, wrap(Xj[:, 2] - Xi[:, 2])])


def blocks(X, I, J, Z):
    """Residuals (m, 3) of the edges I -> J with measurements Z, and
    their derivatives (m, 3, 3) in pose i and in pose j."""
    p = between(X[I], X[J])
    r = p - Z
    r[:, 2] = wrap(r[:, 2])
    A = np.zeros((len(I), 3, 3))
    B = np.zeros_like(A)
    A[:, :2, :2] = -rot(-X[I, 2])
    # turning pose i to the left moves everything it sees to the right
    A[:, 0, 2], A[:, 1, 2] = p[:, 1], -p[:, 0]
    A[:, 2, 2] = -1
    B[:, :2, :2] = rot(-X[I, 2])
    B[:, 2, 2] = 1
    return r, A, B


def assemble(A, B, I, J, n):
    """Sparse (3 m, 3 n) Jacobian from the blocks of m edges."""
    m = len(I)
    row = np.arange(3 * m).reshape(m, 3, 1).repeat(3, 2)
    col = np.arange(3)[None, None].repeat(m, 0).repeat(3, 1)
    ci, cj = (col + 3 * k[:, None, None] for k in (I, J))
    data = np.r_[A.ravel(), B.ravel()]
    where = np.r_[row.ravel(), row.ravel()], np.r_[ci.ravel(), cj.ravel()]
    return sp.csr_matrix((data, where), shape=(3 * m, 3 * n))


def solve_graph(X, I, J, Z, sigma, weight=None, rounds=1):
    """Pose graph with pose 0 held still. weight(u) maps the size of each
    edge's whitened residual to a weight in (0, 1], refreshed per round."""
    X = X.copy()
    w = np.ones(len(I))

    def fun(X):
        r, A, B = blocks(X, I, J, Z)
        s = np.sqrt(w)[:, None] / sigma
        A, B = A * s[..., None], B * s[..., None]
        return (r * s).ravel(), assemble(A, B, I, J, len(X))[:, 3:]

    def plus(X, d):
        X = X.copy()
        X[1:] += d.reshape(-1, 3)
        X[:, 2] = wrap(X[:, 2])
        return X

    for _ in range(rounds):
        if weight is not None:
            r = blocks(X, I, J, Z)[0] / sigma
            w[:] = weight(np.linalg.norm(r, axis=1))
        X, _ = levenberg(fun, X, plus)
    return X, w


def solve_biased(X, I, J, Z, sigma, weight=None, rounds=1):
    """solve_graph with one more unknown: the angle b that every odometry
    edge (J = I + 1) turns too far. Returns poses, b and weights."""
    odo = (J == I + 1) * 1.0
    w = np.ones(len(I))

    def fun(x):
        # the measured turn is the true one plus b
        r, A, B = blocks(x[0], I, J, Z)
        r[:, 2] = wrap(r[:, 2] + x[1] * odo)
        s = np.sqrt(w)[:, None] / sigma
        poses = assemble(A * s[..., None], B * s[..., None], I, J, len(X))
        column = np.zeros_like(r)
        column[:, 2] = odo * s[:, 2]
        column = sp.csr_matrix(column.reshape(-1, 1))
        return (r * s).ravel(), sp.hstack([poses[:, 3:], column]).tocsr()

    def plus(x, d):
        Y = x[0].copy()
        Y[1:] += d[:-1].reshape(-1, 3)
        Y[:, 2] = wrap(Y[:, 2])
        return Y, x[1] + d[-1]

    x = X, 0.0
    for _ in range(rounds):
        if weight is not None:
            w[:] = 1  # look at the residuals without the old weights
            w[:] = weight(np.linalg.norm(fun(x)[0].reshape(-1, 3), axis=1))
        x, _ = levenberg(fun, x, plus)
    return *x, w


def cauchy(u, c=2.8):
    return 1 / (1 + (u / c) ** 2)


def curve(p, x=np.array([0.0, 1, 2]), y=np.array([1.0, 2.7, 7.4])):
    """Residuals and Jacobian of y = exp(a x + b)."""
    e = np.exp(p[0] * x + p[1])
    return e - y, sp.csr_matrix(e[:, None] * np.c_[x, np.ones(3)])


def loop(n=60, seed=0):
    """A robot drives a circle twice. Returns the true poses and noisy
    edges: odometry, and one loop closure for every fifth pose."""
    a = np.arange(2 * n) * 2 * np.pi / n
    X = np.c_[10 * np.sin(a), 10 - 10 * np.cos(a), wrap(a)]
    I = np.r_[np.arange(2 * n - 1), np.arange(0, n, 5)]
    J = np.r_[np.arange(1, 2 * n), np.arange(0, n, 5) + n]
    sigma = np.array([0.05, 0.05, 0.01])
    noise = np.random.default_rng(seed).normal(size=(len(I), 3)) * sigma
    return X, I, J, between(X[I], X[J]) + noise, sigma


def chain(Z):
    """Dead reckoning: put odometry measurements one after another."""
    X = np.zeros((len(Z) + 1, 3))
    for k, z in enumerate(Z):
        X[k + 1, :2] = X[k, :2] + rot(X[k, 2]) @ z[:2]
        X[k + 1, 2] = wrap(X[k, 2] + z[2])
    return X


def test_step_by_hand():
    r, J = curve(np.zeros(2))
    np.testing.assert_allclose(gn_step(r, J), [3.2, -0.5])


def test_curve_against_scipy():
    from scipy.optimize import least_squares

    ours, costs = levenberg(curve, np.zeros(2), np.add)
    ref = least_squares(lambda p: curve(p)[0], [1, 0], xtol=1e-15)
    np.testing.assert_allclose(ours, ref.x, atol=1e-7)
    assert np.all(np.diff(costs) < 0)


def test_edge_by_hand():
    # i stands at (1, 0) and looks along +y; j is 2 m ahead, 1 m left
    X = np.array([[1, 0, np.pi / 2], [0, 2, np.pi]])
    np.testing.assert_allclose(between(X[:1], X[1:])[0], [2, 1, np.pi / 2])


def test_jacobian_of_edges():
    X, I, J, Z, _ = loop()
    _, A, B = blocks(X, I, J, Z)
    exact = assemble(A, B, I, J, len(X)).toarray()

    def f(d):
        return blocks(X + d.reshape(-1, 3), I, J, Z)[0].ravel()

    zero = np.zeros(X.size)
    N = numeric_jacobian(f, zero, np.add, X.size)
    np.testing.assert_allclose(exact, N, atol=1e-7)
    # nothing in the edges says where the map lies: 3 free directions
    s = np.linalg.svd(exact, compute_uv=False)
    assert s[-3] < 1e-10 < 1e-3 < s[-4]


def test_perfect_edges_give_the_truth():
    X, I, J, _, sigma = loop()
    start = X + np.random.default_rng(1).normal(0, 0.2, X.shape)
    start[0] = X[0]
    out, _ = solve_graph(start, I, J, between(X[I], X[J]), sigma)
    np.testing.assert_allclose(out[:, :2], X[:, :2], atol=1e-8)


def test_bias_is_found():
    X, I, J, _, sigma = loop()
    Z = between(X[I], X[J])
    Z[J == I + 1, 2] += 0.03
    start = chain(Z[: len(X) - 1])
    out, b, _ = solve_biased(start, I, J, Z, sigma)
    np.testing.assert_allclose(b, 0.03, atol=1e-9)
    np.testing.assert_allclose(out[:, :2], X[:, :2], atol=1e-7)


def main():
    X, I, J, Z, sigma = loop()

    def error(Y):
        return np.sqrt(((Y - X)[:, :2] ** 2).sum(1).mean())

    start = chain(Z[: len(X) - 1])
    print(f"dead reckoning          {error(start):.2f} m")
    out, _ = solve_graph(start, I, J, Z, sigma)
    print(f"with loop closures      {error(out):.2f} m")
    # one lie: pose 30 is said to be where pose 0 was, 20 m away
    If, Jf, Zf = np.r_[I, 0], np.r_[J, 30], np.r_[Z, np.zeros((1, 3))]
    out, _ = solve_graph(start, If, Jf, Zf, sigma)
    print(f"one false closure       {error(out):.2f} m")
    out, w = solve_graph(start, If, Jf, Zf, sigma, cauchy, 20)
    print(f"the same, Cauchy        {error(out):.2f} m")
    print(f"weight of the false one {w[-1]:.5f}, median {np.median(w):.2f}")
    # no lie, but odometry that turns 2 degrees too far at every step
    Z = Z.copy()
    Z[: len(X) - 1, 2] += np.radians(2)
    start = chain(Z[: len(X) - 1])
    out, _ = solve_graph(start, I, J, Z, sigma)
    print(f"biased odometry         {error(out):.2f} m")
    out, w = solve_graph(start, I, J, Z, sigma, cauchy, 20)
    print(f"the same, Cauchy        {error(out):.2f} m")
    print(f"weight of true closures {np.median(w[len(X) - 1 :]):.5f}")
    # step 7: a wider noise for the heading, then the bias as an unknown
    wide = np.tile(sigma, (len(I), 1))
    wide[J == I + 1, 2] = np.hypot(sigma[2], np.radians(2))
    out, _ = solve_graph(start, I, J, Z, wide, cauchy, 20)
    print(f"wider odometry noise    {error(out):.2f} m")
    out, b, _ = solve_biased(start, I, J, Z, sigma, cauchy, 20)
    b = np.degrees(b)
    print(f"bias estimated          {error(out):.2f} m, {b:.2f} deg")
    Zf = np.r_[Z, np.zeros((1, 3))]
    out, b, _ = solve_biased(start, If, Jf, Zf, sigma, cauchy, 20)
    b = np.degrees(b)
    print(f"  and one false closure {error(out):.2f} m, {b:.2f} deg")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
