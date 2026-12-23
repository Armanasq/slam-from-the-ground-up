"""Chapter 14 from scratch: two ways to find false loop closures in a
pose graph, and the cases that defeat both. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from itertools import combinations

import numpy as np
from scipy.stats import chi2

GATE = chi2.ppf(0.99, 3)  # 11.34
# wrong closures (i, j, z): one, and 22 that agree with each other, because
# they take every place for one ten poses further on
LIE = [(0, 30, (0, 0, 0))]
CROWD = [(i, i + 70, (0, 0, 0)) for i in range(0, 44, 2)]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(a):
    """(n,) angles to (n, 2, 2) rotations."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]]).transpose(2, 0, 1)


def between(Xi, Xj):
    """Pose j seen from pose i, for (n, 3) arrays of (x, y, heading)."""
    t = (rot(-Xi[:, 2]) @ (Xj - Xi)[:, :2, None])[..., 0]
    return np.column_stack([t, wrap(Xj[:, 2] - Xi[:, 2])])


def compose(Xi, Z):
    """The poses that lie at Z as seen from the poses Xi."""
    t = (rot(Xi[:, 2]) @ Z[:, :2, None])[..., 0]
    return np.column_stack([Xi[:, :2] + t, wrap(Xi[:, 2] + Z[:, 2])])


def chi_square(X, g):
    """The squared, whitened residual of every edge."""
    r = between(X[g["I"]], X[g["J"]]) - g["Z"]
    r[:, 2] = wrap(r[:, 2])
    return ((r / g["sigma"]) ** 2).sum(1)


def solve(X, g, w, iters=100):
    """Levenberg-Marquardt over all poses but the first. g holds edges
    I -> J, measurements Z and noise sigma; w weighs each edge."""
    n, (I, J) = len(X), (g["I"], g["J"])
    cost, mu = w @ chi_square(X, g), 1e-3
    for _ in range(iters):
        r = between(X[I], X[J]) - g["Z"]
        p, r[:, 2] = r[:, :2] + g["Z"][:, :2], wrap(r[:, 2])
        A, B = np.zeros((len(I), 3, 3)), np.zeros((len(I), 3, 3))
        B[:, :2, :2], B[:, 2, 2] = rot(-X[I, 2]), 1
        A[:] = -B
        A[:, 0, 2], A[:, 1, 2] = p[:, 1], -p[:, 0]
        W = w[:, None] / g["sigma"] ** 2
        H, b = np.zeros((n, n, 3, 3)), np.zeros((n, 3))
        for P, a in ((A, I), (B, J)):
            Pt = np.swapaxes(P * W[..., None], 1, 2)
            np.add.at(b, a, (Pt @ r[..., None])[..., 0])
            for Q, c in ((A, I), (B, J)):
                np.add.at(H, (a, c), Pt @ Q)
        H = H.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)[3:, 3:]
        H += mu * np.diag(np.diag(H))
        d = np.linalg.solve(H, -b.ravel()[3:]).reshape(-1, 3)
        new = X + np.r_[np.zeros((1, 3)), d]
        c_new = w @ chi_square(new, g)
        if c_new < cost:
            X, cost, mu = new, c_new, mu / 10
        else:
            mu *= 10
        if np.abs(d).max() < 1e-9 or mu > 1e9:
            break
    return X


def tls_weight(c, mu):
    """The weight of an edge with chi-square c: eq-robust-gnc-tls."""
    w = np.sqrt(GATE * mu * (mu + 1) / np.maximum(c, 1e-12)) - mu
    return np.clip(w, 0, 1)


def gnc(X, g, loops):
    """Graduated non-convexity. loops marks the edges that may be false.
    Returns the poses and the final weights."""
    w = np.ones(len(loops))
    X = solve(X, g, w)
    worst = chi_square(X, g)[loops].max(initial=0)
    if worst <= GATE:
        return X, w
    mu = GATE / (2 * worst - GATE)
    while True:
        w[loops] = tls_weight(chi_square(X, g)[loops], mu)
        X = solve(X, g, w)
        if np.all((w == 0) | (w == 1)) or mu > 1e6:
            return X, w
        mu *= 1.4


def adjoint(X):
    """(n, 3, 3): a small motion of a pose in its own axes, as a motion of
    the whole plane."""
    A = np.zeros((len(X), 3, 3))
    A[:, :2, :2], A[:, 2, 2] = rot(X[:, 2]), 1
    A[:, 0, 2], A[:, 1, 2] = X[:, 1], -X[:, 0]
    return A


def pair_statistic(X, g, loops):
    """(m, m) chi-square values. A closure asks for a motion D of the
    plane that takes the dead-reckoned pose J to where it was seen from
    pose I. Two true closures ask for the same D, up to noise."""
    def spread(A):
        return (A * g["sigma"] ** 2) @ np.swapaxes(A, 1, 2)

    I, J, Z = g["I"][loops], g["J"][loops], g["Z"][loops]
    seen, k = compose(X[I], Z), np.arange(len(X))
    turn = seen[:, 2] - X[J, 2]
    D = np.column_stack(
        [seen[:, :2] - (rot(turn) @ X[J, :2, None])[..., 0], turn])
    A, own, step = adjoint(D), spread(adjoint(seen)), spread(adjoint(X))
    # one closure against the odometry alone, on the diagonal
    q = np.zeros((len(I), len(I)))
    for a in range(len(I)):
        S = step[I[a] + 1 : J[a] + 1].sum(0) + own[a]
        e = np.r_[D[a, :2], wrap(turn[a])]
        q[a, a] = e @ np.linalg.solve(S, e)
    for a, b in combinations(range(len(I)), 2):
        t = turn[a] - turn[b]
        e = D[a, :2] - rot(np.array([t]))[0] @ D[b, :2]
        e = np.r_[e, wrap(t)]
        # the odometry between the starts, and between the ends
        s = 1.0 * ((k > I[a]) & (k <= I[b])) - ((k > I[b]) & (k <= I[a]))
        f = 1.0 * ((k > J[a]) & (k <= J[b])) - ((k > J[b]) & (k <= J[a]))
        S, F, both = (np.tensordot(c, step, 1)
                      for c in (s * s, f * f, s * f))
        cross = A[a] @ both
        S = S + A[a] @ F @ A[a].T - cross - cross.T + own[a] + own[b]
        q[a, b] = q[b, a] = e @ np.linalg.solve(S, e)
    return q


def largest_clique(ok):
    """The largest set in which every pair is ok, by trying all, but
    leaving a branch when it cannot beat the best."""
    near = [set(np.flatnonzero(row)) - {k} for k, row in enumerate(ok)]
    best = []

    def grow(chosen, left):
        nonlocal best
        if len(chosen) > len(best):
            best = chosen
        for v in sorted(left, key=lambda v: -len(near[v] & left)):
            if len(chosen) + len(left) <= len(best):
                return
            grow(chosen + [v], left & near[v])
            left = left - {v}

    grow([], set(range(len(ok))))
    return sorted(best)


def pcm(X, g, loops):
    """Pairwise consistency maximisation, then plain least squares."""
    keep = largest_clique(pair_statistic(X, g, loops) < GATE)
    w = np.ones(len(loops))
    w[loops] = 0
    w[np.flatnonzero(loops)[keep]] = 1
    return solve(X, g, w), w


def gate_then_gnc(X, g, loops):
    """Remove what the odometry alone calls impossible, then GNC."""
    keep = np.ones(len(loops), bool)
    keep[loops] = np.diag(pair_statistic(X, g, loops)) < GATE
    small = {k: v if k == "sigma" else v[keep] for k, v in g.items()}
    X, some = gnc(X, small, loops[keep])
    w = np.zeros(len(loops))
    w[keep] = some
    return X, w


def pcm_then_bias(X, g, loops, rounds=5):
    """PCM, then the turn that odometry adds at every step is estimated
    from what is left, taken out, and all closures are judged again."""
    g, odo = {**g, "Z": g["Z"].copy()}, ~loops
    Y, w = pcm(X, g, loops)
    for _ in range(rounds):
        turned = between(Y[g["I"][odo]], Y[g["J"][odo]])[:, 2]
        g["Z"][odo, 2] -= np.mean(wrap(g["Z"][odo, 2] - turned))
        Y, w = pcm(chain(X[:1], g["Z"][odo]), g, loops)
    return Y, w


def chain(x, Z):
    """Dead reckoning from pose x (1, 3)."""
    for z in Z:
        x = np.r_[x, compose(x[-1:], z[None])]
    return x


def circle(false=(), bias=0.0, n=60, seed=0):
    """The world of chapter 05: a circle driven twice, a loop closure at
    every fifth pose. false lists wrong closures (i, j, z). Returns the
    truth, dead reckoning, the graph and which edges are closures."""
    rng, sigma = np.random.default_rng(seed), np.array([0.05, 0.05, 0.01])
    a = np.arange(2 * n) * 2 * np.pi / n
    X = np.c_[10 * np.sin(a), 10 - 10 * np.cos(a), wrap(a)]
    I = np.r_[np.arange(2 * n - 1), np.arange(0, n, 5)]
    J = np.r_[np.arange(1, 2 * n), np.arange(0, n, 5) + n]
    Z = between(X[I], X[J]) + rng.normal(size=(len(I), 3)) * sigma
    Z[: 2 * n - 1, 2] += bias
    for i, j, z in false:
        z = z + rng.normal(size=3) * sigma
        I, J, Z = np.r_[I, i], np.r_[J, j], np.r_[Z, [z]]
    g = {"I": I, "J": J, "Z": Z, "sigma": sigma}
    loops = np.arange(len(I)) >= 2 * n - 1
    return X, chain(X[:1], Z[~loops]), g, loops


def test_weight_by_hand():
    w = tls_weight(np.array([5.6, 6.41, 22.7]), 1.0)
    np.testing.assert_allclose(w, [1, 0.8814, 0], atol=1e-4)


def test_solver_against_scipy():
    from scipy.optimize import least_squares

    _, x, g, _ = circle(n=10)
    w = np.random.default_rng(1).uniform(0.1, 1, len(g["I"]))

    def r(d):
        Y = x + np.r_[np.zeros(3), d].reshape(-1, 3)
        e = between(Y[g["I"]], Y[g["J"]]) - g["Z"]
        e[:, 2] = wrap(e[:, 2])
        return (e / g["sigma"] * np.sqrt(w)[:, None]).ravel()

    ref = least_squares(r, np.zeros(3 * len(x) - 3), xtol=1e-12)
    ours = solve(x, g, w)
    np.testing.assert_allclose(w @ chi_square(ours, g), 2 * ref.cost)
    np.testing.assert_allclose((ours - x).ravel()[3:], ref.x, atol=1e-5)


def test_clique_against_all_subsets():
    rng = np.random.default_rng(0)
    for _ in range(20):
        ok = rng.random((9, 9)) < 0.6
        ok = np.triu(ok, 1) | np.triu(ok, 1).T
        best = max(k for k in range(1, 10)
                   for c in combinations(range(9), k)
                   if all(ok[a, b] for a, b in combinations(c, 2)))
        found = largest_clique(ok)
        assert len(found) == best
        assert all(ok[a, b] for a, b in combinations(found, 2))


def test_statistic_is_chi_square():
    # true closures must have a mean of 3: four between any two poses,
    # and four side by side, where the closures' own noise counts most
    rng, means = np.random.default_rng(0), []
    for seed in range(60):
        X, _, _, _ = circle(seed=seed)
        ij = [np.sort(rng.choice(120, 2, replace=False)) for _ in range(4)]
        ij += [(k, k + 60) for k in range(20, 24)]
        more = [(i, j, between(X[[i]], X[[j]])[0]) for i, j in ij]
        _, x, g, loops = circle(more, seed=seed)
        loops[:-8] = False
        q = pair_statistic(x, g, loops)
        u = np.triu_indices(4, 1)
        means.append([np.diag(q).mean(), q[:4, :4][u].mean(),
                      q[4:, 4:][u].mean()])
    m, s = np.mean(means, 0), np.std(means, 0) / np.sqrt(60)
    assert np.all(np.abs(m - 3) < 3 * s)


def test_gnc_ends_as_if_the_lie_were_never_told():
    _, x, g, loops = circle(LIE)
    clean = {k: v if k == "sigma" else v[:-1] for k, v in g.items()}
    want = solve(x, clean, np.ones(len(loops) - 1))
    out, w = gnc(x, g, loops)
    assert w[-1] == 0 and w[:-1].min() == 1
    np.testing.assert_allclose(out, want, atol=1e-6)


def main():
    bias = np.radians(2)
    print("error (m), and true/false closures kept")
    print(" " * 18 + "least squares     GNC          PCM       "
          "gate, GNC    PCM, bias")
    for name, false, b in (
            ("no lie", [], 0), ("one lie", LIE, 0), ("22 agree", CROWD, 0),
            ("bias", [], bias), ("bias, one lie", LIE, bias),
            ("bias, 22 agree", CROWD, bias)):
        X, x, g, loops = circle(false, b)
        n = len(loops) - len(false)
        results = [(solve(x, g, np.ones(len(loops))), np.ones(len(loops)))]
        results += [method(x, g, loops) for method in
                    (gnc, pcm, gate_then_gnc, pcm_then_bias)]
        line = f"  {name:16}"
        for Y, w in results:
            e = np.sqrt(((Y - X)[:, :2] ** 2).sum(1).mean())
            kept = f"{(w[:n][loops[:n]] > 0).sum()}/{(w[n:] > 0).sum()}"
            line += f"{e:7.2f}{kept:>6}"
        print(line)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
