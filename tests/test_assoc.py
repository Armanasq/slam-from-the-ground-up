"""Chapter 06 checks of slamfoundry.assoc. Known answers: central differences for every Jacobian, the dense Kalman update of
chapter 04 (slamfoundry.filters.kf_update) for the structured EKF-SLAM update, scipy's chi-square quantile for the gate,
exhaustive search over all hypotheses for JCBB, exact zero residuals on noise-free data for the least-squares problem,
and a hand-traced ancestry for distinct_ancestors."""
import itertools
import numpy as np
from scipy.stats import chi2
from slamfoundry import assoc, filters

rng = np.random.default_rng(6)


def numjac(f, x, h=1e-6):
    x = np.asarray(x, float)
    cols = []
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        d = f(x + e) - f(x - e)
        cols.append(d / (2 * h))
    return np.stack(cols, -1)


def test_compose_between_are_inverse_and_motion_jacobians_equal_differences():
    for _ in range(20):
        x, u = rng.normal(size=3), rng.normal(size=3)
        assert np.allclose(assoc.between(x, assoc.compose(x, u)), assoc.np.r_[u[:2], assoc.wrap(u[2])])
        F, G = assoc.motion_jac(x, u)
        assert np.abs(F - numjac(lambda a: assoc.compose(a, u), x)).max() < 1e-7
        assert np.abs(G - numjac(lambda b: assoc.compose(x, b), u)).max() < 1e-7


def test_observation_jacobians_and_inverse_equal_differences():
    for _ in range(20):
        x, l = rng.normal(size=3), rng.normal(size=2) * 5
        z, Hx, Hl = assoc.observe(x, l)
        assert np.abs(Hx - numjac(lambda a: assoc.observe(a, l)[0], x)).max() < 1e-6
        assert np.abs(Hl - numjac(lambda b: assoc.observe(x, b)[0], l)).max() < 1e-6
        l2, Gx, Gz = assoc.inverse_observe(x, z)
        assert np.allclose(l2, l)
        assert np.abs(Gx - numjac(lambda a: assoc.inverse_observe(a, z)[0], x)).max() < 1e-6
        assert np.abs(Gz - numjac(lambda b: assoc.inverse_observe(x, b)[0], z)).max() < 1e-6


def rand_state(n):
    mu = np.r_[rng.normal(size=2), 0.3, rng.normal(size=2 * n) * 4 + 6]
    A = rng.normal(size=(3 + 2 * n, 3 + 2 * n)) * 0.1
    return mu, A @ A.T + 0.01 * np.eye(3 + 2 * n)


def test_structured_update_equals_dense_kalman_update_of_chapter_04():
    mu, P = rand_state(6)
    R = np.diag([0.1**2, np.radians(1) ** 2])
    j = 4
    z = assoc.observe(mu[:3], mu[3 + 2 * j:5 + 2 * j])[0] + np.array([0.05, 0.01])
    m1, P1, nu, S = assoc.ekf_update(mu, P, z, j, R)
    _, Hx, Hl = assoc.observe(mu[:3], mu[3 + 2 * j:5 + 2 * j])
    H = np.zeros((2, len(mu)))
    H[:, :3], H[:, 3 + 2 * j:5 + 2 * j] = Hx, Hl
    m2, P2 = filters.kf_update(mu, P, nu + H @ mu, H, R)            # the linear update on the same linearisation
    assert np.abs(m1 - m2).max() < 1e-12 and np.abs(P1 - P2).max() < 1e-12


def test_gate_is_the_chi_square_quantile_of_the_mahalanobis_distance():
    S = np.array([[2.0, 0.3], [0.3, 0.5]])
    C = np.linalg.cholesky(S)
    for e in (np.array([0.1, 0.2]), np.array([2.0, -2.5])):
        d2, ok = assoc.gate(C @ e, S, 0.99)
        assert abs(d2 - e @ e) < 1e-12 and ok == (e @ e < chi2.ppf(0.99, 2))


def brute_force(mu, P, Z, R, alpha):
    """Every hypothesis with distinct landmarks, individually and jointly compatible: most pairings, then least d2."""
    n = (len(mu) - 3) // 2
    zhat, H, c, S = assoc._predict_all(mu, P, R)
    best = (0, 0.0, [-1] * len(Z))
    for h in itertools.product(range(-1, n), repeat=len(Z)):
        js = [j for j in h if j >= 0]
        if len(set(js)) < len(js) or not js:
            continue
        nus, Hs, ok = [], [], True
        for i, j in enumerate(h):
            if j < 0:
                continue
            nu = Z[i] - zhat[j]
            nu[1] = assoc.wrap(nu[1])
            ok &= nu @ np.linalg.solve(S[j], nu) < chi2.ppf(alpha, 2)
            Hf = np.zeros((2, len(mu)))
            Hf[:, c[j]] = H[j]
            nus.append(nu)
            Hs.append(Hf)
        nu, Hf = np.concatenate(nus), np.vstack(Hs)
        d2 = nu @ np.linalg.solve(Hf @ P @ Hf.T + np.kron(np.eye(len(js)), R), nu)
        if ok and d2 < chi2.ppf(alpha, 2 * len(js)) and (len(js) > best[0] or (len(js) == best[0] and d2 < best[1])):
            best = (len(js), d2, list(h))
    return np.array(best[2])


def test_jcbb_equals_exhaustive_search():
    R = np.diag([0.1**2, np.radians(1) ** 2])
    agree = 0
    for t in range(15):
        n = 5
        L = np.array([[4, 1], [4, 1.6], [5, -1], [5.5, -0.5], [3, 2.5]]) + rng.normal(size=(n, 2)) * 0.1
        mu = np.r_[0, 0, 0.0, L.ravel()]
        P = np.eye(3 + 2 * n) * 0.01
        P[2, 2] = np.radians(8) ** 2
        xt = np.r_[0, 0, rng.normal() * np.radians(8)]
        seen = rng.choice(n, 4, replace=False)
        Z = assoc.observe(np.broadcast_to(xt, (4, 3)), L[seen])[0] + rng.normal(size=(4, 2)) * [0.1, 0.017]
        h, _ = assoc.jcbb(mu, P, Z, R)
        agree += np.array_equal(h, brute_force(mu, P, Z, R, 0.99))
    assert agree == 15


def test_landmark_graph_jacobian_and_zero_residual_on_noise_free_data():
    L, _ = assoc.make_world(n_sites=12, seed=1)
    sim = assoc.simulate(L, n_steps=30, seed=2)
    x = sim["x"]
    sim["u"] = assoc.between(x[:-1], x[1:])
    sim["obs"] = [(ids, assoc.observe(np.broadcast_to(x[k], (len(ids), 3)), L[ids])[0]) for k, (ids, _) in
                  enumerate(sim["obs"])]
    g = assoc.LandmarkGraph(sim)
    v = np.r_[x.ravel(), L[g.ids].ravel()]
    assert np.abs(g.residual(v)).max() < 1e-9
    v1 = v + rng.normal(size=len(v)) * 0.05
    J = g.jacobian(v1).toarray()
    N = numjac(lambda w: g.residual(w).ravel(), v1)
    assert np.abs(J - N).max() < 1e-5 * np.abs(J).max()


def test_distinct_ancestors_by_hand():
    # three particles; resampling after pose 1 gives parents (0, 0, 2), after pose 2 parents (1, 1, 1)
    parent = np.array([[0, 1, 2], [0, 0, 2], [1, 1, 1]])
    # final set: all from particle 1 after pose 1, which came from particle 0 at pose 0
    assert list(assoc.distinct_ancestors(parent)) == [1, 1, 1]
    parent = np.array([[0, 1, 2], [0, 1, 2], [0, 0, 2]])
    assert list(assoc.distinct_ancestors(parent)) == [2, 2, 2]
