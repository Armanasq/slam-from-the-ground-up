"""Chapter 14 checks of slamfoundry.robust. Known answers: GTSAM 4.2's mEstimator::DCS, a brute-force minimisation over the
switch or weight for the switchable constraints and for both GNC outlier processes [@yang2020gnc, eqs. 11 and 13],
central differences for the switchable-constraint Jacobian, a Monte Carlo of the odometry and loop noise for the PCM
cycle statistic (chi-square with d degrees of freedom), and networkx's exact maximum clique."""
import numpy as np
import networkx as nx
import gtsam
from scipy.stats import chi2
from slamfoundry import graph, opt, robust, solve

rng = np.random.default_rng(14)


def test_dcs_weight_equals_gtsam_and_rho_integrates_it():
    u = np.array([0.1, 0.9, 1.0, 1.5, 3.0, 10.0, 300.0])
    for phi in (0.5, 1.0, 5.0):
        K, Gk = robust.dcs(phi), gtsam.noiseModel.mEstimator.DCS.Create(phi)
        assert np.allclose(K.weight(u), [Gk.weight(x) for x in u], rtol=1e-12)
        assert np.allclose(np.sqrt(K.weight(u)), robust.dcs_scale(u * u, phi), rtol=1e-12)
        h = 1e-6 * u
        assert np.allclose(K.weight(u), (K.rho(u + h) - K.rho(u - h)) / (2 * h) / u, rtol=1e-6)
        assert abs(K.rho(np.sqrt(phi) * (1 - 1e-12)) - K.rho(np.sqrt(phi) * (1 + 1e-12))) < 1e-9   # continuous


def test_switch_eliminated_in_closed_form_is_geman_mcclure():
    s = np.linspace(0, 1, 2_000_001)
    for phi in (0.3, 1.0, 4.0):
        for c2 in (0.01, 1.0, 7.0, 100.0, 1e4):
            f = s * s * c2 + phi * (1 - s) ** 2
            k = np.argmin(f)
            assert abs(s[k] - phi / (phi + c2)) < 1e-6                       # the minimising switch
            assert abs(f[k] - phi * c2 / (phi + c2)) < 1e-9 * max(1, c2)     # = 2 rho_GM(u; c^2 = Phi)
            gm = opt.geman_mcclure(np.sqrt(phi))
            assert abs(f[k] - 2 * gm.rho(np.sqrt(c2))) < 1e-9 * max(1, c2)
            assert abs(s[k] ** 2 - gm.weight(np.sqrt(c2))) < 1e-5


def test_gnc_weights_minimise_the_outlier_process():
    w = np.linspace(0, 1, 1_000_001)
    c2 = 7.8
    for mu in (0.05, 1.0, 3.0, 40.0):
        for r2 in (0.0, 1.0, 5.0, 7.8, 9.0, 30.0, 1e3):
            gm = w * r2 + mu * c2 * (np.sqrt(w) - 1) ** 2 if mu >= 1 else None
            tls = w * r2 + mu * (1 - w) * c2 / (mu + w)
            assert abs(robust.gnc_weights(r2, mu, c2, "tls") - w[np.argmin(tls)]) < 2e-6, (mu, r2)
            if gm is not None:
                assert abs(robust.gnc_weights(r2, mu, c2, "gm") - w[np.argmin(gm)]) < 2e-6, (mu, r2)


def small_graph(n=40, loops=((3, 30), (10, 35), (5, 20))):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    X = np.array([graph.exp_se2_params(5 * np.cos(t), 5 * np.sin(t), t + np.pi / 2) for t in th])
    L = np.diag([10.0, 10.0, 30.0])
    fac = [(k, k + 1, graph.inv_se2(X[k]) @ X[k + 1] @ graph.exp_se2(rng.normal(size=3) * 0.02), L) for k in range(n - 1)]
    fac += [(i, j, graph.inv_se2(X[i]) @ X[j] @ graph.exp_se2(rng.normal(size=3) * 0.05), L) for i, j in loops]
    return X, fac


def test_switchable_jacobian_equals_central_differences():
    X, fac = small_graph()
    pg = graph.PoseGraph(graph.SE2, len(X), fac, fixed=[0])
    loop = np.array([j != i + 1 for i, j, *_ in fac])
    sc = robust.Switchable(pg, loop, phi=1.0)
    x = (X @ graph.exp_se2(rng.normal(size=(len(X), 3)) * 0.1), np.array([0.3, 0.7, 0.9]))
    J = sc.jacobian(x).toarray()
    h = 1e-6
    for c in range(J.shape[1]):
        dx = np.zeros(J.shape[1]); dx[c] = h
        num = (sc.residual(sc.retract(x, dx)).ravel() - sc.residual(sc.retract(x, -dx)).ravel()) / (2 * h)
        assert np.abs(num - J[:, c]).max() < 1e-6 * max(1, np.abs(J[:, c]).max()), c


def test_pcm_statistic_is_chi_square_under_the_noise_model():
    """Monte Carlo: odometry and loop noise drawn exactly; for pairs of loops whose odometry stretches are disjoint,
    nested and overlapping, the cycle statistic has mean d and exceeds chi2_d(0.9) one time in ten."""
    for G in (graph.SE2, None):
        G = G or __import__("slamfoundry.lie", fromlist=["SE3"]).SE3
        d, n = G.dim, 60
        if d == 3:
            Xt = np.array([graph.exp_se2_params(0.5 * k, 2 * np.sin(0.1 * k), 0.05 * k) for k in range(n)])
        else:
            Xt = np.array([G.exp(np.r_[0.5, 0.0, 0.02, 0.01, -0.02, 0.06] * k) for k in range(n)])
        so, sl = np.r_[[0.05] * (d // 3 + 1), [0.01] * (d - d // 3 - 1)], np.r_[[0.1] * (d // 3 + 1), [0.02] * (d - d // 3 - 1)]
        Co, Cl = np.diag(so ** 2), np.diag(sl ** 2)
        Ll = np.linalg.inv(np.linalg.cholesky(Cl))
        pairs = [(2, 40), (10, 55), (20, 30), (35, 50), (45, 58)]       # disjoint, nested and overlapping stretches
        qs = []
        for _ in range(1500):
            Z = [G.inv(Xt[k]) @ Xt[k + 1] @ G.exp(rng.standard_normal(d) * so) for k in range(n - 1)]
            X0 = [Xt[0]]
            for Zk in Z:
                X0.append(X0[-1] @ Zk)
            X0 = np.array(X0)
            loops = [(i, j, G.inv(Xt[i]) @ Xt[j] @ G.exp(rng.standard_normal(d) * sl), Ll) for i, j in pairs]
            _, Q = robust.pcm(G, X0, Co, loops)
            qs.append(Q[np.triu_indices(len(pairs), 1)])
        qs = np.array(qs)
        assert np.all(np.abs(qs.mean(0) - d) < 0.12 * d), (G.name, qs.mean(0))
        assert np.all(np.abs((qs > chi2.ppf(0.9, d)).mean(0) - 0.1) < 0.03), (G.name, (qs > chi2.ppf(0.9, d)).mean(0))


def test_max_clique_heuristic_finds_a_planted_clique_of_exact_size():
    for trial in range(20):
        m = 60
        A = rng.random((m, m)) < 0.15
        A = np.triu(A, 1); A = A | A.T
        plant = rng.choice(m, 15, replace=False)
        A[np.ix_(plant, plant)] = True
        np.fill_diagonal(A, False)
        cl = robust.max_clique(A)
        assert all(A[a, b] for a in cl for b in cl if a != b)
        _, best = nx.max_weight_clique(nx.from_numpy_array(A.astype(int)), weight=None)
        assert len(cl) == best, trial


def test_grouped_false_loops_are_consistent_with_each_other_and_random_ones_are_not():
    X, _ = small_graph(n=200, loops=())
    L = np.diag([10.0, 10.0, 30.0])
    grp = robust.inject(graph.SE2, X, 10, "group", rng, [L], group=10, min_gap=20)
    rnd = robust.inject(graph.SE2, X, 10, "random", rng, [L], min_gap=20)
    assert len(grp) == len(rnd) == 10 and all(j - i >= 20 for i, j, *_ in grp + rnd)
    Co = np.diag([1e-4, 1e-4, 1e-6])                  # the odometry here is the noise-free chain X
    iu = np.triu_indices(10, 1)
    qg, qr = robust.pcm(graph.SE2, X, Co, grp)[1][iu], robust.pcm(graph.SE2, X, Co, rnd)[1][iu]
    assert np.median(qg) < chi2.ppf(0.99, 3) and np.median(qr) > 100


def test_gnc_rejects_gross_outliers_in_a_line_fit():
    """Every outlier (100 sigma or more) is rejected; an inlier is rejected only when its own residual passes the 99 %
    gate, which happens to about one in a hundred, so at most two of the 30 here."""
    rng = np.random.default_rng(3)
    x = np.linspace(0, 1, 50)
    y = 2 * x + 1 + rng.normal(size=50) * 0.01
    out = rng.choice(50, 20, replace=False)
    y[out] += rng.uniform(1, 5, 20)
    prob = opt.VectorProblem(lambda p: (p[0] * x + p[1] - y) / 0.01, lambda p: np.c_[x, np.ones(50)] / 0.01)
    for loss in ("tls", "gm"):
        p, w, _ = robust.gnc(prob, np.zeros(2), np.ones(50, bool), chi2.ppf(0.99, 1), loss=loss)
        assert np.abs(p - [2, 1]).max() < 0.02, loss
        rej = set(np.flatnonzero(robust.chi2(prob, p) > chi2.ppf(0.99, 1)))
        assert set(out) <= rej and len(rej - set(out)) <= 2, loss


def test_gtsam_dcs_loss_is_the_switch_eliminated_cost_not_the_integral_of_its_weight():
    """GTSAM 4.2 LossFunctions.cpp, DCS::loss (lines 364 to 372) returns Phi d^2 / (Phi + d^2), the switchable-constraint
    cost with the switch at its stationary value; DCS::weight (lines 353 to 362) is eq-robust-dcs squared. In GTSAM's
    convention (loss d^2/2 for weight 1) a loss consistent with that weight would be slamfoundry's dcs rho. They differ."""
    D = gtsam.noiseModel.mEstimator.DCS.Create(1.0)
    d = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    assert np.allclose([D.loss(x) for x in d], d**2 / (1 + d**2), rtol=1e-12)
    assert np.allclose([D.weight(x) for x in d], robust.dcs(1.0).weight(d), rtol=1e-12)
    assert not np.allclose([D.loss(x) for x in d], robust.dcs(1.0).rho(d), rtol=1e-2)


def test_pcm_odometry_share_goes_from_none_to_all():
    """The share of Sigma that is odometry: with C the closures' covariance, Sigma = own(C) + odo, so scaling C to nothing
    gives 1 and a huge C gives 0."""
    G, n = graph.SE2, 30
    X = np.array([graph.exp_se2_params(0.5 * k, np.sin(0.2 * k), 0.05 * k) for k in range(n)])
    S = robust.odometry_prefix(G, X, np.broadcast_to(np.diag([0.05, 0.05, 0.01]) ** 2, (n - 1, 3, 3)))
    loops = lambda s: [(i, j, G.inv(X[i]) @ X[j], s * np.diag([0.1, 0.1, 0.02]) ** 2) for i, j in ((2, 20), (6, 27))]
    w = [robust.pcm_consistency(G, X, S, loops(s), share=True)[1][0, 1] for s in (1e-12, 1.0, 1e12)]
    assert abs(w[0] - 1) < 1e-8 and 0.05 < w[1] < 0.95 and abs(w[2]) < 1e-8


def test_gnc_with_the_pose_graph_solver_drops_the_same_loop_and_ends_at_the_same_poses():
    X, fac = small_graph()
    wrong = graph.inv_se2(X[8]) @ X[28] @ graph.exp_se2(np.array([4.0, -3.0, 1.0]))
    fac += [(8, 28, wrong, np.diag([10.0, 10.0, 30.0]))]
    pg = graph.PoseGraph(graph.SE2, len(X), fac, fixed=[0])
    loop = np.array([j != i + 1 for i, j, *_ in fac])
    X0 = graph.odometry_chain(graph.SE2, len(X), fac)
    X0 = X[0] @ graph.inv_se2(X0[0]) @ X0
    calls = []
    def counted(*args, **kw):
        calls.append(1)
        return solve.pose_graph(*args, **kw)
    A, wa, _ = robust.gnc(pg, X0, loop, chi2.ppf(0.99, 3))
    B, wb, rep = robust.gnc(pg, X0, loop, chi2.ppf(0.99, 3), solver=counted)
    assert len(calls) > 1 and rep.converged                       # reweighted at least once, by the given solver
    assert wa[-1] == 0 and np.array_equal(wa, wb) and np.abs(A - B).max() < 1e-6
    C, h = opt.solve(pg, X0)                                      # without a kernel the wrong loop bends both alike
    D, g = solve.pose_graph(pg, X0)
    assert np.abs(C - D).max() < 1e-6 and abs(h.cost[-1] - g.cost[-1]) < 1e-9 * h.cost[-1] and g.dof == h.dof
