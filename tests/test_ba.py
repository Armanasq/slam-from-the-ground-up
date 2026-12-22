"""slamkit.ba against independent answers: central differences, the dense full solve, slamkit.opt.solve, the
synthetic ground truth and the gauge's known null space."""
import numpy as np

from slamkit import ba, lie, opt


def numdiff(f, x0, steps):
    return np.stack([(f(x0, h * e) - f(x0, -h * e)) / (2 * h) for e, h in zip(np.eye(len(steps)), steps)], -1)


def test_jacobians_equal_central_differences():
    for stereo in (False, True):
        sc = ba.synthetic_scene(n_cams=4, n_pts=30, stereo=stereo)
        p, s = sc["prob"], sc["init"]
        r, Jc, Jp = p.blocks(s)
        k, i, j = 7, p.ci[7], p.pj[7]

        def fc(T, d):
            Ts = s.T.copy(); Ts[i] = T @ lie.exp_se3(d)
            return p.residual(ba.State(Ts, s.X))[k]

        def fp(x, d):
            X = s.X.copy(); X[j] = x + d
            return p.residual(ba.State(s.T, X))[k]

        assert np.abs(numdiff(fc, s.T[i], [1e-6] * 6) - Jc[k]).max() < 1e-6 * np.abs(Jc[k]).max()
        assert np.abs(numdiff(fp, s.X[j], [1e-6] * 3) - Jp[k]).max() < 1e-6 * np.abs(Jp[k]).max()


def test_schur_step_equals_the_full_solve():
    sc = ba.synthetic_scene(n_cams=6, n_pts=80, stereo=True)
    p, s = sc["prob"], sc["init"]
    U, V, W, gc, gp = ba.normal_blocks(p, s)
    U, V = U + np.eye(6), V + np.eye(3)
    free = ba.free_mask(len(s.T), 6, [0])
    dc, dp = ba.schur_solve(U, V, W, p.ci, p.pj, gc, gp, free)
    H = ba.full_hessian(U, V, W, p.ci, p.pj).toarray()
    f = np.r_[free, np.ones(3 * len(s.X), bool)]
    x = np.linalg.solve(H[np.ix_(f, f)], -np.r_[gc.ravel(), gp.ravel()][f])
    assert np.abs(np.r_[dc[free], dp] - x).max() < 1e-9 * np.abs(x).max()


def test_solve_matches_opt_and_recovers_the_truth():
    sc = ba.synthetic_scene(n_cams=5, n_pts=60, stereo=True, sigma=0.0)
    p, s = sc["prob"], sc["init"]
    s1, h1 = ba.solve(p, s, fixed=[0, 1])
    s2, h2 = opt.solve(ba.FullProblem(p, len(s.T), len(s.X), [0, 1]), s)
    m = min(len(h1["cost"]), len(h2["cost"]))
    assert np.allclose(h1["cost"][:m], h2["cost"][:m], rtol=1e-9, atol=1e-20)
    assert np.abs(s1.X - sc["truth"].X).max() < 1e-6                 # noise-free data, two cameras held at the truth


def test_gauge_is_the_null_space():
    for stereo, dim in ((False, 7), (True, 6)):
        sc = ba.synthetic_scene(n_cams=5, n_pts=60, stereo=stereo)
        p, s = sc["prob"], sc["truth"]
        U, V, W, _, _ = ba.normal_blocks(p, s)
        H = ba.full_hessian(U, V, W, p.ci, p.pj).toarray()
        ev = np.linalg.eigvalsh(H)
        assert (ev < 1e-10 * ev[-1]).sum() == dim
        G = ba.gauge_basis(p, s, scale=not stereo)
        assert np.abs(H @ G).max() < 1e-9 * np.abs(H).max()


def test_core_reaches_the_minimum_of_the_schur_and_full_solvers():
    """to_core against ba.solve and opt.solve on the full sparse system: pinhole, and stereo with a fifth of the u_R
    missing, 5 % outliers and a Huber kernel."""
    from slamkit import solve
    for stereo, kernel in ((False, opt.L2), (True, opt.huber(2.8))):
        sc = ba.synthetic_scene(n_cams=6, n_pts=80, stereo=stereo, outliers=0.05 if stereo else 0.0, seed=2401)
        p, s = sc["prob"], sc["init"]
        if stereo:
            p.z[::5, 2] = np.nan
        fixed = ba.gauge_fix(p, s, scale=not stereo)
        x, rep = solve.solve(*ba.to_core(p, s, kernel, fixed))
        s1, h1 = ba.solve(p, s, kernel, fixed, max_iter=300)
        s2, h2 = opt.solve(ba.FullProblem(p, 6, 80, fixed), s, kernel=kernel, max_iter=300)
        assert rep.converged and rep.nullity == 0
        for h, a in ((h1, s1), (h2, s2)):
            assert h["converged"] and abs(rep.cost[-1] / h["cost"][-1] - 1) < 1e-11
            assert np.abs(x["X"] - a.X).max() < 1e-6 and np.abs(x["T"] - a.T).max() < 1e-6
