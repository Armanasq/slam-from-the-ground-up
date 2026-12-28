"""slamfoundry.ba against independent answers: central differences, the dense full solve, slamfoundry.opt.solve, the
synthetic ground truth and the gauge's known null space."""
import numpy as np
import pytest

from slamfoundry import ba, lie, opt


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


def _costs_agree(a, b, z):
    """Cost histories equal to 1e-9 relative, plus what rounding alone can do. Near the minimum of noise-free data the
    residuals are differences of nearly equal pixel values, each rounded by up to d = eps max|z|; that moves
    F = |r|^2 / 2 by up to |r|_1 d <= sqrt(2 F n) d, for n residuals."""
    m = min(len(a), len(b))
    a, b = np.array(a[:m]), np.array(b[:m])
    d = np.finfo(float).eps * np.abs(z).max()
    return bool(np.all(np.abs(a - b) <= 1e-9 * b + np.sqrt(2 * b * z.size) * d + 1e-20))


@pytest.mark.parametrize("seed", [0, *range(100, 120)])
def test_solve_matches_opt_and_recovers_the_truth(seed):
    sc = ba.synthetic_scene(n_cams=5, n_pts=60, stereo=True, sigma=0.0, seed=seed)
    p, s = sc["prob"], sc["init"]
    s1, h1 = ba.solve(p, s, fixed=[0, 1])
    s2, h2 = opt.solve(ba.FullProblem(p, len(s.T), len(s.X), [0, 1]), s)
    assert _costs_agree(h1["cost"], h2["cost"], p.z)
    assert np.abs(s1.X - sc["truth"].X).max() < 1e-6                 # noise-free data, two cameras held at the truth


def test_the_comparison_of_costs_still_sees_a_wrong_step(monkeypatch):
    """The allowance for rounding must not hide an error: a step wrong by one part in a million has to be caught."""
    sc = ba.synthetic_scene(n_cams=5, n_pts=60, stereo=True, sigma=0.0)
    p, s = sc["prob"], sc["init"]
    _, h2 = opt.solve(ba.FullProblem(p, len(s.T), len(s.X), [0, 1]), s)
    right = ba.schur_solve
    monkeypatch.setattr(ba, "schur_solve", lambda *a: tuple((1 + 1e-6) * x for x in right(*a)))
    _, h1 = ba.solve(p, s, fixed=[0, 1])
    assert not _costs_agree(h1["cost"], h2["cost"], p.z)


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
    from slamfoundry import solve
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


@pytest.mark.parametrize("off", [0.0, 5.0, 100.0])
def test_the_held_scale_does_not_depend_on_where_the_world_begins(off):
    """A forward drive in 1 m steps, camera 0 `off` metres beside the origin. The first step is held, so it stays 1 m (to the noise in the
    two coordinates that are free). Measured from the origin instead of from camera 0, the hold fell on a sideways coordinate and the
    solver shrank the map to a hundredth, with the same cost and converged=True."""
    rng = np.random.default_rng(0)
    K, T = np.array([[700.0, 0, 600], [0, 700, 180], [0, 0, 1]]), np.tile(np.eye(4), (8, 1, 1))
    T[:, 0, 3], T[:, 2, 3] = -off, -np.arange(8.0)
    X = np.c_[rng.uniform(-8, 8, 200) + off, rng.uniform(-3, 3, 200), rng.uniform(12, 40, 200)]
    ci, pj = np.repeat(np.arange(8), 200), np.tile(np.arange(200), 8)
    z = (X[pj] + T[ci, :3, 3]) @ K.T
    p = ba.BA(ci, pj, z[:, :2] / z[:, 2:] + rng.normal(0, 0.5, (1600, 2)), 0.5, K)
    T0 = T.copy(); T0[2:, :3, 3] += rng.normal(0, 0.05, (6, 3))
    s, h = ba.solve(p, ba.State(T0, X + rng.normal(0, 0.1, X.shape)), fixed=ba.gauge_fix(p, ba.State(T0, X)), max_iter=200)
    C = -np.einsum("cji,cj->ci", s.T[:2, :3, :3], s.T[:2, :3, 3])
    assert h["converged"] and abs(np.linalg.norm(C[1] - C[0]) - 1) < 0.05


@pytest.mark.parametrize("method", ["lm", "gn"])
def test_a_pixel_that_is_no_number_is_named_as_such(method):
    sc = ba.synthetic_scene(n_cams=4, n_pts=30, seed=1)
    sc["prob"].z[5, 0] = np.nan
    s, h = ba.solve(sc["prob"], sc["init"], fixed=[0], method=method)
    assert not h["finite"] and not h["converged"] and not h["singular"] and np.array_equal(s.X, sc["init"].X)
