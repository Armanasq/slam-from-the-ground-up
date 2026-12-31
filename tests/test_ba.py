"""slamfoundry.ba against independent answers: central differences, the dense full solve, slamfoundry.opt.solve, the
synthetic ground truth and the gauge's known null space."""
import contextlib

import numpy as np
import pytest

from slamfoundry import _native, ba, lie, opt, solve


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


def passing_cameras(stereo=True, n=30, **kw):
    """A synthetic scene in which each point is seen by 4 cameras in a row, and a few also by the first and the last two:
    a short drive with one loop."""
    sc = ba.synthetic_scene(n_cams=n, n_pts=600, stereo=stereo, **kw)
    p = sc["prob"]
    first = p.pj % (n - 3)
    loop = (p.pj % 41 == 0) & ((p.ci < 2) | (p.ci >= n - 2))
    keep = ((p.ci >= first) & (p.ci < first + 4)) | loop
    return ba.BA(p.ci[keep], p.pj[keep], p.z[keep], p.s[keep], p.K, p.b), sc["init"]


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("kernel", [opt.L2, opt.huber(2.0)], ids=lambda k: k.name)
def test_the_block_sparse_solve_reaches_the_dense_minimum(native, kernel):
    p, s = passing_cameras(outliers=0.02 if kernel != opt.L2 else 0.0)
    held = [0, 1]
    with contextlib.nullcontext() if native else _native.off():
        a, ha = ba.solve(p, s, kernel, fixed=held, sparse=False)
        b, hb = ba.solve(p, s, kernel, fixed=held, sparse=True)
        wa, wb = ha.weakest, hb.weakest
    assert ha.converged and hb.converged and ha.status == hb.status
    assert abs(hb.cost[-1] / ha.cost[-1] - 1) <= 1e-9 and np.allclose(a.T, b.T, atol=1e-6) and np.allclose(a.X, b.X, atol=1e-5)
    assert np.array_equal(b.T[held], s.T[held] @ np.eye(4))
    assert abs(wb.sigma / wa.sigma - 1) <= 1e-6


def test_the_block_sparse_solve_says_that_a_free_gauge_is_singular():
    p, s = passing_cameras()
    for sparse in (False, True):
        out, h = ba.solve(p, s, sparse=sparse)
        assert h.status == "singular" and h.weakest.unseen >= 6
    assert ba.solve(p, s, fixed=ba.gauge_fix(p, s), sparse=True)[1].status != "singular"


def test_the_rule_takes_the_sparse_form_only_where_it_pays(monkeypatch):
    p, s = passing_cameras(n=60)
    C, P = len(s.T), len(s.X)
    assert type(ba._reduced(p, C, P)) is not ba._Reduced                                       # few cameras
    monkeypatch.setattr(solve, "_FROM", 1)
    monkeypatch.setattr(solve, "_FROM_NUMPY", 1)
    assert type(ba._reduced(p, C, P)) is ba._Reduced
    assert ba._reduced(p, C, P, sparse=False) is None
    monkeypatch.setattr(solve, "_SHARE", 0.01)                                # fuller than the rule allows
    assert type(ba._reduced(p, C, P)) is not ba._Reduced
    full = ba.synthetic_scene(n_cams=8, n_pts=50, stereo=True)["prob"]        # every camera sees every point
    assert type(ba._reduced(full, 8, 50)) is not ba._Reduced and ba._reduced(full, 8, 50, sparse=True) is not None
    with pytest.raises(ValueError, match="None, True or False"):
        ba.solve(p, s, sparse="dense")


@pytest.mark.skipif(_native.load("chol") is None, reason="without the compiled factorisation its factor is not known beforehand")
def test_the_rule_asks_for_the_size_of_the_factor(monkeypatch):
    """Cameras that share points at random: few blocks of S are filled, and much more of its factor."""
    rng = np.random.default_rng(0)
    pj = np.repeat(np.arange(200), 3)
    ci = np.concatenate([rng.choice(100, 3, replace=False) for _ in range(200)])
    p = ba.BA(ci, pj, np.zeros((600, 2)))
    monkeypatch.setattr(solve, "_FROM", 1)
    form = ba._reduced(p, 100, 200, sparse=True)
    fill, share = (2 * len(form.cols) - 100) / 100 ** 2, form.matrix.chol.n_L / form.matrix.n ** 2
    assert fill < 0.25 < share                                                # passes the count of blocks, not of the factor
    monkeypatch.setattr(solve, "_SHARE", 0.25)
    assert type(ba._reduced(p, 100, 200)) is not ba._Reduced
    monkeypatch.setattr(solve, "_SHARE", 1.0)
    assert type(ba._reduced(p, 100, 200)) is ba._Reduced


def test_a_factor_that_does_not_fit_the_budget_is_never_made(monkeypatch):
    """100 cameras that share points at random: the factor has some 600^2 / 2 numbers of 8 bytes or more, 1.4 MB."""
    rng = np.random.default_rng(0)
    pj = np.repeat(np.arange(200), 3)
    ci = np.concatenate([rng.choice(100, 3, replace=False) for _ in range(200)])
    p = ba.BA(ci, pj, np.zeros((600, 2)))
    monkeypatch.setattr(solve, "_FROM", 1)
    monkeypatch.setattr(solve, "_FROM_NUMPY", 1)
    monkeypatch.setattr(solve, "_SHARE", 1.0)
    monkeypatch.setattr(solve, "_SHARE_NUMPY", 1.0)
    monkeypatch.setattr(solve, "_DENSE_TO", 500)                               # dense is out
    assert type(ba._reduced(p, 100, 200)) is ba._Reduced
    for mb, form in (("20", ba._Reduced), ("0.5", ba._Iterative)):
        monkeypatch.setenv("SLAMFOUNDRY_MEMORY", str(float(mb) / 1000))
        assert type(ba._reduced(p, 100, 200)) is form
    monkeypatch.setattr(solve, "available", lambda: 5e5)
    for asked in (dict(sparse=True), dict(sparse=False), dict(pcg=False)):     # asked for, and the machine has not enough left: said, not tried
        with pytest.raises(MemoryError, match="GB"):
            ba._reduced(p, 100, 200, **asked)
    for bad in ("much", "0", "-1", "nan", "inf"):
        monkeypatch.setenv("SLAMFOUNDRY_MEMORY", bad)
        with pytest.raises(ValueError, match="SLAMFOUNDRY_MEMORY"):
            ba._reduced(p, 100, 200)


def test_a_matrix_beyond_32_bits_is_refused_before_anything_is_made():
    """Two variables of 40000 unknowns: 3.2e9 numbers with the blocks on the diagonal, more than an int32 counts."""
    i, j, sizes = np.array([0, 0, 1]), np.array([0, 1, 1]), np.full(2, 40000)
    with pytest.raises(ValueError, match="32 bits"):
        solve._Sparse(i, j, sizes, np.arange(3) * 40000 ** 2, np.full(3, 40000))
    with pytest.raises(MemoryError, match="GB"):
        solve._Sparse(i, j, sizes, np.arange(3) * 40000 ** 2, np.full(3, 40000), 1e9)


# ---------------------------------------------------------------- S not formed: conjugate gradients

@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("kernel", [opt.L2, opt.huber(2.0)], ids=lambda k: k.name)
def test_conjugate_gradients_reach_the_dense_minimum(native, kernel):
    p, s = passing_cameras(outliers=0.02 if kernel != opt.L2 else 0.0)
    held = [0, 1]
    with contextlib.nullcontext() if native else _native.off():
        a, ha = ba.solve(p, s, kernel, fixed=held, sparse=False)
        b, hb = ba.solve(p, s, kernel, fixed=held, pcg=True)
    assert ha.converged and hb.converged
    assert abs(hb.cost[-1] / ha.cost[-1] - 1) <= 1e-9 and np.allclose(a.T, b.T, atol=1e-6) and np.allclose(a.X, b.X, atol=1e-5)
    assert np.array_equal(b.T[held], s.T[held] @ np.eye(4))
    assert hb.weakest is None and hb.status == hb.stop                        # no S, no factorisation of H


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("cdim", [6, 9, 7])
def test_conjugate_gradients_solve_the_reduced_system(cdim, native, monkeypatch):
    """One damped system against the dense solve: blocks of 6 and of 9, a held camera, a held coordinate, a camera without
    observations."""
    rng = np.random.default_rng(0)
    C, P = 7, 40
    ci, pj = rng.integers(0, C - 1, 200), rng.integers(0, P, 200)             # the last camera sees nothing
    Jc, Jp = rng.standard_normal((200, 2, cdim)), rng.standard_normal((200, 2, 3))
    U, V = np.tile(0.5 * np.eye(cdim), (C, 1, 1)), np.tile(0.5 * np.eye(3), (P, 1, 1))
    np.add.at(U, ci, Jc.swapaxes(1, 2) @ Jc)
    np.add.at(V, pj, Jp.swapaxes(1, 2) @ Jp)
    W, gc, gp = Jc.swapaxes(1, 2) @ Jp, rng.standard_normal((C, cdim)), rng.standard_normal((P, 3))
    free = ba.free_mask(C, cdim, [2])
    free[3 * cdim + 1] = False                                                # one coordinate of a camera too
    want = ba.schur_solve(U, V, W, ci, pj, gc, gp, free)
    if not native:
        monkeypatch.setattr(_native, "load", lambda name: None)
    form = ba._Iterative(ci, pj, C, P)
    form.eta = 1e-12
    got = form.step(U, V, W, gc, gp, free)
    assert all(np.abs(g - w).max() <= 1e-9 * np.abs(w).max() for g, w in zip(got, want))
    assert not got[0][~free].any()
    form.eta, form.most = 1e-8, 1
    with pytest.raises(np.linalg.LinAlgError, match="tolerance"):
        form.step(U, V, W, gc, gp, free)
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        form.step(-U, V, W, gc, gp, free)


@pytest.mark.skipif(_native.load("ba") is None, reason="the kernel ba is not built")
def test_the_compiled_conjugate_gradients_take_the_steps_of_the_numpy_ones():
    """One product after the other: the same solution and residual after 1, 2, 5 and 20 of them."""
    p, s = passing_cameras(n=12)
    free = ba.free_mask(12, 6, ba.gauge_fix(p, s, False))
    U, V, W, gc, gp = ba.normal_blocks(p, s, opt.L2, 12, len(s.X))
    U, V = U + np.eye(6), V + np.eye(3)
    for most in (1, 2, 5, 20):
        got = []
        for native in (True, False):
            form = ba._Iterative(p.ci, p.pj, 12, len(s.X))
            form.most, form.eta = most, 0.1
            form._judge = lambda x, n, start, end: (x, n, start, end)
            with contextlib.nullcontext() if native else _native.off():
                solve_, b, _ = form.factor(U, V, W, gc, gp, free)
                got.append((b, *solve_(np.where(free, b, 0.0))))
        (b, x, n, start, end), (b0, x0, n0, start0, end0) = got
        assert n == n0 and np.abs(b - b0).max() <= 1e-11 * np.abs(b0).max() and np.abs(x - x0).max() <= 1e-9 * np.abs(x0).max()
        assert abs(start / start0 - 1) < 1e-10 and abs(end / end0 - 1) < 1e-6


@pytest.mark.skipif(_native.load("ba") is None, reason="the kernel ba is not built")
@pytest.mark.parametrize("allowed", [0, 1, 6, None])
def test_conjugate_gradients_on_trial_hand_over_to_the_dense_form(allowed, monkeypatch):
    """However few products a solve may take, the end is that of the dense form, with its look for unmeasured directions."""
    sc = ba.synthetic_scene(n_cams=12, n_pts=80, stereo=True)
    p, s = sc["prob"], sc["init"]
    held = ba.gauge_fix(p, s, False)
    a, ha = ba.solve(p, s, fixed=held, sparse=False)
    assert "products" not in ha
    monkeypatch.setattr(solve, "_FROM", 1)
    make, dense = ba._Iterative.__init__, []
    schur = ba.schur_solve
    monkeypatch.setattr(ba, "schur_solve", lambda *a: dense.append(1) or schur(*a))

    def allow(self, *a):
        make(self, *a)
        assert self.trial and self.most >= 20
        self.most = self.most if allowed is None else allowed
    monkeypatch.setattr(ba._Iterative, "__init__", allow)
    b, hb = ba.solve(p, s, fixed=held)
    assert hb.converged and hb.status == ha.status and hb.failures == []
    assert abs(hb.cost[-1] / ha.cost[-1] - 1) <= 1e-9 and np.allclose(a.T, b.T, atol=1e-6) and np.allclose(a.X, b.X, atol=1e-5)
    assert abs(hb.weakest.sigma / ha.weakest.sigma - 1) < 1e-6
    assert bool(dense) == (allowed is not None) and hb["products"] >= (allowed or 0)


def test_a_step_that_conjugate_gradients_left_early_is_in_the_report(monkeypatch):
    p, s = passing_cameras()
    whole = ba.solve(p, s, fixed=[0, 1], pcg=True)[1]
    assert whole.failures == [] and whole["products"] > whole["factorisations"]
    make = ba._Iterative.__init__

    def hasty(self, *a):
        make(self, *a)
        self.most = 2
    monkeypatch.setattr(ba._Iterative, "__init__", hasty)
    rep = ba.solve(p, s, fixed=[0, 1], pcg=True, max_iter=5)[1]
    assert rep.failures and all("after 2 steps, 0.1 was asked" in said for _, said in rep.failures)
    assert {k for k, _ in rep.failures} <= set(range(5)) and len(rep.failures) <= rep["factorisations"]


def test_the_rule_for_conjugate_gradients(monkeypatch):
    sc = ba.synthetic_scene(n_cams=8, n_pts=50, stereo=True)                   # every camera sees every point
    p, s = sc["prob"], sc["init"]
    monkeypatch.setattr(solve, "_FROM", 1)
    monkeypatch.setattr(solve, "_FROM_NUMPY", 1)
    if _native.load("ba"):                                                     # dense would fit: on trial, and only with the kernel
        assert ba._reduced(p, 8, 50).trial
    with _native.off():
        assert ba._reduced(p, 8, 50) is None
    assert ba._reduced(p, 8, 50, sparse=False) is None
    monkeypatch.setattr(solve, "_DENSE_TO", 47)                                # 48 camera unknowns do not fit
    assert isinstance(ba._reduced(p, 8, 50), ba._Iterative) and not ba._reduced(p, 8, 50).trial
    assert ba._reduced(p, 8, 50, pcg=False) is None
    assert not isinstance(ba._reduced(p, 8, 50, sparse=True), ba._Iterative)
    assert ba.solve(p, s, fixed=ba.gauge_fix(p, s))[1].weakest is None
    with pytest.raises(ValueError, match="leave sparse"):
        ba.solve(p, s, sparse=True, pcg=True)
    with pytest.raises(ValueError, match="pcg is None"):
        ba.solve(p, s, pcg="yes")
