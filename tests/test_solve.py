"""slamfoundry.solve, design rows 2.2 (development graphs) and 2.3. Known answers: nullities derived by hand from the
symmetries of each problem, a dense solve of the same normal equations, opt.solve and ba.solve (slamfoundry 1, another
path to the same minimum), the noise-free truth, and the scipy solution of a linear problem."""
import contextlib
import pickle
import tracemalloc

import numpy as np
import pytest
from slamfoundry import _native, ba, factors as fa, opt, solve
from slamfoundry.core import lie as cl
from slamfoundry.graph import SE2, PoseGraph

SEEDS = (1, 2301, 2302)            # 1 was used during development; the other two were first run for row 2.3


# ---------------- problems whose nullity is known by hand ----------------

def graph_(rng, G, n, loops=0, parts=1, hold=False, prior=False, positions=(), line=False, noise=1.0):
    """A chain of n poses per part with random closures; positions: poses with a position fix. A straight line (line)
    puts every pose on the x axis. Returns (Problem, start)."""
    s = np.full(G.dim, 0.02) * noise
    step = np.zeros((n * parts, G.dim))
    step[:, 0] = 1.0
    if not line:
        step += rng.normal(0, 0.3, step.shape) * (np.arange(G.dim) < 6)
    X = [np.eye(G.exp(np.zeros(G.dim)).shape[0])]
    for d in step[1:]:
        X.append(X[-1] @ G.exp(d))
    X = np.array(X)
    i = np.concatenate([np.arange(k * n, (k + 1) * n - 1) for k in range(parts)])
    j = i + 1
    for _ in range(loops):
        a, b = np.sort(rng.choice(n, 2, replace=False)) + n * rng.integers(parts)
        i, j = np.r_[i, a], np.r_[j, b]
    Z = G.inv(X[i]) @ X[j] @ G.exp(rng.normal(size=(len(i), G.dim)) * s)
    sig = fa.Noise.sigmas(np.full(G.dim, 0.02))
    fs = [fa.Between(G, "x", i, j, Z, sig)]
    first = np.arange(parts) * n
    if prior:
        fs.append(fa.Prior(G, "x", first, X[first], sig))
    if len(positions):
        k = 2 if G.dim == 3 else 3
        fs.append(fa.Position(G, "x", positions, X[positions, :k, k] + rng.normal(0, 0.02, (len(positions), k)) * noise,
                              fa.Noise.sigmas(np.full(k, 0.02))))
    X0 = X @ G.exp(rng.normal(size=(len(X), G.dim)) * 0.02 * noise)
    return solve.Problem({"x": G}, fs, {"x": first if hold else []}), {"x": X0}


def untouched(rng, held):
    p, v = graph_(rng, cl.SE3, 10, hold=True)
    v["x"] = np.concatenate([v["x"], np.eye(4)[None]])
    return solve.Problem(p.manifolds, p.factors, {"x": [0, 10] if held else [0]}), v


def scene(rng, stereo, n_cams, n_pts, fix=None):
    sc = ba.synthetic_scene(n_cams, n_pts, stereo=stereo, seed=int(rng.integers(1 << 30)))
    s = sc["init"]
    fixed = {None: (), "all": ba.gauge_fix(sc["prob"], s, not stereo), "camera": [0]}[fix]
    return ba.to_core(sc["prob"], s, fixed=fixed)


def seen_once(rng, held):
    """Cameras 0 and 1 at the truth and held; three extra points seen by camera 2 only: each has a free depth."""
    sc = ba.synthetic_scene(5, 40, seed=int(rng.integers(1 << 30)))
    b, s = sc["prob"], sc["init"]
    keep = (b.pj >= 3) | (b.ci == 2)
    p, v = ba.to_core(ba.BA(b.ci[keep], b.pj[keep], b.z[keep], 1.0, b.K), s, fixed=[0, 1])
    return (solve.Problem(p.manifolds, p.factors, {**p.fixed, "X": [0, 1, 2]}, "X") if held else p), v


def bal_scene(rng, fix):
    """The synthetic arc seen by BAL cameras (looking along -z, own focal length and distortion)."""
    sc = ba.synthetic_scene(6, 60, seed=int(rng.integers(1 << 30)))
    b, t = sc["prob"], sc["truth"]
    T = np.diag([1.0, -1, -1, 1]) @ t.T
    c = np.c_[rng.uniform(600, 800, 6), rng.normal(0, 0.05, 6), rng.normal(0, 0.01, 6)]
    z = ba.bal_blocks(T[b.ci], t.X[b.pj], c[b.ci], 0.0, jac=False) + rng.normal(size=(len(b.ci), 2))
    p, s = ba.BA(b.ci, b.pj, z), ba.State(T, t.X + rng.normal(0, 0.05, t.X.shape), c)
    return ba.to_core(p, s, fixed=ba.gauge_fix(p, s) if fix else ())


S2, S3, M3 = cl.SE2, cl.SE3, cl.Sim3
# name: (nullity by hand, the free problem, the copy with that freedom removed); r is the random generator
PLANTED = {
    "SE(3) chain": (6, lambda r: graph_(r, S3, 50), lambda r: graph_(r, S3, 50, hold=True)),
    "SE(3) loops": (6, lambda r: graph_(r, S3, 30, 10), lambda r: graph_(r, S3, 30, 10, prior=True)),
    "SE(2) chain": (3, lambda r: graph_(r, S2, 100), lambda r: graph_(r, S2, 100, hold=True)),
    "SE(2) loops": (3, lambda r: graph_(r, S2, 60, 20), lambda r: graph_(r, S2, 60, 20, prior=True)),
    "Sim(3) loops": (7, lambda r: graph_(r, M3, 20, 8), lambda r: graph_(r, M3, 20, 8, hold=True)),
    "two maps": (12, lambda r: graph_(r, S3, 20, 5, parts=2), lambda r: graph_(r, S3, 20, 5, parts=2, hold=True)),
    "one position fix": (3, lambda r: graph_(r, S3, 20, positions=[4]),
                         lambda r: graph_(r, S3, 20, positions=[4, 9, 15])),
    "two position fixes": (1, lambda r: graph_(r, S3, 20, positions=[4, 15]),
                           lambda r: graph_(r, S3, 20, positions=[4, 9, 15])),
    "straight road with GNSS": (1, lambda r: graph_(r, S3, 20, positions=np.arange(20), line=True, noise=0.0),
                                lambda r: graph_(r, S3, 20, positions=np.arange(20), line=True, noise=0.0, hold=True)),
    "SE(2), one position fix": (1, lambda r: graph_(r, S2, 40, positions=[7]),
                                lambda r: graph_(r, S2, 40, positions=[7, 30])),
    "untouched pose": (6, lambda r: untouched(r, False), lambda r: untouched(r, True)),
    "mono BA": (7, lambda r: scene(r, False, 5, 40), lambda r: scene(r, False, 5, 40, "all")),
    "stereo BA": (6, lambda r: scene(r, True, 5, 40), lambda r: scene(r, True, 5, 40, "all")),
    "mono BA, camera 0 held": (1, lambda r: scene(r, False, 6, 50, "camera"), lambda r: scene(r, False, 6, 50, "all")),
    "points seen once": (3, lambda r: seen_once(r, False), lambda r: seen_once(r, True)),
    "BAL cameras": (7, lambda r: bal_scene(r, False), lambda r: bal_scene(r, True)),
    "SE(3) chain of 300": (6, lambda r: graph_(r, S3, 300), lambda r: graph_(r, S3, 300, hold=True)),
    "SE(3) loops, 6000 unknowns": (6, lambda r: graph_(r, S3, 1000, 300), lambda r: graph_(r, S3, 1000, 300, hold=True)),
    "SE(2) loops, 4500 unknowns": (3, lambda r: graph_(r, S2, 1500, 400), lambda r: graph_(r, S2, 1500, 400, prior=True)),
    "stereo BA, 2148 unknowns": (6, lambda r: scene(r, True, 8, 700), lambda r: scene(r, True, 8, 700, "all")),
}


@pytest.mark.parametrize("name", PLANTED)
def test_nullity_is_the_hand_derived_one(name):
    want, *make = PLANTED[name]
    for seed in SEEDS:
        for k, expected in enumerate((want, 0)):
            p, v = make[k](np.random.default_rng([seed, list(PLANTED).index(name), k]))
            x, rep = solve.solve(p, v, max_iter=50, f_tol=1e-12)
            print(f"{name} seed {seed} {'fixed' if k else 'free'}: {rep.nullity} (want {expected}) by {rep.nullity_from}, "
                  f"sure {rep.nullity_sure}, {rep.unknowns} unknowns, stop {rep.stop}, {rep.accepted}+{rep.rejected} steps, {len(rep.failures)} failures")
            assert rep.nullity == expected and rep.converged and np.isfinite(rep.cost[-1])



def test_long_open_chain_is_flagged_not_mistaken_for_gauge():
    """10000 poses, no closure, pose 0 held: nothing is unseen, but the bending of the far end is almost so."""
    p, v = graph_(np.random.default_rng(5), S3, 10000, hold=True)
    assert solve.nullity(p, v) == (0, "ldl", False)


# ---------------- the solver ----------------

def test_a_step_solves_the_full_normal_equations():
    """Schur (points eliminated) and sparse paths against a dense solve of (J^T J + mu D) dx = -J^T r."""
    r = np.random.default_rng(2310)
    for p, v in (scene(r, True, 6, 80, "all"), bal_scene(r, True), graph_(r, S3, 40, 10, hold=True)):
        st = p.structure(v)
        H = st.assemble(p, v)
        D = np.r_[H[0][st.diag], np.einsum("pii->pi", H[2]).ravel()]
        J = solve.jacobian(p, v).toarray()
        res = np.concatenate([f.residual(v).ravel() for f in p.factors])
        free = np.concatenate([st.free[t].ravel() for t in st.kept + ([st.elim] if st.elim else [])])
        A = J.T @ J
        q = 1 / np.sqrt(np.diag(A) * 1.01)                            # unit diagonal: focal lengths against radians
        x = q * np.linalg.solve((A + 0.01 * np.diag(np.diag(A))) * q[:, None] * q, -q * (J.T @ res))
        dx = st.step(H, 0.01, D)
        assert np.abs(dx[free] - x).max() < 1e-9 * np.abs(x).max() and not dx[~free].any()


def test_pose_graph_reaches_slamfoundry_1s_minimum():
    for d, seed in ((2, 2311), (3, 2312)):
        r = np.random.default_rng(seed)
        p, v = graph_(r, S2 if d == 2 else S3, 80, 25)
        f = p.factors[0]
        L = np.diag(f.noise.L)
        g = PoseGraph(opt.lie.SE3 if d == 3 else SE2, 80,
                      [(a, b, z, L) for a, b, z in zip(f.keys[0][1], f.keys[1][1], f.G.inv(f.Zinv))], fixed=[0])
        for kernel in (opt.L2, opt.huber(3.55)):                    # 3.55: sqrt of the 95 % point of chi2(6)
            X, h = opt.solve(g, v["x"], kernel=kernel)
            V, rep = solve.solve(solve.from_pose_graph(g, kernel), v)
            assert rep.converged and rep.nullity == 0
            assert abs(rep.cost[-1] / h["cost"][-1] - 1) < 1e-12 and np.abs(V["x"] - X).max() < 1e-6


def test_two_factors_with_their_own_kernels_equal_opt_with_a_mask():
    """A false closure under Cauchy, odometry under least squares: robust.on_loops does it with a mask."""
    from slamfoundry import robust
    r = np.random.default_rng(2313)
    p, v = graph_(r, S3, 40, 6, hold=True)
    f, I = p.factors[0], fa.Noise.sigmas(np.full(6, 0.02))
    i, j, Z = f.keys[0][1], f.keys[1][1], f.G.inv(f.Zinv)
    Z[-1] = Z[-1] @ S3.exp(np.array([3.0, 0, 0, 0, 0, 0.5]))
    odo = j == i + 1
    q = solve.Problem({"x": S3}, [fa.Between(S3, "x", i[s], j[s], Z[s], I, k) for s, k in ((odo, opt.L2), (~odo, opt.cauchy(3.0)))],
                      {"x": [0]})
    g = PoseGraph(opt.lie.SE3, 40, [(a, b, z, np.eye(6) / 0.02) for a, b, z in zip(i, j, Z)], fixed=[0])
    X, h = opt.solve(g, v["x"], kernel=robust.on_loops(opt.cauchy(3.0), ~odo))
    V, rep = solve.solve(q, v)
    assert abs(rep.cost[-1] / h["cost"][-1] - 1) < 1e-10 and np.abs(V["x"] - X).max() < 1e-6


def test_held_coordinates_do_not_move_and_the_structure_is_reused():
    p, v = scene(np.random.default_rng(2314), False, 5, 40, "all")
    st = p.structure(v)
    x, rep = solve.solve(p, v)
    assert p.structure(x) is st and rep.held == 7
    assert np.array_equal(x["T"][0], v["T"][0])
    c = int(np.flatnonzero(p.fixed["T"][1])[0])
    assert abs(v["T"][1, :3, :3].T @ (x["T"][1] - v["T"][1])[:3, 3])[c] > 0          # the hold is of a tangent, per step


def test_the_report_names_a_failure_instead_of_inventing_a_step():
    class Cliff(fa.Factor):
        """r = 1 - x, not finite beyond x = 0.5: the first full step lands there."""
        def error(self, x, jac=True):
            return np.where(x > 0.5, np.nan, 1 - x), [-np.ones((len(x), 1, 1))] if jac else None
    p = solve.Problem({"x": 1}, [Cliff([("x", [0])], fa.Noise.sigmas(np.ones(1)))])
    x, rep = solve.solve(p, {"x": np.zeros((1, 1))}, max_iter=60)
    assert rep.failures and rep.failures[0][1] == "the cost is not finite after the step"
    assert np.isfinite(rep.cost).all() and 0.4 < x["x"][0, 0] <= 0.5 and rep.rejected >= len(rep.failures)


def test_a_sign_flipped_jacobian_is_not_reported_as_convergence():
    """Every step then climbs: LM rejects until the damped step is below dx_tol. Known answers: the right Jacobian on
    the same data converges, in slamfoundry 1 (opt and ba) and in the core."""
    r = np.random.default_rng(2315)
    p, v = graph_(r, S3, 40, 10, hold=True)

    class Flipped(fa.Between):
        def error(self, *x, jac=True):
            e, J = super().error(*x, jac=jac)
            return e, [-j for j in J] if jac else None
    f = p.factors[0]
    bad = Flipped(S3, "x", f.keys[0][1], f.keys[1][1], S3.inv(f.Zinv), f.noise)
    _, rep = solve.solve(solve.Problem(p.manifolds, [bad], p.fixed), v)
    assert not rep.converged and rep.stop == "step" and rep.accepted == 0 and rep.rejected > 5
    assert solve.solve(p, v)[1].converged

    g = PoseGraph(opt.lie.SE3, 40, [(a, b, z, np.eye(6) / 0.02) for a, b, z in zip(f.keys[0][1], f.keys[1][1], S3.inv(f.Zinv))],
                  fixed=[0])
    good = opt.solve(g, v["x"])[1]
    right = g.jacobian
    g.jacobian = lambda X: -right(X)
    assert good["converged"] and not opt.solve(g, v["x"])[1]["converged"]

    sc = ba.synthetic_scene(5, 40, stereo=True, seed=2316)
    b, s = sc["prob"], sc["init"]
    assert ba.solve(b, s, fixed=[0])[1]["converged"]
    blocks = b.blocks
    b.blocks = lambda s: (lambda r, Jc, Jp: (r, -Jc, -Jp))(*blocks(s))
    assert not ba.solve(b, s, fixed=[0])[1]["converged"]


def test_noise_free_problems_converge_with_and_without_a_gauge():
    """The cost goes to 0, so nothing relative to it can be judged: the gradient or the step must. Stopping at a scaled
    gradient of 1e-10 leaves at most F = N (1e-10)^2 / (2 lambda), lambda the smallest non-zero eigenvalue of the
    scaled H."""
    for hold in (True, False):
        p, v = graph_(np.random.default_rng(2317), S3, 40, 10, hold=hold, noise=0.0)
        v["x"][1:] = v["x"][1:] @ S3.exp(np.random.default_rng(2318).normal(size=(39, 6)) * 0.01)
        x, rep = solve.solve(p, v)
        J = solve.jacobian(p, x).toarray()
        lam = np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False)[J.shape[1] - (0 if hold else 6) - 1] ** 2
        assert rep.converged and rep.cost[-1] <= J.shape[1] * 1e-20 / (2 * lam), (rep, lam)


def test_a_real_graph_converges():
    """parking-garage from its file's start, cost of design row 2.2 (GTSAM's exact-Jacobian LM: 0.634192399632)."""
    import os
    from slamfoundry.graph import read_g2o
    path = os.path.join(os.environ.get("SLAM_EXTRA", ""), "g2o", "parking-garage.g2o")
    if not os.path.exists(path):
        pytest.skip("SLAM_EXTRA/g2o is not there")
    g = read_g2o(path)
    x, rep = solve.solve(solve.from_pose_graph(PoseGraph(g["G"], g["n"], g["factors"], fixed=[0])), {"x": g["X0"]})
    assert rep.converged and rep.nullity == 0 and abs(rep.cost[-1] - 0.634192399632) < 1e-11
    _, rep = solve.solve(solve.from_pose_graph(PoseGraph(g["G"], g["n"], g["factors"], fixed=[0])), {"x": g["X0"]}, max_iter=2)
    assert rep.stop == "max_iter" and not rep.converged


def test_a_factor_that_touches_two_eliminated_variables_is_refused():
    f = fa.Between(S3, "x", [0], [1], np.eye(4)[None], fa.Noise.sigmas(np.ones(6)))
    with pytest.raises(ValueError, match="cannot be eliminated"):
        solve.Problem({"x": S3}, [f], eliminate="x")


def test_the_report_judges_the_stated_noise():
    """graph_ draws its errors from the noise that its factors state, so chi2 follows a chi-squared law with dof degrees of
    freedom: the sum over 40 graphs lies within 4 of its standard deviations. Noise stated a third too small must show."""
    n, loops, total, free = 30, 12, 0.0, 0
    for seed in range(40):
        for hold in (True, False):
            p, v = graph_(np.random.default_rng(5000 + seed), S2, n, loops, hold=hold)
            _, rep = solve.solve(p, v)
            assert rep.converged and rep.dof == 3 * (n - 1 + loops) - 3 * (n - 1)      # 3 per edge, 3 per pose but the gauge
            assert rep.chi2 == 2 * rep.cost[-1]
        total, free = total + rep.chi2, free + rep.dof
    assert abs(total - free) < 4 * np.sqrt(2 * free), (total, free)
    f = p.factors[0]
    p.factors[0] = fa.Between(S2, "x", f.keys[0][1], f.keys[1][1], f.G.inv(f.Zinv), fa.Noise.sigmas(1 / f.noise.L / 1.5))
    _, wrong = solve.solve(p, v)
    assert abs(wrong.chi2 / rep.chi2 - 1.5**2) < 0.05
    p.factors[0] = fa.Between(S2, "x", f.keys[0][1], f.keys[1][1], f.G.inv(f.Zinv), f.noise, opt.huber(1.0))
    _, robust_ = solve.solve(p, v)
    assert robust_.chi2 is None and robust_.dof is None


@pytest.mark.parametrize("G", [S2, S3], ids=["SE2", "SE3"])
def test_the_end_does_not_depend_on_the_last_bit(G):
    """Near the minimum rounding decides whether the cost falls. Steps rejected for that raised the damping, and the small step that
    followed passed for an arrival; the distance to the minimum was then a matter of luck."""
    p, v = graph_(np.random.default_rng(7), G, 60, 25, hold=True)
    ends = []
    for k in range(8):
        x = v["x"].copy()
        x[1:, :-1, -1] *= 1 + np.random.default_rng(k).choice([-1, 1], x[1:, :-1, -1].shape) * 2.0**-53
        y, rep = solve.solve(p, {"x": x})
        assert rep.converged and rep.stop in ("gradient", "cost", "step")
        st = p.structure(y)
        H = st.assemble(p, y)
        ends.append(np.abs(st.step(H, 0.0, st.gradient_and_scale(H)[1])).max())                # what an undamped step still changes
    assert max(ends) < 1e-9


@pytest.mark.parametrize("where", ["start", "later"])
def test_a_jacobian_that_is_not_finite_ends_the_solve_with_a_report(where):
    """r = |x - b| - 1 has no Jacobian at x = b. From b itself the solve cannot move; from 0 the step for the other factor, r = 10 (x - b), lands
    on b exactly, with a finite cost there."""
    b = np.array([[3.0, 4.0]])

    class Range(fa.Factor):
        def error(self, x, jac=True):
            n = np.linalg.norm(x - b, axis=1)[:, None]
            with np.errstate(invalid="ignore"):
                return n - 1, [((x - b) / n)[:, None, :]] if jac else None

    class At(fa.Factor):
        def error(self, x, jac=True):
            return np.where(np.abs(x - b) < 1e-2, 0.0, x - b), [np.eye(2)[None]] if jac else None
    f = [At([("x", [0])], fa.Noise.sigmas([1e-6, 1e-6])), Range([("x", [0])], fa.Noise.sigmas([1.0]))]
    p = solve.Problem({"x": 2}, f)
    x0 = b if where == "start" else np.zeros((1, 2))
    if where == "later":                                               # land on b, whatever the damping
        p.retract = lambda values, dx: {"x": b.copy()}
    x, rep = solve.solve(p, {"x": x0})
    assert rep.stop == "not finite" and not rep.converged and rep.nullity is None and rep.chi2 is None
    assert rep.accepted == (where == "later") and np.array_equal(x["x"], b)
    assert "factor 1, Range: the Jacobian of its key 0 (x) is not finite in 1 of 1 measurements, first 0" in rep.failures[-1][1]


# ---------------- the reduced matrix as its non-zero blocks ----------------

def passing(bal, between=False):
    """A problem with points eliminated in which each point is seen by 4 of 24 cameras in a row. Stereo: kept variables
    T (6); BAL: T (6) and c (3), blocks of two sizes. between: also factors from each camera to the one 12 further on, which
    put blocks into S where no point is shared."""
    sc = ba.synthetic_scene(n_cams=24, n_pts=300, stereo=True, seed=3)
    p, s = sc["prob"], sc["init"]
    first = p.pj % 21
    keep = (p.ci >= first) & (p.ci < first + 4)
    prob = ba.BA(p.ci[keep], p.pj[keep], p.z[keep], p.s[keep], p.K, p.b)
    if bal:
        flip = np.diag([1.0, -1, -1, 1])
        T, c = flip @ s.T, np.tile([p.K[0, 0], 0.0, 0.0], (24, 1))
        truth = flip @ sc["truth"].T
        z = ba.bal_blocks(truth[prob.ci], sc["truth"].X[prob.pj], c[prob.ci], np.zeros(2), jac=False)
        rng = np.random.default_rng(0)
        prob = ba.BA(prob.ci, prob.pj, z + rng.normal(0, 1, z.shape))
        s = ba.State(T, s.X, c)
    core, values = ba.to_core(prob, s, fixed=ba.gauge_fix(prob, s, scale=bal))
    if between:
        i = np.arange(12)
        T = values["T"]
        f = fa.Between(cl.SE3, "T", i, i + 12, cl.SE3.inv(T[i]) @ T[i + 12], fa.Noise.sigmas(np.full(6, 0.1)))
        core = solve.Problem(core.manifolds, [*core.factors, f], core.fixed, eliminate="X")
    return core, values


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("bal, between", [(False, False), (True, False), (False, True)])
def test_the_block_sparse_elimination_reaches_the_dense_minimum(native, bal, between):
    prob, v = passing(bal, between)
    with contextlib.nullcontext() if native else _native.off():
        a, ha = solve.solve(prob, v, sparse=False, rank=False)
        assert not prob.structure(v).form
        b, hb = solve.solve(prob, v, sparse=True, rank=False)
        matrix = prob.structure(v).form[2]
        x = np.random.default_rng(1).standard_normal(matrix.n)
        st = prob.structure(v)
        H = st.assemble(prob, b)
        D = st.gradient_and_scale(H)[1]
        rhs = np.random.default_rng(2).standard_normal(len(D))
        step = st.factor(H, 1e-3, D)(rhs)
        st.choose(False)
        assert np.abs(step - st.factor(H, 1e-3, D)(rhs)).max() <= 1e-9 * np.abs(step).max()   # one linear system
    assert ha.converged and hb.converged and abs(hb.cost[-1] / ha.cost[-1] - 1) <= 1e-9
    assert all(np.allclose(a[k], b[k], atol=1e-5) for k in a)
    assert matrix.n == st.N and len(matrix.ind) < matrix.n * (matrix.n + 1) // 2         # blocks of S are left out


class Offsets(fa.Factor):
    """r = X - t_i + t_j / 2 - z: an eliminated point that meets two variables of one type, at times the same one twice."""

    def __init__(self, i, j, p, z):
        super().__init__([("T", i), ("T", j), ("X", p)], fa.Noise.sigmas(np.ones(3)))
        self.z = z

    def error(self, Ti, Tj, X, jac=True):
        r = X - Ti[:, :3, 3] + 0.5 * Tj[:, :3, 3] - self.z
        if not jac:
            return r, None
        O = np.zeros((len(r), 3, 3))
        return r, [np.concatenate([-Ti[:, :3, :3], O], 2), np.concatenate([0.5 * Tj[:, :3, :3], O], 2),
                   np.broadcast_to(np.eye(3), O.shape)]


class Tied(fa.Factor):
    """r = s - (x, y) of a pose's position: a second kept type that no point meets."""

    def __init__(self, i):
        super().__init__([("s", i), ("T", i)], fa.Noise.sigmas(np.full(2, 0.5)))

    def error(self, s, T, jac=True):
        r = s - T[:, :2, 3]
        return r, [np.broadcast_to(np.eye(2), (len(r), 2, 2)), np.concatenate([-T[:, :2, :3], np.zeros((len(r), 2, 3))], 2)] if jac else None


@pytest.mark.parametrize("types", [1, 2])
def test_an_elimination_in_blocks_solves_the_whole_system(types):
    """The kernels of ba assemble S where the points meet one kept type (here the second of the manifolds, so it does not start at the
    first unknown), SciPy where they meet two (BAL's poses and intrinsics). Known answer: a dense solve of the whole system from
    solve.jacobian, which has no elimination, for the step and for any right-hand side."""
    rng = np.random.default_rng(3)
    prob, v = passing(types == 2)
    points = len(v["X"])
    v["X"] = np.r_[v["X"], np.zeros((1, 3))]                                  # a point that nothing sees
    n = len(v["T"])
    if types == 1:
        i, j, p = rng.integers(n, size=200), rng.integers(n, size=200), rng.integers(points, size=200)
        j[:50] = i[:50]
        z = v["X"][p] - 0.5 * v["T"][i, :3, 3] + rng.normal(0, 0.1, (200, 3))
        prob = solve.Problem({"s": 2, **prob.manifolds}, [*prob.factors, Offsets(i, j, p, z), Tied(np.arange(n))], prob.fixed, "X")
        v = {"s": np.zeros((n, 2)), **v}
    st = prob.structure(v)
    st.choose(True)
    assert (st.cameras is None) == (types == 2)
    assert (st.form[4] is not None) == (types == 1 and _native.load("ba") is not None)
    H = st.assemble(prob, v)
    D = st.gradient_and_scale(H)[1]
    free = solve._free_of(st)
    J = solve.jacobian(prob, v).toarray()
    A = J.T @ J + 1e-3 * np.diag(D[free])
    q = 1 / np.sqrt(np.diag(A))
    g = np.r_[H[3], H[4].ravel()]
    first = st.factor(H, 1e-3, D)(-g)
    with _native.off():                          # as a report's weakest() may be called: the form chosen outside stays usable
        assert np.array_equal(st.factor(H, 1e-3, D)(-g), first)
    whole = st.factor(H, 1e-3, D)
    for b in (-g, rng.standard_normal(len(D)) * free):
        x = whole(b)
        ref = q * np.linalg.solve(A * q[:, None] * q, q * b[free])
        assert np.abs(x[free] - ref).max() <= 1e-8 * np.abs(ref).max() and not x[~free].any()


def test_the_rule_is_the_same_for_the_factor_graph(monkeypatch):
    prob, v = passing(False)
    st = prob.structure(v)
    st.choose()
    assert st.form is False                                                     # 24 cameras: nothing to gain
    monkeypatch.setattr(solve, "_FROM", 1)
    monkeypatch.setattr(solve, "_SHARE", 0.5)
    st.choose()
    assert bool(st.form) == bool(_native.load("ba") and _native.load("chol"))    # where the kernels assemble it, the rule of ba.solve
    monkeypatch.setattr(solve, "_FROM_NUMPY", 1)
    monkeypatch.setattr(solve, "_SHARE_NUMPY", 0.5)
    st.choose()
    assert st.form
    assert pickle.loads(pickle.dumps(st)).form is None                          # compiled: decided again when needed
    with pytest.raises(ValueError, match="None, True or False"):
        solve.solve(prob, v, sparse="dense")


def banded(C, width):
    """C cameras along a line, each sharing a point with each of the next `width`: only choose() is for it."""
    i = np.concatenate([np.arange(C - k) for k in range(1, width + 1)])
    j = np.concatenate([np.arange(k, C) for k in range(1, width + 1)])
    P = len(i)
    prob = ba.BA(np.r_[i, j], np.r_[np.arange(P), np.arange(P)], np.zeros((2 * P, 3)), K=np.eye(3), b=0.1)
    core, v = ba.to_core(prob, ba.State(np.tile(np.eye(4), (C, 1, 1)), np.zeros((P, 3))))
    return core.structure(v)


def test_the_pattern_of_the_reduced_matrix_takes_little_more_memory_than_itself():
    """The places of S come from its blocks. Known answers: the pattern of a small problem written out pair by pair, and
    for the memory the count of the numbers in the blocks, 36 for each of the pairs |i - j| <= width. Expanding the
    blocks to single numbers with their row and key took more than 75 bytes for each."""
    st = banded(8, 2)
    st.choose(True)
    matrix = st.form[2]
    col = np.repeat(np.arange(matrix.n), np.diff(matrix.ptr))
    back = np.argsort(matrix.place)
    have = {(min(a, b), max(a, b)) for a, b in zip(back[matrix.ind].tolist(), back[col].tolist())}
    want = {(u, v) for u in range(48) for v in range(u, 48) if abs(u // 6 - v // 6) <= 2}
    assert have == want and len(matrix.ind) == len(want)
    C, width = 600, 20
    st = banded(C, width)
    numbers = 36 * (C + 2 * sum(C - k for k in range(1, width + 1)))
    tracemalloc.start()
    st.choose(True)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 16 * numbers, peak / numbers
