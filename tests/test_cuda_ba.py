"""slamfoundry/_native/ba_cuda.cu, the whole of ba.solve on a BAL problem, against the NumPy code and a dense solve of the full
system. Tolerances are those of tests/test_native_ba.py: a sum to 1e-12 of sqrt(H_ii H_jj) or sqrt(H_ii) |r|, a step to
1e-10 in units where the diagonal of H is 1, a cost to 1e-9 relative. Unformed, the reduced matrix of conjugate gradients, is
compared to the processor's class bit for bit. Skipped where it is not built or there is no card."""
import numpy as np
import pytest

import test_native_ba as native
from slamfoundry import _native, ba, lie, opt, solve
from test_cuda import usable

pytestmark = pytest.mark.skipif(not usable("ba"), reason="ba_cuda is not built, or there is no card")


@pytest.fixture(autouse=True)
def cuda(monkeypatch):
    monkeypatch.setattr(_native, "_cuda", True)
    monkeypatch.setattr(ba, "_CUDA_MIN", 0)
    monkeypatch.setattr(ba, "_CUDA_UNFORMED", 0)


def scene(C=5, P=40, m=300, seed=0, off=0.05):
    """BAL cameras on a line that look along -z, m observations of random (camera, point) pairs, so many pairs repeat.
    Returns the problem, a start `off` metres away from the points it was made from, and that truth."""
    rng = np.random.default_rng(seed)
    ci, pj = rng.integers(0, C, m), rng.integers(0, P, m)
    ci[:C], pj[:P] = np.arange(C)[:m], np.arange(P)[:m]
    T = lie.exp_se3(np.c_[np.arange(C) - C / 2, rng.normal(0, 0.5, (C, 2)), rng.normal(0, 0.05, (C, 3))])
    X = np.c_[rng.uniform(-6, 6, (P, 2)), rng.uniform(-20, -8, P)]
    c = np.c_[rng.uniform(600, 800, C), rng.normal(0, 0.05, C), rng.normal(0, 0.01, C)]
    with _native.off():
        z = ba.bal_blocks(T[ci], X[pj], c[ci], 0.0, jac=False) + rng.normal(size=(m, 2))
    p = ba.BA(ci, pj, z, rng.uniform(0.5, 2, m))
    return p, ba.State(T, X + rng.normal(0, off, X.shape), c), ba.State(T, X, c)


def card(p, st, **swap):
    given = dict(T=st.T, X=st.X, c=st.c, z=p.z, s=p.s, ci=p.ci, pj=p.pj)
    return _native.load("ba_cuda").Bal(**{**given, **swap})


def sums(p, s, mu=1e-3, scaled=True):
    b = card(p, s)
    U, gc, g_max, h_max = b.linearise()
    _, gp, hV, _ = b.points()
    return U, gc, gp, hV, g_max, h_max, *b.reduce(mu, scaled)


# The third and fourth have more observations of one camera, and of one point, than one thread adds up. In the last two a
# camera and some points are not seen at all, which H + mu diag(H) cannot be solved with
CASES = [(C, P, m, scaled) for C, P, m in [(5, 40, 300), (1, 1, 1), (2, 700, 5000), (30, 3, 900)] for scaled in (True, False)]


@pytest.mark.parametrize("C, P, m, scaled", CASES + [(6, 90, 64, False), (6, 90, 65, False)])
def test_sums_and_step_equal_numpy_and_the_full_solve(C, P, m, scaled):
    p, s, _ = scene(C, P, m)
    if P > m:
        p.ci[p.ci == 2] = 3
    with _native.off():
        U0, V0, W0, gc0, gp0 = ba.normal_blocks(p, s)
        hU, hV0, size = np.einsum("nii->ni", U0), np.einsum("nii->ni", V0), np.sqrt(2 * ba.cost(p, s))
        mu = 1e-2 if scaled else 1e-2 * max(hU.max(), hV0.max())              # as solve chooses it, eq-mu0
        Ud, Vd = (B + mu * (np.einsum("nii->ni", B) if scaled else np.ones(B.shape[:2]))[:, :, None] * np.eye(B.shape[1])
                  for B in (U0, V0))
        S0, Y, *_ = ba.reduced_camera_matrix(Ud, Vd, W0, p.ci, p.pj)
    U, gc, gp, hV, g_max, h_max, S, rhs = sums(p, s, mu, scaled)
    dU, dV, q = np.sqrt(hU), np.sqrt(hV0), np.sqrt(np.diag(S0))
    assert (np.abs(U - U0) <= 1e-12 * dU[:, :, None] * dU[:, None]).all() and np.array_equal(U, np.swapaxes(U, 1, 2))
    assert (np.abs(gc - gc0) <= 1e-12 * dU * size).all() and (np.abs(gp - gp0) <= 1e-12 * dV * size).all()
    assert (np.abs(hV - hV0) <= 1e-12 * hV0).all() and g_max == np.abs(gp).max() and h_max == hV.max()
    assert (np.abs(S - S0) <= 1e-12 * q[:, None] * q).all() and np.array_equal(S, S.T)
    assert (np.abs(rhs - (Y @ gp0.ravel() - gc0.ravel())) <= 1e-12 * np.sqrt(np.einsum("nii->ni", Ud)).ravel() * size).all()

    free = ba.free_mask(C, 9, [0] if C > 1 else ())
    at = ba._LinearCuda(_native.load("ba_cuda"), p, s, free, "marquardt" if scaled else "levenberg")
    at.linearise()
    F, model, length = at.step(mu)
    x = np.r_[at.dc, at.card.points()[3].ravel()]
    f = np.r_[free, np.ones(3 * P, bool)]
    H, g = ba.full_hessian(Ud, Vd, W0, p.ci, p.pj).toarray()[np.ix_(f, f)], np.r_[gc0.ravel(), gp0.ravel()][f]
    d = np.sqrt(np.diag(H))
    y = np.linalg.solve(H / d[:, None] / d, -g / d)
    assert np.linalg.norm(d * x[f] - y) <= 1e-10 * np.linalg.norm(y) and not x[~f].any()
    y /= d
    D = np.r_[hU.ravel(), hV0.ravel()][f] if scaled else 1.0
    assert abs(length / np.linalg.norm(y) - 1) <= 1e-9 and abs(model / (0.5 * y @ (mu * D * y - g)) - 1) <= 1e-9
    with _native.off():
        assert abs(F / ba.cost(p, p.retract(s, x[:9 * C], x[9 * C:])) - 1) <= 1e-12


def same_path(p, s, **kw):
    a, h = ba.solve(p, s, **kw)
    with _native.off():
        b, k = ba.solve(p, s, **kw)
    assert np.allclose(h["cost"], k["cost"], rtol=1e-9, atol=0) and np.allclose(h["mu"], k["mu"], rtol=1e-6)
    assert all(h[x] == k[x] for x in ("accepted", "factorisations", "converged", "singular", "steps"))
    assert np.abs(a.T - b.T).max() < 1e-8 and np.abs(a.X - b.X).max() < 1e-7
    return h


@pytest.mark.parametrize("kw", [{}, dict(fixed=[0, 3]), dict(scaling="levenberg"), dict(fixed=[0, 1], update="marquardt"),
                                dict(fixed=[0, 1], method="gn")], ids=str)
def test_solve_takes_the_same_path(kw):
    p, s, _ = scene(8, 60, 800, seed=2)                                     # every point is seen by several cameras
    assert same_path(p, s, max_iter=4, **kw)["accepted"] == 4                # later ones gain only rounding errors


def test_rejected_steps():
    """A start so far off that four steps are refused. NumPy's own costs move by 2e-12 there when the points move by
    their last bit."""
    p, s, _ = scene(6, 40, 400, seed=13, off=1.0)
    T = s.T.copy()
    T[2:] = T[2:] @ lie.exp_se3(np.random.default_rng(13).normal(0, 0.2, (4, 6)))
    h = same_path(p, s._replace(T=T), fixed=[0, 1], max_iter=5, tau=1e-6)
    assert (h["factorisations"], h["accepted"]) == (9, 5)


def test_convergence_is_noticed():
    """From about the tenth iteration on the cost falls by its own rounding error, so only the end is compared."""
    p, s, truth = scene(6, 50, 400, seed=3)
    a, h = ba.solve(p, s, fixed=[0, 1])
    with _native.off():
        k = ba.solve(p, s, fixed=[0, 1])[1]
        assert abs(h["cost"][-1] / k["cost"][-1] - 1) <= 1e-9 and abs(ba.cost(p, a) / h["cost"][-1] - 1) <= 1e-12
    assert h["converged"] and k["converged"] and h["cost"][-1] < ba.cost(p, truth)


def test_the_card_comes_before_conjugate_gradients_up_to_a_size(monkeypatch):
    """The report counts products only where conjugate gradients ran."""
    p, s, _ = scene(6, 50, 400, seed=3)
    monkeypatch.setattr(solve, "_FROM", 1)
    assert ba._reduced(p, 6, 50).trial
    a, h = ba.solve(p, s, fixed=[0, 1])
    assert "products" not in h and h.weakest is not None
    monkeypatch.setattr(ba, "_CUDA_TO", 53)                                    # 54 camera unknowns
    b, k = ba.solve(p, s, fixed=[0, 1])
    assert k["products"] > 0 and abs(h.cost[-1] / k.cost[-1] - 1) <= 1e-9


def test_no_iterations_return_the_start():
    p, s, _ = scene()
    out, h = ba.solve(p, s, max_iter=0)
    assert np.array_equal(out.X, s.X) and np.array_equal(out.T, s.T) and np.array_equal(out.c, s.c)
    assert len(h["cost"]) == 1 and h["accepted"] == 0 and not h["converged"]


def test_two_runs_give_the_same_bits():
    p, s, _ = scene(20, 500, 6000, seed=4)
    assert all(np.array_equal(x, y) for x, y in zip(sums(p, s), sums(p, s)))
    (a, h), (b, k) = (ba.solve(p, s, max_iter=5) for _ in range(2))
    assert h == k and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_layouts_and_the_input_stays():
    p, s, _ = scene()
    twice = lambda x: np.repeat(x, 2, 0)[::2]
    before, ref = [x.copy() for x in (*s, p.z, p.ci, p.pj)], ba.solve(p, s, max_iter=3)
    q = ba.BA(twice(p.ci).astype(np.int32), twice(p.pj), np.asfortranarray(p.z), twice(p.s))
    got = ba.solve(q, ba.State(np.asfortranarray(s.T), twice(s.X), np.asfortranarray(s.c)), max_iter=3)
    assert ref[1] == got[1] and all(np.array_equal(x, y) for x, y in zip(ref[0], got[0]))
    assert all(np.array_equal(x, y) for x, y in zip(before, (*s, p.z, p.ci, p.pj)))


@pytest.mark.filterwarnings("ignore:invalid value")
def test_singular_and_not_finite_problems_end_as_in_numpy():
    p, s, _ = scene()
    unseen = ba.State(s.T, np.r_[s.X, [[0.0, 0, -9]]], s.c)                   # its block of H is zero
    lost = s._replace(X=np.where(np.arange(len(s.X))[:, None] == 7, np.nan, s.X))
    for start in (unseen, lost):
        a = ba.solve(p, start)
        with _native.off():
            b = ba.solve(p, start)
        for h in (a[1], b[1]):                                               # a point that is no number is not a singular H
            assert h["singular"] == (start is unseen) and h["finite"] == (start is unseen) and not h["converged"]
        assert len(a[1]["cost"]) == len(b[1]["cost"])
        assert np.array_equal(a[0].X, start.X, equal_nan=True) and np.array_equal(a[0].T, start.T)


def test_what_the_card_does_not_do_runs_on_the_cpu(monkeypatch):
    p, s, _ = scene()
    st = ba.synthetic_scene(4, 30, stereo=True)

    def refuse(*a):
        raise AssertionError("the card was used")
    monkeypatch.setattr(ba, "_LinearCuda", refuse)
    with pytest.raises(AssertionError, match="was used"):
        ba.solve(p, s, max_iter=1)
    ba.solve(p, s, opt.huber(2.0), max_iter=1)
    assert len(ba.solve(p, s, max_iter=1, keep_steps=True)[1]["steps"]) == 1
    ba.solve(st["prob"], st["init"], max_iter=1)
    monkeypatch.setattr(ba, "_CUDA_MIN", len(p.ci) + 1)
    ba.solve(p, s, max_iter=1)


def test_wrong_input_is_refused():
    p, s, _ = scene()
    for key, x in dict(T=s.T, X=s.X, c=s.c, z=p.z, s=p.s, ci=p.ci, pj=p.pj).items():
        bad = [x[:-1], x[..., None], x[:0]]
        if x.ndim > 1:
            bad.append(x[..., :-1])
        if key in ("ci", "pj"):
            bad = bad[:2] + [np.r_[x[:-1], -1], np.r_[x[:-1], 10 ** 6]]
        for b in bad if key != "X" else bad[1:]:                              # X without its last point: an index too large
            with pytest.raises(ValueError):
                card(p, s, **{key: b})
    with pytest.raises(ValueError, match="out of range"):
        card(p, s, X=s.X[:-1])
    with pytest.raises(TypeError):
        card(p, s, ci=p.ci + 0.5)
    b = card(p, s)
    with pytest.raises(RuntimeError, match="linearise comes first"):
        b.reduce(1e-3, True)
    b.linearise()
    with pytest.raises(RuntimeError, match="reduce comes first"):
        b.step(np.zeros(45), s.T, s.c, 1e-3, True)
    b.reduce(1e-3, True)
    for a in ((np.zeros(44), s.T, s.c), (np.zeros(45), s.T[1:], s.c), (np.zeros(45), s.T, s.c[:, :2])):
        with pytest.raises(ValueError):
            b.step(*a, 1e-3, True)


def unformed(C, P, m, c, seed=0):
    """Observations of random (camera, point) pairs, so many repeat, one camera and one point of them unseen where there are
    enough, U, V^-1 and W that make S positive definite, some coordinates held, and gradients."""
    rng = np.random.default_rng(seed)
    ci, pj = rng.integers(0, max(C - 1, 1), m), rng.integers(0, max(P - 1, 1), m)
    A = rng.normal(size=(P, 3, 3))
    Vi = A @ np.swapaxes(A, 1, 2) + np.eye(3)
    W = rng.normal(0, 0.1, (m, c, 3))
    U = np.tile((1.0 + m) * np.eye(c), (C, 1, 1)) + 0.1
    return (ci, pj, C, P, c), (U, Vi, W, rng.random(C * c) > 0.1), (rng.normal(size=(C, c)), rng.normal(size=(P, 3)))


def answers(kernel, made, blocks, g, most):
    form = kernel.Unformed(*made)
    number = form.factor(*blocks)
    assert number == 1
    b = form.rhs(*g, number)
    return [b, *form.solve(b, 1e-10, most, number)]


# c = 6 and 9 have kernels of their own. More points than a block of one warp, more observations than of one of 128, and
# cameras that hold thousands of them
@pytest.mark.parametrize("C, P, m, c", [(5, 40, 300, 6), (1, 1, 1, 9), (2, 700, 5000, 9), (40, 3, 900, 6), (6, 90, 129, 4),
                                        (7, 50, 400, 1), (3, 20, 200, 16), (2, 3, 0, 6), (300, 2000, 9000, 6)])
def test_unformed_gives_the_bits_of_the_processor(C, P, m, c):
    made, blocks, g = unformed(C, P, m, c)
    for most in (0, 1, 2, 100):
        got, ref = (answers(_native.load(name), made, blocks, g, most) for name in ("ba_cuda", "ba"))
        assert all(np.array_equal(x, y) for x, y in zip(got, ref)), most
    assert ref[2] > 0                                                        # there were products with S to compare


def test_a_factor_that_fails_on_the_processor_fails_on_the_card():
    made, (U, Vi, W, free), _ = unformed(5, 40, 300, 6)
    for name in ("ba", "ba_cuda"):
        form = _native.load(name).Unformed(*made)
        for bad in ((-U, Vi, W), (U, -Vi, W), (U, Vi, np.where(np.arange(300)[:, None, None] == 7, np.nan, W)), (U, Vi, 1e3 * W)):
            assert form.factor(*bad, free) == 0, name
        assert form.factor(U, Vi, W, free) == 1


@pytest.mark.parametrize("test", [native.test_an_unformed_s_is_filled_again_and_a_replaced_factor_is_refused,
                                  lambda monkeypatch: native.test_two_threads_share_an_unformed_s()], ids=["replaced", "threads"])
def test_the_card_refuses_as_the_processor_does(monkeypatch, test):
    monkeypatch.setattr(native, "kernel", _native.load("ba_cuda"))
    test(monkeypatch)


def test_conjugate_gradients_take_the_card_from_a_size(monkeypatch):
    """And the solve is the processor's to the bit, for a camera of 6 unknowns (stereo) and of 9 (BAL)."""
    st, made = ba.synthetic_scene(8, 200, stereo=True), []
    card = _native.load("ba_cuda")
    spy = type("Spy", (), {"Unformed": staticmethod(lambda *a: made.append(len(a[0])) or card.Unformed(*a))})
    for p, s in ((st["prob"], st["init"]), scene(8, 60, 800, seed=2)[:2]):
        for least in (len(p.ci), len(p.ci) + 1):
            monkeypatch.setattr(ba, "_CUDA_UNFORMED", least)
            monkeypatch.setattr(_native, "cuda", lambda name: spy)
            made.clear()
            a, h = ba.solve(p, s, fixed=[0, 1], pcg=True, max_iter=4)
            assert made == ([len(p.ci)] if least == len(p.ci) else [])
            monkeypatch.setattr(_native, "cuda", lambda name: None)
            b, k = ba.solve(p, s, fixed=[0, 1], pcg=True, max_iter=4)
            assert h == k and h.cost == k.cost and all(np.array_equal(x, y) for x, y in zip(a, b) if x is not None)
