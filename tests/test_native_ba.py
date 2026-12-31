"""The kernels of slamfoundry/_native/ba.cpp against slamfoundry.ba's NumPy code, exact derivatives and an exact solution in
rational arithmetic, and a dense solve of the whole system.

Sums are compared to 1e-12 of a stated scale, because an entry can be small by cancellation: an entry (i, j) of J^T J or
of the reduced matrix S to sqrt(H_ii H_jj) or sqrt(S_ii S_jj), the bound that holds for any positive definite matrix,
and an entry of J^T r to sqrt(H_ii) |r|. A step goes through a solve, so it is compared to 1e-10, in units where every
diagonal entry of H is 1."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest

from slamfoundry import _native, ba, lie, opt

kernel = _native.load("ba")
pytestmark = pytest.mark.skipif(kernel is None, reason="slamfoundry._native.ba is not built or is switched off")


class Blocks:
    """A stand-in for ba.BA with given residuals and Jacobians, so that only the accumulation is compared."""

    def __init__(self, ci, pj, r, Jc, Jp):
        self.ci, self.pj, self.cdim, self.out = ci, pj, Jc.shape[2], (r, Jc, Jp)

    def blocks(self, s):
        return self.out


def random_problem(c=6, d=2, C=5, P=40, m=300, seed=0):
    """m observations of random (camera, point) pairs: many pairs repeat; camera 1 and point 3 are never seen."""
    rng = np.random.default_rng(seed)
    ci, pj = rng.integers(0, C, m), rng.integers(0, P, m)
    ci[ci == 1], pj[pj == 3] = 0, 4
    units = 10.0 ** rng.integers(-3, 4, c)                                # unlike units, as in a BAL camera
    return Blocks(ci, pj, rng.normal(size=(m, d)), rng.normal(size=(m, d, c)) * units, rng.normal(size=(m, d, 3))), C, P


def both(f):
    a = f()
    with _native.off():
        return a, f()


def damped(U, V, mu=1e-2):
    """H + mu diag(H), with 1 where a variable is not seen at all."""
    out = []
    for B in (U, V):
        D = np.einsum("nii->ni", B)
        out.append(B + np.where(D > 0, mu * D, 1.0)[:, :, None] * np.eye(B.shape[1]))
    return out


def assert_same_step(a, b, U, V, tol=1e-10):
    q = np.sqrt(np.r_[np.einsum("nii->ni", U).ravel(), np.einsum("nii->ni", V).ravel()])
    a, b = q * np.concatenate(a), q * np.concatenate(b)
    assert a.shape == b.shape and np.linalg.norm(a - b) <= tol * np.linalg.norm(b)


def cameras(kind, n=200, seed=0):
    """Random arguments of bal_blocks or pinhole_blocks with the points 4 to 40 m from the cameras."""
    rng = np.random.default_rng(seed)
    T = lie.exp_se3(np.c_[rng.normal(0, 5, (n, 3)), rng.normal(0, 1, (n, 3))])
    Pc = np.c_[rng.uniform(-3, 3, (n, 2)), rng.uniform(4, 40, n) * (-1 if kind == "bal" else 1)]
    X = np.einsum("nji,nj->ni", T[:, :3, :3], Pc - T[:, :3, 3])
    if kind == "bal":
        return T, X, np.c_[rng.uniform(300, 3000, n), rng.normal(0, 0.1, (n, 2))], rng.normal(0, 300, (n, 2))
    K = np.array([[700.0, 2.0, 600.0], [0, 710.0, 180.0], [0, 0, 1]])          # with a skew
    z = rng.uniform(0, 1000, (n, 3))
    z[::7, 2] = np.nan
    return (T, X, K, z, 0.54) if kind == "stereo" else (T, X, K, z[:, :2])


CAMERAS = [("bal", ba.bal_blocks), ("mono", ba.pinhole_blocks), ("stereo", ba.pinhole_blocks)]


@pytest.mark.parametrize("kind, f", CAMERAS)
def test_jacobians_equal_numpy(kind, f):
    """The scale of a pose or point entry is the norm of its row of d r / d X, for a rotation times |X| (that row is a
    cross product with X); of an intrinsic, the norm of its column; of a residual, 1 px and the pixel."""
    a = cameras(kind)
    (r, Jc, Jp), (r0, Jc0, Jp0) = both(lambda: f(*a))
    size = np.linalg.norm(Jp0, axis=2)[:, :, None]
    assert (np.abs(r - r0) <= 1e-12 * (1 + np.abs(np.nan_to_num(a[3])))).all()
    assert (np.abs(Jp - Jp0) <= 1e-12 * size).all() and (np.abs(Jc - Jc0)[:, :, :3] <= 1e-12 * size).all()
    assert (np.abs(Jc - Jc0)[:, :, 3:6] <= 1e-12 * size * np.linalg.norm(a[1], axis=1)[:, None, None]).all()
    assert (np.abs(Jc - Jc0)[:, :, 6:] <= 1e-12 * np.linalg.norm(Jc0[:, :, 6:], axis=1)[:, None]).all()
    assert [x.shape for x in (r, Jc, Jp)] == [x.shape for x in (r0, Jc0, Jp0)]
    x, y = both(lambda: f(*a, jac=False))
    assert np.array_equal(x, r) and np.array_equal(y, r0)
    if kind == "stereo":
        assert not r[::7, 2].any() and not Jc[::7, 2].any() and not Jp[::7, 2].any() and r[1, 2] != 0


@pytest.mark.parametrize("kind, f", CAMERAS)
def test_jacobians_equal_exact_difference_quotients(kind, f):
    """The projection written out again in fractions, where a difference quotient with a step of 1e-30 has no rounding
    error. No slamfoundry code takes part in the reference."""
    a = cameras(kind, 3, seed=2)
    out = f(*a)
    h = Fraction(1, 10 ** 30)
    for k in range(1, 3):                                                      # stereo row 0 has no right image
        T, X = [[Fraction(v) for v in row] for row in a[0][k]], [Fraction(v) for v in a[1][k]]
        c = [Fraction(v) for v in (a[2][k] if kind == "bal" else a[2].ravel())]
        z = [Fraction(v) for v in a[3][k]]

        def residual(d):
            """At T (I + d^), to first order in d the same as T Exp(d); X + d[6:9]; c + d[9:]."""
            q = [X[0] + d[6], X[1] + d[7], X[2] + d[8]]
            q = [q[0] + d[0] + d[4] * q[2] - d[5] * q[1], q[1] + d[1] + d[5] * q[0] - d[3] * q[2],
                 q[2] + d[2] + d[3] * q[1] - d[4] * q[0]]
            x, y, w = (sum(T[i][j] * q[j] for j in range(3)) + T[i][3] for i in range(3))
            if kind == "bal":
                (f_, k1, k2), p = (v + e for v, e in zip(c, d[9:])), (-x / w, -y / w)
                r2 = p[0] ** 2 + p[1] ** 2
                return [f_ * (1 + k1 * r2 + k2 * r2 ** 2) * v - m for v, m in zip(p, z)]
            u = [(c[0] * v + c[1] * y) / w + c[2] for v in ((x, x - Fraction(0.54)) if kind == "stereo" else (x,))]
            return [v - m for v, m in zip([u[0], c[4] * y / w + c[5]] + u[1:], z)]
        r0 = residual([Fraction(0)] * 12)
        J = np.array([[float((v - v0) / h) for v, v0 in zip(residual([h * (i == j) for j in range(12)]), r0)]
                      for i in range(12)]).T
        assert np.abs(out[0][k] - [float(v) for v in r0]).max() <= 1e-10       # pixels, the values are up to 1e4
        got = np.c_[out[1][k][:, :6], out[2][k], out[1][k][:, 6:]]
        assert np.abs(got / J[:, :got.shape[1]] - 1).max() <= 1e-10


def test_jacobians_layouts_empty_input_and_refusals():
    for kind, f in CAMERAS:
        a = cameras(kind)
        per_row = [i for i, x in enumerate(a) if np.ndim(x) > 1 and len(x) == 200]
        ref = f(*a)
        b = [np.asfortranarray(np.repeat(x, 2, 0))[::2] if i in per_row else x for i, x in enumerate(a)]
        assert all(np.array_equal(x, y) for x, y in zip(ref, f(*b)))
        for x, y in zip(*both(lambda: f(*(x[:0] if i in per_row else x for i, x in enumerate(a))))):
            assert x.shape == y.shape
        for i in per_row:
            for bad in (a[i][:-1], a[i][..., :-2], a[i][None], np.zeros(0)):
                with pytest.raises(ValueError):
                    f(*a[:i], bad, *a[i + 1:])
    assert np.array_equal(*both(lambda: ba.bal_blocks(*cameras("bal")[:3], 0.0, jac=False)))          # z = 0 is allowed
    with pytest.raises(ValueError):
        ba.pinhole_blocks(*cameras("mono"), 0.54)                              # a baseline, but no third pixel value


@pytest.mark.filterwarnings("ignore:divide by zero", "ignore:invalid value")
def test_jacobians_on_the_camera_plane_are_not_finite():
    for kind, f in CAMERAS:
        a = list(cameras(kind, 4))
        a[0][0], a[1][0] = np.eye(4), [1.0, 2.0, 0.0]
        a[1][1] = np.nan
        for x, y in zip(*both(lambda: f(*a))):
            assert not np.isfinite(x[0]).all() and not np.isfinite(x[1]).all()
            assert np.array_equal(np.isfinite(x[2:]), np.isfinite(y[2:])) and np.isfinite(x[2:]).all()
        x, y = both(lambda: f(*a, jac=False))
        assert np.array_equal(np.isfinite(x), np.isfinite(y))


CASES = [(6, 2), (6, 3), (9, 2), (4, 2)]                                   # camera size, rows; 4 takes the general path


@pytest.mark.parametrize("c, d", CASES)
def test_normal_blocks_equal_numpy(c, d):
    p, C, P = random_problem(c, d)
    a, b = both(lambda: ba.normal_blocks(p, None, opt.huber(1.0), C, P))
    dU, dV = np.sqrt(np.einsum("nii->ni", b[0])), np.sqrt(np.einsum("nii->ni", b[1]))
    size = np.linalg.norm(p.out[0])
    scales = (dU[:, :, None] * dU[:, None], dV[:, :, None] * dV[:, None], dU[p.ci][:, :, None] * dV[p.pj][:, None],
              dU * size, dV * size)
    for x, y, scale in zip(a, b, scales):
        assert x.shape == y.shape and x.dtype == y.dtype and (np.abs(x - y) <= 1e-12 * scale).all()
    assert np.array_equal(a[0], np.swapaxes(a[0], 1, 2)) and np.array_equal(a[1], np.swapaxes(a[1], 1, 2))
    assert not a[0][1].any() and not a[1][3].any()                           # the camera and the point nobody saw


@pytest.mark.parametrize("c, d", CASES)
def test_schur_and_step_equal_numpy_and_the_full_solve(c, d):
    p, C, P = random_problem(c, d, seed=1)
    U, V, W, gc, gp = ba.normal_blocks(p, None, opt.L2, C, P)
    U, V = damped(U, V)
    S, rhs = kernel.schur(U, np.linalg.inv(V), W, p.ci, p.pj, gc, gp)
    S0, Y, *_ = ba.reduced_camera_matrix(U, V, W, p.ci, p.pj)
    q = np.sqrt(np.diag(S0))
    assert (np.abs(S - S0) <= 1e-12 * q[:, None] * q).all() and np.array_equal(S, S.T)
    size = np.linalg.norm(p.out[0])
    scale = np.sqrt(np.einsum("nii->ni", U)).ravel() * size
    assert (np.abs(rhs - (Y @ gp.ravel() - gc.ravel())) <= 1e-12 * scale).all()

    free = ba.free_mask(C, c, [0])
    a, b = both(lambda: ba.schur_solve(U, V, W, p.ci, p.pj, gc, gp, free))
    assert_same_step(a, b, U, V)
    f = np.r_[free, np.ones(3 * P, bool)]
    x = np.zeros(len(f))
    x[f] = np.linalg.solve(ba.full_hessian(U, V, W, p.ci, p.pj).toarray()[np.ix_(f, f)], -np.r_[gc.ravel(), gp.ravel()][f])
    assert_same_step(a, (x,), U, V)


def bal_problem(m=300, seed=0):
    """Random BAL cameras, each point in front of all of them, with pairs that repeat and a point nobody saw."""
    rng = np.random.default_rng(seed)
    T = lie.exp_se3(np.c_[rng.normal(0, 1, (5, 3)), rng.normal(0, 0.1, (5, 3))])
    X, c = np.c_[rng.normal(0, 4, (40, 2)), rng.uniform(-30, -9, 40)], np.c_[rng.uniform(300, 3000, 5), rng.normal(0, 0.1, (5, 2))]
    ci, pj = rng.integers(0, 5, m), rng.integers(0, 39, m)
    return ba.BA(ci, pj, rng.normal(0, 300, (m, 2)), rng.uniform(0.5, 2, m)), ba.State(T, X, c)


@pytest.mark.parametrize("rho", [opt.L2, opt.huber(50.0)], ids=lambda k: k.name)
def test_bal_in_one_loop_equals_the_steps_of_numpy(rho):
    p, s = bal_problem()
    a, b = both(lambda: p.residual(s))
    assert (np.abs(a - b) <= 1e-12 * (1 + np.abs(p.z)) / p.s[:, None]).all()
    (H, g_max, h_max), (H0, g0, h0) = both(lambda: (lambda at: (at.H, *at.linearise()))(linear(p, s, rho)))
    dU, dV = np.sqrt(np.einsum("nii->ni", H0[0])), np.sqrt(np.einsum("nii->ni", H0[1]))
    size = np.linalg.norm(b)
    for x, y, scale in zip(H, H0, (dU[:, :, None] * dU[:, None], dV[:, :, None] * dV[:, None],
                                   dU[p.ci][:, :, None] * dV[p.pj][:, None], dU * size, dV * size)):
        assert x.shape == y.shape and (np.abs(x - y) <= 1e-12 * scale).all()
    assert abs(g_max / g0 - 1) <= 1e-9 and abs(h_max / h0 - 1) <= 1e-12


def linear(p, s, rho):
    at = ba._Linear(p, s, rho, ba.free_mask(len(s.T), p.cdim), "marquardt")
    at.linearise()
    return at


def pinhole_problem(kind, seed=3):
    """A small scene with outliers and pixel sigmas that are not 1, so that r (1 / s) and r / s differ in their last bits; 'nan': a right
    pixel is missing in every fifth observation."""
    sc = ba.synthetic_scene(n_cams=6, n_pts=80, stereo=kind != "mono", outliers=0.05, seed=seed)
    p = sc["prob"]
    z = p.z.copy()
    if kind == "nan":
        z[::5, 2] = np.nan
    return ba.BA(p.ci, p.pj, z, np.random.default_rng(seed).uniform(0.5, 2, len(p.ci)), p.K, p.b), sc["init"]


@pytest.mark.parametrize("threads", ["1", "4"])
@pytest.mark.parametrize("rho", [opt.L2, opt.huber(2.0)], ids=lambda k: k.name)
@pytest.mark.parametrize("kind", ["mono", "stereo", "nan"])
def test_pinhole_in_one_loop_has_the_bits_of_blocks_and_normal_blocks(kind, rho, threads, monkeypatch):
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", threads)
    p, s = pinhole_problem(kind)
    r = p.residual(s)
    assert np.array_equal(r, kernel.pinhole_blocks(s.T[p.ci], s.X[p.pj], p.K, p.z, p.b, False) / p.s[:, None])
    H, H0 = linear(p, s, rho).H, ba.normal_blocks(p, s, rho)                  # poses and points laid out for each observation
    assert all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(H, H0))
    with _native.off():
        r1, H1 = p.residual(s), ba.normal_blocks(p, s, rho)
    assert (np.abs(r - r1) <= 1e-12 * (1 + np.abs(np.nan_to_num(p.z))) / p.s[:, None]).all()
    dU, dV = np.sqrt(np.einsum("nii->ni", H1[0])), np.sqrt(np.einsum("nii->ni", H1[1]))
    size = np.linalg.norm(r1)
    for x, y, scale in zip(H, H1, (dU[:, :, None] * dU[:, None], dV[:, :, None] * dV[:, None],
                                   dU[p.ci][:, :, None] * dV[p.pj][:, None], dU * size, dV * size)):
        assert (np.abs(x - y) <= 1e-12 * scale).all()


def test_a_subclass_with_blocks_of_its_own_keeps_them():
    class Half(ba.BA):
        def blocks(self, s):
            return tuple(0.5 * x for x in super().blocks(s))

        def residual(self, s):
            return 0.5 * super().residual(s)

    p, s = pinhole_problem("stereo")
    q = Half(p.ci, p.pj, p.z, p.s, p.K, p.b)
    assert np.array_equal(q.residual(s), 0.5 * p.residual(s))
    assert np.array_equal(linear(q, s, opt.L2).H[0], 0.25 * linear(p, s, opt.L2).H[0])
    blocks, U = p.blocks, linear(p, s, opt.L2).H[0]                          # replaced on the object itself
    p.blocks = lambda s: tuple(2 * x for x in blocks(s))
    assert np.array_equal(linear(p, s, opt.L2).H[0], 4 * U)


def unformed_problem():
    p, C, P = random_problem(C=7, seed=2)
    U, V, W, gc, gp = ba.normal_blocks(p, None, opt.L2, C, P)
    U, V = damped(U, V)
    return (p.ci, p.pj, C, P, 6), U, np.linalg.inv(V), W, gc, gp, ba.free_mask(C, 6, [2])


def conjugate(form, number, gc, gp):
    b = form.rhs(gc, gp, number)
    return b, form.solve(b, 1e-8, 100, number)[0]


def test_blocks_set_on_a_bal_problem_are_called():
    """Twice the residuals and Jacobians are four times the normal matrix."""
    p, s = bal_problem()
    blocks, U = p.blocks, linear(p, s, opt.L2).H[0]
    p.blocks = lambda s: tuple(2 * x for x in blocks(s))
    assert np.allclose(linear(p, s, opt.L2).H[0], 4 * U, rtol=1e-12, atol=0) and not ba._plain(p)


def test_an_unformed_s_is_filled_again_and_a_replaced_factor_is_refused(monkeypatch):
    """One object, factorised again and again with more and fewer threads, gives the bits of a new one each time."""
    made, U, Vi, W, gc, gp, free = unformed_problem()
    form, last = kernel.Unformed(*made), 0
    for before in (0, 1):
        with pytest.raises(ValueError, match="replaced"):
            form.solve(gc.ravel(), 0.1, 10, before)
    for threads, scale in (("1", 1.0), ("4", 2.0), ("1", 0.5), ("4", 1.0), ("4", 3.0)):
        monkeypatch.setenv("SLAMFOUNDRY_THREADS", threads)
        number = form.factor(scale * U, Vi, np.sqrt(scale) * W, free)
        assert number > last
        fresh = kernel.Unformed(*made)
        want = conjugate(fresh, fresh.factor(scale * U, Vi, np.sqrt(scale) * W, free), gc, gp)
        assert all(np.array_equal(x, y) for x, y in zip(conjugate(form, number, gc, gp), want))
        for old in (last, number + 1):
            with pytest.raises(ValueError, match="replaced"):
                form.rhs(gc, gp, old)
            with pytest.raises(ValueError, match="replaced"):
                form.solve(want[0], 0.1, 10, old)
        last = number
    with pytest.raises(ValueError, match="shape"):
        form.factor(U[:-1], Vi, W, free)                                     # refused before anything is touched
    assert all(np.array_equal(x, y) for x, y in zip(conjugate(form, last, gc, gp), want))
    assert form.factor(-U, Vi, W, free) == 0                                  # not positive definite: no factor, not even the last
    for number in (0, last):
        with pytest.raises(ValueError, match="replaced"):
            form.solve(want[0], 0.1, 10, number)


def test_two_threads_share_an_unformed_s():
    """Whoever is overtaken between its factor and its solve is refused; nobody gets the other's numbers."""
    made, U, Vi, W, gc, gp, free = unformed_problem()
    form = kernel.Unformed(*made)
    want = [conjugate(form, form.factor(k * U, Vi, W, free), gc, gp)[1] for k in (1, 2)]

    def run(k):
        number = form.factor((1 + k % 2) * U, Vi, W, free)
        try:
            return np.array_equal(conjugate(form, number, gc, gp)[1], want[k % 2])
        except ValueError as e:
            return "replaced" in str(e)
    with ThreadPoolExecutor(2) as pool:
        assert all(pool.map(run, range(400)))


def test_inverse_of_a_block_equals_the_exact_one():
    """On integer matrices, whose inverse is known in fractions, and to the accuracy the condition number allows."""
    rng = np.random.default_rng(0)
    A = rng.integers(-9, 10, (50, 4, 3))
    V = np.swapaxes(A, 1, 2) @ A
    for v, got in zip(V, kernel.inverse(V.astype(float))):
        a, b, c, d, e, f = (Fraction(int(v[i])) for i in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)))
        adj = [[d * f - e * e, c * e - b * f, b * e - c * d], [c * e - b * f, a * f - c * c, b * c - a * e],
               [b * e - c * d, b * c - a * e, a * d - b * b]]
        exact = np.array([[float(x / (a * adj[0][0] + b * adj[0][1] + c * adj[0][2])) for x in row] for row in adj])
        assert np.abs(got - exact).max() <= 1e-15 * np.linalg.cond(v) * np.abs(exact).max()
        assert np.array_equal(got, got.T)
    for bad in (np.zeros((1, 3, 3)), np.ones((1, 3, 3)), np.full((1, 3, 3), np.nan), -np.eye(3)[None]):
        with pytest.raises(np.linalg.LinAlgError):
            kernel.inverse(np.r_[V[:2], bad])
    assert kernel.inverse(np.zeros((0, 3, 3))).shape == (0, 3, 3)


def test_step_equals_the_exact_rational_solution():
    """Two cameras, two points, small integer Jacobians: H + 40 I and g are integers, formed and solved without
    rounding by Gaussian elimination on fractions. No slamfoundry code takes part in the reference."""
    rng = np.random.default_rng(5)
    ci, pj = np.array([0, 0, 1, 1, 1]), np.array([0, 1, 0, 1, 1])            # camera 1 sees point 1 twice
    r, Jc, Jp = rng.integers(-3, 4, (5, 2)), rng.integers(-3, 4, (5, 2, 6)), rng.integers(-3, 4, (5, 2, 3))
    J = np.zeros((10, 18), int)
    for k in range(5):
        J[2 * k:2 * k + 2, 6 * ci[k]:6 * ci[k] + 6] = Jc[k]
        J[2 * k:2 * k + 2, 12 + 3 * pj[k]:15 + 3 * pj[k]] = Jp[k]
    H, g = J.T @ J, J.T @ r.ravel()
    U, V, W, gc, gp = ba.normal_blocks(Blocks(ci, pj, *(x.astype(float) for x in (r, Jc, Jp))), None, opt.L2, 2, 2)
    for i in range(2):
        assert np.array_equal(U[i], H[6 * i:6 * i + 6, 6 * i:6 * i + 6])
        assert np.array_equal(V[i], H[12 + 3 * i:15 + 3 * i, 12 + 3 * i:15 + 3 * i])
    assert np.array_equal(W[2], H[6:12, 12:15]) and np.array_equal(W[3] + W[4], H[6:12, 15:18])
    assert np.array_equal(np.r_[gc.ravel(), gp.ravel()], g)

    A = [[Fraction(int(H[i, j]) + 40 * (i == j)) for j in range(18)] + [Fraction(-int(g[i]))] for i in range(18)]
    for i in range(18):                                                       # Gauss-Jordan; the pivots are positive
        A[i] = [x / A[i][i] for x in A[i]]
        for j in range(18):
            if j != i:
                A[j] = [x - A[j][i] * y for x, y in zip(A[j], A[i])]
    exact = np.array([float(row[-1]) for row in A])
    x = np.concatenate(ba.schur_solve(U + 40 * np.eye(6), V + 40 * np.eye(3), W, ci, pj, gc, gp, np.ones(12, bool)))
    assert np.abs(x - exact).max() <= 1e-14 * np.abs(exact).max()


def test_solve_takes_the_same_path():
    """The whole solver on a stereo scene with outliers, a Huber kernel, missing right-image pixels and a held camera:
    the costs of 8 iterations agree to 1e-9 (relative), the answers to 1e-8 m. From about the tenth on the cost falls by
    its own rounding error only, 1e-15 of it, and whether such a step is accepted is chance."""
    sc = ba.synthetic_scene(n_cams=6, n_pts=80, stereo=True, outliers=0.05, seed=3)
    p = sc["prob"]
    p.z[::5, 2] = np.nan
    (s1, h1), (s2, h2) = both(lambda: ba.solve(p, sc["init"], opt.huber(2.8), [0], max_iter=8))
    assert len(h1["cost"]) == len(h2["cost"]) and np.allclose(h1["cost"], h2["cost"], rtol=1e-9, atol=0)
    assert np.abs(s1.X - s2.X).max() < 1e-8 and np.abs(s1.T - s2.T).max() < 1e-8


def test_strided_and_other_layouts_give_the_same_numbers():
    p, C, P = random_problem()
    r, Jc, Jp = p.out
    ref = ba.normal_blocks(p, None, opt.L2, C, P)
    twice = lambda x: np.repeat(x, 2, 0)[::2]
    q = Blocks(twice(p.ci), p.pj.astype(np.int32), np.asfortranarray(r), twice(Jc), Jp[::-1][::-1])
    for x, y in zip(ref, ba.normal_blocks(q, None, opt.L2, C, P)):
        assert np.array_equal(x, y)
    U, V, W, gc, gp = ref
    U, V = damped(U, V)
    args = (V, W, p.ci, p.pj, gc, gp)
    before = [x.copy() for x in args]
    ref = ba.schur_solve(U, *args, ba.free_mask(C, 6))
    got = ba.schur_solve(np.asfortranarray(U), *(twice(x) for x in args), ba.free_mask(C, 6))
    assert all(np.array_equal(x, y) for x, y in zip(ref, got))
    assert all(np.array_equal(x, y) for x, y in zip(args, before))            # the input is not written to


def test_no_observations_and_no_points():
    none = np.zeros(0, int)
    for P in (0, 3):
        p = Blocks(none, none, np.zeros((0, 2)), np.zeros((0, 2, 6)), np.zeros((0, 2, 3)))
        a, b = both(lambda: ba.normal_blocks(p, ba.State(np.zeros((2, 4, 4)), np.zeros((P, 3)))))
        assert all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, b))
        U, V = np.tile(2 * np.eye(6), (2, 1, 1)), np.tile(4 * np.eye(3), (P, 1, 1))
        gc, gp = np.ones((2, 6)), np.ones((P, 3))
        dc, dp = ba.schur_solve(U, V, a[2], none, none, gc, gp, np.ones(12, bool))
        assert np.allclose(dc, -0.5, atol=1e-15) and np.array_equal(dp, np.full(3 * P, -0.25))       # -g / H
    S, rhs = kernel.schur(np.zeros((0, 6, 6)), np.zeros((0, 3, 3)), np.zeros((0, 6, 3)), none, none, np.zeros((0, 6)),
                          np.zeros((0, 3)))
    assert S.shape == (0, 0) and rhs.shape == (0,)


def test_errors_are_those_of_numpy():
    p, C, P = random_problem()
    U, V, W, gc, gp = ba.normal_blocks(p, None, opt.L2, C, P)
    free = ba.free_mask(C, 6)
    Ud, Vd = damped(U, V)
    for u, v, why in ((Ud, V, "point 3 has no observation, so its block is singular"),
                      (Ud - 1e9 * np.eye(6), Vd, "the reduced matrix is not positive definite"),
                      (Ud * np.nan, Vd, "a NaN is not positive either")):
        for info in both(lambda: pytest.raises(Exception, ba.schur_solve, u, v, W, p.ci, p.pj, gc, gp, free)):
            assert info.type is np.linalg.LinAlgError, why


def test_wrong_shapes_and_indices_are_refused():
    p, C, P = random_problem()
    r, Jc, Jp = p.out
    U, V, W, gc, gp = ba.normal_blocks(p, None, opt.L2, C, P)
    b, st = bal_problem()
    bal = dict(T=st.T, X=st.X, c=st.c, z=b.z, ci=b.ci, pj=b.pj)
    good = {
        "bal_residual": dict(**bal, s=b.s), "bal_normal": dict(**bal, w=b.s), "inverse": dict(V=np.tile(np.eye(3), (4, 1, 1))),
        "normal_blocks": dict(r=r, Jc=Jc, Jp=Jp, sw=np.ones(len(r)), ci=p.ci, pj=p.pj, C=C, P=P),
        "schur": dict(U=U, Vi=V, W=W, ci=p.ci, pj=p.pj, gc=gc, gp=gp),
        "back_substitute": dict(Vi=V, W=W, ci=p.ci, pj=p.pj, gp=gp, dc=gc.ravel())}
    for name, args in good.items():
        f = getattr(kernel, name)
        f(**args)
        for key, x in args.items():
            if key in "CP":
                bad = [x - 1, -1]                                             # an index is then out of range
            elif key in ("ci", "pj"):
                bad = [x[:-1], x[:, None], np.r_[x[:-1], -1], np.r_[x[:-1], 10 ** 6]]
            else:
                bad = [x[..., None], x.ravel()[:0]]
                bad += [x[:-1]] if name != "inverse" and key != "X" else []       # X gives P
                bad += [x[..., :-1]] if key != "Jc" else []                   # five camera parameters are allowed
            for b in bad:
                with pytest.raises(ValueError):
                    f(**{**args, key: b})
        if "ci" in args:
            with pytest.raises(TypeError):
                f(**{**args, "ci": args["ci"] + 0.5})


@pytest.mark.filterwarnings("ignore:divide by zero", "ignore:invalid value")
def test_a_stereo_residual_is_the_same_with_and_without_jacobians():
    """A right pixel that was measured never counts as a perfect match, also where its projection is 0 / 0 (a point in
    the plane of the right camera): the step and the cost it is judged by have to see the same residual."""
    a = list(cameras("stereo", 4))
    a[0][1], a[1][1] = np.eye(4), [a[4], 2.0, 0.0]
    for r, r_only in zip(both(lambda: ba.pinhole_blocks(*a)[0]), both(lambda: ba.pinhole_blocks(*a, jac=False))):
        assert np.array_equal(r, r_only, equal_nan=True) and np.isnan(r[1, 2]) and r[0, 2] == 0


@pytest.mark.parametrize("c, d", CASES)
def test_the_blocks_of_a_sparse_s_are_those_of_the_dense_one(c, d):
    p, C, P = random_problem(c, d, C=12, P=40, m=90, seed=1)
    U, V, W, gc, gp = ba.normal_blocks(p, None, opt.L2, C, P)
    U, V = damped(U, V)
    Vi = np.linalg.inv(V)
    ptr, cols = ba.schur_pattern(p.ci, p.pj, C, P)
    rows = np.repeat(np.arange(C), np.diff(ptr))
    assert len(cols) < C * (C + 1) // 2                                       # some cameras share no point
    (blocks, rhs), (blocks0, rhs0) = both(lambda: ba.schur_blocks(U, Vi, W, p.ci, p.pj, gc, gp, ptr, cols))
    S, b = kernel.schur(U, Vi, W, p.ci, p.pj, gc, gp)
    S = S.reshape(C, c, C, c).swapaxes(1, 2)
    off, up = rows < cols, np.triu_indices(c)
    assert np.array_equal(blocks[off], S[rows[off], cols[off]]) and np.array_equal(rhs, b)     # the same loop: the same bits
    for k in np.flatnonzero(~off):                                            # of a diagonal block cho_factor reads the upper half
        assert np.array_equal(blocks[k][up], S[rows[k], rows[k]][up])
    out = np.ones((C, C), bool)
    out[rows, cols] = False
    assert not S[np.triu(out)].any()                                          # nothing of S is outside the pattern
    q = np.sqrt(np.einsum("nii->ni", U))
    assert (np.abs(blocks - blocks0) <= 1e-12 * q[rows][:, :, None] * q[cols][:, None]).all()
    assert (np.abs(rhs - rhs0) <= 1e-12 * q.ravel() * np.linalg.norm(p.out[0])).all()


@pytest.mark.parametrize("threads", ["1", "4"])
def test_a_pattern_that_misses_a_block_is_refused(threads, monkeypatch):
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", threads)
    p, C, P = random_problem(C=12, P=40, m=90, seed=1)
    U, V, W, gc, gp = ba.normal_blocks(p, None, opt.L2, C, P)
    U, V = damped(U, V)
    Vi = np.linalg.inv(V)
    ptr, cols = ba.schur_pattern(p.ci, p.pj, C, P)
    rows = np.repeat(np.arange(C), np.diff(ptr))
    for k in (np.flatnonzero(rows < cols)[0], np.flatnonzero(rows == cols)[3]):
        less = ptr - (np.arange(C + 1) > rows[k]), np.delete(cols, k)
        for native in (True, False):
            with pytest.raises(ValueError, match="not in the pattern"):
                if native:
                    ba.schur_blocks(U, Vi, W, p.ci, p.pj, gc, gp, *less)
                else:
                    with _native.off():
                        ba.schur_blocks(U, Vi, W, p.ci, p.pj, gc, gp, *less)
    for bad in (ptr[:-1], ptr + 1, ptr[::-1]):
        with pytest.raises(ValueError):
            kernel.schur_blocks(U, Vi, W, p.ci, p.pj, gc, gp, bad, cols)
    with pytest.raises((ValueError, TypeError)):
        kernel.schur_blocks(U, Vi, W, p.ci, p.pj, gc, gp, ptr.astype(float), cols)
