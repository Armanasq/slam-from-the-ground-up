"""Chapter 05 checks of slamfoundry.opt. Known answers: central differences with the course's right retraction for every
Jacobian, GTSAM 4.2's own robust weights, numerical derivatives of each kernel, numpy least squares for a linear
problem, the minimiser (1, 1) of Rosenbrock's function, and a dense inverse for the marginal covariances."""
import numpy as np
import gtsam
import pytest
import scipy.sparse as sp
from slamfoundry import graph, lie, opt
from slamfoundry.factors import Noise
from slamfoundry.pose import make_T

rng = np.random.default_rng(5)
rp = lambda T, d: lie.plus(lie.SE3, T, d)
rm = lambda B, A: lie.minus(lie.SE3, B, A)
vm = lambda a, b: a - b


def rand_pose(s=1.0):
    return lie.exp_se3(s * rng.normal(size=6))


def test_between_jacobians_equal_central_differences():
    for _ in range(20):
        Ti, Tj, Z = rand_pose(), rand_pose(), rand_pose(0.5)
        _, Ji, Jj = opt.between_residual(Ti, Tj, Z)
        Ni = lie.numdiff(lambda A: opt.between_residual(A, Tj, Z)[0], Ti, rp, vm, 6)
        Nj = lie.numdiff(lambda B: opt.between_residual(Ti, B, Z)[0], Tj, rp, vm, 6)
        assert np.abs(Ji - Ni).max() < 1e-6 and np.abs(Jj - Nj).max() < 1e-6


def test_pose_graph_jacobian_equals_central_differences():
    n = 6
    X = np.array([rand_pose() for _ in range(n)])
    L = np.diag(1 / np.array([0.1] * 3 + [0.02] * 3))
    fac = [(k, k + 1, rand_pose(0.3), L) for k in range(n - 1)] + [(0, 4, rand_pose(0.3), L)]
    g = opt.PoseGraph(n, fac, priors=[(2, rand_pose(0.3), L)], fixed=[5])
    J = g.jacobian(X).toarray()
    N = lie.numdiff(lambda Y: g.residual(Y).ravel(), X, g.retract, vm, 6 * len(g.free))
    assert np.abs(J - N).max() < 1e-5 * max(1, np.abs(J).max())


def test_kernel_weights_equal_gtsam_and_the_derivative_of_rho():
    u = np.array([0.1, 0.9, 1.5, 3.0, 10.0, 300.0])
    pairs = [(opt.huber(1.5), gtsam.noiseModel.mEstimator.Huber.Create(1.5)),
             (opt.cauchy(2.0), gtsam.noiseModel.mEstimator.Cauchy.Create(2.0)),
             (opt.geman_mcclure(2.0), gtsam.noiseModel.mEstimator.GemanMcClure.Create(2.0))]
    for K, G in pairs:
        assert np.allclose(K.weight(u), [G.weight(x) for x in u], rtol=1e-12), K.name
        h = 1e-6 * u
        drho = (K.rho(u + h) - K.rho(u - h)) / (2 * h)
        assert np.allclose(K.weight(u), drho / u, rtol=1e-6), K.name


def test_one_gauss_newton_step_solves_a_linear_problem():
    A, b = rng.normal(size=(30, 4)), rng.normal(size=30)
    prob = opt.VectorProblem(lambda x: A @ x - b, lambda x: A)
    x, h = opt.solve(prob, np.zeros(4), method="gn", max_iter=1)
    assert np.allclose(x, np.linalg.lstsq(A, b, rcond=None)[0], atol=1e-12)


def test_lm_finds_rosenbrock_minimum_from_madsen_start():
    # f = (10 (x2 - x1^2), 1 - x1), minimiser (1, 1); start (-1.2, 1) as in Madsen et al. (2004), Example 3.13
    f = lambda x: np.array([10 * (x[1] - x[0] ** 2), 1 - x[0]])
    J = lambda x: np.array([[-20 * x[0], 10.0], [-1.0, 0.0]])
    for update in ("nielsen", "marquardt"):
        x, h = opt.solve(opt.VectorProblem(f, J), np.array([-1.2, 1.0]), method="lm", update=update, max_iter=200)
        assert np.abs(x - 1).max() < 1e-8, update
        assert all(np.diff(h["cost"]) <= 0)              # LM never accepts a step that raises the cost


def test_marginal_cov_equals_dense_inverse_blocks():
    import scipy.sparse as sp
    M = rng.normal(size=(24, 24))
    H = M @ M.T + 24 * np.eye(24)
    Hi = np.linalg.inv(H)
    for Hm in (H, sp.csc_matrix(H)):
        for b, C in zip([0, 2, 3], opt.marginal_cov(Hm, [0, 2, 3], 6)):
            assert np.allclose(C, Hi[6 * b:6 * b + 6, 6 * b:6 * b + 6], atol=1e-12)


def test_pose_graph_without_prior_has_a_six_dimensional_null_space():
    n = 8
    X = np.array([rand_pose() for _ in range(n)])
    L = np.eye(6)
    fac = [(k, k + 1, lie.exp_se3(0.01 * rng.normal(size=6)) @ np.linalg.inv(X[k]) @ X[k + 1], L) for k in range(n - 1)]
    for fixed, zeros in (((), 6), ((0,), 0)):
        H = opt.hessian(opt.PoseGraph(n, fac, fixed=fixed), X).toarray()
        ev = np.linalg.eigvalsh(H)
        assert (ev < 1e-10 * ev.max()).sum() == zeros


def test_exact_false_equals_gtsam_between_jacobian():
    # GTSAM 4.2's BetweenFactorPose3 linearises with (-Ad, I), without Jr^-1(r); exact=False reproduces it (ch05 G2b)
    P = lie.GTSAM_PERM
    for _ in range(5):
        Ti, Tj, Z = rand_pose(), rand_pose(), rand_pose(0.5)
        _, Ji, Jj = opt.between_residual(Ti, Tj, Z, exact=False)
        f = gtsam.BetweenFactorPose3(0, 1, gtsam.Pose3(Z), gtsam.noiseModel.Unit.Create(6))
        v = gtsam.Values(); v.insert(0, gtsam.Pose3(Ti)); v.insert(1, gtsam.Pose3(Tj))
        A, _ = f.linearize(v).jacobian()
        assert np.abs(P.T @ A[:, :6] @ P - Ji).max() < 1e-9 and np.abs(P.T @ A[:, 6:] @ P - Jj).max() < 1e-9


def test_lm_returns_when_the_first_factorisation_is_singular():
    # chapter 12 found solve read dx before assignment when the first LM system was singular (a zero column of J)
    prob = opt.VectorProblem(lambda x: np.array([x[0] - 1.0, 0.0 * x[1]]), lambda x: np.array([[1.0, 0.0], [0.0, 0.0]]))
    x, h = opt.solve(prob, np.zeros(2), method="lm")
    assert h["singular"] and not h["converged"]


def test_stacked_pose_graph_has_between_residual_bits():
    """PoseGraph evaluates all factors at once; chapter 05's iteration counts need between_residual's exact bits."""
    n = 40
    X = np.array([rand_pose(1.5) for _ in range(n)])            # angles up to and beyond 90 deg: both log branches
    L = np.linalg.inv(np.linalg.cholesky(np.diag([0.1] * 3 + [0.02] * 3) ** 2))
    fac = [(k, k + 1, rand_pose(1.5), L) for k in range(n - 1)] + [(0, n - 1, rand_pose(1.5), L), (5, 20, rand_pose(), L)]
    for ex in (True, False):
        g = opt.PoseGraph(n, fac, fixed=[3], exact=ex)
        J = g.jacobian(X).toarray()
        for b, (i, j, Z, L) in enumerate(fac):
            r, Ji, Jj = opt.between_residual(X[i], X[j], Z, ex)
            assert np.array_equal(g.residual(X)[b], L @ r)
            for k, M in ((i, Ji), (j, Jj)):
                if k != 3:
                    assert np.array_equal(J[6 * b:6 * b + 6, 6 * g.col[k]:6 * g.col[k] + 6], L @ M)


@pytest.mark.parametrize("sparse", [True, False])
def test_marginal_cov_refuses_a_graph_nothing_holds(sparse):
    """Two poses on a line, one measurement between them: no covariance exists. With pose 0 held the variance of the
    other is that of the measurement, 0.25."""
    H = np.array([[4.0, -4.0], [-4.0, 4.0]])
    wrap = sp.csc_matrix if sparse else np.asarray
    with pytest.raises(ValueError, match="hold"):
        opt.marginal_cov(wrap(H + 1e-15 * np.eye(2)), [0, 1], 1)
    assert np.allclose(opt.marginal_cov(wrap(H[1:, 1:]), [0], 1), 0.25)


def test_marginal_cov_accepts_a_long_chain():
    """A walk of 20,000 steps of variance 1 from a held start: the variance of place k is k. Its last place is 40,000 times less certain
    than its own diagonal says, which is ordinary and no sign of a graph that nothing holds."""
    n = 20000
    H = sp.diags([np.r_[np.full(n - 1, 2.0), 1.0], -np.ones(n - 1), -np.ones(n - 1)], [0, 1, -1], format="csc")
    assert np.allclose(np.ravel(opt.marginal_cov(H, [0, 9999, n - 1], 1)), [1, 10000, n], rtol=1e-6)


@pytest.mark.parametrize("wrap", [np.asarray, sp.csc_matrix])
def test_marginal_cov_refuses_an_exactly_singular_matrix_in_the_same_words(wrap):
    with pytest.raises(ValueError, match="hold"):
        opt.marginal_cov(wrap(np.array([[4.0, -4.0], [-4.0, 4.0]])), [0], 1)


@pytest.mark.parametrize("method", ["lm", "gn"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_measurement_that_is_no_number_is_named_as_such(method, bad):
    """It used to come back as a singular graph, and the search for the fault began at the wrong end."""
    def step(x):
        return make_T(np.eye(3), [x, 0, 0])
    noise = Noise.sigmas([0.1] * 6)
    edges = [(0, 1, step(1.0), noise), (1, 2, step(1.0), noise), (0, 2, step(bad), noise)]
    X = np.array([step(0.0), step(0.9), step(2.1)])
    with np.errstate(invalid="ignore"):
        Y, h = opt.solve(graph.PoseGraph(lie.SE3, 3, edges, fixed=[0]), X, method=method)
    assert not h["finite"] and not h["converged"] and not h["singular"] and np.array_equal(X, Y)


@pytest.mark.parametrize("method", ["lm", "gn"])
def test_out_of_iterations_at_the_minimum_counts_as_arrived(method):
    """Known answer: the minimum of a linear problem from numpy's least squares. One Gauss-Newton step lands on it."""
    A, b = rng.normal(size=(12, 3)), rng.normal(size=12)
    prob = opt.VectorProblem(lambda x: A @ x - b, lambda x: A)
    best = np.linalg.lstsq(A, b, rcond=None)[0]
    n = 1 if method == "gn" else 3                                            # LM stops by itself after four
    x, h = opt.solve(prob, np.zeros(3), method=method, max_iter=n)
    assert len(h["cost"]) == n + 1 and np.abs(x - best).max() < 1e-8 and h["converged"]
    x, h = opt.solve(prob, np.full(3, 1e3), max_iter=1, tau=1.0)              # one heavily damped step is far from it
    assert np.abs(x - best).max() > 1.0 and not h["converged"]
