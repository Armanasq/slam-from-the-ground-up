"""Chapter 03 checks. Independent answers: scipy.linalg.expm (Pade, no small-angle branch), scipy Rotation, GTSAM 4.2,
and central differences. The convention tests pin the course's choices: right perturbation, SE(3) tangent (rho, theta)."""
import numpy as np
import gtsam
from scipy.linalg import expm
from scipy.spatial.transform import Rotation
from slamfoundry import lie

rng = np.random.default_rng(3)
ANGLES = [0.0, 1e-12, 1e-8, 1e-4, lie.SERIES_BELOW * (1 - 1e-12), lie.SERIES_BELOW, 0.5, 2.0, np.pi - 1e-9]


def rand_tangent(G, th):
    a = rng.normal(size=3)
    w = th * a / np.linalg.norm(a)
    if G.dim == 3:
        return w
    rho = 2 * rng.normal(size=3)
    return np.concatenate([rho, w] + ([[rng.uniform(-1, 1)]] if G.dim == 7 else []))


def hatm(G, x):
    return lie.hat(x) if G.dim == 3 else lie.hat_se3(x) if G.dim == 6 else lie.hat_sim3(x)


def test_exp_against_expm_and_log_round_trip():
    for G in (lie.SO3, lie.SE3, lie.Sim3):
        for th in ANGLES:
            x = rand_tangent(G, th)
            X = G.exp(x)
            assert np.allclose(X, expm(hatm(G, x)), rtol=0, atol=1e-12 * max(1, np.abs(X).max())), (G.name, th)
            assert np.allclose(G.log(X), x, rtol=0, atol=1e-9), (G.name, th)


def test_exp_so3_is_batched():
    w = rng.normal(size=(5, 7, 3))
    assert np.allclose(lie.exp_so3(w)[2, 3], lie.exp_so3(w[2, 3]))


def test_log_so3_near_pi_and_at_pi():
    for d in [1e-1, 1e-4, 1e-7, 1e-10]:
        w = (np.pi - d) * np.array([0.6, -0.8, 0.0])
        assert np.allclose(lie.log_so3(Rotation.from_rotvec(w).as_matrix()), w, atol=1e-13), d
    R = Rotation.from_rotvec([np.pi, 0, 0]).as_matrix()
    assert np.allclose(lie.exp_so3(lie.log_so3(R)), R, atol=1e-15)


def test_so3_against_scipy():
    for w in Rotation.random(100, random_state=4).as_rotvec():
        assert np.allclose(lie.exp_so3(w), Rotation.from_rotvec(w).as_matrix(), atol=1e-14)
        assert np.allclose(lie.log_so3(Rotation.from_rotvec(w).as_matrix()), w, atol=1e-12)


def test_against_gtsam_with_the_tangent_order_swapped():
    P = lie.GTSAM_PERM
    for _ in range(50):
        xi = rand_tangent(lie.SE3, rng.uniform(1e-3, np.pi - 1e-3))
        T = lie.exp_se3(xi)
        assert np.allclose(gtsam.Pose3.Expmap(P @ xi).matrix(), T, atol=1e-12)
        assert np.allclose(P.T @ gtsam.Pose3.Logmap(gtsam.Pose3(T)), xi, atol=1e-9)
        assert np.allclose(P.T @ gtsam.Pose3.ExpmapDerivative(P @ xi) @ P, lie.jr_se3(xi), atol=1e-9)
        assert np.allclose(P.T @ gtsam.Pose3.LogmapDerivative(gtsam.Pose3(T)) @ P, lie.jr_inv_se3(xi), atol=1e-9)
        assert np.allclose(P.T @ gtsam.Pose3(T).AdjointMap() @ P, lie.Ad_se3(T), atol=1e-12)


def test_closed_form_jacobians_equal_their_series():
    for th in ANGLES:
        xi = rand_tangent(lie.SE3, th)
        assert np.allclose(lie.jl_se3(xi), lie._series(lie.ad_se3(xi)), atol=1e-13), th
        assert np.allclose(lie.jl_so3(xi[3:]), lie._series(lie.hat(xi[3:])), atol=1e-15), th


def test_q_block_of_the_chapter_equals_its_integral():
    """eq-q-se3 as the page writes it, against Q = int_0^1 [t(s)]x R(s) ds by 30-point Gauss-Legendre quadrature, and the
    page's hand entries. The quadrature is the independent answer: it uses exp_se3 and no Jacobian."""
    def q_block(rho, th):
        P, W, a = lie.hat(rho), lie.hat(th), np.linalg.norm(th)
        C, D, E = (a - np.sin(a)) / a**3, (1 - a**2 / 2 - np.cos(a)) / a**4, (a - np.sin(a) - a**3 / 6) / a**5
        return (P / 2 + C * (W @ P + P @ W) - D * (W @ W @ P + P @ W @ W)
                - (th @ rho) * ((C + 3 * D) * W + (3 * E - D) * W @ W))
    Q = q_block(np.array([1.0, 0, 2]), np.array([0, 0, 0.1]))
    assert abs(Q[0, 2] - 0.016658) < 1e-6 and abs(Q[1, 2] + 0.499583) < 1e-6
    r, (x, w) = np.random.default_rng(3), np.polynomial.legendre.leggauss(30)
    for _ in range(50):
        rho, th = r.normal(size=3), r.uniform(0.3, 3) * (lambda a: a / np.linalg.norm(a))(r.normal(size=3))
        Ts = [(lie.exp_se3(s * np.r_[rho, th]), wi / 2) for s, wi in zip((x + 1) / 2, w)]
        I = sum(wi * lie.hat(T[:3, 3]) @ T[:3, :3] for T, wi in Ts)
        assert np.abs(q_block(rho, th) - I).max() < 1e-12 and np.abs(lie.jl_se3(np.r_[rho, th])[:3, 3:] - I).max() < 1e-12


def test_adjoint_definition():
    for G in (lie.SO3, lie.SE3, lie.Sim3):
        X, x = G.exp(rand_tangent(G, 1.0)), rand_tangent(G, 0.3)
        assert np.allclose(G.exp(G.Ad(X) @ x), X @ G.exp(x) @ G.inv(X), atol=1e-12), G.name


def jacobian_pairs(G, X, x, p):
    """(name, analytic, numeric) for every Jacobian the module provides, under the right retraction."""
    vplus, vminus = (lambda a, d: a + d), (lambda a, b: a - b)
    rp, rm = (lambda A, d: lie.plus(G, A, d)), (lambda B, A: lie.minus(G, B, A))
    lp, lm = (lambda A, d: lie.plus_left(G, A, d)), (lambda B, A: lie.minus_left(G, B, A))
    Y = G.exp(rand_tangent(G, 0.7))
    Jx, Jy = lie.jac_compose(G, X, Y)
    Ja, Jp = lie.jac_act(G, X, p)
    n = G.dim
    return [
        ("jr", G.jr(x), lie.numdiff(G.exp, x, vplus, rm, n)),
        ("jl", G.jl(x), lie.numdiff(G.exp, x, vplus, lm, n)),
        ("jr_inv", G.jr_inv(x), lie.numdiff(G.log, G.exp(x), rp, vminus, n)),
        ("jl_inv", G.jl_inv(x), lie.numdiff(G.log, G.exp(x), lp, vminus, n)),
        ("inverse", lie.jac_inverse(G, X), lie.numdiff(G.inv, X, rp, rm, n)),
        ("compose_X", Jx, lie.numdiff(lambda A: A @ Y, X, rp, rm, n)),
        ("compose_Y", Jy, lie.numdiff(lambda B: X @ B, Y, rp, rm, n)),
        ("act_X", Ja, lie.numdiff(lambda A: lie.act(A, p), X, rp, vminus, n)),
        ("act_p", Jp, lie.numdiff(lambda q: lie.act(X, q), p, vplus, vminus, 3)),
    ]


def test_every_jacobian_against_central_differences():
    for G in (lie.SO3, lie.SE3, lie.Sim3):
        for th in [1e-6, 0.1, 1.0, 3.0]:
            X, x, p = G.exp(rand_tangent(G, 1.3)), rand_tangent(G, th), rng.normal(size=3)
            for name, A, N in jacobian_pairs(G, X, x, p):
                assert np.abs(A - N).max() <= 1e-6 * max(1, np.abs(A).max()), (G.name, name, th)


def test_the_tester_catches_a_wrong_sign_and_a_wrong_side():
    w = np.array([0.3, -0.5, 0.8])
    K = lie.hat(w)
    th = np.linalg.norm(w)
    broken = np.eye(3) + (1 - np.cos(th)) / th**2 * K + (th - np.sin(th)) / th**3 * K @ K   # sign of K flipped
    num = lie.numdiff(lie.exp_so3, w, lambda a, d: a + d, lambda B, A: lie.log_so3(A.T @ B), 3)
    assert np.abs(broken - num).max() > 1e-2
    G = lie.SE3
    X, Y = G.exp(rand_tangent(G, 1.0)), G.exp(rand_tangent(G, 1.0))
    left = lie.numdiff(lambda A: A @ Y, X, lambda A, d: lie.plus_left(G, A, d), lambda B, A: lie.minus_left(G, B, A), 6)
    assert np.abs(lie.jac_compose(G, X, Y)[0] - left).max() > 1e-2       # a right Jacobian fails a left tester
    assert np.allclose(left, np.eye(6), atol=1e-7)                          # Ad(XY) Ad(Y^-1) Ad(X)^-1 = I


def test_first_order_covariance_matches_monte_carlo_on_a_straight_line():
    dT = np.repeat(lie.exp_se3(np.array([0, 0, 1.0, 0, 0.01, 0]))[None], 50, axis=0)
    Q = np.diag([1e-4] * 3 + [0, 1e-6, 0])
    S = lie.propagate_cov(dT, Q)
    T = lie.sample_end_poses(np.eye(4), dT, Q, 4000, np.random.default_rng(0))
    Tn = np.linalg.matrix_power(dT[0], 50)
    d = np.array([lie.log_se3(np.linalg.inv(Tn) @ t) for t in T])
    i = [0, 2, 4]
    assert np.allclose(np.cov(d.T)[np.ix_(i, i)], S[np.ix_(i, i)], rtol=0.1, atol=1e-9)


def test_coefficients_are_even_in_the_angle():
    # chapter 13 found _A/_B wrong for negative angles: the closed-form branch tested th, not |th|
    from slamfoundry import lie
    th = np.array([-3.0, -0.5, -1e-6, 1e-6, 0.5, 3.0])
    for f in (lie._A, lie._B, lie._C, lie._D):
        assert np.allclose(f(th), f(-th), rtol=1e-12, atol=0)
    assert np.isclose(lie._A(-0.5), np.sin(0.5) / 0.5, rtol=1e-14)


def test_single_vector_hat_is_stacked_hat_bit_for_bit():
    """lie.hat's one-vector shortcut (fix for the 25x speed regression of 87c2c54) must give the stacked branch's exact values."""
    ws = np.random.default_rng(9).normal(size=(2000, 3)) * np.random.default_rng(9).choice([1e-9, 1e-3, 1.0, 3.0], (2000, 1))
    st = lie.hat(ws)
    assert all(np.array_equal(lie.hat(w), st[k]) for k, w in enumerate(ws))
