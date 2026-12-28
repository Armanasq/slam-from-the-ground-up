"""slamfoundry.certify against independent answers: noise-free graphs (exact solutions), dense LAPACK eigenvalues of the
explicitly formed reduced certificate, graph.SyncProblem (chapter 13's evaluation of SE-Sync's objective), and the
von Mises variance for the Langevin sampler."""
import numpy as np
import pytest
import scipy.linalg as sla
from slamfoundry import certify as cf, graph, solve
from slamfoundry.core import lie


def _graph(d=3, seed=0, kappa=200.0, tau=100.0, noise=True):
    rng = np.random.default_rng(seed)
    X, e = cf.cube(3, 0.5, kappa, tau, rng)
    if d == 2 or not noise:
        I, J = e["I"], e["J"]
        e["R"] = np.swapaxes(X[I, :3, :3], 1, 2) @ X[J, :3, :3]
        e["t"] = np.einsum("mba,mb->ma", X[I, :3, :3], X[J, :3, 3] - X[I, :3, 3])
    return X, e


def _factors(e):
    d = e["d"]
    Z = np.zeros((len(e["I"]), d + 1, d + 1))
    Z[:, :d, :d], Z[:, :d, d], Z[:, d, d] = e["R"], e["t"], 1.0
    return [(int(i), int(j), z, None) for i, j, z in zip(e["I"], e["J"], Z)]


def test_cost_equals_sync_problem():
    X, e = _graph()
    M = cf.data_matrix(e)
    spb = graph.SyncProblem(_factors(e), e["kappa"], e["tau"], 3)
    rng = np.random.default_rng(1)
    Xr = X.copy()
    Xr[:, :3, 3] += rng.standard_normal((len(X), 3))
    assert abs(cf.cost(M, cf.stack(Xr)) - spb.cost(Xr)) <= 1e-10 * spb.cost(Xr)
    assert np.allclose(cf.unstack(cf.stack(Xr), len(X)), Xr)


def test_chordal_and_translations_exact_without_noise():
    X, e = _graph(noise=False)
    M = cf.data_matrix(e)
    R = cf.chordal_rotations(e)
    assert np.abs(R - X[:, :3, :3]).max() < 1e-10            # pose 0 of the cube is the identity
    Y = cf.from_rotations(M, R, e["n"])
    assert np.abs(Y[:, :e["n"]].T - X[:, :3, 3]).max() < 1e-9
    # tr(Y M Y^T) of a zero-residual point cancels terms of size |M| |Y|^2: rounding, not zero
    assert cf.cost(M, Y) < 1e-14 * abs(M).sum() * np.abs(Y).max() ** 2


def test_certificate_at_noise_free_truth():
    X, e = _graph(noise=False)
    M = cf.data_matrix(e)
    Y = cf.stack(X)
    S, _ = cf.certificate_matrix(M, Y, e["n"], 3)
    assert np.abs(S @ Y.T).max() < 1e-10                     # the rows of Y span the null space
    w, _, _ = cf.min_eigenvalue(S, e["n"], 3)
    assert abs(w[0]) < 1e-9 and w[3] > 1e-3


@pytest.mark.parametrize("translations", [True, False])
def test_certificate_away_from_the_optimum_by_blocks(translations):
    """S = M - diag(0, Lambda_1, ..., Lambda_n), written into a dense matrix block by block."""
    X, e = _graph(kappa=2.0, tau=5.0)
    n = e["n"]
    nt, M = (n, cf.data_matrix(e)) if translations else (0, cf.data_matrix(e)[n:, n:])
    Y = np.random.default_rng(5).normal(size=(4, M.shape[0]))
    S, Lam = cf.certificate_matrix(M, Y, n, 3, nt)
    want = M.toarray()
    for i in range(n):
        A = Y[:, nt + 3 * i:nt + 3 * i + 3].T @ (Y @ M.toarray())[:, nt + 3 * i:nt + 3 * i + 3]
        want[nt + 3 * i:nt + 3 * i + 3, nt + 3 * i:nt + 3 * i + 3] -= (A + A.T) / 2
    assert np.abs(Lam).max() > 1 and np.abs(S.toarray() - want).max() < 1e-12 * np.abs(want).max()


@pytest.mark.parametrize("d", [2, 3])
def test_weights_of_se_sync_by_definition(d):
    """tau = d / tr(Omega_t^-1), kappa = Omega_33 in the plane and 3 / (2 tr(Omega_R^-1)) in space, one measurement at a time."""
    A = np.random.default_rng(6).normal(size=(7, 3 * d - 3, 3 * d - 3))
    info = A @ np.swapaxes(A, 1, 2) + np.eye(3 * d - 3)
    kappa, tau = graph.sync_weights(info, d)
    for I, k, t in zip(info, kappa, tau, strict=True):
        C = [np.linalg.solve(B, np.eye(len(B))) for B in (I[:d, :d], I[d:, d:])]
        assert np.isclose(t, d / np.trace(C[0]), rtol=1e-12)
        assert np.isclose(k, I[2, 2] if d == 2 else 1.5 / np.trace(C[1]), rtol=1e-12)


def test_min_eigenvalue_matches_lapack_and_counts_inertia():
    X, e = _graph(kappa=2.0, tau=5.0)
    M = cf.data_matrix(e)
    n = e["n"]
    rng = np.random.default_rng(3)
    R = cf.project_so(rng.standard_normal((n, 3, 3)))
    R = np.swapaxes(R[0], 0, 1)[None] @ R
    Y = cf.from_rotations(M, R, n)                           # far from optimal: negative eigenvalues
    S, _ = cf.certificate_matrix(M, Y, n, 3)
    wd = sla.eigh(cf.dense_reduced(S, n), eigvals_only=True)
    w, _, _ = cf.min_eigenvalue(S, n, 3, k=6)
    assert wd[0] < -1e-3
    assert np.abs(w - wd[:6]).max() < 1e-9 * np.abs(wd).max()
    Sg = S[1:, 1:].tocsc()
    B = cf.sp.diags(np.r_[np.zeros(n - 1), np.ones(3 * n)]).tocsc()
    for sigma in (wd[0] - 1, 0.5 * (wd[2] + wd[3]), 0.0):
        assert cf._below(Sg, B, sigma) == int(np.sum(wd < sigma))


def test_min_eigenvalue_with_a_far_shift():
    """The rank-4 certificate of chapter 33's cube at 20 degrees, seed 20010 (1000 poses). Its smallest eigenvalue is
    -3.39, so the shift is -10, and ARPACK given the pencil with its singular B stopped here with error -9999."""
    from pathlib import Path
    from scipy.sparse import load_npz
    S = load_npz(Path(__file__).parent / "data" / "certificate_cube_20deg_seed20010.npz")
    n = 1000
    D = cf.dense_reduced(S, n)
    wd = sla.eigh(D, eigvals_only=True, subset_by_index=[0, 4])
    w, V, sigma = cf.min_eigenvalue(S, n, 3)
    assert sigma < wd[0] and np.abs(w - wd).max() < 1e-10
    v = V[n - 1:]                                            # rotation part: an eigenvector of the reduced matrix
    assert np.abs(D @ v - v * w).max() < 1e-9 and np.abs(v.T @ v - np.eye(5)).max() < 1e-9
    r = (S[1:, 1:] @ V)[:n - 1]                              # translation part: eliminated exactly
    assert np.abs(r).max() < 1e-9


def test_gap_bound_brackets_the_optimum():
    """F - d n |lam_min| <= p_SDP <= p_MLE <= F at any feasible candidate; checked against Newton's optimum from the
    noise-free truth (certified by its own lam_min >= 0)."""
    X, e = _graph(kappa=5.0, tau=20.0, seed=2)
    M = cf.data_matrix(e)
    n = e["n"]
    x, _ = cf.newton(e, M, (X[:, :3, 3].copy(), X[:, :3, :3].copy()), g_abs=1e-12)
    Ys = cf.optimal_translations(M, cf.LiftedSync(e, 3).to_Y(x), n)
    cs = cf.certify(M, Ys, n, 3, 1e-9)
    assert cs["ok"]
    rng = np.random.default_rng(5)
    R = cf.project_so(Ys[:, n:].reshape(3, n, 3).transpose(1, 0, 2) + 0.3 * rng.standard_normal((n, 3, 3)))
    R = np.swapaxes(R[0], 0, 1)[None] @ R
    Y = cf.from_rotations(M, R, n)
    c = cf.certify(M, Y, n, 3, 1e-9)
    assert c["F"] - c["gap"] <= cs["F"] + 1e-9 <= c["F"]


def test_lifted_problem_and_rounding():
    X, e = _graph(seed=4)
    M = cf.data_matrix(e)
    n = e["n"]
    Y = cf.stack(X)
    for r in (3, 4, 5):
        prob = cf.LiftedSync(e, r)
        x = cf.lift_state(Y, n, 3, r)
        assert abs(np.sum(prob.residual(x) ** 2) - cf.cost(M, Y)) < 1e-9 * cf.cost(M, Y)
        assert np.allclose(prob.to_Y(x)[:3], Y)
    A = sla.qr(np.random.default_rng(6).standard_normal((5, 5)))[0]
    Yl = A @ np.vstack([Y, np.zeros((2, Y.shape[1]))])        # an orthogonal transform of a rank-3 point
    R = cf.round_solution(Yl, n, 3)
    Rt = X[:, :3, :3]
    G = R[0] @ Rt[0].T                                       # the rounding is defined up to a global rotation
    assert np.abs(G[None] @ Rt - R).max() < 1e-9


def test_langevin_rms_angle():
    rng = np.random.default_rng(7)
    for d in (2, 3):
        Rs = cf.langevin(20000, 50.0, d, rng)
        if d == 2:
            th = np.arctan2(Rs[:, 1, 0], Rs[:, 0, 0])
        else:
            th = np.arccos(np.clip((np.trace(Rs, axis1=1, axis2=2) - 1) / 2, -1, 1))
        # E theta^2 by quadrature under exp(2 kappa cos theta) times the volume element of SO(d), 1 in 2D and
        # 1 - cos theta in 3D; 20000 samples give about 1 % scatter. (Until 2026-12-22 this used the 2D element for
        # both, and so agreed with a generator whose 3D noise was sqrt(3) too small.)
        from scipy.integrate import quad
        lam = 100.0
        w = lambda t: np.exp(lam * (np.cos(t) - 1)) * (1 if d == 2 else 1 - np.cos(t))
        m2 = quad(lambda t: t * t * w(t), 0, np.pi, points=[0.1, 0.5])[0] / quad(w, 0, np.pi, points=[0.1, 0.5])[0]
        assert abs(np.mean(th ** 2) / m2 - 1) < 0.04


@pytest.mark.parametrize("d", [2, 3])
def test_chordal_start(d):
    """Without noise the start is the answer. With noise it costs far less than a bad odometry chain, and solve goes on from it."""
    G = lie.SE2 if d == 2 else lie.SE3
    rng = np.random.default_rng(3)
    n, L = 150, np.diag(np.full(G.dim, 20.0))
    X = [np.eye(d + 1)]
    for _ in range(n - 1):
        X.append(X[-1] @ G.exp(np.r_[1.0, np.zeros(d - 1), rng.normal(0, 0.3, G.dim - d)]))
    X = np.array(X)
    ij = [(k, k + 1) for k in range(n - 1)] + [tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(60)]
    made = lambda s: [(int(i), int(j), np.linalg.inv(X[i]) @ X[j] @ G.exp(s * rng.normal(size=G.dim)), L) for i, j in ij]
    assert np.abs(cf.chordal_start(made(0.0)) - X).max() < 1e-9
    noisy = made(0.05)
    P = solve.from_pose_graph(graph.PoseGraph(G, n, noisy, fixed=[0]))
    start, chain = cf.chordal_start(noisy), graph.odometry_chain(G, n, noisy)
    assert np.abs(start[0] - np.eye(d + 1)).max() < 1e-12 and P.cost({"x": start}) < 0.01 * P.cost({"x": chain})
    _, rep = solve.solve(P, {"x": start})
    assert rep.converged and rep.cost[-1] < rep.cost[0] and rep.rejected == 0
    with pytest.raises(ValueError, match="2 parts"):
        cf.chordal_start([f for f in noisy if (f[0] < 70) == (f[1] < 70)])
    with pytest.raises(ValueError, match="2 parts"):
        cf.chordal_start(noisy, n + 1)                                                 # a pose that nothing measures
