"""Chapter 13 checks of slamfoundry.graph. Known answers: scipy's matrix exponential for Exp on SE(2), the definition of the
adjoint, central differences with the course's right retraction for every Jacobian, slamfoundry.opt's SE(3) between factor
(chapter 05), hand counts of fill-in on graphs whose fill is known (a path, a star, a tree), SuperLU's factor for the
fill of a random order, a dense inverse for the Schur complement, and SE-Sync's cost being zero on noise-free data."""
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import pytest
from slamfoundry import graph, lie, opt, robust
from slamfoundry.factors import Noise

rng = np.random.default_rng(13)
G2, G3 = graph.SE2, lie.SE3
vm = lambda a, b: a - b


def hat2(x):
    return np.array([[0, -x[2], x[0]], [x[2], 0, x[1]], [0, 0, 0]])


def test_se2_exp_equals_expm_and_log_inverts_it():
    for s in (1e-9, 1e-3, 0.5, 3.0):
        for _ in range(20):
            x = rng.normal(size=3) * s
            x[2] = np.clip(x[2], -3.1, 3.1)
            T = graph.exp_se2(x)
            assert np.abs(T - sla.expm(hat2(x))).max() < 1e-12 * max(1, np.abs(x).max())
            assert np.abs(graph.log_se2(T) - x).max() < 1e-10 * max(1, np.abs(x).max())
    X = rng.normal(size=(5, 3))
    assert np.allclose(graph.exp_se2(X), [graph.exp_se2(x) for x in X])


def test_se2_adjoint_and_right_jacobian():
    for _ in range(20):
        T, x = graph.exp_se2(rng.normal(size=3)), rng.normal(size=3) * 0.7
        lhs = T @ graph.exp_se2(x) @ graph.inv_se2(T)
        assert np.abs(lhs - graph.exp_se2(graph.Ad_se2(T) @ x)).max() < 1e-12
        N = lie.numdiff(lambda v: graph.exp_se2(v), x, lambda a, d: a + d, lambda B, A: lie.minus(G2, B, A), 3)
        assert np.abs(graph.jr_se2(x) - N).max() < 1e-7
    x = np.array([0.3, -0.2, 1e-9])
    assert np.abs(graph.jr_se2(x) @ G2.jr_inv(x) - np.eye(3)).max() < 1e-14


def test_between_jacobians_equal_central_differences_on_both_groups():
    for G, rp in ((G2, lambda x: graph.exp_se2(x)), (G3, lambda x: lie.exp_se3(x))):
        rplus = lambda T, d, G=G: lie.plus(G, T, d)
        for _ in range(10):
            Ti, Tj, Z = rp(rng.normal(size=G.dim)), rp(rng.normal(size=G.dim)), rp(0.5 * rng.normal(size=G.dim))
            _, Ji, Jj = graph.between(G, Ti, Tj, Z)
            Ni = lie.numdiff(lambda A: graph.between(G, A, Tj, Z)[0], Ti, rplus, vm, G.dim)
            Nj = lie.numdiff(lambda B: graph.between(G, Ti, B, Z)[0], Tj, rplus, vm, G.dim)
            assert np.abs(Ji - Ni).max() < 1e-6 and np.abs(Jj - Nj).max() < 1e-6


def test_se3_between_equals_chapter_05():
    for _ in range(10):
        Ti, Tj, Z = (lie.exp_se3(rng.normal(size=6)) for _ in range(3))
        for ex in (True, False):
            a, b = graph.between(G3, Ti, Tj, Z, ex), opt.between_residual(Ti, Tj, Z, ex)
            assert all(np.abs(u - v).max() < 1e-12 for u, v in zip(a, b))


def test_pose_graph_jacobian_equals_central_differences():
    n = 6
    X = graph.exp_se2(rng.normal(size=(n, 3)))
    L = np.diag([10.0, 10.0, 50.0])
    fac = [(k, k + 1, graph.exp_se2(0.3 * rng.normal(size=3)), L) for k in range(n - 1)] + \
          [(0, 4, graph.exp_se2(0.3 * rng.normal(size=3)), L)]
    g = graph.PoseGraph(G2, n, fac, priors=[(2, graph.exp_se2(rng.normal(size=3)), L)], fixed=[5])
    J = g.jacobian(X).toarray()
    N = lie.numdiff(lambda Y: g.residual(Y).ravel(), X, g.retract, vm, 3 * len(g.free))
    assert np.abs(J - N).max() < 1e-5 * max(1, np.abs(J).max())


def test_fill_hand_counts():
    n = 12
    path = graph.adjacency(n, [(k, k + 1) for k in range(n - 1)])
    assert graph.eliminate(path, list(range(n)))[0] == n - 1                                  # in path order: no fill
    assert graph.eliminate(path, list(range(n))[::-1])[0] == n - 1
    odd_first = list(range(1, n, 2)) + list(range(0, n, 2))           # odd 1..9 each join two even neighbours
    assert graph.eliminate(path, odd_first)[0] == n - 1 + (n // 2 - 1)
    star = graph.adjacency(n, [(0, k) for k in range(1, n)])
    assert graph.eliminate(star, list(range(n)))[0] == n * (n - 1) // 2                         # hub first: a clique
    assert graph.eliminate(star, list(range(1, n)) + [0])[0] == n - 1                         # leaves first: none
    tree = graph.adjacency(n, [(k, (k - 1) // 2) for k in range(1, n)])
    assert graph.eliminate(tree, graph.min_degree_order(tree))[0] == n - 1                    # trees are chordal
    assert graph.eliminate(star, graph.min_degree_order(star, largest=True))[0] == n * (n - 1) // 2


def test_symbolic_fill_equals_superlu_factor():
    n, d = 40, 3
    pairs = [(k, k + 1) for k in range(n - 1)] + [tuple(rng.choice(n, 2, replace=False)) for _ in range(15)]
    B = sp.lil_matrix((d * n, d * n))
    for i, j in pairs:
        A = rng.normal(size=(d, d))
        B[d * i:d * i + d, d * j:d * j + d] = A
        B[d * j:d * j + d, d * i:d * i + d] = A.T
    H = (B + sp.eye(d * n) * 100).tocsc()                         # SPD by diagonal dominance is not needed: check below
    H = (H @ H.T).tocsc()                                          # SPD, pattern of the 2-step graph
    pairs2 = {(i, j) for i in range(n) for j in range(n) if i < j and abs(H[d * i:d * i + d, d * j:d * j + d]).sum() > 0}
    adj = graph.adjacency(n, pairs2)
    for order in (list(range(n)), list(rng.permutation(n)), graph.min_degree_order(adj)):
        off, _ = graph.eliminate(adj, order)
        lu = graph.cholesky_factor(H, graph.scalar_perm(order, d))
        assert lu.L.nnz == d * (d + 1) // 2 * n + d * d * off


def test_schur_complement_inverse_is_the_marginal_covariance():
    n = 30
    A = rng.normal(size=(n + 10, n))
    H, b = A.T @ A, rng.normal(size=n)
    drop = np.array([0, 3, 4, 10, 29])
    Hk, bk, keep = graph.marginalize(sp.csc_matrix(H), b, drop)
    P = np.linalg.inv(H)
    assert np.abs(np.linalg.inv(Hk) - P[np.ix_(keep, keep)]).max() < 1e-10 * np.abs(P).max()
    assert np.abs(np.linalg.solve(Hk, bk) - np.linalg.solve(H, b)[keep]).max() < 1e-10


def test_sync_problem_jacobian_and_zero_cost_on_exact_data():
    for d, G, rp in ((2, G2, graph.exp_se2), (3, G3, lie.exp_se3)):
        n = 5
        X = rp(rng.normal(size=(n, G.dim)))
        fac = [(i, j, G.inv(X[i]) @ X[j], None) for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 3)]]
        sp_ = graph.SyncProblem(fac, np.full(5, 2.0), np.full(5, 3.0), d)
        assert sp_.cost(X) < 1e-20
        Y = sp_.retract(X, 0.3 * rng.normal(size=(n - 1) * G.dim))
        J = sp_.jacobian(Y).toarray()
        N = lie.numdiff(lambda Z: sp_.residual(Z).ravel(), Y, sp_.retract, vm, (n - 1) * G.dim)
        assert np.abs(J - N).max() < 1e-6 * max(1, np.abs(J).max())


def test_stacked_se3_equals_slamfoundry_lie_including_angles_near_pi():
    xi = rng.normal(size=(50, 6))
    xi[:10, 3:] *= 3.1 / np.linalg.norm(xi[:10, 3:], axis=1, keepdims=True)    # rotations near pi
    T = lie.exp_se3(xi)
    L = graph._log_se3_b(T)
    assert np.abs(L - np.array([lie.log_se3(t) for t in T])).max() < 1e-10
    assert np.abs(graph._jr_inv_se3_b(xi) - np.array([lie.jr_inv_se3(x) for x in xi])).max() < 1e-10
    assert np.abs(graph._Ad_se3_b(T) - np.array([lie.Ad_se3(t) for t in T])).max() < 1e-12


def test_se3_pose_graph_equals_chapter_05_and_central_differences():
    n = 6
    X = lie.exp_se3(rng.normal(size=(n, 6)))
    L = np.diag(1 / np.array([0.1] * 3 + [0.02] * 3))
    fac = [(k, k + 1, lie.exp_se3(0.3 * rng.normal(size=6)), L) for k in range(n - 1)] + [(4, 0, lie.exp_se3(0.3 * rng.normal(size=6)), L)]
    pri = [(2, lie.exp_se3(rng.normal(size=6)), L)]
    for ex in (True, False):
        a, b = graph.PoseGraph(G3, n, fac, pri, fixed=[1], exact=ex), opt.PoseGraph(n, fac, pri, fixed=[1], exact=ex)
        assert np.abs(a.residual(X) - b.residual(X)).max() < 1e-12
        assert np.abs((a.jacobian(X) - b.jacobian(X)).toarray()).max() < 1e-10
    g = graph.PoseGraph(G3, n, fac, pri, fixed=[1])
    J = g.jacobian(X).toarray()
    N = lie.numdiff(lambda Y: g.residual(Y).ravel(), X, g.retract, vm, 6 * len(g.free))
    assert np.abs(J - N).max() < 1e-5 * max(1, np.abs(J).max())


def test_noise_objects_and_the_verdict_on_the_fit():
    """A Noise in place of the whitener gives the same graph, whether it was made from sigmas, a covariance or an
    information. history["dof"] counts equations minus unknowns: 3 edges and 2 free poses in the plane leave 3."""
    from slamfoundry.factors import Noise
    s = np.array([0.1, 0.2, 0.05])
    Z = graph.exp_se2(np.array([1.0, 0, 0.1]))
    ref = None
    for n in (np.diag(1 / s), Noise.sigmas(s), Noise.cov(np.diag(s**2)), Noise.info(np.diag(1 / s**2))):
        g = graph.PoseGraph(graph.SE2, 3, [(0, 1, Z, n), (1, 2, Z, n), (0, 2, Z @ Z, n)], fixed=[0], priors=[(1, Z, n)])
        r = g.residual(np.tile(np.eye(3), (3, 1, 1)))
        ref = r if ref is None else ref
        assert np.allclose(r, ref, rtol=1e-12)
    g = graph.PoseGraph(graph.SE2, 3, [(0, 1, Z, n), (1, 2, Z, n), (0, 2, Z @ Z, n)], fixed=[0])
    _, h = opt.solve(g, np.tile(np.eye(3), (3, 1, 1)))
    assert h["dof"] == 3 and h["cost"][-1] < 1e-15


def test_a_full_covariance_weighs_the_residual_as_it_should():
    """r^T C^-1 r for a covariance with correlations, by the definition; a transposed whitener gives another number."""
    from slamfoundry.factors import Noise
    A = np.random.default_rng(3).normal(size=(3, 3))
    C = A @ A.T + 0.1 * np.eye(3)
    d = np.array([0.03, -0.02, 0.01])
    Z = graph.exp_se2(np.array([1.0, 0.5, 0.2]))
    for n in (Noise.cov(C), Noise.info(np.linalg.inv(C))):
        g = graph.PoseGraph(graph.SE2, 2, [(0, 1, Z, n)], fixed=[0])
        r = g.residual(np.stack([np.eye(3), Z @ graph.exp_se2(d)]))[0]
        assert np.isclose(r @ r, d @ np.linalg.solve(C, d), rtol=1e-9)


def loop_graph(L, seed=0, n=30, sigma=(0.05, 0.05, 0.01), wrong=0.0, noise=1.0):
    """A lap in the plane with two good closures, and one that is wrong by `wrong` metres. L goes to the graph as it is."""
    r, s = np.random.default_rng(seed), np.asarray(sigma)
    step = graph.exp_se2(np.array([1.0, 0.0, 2 * np.pi / n]))
    T = [np.eye(3)]
    for _ in range(n - 1):
        T.append(T[-1] @ step)
    pairs = [(k, k + 1) for k in range(n - 1)] + [(0, n - 1), (3, n - 5)]
    F = [(i, j, np.linalg.inv(T[i]) @ T[j] @ graph.exp_se2(noise * s * r.normal(size=3)), L) for i, j in pairs]
    if wrong:
        F.append((4, n // 2, np.linalg.inv(T[4]) @ T[n // 2] @ graph.exp_se2(np.array([wrong, 0, 0])), L))
    return graph.PoseGraph(graph.SE2, n, F, fixed=[0]), graph.odometry_chain(graph.SE2, n, F)


S = np.array([0.05, 0.05, 0.01])
FULL = np.diag(S) @ np.array([[1, 0.3, 0.1], [0.3, 1, 0.2], [0.1, 0.2, 1]]) @ np.diag(S)        # a covariance with these deviations


def test_a_covariance_in_the_place_of_the_whitener_is_noticed():
    for bad in (np.diag(S**2), FULL):
        g, x0 = loop_graph(bad)
        with pytest.warns(RuntimeWarning, match="if L is a covariance"):
            assert opt.solve(g, x0)[1]["converged"]
    g, x0 = loop_graph(np.linalg.inv(FULL))
    with pytest.warns(RuntimeWarning, match="if L is an information"):
        opt.solve(g, x0)


@pytest.mark.parametrize("seed", range(5))
def test_right_noise_passes_without_a_word(seed):
    """filterwarnings = error, so a word would fail this. Whiteners of three kinds, noise stated 5 times too large or small, no
    noise at all, and wrong closures of 1 to 100 m, which look like a diagonal information after a plain solve."""
    w, V = np.linalg.eigh(FULL)
    root = V @ np.diag(w**-0.5) @ V.T                                                          # symmetric, as an information is
    for L in (np.diag(1 / S), np.linalg.inv(np.linalg.cholesky(FULL)), root, Noise.cov(FULL), Noise.sigmas(S)):
        for noise in (0.0, 0.2, 1.0, 5.0):
            g, x0 = loop_graph(L, seed, noise=noise)
            X = opt.solve(g, x0)[0]
            g.covariance(X, [5])
    for wrong in np.geomspace(1, 100, 8):
        opt.solve(*loop_graph(np.diag(1 / S), seed, wrong=wrong))
    for scale in (1e-6, 1e6):                                                                  # equal weights for who only wants poses
        opt.solve(*loop_graph(scale * np.eye(3), seed))


def test_covariance_by_the_number_of_the_pose():
    """A straight chain from a held pose with 0.1 m per step and no rotation error to speak of: the variances add. A pose that is held
    has none, wherever it stands in the list."""
    n = Noise.sigmas([0.1, 0.1, 1e-6])
    g = graph.PoseGraph(graph.SE2, 5, [(k, k + 1, np.eye(3), n) for k in range(4)], fixed=[1])
    C = g.covariance(np.tile(np.eye(3), (5, 1, 1)), [4, 1, 0, -2])
    assert np.allclose(C[:, 0, 0], [0.03, 0, 0.01, 0.02]) and not C[1].any()
    with pytest.raises(IndexError):
        g.covariance(np.tile(np.eye(3), (5, 1, 1)), [5])


def test_covariance_speaks_when_the_residuals_contradict_the_noise():
    """An information as L, diagonal, which the solve cannot tell from a wrong loop; the covariance is too small either way. With the wrong
    loop switched off by its weight the answer is that of the graph without it."""
    g, x0 = loop_graph(np.diag(1 / S**2))
    X = opt.solve(g, x0)[0]
    with pytest.warns(RuntimeWarning, match="too small"):
        g.covariance(X, [5])
    g, x0 = loop_graph(np.diag(S**2))
    with pytest.warns(RuntimeWarning, match="if L is a covariance"):
        X = opt.solve(g, x0)[0]
    with pytest.warns(RuntimeWarning, match="too large"):
        g.covariance(X, [5])
    (bad, _), (good, x0) = loop_graph(np.diag(1 / S), wrong=20.0), loop_graph(np.diag(1 / S))
    X = opt.solve(good, x0)[0]
    with pytest.warns(RuntimeWarning, match="too small"):
        bad.covariance(X, [5])
    w = np.r_[np.ones(len(good.factors)), 0.0]
    assert np.allclose(bad.covariance(X, [5], robust.fixed(w)), good.covariance(X, [5]), rtol=1e-12)


@pytest.mark.parametrize("rot_info", ["log", "quaternion"])
@pytest.mark.parametrize("G, d", [(graph.SE2, 3), (lie.SE3, 6)], ids=["plane", "space"])
def test_a_written_g2o_file_reads_back(tmp_path, G, d, rot_info):
    rng = np.random.default_rng(7)
    X = np.array([G.exp(rng.normal(size=d)) for _ in range(6)])
    A = rng.normal(size=(8, d, d))
    info = A @ np.swapaxes(A, 1, 2) + np.eye(d)
    F = [(i, j, G.inv(X[i]) @ X[j], np.linalg.cholesky(M).T) for (i, j), M in zip([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)], info)]
    graph.write_g2o(tmp_path / "a.g2o", F, X, ids=[10, 11, 12, 13, 14, 25], rot_info=rot_info)
    g = graph.read_g2o(tmp_path / "a.g2o", rot_info=rot_info)
    assert g["ids"] == [10, 11, 12, 13, 14, 25] and [f[:2] for f in g["factors"]] == [f[:2] for f in F]
    assert abs(g["X0"] - X).max() < 1e-14 and max(abs(a[2] - b[2]).max() for a, b in zip(F, g["factors"])) < 1e-13
    assert abs(g["info"] - info).max() < 1e-12 * info.max()


def test_what_g2o_itself_reads_from_a_quaternion_file(tmp_path):
    """g2o's residual for a small turn is (t, theta / 2), so its information on the turn must be four times that of Log."""
    noise = Noise.sigmas([0.1, 0.1, 0.1, 0.01, 0.01, 0.01])
    graph.write_g2o(tmp_path / "a.g2o", [(0, 1, np.eye(4), noise)], rot_info="quaternion")
    words = (tmp_path / "a.g2o").read_text().split()
    assert words[:3] == ["EDGE_SE3:QUAT", "0", "1"] and np.allclose(np.array(words[3:10], float), [0, 0, 0, 0, 0, 0, 1])
    I = np.zeros((6, 6)); I[np.triu_indices(6)] = np.array(words[10:], float)
    assert np.allclose(np.diag(I), [100, 100, 100, 4e4, 4e4, 4e4])
    with pytest.raises(ValueError, match="without factors"):
        graph.write_g2o(tmp_path / "b.g2o", [])
    with pytest.raises(ValueError, match="in the plane"):
        graph.write_g2o(tmp_path / "b.g2o", [(0, 1, np.eye(3), np.eye(3)), (1, 2, np.eye(4), np.eye(6))])
