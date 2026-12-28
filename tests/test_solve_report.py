"""One report for the optimisers: the same case planted in each of them gives the same word. Known answers by construction: a
variable that no measurement touches, or a graph with nothing held, has a normal matrix without an inverse; a solve allowed one
iteration from 0.3 rad away has not arrived; a measurement that is NaN leaves no cost. The healthy twin of every problem is the
control: its word is none of the three."""
import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from slamfoundry import _native, ba, calib, certify as cf, fusion, graph, opt, robust, solve, vio
from slamfoundry.core import lie

BAD = ("singular", "max_iter", "not finite")
N = 6


def chain(case):
    """(PoseGraph, start, loop mask) of six poses and one loop closure. case: "healthy", "unseen" (a seventh pose that nothing
    touches), "gauge" (no pose held) or "nan"."""
    rng = np.random.default_rng(0)
    X = [np.eye(4)]
    for _ in range(N - 1):
        X.append(X[-1] @ lie.SE3.exp(np.r_[1, 0, 0, 0, 0, 0.3]))
    X = np.array(X)
    fac = [(i, j, np.linalg.inv(X[i]) @ X[j] @ lie.SE3.exp(rng.normal(0, 0.02, 6)), np.eye(6) * 20)
           for i, j in [(k, k + 1) for k in range(N - 1)] + [(0, N - 1)]]
    if case == "nan":
        fac[2][2][0, 3] = np.nan
    X0 = X @ lie.SE3.exp(rng.normal(0, 0.3, (N, 6)))
    X0[0] = X[0]
    n = N + (case == "unseen")
    X0 = np.concatenate([X0, np.eye(4)[None]])[:n]
    return graph.PoseGraph(lie.SE3, n, fac, fixed=[] if case == "gauge" else [0]), X0, np.arange(N) == N - 1


def core(case, **kw):
    g, X0, _ = chain(case)
    return solve.solve(solve.from_pose_graph(g), {"x": X0}, **kw)[1]


def dense(method, case, **kw):
    g, X0, _ = chain(case)
    return opt.solve(g, X0, method=method, **kw)[1]


def bundle(method, case, **kw):
    sc = ba.synthetic_scene(5, 60, seed=1)
    p, s = sc["prob"], sc["init"]
    held = () if case == "gauge" else ba.gauge_fix(p, s)
    if case == "unseen":
        s = s._replace(X=np.r_[s.X, [[0.0, 0, 0]]])
    if case == "nan":
        z = p.z.copy()
        z[3, 0] = np.nan
        p = ba.BA(p.ci, p.pj, z, p.s, p.K, p.b)
    return ba.solve(p, s, fixed=held, method=method, **kw)[1]


def gnc(case, **kw):
    g, X0, loop = chain(case)
    return robust.gnc(g, X0, loop, 16.81, **kw)[2]


def sync(case):
    """The SE-Sync data of the same graph; "parts" drops the measurements that join poses 0..2 to 3..5."""
    g, X0, _ = chain("nan" if case == "nan" else "healthy")
    fac = [f for f in g.factors if case != "parts" or not f[0] < 3 <= f[1]]
    e = cf.sync_edges(fac, np.array([L.T @ L for *_, L in fac]), 3)
    return e, cf.data_matrix(e), X0


def newton(case, **kw):
    e, M, X0 = sync(case)
    return cf.newton(e, M, (X0[:, :3, 3].copy(), cf.complete_so(X0[:, :3, :3])), **kw)[1]


def gtsam_graph(case, **kw):
    gtsam = pytest.importorskip("gtsam")
    step = lie.SE3.exp(np.r_[1, 0, 0, 0, 0, 0.3])
    odo = [gtsam.Pose3(step) for _ in range(4)]
    fixes = {0: np.zeros(3), 2: np.array([1.0, 1, 0]), 4: np.array([0.0, 3, 1])}
    if case == "gauge":
        fixes = {0: np.zeros(3)}                       # a position says nothing about the heading
    if case == "nan":
        bad = step.copy()
        bad[0, 3] = np.nan
        odo[1] = gtsam.Pose3(bad)
    g, v = fusion.build_graph(odo, fixes, [0.01] * 6, 1.0, T0=None)
    return fusion.solve(g, v, report=True, **kw)[1]


def rotations(case, **kw):
    turn = {"healthy": lambda t: np.array([np.sin(t), np.cos(1.3 * t), np.sin(0.7 * t + 1)]), "one axis": lambda t: np.array([0, 0, 1.0]),
            "still": lambda t: np.zeros(3)}[case if case != "nan" else "healthy"]
    imu, t_cam, R_WC = calib.simulate_rotation(turn, 8.0, np.eye(3), td=0.005, cam_sd=1e-3 if case in ("healthy", "nan") else 0.0)
    if case == "nan":
        imu[1][300, 0] = np.nan
    return calib.calibrate_rotation(t_cam, R_WC, imu, np.eye(3), **kw)["report"]


def window(case, iters=4):
    sim = vio.simulate(2.0, seed=0, n_landmarks=200)
    w = vio.Window(sim.cam, vio.Noise(), n_win=6, iters=iters)
    for n, (k, ids, z) in enumerate(sim.frames[:6]):
        pim = vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[n - 1][0]], sim.t[k], np.zeros(3), np.zeros(3), vio.Noise()) if n else None
        w.add(sim.t[k], ids, z, pim, vio.sim_state(sim, k))
        if n == 0:
            w.set_prior([1e-3] * 15)
    w.X[-1] = w.X[-1]._replace(p=w.X[-1].p + 0.3)
    if case == "gauge":
        w.prior = None
    if case == "nan":
        keys, z = w.obs[2]
        z = z.copy()
        z[0, 0] = np.nan
        w.obs[2] = (keys, z)
    w.optimize()
    return w.report


def start(case):
    """vio.align on keyframes a second apart; "straight": no turn and no acceleration, so the scale is open."""
    from slamfoundry.sensors.imu import GRAVITY
    from slamfoundry.sensors.preint import Preint
    rng, g = np.random.default_rng(0), np.array([0.0, 0, -GRAVITY])
    R = [np.eye(3) if case == "straight" else lie.exp_so3(rng.normal(0, 0.5, 3)) for _ in range(6)]
    p = np.array([[k, 0.0, 0] for k in range(6)]) + (0 if case == "straight" else rng.normal(0, 0.5, (6, 3)))
    v = np.tile([1.0, 0, 0], (6, 1)) + (0 if case == "straight" else rng.normal(0, 0.5, (6, 3)))
    if case == "nan":
        p[2, 0] = np.nan
    pims = [Preint(R[i].T @ R[i + 1], R[i].T @ (v[i + 1] - v[i] - g), R[i].T @ (p[i + 1] - p[i] - v[i] - 0.5 * g), 1.0, *[None] * 8)
            for i in range(5)]
    return vio.align(np.array(R), p, pims, np.zeros(3))["report"]


SOLVERS = {"solve": core, "opt lm": lambda c, **kw: dense("lm", c, **kw), "opt gn": lambda c, **kw: dense("gn", c, **kw),
           "ba lm": lambda c, **kw: bundle("lm", c, **kw), "ba gn": lambda c, **kw: bundle("gn", c, **kw), "gnc": gnc,
           "fusion": gtsam_graph}


@pytest.mark.parametrize("name", SOLVERS)
def test_every_solver_says_the_same_word(name):
    f = SOLVERS[name]
    assert f("healthy").status not in BAD
    assert f("gauge").status == "singular"
    if name != "fusion":                       # GTSAM takes no value that no factor touches
        assert f("unseen").status == "singular"
    assert f("healthy", max_iter=1).status == "max_iter"
    assert f("nan").status == "not finite"


def test_newton():
    assert newton("healthy").status == "gradient"
    assert newton("parts").status == "singular"
    assert newton("healthy", max_iter=1).status == "max_iter"
    assert newton("nan").status == "not finite"            # did not return before


def test_staircase():
    e, M, _ = sync("healthy")
    Y = cf.from_rotations(M, cf.chordal_rotations(e), N)
    assert cf.staircase(e, M, Y, 1e-5)[1]["report"].status == "certificate"
    bad = cf.from_rotations(M, np.array([lie.exp_so3(v) for v in np.random.default_rng(1).normal(0, 2, (N, 3))]), N)
    assert cf.staircase(e, M, bad, 1e-5, r_max=3)[1]["report"].status == "max_iter"
    with pytest.raises(ValueError, match="not finite"):
        cf.staircase(e, M, Y * np.nan, 1e-5)
    e2, M2, _ = sync("parts")
    with pytest.raises(RuntimeError, match="singular"):    # it raised already, with that word
        cf.staircase(e2, M2, cf.from_rotations(M2, cf.chordal_rotations(e2), N), 1e-5)


def test_calibration():
    assert rotations("healthy").status == "step"
    assert rotations("one axis").status == "singular" and rotations("still").status == "singular"
    assert rotations("healthy", iters=1).status == "max_iter"
    with pytest.raises(ValueError, match="not finite"):
        rotations("nan")


def test_window():
    assert window("healthy").status not in ("singular", "not finite")
    assert window("healthy", iters=1).status == "max_iter"
    assert window("gauge").status == "singular"
    with pytest.raises(ValueError, match="not finite"):
        window("nan")


def test_window_without_the_kernel_says_not_finite():
    with _native.off(), pytest.raises(ValueError, match="not finite"):
        window("nan")


def test_start():
    assert start("healthy").status == "max_iter" and start("straight").status == "singular"
    with pytest.raises(ValueError, match="not finite"):
        start("nan")


def test_the_report_reads_as_the_history_did():
    """The keys of the dicts that opt.solve returned, and dict() and ** of one; a pickled report keeps its word."""
    h = dense("lm", "gauge")
    old = ("cost", "mu", "accepted", "factorisations", "converged", "finite", "singular", "dof", "x")
    assert set(old) <= set(h) and set(old) <= set(dict(h)) == set({**h})
    assert h["accepted"] == len(h["cost"]) - 1 and h.get("x") is None and "nothing" not in h
    with pytest.raises(KeyError):
        h["status"]
    assert pickle.loads(pickle.dumps(h)).status == "singular"


def eigen(rep):
    """LAPACK on the report's normal matrix with unit columns: how many eigenvalues are unseen, the smallest seen one, its vectors and
    the angle to which LAPACK itself can give them (rounding over the gap to the next eigenvalue)."""
    H = rep._normal()
    H = H.toarray() if sp.issparse(H) else np.asarray(H)
    q = 1.0 / np.sqrt(np.where(np.diag(H) > 0, np.diag(H), 1.0))
    lam, V = np.linalg.eigh(q[:, None] * H * q)
    seen = lam > 1e-13
    lam, V = lam[seen], V[:, seen]
    same = lam <= 1.001 * lam[0]
    return int((~seen).sum()), lam[0], V[:, same], 30 * np.finfo(float).eps / (lam[~same][0] - lam[0])


@pytest.mark.parametrize("name", ["solve", "opt lm", "ba lm", "fusion", "window", "window at rest"])
def test_weakest_is_the_dense_eigenvector(name):
    """vio.Window "at rest": many steps after it has converged, so the last one is heavily damped; the factor of that step is of another
    matrix."""
    f = dict(SOLVERS, window=window, **{"window at rest": lambda case: window(case, iters=12)})[name]
    for case in ("healthy", "gauge"):
        rep = f(case)
        unseen, lam, V, rounding = eigen(rep)
        got = rep.weakest
        assert got.unseen == unseen and (unseen > 0) == (case == "gauge")
        assert got.sigma**-2 == pytest.approx(lam, rel=1e-5)
        assert np.linalg.norm(got.direction - V @ (V.T @ got.direction)) < max(1e-6, rounding)
        if case == "healthy":                  # fixes of 1 m on a path of 3 m do leave a rotation open by more than 1 rad
            assert got.weak == (name == "fusion")
        assert sum(share for _, share in got.carriers) <= 1 + 1e-12 and (len(got.carriers) == 5 or sum(s for _, s in got.carriers) >= 0.9)


@pytest.mark.parametrize("w", [4.0, 1e9])
def test_weakest_by_hand(w):
    """x1 is measured with sigma 1 and x2 - x1 with sigma 1 / sqrt(w). With unit columns H = [[1, -r], [-r, 1]], r = sqrt(w / (1 + w)):
    the weakest direction is (1, 1) / sqrt(2) with sigma 1 / sqrt(1 - r). Weak is more than 8 digits lost: not at w = 4, yes at 1e9."""
    A = np.array([[1.0, 0], [-np.sqrt(w), np.sqrt(w)]])
    got = opt.solve(opt.VectorProblem(lambda x: A @ x - [1.0, 0], lambda x: A), np.zeros(2))[1].weakest
    r = np.sqrt(w / (1 + w))
    lam = 1 / ((1 + w) * (1 + r))                                   # 1 - r without the cancellation
    assert got.sigma == pytest.approx(1 / np.sqrt(lam), rel=1e-5) and got.digits == pytest.approx(-np.log10(lam), abs=1e-4)
    np.testing.assert_allclose(got.direction * np.sign(got.direction[0]), np.sqrt(0.5), atol=1e-9)
    assert got.weak == (w > 4) and got.unseen == 0 and sorted(k for k, _ in got.carriers) == [0, 1]


@pytest.mark.parametrize("name, solve_it", [("x", lambda g, X: solve.solve(solve.from_pose_graph(g), {"x": X})[1]),
                                            ("pose", lambda g, X: opt.solve(g, X)[1])])
def test_weakest_names_a_pair_that_hangs_loose(name, solve_it):
    """Two more poses, tied well to each other and by 100 m and 100 rad to the graph: they move together by more than the graph is
    large. A single pose on one loose factor is not such a direction: with unit columns it is as well seen as any."""
    g, X0, _ = chain("healthy")
    loose, stiff, one = np.eye(6) * 0.01, np.eye(6) * 20, np.eye(4)
    start = np.concatenate([X0, X0[-1:], X0[-1:]])
    pair = graph.PoseGraph(lie.SE3, N + 2, [*g.factors, (N - 1, N, one, loose), (N, N + 1, one, stiff)], fixed=[0])
    got = solve_it(pair, start).weakest
    assert got.weak and got.digits < 8 and {k for k, _ in got.carriers[:2]} == {(name, N), (name, N + 1)}
    assert sum(share for _, share in got.carriers[:2]) > 0.99 and np.abs(got.move).max() > 10
    single = graph.PoseGraph(lie.SE3, N + 1, [*g.factors, (N - 1, N, one, loose)], fixed=[0])
    assert not solve_it(single, start[:-1]).weakest.weak


def test_weakest_sizes_in_a_bundle_adjustment():
    """One length for camera translations and points, the scene's; 1 rad; none for intrinsics, whose unit is not known."""
    sc = ba.synthetic_scene(4, 30, seed=1)
    prob, values = ba.to_core(sc["prob"], sc["init"], fixed=ba.gauge_fix(sc["prob"], sc["init"]))
    values["T"] = values["T"].copy()
    values["T"][:, :3, 3] = [0.0, 0, 5]                                 # world-to-camera translations that do not differ at all
    names, block, size = solve.solve(prob, values, max_iter=0)[1]._layout()
    scene = np.linalg.norm(values["X"] - values["X"].mean(0), axis=1).max()
    kind = np.array([names[b][0] for b in block])
    assert np.isclose(size[kind == "X"], scene, rtol=0.2).all() and set(size[kind == "T"]) == {size[kind == "X"][0], 1.0}


def test_weakest_after_pickling():
    read, unread = dense("lm", "healthy"), dense("lm", "healthy")
    sigma = read.weakest.sigma
    assert pickle.loads(pickle.dumps(read)).weakest.sigma == sigma
    assert pickle.loads(pickle.dumps(unread)).weakest is None
    assert dense("lm", "nan").weakest is None
