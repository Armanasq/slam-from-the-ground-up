"""Design row 2.2: slamkit.solve on a g2o pose graph against GTSAM 4.2's LM, same file, start, noise and held pose.

    python tools/phase2_pose_graph.py parking-garage        # development graph
    python tools/phase2_pose_graph.py sphere2500            # held out: the acceptance run

Criteria (C.6 and docs/plan/2026-12-22-phase2-log.md, written before the first run): relative cost difference <= 1e-6 and largest
pose difference <= 1e-6 (m and rad, both anchored at pose 0), against (a) GTSAM's stock BetweenFactorPose3, whose
Jacobian leaves out Jr^-1, and (b) the same GTSAM LM on CustomFactors built from GTSAM's Logmap and LogmapDerivative,
the exact Jacobian; SE-Sync's certificate holds for the point reached from the core's answer on SE-Sync's own cost;
and the core takes at most 30 times GTSAM's wall time (a)."""
import os, sys, time
import gtsam
import numpy as np
from scipy.sparse.linalg import eigsh
from slamkit import certify as cf, factors as fa, graph, lie, opt, solve
from slamkit.core import lie as cl

P = lie.GTSAM_PERM


def custom_between(i, j, Z, noise):
    """The between factor with its exact Jacobian, from GTSAM's functions only: r = Logmap(Z^-1 Ti^-1 Tj)."""
    Zi = Z.inverse()

    def error(this, v, H):
        Ti, Tj = v.atPose3(i), v.atPose3(j)
        E = Zi.compose(Ti.between(Tj))
        if H is not None:
            Jr = gtsam.Pose3.LogmapDerivative(E)
            H[0], H[1] = np.asfortranarray(-Jr @ Tj.between(Ti).AdjointMap()), np.asfortranarray(Jr)
        return gtsam.Pose3.Logmap(E)
    return gtsam.CustomFactor(noise, [i, j], error)


def gtsam_lm(g, X0, exact, rel_tol=1e-12):
    gr, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for (i, j, Z, _), I in zip(g["factors"], g["info"]):
        nm, Z = gtsam.noiseModel.Gaussian.Information(P @ I @ P.T), gtsam.Pose3(Z)
        gr.add(custom_between(i, j, Z, nm) if exact else gtsam.BetweenFactorPose3(i, j, Z, nm))
    gr.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(X0[0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-3)))
    for k, T in enumerate(X0):
        v.insert(k, gtsam.Pose3(T))
    prm = gtsam.LevenbergMarquardtParams()
    prm.setRelativeErrorTol(rel_tol); prm.setAbsoluteErrorTol(0); prm.setMaxIterations(500)
    t = time.perf_counter()
    o = gtsam.LevenbergMarquardtOptimizer(gr, v, prm)
    r = o.optimize()
    return np.array([r.atPose3(k).matrix() for k in range(len(X0))]), gr.error(r), gr.error(v), o.iterations(), time.perf_counter() - t


def compare(prob, X, Xg):
    """(relative cost difference in slamkit's cost, largest translation and rotation difference after anchoring pose 0)."""
    F, Fg = prob.cost({"x": X}), prob.cost({"x": Xg})
    d = cl.log_se3(cl.inv_se3(cl.inv_se3(X[0]) @ X) @ cl.inv_se3(Xg[0]) @ Xg)
    return (Fg - F) / F, np.abs(d[:, :3]).max(), np.abs(d[:, 3:]).max()


def certificate(g, X):
    """Refine X on SE-Sync's chordal cost, then test the reduced certificate matrix (chapter 33's procedure)."""
    n = g["n"]
    e = cf.sync_edges(g["factors"], g["info"], 3)
    M = cf.data_matrix(e)
    lmax = float(eigsh(M, k=1, which="LA", return_eigenvectors=False)[0])
    Xs, _ = opt.solve(graph.SyncProblem(g["factors"], e["kappa"], e["tau"], 3), X, g_tol=0, max_iter=100)
    Y = cf.from_rotations(M, Xs[:, :3, :3], n)
    x, _ = cf.newton(e, M, (Y[:, :n].T.copy(), Xs[:, :3, :3].copy()), g_abs=1e-10 * lmax)
    c = cf.certify(M, cf.optimal_translations(M, cf.LiftedSync(e, 3).to_Y(x), n), n, 3, 1e-9 * lmax)
    moved = np.linalg.norm(cl.inv_se3(X[0])[:3, :3] @ (Xs - X)[:, :3, 3].T, axis=0).max()
    return c, 1e-9 * lmax, moved


name = sys.argv[1]
g = graph.read_g2o(f"{os.environ['SLAM_EXTRA']}/g2o/{name}.g2o")
X0 = g["X0"]
prob = solve.from_pose_graph(graph.PoseGraph(g["G"], g["n"], g["factors"], fixed=[0]))
t = time.perf_counter()
V, rep = solve.solve(prob, {"x": X0}, rank=False)
tc = time.perf_counter() - t
rep.nullity, rep.nullity_from, rep.nullity_sure = solve.nullity(prob, V)
free = solve.nullity(solve.from_pose_graph(graph.PoseGraph(g["G"], g["n"], g["factors"])), V)
print(f"{name}: {g['n']} poses, {len(g['factors'])} factors; core F = {rep.cost[-1]:.12g}, stop {rep.stop}, "
      f"{rep.accepted}+{rep.rejected} steps, {tc:.2f} s; nullity {rep.nullity} held, {free} free; {rep.failures}")
verdict = {}
for tag, exact in (("(a) stock", False), ("(b) exact", True)):
    Xg, Fg, F0, it, tg = gtsam_lm(g, X0, exact)
    assert abs(F0 / rep.cost[0] - 1) < 1e-9, "the two problems differ at the start"
    dF, dt, dr = compare(prob, V["x"], Xg)
    verdict[tag] = abs(dF) <= 1e-6 and max(dt, dr) <= 1e-6
    print(f"  {tag}: GTSAM F = {Fg:.12g} after {it} iterations, {tg:.2f} s; (F_gtsam - F)/F = {dF:.1e}, "
          f"poses {dt:.1e} m, {dr:.1e} rad: {'PASS' if verdict[tag] else 'FAIL'}")
    if not exact:
        print(f"  wall time core / GTSAM = {tc / tg:.1f} (kill above 30)")
X1, h = opt.solve(graph.PoseGraph(g["G"], g["n"], g["factors"], fixed=[0]), X0)
dF, dt, dr = compare(prob, V["x"], X1)
print(f"  slamkit 1 (opt.solve): (F_1 - F)/F = {dF:.1e}, poses {dt:.1e} m, {dr:.1e} rad, {h['accepted']} steps")
c, eta, moved = certificate(g, V["x"])
print(f"  certificate: lambda_min {c['lam'][0]:.1e} >= -{eta:.1e}: {'PASS' if c['ok'] else 'FAIL'}; SE-Sync F = {c['F']:.6g}; "
      f"its optimum lies {moved:.2g} m from the core's answer (another cost)")
