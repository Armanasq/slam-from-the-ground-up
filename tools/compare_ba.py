"""Design row 2.4: slamfoundry.solve on a BAL problem against GTSAM 4.2's LM, and the time of a Schur step against v1's.

    python tools/compare_ba.py problem-21-11315 problem-16-22106      # development
    python tools/compare_ba.py problem-49-7776                        # held out: the acceptance run
    python tools/compare_ba.py time                                   # v1 against the core at 80 cameras

Criteria (C.6, written before the first run): final cost within 1e-6 (relative) of GTSAM's LM on
GeneralSFMFactorCal3Bundler from the same start, tolerance 1e-12; time per LM iteration at 80 cameras, 1000 points at
most a third of ba.solve's. As in chapter 12, observations behind their camera at the start are dropped first, because
GTSAM gives them zero error, and no point may be behind a camera at either answer. GTSAM runs with diagonal damping, as
there: its default damping throws points behind the cameras on Ladybug problems. Both graphs come from the same doubles."""
import os, sys, time
os.environ["SLAMFOUNDRY_NATIVE"] = "0"                    # the row was registered against ba.solve's NumPy code
import gtsam
import numpy as np
from slamfoundry import ba, solve

FLIP = np.diag([1.0, -1, -1, 1])                       # BAL looks along -z with y up, GTSAM along +z with y down
MAX_ITER = 2000


def depth(p, s):
    return np.einsum("nij,nj->ni", s.T[p.ci, :3, :3], s.X[p.pj])[:, 2] + s.T[p.ci, 2, 3]


def visible(p, s):
    """Without observations behind their camera, then without points left with fewer than two."""
    keep = depth(p, s) < 0
    keep &= np.bincount(p.pj[keep], minlength=len(s.X))[p.pj] >= 2
    u, pj = np.unique(p.pj[keep], return_inverse=True)
    return ba.BA(p.ci[keep], pj, p.z[keep]), ba.State(s.T, s.X[u], s.c), int((~keep).sum())


def gtsam_solve(p, s):
    g, v, key = gtsam.NonlinearFactorGraph(), gtsam.Values(), lambda j: gtsam.symbol("p", int(j))
    for i, (T, c) in enumerate(zip(s.T, s.c)):
        v.insert(i, gtsam.PinholeCameraCal3Bundler(gtsam.Pose3(np.linalg.inv(FLIP @ T)), gtsam.Cal3Bundler(*c, 0, 0)))
    for j, X in enumerate(s.X):
        v.insert(key(j), X)
    unit = gtsam.noiseModel.Unit.Create(2)
    for i, j, z in zip(p.ci, p.pj, p.z):
        g.add(gtsam.GeneralSFMFactorCal3Bundler(np.array([z[0], -z[1]]), unit, int(i), key(j)))
    prm = gtsam.LevenbergMarquardtParams()
    prm.setDiagonalDamping(True); prm.setlambdaInitial(1e-3); prm.setUseFixedLambdaFactor(False)
    prm.setRelativeErrorTol(1e-12); prm.setAbsoluteErrorTol(0); prm.setMaxIterations(MAX_ITER)
    t = time.perf_counter()
    o = gtsam.LevenbergMarquardtOptimizer(g, v, prm)
    r = o.optimize()
    t = time.perf_counter() - t
    cams = [r.atPinholeCameraCal3Bundler(i) for i in range(len(s.T))]
    T = FLIP @ np.array([np.linalg.inv(c.pose().matrix()) for c in cams])
    c = np.array([[k.fx(), k.k1(), k.k2()] for k in (c.calibration() for c in cams)])
    return ba.State(T, np.array([r.atPoint3(key(j)) for j in range(len(s.X))]), c), g.error(v), g.error(r), o.iterations(), t


def bal(name):
    p, s, dropped = visible(*ba.read_bal(f"{os.environ['SLAM_EXTRA']}/bal/{name}-pre.txt.bz2"))
    prob, v = ba.to_core(p, s, fixed=ba.gauge_fix(p, s))
    t = time.perf_counter()
    x, rep = solve.solve(prob, v, max_iter=MAX_ITER, f_tol=1e-12, rank=False)
    t = time.perf_counter() - t
    held, free = solve.nullity(prob, x), solve.nullity(ba.to_core(p, s)[0], x)
    sc = ba.State(x["T"], x["X"], x["c"])
    print(f"{name}: {len(s.T)} cameras, {len(s.X)} points, {len(p.ci)} observations ({dropped} dropped)\n"
          f"  core  F = {rep.cost[-1]:.10g} from {rep.cost[0]:.10g}, stop {rep.stop}, converged {rep.converged}, "
          f"{rep.accepted}+{rep.rejected} steps, {t:.1f} s ({t / (rep.accepted + rep.rejected):.3f} s per step); nullity "
          f"{held} held, {free} free; {(depth(p, sc) >= 0).sum()} behind; {len(rep.failures)} failures", flush=True)
    sg, F0, Fg, it, t = gtsam_solve(p, s)
    assert abs(F0 / rep.cost[0] - 1) < 1e-9, "the two problems differ at the start"
    dF = Fg / rep.cost[-1] - 1
    behind = (depth(p, sg) >= 0).sum()
    ok = abs(dF) <= 1e-6 and behind == 0 and (depth(p, sc) >= 0).sum() == 0
    print(f"  GTSAM F = {Fg:.10g}, {it} iterations, {t:.1f} s, {behind} behind; F at its answer by slamfoundry "
          f"{prob.cost(dict(zip('TXc', sg))):.10g}\n  (F_gtsam - F)/F = {dF:.1e}: {'PASS' if ok else 'FAIL'}", flush=True)


def timing(repeats=5):
    """Seconds per LM iteration (one linearisation, one factorisation, one trial cost), best of `repeats`, interleaved."""
    sc = ba.synthetic_scene(n_cams=80, n_pts=1000, stereo=True)
    p, s = sc["prob"], sc["init"]
    fixed, best = ba.gauge_fix(p, s, scale=False), dict(v1=np.inf, core=np.inf, first=np.inf)
    for _ in range(repeats):
        t = time.perf_counter(); _, h = ba.solve(p, s, fixed=fixed, max_iter=3); t = time.perf_counter() - t
        best["v1"] = min(best["v1"], t / h["factorisations"])
        prob, v = ba.to_core(p, s, fixed=fixed)
        t = time.perf_counter(); prob.structure(v); best["first"] = min(best["first"], time.perf_counter() - t)
        t = time.perf_counter(); _, r = solve.solve(prob, v, max_iter=3, rank=False); t = time.perf_counter() - t
        best["core"] = min(best["core"], t / (r.accepted + r.rejected))
    k = best["v1"] / best["core"]
    print(f"80 cameras, 1000 points, 80000 observations, load {os.getloadavg()[0]:.0f}: v1 {best['v1']:.3f} s per iteration, core "
          f"{best['core']:.3f} s (structure, once: {best['first']:.3f} s; the closing convergence test included); same cost to "
          f"{abs(r.cost[-1] / h['cost'][-1] - 1):.0e}; {k:.1f} x faster: {'PASS' if k >= 3 else 'FAIL'}")


for a in sys.argv[1:]:
    timing() if a == "time" else bal(a)
