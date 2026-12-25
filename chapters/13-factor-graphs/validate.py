"""Chapter 13 lab: pose graphs on KITTI 00 and on four g2o benchmarks; elimination order and fill-in; marginalisation;
the gauge as the null space of the Jacobian; iSAM2 against batch; fixed-lag smoothing and what it loses.

Criteria, written before the first run (2026-12-17). A design probe before this script existed timed the solvers and
counted the fill of four orders on the benchmarks (scratch ch13-probe/p1 to p4); no check below has a threshold taken
from those numbers, and the fill and timing results are reported as measurements, not as checks.

Answerability, before building (A0).
- Fill and the agreement of two factorisations are integers and exact linear algebra: they can be compared exactly or
  to the rounding of the solve, kappa(H) eps, where kappa(H) is measured on the same matrix.
- SE-Sync prints its certified optima to four significant digits [@rosen2019sesync, pdf p. 24, Table 1]: sphere
  1.687e3, garage 1.263e0. A solution can be tested against them to half a unit in the last digit, 3e-4 and 4e-4
  relative. A local minimum that differs from the global one by more than that is detected; one closer is not.
- GTSAM is a second implementation of the same cost. Its BetweenFactor linearises without the Jacobian of Log unless
  built with GTSAM_SLOW_BUT_CORRECT_BETWEENFACTOR (gtsam/slam/BetweenFactor.h at tag 4.2, read for this chapter;
  chapter 05 measured the effect). So GTSAM's Gauss-Newton converges to the point where its approximate gradient is
  zero, and the independent answer for slamfoundry with exact=False is GTSAM's Gauss-Newton fixed point, to the solvers'
  convergence (1e-6 in position units, 1e-8 rad), not slamfoundry's exact optimum.
- Timing is reported, not checked, except for the growth exponents of I2, whose bands come from the complexity argument
  of Kaess et al. 2012 (pdf p. 11): a batch solve on a graph whose fill grows linearly costs O(n) per step, an
  incremental step without a loop closure O(1). Over steps 50 to 4541 a slope of 1 against 0 is 1.7 decades apart in
  time, far above timing noise (tens of percent per step); the bands allow constant overheads.
- KITTI 00: every measurement is generated from the ground truth (opt.kitti_pose_graph), so the ground truth is the
  truth of this synthetic problem, and its 1 to 2 m inconsistency at revisits (chapters 25 and 28) does not limit any
  check here. It would limit a graph built from real loop closures; no check uses one.

Data. KITTI 00 graph A: opt.kitti_pose_graph(T, stride 10, seed 0), as chapter 05 (455 keyframes, 6 loop closures).
KITTI 00 graph B: stride 1, odometry noise 0.02 m and 0.001 rad per frame, loop closures 0.1 m and 0.005 rad between
frames at least 500 apart and within 5 m, at most one per 20 frames, seed 0. g2o: intel, manhattan (M3500),
sphere2500, parking-garage from the SE-Sync repository, sha256 checked against $SLAM_EXTRA/g2o/SOURCE.yaml. Starts:
the file's vertices, or the composed odometry for manhattan, which has none. Gauge: pose 0 held (slamfoundry), or a prior
of sigma 1e-3 on all six (three) axes of pose 0 (GTSAM); both fix only the gauge, so the optimum is the same.

Checks.
  R1 slamfoundry.graph.read_g2o against gtsam.readG2o on every benchmark: the same poses and factors, measurements equal
     within 1e-12, information within 1e-9 relative (GTSAM's R^T R, tangent order swapped for Pose3), vertices within
     1e-12
  B1 slamfoundry LM with the exact Jacobian from the start: the largest gradient entry falls to 1e-6 of its start value or
     below, on every benchmark
  B2 SE-Sync's objective (its eq. 12, with its reader's kappa and tau), minimised locally from slamfoundry's solution,
     equals the published optimum within half a unit of the last printed digit: sphere |F - 1687| <= 0.5, garage
     |F - 1.263| <= 0.0005
  B3 slamfoundry Gauss-Newton with exact=False, started at slamfoundry's solution, reaches GTSAM 4.2's GaussNewtonOptimizer
     answer from the same start: positions within 1e-6, rotations within 1e-8 rad, on every benchmark and on KITTI A
  K1 KITTI A, nothing fixed: the Jacobian has exactly 6 singular values at or below 1e-8 sigma_max, the 7th smallest is
     at least 1e3 times the 6th smallest, and the numerical null space is the span of Ad(T_k^-1) (rigid motion applied
     on the left) to a largest principal angle of 1e-6 rad
  K2 the same on SE(2) with 3: intel, the factors among its first 500 poses
  O1 for every order (natural, min-degree, max-degree, random, GTSAM COLAMD, GTSAM METIS) on intel and on KITTI A: the
     non-zero off-diagonal blocks of SuperLU's factor in that order equal the symbolic count of graph.eliminate, exactly
  O2 every order gives the same Gauss-Newton step: largest difference / largest entry <= 100 kappa(H) eps
  M1 KITTI A at its solution, two marginalisations (keep the last 100 keyframes; keep every 10th): the inverse of the
     Schur complement equals the matching block of the dense inverse of H, largest difference / largest entry
     <= 100 kappa(H) eps
  M2 in both, and on manhattan with its last 500 poses kept: the non-zero 6x6 (3x3) blocks of the Schur complement are
     exactly the pairs that share a factor or are joined by a path through marginalised poses only (networkx
     connected components); a block is non-zero when its largest entry exceeds 1e-12 times the largest entry of H'
  I1 KITTI B, first 2500 frames: iSAM2 with relinearisation threshold 0, relinearise every step and wildfire threshold
     0, after 20 more empty updates, equals GTSAM's batch Gauss-Newton from dead reckoning within 1e-6 m and 1e-8 rad
  I2 KITTI B, iSAM2 with GTSAM's default parameters, one step per frame: the log-log slope of the median step time of
     steps without a loop closure (in 8 log-spaced bins) against the step is at most 0.3; the slope of a batch LM solve
     per step (25 log-spaced steps, warm-started from iSAM2's estimate) is at least 0.7
  I3 the same run: the median number of variables re-eliminated on steps with a loop closure is at least 10 times the
     median on steps without one
  F1 KITTI B, IncrementalFixedLagSmoother with a lag of 100 frames, at the frame before the first loop closure: newest
     pose equal to iSAM2's within 1e-6 m and its covariance within 1e-6 relative (Frobenius)
  F2 the same smoother at the last frame, where every loop closure was out of its reach (all are 500 frames or more
     apart): newest pose equal to dead reckoning within 1e-6 m, covariance equal to first-order propagation along the
     odometry (lie.propagate_cov, chapter 03) plus the propagated prior, within 1e-5 relative (Frobenius); 1e-5 is
     ten times kappa eps for a chain whose variances span about 1e10

Post hoc, added on 2026-12-17 after the first smoke run failed R1 and B3; R1 and B3 stay as written (ledger.md).
  R1b (post hoc) a test found that gtsam.readG2o fills in vertices for a file that has none, composing the odometry
     from the identity (dataset.cpp, lines 536 to 541), so R1's expectation of no values on manhattan was wrong. R1b:
     those values equal graph.odometry_chain within 1e-9 m and 1e-9 rad (3500 compositions of 1e-16 rounding on
     poses up to ~100 m, with margin)
  B3b (post hoc) two tests found the causes of B3: GTSAM's GaussNewtonOptimizer stops after one iteration when the
     error rises, and it does rise from the exact optimum; and GTSAM 4.2's Pose2 residual is (x, y, theta) of
     Z^-1 T_i^-1 T_j, not Log (Pose2.cpp ChartAtOrigin::Local, lines 111 to 121), while Pose3's is Log. B3b: GTSAM run
     one iteration per optimizer call for 30 iterations, against slamfoundry exact=False Gauss-Newton (30 iterations) with
     GTSAM's residual on SE(2) and Log on SE(3); positions within 1e-6, rotations within 1e-8 rad, every benchmark and
     KITTI A, the thresholds of B3
  I2b (post hoc, added after the first full run failed I2 at 0.60) a test found that the batch LM solve, warm-started
     from iSAM2's estimate, makes 0 iterations on the loop-free chain (steps 87 to 1470) and spends its time on
     rejected trial steps, so I2 timed LM's damping loop. I2b: one linearise + eliminate of the graph so far (best of
     three) at the same 25 steps, log-log slope at least 0.7, I2's bound
Replacement registered after the decision of 2026-12-20 (written that day before its first run; I2 retired by
that ruling, R1 and B3 recorded as findings about GTSAM 4.2; all three stay in results.json as measured).
  I2r graph B rebuilt with noise seed 1000 (held-out: never generated before; seeds 0 to 20 were), the same frames, the
     same 25 log-spaced steps and the same bins as I2. iSAM2 with GTSAM's defaults, one step per frame: the slope of
     the median step time of steps without a loop closure is at most 0.3 (I2's first half, unchanged); the slope of one
     linearise + eliminate of the graph so far, best of 5 (the batch solve's work without LM's damping loop, which
     I2b's test found made 0 iterations on the loop-free chain), is at least 0.7. Bounds from the complexity argument
     above (Kaess et al. 2012, pdf p. 11): O(1) against O(n), slopes 0 and 1, 1.7 decades apart over the range; best of
     5 removes the upward outliers that load adds (CONTRIBUTING.md rule 9). The load average at the start and end of the
     measurement and the core count are recorded with the result
Measurement added with them (no check): graph B with 20 more noise seeds, the RMS error of dead reckoning, online
iSAM2 and smoothed iSAM2, because a test showed that seed 0 of the smoke cut is a draw where smoothing does not beat
dead reckoning (ch13-fail/t_online.py: 20 of 20 other seeds do).

Smoke (--smoke): KITTI 00 cut to the first 2500 frames for graphs A and B; the benchmarks and every check unchanged.
Run: python chapters/13-factor-graphs/validate.py [--smoke]
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # the factorisation times are single-thread
import hashlib
import sys
import time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, splu, spsolve
import networkx as nx
import gtsam
import gtsam_unstable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, graph, lie, opt
from slamfoundry.pose import inv_T

R = Results(__file__)
EPS = np.finfo(float).eps
P6 = lie.GTSAM_PERM
G2O = Path(os.environ["SLAM_EXTRA"]) / "g2o"
BENCH = ["intel", "manhattan", "sphere2500", "parking-garage"]
SHA = {"intel": "3e0724c048e0ba524be9dd268a8b78e19a2497043143584cbb61310638b15c4b",
       "manhattan": "6ae8d30971720c1af24a00c4b2dd5c5ddafbbbe488bfc771145c47decbffb248",
       "sphere2500": "104ab57593394f24351d9f692f3b923f8b98fff1eb638c64356cf5049e06cf3c",
       "parking-garage": "3ac0a31bfb601d7455d451e2546655cb5dececf51a7823f57c8a7e0fe1ca6527"}
FSTAR = {"sphere2500": (1687.0, 0.5), "parking-garage": (1.263, 0.0005)}     # SE-Sync Table 1, pdf p. 24
t_start = time.time()


# ================= helpers: GTSAM on the same graph =================
def gpose(G, T):
    return gtsam.Pose2(T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])) if G.dim == 3 else gtsam.Pose3(T)


def gtsam_graph(G, factors, X0):
    gr = gtsam.NonlinearFactorGraph()
    for i, j, Z, L in factors:
        Cv = np.linalg.inv(L.T @ L)
        if G.dim == 3:
            gr.add(gtsam.BetweenFactorPose2(i, j, gpose(G, Z), gtsam.noiseModel.Gaussian.Covariance(Cv)))
        else:
            gr.add(gtsam.BetweenFactorPose3(i, j, gpose(G, Z), gtsam.noiseModel.Gaussian.Covariance(P6 @ Cv @ P6.T)))
    sig = gtsam.noiseModel.Diagonal.Sigmas(np.full(G.dim, 1e-3))
    gr.add(gtsam.PriorFactorPose2(0, gpose(G, X0), sig) if G.dim == 3 else gtsam.PriorFactorPose3(0, gpose(G, X0), sig))
    return gr


def gvalues(G, X):
    v = gtsam.Values()
    for k, T in enumerate(X):
        v.insert(k, gpose(G, T))
    return v


def from_values(G, v, n):
    return np.array([(v.atPose2(k) if G.dim == 3 else v.atPose3(k)).matrix() for k in range(n)])


def gtsam_gn(gr, v):
    prm = gtsam.GaussNewtonParams()
    prm.setRelativeErrorTol(1e-15)
    prm.setAbsoluteErrorTol(1e-15)
    prm.setMaxIterations(100)
    return gtsam.GaussNewtonOptimizer(gr, v, prm).optimize()


def gtsam_gn_steps(gr, v, k=30):
    """B3b (post hoc): GTSAM's Gauss-Newton one iteration per optimizer, so it cannot stop when the error rises."""
    prm = gtsam.GaussNewtonParams()
    prm.setRelativeErrorTol(0)
    prm.setAbsoluteErrorTol(0)
    prm.setMaxIterations(1)
    for _ in range(k):
        v = gtsam.GaussNewtonOptimizer(gr, v, prm).optimize()
    return v


class GtsamPose2Chart(graph.PoseGraph):
    """B3b (post hoc): GTSAM 4.2's Pose2 BetweenFactor residual, (x, y, theta) of Z^-1 T_i^-1 T_j instead of Log
    (Pose2.cpp, ChartAtOrigin::Local); with exact=False the Jacobian is the same (-Ad(T_j^-1 T_i), I)."""

    def residual(self, X):
        E = self.Zinv @ graph.inv_se2(X[self.I]) @ X[self.J]
        return np.einsum("mab,mb->ma", self.L, np.stack([E[:, 0, 2], E[:, 1, 2], np.arctan2(E[:, 1, 0], E[:, 0, 0])], -1))


def b3b(G, n, fac, X):
    """Both approximate Gauss-Newton iterations from X, 30 steps each; returns (dp, dr, GTSAM's answer)."""
    Xg = from_values(G, gtsam_gn_steps(gtsam_graph(G, fac, X[0]), gvalues(G, X)), n)
    pb = (GtsamPose2Chart if G.dim == 3 else graph.PoseGraph)(G, n, fac, fixed=[0], exact=False)
    Xs = X.copy()
    for _ in range(30):
        J, r = pb.jacobian(Xs), pb.residual(Xs).ravel()
        Xs = pb.retract(Xs, spsolve((J.T @ J).tocsc(), -(J.T @ r)))
    return (*pose_diff(G, Xs, Xg), Xg)


def sci(x):
    """A small difference for the text: '0' when it is exactly zero, else one significant digit."""
    return "0" if x == 0 else f"{x:.0e}"


def pose_diff(G, A, B):
    d = G.dim // 3 + 1                                    # 2 or 3 translation axes
    dp = np.abs(A[:, :d, d] - B[:, :d, d]).max()
    if G.dim == 3:
        dr = np.abs(np.angle(np.exp(1j * (np.arctan2(A[:, 1, 0], A[:, 0, 0]) - np.arctan2(B[:, 1, 0], B[:, 0, 0]))))).max()
    else:
        dr = max(np.linalg.norm(lie.log_so3(a.T @ b)) for a, b in zip(A[:, :3, :3], B[:, :3, :3]))
    return float(dp), float(dr)


def grad(prob, X):
    r = prob.residual(X)
    return np.abs(prob.jacobian(X).T @ r.ravel()).max()


def kappa(H):
    lmax = eigsh(H, k=1, which="LA", return_eigenvectors=False)[0]
    lmin = eigsh(H, k=1, sigma=0, which="LM", return_eigenvectors=False)[0]
    return float(lmax / lmin)


def best_time(f, budget=10.0, reps=3):
    out, spent = [], 0.0
    while len(out) < reps and (not out or spent < budget):
        t0 = time.perf_counter(); f(); dt = time.perf_counter() - t0
        out.append(dt); spent += dt
    return min(out)


# ================= R1, B1 to B3: the g2o benchmarks =================
bench = {}
r1_bad = []
for name in BENCH:
    f = G2O / f"{name}.g2o"
    assert hashlib.sha256(f.read_bytes()).hexdigest() == SHA[name], f"{f}: sha256 differs from SOURCE.yaml"
    g = graph.read_g2o(f)
    G, n, fac = g["G"], g["n"], g["factors"]
    # R1: a second reader
    gg, gv = gtsam.readG2o(str(f), G.dim == 6)
    dz = dI = dv = 0.0
    ok = gg.size() == len(fac) and (gv.size() == (n if g["X0"] is not None else 0))
    for k in range(min(gg.size(), len(fac))):
        fk, (i, j, Z, L) = gg.at(k), fac[k]
        ok &= list(fk.keys()) == [i, j]
        dz = max(dz, np.abs(fk.measured().matrix() - Z).max())
        Rg = fk.noiseModel().R()
        Ig = Rg.T @ Rg if G.dim == 3 else P6.T @ Rg.T @ Rg @ P6
        dI = max(dI, np.abs(Ig - g["info"][k]).max() / np.abs(g["info"][k]).max())
    if g["X0"] is not None:
        dv = max(np.abs((gv.atPose2(k) if G.dim == 3 else gv.atPose3(k)).matrix() - g["X0"][k]).max() for k in range(n))
    if not (ok and dz <= 1e-12 and dI <= 1e-9 and dv <= 1e-12):
        r1_bad.append(name)
    if g["X0"] is None:                                   # R1b (post hoc): GTSAM's composed odometry
        r1b = pose_diff(G, from_values(G, gv, n), graph.odometry_chain(G, n, fac))
        print(f"R1b {name}: GTSAM's filled-in vertices vs graph.odometry_chain: {r1b[0]:.1e}, {r1b[1]:.1e} rad")
    print(f"R1 {name}: {n} poses, {len(fac)} factors; measurements {dz:.1e}, information {dI:.1e}, vertices {dv:.1e}")
    R[f"r1_{name[:5]}_dz"] = f"{max(dz, dv):.0e}"

    X0 = g["X0"] if g["X0"] is not None else graph.odometry_chain(G, n, fac)
    pg = graph.PoseGraph(G, n, fac, fixed=[0])
    t0 = time.time()
    X, h = opt.solve(pg, X0, method="lm", g_tol=0, max_iter=300)
    t_lm = time.time() - t0
    g0, g1 = grad(pg, X0), grad(pg, X)
    bench[name] = dict(g=g, X0=X0, X=X, h=h, g0=g0, g1=g1)
    key = name[:5]
    R[f"b_{key}_n"], R[f"b_{key}_m"] = n, len(fac)
    R[f"b_{key}_cost0"], R[f"b_{key}_cost"] = f"{h['cost'][0]:.4g}", f"{h['cost'][-1]:.6g}"
    R[f"b_{key}_it"], R[f"b_{key}_s"] = len(h["cost"]) - 1, f"{t_lm:.1f}"
    R[f"b_{key}_gratio"] = f"{g1 / g0:.0e}"
    print(f"B1 {name}: LM {len(h['cost']) - 1} it, {t_lm:.1f} s, cost {h['cost'][0]:.6g} -> {h['cost'][-1]:.10g}, "
          f"gradient {g0:.2e} -> {g1:.2e}")

    # Reported, no check (2026-12-22): the optimum when the file's information is read as g2o means it in 3D
    if G.dim == 6:
        gq = graph.read_g2o(f, rot_info="quaternion")
        pq = graph.PoseGraph(G, n, gq["factors"], fixed=[0])
        Xq, hq = opt.solve(pq, X, method="lm", g_tol=0, max_iter=300)
        dq = np.linalg.norm(Xq[:, :3, 3] - X[:, :3, 3], axis=1)
        R[f"q_{key}_cost"], R[f"q_{key}_max"] = f"{hq['cost'][-1]:.4g}", f"{dq.max():.2g}"
        R[f"q_{key}_med"], R[f"q_{key}_rot"] = f"{np.median(dq):.2g}", f"{np.degrees(pose_diff(G, X, Xq)[1]):.2g}"
        R[f"q_{key}_size"] = f"{np.ptp(X[:, :3, 3], axis=0).max():.0f}"
        print(f"g2o's units {name}: cost {h['cost'][-1]:.6g} -> {hq['cost'][-1]:.6g}, optimum moves {np.median(dq):.3g} "
              f"median, {dq.max():.3g} largest, {np.degrees(pose_diff(G, X, Xq)[1]):.3g} deg; gradient "
              f"{grad(pq, X):.1e} -> {grad(pq, Xq):.1e}")

    # B2: SE-Sync's objective
    if name in FSTAR:
        d = 2 if G.dim == 3 else 3
        kap, tau = graph.sync_weights(g["info"], d)
        spb = graph.SyncProblem(fac, kap, tau, d)
        F0 = spb.cost(X)
        Xs, hs = opt.solve(spb, X, method="lm", g_tol=0, max_iter=300)
        Fs = spb.cost(Xs)
        bench[name].update(F0=F0, Fs=Fs)
        R[f"b2_{key}_F0"], R[f"b2_{key}_F"], R[f"b2_{key}_fstar"] = f"{F0:.6g}", f"{Fs:.6g}", f"{FSTAR[name][0]:g}"
        R[f"b2_{key}_move"] = f"{pose_diff(G, X, Xs)[0]:.2g}"
        print(f"B2 {name}: SE-Sync objective at slamfoundry's answer {F0:.7g}, after local refinement {Fs:.7g}, "
              f"published {FSTAR[name][0]}")

    # B3: GTSAM's Gauss-Newton fixed point, and slamfoundry with GTSAM's Jacobian
    gr = gtsam_graph(G, fac, X[0])
    Xg = from_values(G, gtsam_gn(gr, gvalues(G, X)), n)
    Xa, ha = opt.solve(graph.PoseGraph(G, n, fac, fixed=[0], exact=False), X, method="gn", g_tol=0, dx_tol=1e-13,
                       max_iter=200)
    dp, dr = pose_diff(G, Xa, Xg)
    bench[name].update(Xg=Xg, b3=(dp, dr))
    dpb, drb, Xg2 = b3b(G, n, fac, X)
    bench[name].update(b3b=(dpb, drb))
    # B4 (measurement): how far GTSAM's answer (B3b, iterated to its fixed point) is from slamfoundry's exact optimum,
    # and how much higher slamfoundry's cost is there
    c_ex, c_g = h["cost"][-1], opt._cost(pg.residual(Xg2), opt.L2)
    R[f"b3_{key}_dp"], R[f"b3_{key}_dr"] = f"{dp:.0e}", f"{dr:.0e}"
    R[f"b3b_{key}_dp"], R[f"b3b_{key}_dr"] = f"{dpb:.0e}", f"{drb:.0e}"
    R[f"b4_{key}_dp"], R[f"b4_{key}_dcost"] = f"{pose_diff(G, X, Xg2)[0]:.1e}", f"{c_g - c_ex:.1e}"
    R[f"b4_{key}_dr"] = f"{pose_diff(G, X, Xg2)[1]:.0e}"
    print(f"B3 {name}: slamfoundry exact=False GN vs GTSAM GN: {dp:.1e}, {dr:.1e} rad ({len(ha['cost']) - 1} it); "
          f"B3b {dpb:.1e}, {drb:.1e} rad; exact optimum vs GTSAM: {pose_diff(G, X, Xg2)[0]:.1e}, "
          f"cost higher by {c_g - c_ex:.2e}", flush=True)

R.check("R1 g2o reader equals gtsam.readG2o", not r1_bad, f"all four agree" if not r1_bad else f"differ: {r1_bad}")
R.check("R1b (post hoc) GTSAM's vertices for a file without them are the composed odometry",
        r1b[0] <= 1e-9 and r1b[1] <= 1e-9, f"manhattan {r1b[0]:.1e}, {r1b[1]:.1e} rad from graph.odometry_chain")
R["r1b_dp"], R["r1b_dr"] = sci(r1b[0]), sci(r1b[1])
R.check("B1 slamfoundry LM converges on every benchmark",
        all(b["g1"] <= 1e-6 * b["g0"] for b in bench.values()),
        "; ".join(f"{k} {b['g1'] / b['g0']:.0e}" for k, b in bench.items()))
R.check("B2 SE-Sync's certified optimum", all(abs(bench[k]["Fs"] - FSTAR[k][0]) <= FSTAR[k][1] for k in FSTAR),
        "; ".join(f"{k} F = {bench[k]['Fs']:.6g} against {FSTAR[k][0]:g} +- {FSTAR[k][1]:g}" for k in FSTAR))

# exercise.py's measurement, with the book's functions: ten Gauss-Newton steps on intel from the file's vertices
gi = bench["intel"]["g"]
pgI = graph.PoseGraph(graph.SE2, gi["n"], gi["factors"], fixed=[0])
Xe = bench["intel"]["X0"].copy()
for _ in range(10):
    Je, re_ = pgI.jacobian(Xe), pgI.residual(Xe).ravel()
    Xe = pgI.retract(Xe, spsolve((Je.T @ Je).tocsc(), -(Je.T @ re_)))
R["ex_gn_cost"] = f"{0.5 * float(np.sum(pgI.residual(Xe) ** 2)):.6f}"

print(f"[{time.time() - t_start:.0f} s] KITTI 00 graph A", flush=True)
# ================= KITTI 00 graph A =================
T = datasets.kitti_poses("00")
if SMOKE:
    T = T[:2500]
GA = opt.kitti_pose_graph(T, seed=0)
XtA, facA, NA = GA["X"], GA["factors"], len(GA["X"])
pgA = graph.PoseGraph(lie.SE3, NA, facA, fixed=[0])
XA, hA = opt.solve(pgA, GA["X0"], method="lm", g_tol=0, max_iter=300)
grA = gtsam_graph(lie.SE3, facA, XA[0])
XgA = from_values(lie.SE3, gtsam_gn(grA, gvalues(lie.SE3, XA)), NA)
XaA, _ = opt.solve(graph.PoseGraph(lie.SE3, NA, facA, fixed=[0], exact=False), XA, method="gn", g_tol=0,
                   dx_tol=1e-13, max_iter=200)
dpA, drA = pose_diff(lie.SE3, XaA, XgA)
R["a_n"], R["a_loops"], R["a_it"] = NA, len(GA["loops"]), len(hA["cost"]) - 1
R["b3_kitti_dp"], R["b3_kitti_dr"] = f"{dpA:.0e}", f"{drA:.0e}"
dpAb, drAb, XgA2 = b3b(lie.SE3, NA, facA, XA)
R["b3b_kitti_dp"], R["b3b_kitti_dr"] = f"{dpAb:.0e}", f"{drAb:.0e}"
R["b4_kitti_dp"] = f"{pose_diff(lie.SE3, XA, XgA2)[0]:.1e}"
print(f"KITTI A: {NA} keyframes, {len(GA['loops'])} loops, LM {len(hA['cost']) - 1} it; B3 {dpA:.1e} m, {drA:.1e} rad")
b3 = [(k, *b["b3"]) for k, b in bench.items()] + [("kitti A", dpA, drA)]
R.check("B3 slamfoundry with GTSAM's Jacobian reaches GTSAM's Gauss-Newton answer",
        all(dp <= 1e-6 and dr <= 1e-8 for _, dp, dr in b3),
        "; ".join(f"{k} {dp:.0e} / {dr:.0e} rad" for k, dp, dr in b3))
b3x = [(k, *b["b3b"]) for k, b in bench.items()] + [("kitti A", dpAb, drAb)]
R.check("B3b (post hoc) with GTSAM's Pose2 residual and no early stop, the two fixed points agree",
        all(dp <= 1e-6 and dr <= 1e-8 for _, dp, dr in b3x),
        "; ".join(f"{k} {dp:.0e} / {dr:.0e} rad" for k, dp, dr in b3x))


print(f"[{time.time() - t_start:.0f} s] K1, K2", flush=True)
# ================= K1, K2: the gauge as the null space of J =================
def null_space_check(G, X, factors, n):
    J = graph.PoseGraph(G, n, factors).jacobian(X).toarray()
    _, s, Vt = np.linalg.svd(J, full_matrices=False)
    d = G.dim
    n_small = int(np.sum(s <= 1e-8 * s[0]))
    gap = s[-d - 1] / s[-d]
    Qa, _ = np.linalg.qr(np.vstack([G.Ad(G.inv(T_)) for T_ in X]))       # left rigid motion, in right tangents
    Qn = Vt[-d:].T
    ang = float(np.linalg.norm(Qn - Qa @ (Qa.T @ Qn), 2))                    # sin of the largest principal angle
    return s / s[0], n_small, gap, ang


sA, nA_small, gapA, angA = null_space_check(lie.SE3, XA, facA, NA)
R.check("K1 SE(3) gauge: six null singular values of J, spanned by rigid motion",
        nA_small == 6 and gapA >= 1e3 and angA <= 1e-6,
        f"{nA_small} at or below 1e-8 sigma_max, gap {gapA:.1e}, principal angle {angA:.1e} rad")
sub = [f for f in gi["factors"] if f[0] < 500 and f[1] < 500]
sI, nI_small, gapI, angI = null_space_check(graph.SE2, bench["intel"]["X"][:500], sub, 500)
R.check("K2 SE(2) gauge: three null singular values of J, spanned by rigid motion",
        nI_small == 3 and gapI >= 1e3 and angI <= 1e-6,
        f"{nI_small} at or below 1e-8 sigma_max, gap {gapI:.1e}, principal angle {angI:.1e} rad")
R["k1_gap"], R["k1_ang"], R["k1_s6"], R["k1_s7"] = f"{gapA:.0e}", f"{angA:.0e}", f"{sA[-6]:.0e}", f"{sA[-7]:.0e}"
R["k2_gap"], R["k2_ang"], R["k2_s3"], R["k2_s4"] = f"{gapI:.0e}", f"{angI:.0e}", f"{sI[-3]:.0e}", f"{sI[-4]:.0e}"
R["k2_m"] = len(sub)


print(f"[{time.time() - t_start:.0f} s] O1, O2", flush=True)
# ================= O1, O2: elimination order and fill-in =================
def orders_for(G, n, factors, X):
    """Every order is over the free poses 1..n-1 (pose 0 is held), as indices 0..n-2 of H."""
    adj = graph.adjacency(n - 1, [(i - 1, j - 1) for i, j, *_ in factors if i and j])
    gr = gtsam_graph(G, factors, X[0])
    out = {"natural": list(range(n - 1)), "min-degree": graph.min_degree_order(adj),
           "max-degree": graph.min_degree_order(adj, largest=True),
           "random": [int(k) for k in np.random.default_rng(0).permutation(n - 1)]}
    for nm, f in (("COLAMD", gtsam.Ordering.ColamdNonlinearFactorGraph), ("METIS", gtsam.Ordering.MetisNonlinearFactorGraph)):
        o = f(gr)
        out[nm] = [o.at(k) - 1 for k in range(o.size()) if o.at(k) != 0]
    return adj, out


def block_pattern(Lf, d):
    Lc = Lf.tocoo()
    m = Lc.row // d > Lc.col // d
    return np.unique(np.c_[Lc.row[m] // d, Lc.col[m] // d], axis=0)


def order_study(tag, G, n, factors, X, keep_patterns=False):
    d = G.dim
    pgx = graph.PoseGraph(G, n, factors, fixed=[0])
    H = opt.hessian(pgx, X)
    g_ = pgx.jacobian(X).T @ pgx.residual(X).ravel()
    adj, orders = orders_for(G, n, factors, X)
    kap = kappa(H)
    res, ref = {}, None
    for nm, od in orders.items():
        assert sorted(od) == list(range(n - 1)), nm
        sym, _ = graph.eliminate(adj, od)
        perm = graph.scalar_perm(od, d)
        lu = graph.cholesky_factor(H, perm)
        blocks = block_pattern(lu.L, d)
        t_f = best_time(lambda: graph.cholesky_factor(H, perm))
        dx = np.empty(H.shape[0])
        dx[perm] = lu.solve(-g_[perm])
        ref = dx if ref is None else ref
        res[nm] = dict(sym=sym, superlu=len(blocks), nnz=lu.L.nnz, t=t_f, err=np.abs(dx - ref).max() / np.abs(ref).max(),
                       pattern=blocks if keep_patterns else None, order=od)
        print(f"  {tag} {nm:10s} fill blocks {sym:8d} (SuperLU {len(blocks):8d}), nnz {lu.L.nnz:9d}, "
              f"factor {t_f * 1e3:8.1f} ms, step difference {res[nm]['err']:.1e}")
    mmd = splu(H.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    return res, kap, H, mmd.L.nnz


print("O: elimination orders")
ordI, kapI, HI, mmdI = order_study("intel", graph.SE2, gi["n"], gi["factors"], bench["intel"]["X"], keep_patterns=True)
ordA, kapA, HA, mmdA = order_study("kitti", lie.SE3, NA, facA, XA)
o1 = [(t, k) for t, o in (("intel", ordI), ("kitti", ordA)) for k, v in o.items() if v["sym"] != v["superlu"]]
R.check("O1 symbolic fill equals SuperLU's factor for every order", not o1,
        "all 12 equal" if not o1 else f"differ: {o1}")
o2 = max(max(v["err"] for v in ordI.values()) / (100 * kapI * EPS), max(v["err"] for v in ordA.values()) / (100 * kapA * EPS))
R.check("O2 every order gives the same step", o2 <= 1,
        f"largest difference {max(v['err'] for v in ordI.values()):.1e} (intel, bound {100 * kapI * EPS:.1e}), "
        f"{max(v['err'] for v in ordA.values()):.1e} (kitti, bound {100 * kapA * EPS:.1e})")
for t, o, nn in (("intel", ordI, gi["n"] - 1), ("kitti", ordA, NA - 1)):
    R[f"o_{t}_dense"] = nn * (nn - 1) // 2
    for k, v in o.items():
        kk = k.lower().replace("-", "")
        R[f"o_{t}_{kk}_fill"], R[f"o_{t}_{kk}_ms"] = v["sym"], f"{v['t'] * 1e3:.1f}"
        R[f"o_{t}_{kk}_nnz"] = v["nnz"]
    R[f"o_{t}_ratio_nat"] = f"{o['natural']['sym'] / o['min-degree']['sym']:.1f}"
    R[f"o_{t}_ratio_max"] = f"{o['max-degree']['sym'] / o['min-degree']['sym']:.0f}"
    R[f"o_{t}_tratio_nat"] = f"{o['natural']['t'] / o['min-degree']['t']:.1f}"
    R[f"o_{t}_tratio_max"] = f"{o['max-degree']['t'] / o['min-degree']['t']:.0f}"
    R[f"o_{t}_maxdeg_pct"] = f"{100 * o['max-degree']['sym'] / (nn * (nn - 1) // 2):.0f}"
R["o_intel_mmd_nnz"], R["o_kitti_mmd_nnz"] = mmdI, mmdA
R["o_intel_kappa"], R["o_kitti_kappa"] = f"{kapI:.0e}", f"{kapA:.0e}"
fill_all = {}
for name in ("manhattan", "sphere2500", "parking-garage"):
    gb = bench[name]["g"]
    adj, orders = orders_for(gb["G"], gb["n"], gb["factors"], bench[name]["X"])
    fill_all[name] = {k: graph.eliminate(adj, od)[0] for k, od in orders.items()}
    for k, v in fill_all[name].items():
        R[f"o_{name[:5]}_{k.lower().replace('-', '')}_fill"] = v
    R[f"o_{name[:5]}_dense"] = (gb["n"] - 1) * (gb["n"] - 2) // 2
    print(f"  {name}: " + ", ".join(f"{k} {v}" for k, v in fill_all[name].items()))


print(f"[{time.time() - t_start:.0f} s] M1, M2", flush=True)
# ================= M1, M2: marginalisation as a Schur complement =================
def reach_pattern(n, pairs, keep):
    """Kept poses a, b are coupled after marginalisation iff they share a factor or a path joins them through
    marginalised poses only: each connected component of the marginalised poses makes its kept neighbours a clique."""
    Gx = nx.Graph()
    Gx.add_nodes_from(range(n))
    Gx.add_edges_from(pairs)
    ks = set(keep)
    out = {(min(a, b), max(a, b)) for a, b in pairs if a in ks and b in ks and a != b}
    for comp in nx.connected_components(Gx.subgraph([v for v in range(n) if v not in ks])):
        nb = sorted({u for v in comp for u in Gx[v] if u in ks})
        out |= {(a, b) for x, a in enumerate(nb) for b in nb[x + 1:]}
    return out


def marg_study(tag, G, n, factors, X, keep_poses, dense_check):
    d = G.dim
    pgx = graph.PoseGraph(G, n, factors, fixed=[0])            # free poses 1..n-1 are rows 0..n-2
    H = opt.hessian(pgx, X)
    b = -(pgx.jacobian(X).T @ pgx.residual(X).ravel())
    kp = sorted(k - 1 for k in keep_poses if k)                # free-pose indices
    drop = graph.scalar_perm([k for k in range(n - 1) if k not in set(kp)], d)
    Hk, bk, keep = graph.marginalize(H, b, drop)
    nk = len(kp)
    blk = np.abs(Hk).reshape(nk, d, nk, d).max((1, 3))
    tol = 1e-12 * np.abs(Hk).max()                             # computed once: inside the loop it cost minutes
    got = {(int(a), int(c)) for a, c in zip(*np.nonzero(np.triu(blk > tol, 1)))}
    pairs = [(i - 1, j - 1) for i, j, *_ in factors if i and j]
    pred = {(kp.index(a), kp.index(c)) for a, c in reach_pattern(n - 1, pairs, kp)}
    before = {(a, c) for a, c in ((kp.index(min(i, j)), kp.index(max(i, j))) for i, j in pairs if i in kp and j in kp and i != j)}
    out = dict(nk=nk, got=len(got), pred=len(pred), same=got == pred, before=len(before), Hk=Hk, kp=kp)
    if dense_check:
        Pd = np.linalg.inv(H.toarray())
        kap = kappa(H)
        err = np.abs(np.linalg.inv(Hk) - Pd[np.ix_(keep, keep)]).max() / np.abs(Pd[np.ix_(keep, keep)]).max()
        out.update(err=err, bound=100 * kap * EPS)
    print(f"  {tag}: {nk} poses kept; off-diagonal blocks before {len(before)}, after {len(got)} "
          f"(predicted {len(pred)}, {'same' if got == pred else 'DIFFERENT'})"
          + (f"; inverse vs dense {out['err']:.1e} (bound {out['bound']:.1e})" if dense_check else ""))
    return out


print("M: marginalisation")
mw = marg_study("kitti window", lie.SE3, NA, facA, XA, list(range(NA - 100, NA)), True)
ms = marg_study("kitti every 10th", lie.SE3, NA, facA, XA, list(range(0, NA, 10)), True)
gm = bench["manhattan"]["g"]
mm = marg_study("manhattan window", graph.SE2, gm["n"], gm["factors"], bench["manhattan"]["X"],
                list(range(gm["n"] - 500, gm["n"])), False)
R.check("M1 inverse of the Schur complement equals the dense marginal covariance",
        all(m["err"] <= m["bound"] for m in (mw, ms)),
        f"window {mw['err']:.1e} (bound {mw['bound']:.1e}); every 10th {ms['err']:.1e} (bound {ms['bound']:.1e})")
R.check("M2 Schur fill equals the reachability prediction", all(m["same"] for m in (mw, ms, mm)),
        "; ".join(f"{t} {m['got']} blocks, predicted {m['pred']}" for t, m in (("window", mw), ("every 10th", ms), ("manhattan", mm))))
for t, m in (("mw", mw), ("ms", ms), ("mm", mm)):
    R[f"{t}_nk"], R[f"{t}_before"], R[f"{t}_after"] = m["nk"], m["before"], m["got"]
    R[f"{t}_pct"] = f"{100 * m['got'] / (m['nk'] * (m['nk'] - 1) / 2):.1f}"


print(f"[{time.time() - t_start:.0f} s] KITTI 00 graph B", flush=True)
# ================= KITTI 00 graph B: incremental smoothing =================
GB = opt.kitti_pose_graph(T, stride=1, sig_odo=(0.02, 0.001), sig_loop=(0.1, 0.005), radius=5.0, gap=500,
                          spacing=20, seed=0)
XtB, facB, X0B, NB = GB["X"], GB["factors"], GB["X0"], len(GB["X"])
by_j = {}
for f in facB:
    by_j.setdefault(f[1], []).append(f)
loop_at = {j for i, j in GB["loops"]}
first_loop = min(loop_at)
R["bkit_n"], R["bkit_loops"], R["bkit_first_loop"] = NB, len(GB["loops"]), first_loop
PRIOR = gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 1e-3))
I2R_SEED = 1000                                  # held-out noise seed for I2r (docstring)
print(f"KITTI B: {NB} poses, {len(GB['loops'])} loop closures, the first at frame {first_loop}")


def gfactor(i, j, Z, L):
    Cv = np.linalg.inv(L.T @ L)
    return gtsam.BetweenFactorPose3(i, j, gtsam.Pose3(Z), gtsam.noiseModel.Gaussian.Covariance(P6 @ Cv @ P6.T))


def run_isam(prm, n, cov_at=(), timing=False, batch_at=(), g=None, reps=3, lm=True):
    """g: (true poses, dead reckoning, factors by later pose) of another graph (I2r); default graph B."""
    Xt_, X0_, byj_ = g or (XtB, X0B, by_j)
    isam = gtsam.ISAM2(prm)
    out = dict(t=np.zeros(n), reelim=np.zeros(n, int), online=np.zeros((n, 3)), cov={}, batch={}, lin={}, lm_it={})
    allf = gtsam.NonlinearFactorGraph()
    for k in range(n):
        gr, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
        if k == 0:
            gr.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(Xt_[0]), PRIOR))
            v.insert(0, gtsam.Pose3(X0_[0]))
        else:
            v.insert(k, gtsam.Pose3(isam.calculateEstimatePose3(k - 1).matrix() @ byj_[k][0][2]))
        for f in byj_.get(k, []):
            if f[0] < n:
                gr.add(gfactor(*f))
        if timing:
            for q in range(gr.size()):
                allf.add(gr.at(q))
        t0 = time.perf_counter()
        r = isam.update(gr, v)
        out["t"][k] = time.perf_counter() - t0
        out["reelim"][k] = r.getVariablesReeliminated()
        out["online"][k] = isam.calculateEstimatePose3(k).translation()
        if k in cov_at:
            out["cov"][k] = P6.T @ isam.marginalCovariance(k) @ P6
        if k in batch_at:
            est = isam.calculateEstimate()
            if lm:
                opz = gtsam.LevenbergMarquardtOptimizer(allf, est, gtsam.LevenbergMarquardtParams())
                t0 = time.perf_counter(); opz.optimize(); out["batch"][k] = time.perf_counter() - t0
                out["lm_it"][k] = opz.iterations()
            out["lin"][k] = best_time(lambda: allf.linearize(est).eliminateMultifrontal(), budget=1.0 if reps <= 3 else 1e9,
                                      reps=reps)  # I2b, I2r
    out["isam"] = isam
    return out


# ---- I1: iSAM2 with full relinearisation equals batch Gauss-Newton (first 2500 frames) ----
n1 = min(2500, NB)
prm1 = gtsam.ISAM2Params()
prm1.setRelinearizeThreshold(0.0)
prm1.relinearizeSkip = 1
gnp = gtsam.ISAM2GaussNewtonParams()
gnp.setWildfireThreshold(0.0)
prm1.setOptimizationParams(gnp)
r1 = run_isam(prm1, n1)
for _ in range(20):
    r1["isam"].update()
X_i1 = from_values(lie.SE3, r1["isam"].calculateBestEstimate(), n1)
gr1 = gtsam.NonlinearFactorGraph()
gr1.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(XtB[0]), PRIOR))
for f in facB:
    if f[1] < n1:
        gr1.add(gfactor(*f))
X_b1 = from_values(lie.SE3, gtsam_gn(gr1, gvalues(lie.SE3, X0B[:n1])), n1)
dp1, dr1 = pose_diff(lie.SE3, X_i1, X_b1)
R.check("I1 iSAM2 with full relinearisation equals batch Gauss-Newton", dp1 <= 1e-6 and dr1 <= 1e-8,
        f"{dp1:.1e} m, {dr1:.1e} rad over the first {n1} frames")
R["i1_dp"], R["i1_dr"], R["i1_n"] = f"{dp1:.0e}", f"{dr1:.0e}", n1

# ---- I2, I3: per-step cost with GTSAM's defaults ----
cov_at = set(range(0, NB, 50)) | {first_loop - 1, NB - 1}
batch_at = set(np.unique(np.geomspace(50, NB - 1, 25).astype(int)).tolist())
ra = run_isam(gtsam.ISAM2Params(), NB, cov_at=cov_at, timing=True, batch_at=batch_at)
ks = np.arange(NB)
is_loop = np.isin(ks, list(loop_at))
edges = np.geomspace(50, NB, 9)
bins = [(ks >= a) & (ks < b) & ~is_loop for a, b in zip(edges[:-1], edges[1:])]
bx = np.array([np.median(ks[m]) for m in bins])
by = np.array([np.median(ra["t"][m]) for m in bins])
s_isam = np.polyfit(np.log(bx), np.log(by), 1)[0]
bk_ = np.array(sorted(ra["batch"]))
s_batch = np.polyfit(np.log(bk_), np.log([ra["batch"][k] for k in bk_]), 1)[0]
R.check("I2 per-step cost: iSAM2 flat, batch growing", s_isam <= 0.3 and s_batch >= 0.7,
        f"iSAM2 slope {s_isam:+.2f} (bound 0.3), batch slope {s_batch:+.2f} (bound 0.7)")
re_loop, re_free = np.median(ra["reelim"][is_loop]), np.median(ra["reelim"][~is_loop & (ks > 0)])
R.check("I3 loop closures re-eliminate far more of the tree", re_loop >= 10 * re_free,
        f"median re-eliminated variables {re_loop:.0f} with a loop closure, {re_free:.0f} without")
X_ia = from_values(lie.SE3, ra["isam"].calculateBestEstimate(), NB)
grB = gtsam.NonlinearFactorGraph()
grB.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(XtB[0]), PRIOR))
for f in facB:
    grB.add(gfactor(*f))
t0 = time.perf_counter()
X_bB = from_values(lie.SE3, gtsam_gn(grB, gvalues(lie.SE3, X0B)), NB)
t_bB = time.perf_counter() - t0
s_lin = np.polyfit(np.log(bk_), np.log([ra["lin"][k] for k in bk_]), 1)[0]
R.check("I2b (post hoc) one batch linearise and eliminate grows with the graph", s_lin >= 0.7,
        f"slope {s_lin:+.2f} (bound 0.7, I2's); LM warm-start iterations at the 25 steps: "
        f"{','.join(str(ra['lm_it'][k]) for k in bk_)}")
R["i2_slope_isam"], R["i2_slope_batch"], R["i2b_slope_lin"] = f"{s_isam:.2f}", f"{s_batch:.2f}", f"{s_lin:.2f}"
R["i2b_lin_last_ms"] = f"{ra['lin'][bk_[-1]] * 1e3:.0f}"
R["i2_lm_zero_it"] = int(sum(ra["lm_it"][k] == 0 for k in bk_))
R["i2_isam_total_s"], R["i2_isam_med_ms"] = f"{ra['t'].sum():.1f}", f"{np.median(ra['t'][~is_loop]) * 1e3:.2f}"
R["i2_isam_max_ms"], R["i2_isam_loopmed_ms"] = f"{ra['t'].max() * 1e3:.0f}", f"{np.median(ra['t'][is_loop]) * 1e3:.1f}"
R["i2_batch_last_ms"] = f"{ra['batch'][bk_[-1]] * 1e3:.0f}"
R["i2_batch_gn_s"] = f"{t_bB:.2f}"
R["i3_loop"], R["i3_free"] = f"{re_loop:.0f}", f"{re_free:.0f}"

# ---- I2r (registered after the decision of 2026-12-20): graph B with noise seed 1000, best of 5 ----
GB2 = opt.kitti_pose_graph(T, stride=1, sig_odo=(0.02, 0.001), sig_loop=(0.1, 0.005), radius=5.0, gap=500,
                           spacing=20, seed=I2R_SEED)
byj2 = {}
for f in GB2["factors"]:
    byj2.setdefault(f[1], []).append(f)
load0 = os.getloadavg()
r2 = run_isam(gtsam.ISAM2Params(), NB, timing=True, batch_at=batch_at, g=(GB2["X"], GB2["X0"], byj2), reps=5, lm=False)
load1 = os.getloadavg()
loop2 = np.isin(ks, [j for i, j in GB2["loops"]])
bins2 = [(ks >= a) & (ks < b) & ~loop2 for a, b in zip(edges[:-1], edges[1:])]
s2_isam = np.polyfit(np.log([np.median(ks[m]) for m in bins2]), np.log([np.median(r2["t"][m]) for m in bins2]), 1)[0]
s2_lin = np.polyfit(np.log(bk_), np.log([r2["lin"][k] for k in bk_]), 1)[0]
R.check("I2r (registered after the decision of 2026-12-20) iSAM2 flat, one batch linearise and eliminate growing",
        s2_isam <= 0.3 and s2_lin >= 0.7, f"noise seed {I2R_SEED}: iSAM2 slope {s2_isam:+.2f} (bound 0.3), linearise + "
        f"eliminate slope {s2_lin:+.2f} (bound 0.7, best of 5); load average {load0[0]:.0f} at the start, "
        f"{load1[0]:.0f} at the end, {os.cpu_count()} cores")
R["i2r_slope_isam"], R["i2r_slope_lin"] = f"{s2_isam:.2f}", f"{s2_lin:.2f}"
R["i2r_load0"], R["i2r_load1"], R["i2r_cores"] = f"{load0[0]:.0f}", f"{load1[0]:.0f}", os.cpu_count()
R["i2r_lin_last_ms"] = f"{r2['lin'][bk_[-1]] * 1e3:.0f}"
R["i_isam_vs_batch_mm"] = f"{pose_diff(lie.SE3, X_ia, X_bB)[0] * 1e3:.1f}"
ate = lambda P_: float(np.sqrt(np.mean(np.sum((P_ - XtB[:len(P_), :3, 3]) ** 2, 1))))
R["f_ate_dr_m"], R["f_ate_isam_online_m"] = f"{ate(X0B[:, :3, 3]):.2f}", f"{ate(ra['online']):.2f}"
R["f_ate_smoothed_m"] = f"{ate(X_ia[:, :3, 3]):.2f}"
print(f"I2/I3: iSAM2 {ra['t'].sum():.1f} s in all, slope {s_isam:+.2f}; batch slope {s_batch:+.2f}; "
      f"re-eliminated {re_loop:.0f} vs {re_free:.0f}; final iSAM2 vs batch GN {pose_diff(lie.SE3, X_ia, X_bB)[0]:.1e} m")


print(f"[{time.time() - t_start:.0f} s] F1, F2", flush=True)
# ================= F1, F2: fixed-lag smoothing and what it loses =================
def run_fixed_lag(lag):
    prm = gtsam.ISAM2Params()
    sm = gtsam_unstable.IncrementalFixedLagSmoother(float(lag), prm)
    out = dict(online=np.zeros((NB, 3)), cov={}, dropped=0, t=np.zeros(NB))
    for k in range(NB):
        gr, v, ts = gtsam.NonlinearFactorGraph(), gtsam.Values(), gtsam_unstable.FixedLagSmootherKeyTimestampMap()
        if k == 0:
            gr.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(XtB[0]), PRIOR))
            v.insert(0, gtsam.Pose3(X0B[0]))
        else:
            v.insert(k, gtsam.Pose3(sm.getISAM2().calculateEstimatePose3(k - 1).matrix() @ by_j[k][0][2]))
        for f in by_j.get(k, []):
            if f[0] > k - lag:                                # the older pose is still in the window
                gr.add(gfactor(*f))
            else:
                out["dropped"] += 1
        ts.insert((k, float(k)))
        t0 = time.perf_counter()
        sm.update(gr, v, ts)
        out["t"][k] = time.perf_counter() - t0
        out["online"][k] = sm.getISAM2().calculateEstimatePose3(k).translation()
        if k in cov_at:
            out["cov"][k] = P6.T @ sm.getISAM2().marginalCovariance(k) @ P6
    return out


fl = {lag: run_fixed_lag(lag) for lag in (100, 1000)}
f1 = first_loop - 1
d_f1 = np.abs(fl[100]["online"][f1] - ra["online"][f1]).max()
c_f1 = np.linalg.norm(fl[100]["cov"][f1] - ra["cov"][f1]) / np.linalg.norm(ra["cov"][f1])
R.check("F1 before the first loop closure the fixed-lag smoother loses nothing", d_f1 <= 1e-6 and c_f1 <= 1e-6,
        f"frame {f1}: newest pose {d_f1:.1e} m from iSAM2's, covariance {c_f1:.1e} relative")
dT = [inv_T(X0B[k]) @ X0B[k + 1] for k in range(NB - 1)]
A_ = lie.Ad_se3(inv_T(inv_T(X0B[0]) @ X0B[-1]))
cov_pred = A_ @ (1e-6 * np.eye(6)) @ A_.T + lie.propagate_cov(dT, GB["cov_odo"])
d_f2 = np.abs(fl[100]["online"][-1] - X0B[-1, :3, 3]).max()
c_f2 = np.linalg.norm(fl[100]["cov"][NB - 1] - cov_pred) / np.linalg.norm(cov_pred)
R.check("F2 a lag shorter than every loop gives dead reckoning and its propagated covariance",
        d_f2 <= 1e-6 and c_f2 <= 1e-5 and fl[100]["dropped"] == len(GB["loops"]),
        f"newest pose {d_f2:.1e} m from dead reckoning, covariance {c_f2:.1e} relative to lie.propagate_cov; "
        f"{fl[100]['dropped']} of {len(GB['loops'])} loop closures out of reach")
sig = lambda Cv: float(np.sqrt(np.trace(Cv[:3, :3])))
for lag in (100, 1000):
    R[f"f_ate_lag{lag}_m"] = f"{ate(fl[lag]['online']):.2f}"
    R[f"f_dropped_lag{lag}"] = fl[lag]["dropped"]
    R[f"f_sig_end_lag{lag}_m"] = f"{sig(fl[lag]['cov'][NB - 1]):.2f}"
    R[f"f_ms_lag{lag}"] = f"{np.median(fl[lag]['t']) * 1e3:.2f}"
R["f_sig_end_isam_m"] = f"{sig(ra['cov'][NB - 1]):.2f}"
R["f_sig_end_ratio"] = f"{sig(fl[100]['cov'][NB - 1]) / sig(ra['cov'][NB - 1]):.1f}"
R["f1_frame"], R["f1_dp"], R["f1_dc"], R["f2_dp"], R["f2_dc"] = f1, sci(d_f1), sci(c_f1), sci(d_f2), sci(c_f2)
print(f"F: online ATE dead reckoning {ate(X0B[:, :3, 3]):.2f} m, lag 100 {ate(fl[100]['online']):.2f} m, "
      f"lag 1000 {ate(fl[1000]['online']):.2f} m, iSAM2 {ate(ra['online']):.2f} m; final sigma "
      f"{sig(fl[100]['cov'][NB - 1]):.2f} / {sig(fl[1000]['cov'][NB - 1]):.2f} / {sig(ra['cov'][NB - 1]):.2f} m")

print(f"[{time.time() - t_start:.0f} s] measurement (no check): one no", flush=True)
# measurement (no check): one noise draw is one draw; the same graph B with 20 more seeds
def ate_seed(seed):
    Gs = opt.kitti_pose_graph(T, stride=1, sig_odo=(0.02, 0.001), sig_loop=(0.1, 0.005), radius=5.0, gap=500,
                              spacing=20, seed=seed)
    bj = {}
    for f in Gs["factors"]:
        bj.setdefault(f[1], []).append(f)
    isam, on = gtsam.ISAM2(gtsam.ISAM2Params()), np.zeros((NB, 3))
    for k in range(NB):
        gr, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
        if k == 0:
            gr.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(XtB[0]), PRIOR))
            v.insert(0, gtsam.Pose3(Gs["X0"][0]))
        else:
            v.insert(k, gtsam.Pose3(isam.calculateEstimatePose3(k - 1).matrix() @ bj[k][0][2]))
        for f in bj.get(k, []):
            gr.add(gfactor(*f))
        isam.update(gr, v)
        on[k] = isam.calculateEstimatePose3(k).translation()
    sm = from_values(lie.SE3, isam.calculateBestEstimate(), NB)[:, :3, 3]
    return ate(Gs["X0"][:, :3, 3]), ate(on), ate(sm)


seeds = np.array([ate_seed(s) for s in range(1, 21)])
R["f_seeds_dr_m"], R["f_seeds_online_m"], R["f_seeds_smoothed_m"] = (f"{v:.2f}" for v in seeds.mean(0))
R["f_seeds_online_better"], R["f_seeds_smoothed_better"] = int((seeds[:, 1] < seeds[:, 0]).sum()), int((seeds[:, 2] < seeds[:, 0]).sum())
print(f"20 more seeds, mean RMS error: dead reckoning {seeds[:, 0].mean():.2f} m, online iSAM2 {seeds[:, 1].mean():.2f} m, "
      f"smoothed {seeds[:, 2].mean():.2f} m; smoothed below dead reckoning in {(seeds[:, 2] < seeds[:, 0]).sum()} of 20",
      flush=True)

print(f"[{time.time() - t_start:.0f} s] figures", flush=True)
# ================= figures =================
# benchmarks
f, axs = plt.subplots(1, 4, figsize=(12, 3.2))
for ax, name in zip(axs, BENCH):
    b = bench[name]
    i0, i1 = (0, 1) if name != "sphere2500" else (0, 2)
    d = 2 if b["g"]["G"].dim == 3 else 3
    ax.plot(b["X0"][:, i0, d], b["X0"][:, i1, d], color="#aaaaaa", lw=0.5, label="start")
    ax.plot(b["X"][:, i0, d], b["X"][:, i1, d], color=REF, lw=0.6, label="slamfoundry LM")
    ax.set_title(f"{name}: {b['g']['n']} poses, {len(b['g']['factors'])} factors", fontsize=8)
    ax.set_aspect("equal", "datalim")
    ax.tick_params(labelsize=7)
axs[0].legend(fontsize=7, loc="lower left")
R.fig(f, "benchmarks")

# fill-in on intel
nI = gi["n"] - 1
f, axs = plt.subplots(2, 3, figsize=(10, 7.2))
axs = axs.ravel()
Hb = np.abs(HI.toarray()).reshape(nI, 3, nI, 3).max((1, 3)) > 0
axs[0].imshow(~Hb, cmap="gray", interpolation="nearest")
axs[0].set_title(f"H, pose order\n{(Hb.sum() - nI) // 2} off-diagonal blocks", fontsize=9)
for ax, nm in zip(axs[1:], ["natural", "max-degree", "random", "COLAMD", "min-degree"]):
    p = ordI[nm]["pattern"]
    M = np.zeros((nI, nI), bool)
    M[p[:, 0], p[:, 1]] = True
    M[np.arange(nI), np.arange(nI)] = True
    ax.imshow(~M, cmap="gray", interpolation="nearest")
    ax.set_title(f"factor L, {'pose' if nm == 'natural' else nm} order\n{ordI[nm]['sym']} blocks, "
                 f"{ordI[nm]['t'] * 1e3:.0f} ms", fontsize=9)
for ax in axs:
    ax.set_xticks([]); ax.set_yticks([])
R.fig(f, "fillin")

# Schur complement patterns
f, axs = plt.subplots(1, 3, figsize=(10, 3.3))
for ax, (t, m) in zip(axs, (("KITTI 00, keep the last 100", mw), ("KITTI 00, keep every 10th", ms),
                             ("M3500, keep the last 500", mm))):
    nk = m["nk"]
    dd = m["Hk"].shape[0] // nk
    M = np.abs(m["Hk"]).reshape(nk, dd, nk, dd).max((1, 3)) > 1e-12 * np.abs(m["Hk"]).max()
    ax.imshow(~M, cmap="gray", interpolation="nearest")
    ax.set_title(f"{t}\n{m['before']} blocks before, {m['got']} after", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
R.fig(f, "schur")

# gauge
f, ax = plt.subplots(figsize=(6, 3.2))
ax.semilogy(np.arange(1, 21), sA[::-1][:20], "o-", color=C[0], ms=4, label="SE(3), KITTI 00, nothing fixed")
ax.semilogy(np.arange(1, 21), sI[::-1][:20], "s--", color=C[1], ms=4, label="SE(2), intel (500 poses)")
ax.axhline(1e-8, color="#999999", lw=0.8, ls=":")
ax.text(20, 2e-8, "$10^{-8}$ of the largest", ha="right", color=REF)
ax.set_xlabel("singular value, counted from the smallest")
ax.set_ylabel(r"$\sigma_i\,/\,\sigma_{\max}$")
ax.set_xticks([1, 3, 6, 10, 15, 20])
ax.legend()
R.fig(f, "gauge")

# iSAM2 per step
f, axs = plt.subplots(1, 2, figsize=(11, 3.4))
axs[0].loglog(ks[~is_loop & (ks > 0)], ra["t"][~is_loop & (ks > 0)] * 1e3, ".", color=C[0], ms=1.5, alpha=0.5,
              label="iSAM2 step")
axs[0].loglog(ks[is_loop], ra["t"][is_loop] * 1e3, "x", color=C[1], ms=4, label="iSAM2 step with a loop closure")
axs[0].loglog(bk_, [ra["batch"][k] * 1e3 for k in bk_], "s-", color=REF, ms=4, label="batch LM, warm start")
axs[0].loglog(bk_, [ra["lin"][k] * 1e3 for k in bk_], "^--", color=C[2], ms=4, label="one batch linearise and eliminate")
axs[0].set_xlabel("step (frame)")
axs[0].set_ylabel("time per step (ms)")
axs[0].legend(fontsize=7, loc="upper left")
axs[1].semilogy(ks[1:], np.maximum(ra["reelim"][1:], 1), ".", color=C[0], ms=1.5, alpha=0.5)
axs[1].semilogy(ks[is_loop], ra["reelim"][is_loop], "x", color=C[1], ms=4)
axs[1].set_xlabel("step (frame)")
axs[1].set_ylabel("variables re-eliminated")
R.fig(f, "isam2")

# fixed lag
f, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
err = lambda P_: np.linalg.norm(P_ - XtB[:, :3, 3], axis=1)
axs[0].plot(err(X0B[:, :3, 3]), color="#bbbbbb", lw=5, label="dead reckoning")
axs[0].plot(err(ra["online"]), color=C[0], lw=1.6, label="iSAM2, the full smoother")
axs[0].plot(err(fl[1000]["online"]), color=C[2], lw=1.6, ls="-.", label="fixed lag, 1000 frames")
axs[0].plot(err(fl[100]["online"]), color=C[1], lw=1.4, ls="--", label="fixed lag, 100 frames")
axs[0].set_ylabel("online position error (m)")
kc = sorted(cov_at)
for src, col, ls, lw in ((ra["cov"], C[0], "-", 1.6), (fl[1000]["cov"], C[2], "-.", 1.6), (fl[100]["cov"], C[1], "--", 1.4)):
    axs[1].plot(kc, [sig(src[k]) for k in kc], color=col, ls=ls, lw=lw)
axs[1].set_ylabel(r"position $\sigma$ of the newest pose (m)")
for ax in axs:
    ax.plot(sorted(loop_at), np.full(len(loop_at), -0.035), "|", color=REF, ms=7, clip_on=False, transform=ax.get_xaxis_transform(),
            label="loop closures")
    ax.set_xlabel("frame", labelpad=2); ax.set_ylim(0, None); ax.tick_params(axis="x", pad=9)
f.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
R.fig(f, "fixedlag")

# interactive data: the factor of intel's information matrix in each order, 12 poses per cell
cs = int(np.ceil(nI / 144))
nc = int(np.ceil(nI / cs))
cells = {}
for nm, v in ordI.items():
    M = np.zeros((nc, nc), bool)
    M[v["pattern"][:, 0] // cs, v["pattern"][:, 1] // cs] = True
    M[np.arange(nc), np.arange(nc)] = True
    cells[nm] = dict(bits="".join("1" if x else "0" for x in M.ravel()), fill=int(v["sym"]), ms=round(v["t"] * 1e3, 1),
                     nnz=int(v["nnz"]))
Hc = np.zeros((nc, nc), bool)
r_, c_ = np.nonzero(Hb)
Hc[r_ // cs, c_ // cs] = True
R.data("ordering", {"n": nc, "poses_per_cell": cs, "poses": nI, "dense": nI * (nI - 1) // 2, "orders": cells,
                    "H": "".join("1" if x else "0" for x in np.tril(Hc).ravel())})
R["run_min"] = f"{(time.time() - t_start) / 60:.1f}"
R.write()
