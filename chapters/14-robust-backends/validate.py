"""Chapter 14 lab: false loop closures injected at known rates into three pose graphs (KITTI 00, intel, M3500), and
nine back ends that try to survive them: least squares, Huber, Cauchy and Geman-McClure on the loop closures, dynamic
covariance scaling, switchable constraints, GNC with Geman-McClure and with truncated least squares, and pairwise
consistency maximisation followed by least squares.

Criteria, written before the first run (2026-12-17). A design probe (scratch ch14-probe/p1 to p3) timed every method
once on intel at 30 % random outliers before this script existed. It saw GM, DCS and SC end within 3 cm of the
outlier-free optimum and both GNC variants end 1.8 m and 15 m from it, and it found intel's loop information
underconfident (mean chi2 of a true loop at the optimum 0.03, against 3 for a calibrated one). P2's ratios and
threshold were chosen from Yang et al.'s claim before the probe and were not changed after it; no other threshold below
uses a probe number.

Answerability, before building (A0).
- Rejection precision and recall are counts against labels this script injects, so they are exact for each draw. Their
  resolution is one loop closure: on KITTI 00 (82 true loop closures, 13 in the smoke cut) the 1 % row injects a single
  false one (n_out = max(1, round(r n_in / (1 - r)))), so its recall is 0 or 1; intel (785) and M3500 (1954) get 8 and
  20 at 1 %.
- Deviation from the outlier-free optimum X* (RMS position difference, pose 0 held in both): a method that keeps every
  true loop closure at full weight and drops every false one returns X* to solver tolerance (1e-6 in the inner solves);
  DCS, SC and GM also scale down true closures whose chi2 exceeds Phi, which moves the answer by an amount the 0 % row
  measures. One accepted false loop closure moves poses by metres (chapter 05: one false closure on KITTI 00). The two
  outcomes are two orders of magnitude apart, so one draw decides "holds or breaks" at 0.1 (metres; the benchmark units)
  with no statistical doubt. Three seeds per point cannot resolve a break rate: 0/3 against 1/3 is the finest step. The
  curves show where a method starts to break, not how often.
- Initialisation is a paired design: the same graph and draw, two or three starts; the difference is exact per draw.
  One draw per dataset and policy at 10 % shows the direction for each method, not a rate.
- M2: if the first-order covariance of the PCM cycle is right, 1 % of true pairs exceed the 99 % gate whatever the
  data. 20 draws of the KITTI graph give 20 x 3321 pairs (1560 in the smoke cut), a binomial standard error of 0.04 %
  (0.25 %); pairs that share a loop closure are correlated, which inflates it. A covariance wrong by 30 % in scale puts
  the rate at 0.13 % or 4.5 %, outside the band [0.5, 2] %, so M2 can detect that much and not less.
- G1, G2 run GTSAM and slamkit on the same cost (SE(3), residual Log, GTSAM's Jacobian through exact=False);
  differences come only from solver tolerances (1e-10 and tighter), so 1e-4 m and 1e-5 m leave a wide margin.
- P1 to P4 test published claims on a setup that differs from the authors' (start, file version, local solver in GNC
  where Yang et al. use SE-Sync). A failure says the claim does not carry over to this setup; the initialisation study
  separates the start's share.

Data. KITTI 00: opt.kitti_pose_graph(T, stride 10, spacing 1, seed 0): odometry and loop closures are the ground-truth
relative poses times Exp(n), sigma 0.05 m and 0.002 rad per keyframe for odometry, 0.1 m and 0.005 rad for loop
closures between keyframes at least 50 apart and within 5 m (chapter 05's model; no visual or lidar front end).
intel and manhattan (M3500): the SE-Sync repository files of chapter 13, sha256 checked; loop closures are the edges with
j != i + 1. Start of every method: dead reckoning, the odometry composed from pose 0. X*: Levenberg-Marquardt on the
clean graph from the file's vertices (intel) or dead reckoning (manhattan, KITTI).
False loop closures: robust.inject, policies 'random' and 'group' (groups of 20 consistent closures), whitening of a
random true loop closure, ratios 1, 5, 10, 20, 30, 40, 50, 70 % of all loop closures, seeds 0, 1, 2.
Methods (all act on loop closures only; odometry is trusted): L2; Huber and Cauchy with k = c = sqrt(chi2_d(0.95));
GM with c^2 = Phi = 1 (the switch-eliminated SC cost); DCS with Phi = 1 [Agarwal et al., pdf p. 4]; SC with Xi = 1
[Sünderhauf and Protzel, pdf p. 4]; GNC-GM and GNC-TLS with c^2 = chi2_d(0.99) (GTSAM's default), mu step 1.4, warm
starts as in the paper; PCM with gate chi2_d(0.99) and the greedy clique, then least squares on the accepted set.
Rejected: chi2 at the final estimate above chi2_d(0.99) (every method but PCM; each kernel's weight falls monotonically
with chi2, so this is a threshold on the final weight); for PCM, not in the clique.

Checks.
  K1 slamkit's Huber, Cauchy, Geman-McClure and DCS weights equal GTSAM 4.2's mEstimator weights within 1e-12 relative
     on u from 1e-3 to 1e3
  K2 KITTI, 10 % random, seed 0: switchable constraints started at the GM (c^2 = Phi) answer with s = Phi / (Phi + chi2)
     stay there: poses within 1e-6 m, s^2 equal to the GM weights within 1e-6 (the duality, a hand derivation)
  G1 KITTI, 10 % random, seed 0, from dead reckoning: slamkit GNC-TLS in GTSAM's form (warm=False, exact=False) and
     GTSAM 4.2's GncLMOptimizer (TLS, odometry and prior known inliers) accept the same loop closures (weight > 0.5) and
     their poses agree within 1e-4 m
  G2 the same graph: GTSAM's LevenbergMarquardtOptimizer with DCS(Phi = 1) robust noise models on the loop closures,
     started at slamkit's DCS answer (exact=False), moves no pose by more than 1e-5 m
  M1 every KITTI consistency graph of the sweep: the greedy clique has the size of networkx's exact maximum clique
  M2 KITTI, no false loop closures, 20 noise draws (seeds 1 to 20): the fraction of true pairs whose PCM statistic
     exceeds chi2_6(0.99) lies in [0.5, 2] %
  P1 [Sünderhauf and Protzel, pdf p. 4, Table II] SC on M3500, random, every seed at every ratio up to 30 % (at most
     the run's own count of false closures is printed): deviation from X* at most 0.1
  P2 [Yang et al., pdf p. 6, on Fig. 4a] GNC-TLS on intel, random, every seed at every ratio up to 40 %: deviation at
     most 0.1
  P3 [Agarwal et al., pdf p. 4] DCS on intel, random and group, every seed at every ratio: deviation at most 0.1
  P4 [Handbook, pdf p. 98] PCM on KITTI, random, every seed at every ratio: no false loop closure accepted

Changes after the first smoke run (2026-12-17), none to a check or threshold; ledger.md has the tests behind them.
- Runtime: every solve but GNC's inner ones is capped at 1000 iterations (was 300; 62 smoke solves hit 300, one run to
  convergence moved by nothing that matters) and stops at a step of 1e-6 (was 1e-10). 28 worker processes instead of
  12; the GNC run for the video and M2b run in the pool beside the sweep. GNC's inner solves were loosened for a
  second smoke run (1e-4 or 20 iterations) and changed one GNC-TLS outcome on intel (ledger.md); they are back at 1e-6
  and 100 iterations.
- Declared subset: the full run uses the first 1500 of M3500's 3500 poses. At full size one sweep point took 525 s
  (10 %, all methods), which puts the sweep over an hour. The smoke cut stays at 1000.
- Post hoc: M2b (M2 over 400 draws); P1b; dev0, the distance from the same method's answer without false loop
  closures, from the same start.

Replacement registered after the owner's ruling of 2026-12-20 (written that day before its first run). P1 is retired:
its reference X* is not SC's answer even without false closures (ledger.md). P2 is recorded as a finding about intel
(its loop information is about 90 times underconfident); P1b and P3 stay open.
  P1r SC on M3500 (the same 1500-pose cut), random false closures at 1, 5, 10, 20 and 30 %, held-out draws seeds 3, 4
     and 5 (seeds 0 to 2 showed the failure), from dead reckoning. In every case: (a) rejection recall 1, every false
     closure above the 99 % gate at the answer (Sünderhauf and Protzel's claim, pdf p. 4; an exact count); (b) the
     answer's distance from SC's own answer on the clean graph from the same start at most the floor d0, the distance
     between SC's clean answers from dead reckoning and from X* (rule 2: how far the reference itself moves with the
     start alone, measured in the same run); (c) the number of true closures rejected within the floor t0 of the
     clean run's count, t0 the difference between the clean counts from the two starts. Three draws per ratio decide
     "holds" per case, not a rate (A0 above)
Smoke (--smoke): KITTI 00 cut to its first 2500 frames (250 keyframes), intel to its first 600 poses, M3500 to its
first 1000; seed 0 only for the sweep (SEEDS) and seed 3 only for P1r (P1R_SEEDS); ratios, policies, methods,
the 400 M2b draws and every check unchanged. Smoke pass: every check passes and the run
raises no warning.
Run: python chapters/14-robust-backends/validate.py [--smoke]
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import hashlib
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.stats import chi2
import gtsam

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamkit import datasets, graph, lie, opt, robust

warnings.simplefilter("always")
R = Results(__file__)
t_start = time.time()
G2O = Path(os.environ["SLAM_EXTRA"]) / "g2o"
SHA = {"intel": "3e0724c048e0ba524be9dd268a8b78e19a2497043143584cbb61310638b15c4b",
       "manhattan": "6ae8d30971720c1af24a00c4b2dd5c5ddafbbbe488bfc771145c47decbffb248"}
NAMES = ["kitti", "intel", "manhattan"]
CUT = {"kitti": 2500, "intel": 600, "manhattan": 1000}
FULL_CUT = {"manhattan": 1500}                            # declared subset of the full run (runtime), see the docstring
RATIOS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]
SEEDS = [0] if SMOKE else [0, 1, 2]
P1R_SEEDS = [3] if SMOKE else [3, 4, 5]                   # held-out draws for P1r (docstring)
POLICIES = ["random", "group"]
METHODS = ["L2", "Huber", "Cauchy", "GM", "DCS", "SC", "GNC-GM", "GNC-TLS", "PCM"]
RESTART = "GNC-TLS restart"                               # GTSAM's form, in the initialisation study only
PHI, OK_DEV = 1.0, 0.1
mkey = lambda m: m.lower().replace("-", "").replace(" ", "_")
P6 = lie.GTSAM_PERM
WARN = []


def _show(message, category, filename, lineno, file=None, line=None):
    WARN.append(f"main {Path(filename).name}:{lineno}: {category.__name__}: {message}")
    print(f"WARNING {Path(filename).name}:{lineno}: {category.__name__}: {message}", flush=True)


warnings.showwarning = _show


def nanmed(v):
    v = np.asarray(v, float)
    return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan


def note_warnings(wl, where):
    for w in wl:
        WARN.append(f"{where}: {w.category.__name__}: {w.message}")


# ================= data =================
def load(name):
    if name == "kitti":
        T = datasets.kitti_poses("00")
        T = T[:CUT[name]] if SMOKE else T
        GK = opt.kitti_pose_graph(T, stride=10, spacing=1, seed=0)
        G, n, fac, X0, start = lie.SE3, len(GK["X"]), GK["factors"], GK["X0"], GK["X0"]
        Xgt = GK["X"]
    else:
        f = G2O / f"{name}.g2o"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == SHA[name], f"{f}: sha256 differs from SOURCE.yaml"
        g = graph.read_g2o(f)
        G, n, fac = g["G"], g["n"], g["factors"]
        if SMOKE or name in FULL_CUT:
            n = CUT[name] if SMOKE else FULL_CUT[name]
            fac = [q for q in fac if q[1] < n and q[0] < n]
        X0 = graph.odometry_chain(G, n, fac)
        start = g["X0"][:n] if g["X0"] is not None else X0
        Xgt = None
    odo = sorted((q for q in fac if q[1] == q[0] + 1), key=lambda q: q[0])
    loops = [q for q in fac if q[1] != q[0] + 1]
    assert [q[0] for q in odo] == list(range(n - 1)), f"{name}: odometry is not one chain"
    Codo = np.array([np.linalg.inv(q[3].T @ q[3]) for q in odo])
    pg = graph.PoseGraph(G, n, odo + loops, fixed=[0])
    Xs, h = opt.solve(pg, start, max_iter=300)
    c = robust.chi2(pg, Xs)
    return dict(name=name, G=G, n=n, odo=odo, loops=loops, X0=X0, Xs=Xs, Xfile=start if name == "intel" else None,
                Xgt=Xgt, Codo=Codo, S=robust.odometry_prefix(G, X0, Codo), c2=chi2.ppf(0.99, G.dim),
                k95=np.sqrt(chi2.ppf(0.95, G.dim)), Xref=Xgt if Xgt is not None else Xs, xs_it=len(h["cost"]) - 1,
                xs_conv=h["converged"], chi2_loop=c[len(odo):], chi2_odo=c[:len(odo)])


with warnings.catch_warnings(record=True) as wl:
    D = {nm: load(nm) for nm in NAMES}
note_warnings(wl, "load")
for nm, d in D.items():
    key = nm[:5]
    R[f"{key}_n"], R[f"{key}_loops"], R[f"{key}_xs_it"] = d["n"], len(d["loops"]), d["xs_it"]
    R[f"{key}_chi2_loop"] = f"{d['chi2_loop'].mean():.2g}"
    R[f"{key}_chi2_loop_gate"] = f"{100 * np.mean(d['chi2_loop'] > d['c2']):.1f}"
    print(f"{nm}: {d['n']} poses, {len(d['loops'])} loop closures; X* in {d['xs_it']} LM iterations "
          f"(converged {d['xs_conv']}); true loop chi2 at X*: mean {d['chi2_loop'].mean():.3g} "
          f"(dof {d['G'].dim}), {100 * np.mean(d['chi2_loop'] > d['c2']):.1f} % above the 99 % gate", flush=True)
if D["kitti"]["Xgt"] is not None:
    dk = D["kitti"]
    R["kitti_xs_ate"] = f"{np.sqrt(np.mean(np.sum((dk['Xs'][:, :3, 3] - dk['Xgt'][:, :3, 3]) ** 2, 1))):.2f}"
    R["kitti_dr_ate"] = f"{np.sqrt(np.mean(np.sum((dk['X0'][:, :3, 3] - dk['Xgt'][:, :3, 3]) ** 2, 1))):.1f}"


def n_out(nin, r):
    return 0 if r == 0 else max(1, int(round(nin * r / (1 - r))))


def make(d, policy, ratio, seed):
    rng = np.random.default_rng([seed, NAMES.index(d["name"]), POLICIES.index(policy), int(round(ratio * 1000))])
    bad = robust.inject(d["G"], d["Xref"], n_out(len(d["loops"]), ratio), policy, rng, [q[3] for q in d["loops"]])
    allf = d["odo"] + d["loops"] + bad
    return allf, np.r_[np.zeros(len(d["loops"]), bool), np.ones(len(bad), bool)]


def dev(d, X):
    k = d["G"].dim // 3 + 1
    return float(np.sqrt(np.mean(np.sum((X[:, :k, k] - d["Xs"][:, :k, k]) ** 2, 1))))


def solve_method(d, m, allf, start, exact=True):
    """One back end on graph allf from start. Returns X, the rejected mask over the loop closures, extras."""
    G, n, no = d["G"], d["n"], len(d["odo"])
    pg = graph.PoseGraph(G, n, allf, fixed=[0], exact=exact)
    loop = np.r_[np.zeros(no, bool), np.ones(len(allf) - no, bool)]
    kw, extra = dict(max_iter=1000, dx_tol=1e-6), {}
    kern = {"Huber": opt.huber(d["k95"]), "Cauchy": opt.cauchy(d["k95"]), "GM": opt.geman_mcclure(np.sqrt(PHI)),
            "DCS": robust.dcs(PHI)}
    if m == "L2":
        X, h = opt.solve(pg, start, **kw)
    elif m in kern:
        X, h = opt.solve(pg, start, kernel=robust.on_loops(kern[m], loop), **kw)
    elif m == "SC":
        (X, s), h = opt.solve(robust.Switchable(pg, loop, PHI), (start, np.ones(loop.sum())), **kw)
        extra["s"] = s
    elif m.startswith("GNC"):
        X, w, h = robust.gnc(pg, start, loop, d["c2"], loss="gm" if m == "GNC-GM" else "tls", warm=m != RESTART,
                             dx_tol=1e-6)
        extra["outer"] = len(h["mu"])
        h = dict(converged=True, cost=[0] * (len(h["mu"]) + 1))
    elif m == "PCM":
        acc, Q = robust.pcm(G, d["X0"], d["Codo"], allf[no:], S=d["S"])
        keep = d["odo"] + [q for q, a in zip(allf[no:], acc) if a]
        X, h = opt.solve(graph.PoseGraph(G, n, keep, fixed=[0]), start, **kw)
        extra["Q"] = Q
        return X, ~acc, dict(extra, it=len(h["cost"]) - 1, conv=h["converged"])
    rej = robust.chi2(pg, X)[no:] > d["c2"]
    return X, rej, dict(extra, it=len(h["cost"]) - 1, conv=h["converged"])


def score(d, X, rej, is_out):
    p, r = robust.precision_recall(rej, is_out)
    out = dict(dev=dev(d, X), prec=p, rec=r, true_rej=int(np.sum(rej & ~is_out)), false_acc=int(np.sum(~rej & is_out)))
    if d["Xgt"] is not None:
        out["ate"] = float(np.sqrt(np.mean(np.sum((X[:, :3, 3] - d["Xgt"][:, :3, 3]) ** 2, 1))))
    return out


def job(args):
    name, policy, ratio, seed, start_kind, methods = args
    d = D[name]
    with warnings.catch_warnings(record=True) as wl:
        allf, is_out = make(d, policy, ratio, seed)
        start = {"dr": d["X0"], "opt": d["Xs"], "file": d["Xfile"]}[start_kind]
        res, Xs, P, clique = {}, {}, {}, None
        k = d["G"].dim // 3 + 1
        for m in methods:
            t0 = time.perf_counter()
            X, rej, ex = solve_method(d, m, allf, start)
            res[m] = dict(score(d, X, rej, is_out), t=time.perf_counter() - t0, it=ex["it"], conv=ex["conv"],
                          outer=ex.get("outer"))
            P[m] = X[:, :k, k].astype(np.float32)
            if name == "kitti" and seed == 0 and start_kind == "dr":
                Xs[m] = (X[:, [0, 2], 3], rej)
            if m == "PCM" and name == "kitti":
                A = ex["Q"] <= d["c2"]
                np.fill_diagonal(A, False)
                exact = len(nx.max_weight_clique(nx.from_numpy_array(A.astype(np.int8)), weight=None)[0])
                clique = (int(np.sum(~rej)), exact)
    loops_ij = [(q[0], q[1]) for q in allf[len(d["odo"]):]]
    return dict(key=args[:5], res=res, X=Xs, P=P, clique=clique, is_out=is_out, loops=loops_ij,
                warn=[f"{w.category.__name__}: {w.message}" for w in wl])


# ================= K1: weights against GTSAM =================
u = np.logspace(-3, 3, 61)
mE = gtsam.noiseModel.mEstimator
k1 = []
for K, Gk in ((opt.huber(2.5), mE.Huber.Create(2.5)), (opt.cauchy(2.5), mE.Cauchy.Create(2.5)),
              (opt.geman_mcclure(1.0), mE.GemanMcClure.Create(1.0)), (robust.dcs(PHI), mE.DCS.Create(PHI))):
    gw = np.array([Gk.weight(x) for x in u])
    k1.append((K.name, float(np.max(np.abs(K.weight(u) - gw) / gw))))
R.check("K1 slamkit's kernel weights equal GTSAM's mEstimators", all(e <= 1e-12 for _, e in k1),
        "; ".join(f"{k} {e:.0e}" for k, e in k1))


# ================= the failure shown: one false loop closure on KITTI 00 =================
print(f"[{time.time() - t_start:.0f} s] the fold", flush=True)
dk = D["kitti"]
fi, fj = dk["n"] // 5, 3 * dk["n"] // 5
fold_f = dk["odo"] + dk["loops"] + [(fi, fj, np.eye(4), dk["loops"][0][3])]
fold_out = np.r_[np.zeros(len(dk["loops"]), bool), True]
fold = {}
with warnings.catch_warnings(record=True) as wl:
    for m in METHODS:
        X, rej, _ = solve_method(dk, m, fold_f, dk["X0"])
        fold[m] = dict(X=X, rej=rej, **score(dk, X, rej, fold_out))
        print(f"  fold {m:8s} dev {fold[m]['dev']:8.3f} m, false loop rejected {bool(rej[-1])}, "
              f"true loops rejected {fold[m]['true_rej']}", flush=True)
note_warnings(wl, "fold")
R["fold_i"], R["fold_j"] = fi, fj
R["fold_d_m"] = f"{np.linalg.norm(dk['Xref'][fi, :3, 3] - dk['Xref'][fj, :3, 3]):.0f}"
for m in METHODS:
    R[f"fold_dev_{mkey(m)}"] = f"{fold[m]['dev']:.2g}"
    R[f"fold_trej_{mkey(m)}"] = fold[m]["true_rej"]
    R[f"fold_rej_{mkey(m)}"] = "yes" if fold[m]["rej"][-1] else "no"


# ================= K2, G1, G2 on KITTI at 10 % random, seed 0 =================
print(f"[{time.time() - t_start:.0f} s] K2, G1, G2", flush=True)
allf10, out10 = make(dk, "random", 0.1, 0)
no, nK = len(dk["odo"]), dk["n"]
loop10 = np.r_[np.zeros(no, bool), np.ones(len(allf10) - no, bool)]
with warnings.catch_warnings(record=True) as wl:
    pg10 = graph.PoseGraph(lie.SE3, nK, allf10, fixed=[0])
    gmK = robust.on_loops(opt.geman_mcclure(np.sqrt(PHI)), loop10)
    Xgm, hgm = opt.solve(pg10, dk["X0"], kernel=gmK, max_iter=5000, g_tol=1e-9, dx_tol=1e-12)
    c_gm = robust.chi2(pg10, Xgm)[no:]
    (Xsc, ssc), hsc = opt.solve(robust.Switchable(pg10, loop10, PHI), (Xgm, PHI / (PHI + c_gm)), max_iter=200,
                                g_tol=1e-9, dx_tol=1e-12)
note_warnings(wl, "K2")
k2_dp = float(np.abs(Xsc[:, :3, 3] - Xgm[:, :3, 3]).max())
k2_dw = float(np.abs(ssc ** 2 - opt.geman_mcclure(np.sqrt(PHI)).weight(np.sqrt(c_gm))).max())
R.check("K2 switchable constraints rest at the Geman-McClure answer", k2_dp <= 1e-6 and k2_dw <= 1e-6,
        f"poses {k2_dp:.1e} m, s^2 against GM weights {k2_dw:.1e} (GM: {len(hgm['cost']) - 1} iterations, "
        f"converged {hgm['converged']})")
R["k2_dp"], R["k2_dw"], R["k2_gm_it"] = f"{k2_dp:.0e}", f"{k2_dw:.0e}", len(hgm["cost"]) - 1


def gtsam_graph(allf, X0, robust_loops=None):
    gr = gtsam.NonlinearFactorGraph()
    for k, (i, j, Z, L) in enumerate(allf):
        nm = gtsam.noiseModel.Gaussian.Covariance(P6 @ np.linalg.inv(L.T @ L) @ P6.T)
        if robust_loops is not None and k >= no:
            nm = gtsam.noiseModel.Robust.Create(robust_loops, nm)
        gr.add(gtsam.BetweenFactorPose3(i, j, gtsam.Pose3(Z), nm))
    gr.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(X0[0]), gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 1e-3))))
    return gr


def gvalues(X):
    v = gtsam.Values()
    for k, T in enumerate(X):
        v.insert(k, gtsam.Pose3(T))
    return v


def from_values(v, n):
    return np.array([v.atPose3(k).matrix() for k in range(n)])


def tight_lm():
    p = gtsam.LevenbergMarquardtParams()
    p.setRelativeErrorTol(1e-14); p.setAbsoluteErrorTol(1e-14); p.setMaxIterations(500)
    return p


with warnings.catch_warnings(record=True) as wl:
    pge = graph.PoseGraph(lie.SE3, nK, allf10, fixed=[0], exact=False)
    Xg1, wg1, hg1 = robust.gnc(pge, dk["X0"], loop10, dk["c2"], loss="tls", warm=False, max_iter=500, g_tol=1e-10,
                               dx_tol=1e-12)
    gp = gtsam.GncLMParams(tight_lm())
    gp.setLossType(gtsam.GncLossType.TLS)
    gp.setKnownInliers(list(range(no)) + [len(allf10)])
    gopt = gtsam.GncLMOptimizer(gtsam_graph(allf10, dk["X0"]), gvalues(dk["X0"]), gp)
    Xg1t = from_values(gopt.optimize(), nK)
    wg1t = np.array(gopt.getWeights())[no:len(allf10)]
note_warnings(wl, "G1")
g1_same = bool(np.array_equal(wg1[no:] > 0.5, wg1t > 0.5))
g1_dp = float(np.abs(Xg1[:, :3, 3] - Xg1t[:, :3, 3]).max())
R.check("G1 slamkit GNC-TLS in GTSAM's form equals GTSAM's GncLMOptimizer", g1_same and g1_dp <= 1e-4,
        f"accepted sets {'equal' if g1_same else 'differ'} ({int(np.sum(wg1[no:] > 0.5))} and {int(np.sum(wg1t > 0.5))} "
        f"of {len(allf10) - no}), poses {g1_dp:.1e} m; slamkit {len(hg1['mu'])} outer iterations")
R["g1_dp"], R["g1_outer"], R["g1_acc"] = f"{g1_dp:.0e}", len(hg1["mu"]), int(np.sum(wg1t > 0.5))
R["g1_dev"] = f"{dev(dk, Xg1t):.2g}"

with warnings.catch_warnings(record=True) as wl:
    Xd2, hd2 = opt.solve(pge, dk["X0"], kernel=robust.on_loops(robust.dcs(PHI), loop10), max_iter=2000, g_tol=1e-9,
                         dx_tol=1e-12)
    Xd2t = from_values(gtsam.LevenbergMarquardtOptimizer(gtsam_graph(allf10, Xd2, mE.DCS.Create(PHI)), gvalues(Xd2),
                                                         tight_lm()).optimize(), nK)
note_warnings(wl, "G2")
g2_dp = float(np.abs(Xd2t[:, :3, 3] - Xd2[:, :3, 3]).max())
R.check("G2 GTSAM with DCS noise models stays at slamkit's DCS answer", g2_dp <= 1e-5,
        f"largest move {g2_dp:.1e} m (slamkit {len(hd2['cost']) - 1} iterations, converged {hd2['converged']})")
R["g2_dp"] = f"{g2_dp:.0e}"


# ================= M2: calibration of the PCM gate =================
print(f"[{time.time() - t_start:.0f} s] M2", flush=True)
Tk = datasets.kitti_poses("00")
Tk = Tk[:CUT["kitti"]] if SMOKE else Tk
qs_true = []
with warnings.catch_warnings(record=True) as wl:
    for s in range(1, 21):
        GKs = opt.kitti_pose_graph(Tk, stride=10, spacing=1, seed=s)
        lo = [q for q in GKs["factors"] if q[1] != q[0] + 1]
        Q = robust.pcm(lie.SE3, GKs["X0"], GKs["cov_odo"], lo)[1]
        qs_true.append(Q[np.triu_indices(len(lo), 1)])
note_warnings(wl, "M2")
qs_true = np.concatenate(qs_true)
m2 = float(np.mean(qs_true > chi2.ppf(0.99, 6)))
R.check("M2 1 % of true pairs fail the 99 % PCM gate", 0.005 <= m2 <= 0.02,
        f"{100 * m2:.2f} % of {len(qs_true)} pairs (band 0.5 to 2 %); mean statistic {qs_true.mean():.2f} (6 expected)")
R["m2_pct"], R["m2_pairs"], R["m2_mean"] = f"{100 * m2:.2f}", len(qs_true), f"{qs_true.mean():.2f}"


# ================= the sweep =================
print(f"[{time.time() - t_start:.0f} s] sweep", flush=True)
jobs = []
for nm in ("manhattan", "intel", "kitti"):
    for pol in POLICIES:
        for r in RATIOS:
            for s in SEEDS:
                jobs.append((nm, pol, r, s, "dr", METHODS + ([RESTART] if (r == 0.1 and s == 0) else [])))
    jobs.append((nm, "random", 0.0, 0, "dr", METHODS + [RESTART]))
    for st in ["opt"] + (["file"] if nm == "intel" else []):
        jobs.append((nm, "random", 0.0, 0, st, METHODS + [RESTART]))
        for pol in POLICIES:
            jobs.append((nm, pol, 0.1, 0, st, METHODS + [RESTART]))
for r in RATIOS:                                          # P1r (registered after the owner's ruling of 2026-12-20)
    if r <= 0.3:
        jobs += [("manhattan", "random", r, s, "dr", ["SC"]) for s in P1R_SEEDS]
jobs.sort(key=lambda j: (NAMES[::-1].index(j[0]), -j[2]))    # slowest first: M3500, then intel, high ratios first
def video_job(_):
    """GNC-TLS on M3500, 20 % random, seed 0, from dead reckoning, every outer iteration kept (the video)."""
    dm = D["manhattan"]
    allm, _o = make(dm, "random", 0.2, 0)
    loopm = np.r_[np.zeros(len(dm["odo"]), bool), np.ones(len(allm) - len(dm["odo"]), bool)]
    with warnings.catch_warnings(record=True) as wl:
        X, w, h = robust.gnc(graph.PoseGraph(dm["G"], dm["n"], allm, fixed=[0]), dm["X0"], loopm, dm["c2"], loss="tls",
                             keep=True, dx_tol=1e-6)
    return X, w, h, [f"{x.category.__name__}: {x.message}" for x in wl]


def m2b_job(seed):
    """M2b (post hoc): M2's statistic for one more noise draw of the KITTI graph (seeds 1000 and up)."""
    GKs = opt.kitti_pose_graph(Tk, stride=10, spacing=1, seed=seed)
    lo = [q for q in GKs["factors"] if q[1] != q[0] + 1]
    Q = robust.pcm(lie.SE3, GKs["X0"], GKs["cov_odo"], lo)[1]
    return Q[np.triu_indices(len(lo), 1)]


with Pool(min(28, os.cpu_count())) as pool:
    vid = pool.apply_async(video_job, (0,))
    m2b = pool.map_async(m2b_job, range(1000, 1400))
    out = []
    for k, o in enumerate(pool.imap_unordered(job, jobs)):
        out.append(o)
        if (k + 1) % 20 == 0 or k + 1 == len(jobs):
            print(f"  {k + 1}/{len(jobs)} jobs, {time.time() - t_start:.0f} s", flush=True)
    vid.wait()
for o in out:
    for w in o["warn"]:
        WARN.append(f"{o['key']}: {w}")
RES = {o["key"]: o for o in out}


def get(nm, pol, r, s, st, m, f):
    return RES[(nm, pol, r, s, st)]["res"][m][f]


# M2b (post hoc): the same criterion as M2 over 400 draws, against the 20 that M2 uses (ledger.md: M2's own fraction
# has a spread of about 0.7 % at 20 draws, because the pairs within one draw share the odometry noise)
qb = np.stack(m2b.get())
m2b_ = float(np.mean(qb > chi2.ppf(0.99, 6)))
blk = 100 * np.mean(qb.reshape(20, -1) > chi2.ppf(0.99, 6), axis=1)
R.check("M2b (post hoc) M2 over 400 noise draws", 0.005 <= m2b_ <= 0.02,
        f"{100 * m2b_:.2f} % of {qb.size} pairs (band 0.5 to 2 %); mean statistic {qb.mean():.2f} (6 expected); M2's "
        f"20-draw fraction over 20 blocks: mean {blk.mean():.2f} %, spread {blk.std():.2f} %, {int(np.sum(blk < 0.5))} of "
        f"20 below 0.5 %")
R["m2b_pct"], R["m2b_mean"], R["m2b_pairs"] = f"{100 * m2b_:.2f}", f"{qb.mean():.2f}", qb.size
R["m2b_blk_sd"], R["m2b_blk_low"] = f"{blk.std():.2f}", int(np.sum(blk < 0.5))

# M1
cl = [(o["key"], *o["clique"]) for o in out if o["clique"] is not None]
bad_cl = [c for c in cl if c[1] != c[2]]
R.check("M1 the greedy clique has the exact maximum size", not bad_cl,
        f"{len(cl)} KITTI consistency graphs, " + ("all equal" if not bad_cl else f"differ: {bad_cl[:5]}"))
# P1 to P4
p1 = [(r, s, get("manhattan", "random", r, s, "dr", "SC", "dev")) for r in RATIOS if r <= 0.3 for s in SEEDS]
R.check("P1 switchable constraints hold on M3500 with random false loops up to 30 %", all(v <= OK_DEV for *_, v in p1),
        f"largest deviation {max(v for *_, v in p1):.2g}; above 0.1: {[(r, s) for r, s, v in p1 if v > OK_DEV]}")
p2 = [(r, s, get("intel", "random", r, s, "dr", "GNC-TLS", "dev")) for r in RATIOS if r <= 0.4 for s in SEEDS]
R.check("P2 GNC-TLS holds on intel with random false loops up to 40 %", all(v <= OK_DEV for *_, v in p2),
        f"largest deviation {max(v for *_, v in p2):.2g}; above 0.1: {[(r, s) for r, s, v in p2 if v > OK_DEV]}")
p3 = [(pol, r, s, get("intel", pol, r, s, "dr", "DCS", "dev")) for pol in POLICIES for r in RATIOS for s in SEEDS]
R.check("P3 DCS holds on intel at every ratio and policy", all(v <= OK_DEV for *_, v in p3),
        f"largest deviation {max(v for *_, v in p3):.2g}; above 0.1: {[(p, r, s) for p, r, s, v in p3 if v > OK_DEV]}")
p4 = [(r, s, get("kitti", "random", r, s, "dr", "PCM", "false_acc")) for r in RATIOS for s in SEEDS]
R.check("P4 PCM accepts no random false loop closure on KITTI 00", all(v == 0 for *_, v in p4),
        f"false closures accepted: {sum(v for *_, v in p4)} in {len(p4)} graphs")
# post hoc (after the smoke run): distance from the same method's own answer on the same graph without false loop
# closures, from the same start. It separates what the false closures do from what the kernel does to true ones.
for o in out:
    nm_, st_ = o["key"][0], o["key"][4]
    P0 = RES[(nm_, "random", 0.0, 0, st_)]["P"]
    for m, v in o["res"].items():
        v["dev0"] = float(np.sqrt(np.mean(np.sum((o["P"][m].astype(float) - P0[m]) ** 2, 1))))
p1b = [(r, s, get("manhattan", "random", r, s, "dr", "SC", "dev0")) for r in RATIOS if r <= 0.3 for s in SEEDS]
R.check("P1b (post hoc) switchable constraints on M3500 stay at their own answer without false loops, up to 30 %",
        all(v <= OK_DEV for *_, v in p1b),
        f"largest distance {max(v for *_, v in p1b):.2g}; above 0.1: {[(r, s) for r, s, v in p1b if v > OK_DEV]}")
R["p1b_max"] = f"{max(x[-1] for x in p1b):.2g}"
# P1r (registered after the owner's ruling of 2026-12-20): the reference is SC's own clean answer, and the floor is how
# far that answer moves with the start alone (dead reckoning against X*, the same clean graph)
c_dr, c_op = RES[("manhattan", "random", 0.0, 0, "dr")], RES[("manhattan", "random", 0.0, 0, "opt")]
p1r_dfloor = float(np.sqrt(np.mean(np.sum((c_dr["P"]["SC"].astype(float) - c_op["P"]["SC"]) ** 2, 1))))
p1r_tr0 = c_dr["res"]["SC"]["true_rej"]
p1r_tfloor = abs(p1r_tr0 - c_op["res"]["SC"]["true_rej"])
p1r = [(r, s, get("manhattan", "random", r, s, "dr", "SC", "rec"), get("manhattan", "random", r, s, "dr", "SC", "dev0"),
        get("manhattan", "random", r, s, "dr", "SC", "true_rej")) for r in RATIOS if r <= 0.3 for s in P1R_SEEDS]
p1r_bad = [(r, s) for r, s, rec, d0, tr in p1r if not (rec == 1 and d0 <= p1r_dfloor and abs(tr - p1r_tr0) <= p1r_tfloor)]
R.check("P1r (registered after the owner's ruling of 2026-12-20) switchable constraints on M3500 against their own "
        "clean answer: every false closure rejected, within the start's spread", not p1r_bad,
        f"seeds {P1R_SEEDS}, ratios 1 to 30 %: recall {min(x[2] for x in p1r):.3f} to {max(x[2] for x in p1r):.3f}; "
        f"distance from the clean answer up to {max(x[3] for x in p1r):.2g} (floor {p1r_dfloor:.2g}); true closures "
        f"rejected {min(x[4] for x in p1r)} to {max(x[4] for x in p1r)} against {p1r_tr0} clean (floor +-{p1r_tfloor}); "
        f"failing: {p1r_bad}")
R["p1r_dfloor"], R["p1r_tfloor"], R["p1r_tr0"] = f"{p1r_dfloor:.2g}", p1r_tfloor, p1r_tr0
R["p1r_dmax"], R["p1r_recmin"], R["p1r_nbad"] = f"{max(x[3] for x in p1r):.2g}", f"{min(x[2] for x in p1r):.3f}", len(p1r_bad)
R["p1r_trmin"], R["p1r_trmax"] = min(x[4] for x in p1r), max(x[4] for x in p1r)
R["p1_min"] = f"{min(x[-1] for x in p1):.2g}"
R["p3_fail"] = sum(v > OK_DEV for *_, v in p3)
R["p3_n"] = len(p3)
R["p1_max"], R["p2_max"], R["p3_max"] = (f"{max(x[-1] for x in p):.2g}" for p in (p1, p2, p3))
R["p2_fail"] = sum(v > OK_DEV for *_, v in p2)
R["p2_n"] = len(p2)

# summaries for the text: break ratio, the 0 % row, the initialisation study, time
for nm in NAMES:
    k = nm[:5]
    for pol in POLICIES:
        for m in METHODS:
            brk = next((r for r in RATIOS if any(get(nm, pol, r, s, "dr", m, "dev") > OK_DEV for s in SEEDS)), None)
            R[f"brk_{k}_{pol}_{mkey(m)}"] = "holds" if brk is None else f"{round(100 * brk)} %"
            R[f"d10_{k}_{pol}_{mkey(m)}"] = f"{np.median([get(nm, pol, 0.1, s, 'dr', m, 'dev') for s in SEEDS]):.2g}"
            brk0 = next((r for r in RATIOS if any(get(nm, pol, r, s, "dr", m, "dev0") > OK_DEV for s in SEEDS)), None)
            R[f"brk0_{k}_{pol}_{mkey(m)}"] = "holds" if brk0 is None else f"{round(100 * brk0)} %"
            R[f"d50_{k}_{pol}_{mkey(m)}"] = f"{np.median([get(nm, pol, 0.5, s, 'dr', m, 'dev') for s in SEEDS]):.2g}"
    for m in METHODS + [RESTART]:
        R[f"z_dev_{k}_{mkey(m)}"] = f"{get(nm, 'random', 0.0, 0, 'dr', m, 'dev'):.2g}"
        R[f"z_trej_{k}_{mkey(m)}"] = get(nm, "random", 0.0, 0, "dr", m, "true_rej")
        R[f"zo_trej_{k}_{mkey(m)}"] = get(nm, "random", 0.0, 0, "opt", m, "true_rej")
        for st in ["dr", "opt"] + (["file"] if nm == "intel" else []):
            for pol in POLICIES:
                R[f"init_{k}_{pol}_{st}_{mkey(m)}"] = f"{get(nm, pol, 0.1, 0, st, m, 'dev'):.2g}"
    for m in METHODS:
        R[f"t_{k}_{mkey(m)}"] = f"{np.median([get(nm, p, r, s, 'dr', m, 't') for p in POLICIES for r in RATIOS for s in SEEDS]):.2g}"
    R[f"nout1_{k}"] = n_out(len(D[nm]["loops"]), 0.01)
    R[f"nout70_{k}"] = n_out(len(D[nm]["loops"]), 0.7)
conv_bad = [(o["key"], m) for o in out for m, v in o["res"].items() if not v["conv"] and v["it"] >= 1000]
R["p1r_unconverged"] = sum(k[3] in P1R_SEEDS for k, _ in conv_bad)            # P1r's own solves, kept apart
conv_bad = [c for c in conv_bad if c[0][3] not in P1R_SEEDS]
R["n_unconverged"] = len(conv_bad)
print(f"solves stopped at the iteration cap: {len(conv_bad)} (e.g. {conv_bad[:4]})")


# ================= figures =================
print(f"[{time.time() - t_start:.0f} s] figures", flush=True)
STY = {"L2": (REF, "-", "o"), "Huber": (C[1], "--", "v"), "Cauchy": (C[1], ":", "^"), "GM": (C[3], "-.", "D"),
       "DCS": (C[0], "--", "s"), "SC": (C[0], ":", "P"), "GNC-GM": (C[2], "-.", "X"), "GNC-TLS": (C[2], "-", "*"),
       "PCM": ("#7a4fa0", "-", "h"), RESTART: ("#999999", "--", "x")}

# kernels: rho and weight, on the scale of a 3-dof block (intel, M3500)
f, axs = plt.subplots(1, 3, figsize=(13, 3.6))
uu = np.linspace(0, 6, 600)
k3, c3 = np.sqrt(chi2.ppf(0.95, 3)), chi2.ppf(0.99, 3)
kern = [("L2", opt.L2), ("Huber", opt.huber(k3)), ("Cauchy", opt.cauchy(k3)), ("GM", opt.geman_mcclure(1.0)),
        ("DCS", robust.dcs(1.0)), ("TLS", opt.Kernel("TLS", lambda x: 0.5 * np.minimum(x * x, c3),
                                                     lambda x: (x * x <= c3) * 1.0))]
lab_rho = {"L2": (3.6, 9.3), "Huber": (5.0, 8.6), "Cauchy": (6.05, None), "GM": (6.05, None), "DCS": (6.05, None),
           "TLS": (6.05, None)}
lab_w = {"L2": (5.0, 1.04), "Huber": (4.6, 0.66), "Cauchy": (3.6, 0.43), "GM": (0.68, 0.5), "DCS": (1.5, 0.5),
         "TLS": (3.45, 0.85)}
for nm, K in kern:
    col, ls, _ = STY.get(nm, STY["GNC-TLS"])
    axs[0].plot(uu, K.rho(uu), color=col, ls=ls, lw=1.4)
    axs[1].plot(uu, K.weight(uu), color=col, ls=ls, lw=1.4)
    x, y = lab_rho[nm]
    axs[0].text(x, float(K.rho(6.0)) if y is None else y, nm, fontsize=8, va="center", color=col)
    axs[1].text(*lab_w[nm], nm, fontsize=8, color=col)
axs[0].set_ylim(0, 10); axs[0].set_xlim(0, 7)
axs[0].set_xlabel("u, Mahalanobis norm of the residual"); axs[0].set_ylabel("rho(u)")
axs[1].set_xlabel("u"); axs[1].set_ylabel("IRLS weight w(u)")
axs[1].set_title(f"k = c = {k3:.2f}; GM c = 1; DCS Phi = 1", fontsize=9)
for mu, ls in ((0.1, ":"), (1.0, "--"), (10.0, "-")):
    axs[2].plot(uu, robust.gnc_weights(uu ** 2, mu, c3, "tls"), color=STY["GNC-TLS"][0], ls=ls, lw=1.4)
    axs[2].text(*{0.1: (1.25, 0.62), 1.0: (4.1, 0.45), 10.0: (3.65, 0.85)}[mu], f"TLS, mu = {mu:g}", fontsize=8,
                color=STY["GNC-TLS"][0])
for mu, ls in ((100.0, ":"), (1.0, "-")):
    axs[2].plot(uu, robust.gnc_weights(uu ** 2, mu, c3, "gm"), color="#888888", ls=ls, lw=1.0)
axs[2].text(0.3, 0.12, "GM, mu = 1", fontsize=8, color="#666666")
axs[2].text(4.2, 1.02, "GM, mu = 100", fontsize=8, color="#666666")
axs[2].set_xlabel("u"); axs[2].set_ylabel("GNC weight")
axs[2].set_title(f"GNC weights, c^2 = chi2_3(0.99) = {c3:.1f}", fontsize=9)
for ax in axs[1:]:
    ax.axvline(np.sqrt(c3), color="#999999", lw=0.8, ls=":")
R.fig(f, "kernels")

# the fold
f, axs = plt.subplots(3, 3, figsize=(10.5, 10))
gt = dk["Xref"]
for ax, m in zip(axs.ravel(), METHODS):
    X = fold[m]["X"]
    ax.plot(gt[:, 0, 3], gt[:, 2, 3], color="#bbbbbb", lw=2.5, label="ground truth")
    ax.plot(X[:, 0, 3], X[:, 2, 3], color=STY[m][0], lw=1.0, label=m)
    ax.plot(X[[fi, fj], 0, 3], X[[fi, fj], 2, 3], color="#d62728", lw=2.2, ls="--" if fold[m]["rej"][-1] else "-")
    ax.set_title(f"{m}: {fold[m]['dev']:.2g} m from X*\n{fold[m]['true_rej']} of {len(dk['loops'])} true closures "
                 f"above the gate", fontsize=8)
    ax.set_aspect("equal", "datalim"); ax.tick_params(labelsize=7)
axs[0, 0].legend(fontsize=7, loc="lower left")
for ax in axs[2]:
    ax.set_xlabel("x (m)", fontsize=8)
for ax in axs[:, 0]:
    ax.set_ylabel("z (m)", fontsize=8)
R.fig(f, "fold")

# the curves, one figure per policy
summary = {}
for pol in POLICIES:
    f, axs = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
    for c_, nm in enumerate(NAMES):
        for m in METHODS:
            col, ls, mk = STY[m]
            dv = [np.median([get(nm, pol, r, s, "dr", m, "dev") for s in SEEDS]) for r in RATIOS]
            pr = [nanmed([get(nm, pol, r, s, "dr", m, "prec") for s in SEEDS]) for r in RATIOS]
            rc = [nanmed([get(nm, pol, r, s, "dr", m, "rec") for s in SEEDS]) for r in RATIOS]
            summary.setdefault(nm, {}).setdefault(pol, {})[m] = dict(dev=dv, prec=pr, rec=rc)
            x = 100 * np.array(RATIOS)
            axs[0, c_].semilogy(x, np.maximum(dv, 1e-6), color=col, ls=ls, marker=mk, ms=4, lw=1.1, label=m)
            axs[1, c_].plot(x, pr, color=col, ls=ls, marker=mk, ms=4, lw=1.1)
            axs[2, c_].plot(x, rc, color=col, ls=ls, marker=mk, ms=4, lw=1.1)
        axs[0, c_].axhline(OK_DEV, color="#999999", lw=0.8, ls=":")
        axs[0, c_].set_title({"kitti": "KITTI 00", "intel": "intel", "manhattan": "M3500"}[nm])
        axs[2, c_].set_xlabel("false loop closures (% of all loop closures)")
        axs[2, c_].set_xscale("log"); axs[2, c_].set_xticks([1, 5, 10, 20, 50, 70]); axs[2, c_].set_xticklabels(["1", "5", "10", "20", "50", "70"])
    axs[0, 0].set_ylabel("deviation from X* (RMS, m)"); axs[1, 0].set_ylabel("rejection precision")
    axs[2, 0].set_ylabel("rejection recall")
    for ax in axs[1:].ravel():
        ax.set_ylim(-0.03, 1.03)
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    f.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=9, fontsize=8, frameon=False)
    R.fig(f, f"curves_{pol}")

# initialisation
f, axs = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
ml = METHODS + [RESTART]
for row, pol in enumerate(POLICIES):
    for ax, nm in zip(axs[row], NAMES):
        for y, m in enumerate(ml):
            for st, mk, dy, col in (("dr", "o", -0.22, C[0]), ("opt", "s", 0.0, C[1]), ("file", "^", 0.22, C[2])):
                if st == "file" and nm != "intel":
                    continue
                v = max(get(nm, pol, 0.1, 0, st, m, "dev"), 1e-6)
                ax.plot(v, y + dy, mk, ms=5, color=col, mfc=col if st == "dr" else "white")
        ax.axvline(OK_DEV, color="#999999", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_xlim(5e-7, 3e2)
        ax.set_title(f"{ {'kitti': 'KITTI 00', 'intel': 'intel', 'manhattan': 'M3500'}[nm]}, 10 % {pol}", fontsize=9)
        if row == 1:
            ax.set_xlabel("distance from X* (m)")
    axs[row, 0].set_yticks(range(len(ml))); axs[row, 0].set_yticklabels(ml, fontsize=8)
axs[0, 0].invert_yaxis()
hs = [axs[0, 0].plot([], [], mk, color=col, mfc=col if st == "dr" else "white", label=lb)[0]
      for st, mk, col, lb in (("dr", "o", C[0], "from dead reckoning"), ("opt", "s", C[1], "from X*"),
                              ("file", "^", C[2], "from the file's vertices (intel only)"))]
f.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8, frameon=False)
R.fig(f, "init")

# PCM: consistency graph and the calibration of its gate
allg, outg = make(dk, "group", 0.3, 0)
_, Qg = robust.pcm(lie.SE3, dk["X0"], dk["Codo"], allg[no:], S=dk["S"])
f, axs = plt.subplots(1, 2, figsize=(10, 4.2))
axs[0].imshow(Qg <= dk["c2"], cmap="Greys", interpolation="nearest")
nt = int(np.sum(~outg))
for a in (axs[0].axhline, axs[0].axvline):
    a(nt - 0.5, color="#d62728", lw=0.8)
axs[0].set_title(f"consistency graph, KITTI 00, 30 % grouped\n{nt} true closures, then {len(outg) - nt} false", fontsize=9)
axs[0].set_xticks([]); axs[0].set_yticks([])
qq = np.linspace(0, 40, 400)
axs[1].hist(np.minimum(qs_true, 40), bins=80, density=True, color="#bbbbbb", label="true pairs, 20 draws")
axs[1].plot(qq, chi2.pdf(qq, 6), color=REF, lw=1.4, label="chi-square, 6 dof")
axs[1].axvline(chi2.ppf(0.99, 6), color="#d62728", ls="--", lw=1.0)
axs[1].text(chi2.ppf(0.99, 6) + 0.5, 0.1, "99 % gate", color="#d62728", fontsize=8)
axs[1].set_xlabel("PCM statistic of a pair of loop closures"); axs[1].legend(fontsize=8)
R.fig(f, "pcm")

# GNC's continuation on M3500, 20 % random, seed 0: figure and video
print(f"[{time.time() - t_start:.0f} s] GNC continuation", flush=True)
dm = D["manhattan"]
allm, outm = make(dm, "random", 0.2, 0)
nom = len(dm["odo"])
Xgm_, wgm_, hgn, wl = vid.get()
for w in wl:
    WARN.append(f"GNC video: {w}")
R["gv_outer"], R["gv_mu0"], R["gv_dev"] = len(hgn["mu"]), f"{hgn['mu'][0]:.1e}", f"{dev(dm, Xgm_):.2g}"
R["gv_false_acc"] = int(np.sum((wgm_[nom:] > 0.5) & outm))
R["gv_true_rej"] = int(np.sum((wgm_[nom:] <= 0.5) & ~outm))
f, axs = plt.subplots(1, 2, figsize=(10, 3.4))
it = np.arange(1, len(hgn["mu"]) + 1)
axs[0].semilogy(it, hgn["mu"], color=REF, marker="o", ms=3)
axs[0].set_xlabel("outer iteration"); axs[0].set_ylabel("mu (large: truncated least squares)")
tw = [int(np.sum((w[nom:] > 0.5) & ~outm)) for w in hgn["w"][1:]]
fw = [int(np.sum((w[nom:] > 0.5) & outm)) for w in hgn["w"][1:]]
axs[1].plot(it, tw, color=C[0], marker="s", ms=3, label=f"true closures kept (of {int(np.sum(~outm))})")
axs[1].plot(it, fw, color=C[1], ls="--", marker="^", ms=3, label=f"false closures kept (of {int(np.sum(outm))})")
axs[1].set_xlabel("outer iteration"); axs[1].set_ylabel("loop closures with weight > 0.5"); axs[1].legend(fontsize=8)
R.fig(f, "gnc")

from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
fig, ax = plt.subplots(figsize=(6, 6))
writer = FFMpegWriter(fps=3, bitrate=900)
I_, J_ = np.array([q[0] for q in allm[nom:]]), np.array([q[1] for q in allm[nom:]])
with writer.saving(fig, str(R.out("media") / "gnc.mp4"), dpi=100):
    for k, (X, w) in enumerate(zip(hgn["X"], hgn["w"])):
        ax.clear()
        P = X[:, :2, 2]
        wl_ = w[nom:]
        segs = np.stack([P[I_], P[J_]], 1)
        ax.add_collection(LineCollection(segs[wl_ > 0.5], colors=np.where(outm[wl_ > 0.5], "#d62728", "#9ecae1"), lw=0.4))
        ax.plot(P[:, 0], P[:, 1], color=REF, lw=0.6)
        ax.set_aspect("equal", "datalim"); ax.autoscale_view()
        ax.set_title(("least squares, every closure at weight 1" if k == 0 else
                      f"outer iteration {k}, mu = {hgn['mu'][k - 1]:.2g}") +
                     f"\nkept: {int(np.sum((wl_ > 0.5) & ~outm))} true (blue), {int(np.sum((wl_ > 0.5) & outm))} false (red)",
                     fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        writer.grab_frame()
plt.close(fig)
R["gv_mb"] = f"{(R.dir / 'media' / 'gnc.mp4').stat().st_size / 1e6:.1f}"

# interactive data: KITTI 00, seed 0, every policy, ratio and method
traj = {}
for pol in POLICIES:
    for ri, r in enumerate(RATIOS):
        o = RES[("kitti", pol, r, 0, "dr")]
        traj[f"{pol}|{ri}"] = dict(loops=[[int(i), int(j), int(b)] for (i, j), b in zip(o["loops"], o["is_out"])],
                                   m={m: dict(xy=np.round(o["X"][m][0] * 10).astype(int).ravel().tolist(),
                                              rej=o["X"][m][1].astype(int).tolist(),
                                              dev=round(o["res"][m]["dev"], 3),
                                              prec=None if np.isnan(o["res"][m]["prec"]) else round(o["res"][m]["prec"], 3),
                                              rec=None if np.isnan(o["res"][m]["rec"]) else round(o["res"][m]["rec"], 3))
                                      for m in METHODS})
R.data("robust", dict(ratios=RATIOS, methods=METHODS, policies=POLICIES,
                      gt=np.round(dk["Xref"][:, [0, 2], 3] * 10).astype(int).ravel().tolist(), traj=traj,
                      curves={nm: {pol: {m: {k: [None if not np.isfinite(x) else round(float(x), 4) for x in v]
                                             for k, v in summary[nm][pol][m].items()} for m in METHODS}
                                   for pol in POLICIES} for nm in NAMES}))

# exercise.py's measurement: intel, 20 % group, seed 0, from dead reckoning, DCS and GNC-TLS
di = D["intel"]
alle, oute = make(di, "group", 0.2, 0)
for m in ("DCS", "GNC-TLS"):
    X, rej, _ = solve_method(di, m, alle, di["X0"])
    sc_ = score(di, X, rej, oute)
    R[f"ex_{mkey(m)}_prec"], R[f"ex_{mkey(m)}_rec"] = f"{sc_['prec']:.4f}", f"{sc_['rec']:.4f}"
    R[f"ex_{mkey(m)}_dev"] = f"{sc_['dev']:.4f}"

print(f"warnings during the run: {len(WARN)}")
for w in WARN[:20]:
    print("  WARNING", w)
R["n_warnings"] = len(WARN)
R["run_min"] = f"{(time.time() - t_start) / 60:.1f}"
R.write()
