"""Chapter 33 lab: local minima of pose-graph optimisation, chordal initialisation, the certificate of global
optimality, the noise level at which the semidefinite relaxation stops being tight, and how accurate the optimum is.

Criteria, written before the first run (2026-12-17). A design probe before this script existed ran the certificate on
parking-garage and intel, LM from random, odometry and chordal starts on the four benchmarks, the cube at six noise
levels, a 3-pose toy, and GTSAM's Shonan certificate at garage's odometry rotations (scratch ch33-probe/p1 to p9). The
thresholds below come from the solvers' precision, the published values and GTSAM's documented tolerance, not from
those numbers, except where a line says so.

Answerability, before building (A0).
- The certificate is a sign test on lam_min, the smallest eigenvalue of S~ (eq-certify-S). At an exact optimum
  lam_min = 0 (S~ annihilates the rotations); its numerical floor is the eigensolver's backward error, about
  eps ||S|| (2e-16 times lambda_max(M) = 400 to 6000 here, so 1e-13 to 1e-12), plus the candidate's distance from a
  critical point, which Newton (eq-certify-newton) takes to rounding. The threshold eta = 1e-9 lambda_max(M) sits
  three to four decades above that floor. The probe saw |lam_min| <= 4e-13 at certified optima (floor) and the
  first non-zero eigenvalue at 4.6e-4 (garage, 1e-6 of lambda_max) and 5.5e-2 (intel): both resolve against eta. A
  wrong minimum or a non-tight relaxation is resolved when lam_min < -eta; a relaxation whose gap is smaller than
  d n eta in cost (eq-certify-gap; 2e-6 relative on the cube) is not.
- SE-Sync prints its optima to four digits [@rosen2019sesync, pdf p. 24, Table 1]: half a unit in the last digit is
  3e-4 (sphere) and 4e-4 (garage) relative. A local minimum that close to the optimum is not detected by that
  comparison; the certificate resolves far smaller differences.
- The tightness threshold: SE-Sync's cube experiment [@rosen2019sesync, pdf pp. 20 to 22, Fig. 2a] plots the mean
  relative suboptimality bound of 50 realizations against RMS angular error; the curve is indistinguishable from 0 at
  the plot's 1e-3 scale up to about 12 deg, and reaches about 1e-2 at 20 deg (read off the figure, so to a factor of
  about 2). Ten realizations per level give a mean whose scatter the probe put at under 10 % at 20 deg. The check
  bands below are a factor of 5 either side of the read value, because our cube path, orientations and realizations
  differ from theirs.
- The CRLB: N = 200 Monte Carlo runs give a mean NEES of a 3-dof pose whose 99 % band under efficiency is
  [chi2_0.005(600), chi2_0.995(600)] / 600 = [0.86, 1.16]: an estimator up to 15 % from efficient is not resolved.

Data. g2o: intel, manhattan, sphere2500, parking-garage, sha256 checked as in chapter 13 ($SLAM_EXTRA/g2o). SE-Sync's
objective and weights throughout (graph.sync_weights, graph.SyncProblem). Starts: odometry composed from the identity
(graph.odometry_chain), chordal (eq-certify-chordal), random (uniform rotations, seed 0); translations optimal for
the start's rotations (eq-certify-t). Local solver: opt.solve LM on graph.SyncProblem (at most 300 iterations), then
certify.newton to a critical point. Cube: certify.cube(10, 0.1, kappa, 75), kappa = 3 / (2 sigma^2) for RMS angle
sigma (1 / (2 kappa) per axis, three axes; until 2026-12-22 it was 1 / (2 sigma^2), with a generator sqrt(3) too
quiet: ledger.md), 10 realizations per level. Toy: 3 poses on a 3-4-5 triangle, all three edges, measurement noise 0.05 rad and
0.05 m, weights claiming 0.6 rad and 0.05 m.

Checks.
  T1 toy: the global minimum by brute force (720 x 720 grid of the two free headings, translations eliminated, best
     cell polished by Newton) equals the lowest cost that GN (opt.solve, method gn) reaches from 36 starts, within
     1e-9 relative, and no grid cell is below it
  T2 toy: the certificate passes at the brute-force global minimum and fails at every other local minimum the grid
     finds (lam_min < -eta)
  B1 chordal start, LM then Newton: SE-Sync's objective equals the published optimum within half a unit of the last
     digit: sphere |F - 1687| <= 0.5, garage |F - 1.263| <= 0.0005
  C1 the certificate passes at the chordal answer on every benchmark (lam_min >= -eta)
  C2 on every benchmark and start, the certificate's decision agrees with the cost: a candidate whose F exceeds the
     chordal answer's by more than 1e-6 relative fails, a candidate within 1e-9 relative passes
  C3 LAPACK (scipy.linalg.eigh) on the dense reduced certificate, formed explicitly, gives the same d + 2 smallest
     eigenvalues as certify.min_eigenvalue, within 1e-10 lambda_max(M), on intel and garage at the chordal answer
     and on intel at the random-start answer
  G1 chordal rotations equal GTSAM's InitializePose3.computeOrientationsChordal on sphere2500 and garage, given the
     same weights (GTSAM weighs an edge by the first entry of its whitened unit vector), within 1e-8 rad
  S1 GTSAM's ShonanAveraging3 on garage's rotations: its D - Q equals slamfoundry's connection Laplacian within 1e-12
     of the largest entry, and its computeMinEigenValue at garage's odometry rotations equals
     certify.min_eigenvalue (rotation-only) within 1e-4, the Lanczos tolerance in ShonanAveraging.cpp
  K1 cube: the mean relative suboptimality bound of SE-Sync's estimate (staircase optimum, rounded by Algorithm 2,
     translations by eq-certify-t, no refinement), (F(R^) - p_SDP) / p_SDP, is <= 1e-4 at every level <= 10 deg and
     between 2e-3 and 5e-2 at 20 deg
  K2 cube: every staircase ends with a passing certificate (the p_SDP used in K1 is a certified optimum of the
     relaxation)
  H0 intel, rotations known: the translation block of the Fisher information equals the weighted graph Laplacian
     (networkx, weights tau) kron I_2 [@carlone2026handbook, pdf p. 193, eq. 6.52], within 1e-12 relative
  H1 intel, 200 Monte Carlo draws of SE-Sync's generative model around its certified optimum, each solved by Newton
     from the truth: the mean NEES of the pose farthest from pose 0 under the CRLB (J^T J at the truth) divided by 3
     lies in [0.86, 1.16]
  Added after smoke run 2 failed K1 and H1 (ledger.md), labelled post hoc:
  K1b K1's bands applied to the rounded estimate refined by Newton
  H1b H1 with kappa and tau multiplied by 100 (noise sigma / 10, CRLB / 100)
  Registered 2026-12-20 after the decision of 2026-12-20 (K1 retired: SE-Sync does not publish how its cube's
  loop closures are generated, and the neighbour density moves the 20 deg gap by 2.5 orders, ledger.md), before any
  of its held-out instances was run:
  K1r the reference is this book's own cube generator, fully specified above (certify.cube(10, 0.1, kappa, 75):
     loop-closure candidates among the 6 face neighbours, p_LC = 0.1), measured on K1's realizations (seeds
     1000 deg + k, k = 0..9). Held out: ten new realizations per level, seeds 1000 deg + k, k = 10..19, never run
     before; only the chordal start and the staircase are run on them (the gap uses nothing else). Statistic: K1's,
     the mean relative gap of the rounded, unrefined estimate. Test: at each level, the two-sided exact permutation
     test of the difference of means between the reference and held-out sets (all C(20, 10) = 184756 splits); the
     check passes when no level rejects at 0.01 / L (Bonferroni over the L levels run: 8 full, 2 smoke) and every
     held-out staircase ends certified (the premise that p_SDP is the relaxation's optimum, as K2). The bound
     is the permutation distribution itself, so it is set by the measured spread of the gaps, not by a guessed band.
     Answerability: the smallest attainable two-sided p is 2 / 184756 = 1.1e-5, below 0.01 / 8; at 20 deg the
     per-instance gaps of the reference span 4.4e-2 to 4.8e-1 (ledger.md), so a shift of the mean by a factor of
     about 3 is resolved and a factor of 2 may not be; the density change that K1 met (a factor of 460) is. Levels
     where every gap in both sets is 0 (the relaxation exact) give p = 1. The check itself is tested before the run
     on a known pass (two samples from one distribution) and a known fail (the same with one shifted by 10 sd).
     (registered after the decision of 2026-12-20)
  Registered 2026-12-22 with the corrected 3D Langevin sampler, before any run with it:
  K0 the cube's noise is what its weights claim: at the lowest noise level of the run, the mean over the ten
     realizations of p_SDP / (6 m - 6 (n - 1)) lies in [0.95, 1.05]. By hand: kappa ||R - I||_F^2 = 2 kappa theta^2 has
     mean 3 per edge, tau |t|^2 has mean 3, and the optimum absorbs 6 per free pose. Ten realizations of about 1040
     degrees of freedom scatter by sqrt(2 / 10400) = 1.4 %; the old generator gives 0.57 (ledger.md)

Smoke (--smoke): the toy, intel and parking-garage only, the cube at 8 and 20 deg (ten realizations each), the Monte
Carlo unchanged. Every check is evaluated on what the smoke run has.
Run: python chapters/33-certificates/validate.py [--smoke]
"""
import os
import hashlib
import sys
import time
import multiprocessing as mp
from pathlib import Path
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.stats import chi2
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import graph, lie, opt, certify as cf

G2O = Path(os.environ["SLAM_EXTRA"]) / "g2o"
SHA = {"intel": "3e0724c048e0ba524be9dd268a8b78e19a2497043143584cbb61310638b15c4b",
       "manhattan": "6ae8d30971720c1af24a00c4b2dd5c5ddafbbbe488bfc771145c47decbffb248",
       "sphere2500": "104ab57593394f24351d9f692f3b923f8b98fff1eb638c64356cf5049e06cf3c",
       "parking-garage": "3ac0a31bfb601d7455d451e2546655cb5dececf51a7823f57c8a7e0fe1ca6527"}
BENCH = ["intel", "parking-garage"] if SMOKE else ["intel", "manhattan", "sphere2500", "parking-garage"]
FSTAR = {"sphere2500": (1687.0, 0.5), "parking-garage": (1.263, 0.0005)}     # SE-Sync Table 1, pdf p. 24
LEVELS = [8.0, 20.0] if SMOKE else [4.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
NREAL, NMC = 10, 200
STARTS = ["odometry", "chordal", "random"]
WORKERS = int(os.environ.get("SLAM_PROCS", min(28, os.cpu_count() or 4)))


# ================= helpers =================
def factors_of(e):
    d = e["d"]
    Z = np.zeros((len(e["I"]), d + 1, d + 1))
    Z[:, :d, :d], Z[:, :d, d], Z[:, d, d] = e["R"], e["t"], 1.0
    return [(int(i), int(j), z, None) for i, j, z in zip(e["I"], e["J"], Z)]


def lam_max(M):
    return float(eigsh(M, k=1, which="LA", return_eigenvectors=False)[0])


def random_rotations(n, d, seed):
    rng = np.random.default_rng(seed)
    if d == 2:
        th = rng.uniform(-np.pi, np.pi, n)
        R = graph._rot2(th)
    else:
        q = rng.standard_normal((n, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        from slamfoundry.pose import quat_to_R
        R = np.array([quat_to_R(v) for v in q])
    return np.swapaxes(R[0], 0, 1)[None] @ R                 # pose 0 at the identity


def start_rotations(e, kind, seed=0):
    d, n = e["d"], e["n"]
    if kind == "chordal":
        return cf.chordal_rotations(e)
    if kind == "odometry":
        G = graph.SE2 if d == 2 else lie.SE3
        return graph.odometry_chain(G, n, factors_of(e))[:, :d, :d]
    return random_rotations(n, d, seed)


def it_to_converge(costs, rel=1e-6):
    c = np.asarray(costs)
    return int(np.argmax(c <= c[-1] * (1 + rel) + 1e-300))


def local_solve(e, M, R0, max_iter=300):
    """LM on SE-Sync's objective from rotations R0 (translations optimal), then Newton to a critical point."""
    n, d = e["n"], e["d"]
    spb = graph.SyncProblem(factors_of(e), e["kappa"], e["tau"], d)
    Y0 = cf.from_rotations(M, R0, n)
    X, h = opt.solve(spb, cf.unstack(Y0, n), method="lm", g_tol=0, max_iter=max_iter)
    Y1 = cf.from_rotations(M, X[:, :d, :d], n)
    x, hn = cf.newton(e, M, (Y1[:, :n].T.copy(), X[:, :d, :d].copy()), g_abs=1e-10 * lam_max(M))
    Y = cf.optimal_translations(M, cf.LiftedSync(e, d).to_Y(x), n)
    return dict(F0=cf.cost(M, Y0), F_lm=cf.cost(M, Y1), it=it_to_converge(h["cost"]), lm_iter=len(h["cost"]) - 1,
                newton=hn["steps"], Y=Y, F=cf.cost(M, Y))


def worker_init():
    threadpool_limits(1)


# ================= jobs run in worker processes =================
def bench_job(args):
    name, kind = args
    g = graph.read_g2o(G2O / f"{name}.g2o")
    d = 2 if g["G"].dim == 3 else 3
    e = cf.sync_edges(g["factors"], g["info"], d)
    M = cf.data_matrix(e)
    eta = 1e-9 * lam_max(M)
    t0 = time.time()
    R0 = start_rotations(e, kind)
    t_init = time.time() - t0
    out = local_solve(e, M, R0)
    c = cf.certify(M, out["Y"], e["n"], d, eta)
    out.update(name=name, kind=kind, lam=c["lam"], ok=c["ok"], gap=c["gap"], eta=eta, t=time.time() - t0,
               t_init=t_init, lmax=lam_max(M))
    return out


def cube_job(args):
    deg, k = args[:2]
    kinds = args[2] if len(args) > 2 else STARTS          # K1r's held-out instances run the chordal start only
    seed = int(1000 * deg) + k
    rng = np.random.default_rng(seed)
    X, e = cf.cube(10, 0.1, 3 / (2 * np.radians(deg) ** 2), 75, rng)
    n, d = e["n"], 3
    Rtrue = np.swapaxes(X[e["I"], :3, :3], 1, 2) @ X[e["J"], :3, :3]
    ang = np.linalg.norm(graph._log_so3_b(np.swapaxes(Rtrue, 1, 2) @ e["R"]), axis=1)
    M = cf.data_matrix(e)
    eta = 1e-9 * lam_max(M)
    res = dict(deg=deg, k=k, rms=float(np.degrees(np.sqrt(np.mean(ang ** 2)))), n=n, m=len(e["I"]))
    cand = {}
    for kind in kinds:
        o = local_solve(e, M, start_rotations(e, kind, seed))
        c = cf.certify(M, o["Y"], n, d, eta)
        cand[kind] = o["Y"]
        res[kind] = dict(F_lm=o["F_lm"], F=o["F"], it=o["it"], lam=float(c["lam"][0]), ok=c["ok"])
    c0 = cf.certify(M, cand["chordal"], n, d, eta)
    if c0["ok"]:
        res.update(p_sdp=c0["F"], rank=d, sdp_ok=True, F_round=c0["F"], stairs=[dict(r=d, F=c0["F"], lam=float(c0["lam"][0]))])
        Fr = c0["F"]
    else:
        Ys, cs, stairs = cf.staircase(e, M, cand["chordal"], eta)
        sv = np.linalg.svd(Ys[:, n:], compute_uv=False)
        R = cf.round_solution(Ys, n, d)
        Yr = cf.from_rotations(M, R, n)
        x, _ = cf.newton(e, M, (Yr[:, :n].T.copy(), R), g_abs=1e-10 * lam_max(M))
        cand["rounded"] = cf.optimal_translations(M, cf.LiftedSync(e, d).to_Y(x), n)
        Fr = cf.cost(M, cand["rounded"])
        res.update(p_sdp=cs["F"], rank=int(np.sum(sv > 1e-6 * sv[0])), sdp_ok=cs["ok"], F_round=cf.cost(M, Yr),
                   stairs=stairs, sv=sv.tolist())
    res["F_round_ref"] = Fr
    res["F_best"] = min([cf.cost(M, Y) for Y in cand.values()])
    for kind in kinds:
        res[kind]["success"] = bool(res[kind]["F"] <= res["F_best"] * (1 + 1e-9))
    res["gap_rel"] = (res["F_round"] - res["p_sdp"]) / res["p_sdp"]
    res["lam_chordal"] = float(c0["lam"][0])
    return res


def perm_p(a, b):
    """Two-sided exact permutation p-value of mean(b) - mean(a), over every split of the pooled sample."""
    from itertools import combinations
    x = np.r_[a, b]
    n, na = len(x), len(a)
    idx = np.array(list(combinations(range(n), na)))
    tot = x.sum()
    sa = x[idx].sum(1)
    d = (tot - sa) / (n - na) - sa / na
    d0 = np.mean(b) - np.mean(a)
    return float(np.mean(np.abs(d) >= abs(d0) - 1e-12 * max(1.0, abs(d0))))


def mc_job(args):
    k, e_truth, Xt = args
    rng = np.random.default_rng(10_000 + k)
    e = dict(e_truth)
    m, d, n = len(e["I"]), e["d"], e["n"]
    Rt = np.swapaxes(Xt[e["I"], :d, :d], 1, 2) @ Xt[e["J"], :d, :d]
    tt = np.einsum("mba,mb->ma", Xt[e["I"], :d, :d], Xt[e["J"], :d, d] - Xt[e["I"], :d, d])
    e["R"] = Rt @ cf.langevin(m, e["kappa"], d, rng)
    e["t"] = tt + rng.standard_normal((m, d)) / np.sqrt(e["tau"])[:, None]
    M = cf.data_matrix(e)
    x, _ = cf.newton(e, M, (Xt[:, :d, d].copy(), Xt[:, :d, :d].copy()), g_abs=1e-10 * lam_max(M))
    Y = cf.optimal_translations(M, cf.LiftedSync(e, d).to_Y(x), n)
    Xh = cf.unstack(Y, n)
    dth = np.arctan2(Xh[:, 1, 0], Xh[:, 0, 0]) - np.arctan2(Xt[:, 1, 0], Xt[:, 0, 0])
    dth = np.angle(np.exp(1j * dth))
    err = np.hstack([Xh[:, :d, d] - Xt[:, :d, d], dth[:, None]])     # per pose (dx, dy, dtheta), the SyncProblem tangent
    return err[1:].ravel()


# ================= the toy =================
def toy_edges(seed=0):
    rng = np.random.default_rng(seed)
    p = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0]])
    th = np.array([0.0, np.pi / 2, 1.25 * np.pi])
    I, J = np.array([0, 1, 2]), np.array([1, 2, 0])
    Rt = graph._rot2(th[J] - th[I] + rng.normal(0, 0.05, 3))
    tt = np.einsum("mba,mb->ma", graph._rot2(th[I]), p[J] - p[I]) + rng.normal(0, 0.05, (3, 2))
    return dict(I=I, J=J, R=Rt, t=tt, kappa=np.full(3, 1 / (2 * 0.6 ** 2)), tau=np.full(3, 1 / 0.05 ** 2), d=2, n=3)


def toy_F(Q, th1, th2):
    """Reduced cost tr(Q~ R^T R) on a grid of the two free headings (pose 0 at the identity)."""
    th = np.stack([np.zeros_like(th1), th1, th2], -1)
    R = graph._rot2(th)                                           # (..., 3, 2, 2)
    Rs = np.concatenate([R[..., i, :, :] for i in range(3)], axis=-1)   # (..., 2, 6)
    return np.einsum("...ai,ij,...aj->...", Rs, Q, Rs)


def main():
    R_ = Results(__file__)
    t_start = time.time()
    ctx = mp.get_context("fork")

    # ---------------- toy ----------------
    e = toy_edges()
    M = cf.data_matrix(e)
    Q = cf.dense_reduced(M.tocsc(), 3)                            # translations eliminated, no multipliers: Q~
    eta_t = 1e-9 * lam_max(M)
    N = 720
    g1 = np.linspace(-np.pi, np.pi, N, endpoint=False)
    A, B = np.meshgrid(g1, g1, indexing="ij")
    Fg = toy_F(Q, A, B)
    mins = np.ones_like(Fg, bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                mins &= Fg < np.roll(np.roll(Fg, dx, 0), dy, 1)
    cells = np.argwhere(mins)
    loc = []
    for a, b in cells:
        R0 = graph._rot2(np.array([0.0, g1[a], g1[b]]))
        x, _ = cf.newton(e, M, (np.zeros((3, 2)), R0), g_abs=1e-12 * lam_max(M))
        Y = cf.optimal_translations(M, cf.LiftedSync(e, 2).to_Y(x), 3)
        c = cf.certify(M, Y, 3, 2, eta_t)
        X = cf.unstack(Y, 3)
        loc.append(dict(F=c["F"], lam=float(c["lam"][0]), ok=c["ok"], th=np.arctan2(X[:, 1, 0], X[:, 0, 0]).tolist(), X=X))
    loc.sort(key=lambda z: z["F"])
    F_bf = loc[0]["F"]
    # GN from a 6 x 6 grid of starts
    spb = graph.SyncProblem(factors_of(e), e["kappa"], e["tau"], 2)
    gn_end, starts = [], []
    for a in np.linspace(-np.pi, np.pi, 6, endpoint=False) + 0.3:
        for b in np.linspace(-np.pi, np.pi, 6, endpoint=False) + 0.3:
            R0 = graph._rot2(np.array([0.0, a, b]))
            X0 = cf.unstack(cf.from_rotations(M, R0, 3), 3)
            Xg, h = opt.solve(spb, X0, method="gn", g_tol=1e-12, max_iter=100)
            gn_end.append(spb.cost(Xg))
            starts.append(np.angle(np.exp(1j * np.array([a, b]))))
    gn_end = np.array(gn_end)
    R_.check("T1 toy: brute force and GN agree on the global minimum",
             abs(gn_end.min() - F_bf) <= 1e-9 * F_bf and Fg.min() >= F_bf * (1 - 1e-12),
             f"brute force {F_bf:.10g} (grid {Fg.min():.6g}), lowest GN end {gn_end.min():.10g}")
    R_.check("T2 toy: the certificate passes only at the global minimum",
             loc[0]["ok"] and not any(z["ok"] for z in loc[1:]),
             "; ".join(f"F {z['F']:.4g} lam_min {z['lam']:.2e}" for z in loc) + f"; eta {eta_t:.1e}")
    near = [abs(c - F_bf) <= 1e-6 * F_bf for c in gn_end]
    R_["toy_nmin"] = len(loc)
    R_["toy_F"] = [f"{z['F']:.3g}" for z in loc]
    for i, z in enumerate(loc):
        R_[f"toy_F{i}"] = f"{z['F']:.3g}"
        R_[f"toy_lam{i}"] = f"{z['lam']:.1e}"
        R_[f"toy_th{i}"] = f"{np.degrees(z['th'][1]):.0f}, {np.degrees(z['th'][2]):.0f}"
    R_["toy_gn_global"] = int(sum(near))
    R_["toy_gn_n"] = len(gn_end)
    R_["toy_eta"] = f"{eta_t:.0e}"
    R_["toy_chi2_95"] = f"{chi2.ppf(0.95, 3):.1f}"
    R_["toy_mirror_ratio"] = f"{loc[1]['F'] / loc[0]['F']:.0f}"
    print(f"[{time.time() - t_start:.0f} s] toy done", flush=True)

    # toy figure
    f, ax = plt.subplots(1, 2, figsize=(10, 5.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
    sub = slice(None, None, 4)
    cs = ax[0].contourf(np.degrees(g1[sub]), np.degrees(g1[sub]), np.log10(Fg[sub, sub]).T, levels=24, cmap="Greys_r")
    f.colorbar(cs, ax=ax[0], label="log10 F (translations eliminated)")
    for st, c_end in zip(starts, gn_end):
        good = abs(c_end - F_bf) <= 1e-6 * F_bf
        ax[0].plot(*np.degrees(st), "o" if good else "s", ms=6, mfc=C[0] if good else "white", mec=C[0] if good else C[1],
                   mew=1.5)
    for i, z in enumerate(loc):
        xy = np.degrees(z["th"][1:])
        ax[0].plot(*xy, "*" if z["ok"] else "X", ms=16, mfc=REF if z["ok"] else C[1], mec="white", mew=1.2)
        ax[0].annotate(f"F = {z['F']:.3g}" + (", certified" if z["ok"] else ", fails"), xy, textcoords="offset points",
                       xytext=(-40, 12) if xy[1] < 0 else (14, 2), color="black", fontsize=8,
                       bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax[0].plot([], [], "o", mfc=C[0], mec=C[0], label="GN start ending at the global minimum")
    ax[0].plot([], [], "s", mfc="white", mec=C[1], label="GN start ending at the other minimum")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8, ncol=1)
    ax[0].set(xlabel="heading of pose 1 (deg)", ylabel="heading of pose 2 (deg)", xlim=(-180, 180), ylim=(-180, 180))
    for i, (z, ls) in enumerate(zip(loc[:2], ["-", "--"])):
        X = z["X"]
        P = np.vstack([X[:, :2, 2], X[:1, :2, 2]])
        ax[1].plot(P[:, 0], P[:, 1], ls, color=REF if i == 0 else C[1],
                   label=("global minimum" if i == 0 else "mirror minimum") + f", F = {z['F']:.3g}")
        for k in range(3):
            ax[1].arrow(X[k, 0, 2], X[k, 1, 2], 0.6 * X[k, 0, 0], 0.6 * X[k, 1, 0], head_width=0.15,
                        color=REF if i == 0 else C[1])
    ax[1].set(aspect="equal", xlabel="x (m)", ylabel="y (m)")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8, ncol=1)
    R_.fig(f, "toy")
    R_.data("toy", dict(grid=np.degrees(g1[::8]).round(1).tolist(), F=np.log10(Fg[::8, ::8]).round(3).tolist(),
                        minima=[dict(F=z["F"], ok=z["ok"], th=np.degrees(z["th"]).round(1).tolist()) for z in loc]))

    # ---------------- benchmarks ----------------
    for name in BENCH:
        assert hashlib.sha256((G2O / f"{name}.g2o").read_bytes()).hexdigest() == SHA[name], f"{name}: sha256 differs"
    jobs = [(name, kind) for name in BENCH for kind in STARTS]
    cube_jobs = [(deg, k) for deg in LEVELS for k in range(NREAL)]
    cube_jobs += [(deg, k, ["chordal"]) for deg in LEVELS for k in range(NREAL, 2 * NREAL)]     # K1r held out
    with ctx.Pool(WORKERS, initializer=worker_init) as pool:
        bench_async = pool.map_async(bench_job, jobs, chunksize=1)
        cube_async = pool.map_async(cube_job, cube_jobs, chunksize=1)
        bench_res = {(r["name"], r["kind"]): r for r in bench_async.get()}
        print(f"[{time.time() - t_start:.0f} s] benchmarks done", flush=True)

        b1, c1, c2_bad = [], [], []
        for name in BENCH:
            ch = bench_res[(name, "chordal")]
            key = name[:5]
            for kind in STARTS:
                r = bench_res[(name, kind)]
                R_[f"b_{key}_{kind}_F0"] = f"{r['F0']:.4g}"
                R_[f"b_{key}_{kind}_Flm"] = f"{r['F_lm']:.7g}"
                R_[f"b_{key}_{kind}_F"] = f"{r['F']:.7g}"
                R_[f"b_{key}_{kind}_it"] = r["it"] if r["lm_iter"] < 300 or r["it"] < 300 else "300+"
                R_[f"b_{key}_{kind}_lam"] = f"{r['lam'][0]:.1e}"
                R_[f"b_{key}_{kind}_ok"] = "yes" if r["ok"] else "no"
                rel = (r["F"] - ch["F"]) / ch["F"]
                if (rel > 1e-6 and r["ok"]) or (abs(rel) <= 1e-9 and not r["ok"]):
                    c2_bad.append(f"{name}/{kind}")
                print(f"{name:15s} {kind:9s} F0 {r['F0']:.5g} LM {r['F_lm']:.9g} ({r['lm_iter']} it, conv {r['it']}) "
                      f"Newton {r['F']:.10g} ({r['newton']} steps) lam {r['lam'][:3]} ok {r['ok']} {r['t']:.1f} s")
            c1.append(ch["ok"])
            R_[f"b_{key}_eta"] = f"{ch['eta']:.0e}"
            R_[f"b_{key}_lam1"] = f"{ch['lam'][d_of(name)]:.1e}"
            R_[f"b_{key}_n"] = cf.sync_edges(*_read(name))["n"]
            R_[f"b_{key}_tinit_ms"] = f"{1000 * ch['t_init']:.0f}"
            if name in FSTAR:
                b1.append(abs(ch["F"] - FSTAR[name][0]) <= FSTAR[name][1])
                R_[f"b1_{key}_fstar"] = f"{FSTAR[name][0]:g}"
        R_.check("B1 chordal start reaches SE-Sync's published optimum", all(b1) and len(b1) == len(FSTAR.keys() & set(BENCH)),
                 "; ".join(f"{k} {bench_res[(k, 'chordal')]['F']:.8g} against {FSTAR[k][0]:g} +- {FSTAR[k][1]:g}"
                           for k in FSTAR if k in BENCH))
        R_.check("C1 the certificate passes at the chordal answer", all(c1),
                 "; ".join(f"{k} lam_min {bench_res[(k, 'chordal')]['lam'][0]:.1e} (eta {bench_res[(k, 'chordal')]['eta']:.0e})"
                           for k in BENCH))
        R_.check("C2 the certificate's decision agrees with the cost", not c2_bad,
                 "all agree" if not c2_bad else f"disagree: {c2_bad}")

        # C3: dense LAPACK on the formed reduced certificate (main process, all threads)
        c3 = []
        for name, kind in [("intel", "chordal"), ("parking-garage", "chordal"), ("intel", "random")]:
            r = bench_res[(name, kind)]
            g = graph.read_g2o(G2O / f"{name}.g2o")
            d = d_of(name)
            e = cf.sync_edges(g["factors"], g["info"], d)
            M = cf.data_matrix(e)
            S, _ = cf.certificate_matrix(M, r["Y"], e["n"], d)
            w, _, _ = cf.min_eigenvalue(S, e["n"], d)
            t0 = time.time()
            wd = sla.eigh(cf.dense_reduced(S, e["n"]), eigvals_only=True, subset_by_index=[0, d + 1])
            diff = float(np.abs(wd - w).max())
            c3.append((name, kind, diff, r["lmax"], time.time() - t0))
            R_[f"c3_{name[:5]}_{kind}_diff"] = f"{diff:.0e}"
            print(f"C3 {name} {kind}: dense {wd} sparse {w} diff {diff:.1e} ({time.time() - t0:.0f} s)", flush=True)
        R_.check("C3 dense LAPACK equals the sparse pencil eigenvalues", all(df <= 1e-10 * lm for _, _, df, lm, _ in c3),
                 "; ".join(f"{a}/{b} {df:.1e} (bound {1e-10 * lm:.1e})" for a, b, df, lm, _ in c3))

        # G1: GTSAM's chordal relaxation
        import gtsam
        g1_res = []
        for name in [b for b in BENCH if d_of(b) == 3]:
            g = graph.read_g2o(G2O / f"{name}.g2o")
            e = cf.sync_edges(g["factors"], g["info"], 3)
            gr = gtsam.NonlinearFactorGraph()
            for i, j, Rm, k in zip(e["I"], e["J"], e["R"], e["kappa"]):
                gr.add(gtsam.BetweenFactorPose3(int(i), int(j), gtsam.Pose3(gtsam.Rot3(Rm), np.zeros(3)),
                                                gtsam.noiseModel.Isotropic.Sigma(6, 1.0 / k)))   # whitened e1 = kappa
            gr.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(), gtsam.noiseModel.Isotropic.Sigma(6, 1.0)))
            vals = gtsam.InitializePose3.computeOrientationsChordal(gtsam.InitializePose3.buildPose3graph(gr))
            Rg = np.array([vals.atRot3(k).matrix() for k in range(e["n"])])
            Rs = cf.chordal_rotations(e)
            ang = float(np.linalg.norm(graph._log_so3_b(np.swapaxes(Rg, 1, 2) @ Rs), axis=1).max())
            g1_res.append((name, ang))
            R_[f"g1_{name[:5]}_ang"] = f"{ang:.0e}"
        R_.check("G1 chordal rotations equal GTSAM's InitializePose3", all(a <= 1e-8 for _, a in g1_res),
                 "; ".join(f"{a} {b:.1e} rad" for a, b in g1_res))

        # S1: GTSAM's Shonan certificate on garage's rotations
        g = graph.read_g2o(G2O / "parking-garage.g2o")
        e = cf.sync_edges(g["factors"], g["info"], 3)
        n = e["n"]
        ms = gtsam.BinaryMeasurementsRot3()
        for i, j, Rm, k in zip(e["I"], e["J"], e["R"], e["kappa"]):
            ms.append(gtsam.BinaryMeasurementRot3(int(i), int(j), gtsam.Rot3(Rm), gtsam.noiseModel.Isotropic.Sigma(3, 1 / np.sqrt(k))))
        sh = gtsam.ShonanAveraging3(ms, gtsam.ShonanAveragingParameters3(gtsam.LevenbergMarquardtParams.CeresDefaults()))
        Brot = cf.measurement_matrix(dict(e, tau=np.zeros_like(e["tau"])))
        Lrot = (Brot.T @ Brot)[n:, n:].tocsc()
        dLQ = float(np.abs(sh.denseD() - sh.denseQ() - Lrot.toarray()).max() / abs(Lrot).max())
        Rodo = start_rotations(e, "odometry")
        vals = gtsam.Values()
        for k in range(n):
            vals.insert(k, gtsam.SOn.FromMatrix(Rodo[k]))
        lam_g = float(sh.computeMinEigenValue(vals))
        Srot, _ = cf.certificate_matrix(Lrot, np.concatenate(list(Rodo), axis=1), n, 3, nt=0)
        w, _, _ = cf.min_eigenvalue(Srot, n, 3, translations=False)
        R_.check("S1 GTSAM's Shonan matrix and minimum eigenvalue", dLQ <= 1e-12 and abs(lam_g - w[0]) <= 1e-4,
                 f"D - Q differs by {dLQ:.1e} of the largest entry; lam_min GTSAM {lam_g:.6e}, slamfoundry {w[0]:.6e}")
        R_["s1_dLQ"], R_["s1_lam_g"], R_["s1_lam"] = f"{dLQ:.0e}", f"{lam_g:.4e}", f"{w[0]:.4e}"
        R_["s1_dlam"] = f"{abs(lam_g - w[0]):.0e}"
        print(f"[{time.time() - t_start:.0f} s] checks on benchmarks done", flush=True)

        # ---------------- cube sweep ----------------
        cube_all = cube_async.get()
        cube = [c for c in cube_all if c["k"] < NREAL]
        cube_ho = [c for c in cube_all if c["k"] >= NREAL]
        print(f"[{time.time() - t_start:.0f} s] cube done", flush=True)

    rows = []
    for deg in LEVELS:
        rs = [c for c in cube if c["deg"] == deg]
        row = dict(deg=deg, rms=float(np.mean([c["rms"] for c in rs])), gap=float(np.mean([c["gap_rel"] for c in rs])),
                   gap_ref=float(np.mean([(c["F_round_ref"] - c["p_sdp"]) / c["p_sdp"] for c in rs])),
                   tight=int(sum(c["rank"] == 3 and c["sdp_ok"] for c in rs)),
                   chordal_cert=int(sum(c["chordal"]["ok"] for c in rs)),
                   wrong=int(sum(c["chordal"]["F"] > c["F_best"] * (1 + 1e-9) for c in rs)))
        for kind in STARTS:
            row[f"succ_{kind}"] = int(sum(c[kind]["success"] for c in rs))
            row[f"it_{kind}"] = float(np.median([c[kind]["it"] for c in rs]))
        rows.append(row)
        key = f"{deg:g}"
        R_[f"k_{key}_rms"], R_[f"k_{key}_gap"] = f"{row['rms']:.1f}", f"{row['gap']:.1e}"
        R_[f"k_{key}_gapref"] = f"{row['gap_ref']:.1e}"
        R_[f"k_{key}_tight"], R_[f"k_{key}_cert"] = row["tight"], row["chordal_cert"]
        R_[f"k_{key}_wrong"] = row["wrong"]
        for kind in STARTS:
            R_[f"k_{key}_succ_{kind}"] = row[f"succ_{kind}"]
            R_[f"k_{key}_it_{kind}"] = f"{row[f'it_{kind}']:.0f}"
        print(f"cube {deg:4.1f} deg (rms {row['rms']:.1f}): mean gap {row['gap']:.2e}, tight {row['tight']}/{NREAL}, "
              f"chordal certified {row['chordal_cert']}, chordal not best {row['wrong']}, success "
              + ", ".join(f"{k} {row['succ_' + k]}" for k in STARTS) + "; median it "
              + ", ".join(f"{k} {row['it_' + k]:.0f}" for k in STARTS))
    k0 = [c["p_sdp"] / (6 * c["m"] - 6 * (c["n"] - 1)) for c in cube if c["deg"] == LEVELS[0]]
    R_.check("K0 (registered 2026-12-22) the cube's cost per degree of freedom is 1", 0.95 <= np.mean(k0) <= 1.05,
             f"{np.mean(k0):.3f} at {LEVELS[0]:g} deg, spread {np.std(k0):.3f} over {len(k0)}")
    R_["k0_cost_dof"] = f"{np.mean(k0):.2f}"
    lo = [r["gap"] for r in rows if r["deg"] <= 10]
    hi = [r["gap"] for r in rows if r["deg"] == 20]
    R_.check("K1 cube suboptimality bound against SE-Sync's Fig. 2a",
             all(g <= 1e-4 for g in lo) and len(hi) == 1 and 2e-3 <= hi[0] <= 5e-2,
             "; ".join(f"{r['deg']:g} deg {r['gap']:.1e}" for r in rows))
    lo_r = [r["gap_ref"] for r in rows if r["deg"] <= 10]
    hi_r = [r["gap_ref"] for r in rows if r["deg"] == 20]
    R_.check("K1b (post hoc) the same bands for the rounded estimate refined by Newton",
             all(g <= 1e-4 for g in lo_r) and len(hi_r) == 1 and 2e-3 <= hi_r[0] <= 5e-2,
             "; ".join(f"{r['deg']:g} deg {r['gap_ref']:.1e}" for r in rows))
    # K1r: the reference and held-out gaps, level by level (registered after the decision of 2026-12-20)
    rg = np.random.default_rng(0)                                   # the test on a known pass and a known fail
    za, zb = rg.normal(size=10), rg.normal(size=10)
    assert perm_p(za, zb) > 0.01 and perm_p(za, zb + 10) < 1e-4, "K1r's permutation test fails its own test"
    k1r = []
    for deg in LEVELS:
        a = [c["gap_rel"] for c in cube if c["deg"] == deg]
        b = [c["gap_rel"] for c in cube_ho if c["deg"] == deg]
        k1r.append((deg, np.mean(a), np.mean(b), perm_p(a, b), int(sum(c["sdp_ok"] for c in cube_ho if c["deg"] == deg))))
    alpha = 0.01 / len(LEVELS)
    R_.check("K1r (registered after the decision of 2026-12-20) held-out cube gaps equal the book's own reference",
             all(p >= alpha for *_, p, _ in k1r) and all(c["sdp_ok"] for c in cube_ho),
             f"alpha {alpha:.2g}; " + "; ".join(f"{d:g} deg {a:.1e} vs {b:.1e} p {p:.2g}" for d, a, b, p, _ in k1r))
    for d, a, b, p, _ in k1r:
        R_[f"k1r_{d:g}_ho"], R_[f"k1r_{d:g}_p"] = f"{b:.1e}", f"{p:.2g}"
    R_["k1r_alpha"] = f"{alpha:.2g}"
    R_["k1r_pmin"] = f"{min(p for *_, p, _ in k1r):.2g}"
    R_.check("K2 every staircase ends certified", all(c["sdp_ok"] for c in cube),
             f"{sum(c['sdp_ok'] for c in cube)} of {len(cube)}; largest rank "
             f"{max(c['stairs'][-1]['r'] for c in cube)}")
    R_["k_nreal"], R_["k_n"], R_["k_m_mean"] = NREAL, cube[0]["n"], f"{np.mean([c['m'] for c in cube]):.0f}"
    R_["k_rmax"] = max(c["stairs"][-1]["r"] for c in cube)
    # the "good-looking" wrong minimum: chordal answers worse than the best rank-3 candidate
    wrong = [c for c in cube if c["chordal"]["F"] > c["F_best"] * (1 + 1e-9)]
    if wrong:
        w0 = max(wrong, key=lambda c: (c["chordal"]["F"] - c["F_best"]) / c["F_best"])
        same = [c["F_best"] for c in cube if c["deg"] == w0["deg"]]
        R_["wr_deg"], R_["wr_F"], R_["wr_Fbest"] = f"{w0['deg']:g}", f"{w0['chordal']['F']:.1f}", f"{w0['F_best']:.1f}"
        R_["wr_pct"] = f"{100 * (w0['chordal']['F'] - w0['F_best']) / w0['F_best']:.1f}"
        R_["wr_lam"] = f"{w0['chordal']['lam']:.2f}"
        R_["wr_range"] = f"{min(same):.0f} to {max(same):.0f}"
        R_["wr_n"] = len(wrong)
    R_.data("sweep", dict(levels=LEVELS, rows=rows, inst=[dict(deg=c["deg"], k=c["k"], lam=c["lam_chordal"],
                                                                gap=c["gap_rel"], rank=c["rank"],
                                                                succ={k: c[k]["success"] for k in STARTS})
                                                           for c in cube]))
    # sweep figure
    f, ax = plt.subplots(1, 3, figsize=(11, 3.9))
    for c in cube:
        ax[0].plot(c["rms"], max(c["gap_rel"], 1e-6), "o" if c["rank"] == 3 else "^", ms=4, color=C[0] if c["rank"] == 3 else C[1],
                   alpha=0.7)
    ax[0].plot([r["rms"] for r in rows], [max(r["gap"], 1e-6) for r in rows], "-", color=REF, label="mean of 10")
    ax[0].plot([], [], "o", ms=4, color=C[0], label="tight, rank 3")
    ax[0].plot([], [], "^", ms=4, color=C[1], label="not tight, rank above 3")
    ax[0].set(yscale="log", ylim=(4e-7, 0.2), title="gap of the rounded answer", xlabel="RMS rotation error (deg)",
              ylabel=r"$(F(\hat R) - p_{\mathrm{SDP}}) / p_{\mathrm{SDP}}$")
    ax[0].set_yticks([1e-6, 1e-4, 1e-3, 1e-2, 1e-1], ["0", "0.0001", "0.001", "0.01", "0.1"]); ax[0].minorticks_off()
    for c in cube:
        ax[1].plot(c["rms"], -c["lam_chordal"] if c["lam_chordal"] < 0 else 1e-14, "o" if c["chordal"]["ok"] else "^", ms=4,
                   color=C[0] if c["chordal"]["ok"] else C[1], alpha=0.7)
    ax[1].axhline(np.median([1e-9 * 600]), color=REF, ls="--", lw=1)
    ax[1].plot([], [], "o", ms=4, color=C[0], label="certified")
    ax[1].plot([], [], "^", ms=4, color=C[1], label="not certified")
    ax[1].annotate(r"threshold $\eta$", (4, 1e-9 * 600), textcoords="offset points", xytext=(0, 5), fontsize=9)
    ax[1].set(yscale="log", ylim=(1e-15, 10), xlabel="RMS rotation error (deg)", title="certificate of the chordal answer",
              ylabel=r"$-\lambda_{\min}$")
    for kind, ls, mk in zip(STARTS, [":", "-", "--"], ["s", "o", "^"]):
        ax[2].plot([r["rms"] for r in rows], [r[f"succ_{kind}"] / NREAL for r in rows], ls, marker=mk, label=kind)
    ax[2].set(xlabel="RMS rotation error (deg)", ylabel="fraction of the graphs", title="best rank-3 cost reached from", ylim=(-0.05, 1.05))
    for a in ax:
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8, ncol=1)
    f.tight_layout()
    R_.fig(f, "sweep")
    print(f"[{time.time() - t_start:.0f} s] sweep figures done", flush=True)

    # ---------------- accuracy: CRLB on intel ----------------
    r = bench_res[("intel", "chordal")]
    g = graph.read_g2o(G2O / "intel.g2o")
    e = cf.sync_edges(g["factors"], g["info"], 2)
    n = e["n"]
    Xt = cf.unstack(r["Y"], n)
    et = dict(e)                                                 # noise-free measurements of the truth
    et["R"] = np.swapaxes(Xt[e["I"], :2, :2], 1, 2) @ Xt[e["J"], :2, :2]
    et["t"] = np.einsum("mba,mb->ma", Xt[e["I"], :2, :2], Xt[e["J"], :2, 2] - Xt[e["I"], :2, 2])
    spb = graph.SyncProblem(factors_of(et), e["kappa"], e["tau"], 2)
    J = spb.jacobian(Xt)
    Hf = (J.T @ J).tocsc()                                       # FIM (F = 2 NLL), per pose (dt, dtheta), pose 0 held
    # H0: rotations known -> translation block is the tau Laplacian kron I2
    import networkx as nx
    Gx = nx.MultiGraph()
    Gx.add_nodes_from(range(n))
    for i, j, tw in zip(e["I"], e["J"], e["tau"]):
        Gx.add_edge(int(i), int(j), weight=float(tw))
    Lnx = nx.laplacian_matrix(nx.Graph(_merge(Gx)), nodelist=range(n), weight="weight").toarray()[1:, 1:]
    idx_t = np.concatenate([[3 * k, 3 * k + 1] for k in range(n - 1)])
    Ht = Hf[idx_t][:, idx_t].toarray()
    h0 = float(np.abs(Ht - np.kron(Lnx, np.eye(2))).max() / np.abs(Ht).max())
    R_.check("H0 known rotations: translation information is the Laplacian kron I", h0 <= 1e-12, f"{h0:.1e} relative")
    R_["h0_diff"] = f"{h0:.0e}"
    far = int(np.argmax(np.linalg.norm(Xt[:, :2, 2], axis=1)))
    blk = np.arange(3 * (far - 1), 3 * far)
    Cfar = opt.marginal_cov(Hf, [far - 1], 3)[0]
    Ct = np.linalg.inv(np.kron(Lnx, np.eye(2)))[2 * (far - 1):2 * far, 2 * (far - 1):2 * far]
    with ctx.Pool(WORKERS, initializer=worker_init) as pool:
        errs = np.array(pool.map(mc_job, [(k, e, Xt) for k in range(NMC)], chunksize=4))
    ef = errs[:, blk]
    nees_far = float(np.mean(np.einsum("ka,ab,kb->k", ef, np.linalg.inv(Cfar), ef)) / 3)
    nees_all = float(np.mean(np.einsum("ka,ka->k", errs, (Hf @ errs.T).T)) / errs.shape[1])
    band = (chi2.ppf(0.005, 3 * NMC) / (3 * NMC), chi2.ppf(0.995, 3 * NMC) / (3 * NMC))
    band_all = (chi2.ppf(0.005, errs.shape[1] * NMC) / (errs.shape[1] * NMC),
                chi2.ppf(0.995, errs.shape[1] * NMC) / (errs.shape[1] * NMC))
    R_.check("H1 the optimum reaches the CRLB at the farthest pose", band[0] <= nees_far <= band[1],
             f"mean NEES / 3 = {nees_far:.3f}, band [{band[0]:.2f}, {band[1]:.2f}]")
    es = dict(e, kappa=100 * e["kappa"], tau=100 * e["tau"])  # noise sigma / 10, CRLB / 100
    with ctx.Pool(WORKERS, initializer=worker_init) as pool:
        errs_s = np.array(pool.map(mc_job, [(k, es, Xt) for k in range(NMC)], chunksize=4))
    nees_s = float(np.mean(np.einsum("ka,ab,kb->k", errs_s[:, blk], 100 * np.linalg.inv(Cfar), errs_s[:, blk])) / 3)
    R_.check("H1b (post hoc) with the noise sigma divided by 10, the farthest pose reaches the CRLB",
             band[0] <= nees_s <= band[1], f"mean NEES / 3 = {nees_s:.3f}, band [{band[0]:.2f}, {band[1]:.2f}]")
    R_["h1b_nees"] = f"{nees_s:.2f}"
    R_["h1_nees"], R_["h1_lo"], R_["h1_hi"] = f"{nees_far:.2f}", f"{band[0]:.2f}", f"{band[1]:.2f}"
    R_["h1_nees_all"] = f"{nees_all:.3f}"
    R_["h1_all_lo"], R_["h1_all_hi"] = f"{band_all[0]:.3f}", f"{band_all[1]:.3f}"
    R_["h1_far"], R_["h1_dist"] = far, f"{np.linalg.norm(Xt[far, :2, 2]):.1f}"
    R_["h1_sig_xy"] = f"{100 * np.sqrt(np.trace(Cfar[:2, :2])):.1f}"
    R_["h1_sig_th"] = f"{np.degrees(np.sqrt(Cfar[2, 2])):.2f}"
    R_["h1_sig_xy_known"] = f"{100 * np.sqrt(np.trace(Ct)):.1f}"
    R_["h1_mc_xy"] = f"{100 * np.sqrt(np.mean(np.sum(ef[:, :2] ** 2, axis=1))):.1f}"
    R_["h1_mc_th"] = f"{np.degrees(np.sqrt(np.mean(ef[:, 2] ** 2))):.2f}"
    R_["h1_nmc"] = NMC
    kap = e["kappa"]
    R_["h1_kappa_min"] = f"{kap.min():.0f}"
    R_["h1_sig_rot_deg"] = f"{np.degrees(np.sqrt(1 / (2 * np.median(kap)))):.2f}"
    R_["h1_sig_t_cm"] = f"{100 / np.sqrt(np.median(e['tau'])):.1f}"
    # per-pose CRLB along the trajectory (every 8th pose), unknown and known rotations
    sel = np.arange(8, n, 8)
    Cs = opt.marginal_cov(Hf, list(sel - 1), 3)
    Lt = np.linalg.inv(Lnx)
    s_unk = np.array([np.sqrt(np.trace(Ck[:2, :2])) for Ck in Cs])
    s_kn = np.sqrt(2 * np.diag(Lt)[sel - 1])
    mc_s = np.sqrt(np.mean(errs[:, 3 * (sel - 1)] ** 2 + errs[:, 3 * (sel - 1) + 1] ** 2, axis=0))
    f, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(sel, 100 * s_unk, "-", color=C[0], label="CRLB, rotations estimated")
    ax[0].plot(sel, 100 * s_kn, "--", color=C[1], label="CRLB, rotations known (Laplacian)")
    ax[0].plot(sel, 100 * mc_s, ".", ms=3, color=REF, label=f"RMS error of {NMC} Monte Carlo optima")
    ax[0].set(xlabel="pose index", ylabel="position sigma (cm)", ylim=(0, 1.4 * 100 * max(s_unk.max(), mc_s.max())))
    ax[0].legend(fontsize=8, loc="upper left", ncol=1)
    sc = ax[1].scatter(Xt[sel, 0, 2], Xt[sel, 1, 2], c=100 * s_unk, s=8, cmap="viridis")
    ax[1].plot(Xt[0, 0, 2], Xt[0, 1, 2], "k^", ms=8)
    ax[1].annotate("pose 0 (held)", (Xt[0, 0, 2], Xt[0, 1, 2]), textcoords="offset points", xytext=(-6, -15), fontsize=8)
    ax[1].plot(Xt[far, 0, 2], Xt[far, 1, 2], "ks", ms=7, mfc="none")
    ax[1].annotate("farthest pose", (Xt[far, 0, 2], Xt[far, 1, 2]), textcoords="offset points", xytext=(-75, -14), fontsize=8)
    f.colorbar(sc, ax=ax[1], label="CRLB position sigma (cm)")
    ax[1].set(aspect="equal", xlabel="x (m)", ylabel="y (m)")
    R_.fig(f, "crlb")
    print(f"[{time.time() - t_start:.0f} s] CRLB done", flush=True)

    # ---------------- exercise.py's numbers, with the book's functions (intel) ----------------
    e = cf.sync_edges(g["factors"], g["info"], 2)
    M = cf.data_matrix(e)
    Yc = cf.from_rotations(M, cf.chordal_rotations(e), n)
    S, _ = cf.certificate_matrix(M, Yc, n, 2)
    R_["ex_F_chordal"] = f"{cf.cost(M, Yc):.8g}"
    R_["ex_lam_chordal"] = f"{cf.min_eigenvalue(S, n, 2)[0][0]:.6g}"
    R_["ex_F"] = f"{bench_res[('intel', 'chordal')]['F']:.8g}"
    R_["ex_lam3"] = f"{bench_res[('intel', 'chordal')]['lam'][2]:.6g}"
    R_["run_min"] = f"{(time.time() - t_start) / 60:.0f}"
    R_.write()


def d_of(name):
    return 2 if name in ("intel", "manhattan") else 3


def _read(name):
    g = graph.read_g2o(G2O / f"{name}.g2o")
    return g["factors"], g["info"], d_of(name)


def _merge(Gm):
    """MultiGraph -> Graph with parallel edges' weights summed (the Laplacian adds them)."""
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(Gm.nodes)
    for u, v, w in Gm.edges(data="weight"):
        if G.has_edge(u, v):
            G[u][v]["weight"] += w
        else:
            G.add_edge(u, v, weight=w)
    return G


if __name__ == "__main__":
    main()
