"""Robust back ends (chapter 14): robust kernels on loop closures only, dynamic covariance scaling, switchable
constraints, graduated non-convexity, pairwise consistency maximisation, and false loop closures injected at known rates.

Conventions are those of slamfoundry.opt and slamfoundry.graph: a pose graph is a graph.PoseGraph with factors (i, j, Z, L),
residual r = Log(Z^-1 T_i^-1 T_j) whitened by L, cost 1/2 sum rho(u) with u = |L r| the Mahalanobis norm of a block.
Here chi2 = u^2. Odometry factors (j = i + 1) are trusted; every method below acts on the loop closures only, which is
what switchable constraints, DCS, GNC with known inliers and PCM all assume (the odometry backbone).
"""
import numpy as np
import scipy.sparse as sp
from scipy.stats import chi2 as _chi2
from . import graph, opt
from ..core.types import one_of


# ---------------- kernels ----------------

def dcs_scale(chi2, phi):
    """Dynamic covariance scaling: s = min(1, 2 Phi / (Phi + chi2)); the residual is multiplied by s. # eq-robust-dcs"""
    return np.minimum(1.0, 2.0 * phi / (phi + chi2))


def dcs(phi):
    """DCS as a kernel: IRLS weight s^2; rho = u^2/2 up to u^2 = Phi, then 3 Phi/2 - 2 Phi^2 / (Phi + u^2), the integral
    of u w(u), continuous at u^2 = Phi and bounded by 3 Phi / 2. # eq-robust-dcs-rho"""
    return opt.Kernel(f"DCS({phi:g})", lambda u: np.where(u * u <= phi, 0.5 * u * u, 1.5 * phi - 2 * phi**2 / (phi + u * u)),
                      lambda u: dcs_scale(u * u, phi) ** 2)


def on_loops(kernel, loop):
    """The kernel on the blocks where `loop` is True, plain least squares on the others (odometry)."""
    return opt.Kernel(kernel.name, lambda u: np.where(loop, kernel.rho(u), 0.5 * u * u),
                      lambda u: np.where(loop, kernel.weight(u), 1.0))


def fixed(w):
    """Fixed weights w per block: the weighted least-squares problem of a GNC variable update."""
    return opt.Kernel("fixed", lambda u: 0.5 * w * u * u, lambda u: w)


def chi2(prob, X):
    """Squared Mahalanobis norm of every residual block."""
    return np.sum(prob.residual(X) ** 2, axis=1)


# ---------------- graduated non-convexity ----------------

LOSSES = ("tls", "gm")          # truncated least squares, Geman-McClure

def gnc_weights(r2, mu, c2, loss):
    """Closed-form weight update of GNC [@yang2020gnc, pdf p. 4, eqs. 12 and 14], r2 and c2 in chi2 units.
    GM: w = (mu c2 / (r2 + mu c2))^2. # eq-robust-gnc-gm
    TLS: w = 1 below mu/(mu+1) c2, 0 above (mu+1)/mu c2, sqrt(c2 mu (mu+1) / r2) - mu between. # eq-robust-gnc-tls"""
    one_of("loss", loss, LOSSES)
    r2 = np.asarray(r2, float)
    if loss == "gm":
        return (mu * c2 / (r2 + mu * c2)) ** 2
    w = np.sqrt(c2 * mu * (mu + 1) / np.maximum(r2, 1e-300)) - mu
    return np.where(r2 >= (mu + 1) / mu * c2, 0.0, np.where(r2 <= mu / (mu + 1) * c2, 1.0, np.clip(w, 0.0, 1.0)))


def gnc_mu0(r2, c2, loss):
    """Starting control parameter, Yang et al.'s Remark 5 as GTSAM 4.2 computes it over all factors: GM 2 max(r2)/c2;
    TLS the smallest c2 / (2 r2 - c2) over r2 > c2/2, at least 1e-6, and -1 (nothing to do) when no r2 exceeds c2/2."""
    one_of("loss", loss, LOSSES)
    if loss == "gm":
        return float(np.max(2 * r2 / c2))
    big = r2 > c2 / 2
    if not big.any():
        return -1.0
    return max(float(np.min(c2 / (2 * r2[big] - c2))), 1e-6)


def gnc(prob, X0, loop, c2, loss="tls", warm=True, mu_step=1.4, max_outer=100, rel_cost_tol=1e-5, weights_tol=1e-4,
        keep=False, solver=None, **solve_kw):
    """Graduated non-convexity with the outlier process of `loss` on the loop closures, odometry known inliers.
    The loop and its stopping rules are those of GTSAM 4.2's GncOptimizer (GncOptimizer.h, optimize()): a first
    least-squares solve, mu from the residuals, then per outer iteration a weight update, a weighted least-squares solve,
    a stop when the relative change of the weighted cost is below rel_cost_tol, or the TLS weights are binary within
    weights_tol, or GM's mu has reached 1, and mu <- mu / mu_step (GM) or mu * mu_step (TLS).
    warm=True follows the paper: mu from the residuals after the first solve, each solve starts from the previous answer
    [@yang2020gnc, pdf pp. 3 to 4]. warm=False follows GTSAM 4.2: mu from the residuals at X0 and every solve from X0.
    Returns (X, weights, SolveReport) with mu, cost, number of weights at 1 (key "inliers") and, with keep, X and w per
    outer iteration. Its stop is the rule above that ended the loop ("cost", "weights", "mu"), "max_iter", or what the last
    inner solve could not do ("singular", "not finite", "max_iter"); converged asks both loops.
    solver: what does the weighted least-squares solves, None for opt.solve, or solve.pose_graph on a pose graph, which is
    several times faster on a large one and ends at the same minimum with other rounding. solve_kw goes to it."""
    one_of("loss", loss, LOSSES)
    solver, solve_kw = solver or opt.solve, {"max_iter": 100, **solve_kw}
    w = np.ones(len(loop))
    X, last = solver(prob, X0, kernel=fixed(w), **solve_kw)
    mu = gnc_mu0(chi2(prob, X if warm else X0), c2, loss)
    prev = 0.5 * float(np.sum(w * chi2(prob, X)))
    hist = opt.SolveReport()
    hist["mu"], hist["cost"], hist["inliers"] = [], [], []
    hist["X"], hist["w"] = [X] if keep else None, [w] if keep else None
    if mu <= 0:
        return X, w, _gnc_end(hist, last, last.stop)
    stop = "max_iter"
    for _ in range(max_outer):
        w = np.where(loop, gnc_weights(chi2(prob, X), mu, c2, loss), 1.0)
        X, last = solver(prob, X if warm else X0, kernel=fixed(w), **solve_kw)
        cost = 0.5 * float(np.sum(w * chi2(prob, X)))
        hist["mu"].append(mu); hist["cost"].append(cost); hist["inliers"].append(int(np.sum(w[loop] > 0.5)))
        if keep:
            hist["X"].append(X); hist["w"].append(w)
        if abs(cost - prev) / max(prev, 1e-7) < rel_cost_tol:
            stop = "cost"
        elif loss == "tls" and np.all(np.abs(w - np.round(w)) <= weights_tol):
            stop = "weights"
        elif loss == "gm" and abs(mu - 1.0) < 1e-9:
            stop = "mu"
        if stop != "max_iter":
            break
        mu = max(1.0, mu / mu_step) if loss == "gm" else mu * mu_step
        prev = cost
    return X, w, _gnc_end(hist, last, stop)


def _gnc_end(rep, last, stop):
    """rep with the outer loop's stop, or the failure of the last inner solve, which says more."""
    failed = last.stop in ("singular", "not finite") or (last.stop == "max_iter" and not last.converged)
    rep.stop = last.stop if failed else stop
    rep.converged = bool(stop != "max_iter" and last.converged)
    rep.accepted, rep.finite, rep.singular = len(rep["cost"]), last.finite, last.singular
    if "_normal" in last.__dict__:
        rep.normal_at(last._normal, last._order)
    return rep


# ---------------- switchable constraints ----------------

class Switchable:
    """Sünderhauf and Protzel's switchable constraints [@sunderhauf2012switchable, pdf p. 2, eq. 1] with the linear
    switch function: state (X, s), one switch s_k in [0, 1] per loop closure, loop block multiplied by s_k, and a prior
    block sqrt(Phi) (1 - s_k) with Phi = Xi^-1. Cost 1/2 sum over all blocks, an opt.solve problem.
    # eq-robust-sc"""

    def __init__(self, prob, loop, phi=1.0):
        self.prob, self.loop, self.phi, self.d = prob, np.flatnonzero(loop), phi, prob.G.dim

    def residual(self, x):
        X, s = x
        r = self.prob.residual(X)
        r[self.loop] *= s[:, None]
        pr = np.zeros((len(s), self.d))
        pr[:, 0] = np.sqrt(self.phi) * (1.0 - s)
        return np.vstack([r, pr])

    def jacobian(self, x):
        X, s = x
        d, m, nl = self.d, len(self.prob.factors), len(s)
        sc = np.ones(m)
        sc[self.loop] = s
        Jx = sp.diags(np.repeat(sc, d)) @ self.prob.jacobian(X)
        Jx = sp.vstack([Jx, sp.csr_matrix((d * nl, Jx.shape[1]))])
        rl = self.prob.residual(X)[self.loop]                 # d(s_k r_k)/ds_k = r_k
        rows = np.r_[(d * self.loop[:, None] + np.arange(d)).ravel(), d * (m + np.arange(nl))]
        cols = np.r_[np.repeat(np.arange(nl), d), np.arange(nl)]
        vals = np.r_[rl.ravel(), np.full(nl, -np.sqrt(self.phi))]
        Js = sp.csr_matrix((vals, (rows, cols)), shape=(d * (m + nl), nl))
        return sp.hstack([Jx, Js]).tocsr()

    def retract(self, x, dx):
        X, s = x
        n = dx.size - len(s)
        return self.prob.retract(X, dx[:n]), np.clip(s + dx[n:], 0.0, 1.0)


# ---------------- pairwise consistency maximisation ----------------

def odometry_prefix(G, X0, odo_cov):
    """Prefix sums S_m = sum_{k<m} Ad(X0_{k+1}) Sigma_k Ad(X0_{k+1})^T for the dead-reckoned chain X0 (X0_{k+1} =
    X0_k Z_k Exp(n_k), n_k ~ N(0, Sigma_k)). Noise on step k moves every later pose by Exp(Ad(X0_{k+1}) n_k) on the
    left, so the left perturbation g_q - g_p between poses p < q has covariance S_q - S_p."""
    _, _, Ad, _ = graph._STACKED[G.name]
    A = Ad(X0[1:])
    S = np.zeros((len(X0), G.dim, G.dim))
    S[1:] = np.cumsum(A @ odo_cov @ np.swapaxes(A, -1, -2), axis=0)
    return S


def pcm_consistency(G, X0, S, loops, chunk=200_000, share=False):
    """Squared Mahalanobis distance of the cycle of every pair of loop closures a = (a0, a1, Za, Ca), b = (b0, b1, Zb,
    Cb), C the covariance of Z, through the odometry [@mangelson2018pcm, pdf p. 3, eq. 4; @carlone2026handbook,
    pdf p. 99, eq. 3.6]:
    E = Za (X0_a1^-1 X0_b1) Zb^-1 (X0_b0^-1 X0_a0), identity without noise. # eq-robust-pcm
    First order: E = E0 Exp(eps), eps = Ad(E0^-1 Za) n_a - Ad(D2^-1 Zb) n_b + M1 g1 + M2 g2 with D2 = X0_b0^-1 X0_a0,
    g1 = g_b1 - g_a1, g2 = g_a0 - g_b0 the odometry perturbations, M1 = Ad(D2^-1 Zb X0_b1^-1), M2 = Ad(X0_a0^-1).
    g1 and g2 are correlated where their stretches of odometry overlap. Returns the symmetric (m, m) matrix of
    eps0^T Sigma^-1 eps0 with eps0 = Log(E0) (zero diagonal). share=True: also the part of Sigma that is odometry,
    tr(Sigma^-1 Sigma_odometry) / d, per pair: 0 when the closures' own noise is all of it, 1 when the odometry is."""
    log, _, Ad, inv = graph._STACKED[G.name]
    m = len(loops)
    i0, i1 = (np.array([l[k] for l in loops]) for k in (0, 1))
    Z = np.array([l[2] for l in loops])
    Cl = np.array([l[3] for l in loops])
    Xi = inv(X0)
    AdXi = Ad(Xi)
    T = lambda M: np.swapaxes(M, -1, -2)
    Q, W = np.zeros((m, m)), np.zeros((m, m))
    iu, ju = np.triu_indices(m, 1)
    for c in range(0, len(iu), chunk):
        a, b = iu[c:c + chunk], ju[c:c + chunk]
        D2 = Xi[i0[b]] @ X0[i0[a]]
        E0 = Z[a] @ Xi[i1[a]] @ X0[i1[b]] @ inv(Z[b]) @ D2
        eps = log(E0)
        D2Zb = inv(D2) @ Z[b]
        Aa, Ab = Ad(inv(E0) @ Z[a]), Ad(D2Zb)
        M1, M2 = Ad(D2Zb) @ AdXi[i1[b]], AdXi[i0[a]]
        p1, q1 = np.minimum(i1[a], i1[b]), np.maximum(i1[a], i1[b])
        p2, q2 = np.minimum(i0[a], i0[b]), np.maximum(i0[a], i0[b])
        lo, hi = np.maximum(p1, p2), np.minimum(q1, q2)
        sg = (np.sign(i1[b] - i1[a]) * np.sign(i0[a] - i0[b]) * (hi > lo))[:, None, None]
        X12 = M1 @ (sg * (S[np.maximum(hi, lo)] - S[lo])) @ T(M2)
        Sig = (Aa @ Cl[a] @ T(Aa) + Ab @ Cl[b] @ T(Ab) + M1 @ (S[q1] - S[p1]) @ T(M1) + M2 @ (S[q2] - S[p2]) @ T(M2)
               + X12 + T(X12))
        q = np.einsum("ni,ni->n", eps, np.linalg.solve(Sig, eps[..., None])[..., 0])
        Q[a, b] = Q[b, a] = q
        if share:
            own = Aa @ Cl[a] @ T(Aa) + Ab @ Cl[b] @ T(Ab)
            W[a, b] = W[b, a] = 1 - np.trace(np.linalg.solve(Sig, own), axis1=1, axis2=2) / G.dim
    return (Q, W) if share else Q


def max_clique(A):
    """Greedy maximum clique in the manner of Pattabiraman et al.'s heuristic, as PCM uses it [@mangelson2018pcm,
    pdf p. 4]: from each vertex, highest degree first, grow a clique by adding the candidate of highest degree and keeping
    only its neighbours as candidates; vertices whose degree cannot beat the best clique are skipped. Vertices are
    renumbered by falling degree and rows held as Python-int bit sets, as graph.eliminate does, so the candidate of
    highest degree is the lowest set bit.
    ponytail: heuristic, not exact; validate.py compares its size with networkx's exact max_weight_clique."""
    A = np.asarray(A, bool)
    deg = A.sum(1)
    order = np.argsort(-deg, kind="stable")
    ds = deg[order]
    Ap = A[np.ix_(order, order)]
    rows = [int.from_bytes(np.packbits(r, bitorder="little").tobytes(), "little") for r in Ap]
    best = []
    for v in range(len(order)):
        if ds[v] + 1 <= len(best):
            break
        cand = rows[v] & ((1 << int(np.sum(ds + 1 > len(best)))) - 1)
        cl = [v]
        while cand:
            u = (cand & -cand).bit_length() - 1
            cl.append(u)
            cand &= rows[u]
        if len(cl) > len(best):
            best = cl
    return sorted(int(order[v]) for v in best)


def pcm(G, X0, odo_cov, loops, alpha=0.99, S=None):
    """Pairwise consistency maximisation on loop factors (i, j, Z, L): the largest pairwise-consistent set, gate
    chi2_d(alpha), X0 the dead-reckoned poses, odo_cov the covariance of each odometry step. Returns (accepted mask
    over loops, the consistency matrix Q)."""
    S = odometry_prefix(G, X0, odo_cov) if S is None else S
    Q = pcm_consistency(G, X0, S, [(i, j, Z, np.linalg.inv(L.T @ L)) for i, j, Z, L in loops])
    A = Q <= _chi2.ppf(alpha, G.dim)
    np.fill_diagonal(A, False)
    acc = np.zeros(len(loops), bool)
    acc[max_clique(A)] = True
    return acc, Q


# ---------------- false loop closures ----------------

def inject(G, Xref, n_out, policy, rng, info_pool, group=20, min_gap=50):
    """n_out false loop closures (i, j, Z, L), i < j, whitening L drawn from info_pool (a list of L of true loops).
    'random': i, j uniform with j - i >= min_gap; Z has a translation uniform in a 2 m square (cube for SE(3), with
    the vertical and roll and pitch zero) and a heading uniform in (-pi, pi], what a matcher could return between two
    places that look alike [@sunderhauf2012switchable, pdf p. 3, policy a].
    'group': groups of `group` successive closures (i + k, j + k) that all claim the stretch from j lies on the stretch
    from i, Z = Xref_{i+k}^-1 Xref_i Xref_j^-1 Xref_{j+k} times the loop noise: consistent with each other and with the
    odometry [@sunderhauf2012switchable, pdf p. 3, policy c]."""
    one_of("policy", policy, ("random", "group"))
    n, d = len(Xref), G.dim
    out = []
    while len(out) < n_out:
        L = info_pool[rng.integers(len(info_pool))]
        if policy == "random":
            i, j = sorted(rng.choice(n, 2, replace=False))
            if j - i < min_gap:
                continue
            xi = np.zeros(d)
            xi[:2] = rng.uniform(-1, 1, 2)
            xi[2 if d == 3 else 5] = rng.uniform(-np.pi, np.pi)
            Zx = graph.exp_se2_params(*xi) if d == 3 else _pose3_xyz_yaw(xi[:3], xi[5])
            out.append((int(i), int(j), Zx, L))
        else:
            k = min(group, n_out - len(out))
            i = int(rng.integers(0, n - k))
            j = int(rng.integers(0, n - k))
            if abs(j - i) < min_gap + k:
                continue
            i, j = min(i, j), max(i, j)
            F = Xref[i] @ G.inv(Xref[j])
            for q in range(k):
                Zt = G.inv(Xref[i + q]) @ F @ Xref[j + q]
                out.append((i + q, j + q, Zt @ G.exp(np.linalg.solve(L, rng.standard_normal(d))), L))
    return out


def _pose3_xyz_yaw(t, yaw):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = t
    return T


def precision_recall(rejected, is_out):
    """Rejection precision and recall against the known labels: positives are the rejected loop closures.
    Precision is nan when nothing was rejected; recall is nan when there are no outliers."""
    tp = int(np.sum(rejected & is_out))
    prec = tp / rejected.sum() if rejected.sum() else np.nan
    rec = tp / is_out.sum() if is_out.sum() else np.nan
    return prec, rec
