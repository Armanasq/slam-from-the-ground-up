"""2D landmark SLAM (chapter 06): a range-bearing simulator, EKF-SLAM, FastSLAM 1.0, data association (chi-square
gating, nearest neighbour, joint compatibility branch and bound) and the same data as a least-squares problem that
slamfoundry.opt solves.

Conventions:
- a pose is x = (x, y, theta) in the world frame, a landmark l = (lx, ly)
- odometry u = (dx, dy, dtheta) is the motion from pose k to pose k+1 in the frame of pose k, so
  x_{k+1} = x_k (+) u (eq-slam2d-motion), and u ~ N(u_true, Q) with Q diagonal in that frame
- a measurement is z = (range, bearing), the bearing relative to the heading, wrapped to [-pi, pi) (eq-slam2d-obs)
- filter innovations are measurement minus prediction (chapter 04); least-squares residuals are prediction minus
  measurement (chapter 05). Angles are wrapped in both
- the EKF-SLAM state is (robot, landmark slot 0, slot 1, ...), slots in the order landmarks were first seen
"""
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy import stats
from . import filters

TAU = 2 * np.pi


class chi2:
    """SciPy's chi-square quantile, looked up once per argument: it takes 0.1 ms, more than the test it is for."""
    ppf = staticmethod(lru_cache(None)(stats.chi2.ppf))


def wrap(a):
    return (np.asarray(a) + np.pi) % TAU - np.pi


# ---------------- models ----------------

def compose(x, u):
    """x (+) u: apply the body-frame motion u at pose x. Works on stacks (..., 3). # eq-slam2d-motion"""
    x, u = np.asarray(x, float), np.asarray(u, float)
    c, s = np.cos(x[..., 2]), np.sin(x[..., 2])
    return np.stack([x[..., 0] + c * u[..., 0] - s * u[..., 1], x[..., 1] + s * u[..., 0] + c * u[..., 1],
                     wrap(x[..., 2] + u[..., 2])], -1)


def motion_jac(x, u):
    """Jacobians F = d(x (+) u)/dx and G = d(x (+) u)/du, both 3 x 3."""
    c, s = np.cos(x[2]), np.sin(x[2])
    F = np.array([[1, 0, -s * u[0] - c * u[1]], [0, 1, c * u[0] - s * u[1]], [0, 0, 1.0]])
    G = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return F, G


def between(xa, xb):
    """The motion from xa to xb in the frame of xa, the inverse of compose: compose(xa, between(xa, xb)) = xb."""
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    c, s = np.cos(xa[..., 2]), np.sin(xa[..., 2])
    dx, dy = xb[..., 0] - xa[..., 0], xb[..., 1] - xa[..., 1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy, wrap(xb[..., 2] - xa[..., 2])], -1)


def observe(x, l):
    """Range and bearing of landmark l from pose x, with the Jacobians Hx (2 x 3) and Hl (2 x 2). Works on stacks
    (..., 3) and (..., 2). # eq-slam2d-obs"""
    x, l = np.asarray(x, float), np.asarray(l, float)
    dx, dy = l[..., 0] - x[..., 0], l[..., 1] - x[..., 1]
    q = dx**2 + dy**2
    r = np.sqrt(q)
    z = np.stack([r, wrap(np.arctan2(dy, dx) - x[..., 2])], -1)
    Hl = np.stack([np.stack([dx / r, dy / r], -1), np.stack([-dy / q, dx / q], -1)], -2)
    Hx = np.concatenate([-Hl, np.stack([np.zeros_like(r), -np.ones_like(r)], -1)[..., None]], -1)
    return z, Hx, Hl


def inverse_observe(x, z):
    """The landmark that pose x sees at z, with the Jacobians Gx (2 x 3) and Gz (2 x 2). Works on stacks."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    a = x[..., 2] + z[..., 1]
    c, s, r = np.cos(a), np.sin(a), z[..., 0]
    l = np.stack([x[..., 0] + r * c, x[..., 1] + r * s], -1)
    one, zero = np.ones_like(r), np.zeros_like(r)
    Gx = np.stack([np.stack([one, zero, -r * s], -1), np.stack([zero, one, r * c], -1)], -2)
    Gz = np.stack([np.stack([c, -r * s], -1), np.stack([s, r * c], -1)], -2)
    return l, Gx, Gz


# ---------------- the simulator ----------------

def make_world(n_sites=30, radius=15.0, offset=(1.5, 5.0), min_sep=3.0, twin=None, seed=0):
    """Landmarks around a circular route of the given radius centred on (0, radius), so the route starts at the origin
    heading along +x. Sites lie 1.5 to 5 m inside or outside the circle and at least min_sep apart. With twin = d each
    site holds two landmarks d apart along a random direction: ambiguous on purpose. Returns (landmarks (n, 2),
    site index of each landmark)."""
    rng = np.random.default_rng(seed)
    sites = []
    while len(sites) < n_sites:
        a, d = rng.uniform(0, TAU), rng.uniform(*offset) * rng.choice([-1, 1])
        p = np.array([0, radius]) + (radius + d) * np.array([np.sin(a), -np.cos(a)])
        if all(np.hypot(*(p - q)) >= min_sep for q in sites):
            sites.append(p)
    sites = np.array(sites)
    if twin is None:
        return sites, np.arange(n_sites)
    b = rng.uniform(0, np.pi, n_sites)
    e = 0.5 * twin * np.stack([np.cos(b), np.sin(b)], 1)
    return np.concatenate([sites - e, sites + e]), np.tile(np.arange(n_sites), 2)


def simulate(L, n_steps=235, steps_per_loop=188, radius=15.0, sig_u=(0.02, 0.01, 0.4), sig_z=(0.1, 1.0),
             max_range=6.0, p0_sig=1e-3, seed=0):
    """Drive the circle in n_steps equal arcs (steps_per_loop per lap), measure odometry with noise sig_u (m, m, deg)
    per step and the range and bearing (sig_z: m, deg) of every landmark within max_range at every pose, the first
    pose included. The start is the origin, known to p0_sig (m and rad) in every axis. Returns a dict: x (K+1, 3) true
    poses, u (K, 3) measured odometry, obs: list of (ids, z) per pose, Q, R, P0, L."""
    rng = np.random.default_rng(seed)
    dth = TAU / steps_per_loop
    u_true = np.array([radius * np.sin(dth), radius * (1 - np.cos(dth)), dth])   # an exact arc of the circle
    x = np.zeros((n_steps + 1, 3))
    for k in range(n_steps):
        x[k + 1] = compose(x[k], u_true)
    Q = np.diag([sig_u[0] ** 2, sig_u[1] ** 2, np.radians(sig_u[2]) ** 2])
    R = np.diag([sig_z[0] ** 2, np.radians(sig_z[1]) ** 2])
    u = u_true + rng.normal(size=(n_steps, 3)) * np.sqrt(np.diag(Q))
    obs = []
    for k in range(n_steps + 1):
        z, _, _ = observe(x[k], L)
        ids = np.flatnonzero(z[:, 0] < max_range)
        zk = z[ids] + rng.normal(size=(len(ids), 2)) * np.sqrt(np.diag(R))
        zk[:, 1] = wrap(zk[:, 1])
        obs.append((ids, zk))
    return dict(x=x, u=u, obs=obs, Q=Q, R=R, P0=np.eye(3) * p0_sig**2, L=np.asarray(L, float))


# ---------------- EKF-SLAM ----------------

def ekf_predict(mu, P, u, Q, lin=None):
    """Move the robot block: O(n), because only the three robot rows and columns of P change, so P is changed in
    place (a copy alone would cost O(n^2)). lin: the pose the Jacobians are taken at (the ideal EKF passes the
    truth). # eq-ekfslam-predict"""
    F, G = motion_jac(mu[:3] if lin is None else lin, u)
    mu = mu.copy()
    mu[:3] = compose(mu[:3], u)
    P[:3] = F @ P[:3]
    P[:, :3] = P[:, :3] @ F.T
    P[:3, :3] += G @ Q @ G.T
    return mu, P


def ekf_update(mu, P, z, j, R, lin=None):
    """One range-bearing measurement z of landmark slot j. H has non-zero columns only for the robot and slot j, so
    P H^T takes five columns of P, O(n); the covariance update P - K S K^T touches all of P, O(n^2).
    lin: a state vector to take the Jacobians at instead of mu. Returns mu, P, innovation, S. # eq-ekfslam-update"""
    c = np.r_[0, 1, 2, 3 + 2 * j, 4 + 2 * j]
    zhat, Hx, Hl = observe(mu[:3], mu[c[3:]])
    if lin is not None:
        _, Hx, Hl = observe(lin[:3], lin[c[3:]])
    H = np.hstack([Hx, Hl])
    PHt = P[:, c] @ H.T
    S = H @ PHt[c] + R
    K = np.linalg.solve(S, PHt.T).T
    nu = z - zhat
    nu[1] = wrap(nu[1])
    mu = mu + K @ nu
    mu[2] = wrap(mu[2])
    P = P - K @ S @ K.T
    return mu, 0.5 * (P + P.T), nu, S


def ekf_augment(mu, P, z, R, lin=None):
    """Add a landmark first seen at z: l = g(x, z), with its covariance and its correlation with everything already in
    the state, P_lx = Gx P_rx. lin = (pose, z) to take Gx and Gz at instead of the estimate. # eq-ekfslam-augment"""
    l, Gx, Gz = inverse_observe(mu[:3], z)
    if lin is not None:
        _, Gx, Gz = inverse_observe(*lin)
    Plx = Gx @ P[:3]
    Pll = Gx @ P[:3, :3] @ Gx.T + Gz @ R @ Gz.T
    n = len(mu)
    Pn = np.empty((n + 2, n + 2))
    Pn[:n, :n], Pn[n:, :n], Pn[:n, n:], Pn[n:, n:] = P, Plx, Plx.T, Pll
    return np.r_[mu, l], Pn


def decorrelate(P):
    """Keep the robot's 3 x 3 block and each landmark's 2 x 2 block; delete every cross-correlation."""
    D = np.zeros_like(P)
    D[:3, :3] = P[:3, :3]
    for s in range(3, len(P), 2):
        D[s:s + 2, s:s + 2] = P[s:s + 2, s:s + 2]
    return D


def run_ekf(sim, ideal=False, block_diag=False, update=ekf_update, stop=None, wrong=None, keep=None, assoc_fn=None):
    """EKF-SLAM with known data association over a simulate() run.
    ideal: take every Jacobian at the true state (Huang et al.'s ideal EKF, a control, not an estimator).
    block_diag: delete all cross-correlations after every step (the error chapter 06 measures).
    stop: return after the prediction to pose `stop`, before its measurements are used.
    wrong: (pose k, true id, id used): use one measurement of that landmark as a measurement of another.
    keep: record the robot and the map every `keep` poses.
    assoc_fn: (mu, P, Z, R) -> slot per measurement or -1 for a new landmark, used instead of the true ids; ids then
    holds the true landmark of the measurement that created each slot.
    Returns a dict: mu, P, slot (landmark id -> slot), pose (K+1, 3), Ppose (K+1, 3, 3), frames."""
    x_t, L_t, R = sim["x"], sim["L"], sim["R"]
    mu, P = x_t[0].copy(), sim["P0"].copy()
    slot, ids_of = {}, []
    pose, Ppose, frames = [], [], []
    K = len(sim["u"])
    for k in range(K + 1):
        if k:
            mu, P = ekf_predict(mu, P, sim["u"][k - 1], sim["Q"], lin=x_t[k - 1] if ideal else None)
        if k == stop:
            return dict(mu=mu, P=P, slot=slot, ids=np.array(ids_of, int))
        ids_k, Z = sim["obs"][k]
        chosen = assoc_fn(mu, P, Z, R) if assoc_fn is not None and len(Z) else None
        for a, (i, z) in enumerate(zip(ids_k, Z)):
            j_used = wrong[2] if wrong is not None and wrong[0] == k and wrong[1] == i else i
            if chosen is not None:
                if chosen[a] >= 0:
                    mu, P = update(mu, P, z, chosen[a], R)[:2]
                else:
                    mu, P = ekf_augment(mu, P, z, R)
                    ids_of.append(i)
                continue
            if j_used in slot:
                kw = dict(lin=np.r_[x_t[k], L_t[ids_of].ravel()]) if ideal else {}
                mu, P = update(mu, P, z, slot[j_used], R, **kw)[:2]
            else:
                mu, P = ekf_augment(mu, P, z, R, lin=(x_t[k], observe(x_t[k], L_t[i])[0]) if ideal else None)
                slot[i] = len(ids_of)
                ids_of.append(i)
        if block_diag:
            P = decorrelate(P)
        pose.append(mu[:3].copy())
        Ppose.append(P[:3, :3].copy())
        if keep and k % keep == 0:
            frames.append((k, mu.copy(), P.copy(), list(ids_of)))
    return dict(mu=mu, P=P, slot=slot, ids=np.array(ids_of, int), pose=np.array(pose), Ppose=np.array(Ppose),
                frames=frames)


# ---------------- data association ----------------

def gate(nu, S, alpha=0.99):
    """Squared Mahalanobis distance of an innovation and whether it lies inside the chi-square gate of probability
    alpha for its dimension. # eq-assoc-gate"""
    d2 = float(nu @ np.linalg.solve(S, nu))
    return d2, d2 < chi2.ppf(alpha, len(nu))


def _predict_all(mu, P, R):
    """Predicted measurement of every landmark in the state, its Jacobian blocks and innovation covariance."""
    n = (len(mu) - 3) // 2
    Lm = mu[3:].reshape(n, 2)
    zhat, Hx, Hl = observe(np.broadcast_to(mu[:3], (n, 3)), Lm)
    H = np.concatenate([Hx, Hl], 2)                                   # (n, 2, 5)
    c = np.stack([np.r_[0, 1, 2, 3 + 2 * j, 4 + 2 * j] for j in range(n)])
    Pc = P[c[:, :, None], c[:, None, :]]                              # (n, 5, 5)
    S = H @ Pc @ H.transpose(0, 2, 1) + R
    return zhat, H, c, S


def nearest_neighbour(mu, P, Z, R, alpha=0.99, gate_fn=gate):
    """Individual compatibility nearest neighbour (Neira and Tardos's ICNN): each measurement, on its own, goes to the
    landmark slot with the smallest Mahalanobis distance among those inside the gate, or -1 if none is. Two
    measurements may pick the same landmark. # eq-assoc-nn"""
    if len(mu) == 3:
        return np.full(len(Z), -1)
    zhat, _, _, S = _predict_all(mu, P, R)
    out = []
    for z in Z:
        best, best_d2 = -1, np.inf
        for j in range(len(zhat)):
            nu = z - zhat[j]
            nu[1] = wrap(nu[1])
            d2, ok = gate_fn(nu, S[j], alpha)
            if ok and d2 < best_d2:
                best, best_d2 = j, d2
        out.append(best)
    return np.array(out)


def jcbb(mu, P, Z, R, alpha=0.99, max_nodes=200000):
    """Joint compatibility branch and bound (Neira and Tardos 2001): the hypothesis with the most pairings whose stacked
    innovation passes the chi-square test of its full covariance H P H^T + R (eq-assoc-jc), ties broken by the smaller
    joint distance. A landmark is used at most once per hypothesis. Candidates for each measurement are those that
    pass the individual gate, tried nearest first. Returns (slot per measurement or -1, nodes visited)."""
    m = len(Z)
    if len(mu) == 3 or m == 0:
        return np.full(m, -1), 0
    zhat, H, c, S = _predict_all(mu, P, R)
    th1 = chi2.ppf(alpha, 2)
    cand = []
    for z in Z:
        nu = z - zhat
        nu[:, 1] = wrap(nu[:, 1])
        d2 = np.einsum("ni,ni->n", nu, np.linalg.solve(S, nu[..., None])[..., 0])
        ok = np.flatnonzero(d2 < th1)
        cand.append([(int(j), nu[j]) for j in ok[np.argsort(d2[ok])]])
    HP = {}                                    # (slot) -> H_j P, 2 x N, computed once per candidate landmark

    def hp(j):
        if j not in HP:
            HP[j] = H[j] @ P[c[j]]
        return HP[j]

    best = {"n": 0, "d2": np.inf, "h": [-1] * m}
    nodes = [0]
    thr = {}

    def joint_d2(pairs):                       # eq-assoc-jc
        js = [j for _, j in pairs]
        nu = np.concatenate([cand_nu[p] for p in pairs])
        A = np.vstack([hp(j) for j in js])                         # (2p, N)
        Ht = np.zeros((len(mu), 2 * len(js)))
        for a, j in enumerate(js):
            Ht[c[j], 2 * a:2 * a + 2] = H[j].T
        C = A @ Ht + np.kron(np.eye(len(js)), R)
        return float(nu @ np.linalg.solve(C, nu))

    cand_nu = {(i, j): v for i in range(m) for j, v in cand[i]}

    def rec(i, pairs, used, d2):
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return
        if i == m:
            if len(pairs) > best["n"] or (len(pairs) == best["n"] and d2 < best["d2"]):
                h = [-1] * m
                for a, j in pairs:
                    h[a] = j
                best.update(n=len(pairs), d2=d2, h=h)
            return
        for j, _ in cand[i]:
            if j in used:
                continue
            dd = joint_d2(pairs + [(i, j)])
            p = 2 * (len(pairs) + 1)
            if p not in thr:
                thr[p] = chi2.ppf(alpha, p)
            if dd < thr[p]:
                rec(i + 1, pairs + [(i, j)], used | {j}, dd)
        if len(pairs) + (m - i - 1) >= best["n"]:                 # the null branch can still equal the best
            rec(i + 1, pairs, used, d2)

    rec(0, [], frozenset(), 0.0)
    return np.array(best["h"]), nodes[0]


# ---------------- FastSLAM 1.0 ----------------

def run_fastslam(sim, M=100, seed=0, resample_below=0.5):
    """FastSLAM 1.0 with known data association (Montemerlo et al. 2002): each particle samples its pose from the motion
    model, keeps one 2 x 2 EKF per landmark, and is weighted by the likelihood of the measurements under its own map.
    Resamples (systematic) when the effective sample size falls below resample_below M. Vectorised over particles.
    Returns a dict: poses (K+1, M, 3), parent (K+1, M) index of each particle's parent at the previous pose, ess
    (K+1,) before resampling, the final weights, landmark means (M, n, 2), covariances (M, n, 2, 2), seen mask and the
    pose at which each landmark was first seen."""
    rng = np.random.default_rng(seed)
    R, Q, u = sim["R"], sim["Q"], sim["u"]
    n = len(sim["L"])
    X = np.repeat(sim["x"][:1], M, 0) + rng.normal(size=(M, 3)) * np.sqrt(np.diag(sim["P0"]))
    mu_l, P_l = np.zeros((M, n, 2)), np.zeros((M, n, 2, 2))
    seen, first = np.zeros(n, bool), np.full(n, -1)
    logw = np.zeros(M)
    poses, parent, ess = [], [], []
    sq = np.sqrt(np.diag(Q))
    for k in range(len(u) + 1):
        if k:
            X = compose(X, u[k - 1] + rng.normal(size=(M, 3)) * sq)      # proposal = motion model, eq-fastslam-proposal
        for i, z in zip(*sim["obs"][k]):
            if not seen[i]:
                l, _, Gz = inverse_observe(X, np.broadcast_to(z, (M, 2)))
                mu_l[:, i], P_l[:, i] = l, Gz @ R @ Gz.transpose(0, 2, 1)
                seen[i], first[i] = True, k
                continue
            zhat, _, Hl = observe(X, mu_l[:, i])
            S = Hl @ P_l[:, i] @ Hl.transpose(0, 2, 1) + R
            nu = z - zhat
            nu[:, 1] = wrap(nu[:, 1])
            Si = np.linalg.inv(S)
            logw += -0.5 * np.einsum("mi,mij,mj->m", nu, Si, nu) - 0.5 * np.log(np.linalg.det(TAU * S))   # eq-fastslam-weight
            Kg = P_l[:, i] @ Hl.transpose(0, 2, 1) @ Si
            mu_l[:, i] += np.einsum("mij,mj->mi", Kg, nu)
            P_l[:, i] = (np.eye(2) - Kg @ Hl) @ P_l[:, i]
        w = np.exp(logw - logw.max())
        w /= w.sum()
        ess.append(filters.ess(w))
        idx = np.arange(M)
        if ess[-1] < resample_below * M:
            idx = filters.systematic_resample(w, rng)
            X, mu_l, P_l = X[idx], mu_l[idx], P_l[idx]
            logw = np.zeros(M)
        else:
            logw = np.log(w)
        poses.append(X.copy())
        parent.append(idx)
    w = np.exp(logw - logw.max())
    return dict(poses=np.array(poses), parent=np.array(parent), ess=np.array(ess), w=w / w.sum(), mu_l=mu_l,
                P_l=P_l, seen=seen, first=first)


def distinct_ancestors(parent):
    """For the final particle set, how many distinct particles at each pose k (before resampling there) it descends
    from. parent[k] maps a particle after resampling at pose k to its index before. Returns (K+1,) counts."""
    lineage = np.arange(parent.shape[1])
    out = np.empty(len(parent), int)
    for k in range(len(parent) - 1, -1, -1):
        lineage = parent[k][lineage]
        out[k] = len(np.unique(lineage))
    return out


# ---------------- the same data as a least-squares problem ----------------

class LandmarkGraph:
    """2D landmark SLAM for slamfoundry.opt.solve: variables are the K+1 poses then the landmarks in `ids` order, stacked in
    one vector. Factors: a prior on pose 0 (P0), one odometry factor per step, r = between(x_k, x_k+1) - u, and one
    range-bearing factor per measurement, r = h(x_k, l_j) - z, each whitened by its noise. Residual blocks are padded
    to three columns so that every block is one row of the (nb, 3) array opt.solve expects."""

    def __init__(self, sim, ids=None):
        self.K = len(sim["u"])
        self.ids = np.unique(np.concatenate([o[0] for o in sim["obs"]])) if ids is None else np.asarray(ids)
        col = {int(i): a for a, i in enumerate(self.ids)}
        kk, jj, zz = [], [], []
        for k, (ids_k, z) in enumerate(sim["obs"]):
            kk += [k] * len(ids_k)
            jj += [col[int(i)] for i in ids_k]
            zz.append(z)
        self.k, self.j, self.z = np.array(kk), np.array(jj), np.concatenate(zz)
        self.u, self.x0 = sim["u"], sim["x"][0]
        w = lambda C: np.linalg.inv(np.linalg.cholesky(C))
        self.Lp, self.Lq, self.Lr = w(sim["P0"]), w(sim["Q"]), w(sim["R"])
        self.np, self.nl = 3 * (self.K + 1), 2 * len(self.ids)

    def split(self, v):
        return v[:self.np].reshape(-1, 3), v[self.np:].reshape(-1, 2)

    def residual(self, v):
        X, L = self.split(v)
        rp = self.Lp @ np.r_[X[0, :2] - self.x0[:2], wrap(X[0, 2] - self.x0[2])]
        e = between(X[:-1], X[1:]) - self.u
        e[:, 2] = wrap(e[:, 2])
        zh = observe(X[self.k], L[self.j])[0] - self.z
        zh[:, 1] = wrap(zh[:, 1])
        ro = (self.Lr @ zh.T).T
        return np.vstack([rp, (self.Lq @ e.T).T, np.c_[ro, np.zeros(len(ro))]])

    def jacobian(self, v):
        X, L = self.split(v)
        K, nb_o = self.K, len(self.k)
        rows, cols, vals = [], [], []

        def put(r0, c0, J):                    # blocks J (b, h, w) at rows r0 + (0..h), columns c0 + (0..w)
            b, h, w = J.shape
            rows.append(np.broadcast_to(r0[:, None, None] + np.arange(h)[None, :, None], J.shape).ravel())
            cols.append(np.broadcast_to(c0[:, None, None] + np.arange(w)[None, None, :], J.shape).ravel())
            vals.append(J.ravel())

        put(np.zeros(1, int), np.zeros(1, int), self.Lp[None])
        c, s = np.cos(X[:-1, 2]), np.sin(X[:-1, 2])
        d = X[1:, :2] - X[:-1, :2]
        Ja = np.zeros((K, 3, 3))                # d between(xa, xb) / d xa
        Ja[:, 0, 0], Ja[:, 0, 1], Ja[:, 1, 0], Ja[:, 1, 1], Ja[:, 2, 2] = -c, -s, s, -c, -1
        Ja[:, 0, 2] = -s * d[:, 0] + c * d[:, 1]
        Ja[:, 1, 2] = -c * d[:, 0] - s * d[:, 1]
        Jb = np.zeros((K, 3, 3))                # d between(xa, xb) / d xb
        Jb[:, 0, 0], Jb[:, 0, 1], Jb[:, 1, 0], Jb[:, 1, 1], Jb[:, 2, 2] = c, s, -s, c, 1
        r0 = 3 * (1 + np.arange(K))
        put(r0, 3 * np.arange(K), self.Lq @ Ja)
        put(r0, 3 * np.arange(1, K + 1), self.Lq @ Jb)
        _, Hx, Hl = observe(X[self.k], L[self.j])
        ro = 3 * (1 + K + np.arange(nb_o))
        put(ro, 3 * self.k, self.Lr @ Hx)
        put(ro, self.np + 2 * self.j, self.Lr @ Hl)
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(3 * (1 + K + nb_o), self.np + self.nl))

    def retract(self, v, dv):
        v = v + dv
        v[2:self.np:3] = wrap(v[2:self.np:3])
        return v

    def dead_reckoning(self, sim):
        """Odometry composed from the start, each landmark placed from its first measurement: the usual start."""
        X = [self.x0]
        for uk in self.u:
            X.append(compose(X[-1], uk))
        X = np.array(X)
        L = np.zeros((len(self.ids), 2))
        for a in range(len(self.ids)):
            b = np.flatnonzero(self.j == a)[0]
            L[a] = inverse_observe(X[self.k[b]], self.z[b])[0]
        return np.r_[X.ravel(), L.ravel()]
