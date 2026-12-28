"""Initialisation, global optimality and certificates (chapter 33): SE-Sync's pose-graph problem written as a quadratic
form, chordal rotation initialisation, the certificate matrix of a candidate solution and its minimum eigenvalue, the
duality-gap bound that eigenvalue gives, and a small Riemannian staircase that solves the semidefinite relaxation when
the certificate fails.

Problem [@rosen2019sesync, pdf p. 8, eq. 12]: F = sum_e kappa_e ||R_j - R_i R~_e||_F^2 + tau_e ||t_j - t_i - R_i t~_e||^2,
the cost graph.SyncProblem evaluates (no factor 1/2). Here the unknowns are stacked as columns of one matrix
Y = [t_0 .. t_{n-1} | R_0 .. R_{n-1}] of shape (r, n + d n), r = d for poses and r > d for the lifted problem, and
F = tr(Y M Y^T) with M = B^T B. B has d + 1 rows per edge: d for the rotation residual, one for the translation.
"""
from functools import partial

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, splu, eigsh
from . import graph
from .opt import SolveReport, at_minimum


# ---------------- the problem as a quadratic form ----------------

def sync_edges(factors, info, d):
    """SE-Sync's data from a g2o graph: edge ends, measured rotations and translations, and its isotropic weights."""
    kappa, tau = graph.sync_weights(info, d)
    Z = np.array([f[2] for f in factors])
    I, J = (np.array([f[k] for f in factors]) for k in (0, 1))
    return dict(I=I, J=J, R=Z[:, :d, :d], t=Z[:, :d, d], kappa=kappa, tau=tau, d=d, n=int(max(I.max(), J.max())) + 1)


def measurement_matrix(e):
    """B with F(Y) = ||Y B^T||_F^2. Edge k gives d rotation rows, column q of sqrt(kappa) (E_Rj - E_Ri R~) and one
    translation row sqrt(tau) (e_tj - e_ti - E_Ri t~)^T, so that Y applied to them gives the two residuals.
    # eq-certify-M"""
    I, J, Rm, tm, d, n = e["I"], e["J"], e["R"], e["t"], e["d"], e["n"]
    m = len(I)
    sk, st = np.sqrt(e["kappa"]), np.sqrt(e["tau"])
    rows, cols, vals = [], [], []
    for q in range(d):                                    # rotation rows (d + 1) k + q
        row = (d + 1) * np.arange(m) + q
        rows += [row]; cols += [n + d * J + q]; vals += [sk]
        for l in range(d):
            rows += [row]; cols += [n + d * I + l]; vals += [-sk * Rm[:, l, q]]
    row = (d + 1) * np.arange(m) + d                      # translation row
    rows += [row, row]; cols += [J, I]; vals += [st, -st]
    for l in range(d):
        rows += [row]; cols += [n + d * I + l]; vals += [-st * tm[:, l]]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=((d + 1) * m, n + d * n))


def data_matrix(e):
    """M = B^T B, symmetric and positive semidefinite, (n + d n) square: a translation block (the weighted graph
    Laplacian), a rotation block (the connection Laplacian plus the translation terms) and their coupling."""
    B = measurement_matrix(e)
    return (B.T @ B).tocsc()


def stack(X):
    """Poses (n, d+1, d+1) -> Y = [t | R] of shape (d, n + d n)."""
    n, d = len(X), X.shape[1] - 1
    return np.hstack([X[:, :d, d].T, np.concatenate(list(X[:, :d, :d]), axis=1)])


def unstack(Y, n):
    """Y (d, n + d n) -> poses (n, d+1, d+1)."""
    d = Y.shape[0]
    X = np.zeros((n, d + 1, d + 1))
    X[:, :d, d] = Y[:, :n].T
    X[:, :d, :d] = Y[:, n:].reshape(d, n, d).transpose(1, 0, 2)
    X[:, d, d] = 1.0
    return X


def cost(M, Y):
    """F = tr(Y M Y^T)."""
    return float(np.sum(Y * (M @ Y.T).T))


def project_so(A):
    """Nearest rotation in the Frobenius norm to each (.., d, d) block: U diag(1, .., det(U V^T)) V^T. # eq-certify-project"""
    U, _, Vt = np.linalg.svd(A)
    D = np.ones(A.shape[:-1])
    D[..., -1] = np.sign(np.linalg.det(U @ Vt))
    return (U * D[..., None, :]) @ Vt


def chordal_rotations(e):
    """Chordal initialisation: minimise sum kappa ||R_j - R_i R~_ij||_F^2 over unconstrained d x d blocks with R_0 = I,
    a linear least-squares problem whose normal matrix is the connection Laplacian, then project every block onto
    SO(d). # eq-certify-chordal
    Row q of every R_i enters only the residual rows q, so the d rows share one factorisation."""
    d, n = e["d"], e["n"]
    rot = measurement_matrix(e)[np.arange(len(e["I"]) * (d + 1)) % (d + 1) < d][:, n:]     # rotation rows only
    L = (rot.T @ rot).tocsc()                                                                # connection Laplacian
    lu = splu(L[d:, d:], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    Rfree = lu.solve(-(L[d:, :d] @ np.eye(d)))            # the rows of R_1..R_{n-1}, transposed: (d (n-1), d)
    R = np.concatenate([np.eye(d), Rfree.T], axis=1)      # (d, d n)
    return project_so(R.reshape(d, n, d).transpose(1, 0, 2))


def optimal_translations(M, Y, n):
    """Y (r, n + d n) with its rotation part set -> the same Y with the translations that minimise F for those
    rotations, t_0 = 0: M_tt T^T = -M_tR R^T. # eq-certify-t"""
    Mtt, MtR = M[:n, :n], M[:n, n:]
    lu = splu(Mtt[1:, 1:].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    Y = np.array(Y, float)
    Y[:, 0] = 0.0
    Y[:, 1:n] = lu.solve(-(MtR[1:] @ Y[:, n:].T)).T
    return Y


def from_rotations(M, R, n):
    """Rotations (n, d, d) -> Y = [t | R] with the optimal translations."""
    d = R.shape[1]
    return optimal_translations(M, np.hstack([np.zeros((d, n)), np.concatenate(list(R), axis=1)]), n)


def chordal_start(factors, n=None):
    """Start poses (n, d+1, d+1) for a pose graph, from its measurements alone: chordal rotations, then the best translations
    for them, two linear solves [@rosen2019sesync]. factors is the list (i, j, Z, L) of graph.read_g2o; pose 0 is the identity.
    It does not depend on the odometry chain, whose error grows with its length, so take it when the given start is far
    off or when a solve from it does not converge. A start is all it is: refine it with solve.solve. Every pose has to be
    connected to pose 0 by measurements. A wrong loop closure pulls on it as on any least-squares estimate."""
    d = factors[0][2].shape[0] - 1
    e = sync_edges(factors, np.array([L.T @ L for *_, L in factors]), d)
    n = max(n or 0, e["n"])
    parts = connected_components(sp.coo_matrix((np.ones(len(e["I"])), (e["I"], e["J"])), shape=(n, n)), directed=False)[0]
    if parts > 1:
        raise ValueError(f"the graph has {parts} parts that no measurement connects, so there is no common frame to start in")
    return unstack(from_rotations(data_matrix(e), chordal_rotations(e), n), n)


# ---------------- the certificate ----------------

def multipliers(M, Y, n, d, nt=None):
    """Lagrange multipliers of the constraints Y_i^T Y_i = I at a critical point: Lambda_i = Sym(Y_i^T (Y M)_i), with
    (Y M)_i the d columns of Y M that belong to rotation i [@rosen2019sesync, pdf p. 37, eq. 119]. # eq-certify-lambda
    nt: number of translation columns in Y (n, or 0 for a rotation-only problem)."""
    nt = n if nt is None else nt
    G = (M @ Y.T).T[:, nt:]                               # (r, d n)
    r = Y.shape[0]
    Yi = Y[:, nt:].reshape(r, n, d).transpose(1, 0, 2)    # (n, r, d)
    Gi = G.reshape(r, n, d).transpose(1, 0, 2)
    A = np.einsum("nra,nrb->nab", Yi, Gi)
    return 0.5 * (A + np.swapaxes(A, 1, 2))


def certificate_matrix(M, Y, n, d, nt=None):
    """S = M - Diag(0_n, Lambda_0, .., Lambda_{n-1}). The candidate is a global optimum of the relaxation when S is
    positive semidefinite (Rosen et al., Theorem 7); the translation rows carry no multiplier. # eq-certify-S"""
    nt = n if nt is None else nt
    Lam = multipliers(M, Y, n, d, nt)
    row = nt + d * np.arange(n)[:, None, None] + np.arange(d)[:, None]
    row, col = np.broadcast_to(row, Lam.shape), np.broadcast_to(np.swapaxes(row, 1, 2), Lam.shape)
    return (M - sp.csc_matrix((Lam.ravel(), (row.ravel(), col.ravel())), shape=M.shape)).tocsc(), Lam


def _below(Sg, B, sigma):
    """Number of eigenvalues of the reduced certificate below sigma, by Sylvester's law of inertia: SuperLU with
    diagonal pivots only and a symmetric ordering is an L D L^T of Sg - sigma B, and its translation block is
    positive definite, so the negative pivots count the eigenvalues of the Schur complement below sigma."""
    lu = splu((Sg - sigma * B).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
              options=dict(SymmetricMode=True))
    assert (lu.perm_r == lu.perm_c).all(), "SuperLU pivoted off the diagonal"
    return int(np.sum(lu.U.diagonal() < 0))


def min_eigenvalue(S, n, d, k=None, delta=1e-6, translations=True):
    """Smallest eigenvalues of the reduced certificate S~ = S_RR - S_Rt S_tt^+ S_tR (translations eliminated, the
    matrix of Rosen et al. Theorem 7) without forming it: they are the finite eigenvalues of the pencil (S_g, B), S_g
    being S with pose 0's translation removed and B = Diag(0, I_dn). # eq-certify-mineig
    A shift sigma = -delta is moved down by factors of 10 until no eigenvalue lies below it (counted by _below). Then
    (S~ - sigma I)^-1 is positive definite, its largest eigenvalues 1 / (lambda - sigma) belong to the smallest lambda,
    and it is the rotation block of (S_g - sigma B)^-1, so ARPACK gets it as an ordinary symmetric operator. (Given the
    pencil itself, ARPACK iterates in the inner product of the singular B, does not see the translation components
    that rounding feeds in, and can stop with error -9999.) With
    translations=False, S is a rotation-only certificate (d n square) and B = I. Returns (eigenvalues ascending,
    eigenvectors of the pencil, sigma used)."""
    k = k or d + 2
    if translations:
        Sg = S[1:, 1:].tocsc()
        B = sp.diags(np.r_[np.zeros(n - 1), np.ones(d * n)]).tocsc()
    else:
        Sg, B = S.tocsc(), sp.identity(S.shape[0], format="csc")
    sigma = -delta
    while _below(Sg, B, sigma) > 0:
        sigma *= 10
    N, nt = d * n, Sg.shape[0] - d * n                    # nt translation unknowns come first
    lu = splu((Sg - sigma * B).tocsc())
    lift = lambda u: lu.solve(np.concatenate([np.zeros((nt,) + u.shape[1:]), u]))
    th, U = eigsh(LinearOperator((N, N), matvec=lambda u: lift(u.ravel())[nt:], dtype=float), k=k, which="LA",
                  ncv=min(N, max(2 * k + 1, 20)))
    o = np.argsort(-th)
    return sigma + 1 / th[o], lift(U[:, o]) / th[o], sigma


def gap_bound(F, lam_min, n, d):
    """Upper bound on F - p*_SDP, hence on F - p*_MLE: tr(Q Z) = tr(S Z) + tr(Lambda) >= lam_min tr(Z) + F for every
    feasible Z, and tr(Z) = d n. # eq-certify-gap"""
    return max(0.0, -lam_min * d * n)


def certify(M, Y, n, d, eta):
    """Certificate of a candidate Y (translations optimal for its rotations): returns dict with F, the smallest
    eigenvalues of S~, whether lam_min >= -eta, and the gap bound."""
    S, Lam = certificate_matrix(M, Y, n, d)
    w, V, sigma = min_eigenvalue(S, n, d)
    F = cost(M, Y)
    return dict(F=F, lam=w, V=V, ok=bool(w[0] >= -eta), gap=gap_bound(F, w[0], n, d), S=S)


def dense_reduced(S, n):
    """The reduced certificate S~ formed explicitly (dense), for checking min_eigenvalue with LAPACK on graphs of a
    few thousand poses: S_RR - S_Rt S_tt^-1 S_tR with pose 0's translation removed."""
    Stt, StR, SRR = S[1:n, 1:n].tocsc(), S[1:n, n:], S[n:, n:]
    lu = splu(Stt, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    X = lu.solve(StR.toarray())
    D = SRR.toarray() - StR.T @ X
    return 0.5 * (D + D.T)


# ---------------- the lifted problem and the Riemannian staircase ----------------

def _gens(r, d):
    """Basis of the part of so(r) that moves the first d columns: E_ba - E_ab for a < b, a < d. Generators with both
    indices >= d leave Q[:, :d] unchanged and are left out, so r d - d (d + 1) / 2 directions remain, the dimension
    of St(d, r)."""
    out = []
    for a in range(min(d, r)):
        for b in range(a + 1, r):
            G = np.zeros((r, r)); G[a, b], G[b, a] = -1.0, 1.0
            out.append(G)
    return out


class LiftedSync:
    """SE-Sync's problem with each rotation replaced by Y_i = Q_i[:, :d], Q_i in SO(r), and translations in R^r: the
    Burer-Monteiro factorisation of the relaxation at rank r [@rosen2019sesync, pdf p. 15, Problem 9], as a problem
    for opt.solve. State: (T (n, r), Q (n, r, r)); pose 0 held. Tangent per pose: dt (r) and
    the so(r) coordinates of Q Cay(Omega)."""

    def __init__(self, e, r):
        self.e, self.r, self.d, self.n = e, r, e["d"], e["n"]
        self.G = np.array(_gens(r, self.d))
        self.k = r + len(self.G)
        self.sk, self.st = np.sqrt(e["kappa"])[:, None, None], np.sqrt(e["tau"])[:, None]

    def residual(self, x):
        T, Q = x
        e, d = self.e, self.d
        Yi, Yj = Q[e["I"], :, :d], Q[e["J"], :, :d]
        rot = self.sk * (Yj - Yi @ e["R"])
        tra = self.st * (T[e["J"]] - T[e["I"]] - np.einsum("mab,mb->ma", Yi, e["t"]))
        return np.hstack([rot.reshape(len(rot), -1), tra])

    def jacobian(self, x):
        T, Q = x
        e, d, r, k = self.e, self.d, self.r, self.k
        m = len(e["I"])
        w = r * d + r
        Ji, Jj = np.zeros((m, w, k)), np.zeros((m, w, k))
        Ji[:, r * d:, :r] = -self.st[:, :, None] * np.eye(r)
        Jj[:, r * d:, :r] = self.st[:, :, None] * np.eye(r)
        Qi, Qj = Q[e["I"]], Q[e["J"]]
        for q, Gq in enumerate(self.G):                   # d(Q Cay(Omega))[:, :d] = Q G[:, :d] at Omega = 0
            Ei, Ej = Qi @ Gq[:, :d], Qj @ Gq[:, :d]
            Jj[:, :r * d, r + q] = (self.sk * Ej).reshape(m, -1)
            Ji[:, :r * d, r + q] = (-self.sk * (Ei @ e["R"])).reshape(m, -1)
            Ji[:, r * d:, r + q] = -self.st * np.einsum("mab,mb->ma", Ei, e["t"])
        rows, cols, vals = [], [], []
        a, c = np.repeat(np.arange(w), k), np.tile(np.arange(k), w)
        for P, Mb in ((e["I"], Ji), (e["J"], Jj)):
            keep = P > 0
            rows.append((w * np.flatnonzero(keep)[:, None] + a).ravel())
            cols.append((k * (P[keep, None] - 1) + c).ravel())
            vals.append(Mb[keep].reshape(-1))
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(w * m, k * (self.n - 1)))

    def retract(self, x, dx):
        T, Q = x
        D = dx.reshape(-1, self.k)
        Om = np.einsum("nq,qab->nab", D[:, self.r:], self.G)
        I = np.eye(self.r)
        Cay = np.linalg.solve(I - 0.5 * Om, I + 0.5 * Om)   # Cayley map, derivative Omega at 0
        T, Q = T.copy(), Q.copy()
        T[1:] += D[:, :self.r]
        Q[1:] = Q[1:] @ Cay
        return T, Q

    def to_Y(self, x):
        T, Q = x
        return np.hstack([T.T, np.concatenate(list(Q[:, :, :self.d]), axis=1)])


def complete_so(Yi):
    """Blocks Y_i (n, r, d) with orthonormal columns -> Q_i in SO(r) whose first d columns are Y_i."""
    n, r, d = Yi.shape
    rng = np.random.default_rng(0)
    A = np.concatenate([Yi, rng.standard_normal((n, r, r - d))], axis=2)
    Q, Rq = np.linalg.qr(A)
    Q = Q * np.sign(np.diagonal(Rq, axis1=1, axis2=2))[:, None, :]   # first d columns equal Y_i
    Q[:, :, -1] *= np.sign(np.linalg.det(Q))[:, None] if r > d else 1.0
    return Q


def lift_state(Y, n, d, r):
    """Y (r', n + d n) with r' <= r -> the state (T, Q) of LiftedSync at rank r (zero rows appended)."""
    Yr = np.vstack([Y, np.zeros((r - Y.shape[0], Y.shape[1]))])
    Yi = Yr[:, n:].reshape(r, n, d).transpose(1, 0, 2)
    return Yr[:, :n].T.copy(), complete_so(Yi)


def round_solution(Y, n, d):
    """Rank-d rounding [@rosen2019sesync, pdf p. 18, Algorithm 2]: the top d right singular directions of the rotation
    part, the sign that makes most blocks proper rotations, then each block projected onto SO(d). # eq-certify-round"""
    U, s, Vt = np.linalg.svd(Y[:, n:], full_matrices=False)
    R = (s[:d, None] * Vt[:d]).reshape(d, n, d).transpose(1, 0, 2)
    if np.sum(np.linalg.det(R) > 0) < np.ceil(n / 2):
        R[:, -1, :] *= -1
    return project_so(R)


def staircase(e, M, Y, eta, r_max=None, step0=1e-2):
    """The Riemannian staircase [@rosen2019sesync, pdf p. 16, Algorithm 1]: at rank r, certify; if the certificate's
    smallest eigenvalue is below -eta, add a row, step along its eigenvector until F falls, and solve the lifted
    problem with newton. Returns the certified Y, its rank r, and the
    certificate of every stair; the certificate of the last one holds a SolveReport under "report": stop "certificate",
    or "max_iter" when rank r_max is reached without one, cost the F of every stair."""
    if not (np.isfinite(M.data).all() and np.isfinite(Y).all()):
        raise ValueError("staircase: M or Y is not finite, so there is no cost to certify")
    n, d = e["n"], e["d"]
    r_max = r_max or d * n + 1                            # Algorithm 1 has no cap; rank dn + 1 always suffices
    stairs = []
    while True:
        c = certify(M, Y, n, d, eta)
        stairs.append(dict(r=Y.shape[0], F=c["F"], lam=float(c["lam"][0])))
        if c["ok"] or Y.shape[0] >= r_max:
            c["report"] = SolveReport(stop="certificate" if c["ok"] else "max_iter", converged=c["ok"],
                                      cost=[s["F"] for s in stairs], accepted=len(stairs) - 1)
            return Y, c, stairs
        r = Y.shape[0] + 1
        v = np.r_[0.0, c["V"][:, 0]]                      # pencil eigenvector, pose 0's translation held at 0
        v /= np.abs(v[n:]).max()
        F0, alpha = c["F"], step0
        while True:                                       # backtracking along the escape direction
            Yr = np.vstack([Y, alpha * v[None]])
            Yi = Yr[:, n:].reshape(r, n, d).transpose(1, 0, 2)
            U, _, Vt = np.linalg.svd(Yi, full_matrices=False)
            Yr[:, n:] = (U @ Vt).transpose(1, 0, 2).reshape(r, n * d)   # back onto St(d, r)
            Yr = optimal_translations(M, Yr, n)
            if cost(M, Yr) < F0 or alpha < 1e-8:
                break
            alpha /= 2
        x, _ = newton(e, M, lift_state(Yr, n, d, r), r)
        Y = optimal_translations(M, LiftedSync(e, r).to_Y(x), n)


# ---------------- simulated graphs with SE-Sync's noise model ----------------

def langevin(n, kappa, d, rng):
    """n samples of the isotropic Langevin distribution L(I, kappa) on SO(d), density proportional to
    exp(kappa tr R). kappa may be a scalar or one value per sample. For small noise the rotation vector is Gaussian with
    variance 1 / (2 kappa) per axis.

    In 2D the angle is vonMises(0, 2 kappa). In 3D the recipe of the SLAM Handbook [@carlone2026handbook, pdf p. 172],
    the same angle about a uniform axis, leaves out the volume element 1 - cos(theta) of SO(3) and draws noise sqrt(3)
    too small. Here the unit quaternion q = (w, v) is drawn instead: tr R = 3 - 4 |v|^2, so q has the Bingham density
    exp(-4 kappa |v|^2) on the sphere, sampled by rejection from an angular central Gaussian (Kent, Ganeiber and
    Mardia, 2013, arXiv:1310.8110). Exact for every kappa >= 0."""
    kappa = np.broadcast_to(np.asarray(kappa, float), (n,))
    if d == 2:
        th = rng.vonmises(0.0, 2 * kappa, n)
        c, s = np.cos(th), np.sin(th)
        return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    lam = 4 * kappa
    h = lam - 2
    b = -h + np.sqrt(h * h + 2 * lam)                  # 1 / b + 3 / (b + 2 lam) = 1, the best envelope
    b = np.where(h > 0, 2 * lam / (h + np.sqrt(h * h + 2 * lam)), b)       # the same root without cancellation
    q, todo = np.empty((n, 4)), np.arange(n)
    while len(todo):
        lt, bt = lam[todo], b[todo]
        om = 1 + 2 * lt / bt                           # precision of v in the proposal; w has 1
        x = rng.standard_normal((len(todo), 4))
        x[:, 1:] /= np.sqrt(om)[:, None]
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        v2 = (x[:, 1:] ** 2).sum(1)
        g = 1 + 2 * lt * v2 / bt                       # x^T Omega x
        ok = np.log(rng.random(len(todo))) < -lt * v2 + 2 * np.log(g * bt / 4) + (4 - bt) / 2
        q[todo[ok]] = x[ok]
        todo = todo[~ok]
    from ..core.pose import quat_to_R
    return np.array([quat_to_R(p) for p in q])


def cube(s, p_lc, kappa, tau, rng):
    """SE-Sync's cube scenario [@rosen2019sesync, pdf p. 20]: a robot visits the s^3 points of a unit lattice along a
    path that sweeps rows and layers back and forth, odometry between consecutive poses, and a loop closure between
    every other pair of lattice neighbours with probability p_lc. Orientations are drawn uniformly. Measurements
    follow the generative model (6.8) of the Handbook. Returns the true poses and the edge dict of sync_edges."""
    from scipy.spatial.transform import Rotation
    pts = []
    for z in range(s):
        ys = range(s) if z % 2 == 0 else range(s - 1, -1, -1)
        for k, y in enumerate(ys):
            xs = range(s) if (z * s + k) % 2 == 0 else range(s - 1, -1, -1)
            pts += [(x, y, z) for x in xs]
    p = np.array(pts, float)
    n = len(p)
    R = Rotation.random(n, random_state=int(rng.integers(1 << 31))).as_matrix()
    R = R[0].T @ R                                        # pose 0 at the identity
    p = (p - p[0]) @ np.eye(3)
    index = {tuple(q): i for i, q in enumerate(pts)}
    pairs = [(i, i + 1) for i in range(n - 1)]
    for i, q in enumerate(pts):
        for ax in range(3):
            nb = list(q); nb[ax] += 1
            j = index.get(tuple(nb))
            if j is not None and abs(i - j) > 1 and rng.random() < p_lc:
                pairs.append((min(i, j), max(i, j)))
    I, J = (np.array(a) for a in zip(*pairs))
    m = len(I)
    Rt = np.swapaxes(R[I], 1, 2) @ R[J] @ langevin(m, kappa, 3, rng)
    tt = np.einsum("mba,mb->ma", R[I], p[J] - p[I]) + rng.standard_normal((m, 3)) / np.sqrt(tau)
    X = np.zeros((n, 4, 4)); X[:, :3, :3], X[:, :3, 3], X[:, 3, 3] = R, p, 1.0
    return X, dict(I=I, J=J, R=Rt, t=tt, kappa=np.full(m, float(kappa)), tau=np.full(m, float(tau)), d=3, n=n)


# ---------------- Riemannian Newton: the Hessian is the certificate matrix on the tangent space ----------------

def _tangent_maps(prob, x):
    """For each row a of Y, the sparse map P_a from tangent coordinates (per free pose: dt in R^r, then the so(r)
    coordinates of LiftedSync) to row a of dY. dY_i = Q_i G_q[:, :d] for rotation coordinate q."""
    T, Q = x
    r, d, n, k = prob.r, prob.d, prob.n, prob.k
    p = len(prob.G)
    N, K = n + d * n, k * (n - 1)
    free = np.arange(1, n)
    W = np.einsum("nab,qbc->nqac", Q[1:], prob.G[:, :, :d])          # (n-1, p, r, d)
    rr = np.broadcast_to(n + d * free[:, None, None] + np.arange(d)[None, None, :], (n - 1, p, d))
    cc = np.broadcast_to(k * (free - 1)[:, None, None] + r + np.arange(p)[None, :, None], (n - 1, p, d))
    out = []
    for a in range(r):
        rows = np.r_[free, rr.ravel()]
        cols = np.r_[k * (free - 1) + a, cc.ravel()]
        vals = np.r_[np.ones(n - 1), W[:, :, a, :].ravel()]
        out.append(sp.csr_matrix((vals, (rows, cols)), shape=(N, K)))
    return out


def newton(e, M, x, r=None, g_tol=1e-9, g_abs=0.0, max_iter=100):
    """Damped Riemannian Newton on F = tr(Y M Y^T) over translations and Y_i = Q_i[:, :d], at rank r. # eq-certify-newton
    Gradient g = P^T vec(2 Y M); Hessian H = 2 P^T (I_r (x) S) P with S = M - Diag(0, Lambda(Y)) the certificate
    matrix: Gauss-Newton's Hessian is 2 P^T (I (x) M) P, the same without the multipliers. Each step solves
    (H + mu I) dx = -g with mu raised until H + mu I factors with positive pivots and the cost falls by a fraction of
    the model's prediction. Stops when max |g| <= g_tol times max |g| at the start or <= g_abs, when no damping gives
    a decrease (the cost is at rounding), after max_iter steps, when the translations are not determined, or when the cost
    or the gradient is not finite.
    Returns the state and a SolveReport (stop "gradient", "damping", "max_iter", "singular" or "not finite") with cost,
    max |g| per step (key "grad") and the number of steps (key "steps")."""
    d, n = e["d"], e["n"]
    prob = LiftedSync(e, r or d)
    Y = prob.to_Y(x)
    F = cost(M, Y)
    hist = SolveReport(cost=[F], finite=bool(np.isfinite(F)), unknowns=prob.k * (n - 1))
    hist["grad"], hist["steps"] = [], 0
    mu, g0 = None, None
    for _ in range(max_iter):
        Ps = _tangent_maps(prob, x)
        G2 = 2 * (M @ Y.T).T
        g = sum(P.T @ G2[a] for a, P in enumerate(Ps))
        gm = np.abs(g).max()
        hist["grad"].append(float(gm))
        if not (np.isfinite(gm) and hist["finite"]):               # the damping loop below would not end
            hist.stop = "not finite"
            return x, hist
        g0 = g0 or gm
        if gm <= max(g_tol * g0, g_abs):
            hist.stop, hist.converged = "gradient", True
            break
        S, _ = certificate_matrix(M, Y, n, d)
        H = sum(P.T @ S @ P for P in Ps) * 2
        H = (0.5 * (H + H.T)).tocsc()
        mu = mu if mu is not None else 1e-12 * H.diagonal().max()
        while True:
            A = (H + mu * sp.identity(H.shape[0])).tocsc()
            try:
                lu = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
                pd = (lu.perm_r == lu.perm_c).all() and (lu.U.diagonal() > 0).all()
            except RuntimeError:
                pd = False
            if pd:
                dx = lu.solve(-g)
                xn = prob.retract(x, dx)
                try:
                    Yn = optimal_translations(M, prob.to_Y(xn), n)
                except RuntimeError as err:                        # no measurements join the parts of the graph
                    hist.stop, hist.singular = "singular", True
                    hist.failures.append((hist["steps"], str(err)))
                    return x, hist
                Fn = cost(M, Yn)
                pred = -(g @ dx + 0.5 * dx @ (H @ dx))
                if Fn < F and (F - Fn) >= 1e-4 * pred:
                    break
            mu = max(mu * 10, 1e-14)
            hist.rejected += 1
            if mu > 1e20:
                hist.stop = "damping"
                hist.converged = at_minimum(g, H.diagonal(), F, lambda m: splu((H + m * sp.diags(H.diagonal())).tocsc()).solve(-g))
                return x, hist.normal_at(partial(_gauss_newton, prob, M, x))
        xn = (Yn[:, :n].T.copy(), xn[1])
        x, Y, F = xn, Yn, Fn
        hist["cost"].append(F)
        hist.mu.append(mu)
        hist["steps"] += 1
        hist.accepted += 1
        mu = max(mu / 10, 1e-14)
    return x, hist.normal_at(partial(_gauss_newton, prob, M, x))


def _gauss_newton(prob, M, x):
    """P^T (I_r (x) M) P at x: the Gauss-Newton matrix of F = tr(Y M Y^T), without the multipliers, so that it loses rank only
    when a direction changes no residual."""
    return sum(P.T @ M @ P for P in _tangent_maps(prob, x))
