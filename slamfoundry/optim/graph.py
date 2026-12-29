"""Factor graphs and pose graphs (chapter 13): the group SE(2), a pose graph on SE(2) or SE(3), the g2o file format,
elimination orderings and the fill-in they cause, marginalisation as a Schur complement, and the objective SE-Sync
certifies, used as an independent check of a solution.

Conventions are those of slamfoundry.lie and slamfoundry.opt (chapters 03 and 05): right perturbations X Exp(d), tangent order
(rho, theta), residual r = Log(Z^-1 T_i^-1 T_j), whitened by L with L^T L = information. A pose graph here is a
problem object for opt.solve. Elimination is analysed at the level of poses (blocks): a graph on n poses is a list of
n Python ints used as bit sets, adj[k] having bit m set when poses k and m share a factor.
"""
import heapq
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.stats import chi2
from ..core import lie_single as lie
from ..core.pose import R_to_quat, inv_T, quat_to_R
from . import opt
from .factors import Noise


# ---------------- SE(2) and stacked SE(3): slamfoundry.core.lie, under the names chapters 13 and 33 use ----------------
# SE(2) is 3x3 matrices with tangent (rho_x, rho_y, theta) [@sola2018micro, p. 16, eqs. 152-164]; the derivations are in
# slamfoundry.core.lie, and the SE(2) functions below are its own, bit for bit slamfoundry 1's. The _*_b names were this module's
# batched copies of slamfoundry.lie, written because lie.log_so3 took one matrix at a time.
from ..core.lie import _rot2, exp_se2, log_se2, inv_se2, Ad_se2, jr_se2, Ad_se3 as _Ad_se3_b       # noqa: E402,F401

# slamfoundry 1's batched SE(3) copies, kept as they were: they take norms and products in a different order from
# core.lie (einsum and norm(axis=-1), where lie.log_se3 and lie._q_se3 used matmul and the norm of one vector), so their
# last bits differ, and chapters 13, 14, 32 and 33 depend on them (design C.4 rule 3; tests/test_surface.py).

def _log_so3_b(R):
    w = lie.vee(R - np.swapaxes(R, -1, -2)) / 2
    c = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    out = w / lie._A(np.arctan2(np.linalg.norm(w, axis=-1), c))[..., None]
    for k in np.flatnonzero(c < 0):                    # beyond 90 deg: slamfoundry.lie's branch for angles near pi
        out[k] = lie.log_so3(R[k])
    return out


def _q_se3_b(rho, th_v):
    """lie._q_se3 for stacks (..., 3)."""
    P, W = lie.hat(rho), lie.hat(th_v)
    th = np.linalg.norm(th_v, axis=-1)[..., None, None]
    WP, PW = W @ P, P @ W
    WPW = WP @ W
    C, D, E = lie._C(th), lie._D(th), lie._E(th)
    return 0.5 * P + C * (WP + PW + WPW) - D * (W @ WP + PW @ W - 3 * WPW) - 0.5 * (D - 3 * E) * (WPW @ W + W @ WPW)


def _log_se3_b(T):
    w = _log_so3_b(T[..., :3, :3])
    return np.concatenate([np.einsum("...ij,...j->...i", lie.jl_inv_so3(w), T[..., :3, 3]), w], -1)


def _jr_inv_se3_b(xi):
    xi = -xi                                            # Jr^-1(xi) = Jl^-1(-xi)
    Ji = lie.jl_inv_so3(xi[..., 3:])
    out = np.zeros(xi.shape[:-1] + (6, 6))
    out[..., :3, :3] = out[..., 3:, 3:] = Ji
    out[..., :3, 3:] = -Ji @ _q_se3_b(xi[..., :3], xi[..., 3:]) @ Ji
    return out

# slamfoundry 1's SE(2) group: its inverse Jacobians come from np.linalg.inv, where core.lie.SE2 uses the closed-form
# inverse. Same values to rounding, different last bits, and chapters 06 and 13 depend on them (design C.4 rule 3).
SE2 = lie.Group("SE(2)", 3, exp_se2, log_se2, Ad_se2, inv_se2, jr_se2, lambda x: jr_se2(-np.asarray(x, float)),
                lambda x: np.linalg.inv(jr_se2(x)), lambda x: np.linalg.inv(jr_se2(-np.asarray(x, float))))


_STACKED = {"SE(2)": (log_se2, lambda r: np.linalg.inv(jr_se2(r)), Ad_se2, inv_se2),
            "SE(3)": (_log_se3_b, _jr_inv_se3_b, _Ad_se3_b, inv_T)}


# ---------------- the relative-pose factor and a pose graph on SE(2) or SE(3) ----------------

def between(G, Ti, Tj, Z, exact=True):
    """r = Log(Z^-1 T_i^-1 T_j) and its right Jacobians on group G (SE2 or lie.SE3). # eq-graph-between
    T_j Exp(d) gives E Exp(d), so dr/dT_j = Jr^-1(r); T_i Exp(d) gives E Exp(-Ad(T_j^-1 T_i) d), so
    dr/dT_i = -Jr^-1(r) Ad(T_j^-1 T_i). exact=False drops Jr^-1(r), as GTSAM 4.2's BetweenFactor does."""
    r = G.log(G.inv(Z) @ G.inv(Ti) @ Tj)
    Jinv = G.jr_inv(r) if exact else np.eye(G.dim)
    return r, -Jinv @ G.Ad(G.inv(Tj) @ Ti), Jinv


def _whitener(L):
    return L if not isinstance(L, Noise) else np.diag(L.L) if L.diag else L.L


class PoseGraph:
    """Poses X (n, k, k) on group G (SE2 or lie.SE3); factors (i, j, Z, L); priors (i, Z, L) with r = Log(Z^-1 T_i);
    poses in `fixed` held constant. L is the whitener itself or, safer, a factors.Noise made from sigmas, a covariance
    or an information: a covariance given as L finds nearly the same poses and variances wrong by orders of magnitude, and
    only opt.question_noise and covariance can notice it, from the residuals. The problem interface of opt.PoseGraph (residual,
    jacobian, retract), for either group; every factor is the `between` above, evaluated for all factors at once."""

    question_noise = opt.question_noise

    def layout(self, X):
        """Each free pose a variable, for SolveReport.weakest (opt.pose_layout)."""
        return opt.pose_layout(X, self.free)

    def __init__(self, G, n, factors, priors=(), fixed=(), exact=True):
        self.G, self.n, self.exact = G, n, exact
        self.factors, self.priors = ([(*f[:-1], _whitener(f[-1])) for f in fs] for fs in (factors, priors))
        self.free = [k for k in range(n) if k not in set(fixed)]
        self.col = np.full(n, -1)
        self.col[self.free] = np.arange(len(self.free))
        self.I, self.J = (np.array([f[k] for f in self.factors]) for k in (0, 1))
        self.Zinv = G.inv(np.array([f[2] for f in self.factors]))
        self.L = np.array([f[3] for f in self.factors])

    def residual(self, X):
        log, _, _, inv = _STACKED[self.G.name]
        r = np.einsum("mab,mb->ma", self.L, log(self.Zinv @ inv(X[self.I]) @ X[self.J]))
        pr = [L @ self.G.log(self.G.inv(Z) @ X[i]) for i, Z, L in self.priors]
        return np.vstack([r] + pr) if pr else r

    def jacobian(self, X):
        log, jr_inv, Ad, inv = _STACKED[self.G.name]
        d, m = self.G.dim, len(self.factors)
        r = log(self.Zinv @ inv(X[self.I]) @ X[self.J])
        Jinv = jr_inv(r) if self.exact else np.broadcast_to(np.eye(d), (m, d, d))
        blocks = [(self.I, self.L @ -Jinv @ Ad(inv(X[self.J]) @ X[self.I])), (self.J, self.L @ Jinv)]
        blocks += [(np.array([i]), (L @ self.G.jr_inv(self.G.log(self.G.inv(Z) @ X[i])))[None]) for i, Z, L in self.priors]
        rows, cols, vals, b0 = [], [], [], 0
        a, c = np.repeat(np.arange(d), d), np.tile(np.arange(d), d)
        for k, (P, M) in enumerate(blocks):
            b = np.arange(len(P)) + (0 if k < 2 else m + k - 2)
            keep = self.col[P] >= 0
            rows.append((d * b[keep, None] + a).ravel())
            cols.append((d * self.col[P][keep, None] + c).ravel())
            vals.append(M[keep].reshape(-1))
        nb = m + len(self.priors)
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(d * nb, d * len(self.free)))

    def retract(self, X, dx):
        X = X.copy()
        X[self.free] = X[self.free] @ self.G.exp(dx.reshape(-1, self.G.dim))
        return X

    def covariance(self, X, poses, kernel=opt.L2):
        """Marginal covariances (len(poses), d, d) of the poses with these numbers, at the solution X: of the right perturbation
        X Exp(d), so the translation (rho, first) is in the frame of the pose itself; R C R^T turns it into the map's. A held
        pose gets zeros. After robust.gnc give kernel=robust.fixed(w), or the rejected loops count again. Raises ValueError when nothing
        holds the graph. For hundreds of poses consistency.marginals is faster.
        Warns when chi2 is over 100 times its degrees of freedom or, beyond chance, under a hundredth of them: the stated deviations
        are then wrong by 10 or more, and the covariance with them. A wrong measurement does this, and so does a covariance or an information in
        the place of the whitener L. Simulated data without noise, residuals below 1e-5 m and rad, are let through."""
        poses, d = np.atleast_1d(np.arange(self.n)[poses]), self.G.dim
        log, _, _, inv = _STACKED[self.G.name]
        raw = np.abs(log(self.Zinv @ inv(X[self.I]) @ X[self.J])).max()
        u = np.linalg.norm(self.residual(X), axis=1)
        w = np.broadcast_to(kernel.weight(u), u.shape)
        c2, dof = float((w * u**2).sum()), d * (w.sum() - len(self.free))
        if raw > 1e-5 and dof > 0 and (c2 > 100 * dof or c2 < 0.01 * dof and chi2.cdf(c2, dof) < 1e-6):
            warnings.warn(f"chi2 is {c2:.2g} with {dof:.0f} degrees of freedom, so this covariance is far too {'small' if c2 > dof else 'large'}. Is a "
                          "measurement wrong, or is L no whitener (factors.Noise)?", RuntimeWarning, stacklevel=2)
        out = np.zeros((len(poses), d, d))
        moves = np.flatnonzero(self.col[poses] >= 0)
        if len(moves):
            out[moves] = opt.marginal_cov(opt.hessian(self, X, kernel), self.col[poses[moves]], d)
        return out


# ---------------- may the result of a solve be applied ----------------

RIGID = 1e-6          # |R^T R - I| up to here is rounding (a pose composed a million times stays below 1e-9)


def refusal(X, report, loops=(), edges=(), correction=()):
    """Why the poses X (n, k, k) that a pose-graph solve returned may not be applied to a map, "" when they may. report: the
    solve's opt.SolveReport. loops, edges and correction are discrepancies divided by what their noise allows, so a value
    above 1 refuses: loops, of the loop closures being added, at X; edges, of every other edge, at X; correction, of what
    the loop changes against what the odometry can have drifted. The caller has the noise model and makes these numbers.
    The conditions, in this order, the first that fails is named: finite; rotations rigid; cost not above that of the
    start; the solve arrived (report.converged) or only ran out of iterations; loops; edges; correction."""
    if not (np.isfinite(X).all() and np.isfinite(report.cost).all()):
        return "the solve gave numbers that are not finite"
    R = X[:, :-1, :-1]
    if len(R) and not (np.abs(np.swapaxes(R, 1, 2) @ R - np.eye(R.shape[1])).max() <= RIGID and (np.linalg.det(R) > 0).all()):
        return "a rotation of the solve is not rigid"
    if report.cost and report.cost[-1] > report.cost[0]:
        return "the solve ended at a higher cost than it started from"
    if report.stop in ("singular", "not finite") or not (report.converged or report.stop == "max_iter"):
        return f"the solve stopped without arriving ({report.stop})"
    for u, what in ((loops, "the loop itself is not satisfied"), (edges, "another edge of the graph is bent"),
                    (correction, "the correction is more than the odometry can have drifted")):
        if len(u) and not np.max(u) <= 1:                        # NaN refuses
            return f"{what}: {np.max(u):.3g} times what its noise allows"
    return ""


# ---------------- the g2o format ----------------

def read_g2o(path, rot_info="log"):
    """Pose graph from a g2o file. VERTEX_SE2 id x y th; EDGE_SE2 i j x y th, then the upper triangle of the 3x3
    information I11 I12 I13 I22 I23 I33. VERTEX_SE3:QUAT id x y z qx qy qz qw; EDGE_SE3:QUAT i j x y z qx qy qz qw, then
    the upper triangle of the 6x6 information in (translation, rotation) order, row by row (21 numbers). The information
    is used as the information of the residual Log(Z^-1 T_i^-1 T_j), whose tangent order (rho, theta) is the file's
    order; GTSAM's reader does the same after swapping to its (theta, rho).
    g2o itself means something else in 3D: its residual is (t, q_xyz), the vector part of the quaternion, which is half
    the rotation vector to first order (g2o edge_se3.cpp:63, isometry3d_mappings.cpp:97). Read as "log", rotation weighs
    four times what g2o gives it. rot_info="quaternion" converts the information to that of Log, exact for small
    residuals. The default stays "log", so results compare with GTSAM's and SE-Sync's. Planar files hold an angle and are
    the same either way. A line that would change the problem and is not read here (a landmark, a prior) raises; FIX and
    PARAMS lines are skipped. Returns a dict: G, n, X0 (the file's vertices, or None when it has none), factors
    (i, j, Z, L) with L^T L = information, info (m, k, k), and ids: pose k of the graph is the file's ids[k]."""
    if rot_info not in ("log", "quaternion"):
        raise ValueError(f"rot_info is 'log' or 'quaternion', not {rot_info!r}")
    X0, fac, info = {}, [], []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            w = line.split()
            if not w or w[0] == "FIX" or w[0].startswith(("#", "PARAMS")):
                continue
            if w[0] == "VERTEX_SE2":
                X0[int(w[1])] = exp_se2_params(*map(float, w[2:5]))
            elif w[0] == "VERTEX_SE3:QUAT":
                X0[int(w[1])] = _pose3(np.array(w[2:9], float))
            elif w[0] in ("EDGE_SE2", "EDGE_SE3:QUAT"):
                three = w[0] == "EDGE_SE2"
                k, m = (3, 3) if three else (6, 7)
                v = np.array(w[3:], float)
                if len(v) != m + k * (k + 1) // 2:
                    raise ValueError(f"{path}, line {n}: {w[0]} with {len(v)} numbers after its ids")
                Z = exp_se2_params(*v[:3]) if three else _pose3(v[:7])
                I = np.zeros((k, k))
                I[np.triu_indices(k)] = v[m:]
                I = I + np.triu(I, 1).T
                if not three and rot_info == "quaternion":
                    half = np.array([1, 1, 1, 0.5, 0.5, 0.5])            # q_xyz = theta / 2
                    I = half[:, None] * I * half
                fac.append((int(w[1]), int(w[2]), Z, np.linalg.cholesky(I).T))
                info.append(I)
            else:
                raise ValueError(f"{path}, line {n}: {w[0]} is not read here, and without it this is another problem")
    if not fac:
        raise ValueError(f"{path}: no EDGE_SE2 or EDGE_SE3:QUAT")
    if len({Z.shape for _, _, Z, _ in fac} | {x.shape for x in X0.values()}) > 1:
        raise ValueError(f"{path}: 2D and 3D poses in one graph")
    ids = sorted({i for i, *_ in fac} | {j for _, j, *_ in fac} | set(X0))
    if X0 and len(X0) < len(ids):
        raise ValueError(f"{path}: a vertex for only {len(X0)} of {len(ids)} poses")
    at = {i: k for k, i in enumerate(ids)}
    return dict(G=SE2 if fac[0][2].shape == (3, 3) else lie.SE3, n=len(ids), info=np.array(info), ids=ids,
                X0=np.array([X0[i] for i in ids]) if X0 else None, factors=[(at[i], at[j], Z, L) for i, j, Z, L in fac])


def write_g2o(path, factors, X0=None, ids=None, rot_info="log"):
    """The graph as a g2o file, the inverse of read_g2o: factors (i, j, Z, L) with L^T L = information, L as a matrix or a factors.Noise
    with one row, the poses X0, and ids to write pose k as ids[k] (default k). Numbers are written with all their digits.
    rot_info: "log" writes the information as it is, which is what GTSAM, SE-Sync and read_g2o expect. g2o itself takes a 3D rotation
    for half as large, so for g2o ask for "quaternion" and read it back the same way. Only relative poses have a line in this format;
    kernels, priors and which poses were held are not in the file."""
    if rot_info not in ("log", "quaternion"):
        raise ValueError(f"rot_info is 'log' or 'quaternion', not {rot_info!r}")
    factors = list(factors)
    if not factors:
        raise ValueError("a graph without factors: read_g2o would refuse the file")
    planar = np.shape(factors[0][2]) == (3, 3)
    name = (lambda k: k) if ids is None else (lambda k: ids[k])
    up = np.triu_indices(3 if planar else 6)

    def numbers(T):
        T = np.asarray(T, float)
        if T.shape != ((3, 3) if planar else (4, 4)):
            raise ValueError(f"a pose of shape {T.shape} in a graph {'in the plane' if planar else 'in space'}")
        if planar:
            return [T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])]
        q = R_to_quat(T[:3, :3])
        return [*T[:3, 3], *q[1:], q[0]]                                    # w last in the file

    text = lambda tag, who, values: " ".join([tag, *map(str, who), *(repr(float(v)) for v in values)]) + "\n"
    lines = []
    for k, T in enumerate([] if X0 is None else X0):
        lines.append(text("VERTEX_SE2" if planar else "VERTEX_SE3:QUAT", [name(k)], numbers(T)))
    for i, j, Z, L in factors:
        L = _whitener(L)
        info = L.T @ L
        if not planar and rot_info == "quaternion":
            two = np.array([1, 1, 1, 2, 2, 2])
            info = two[:, None] * info * two
        lines.append(text("EDGE_SE2" if planar else "EDGE_SE3:QUAT", [name(i), name(j)], [*numbers(Z), *info[up]]))
    with open(path, "w") as f:
        f.writelines(lines)


def exp_se2_params(x, y, th):
    """(x, y, theta) as written in g2o files (translation, heading; not a tangent vector) to a 3x3 pose."""
    T = np.eye(3)
    T[:2, :2], T[:2, 2] = _rot2(th), (x, y)
    return T


def _pose3(v):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_to_R([v[6], v[3], v[4], v[5]]), v[:3]
    return T


def odometry_chain(G, n, factors):
    """Initial poses by composing the factors (k, k+1) from the identity: the start for a file with no vertices."""
    step = {i: Z for i, j, Z, _ in factors if j == i + 1}
    X = [np.eye(len(factors[0][2]))]
    for k in range(n - 1):
        X.append(X[-1] @ step[k])
    return np.array(X)


# ---------------- elimination order and fill-in, at the level of poses ----------------

def adjacency(n, pairs):
    """Undirected graph of the information matrix: poses that share a factor are neighbours (Handbook p. 53)."""
    adj = [0] * n
    for i, j in pairs:
        i, j = int(i), int(j)                          # numpy ints would overflow in the shifts
        if i != j:
            adj[i] |= 1 << j
            adj[j] |= 1 << i
    return adj


def eliminate(adj, order):
    """Symbolic elimination in the given order. # eq-graph-elim
    Eliminating pose v joins all its remaining neighbours into a clique (the separator of v); the neighbours it had
    at that moment are the off-diagonal blocks of v's row of the factor. Returns the number of off-diagonal blocks of
    the factor, and the separator size of every pose in elimination order."""
    adj = list(adj)
    gone, sep = 0, []
    for v in map(int, order):
        nb = adj[v] & ~gone
        sep.append(nb.bit_count())
        m = nb
        while m:
            u = (m & -m).bit_length() - 1
            adj[u] |= nb & ~(1 << u)
            m &= m - 1
        gone |= 1 << v
    return sum(sep), sep


def min_degree_order(adj, largest=False):
    """Greedy minimum degree: eliminate the pose with the fewest remaining neighbours, ties to the lowest index, then
    update its neighbours' degrees. # eq-graph-mindeg
    largest=True makes the opposite choice, the most neighbours first: a deliberately bad order.
    ponytail: exact degrees with a lazy heap; approximate degrees (AMD) are what large solvers use."""
    adj, s = list(adj), -1 if largest else 1
    gone, order = 0, []
    heap = [(s * a.bit_count(), k) for k, a in enumerate(adj)]
    heapq.heapify(heap)
    while heap:
        deg, v = heapq.heappop(heap)
        if gone >> v & 1 or deg != s * (adj[v] & ~gone).bit_count():
            continue                                   # stale entry: degree changed
        nb = adj[v] & ~gone
        order.append(v)
        gone |= 1 << v
        m = nb
        while m:                                       # neighbours -> clique
            u = (m & -m).bit_length() - 1
            adj[u] = (adj[u] | nb) & ~(1 << u)
            heapq.heappush(heap, (s * (adj[u] & ~gone).bit_count(), u))
            m &= m - 1
    return order


def scalar_perm(order, d):
    """Pose order -> permutation of the d n scalar unknowns."""
    return (d * np.asarray(order)[:, None] + np.arange(d)).ravel()


def cholesky_factor(H, perm):
    """Sparse factor of H[perm][:, perm] in exactly that order: SuperLU with no column reordering, no off-diagonal
    pivoting and symmetric mode, which on an SPD matrix has the pattern of the Cholesky factor (chapter 05)."""
    Hp = H[perm][:, perm].tocsc()
    return splu(Hp, permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


# ---------------- marginalisation ----------------

def marginalize(H, b, drop):
    """Marginalise the scalar unknowns `drop` out of the Gaussian with information H and vector b (cost
    1/2 x^T H x - b^T x): H' = H_kk - H_kd H_dd^-1 H_dk and b' = b_k - H_kd H_dd^-1 b_d, the Schur complement.
    # eq-graph-schur
    Returns (H', b', keep) with keep the indices that remain, in increasing order."""
    H = sp.csc_matrix(H)
    drop = np.asarray(drop)
    keep = np.setdiff1d(np.arange(H.shape[0]), drop)
    Hdd, Hdk = H[drop][:, drop], H[drop][:, keep]
    lu = splu(Hdd.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    X = lu.solve(Hdk.toarray())
    Hk = H[keep][:, keep].toarray() - Hdk.T @ X
    bk = b[keep] - X.T @ b[drop]
    return 0.5 * (Hk + Hk.T), bk, keep


# ---------------- SE-Sync's objective: an independent check of a solution ----------------

def sync_weights(info, d):
    """SE-Sync's isotropic weights from g2o information matrices, as its reader computes them [@rosen2019sesync code,
    SESync_utils.cpp]: tau = d / tr(Omega_t^-1); kappa = I33 in 2D and 3 / (2 tr(Omega_R^-1)) in 3D."""
    trace = lambda A: np.trace(np.linalg.inv(A), axis1=1, axis2=2)
    return info[:, 2, 2] if d == 2 else 3 / (2 * trace(info[:, 3:, 3:])), d / trace(info[:, :d, :d])


class SyncProblem:
    """SE-Sync's maximum-likelihood problem [@rosen2019sesync, pdf p. 8, eq. 12]:
    F = sum kappa ||R_j - R_i R~_ij||_F^2 + tau ||t_j - t_i - R_i t~_ij||^2 over rotations R and translations t.
    As an opt.solve problem the cost is F / 2. Per pose the tangent is (dt, phi): t + dt and R Exp(phi). Pose 0 is
    held, which fixes the gauge."""

    def __init__(self, factors, kappa, tau, d):
        self.d, self.k = d, (3 if d == 2 else 6)
        self.I, self.J = (np.array([f[k] for f in factors]) for k in (0, 1))
        Z = np.array([f[2] for f in factors])
        self.Zr, self.zt = Z[:, :d, :d], Z[:, :d, d]
        self.sk, self.st = np.sqrt(kappa)[:, None], np.sqrt(tau)[:, None]
        self.gen = [np.array([[0.0, -1], [1, 0]])] if d == 2 else list(lie.hat(np.eye(3)))   # [e_m]x
        self.n = int(max(self.I.max(), self.J.max())) + 1

    def residual(self, X):
        d, m = self.d, len(self.I)
        Ri, Rj, ti, tj = X[self.I, :d, :d], X[self.J, :d, :d], X[self.I, :d, d], X[self.J, :d, d]
        rot = self.sk * (Rj - Ri @ self.Zr).reshape(m, -1)
        tra = self.st * (tj - ti - np.einsum("mab,mb->ma", Ri, self.zt))
        return np.hstack([rot, tra])

    def cost(self, X):
        return float(np.sum(self.residual(X) ** 2))          # F of eq. 12, no factor 1/2

    def jacobian(self, X):
        d, k, m = self.d, self.k, len(self.I)
        w = d * d + d
        Ri, Rj = X[self.I, :d, :d], X[self.J, :d, :d]
        Ji, Jj = np.zeros((m, w, k)), np.zeros((m, w, k))
        Ji[:, d * d:, :d], Jj[:, d * d:, :d] = -self.st[:, :, None] * np.eye(d), self.st[:, :, None] * np.eye(d)
        for q, E in enumerate(self.gen):                    # d(R Exp(phi)) = R [phi]x
            Jj[:, :d * d, d + q] = self.sk * (Rj @ E).reshape(m, -1)
            Ji[:, :d * d, d + q] = -self.sk * (Ri @ E @ self.Zr).reshape(m, -1)
            Ji[:, d * d:, d + q] = -self.st * np.einsum("mab,mb->ma", Ri @ E, self.zt)
        rows, cols, vals = [], [], []
        a, c = np.repeat(np.arange(w), k), np.tile(np.arange(k), w)
        for P, M in ((self.I, Ji), (self.J, Jj)):
            keep = P > 0                                     # pose 0 is held
            rows.append((w * np.flatnonzero(keep)[:, None] + a).ravel())
            cols.append((k * (P[keep, None] - 1) + c).ravel())
            vals.append(M[keep].reshape(-1))
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(w * m, k * (self.n - 1)))

    def retract(self, X, dx):
        d, k = self.d, self.k
        X = X.copy()
        D = dx.reshape(-1, k)
        X[1:, :d, d] += D[:, :d]
        X[1:, :d, :d] = X[1:, :d, :d] @ (_rot2(D[:, 2]) if d == 2 else lie.exp_so3(D[:, 3:]))
        return X
