"""Bundle adjustment (chapter 12): reprojection residuals and their Jacobians, a Levenberg-Marquardt solver that
eliminates the points by the Schur complement, robust kernels, gauge fixing, a reader for the BAL problems, and local
bundle adjustment over the keyframes of chapter 10's stereo odometry.

Conventions (chapters 03, 05, 07, 10):
- A camera pose is T_CW (world to camera), retracted on the right, T Exp(d), d = (rho, theta). Points are world
  points, retracted by +. Residuals are prediction minus measurement, divided by the pixel sigma of the observation.
- Observation k is of point pj[k] by camera ci[k]. Its residual has 2 rows for a pinhole (u, v), 3 for a rectified
  stereo pair (u_L, v, u_R; a NaN u_R makes it a monocular observation with a zero third row), 2 for BAL.
- The state is State(T, X, c): T (C, 4, 4), X (P, 3), c (C, 3) the BAL intrinsics (f, k1, k2) or None.
- The cost is sum_k rho(|r_k|) with the kernels of slamfoundry.opt; all rows of one observation share one IRLS weight.
"""
from typing import NamedTuple, Optional
import bz2
from functools import partial
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from .. import _native
from ..core import lie_single as lie
from ..optim import factors, solve as core
from ..frontend import vo
from ..sensors.camera import project, project_jacobian
from ..optim.opt import L2, SolveReport, at_minimum, extent, huber
from ..core.pose import inv_T
from ..core.types import one_of


class State(NamedTuple):
    T: np.ndarray
    X: np.ndarray
    c: Optional[np.ndarray] = None


# ---------------------------------------------------------------- residuals and Jacobians

def pinhole_blocks(T, X, K, z, b=None, jac=True):
    """eq-ba-jac: residuals (N, d), d r / d(rho, theta) (N, d, 6) and d r / d X (N, d, 3), not whitened, for camera
    poses T (N, 4, 4) = T_CW and world points X (N, 3). The camera point is X_c = R X + t; a right perturbation moves
    it by R rho - R X^ theta (eq-pnp-jac) and a point perturbation by R dX, and both go through the projection
    Jacobian of eq-proj-jac. With b and z (N, 3) the third row is the right image's u, the left projection of
    X_c - (b, 0, 0); where z[:, 2] is NaN that row is zero. jac=False returns the residuals only."""
    kernels = _native.load("ba")
    if kernels is not None:
        return kernels.pinhole_blocks(T, X, K, z, b, jac)
    R = T[:, :3, :3]
    Xc = np.einsum("nij,nj->ni", R, X) + T[:, :3, 3]
    if not jac:
        r = project(Xc, K) - z[:, :2]
        if b is None:
            return r
        uR = project(Xc - np.array([b, 0.0, 0.0]), K)[:, 0] - z[:, 2]
        return np.c_[r, np.where(np.isnan(z[:, 2]), 0.0, uR)]
    dXc = np.concatenate([R, -R @ lie.hat(X)], 2)                              # (N, 3, 6), eq-pnp-jac
    rows, P = [project(Xc, K) - z[:, :2]], [project_jacobian(Xc, K)]
    if b is not None:
        Xr = Xc - np.array([b, 0.0, 0.0])
        mono = np.isnan(z[:, 2])
        rows.append(np.where(mono, 0.0, project(Xr, K)[:, 0] - np.nan_to_num(z[:, 2]))[:, None])
        P.append(np.where(mono[:, None, None], 0.0, project_jacobian(Xr, K)[:, :1]))
    r, P = np.concatenate(rows, 1), np.concatenate(P, 1)
    return r, P @ dXc, P @ R


def bal_blocks(T, X, c, z, jac=True):
    """BAL's camera (Agarwal et al., project page): P = R X + t, p = -P_xy / P_z, prediction f (1 + k1 |p|^2 +
    k2 |p|^4) p. Residuals (N, 2), d r / d(rho, theta, f, k1, k2) (N, 2, 9), d r / d X (N, 2, 3)."""
    kernels = _native.load("ba")
    if kernels is not None:
        return kernels.bal_blocks(T, X, c, np.broadcast_to(z, (len(X), 2)), jac)       # NumPy takes z = 0 too
    R = T[:, :3, :3]
    P = np.einsum("nij,nj->ni", R, X) + T[:, :3, 3]
    iz = 1.0 / P[:, 2]
    p = -P[:, :2] * iz[:, None]
    f, k1, k2 = c.T
    r2 = (p * p).sum(1)
    rad = 1 + k1 * r2 + k2 * r2 * r2
    if not jac:
        return f[:, None] * rad[:, None] * p - z
    dp = np.zeros((len(P), 2, 3))                                           # d p / d P
    dp[:, 0, 0] = dp[:, 1, 1] = -iz
    dp[:, :, 2] = -p * iz[:, None]                                          # p = -P_xy / P_z
    dpred_dp = f[:, None, None] * (rad[:, None, None] * np.eye(2) +
                                   2 * (k1 + 2 * k2 * r2)[:, None, None] * p[:, :, None] * p[:, None, :])
    A = dpred_dp @ dp                                                         # d prediction / d P
    Jc = np.concatenate([A @ np.concatenate([R, -R @ lie.hat(X)], 2),
                         (rad[:, None] * p)[:, :, None], (f * r2)[:, None, None] * p[:, :, None],
                         (f * r2 * r2)[:, None, None] * p[:, :, None]], 2)
    return f[:, None] * rad[:, None] * p - z, Jc, A @ R


class BA:
    """A bundle adjustment problem: observation k of point pj[k] by camera ci[k] at z[k], pixel sigma s[k].
    K given: pinhole (z (m, 2)) or stereo (z (m, 3), baseline b). K None: BAL cameras with intrinsics in the state."""

    def __init__(self, ci, pj, z, sigma=1.0, K=None, b=None):
        self.ci, self.pj, self.z = np.asarray(ci), np.asarray(pj), np.asarray(z, float)
        self.s = np.broadcast_to(np.asarray(sigma, float), (len(self.ci),)).astype(float)
        self.K, self.b = K, b
        self.cdim = 9 if K is None else 6

    def blocks(self, s):
        """Whitened residuals (m, d) and Jacobian blocks (m, d, cdim), (m, d, 3) at state s."""
        if self.K is None:
            r, Jc, Jp = bal_blocks(s.T[self.ci], s.X[self.pj], s.c[self.ci], self.z)
        else:
            r, Jc, Jp = pinhole_blocks(s.T[self.ci], s.X[self.pj], self.K, self.z, self.b)
        w = 1.0 / self.s
        return r * w[:, None], Jc * w[:, None, None], Jp * w[:, None, None]

    def residual(self, s):
        kernels = _native.load("ba")
        if kernels is not None and self.K is None:
            return kernels.bal_residual(s.T, s.X, s.c, self.z, self.s, self.ci, self.pj)
        if kernels is not None and type(self) is BA:                        # a subclass may have blocks of its own
            return kernels.pinhole_residual(s.T, s.X, self.K, self.z, self.b, self.s, self.ci, self.pj)
        if self.K is None:
            r = bal_blocks(s.T[self.ci], s.X[self.pj], s.c[self.ci], self.z, jac=False)
        else:
            r = pinhole_blocks(s.T[self.ci], s.X[self.pj], self.K, self.z, self.b, jac=False)
        return r / self.s[:, None]

    def retract(self, s, dc, dp):
        """T Exp(rho, theta) for each camera (eq-plus), c + dc for BAL intrinsics, X + dp for points."""
        dc = dc.reshape(len(s.T), self.cdim)
        return State(s.T @ lie.exp_se3(dc[:, :6]), s.X + dp.reshape(-1, 3),
                     None if s.c is None else s.c + dc[:, 6:])


def _plain(prob):
    """Whether prob is a BA with the blocks of its class, which the kernels know. Those of a subclass, or set on the object, are called."""
    return type(prob) is BA and "blocks" not in vars(prob)


def cost(prob, s, kernel=L2):
    return float(np.sum(kernel.rho(np.linalg.norm(prob.residual(s), axis=1))))


# ---------------------------------------------------------------- normal equations and the Schur complement

def normal_blocks(prob, s, kernel=L2, n_cams=None, n_pts=None):
    """The blocks of H = J^T W J and g = J^T W r: U (C, c, c) per camera, V (P, 3, 3) per point, W (m, c, 3) per
    observation, gc (C, c), gp (P, 3), with the IRLS weight of each observation (eq-ba-normal)."""
    r, Jc, Jp = prob.blocks(s)
    sw = np.sqrt(kernel.weight(np.linalg.norm(r, axis=1)))
    C, P, c = n_cams or len(s.T), n_pts or len(s.X), prob.cdim
    kernels = _native.load("ba")
    if kernels is not None:
        return kernels.normal_blocks(r, Jc, Jp, sw, prob.ci, prob.pj, C, P)
    r, Jc, Jp = r * sw[:, None], Jc * sw[:, None, None], Jp * sw[:, None, None]
    U, V, gc, gp = np.zeros((C, c, c)), np.zeros((P, 3, 3)), np.zeros((C, c)), np.zeros((P, 3))
    JcT = np.swapaxes(Jc, 1, 2)
    np.add.at(U, prob.ci, JcT @ Jc)
    np.add.at(V, prob.pj, np.swapaxes(Jp, 1, 2) @ Jp)
    np.add.at(gc, prob.ci, np.einsum("nid,ni->nd", Jc, r))
    np.add.at(gp, prob.pj, np.einsum("nid,ni->nd", Jp, r))
    return U, V, JcT @ Jp, gc, gp


def _E(W, ci, pj, C, P):
    """The camera-point block H_cp (C c, 3 P) as a sparse matrix; observations of the same pair are summed."""
    m, c, _ = W.shape
    rows = (ci[:, None, None] * c + np.arange(c)[None, :, None]).repeat(3, 2)
    cols = (pj[:, None, None] * 3 + np.arange(3)[None, None, :]).repeat(c, 1)
    return sp.csr_matrix((W.ravel(), (rows.ravel(), cols.ravel())), shape=(C * c, P * 3))


def reduced_camera_matrix(U, V, W, ci, pj):
    """eq-ba-schur: S = H_cc - H_cp H_pp^-1 H_pc (dense, C c square), with H_pp^-1 inverted one 3x3 block at a time.
    Also returns H_cp H_pp^-1 (sparse) and H_pp^-1 (P, 3, 3) for the right-hand side and the back-substitution."""
    C, c, P = len(U), U.shape[1], len(V)
    Vi = np.linalg.inv(V)
    E = _E(W, ci, pj, C, P)
    Y = E @ sp.bsr_matrix((Vi, np.arange(P), np.arange(P + 1)), shape=(3 * P, 3 * P))
    S = -(Y @ E.T).toarray()
    i = np.arange(C)
    S.reshape(C, c, C, c)[i, :, i, :] += U
    return S, Y, E, Vi


def _solve_cameras(S, rhs, free):
    """S dc = rhs with the coordinates outside `free` held at 0, S scaled to a unit diagonal for the factorisation."""
    dc = np.zeros(len(rhs))
    Sf = S.T[np.ix_(free, free)].T                                             # columns first, as LAPACK wants it: the only copy
    if not np.all(np.diag(Sf) > 0):
        raise np.linalg.LinAlgError("reduced camera matrix has a non-positive diagonal")
    q = 1.0 / np.sqrt(np.diag(Sf))
    Sf *= q[:, None]
    Sf *= q
    dc[free] = q * cho_solve(cho_factor(Sf, overwrite_a=True), q * rhs[free])
    return dc


def schur_solve(U, V, W, ci, pj, gc, gp, free):
    """Solve [[H_cc, H_cp], [H_pc, H_pp]] (dc, dp) = -(gc, gp) with the camera coordinates outside `free` held at 0:
    reduce to the cameras (eq-ba-schur), solve by Cholesky, then back-substitute each point (eq-ba-back).
    The reduced matrix is scaled to a unit diagonal before the factorisation (the same solution; BAL's focal length
    and distortion differ in scale by many orders). U, V must already carry any damping. Raises LinAlgError when
    the reduced matrix is not positive definite."""
    kernels = _native.load("ba")
    if kernels is not None:                                                    # the lines below, compiled
        Vi = kernels.inverse(V)
        S, rhs = kernels.schur(U, Vi, W, ci, pj, gc, gp)
        dc = _solve_cameras(S, rhs, free)
        return dc, kernels.back_substitute(Vi, W, ci, pj, gp, dc)
    S, Y, E, Vi = reduced_camera_matrix(U, V, W, ci, pj)
    rhs = -gc.ravel() + Y @ gp.ravel()                                         # -g_c + H_cp H_pp^-1 g_p
    dc = _solve_cameras(S, rhs, free)
    dp = np.einsum("pij,pj->pi", Vi, -gp - (E.T @ dc).reshape(-1, 3))
    return dc, dp.ravel()


# ---------------------------------------------------------------- the same reduced matrix, block-sparse

def schur_pattern(ci, pj, C, P):
    """The blocks of S that are not zero, upper triangle: block row i holds the cameras cols[ptr[i] : ptr[i + 1]], ascending,
    i and every j > i that sees a point that camera i sees. Returns ptr (C + 1,), cols (K,)."""
    seen = sp.csr_matrix((np.ones(len(ci)), (pj, ci)), shape=(P, C))
    A = sp.triu(seen.T @ seen + sp.identity(C), format="csr")               # sums of counts: nothing cancels
    A.sort_indices()
    return A.indptr.astype(np.int64), A.indices.astype(np.int64)


def schur_blocks(U, Vi, W, ci, pj, gc, gp, ptr, cols):
    """reduced_camera_matrix and the right-hand side with S kept as the blocks of schur_pattern: blocks (K, c, c), block k
    of row i being S[i, cols[k]], and rhs (C c,) = -g_c + H_cp H_pp^-1 g_p. Vi (P, 3, 3) is H_pp^-1. Every block that the
    observations fill must be in the pattern, and every diagonal one."""
    kernels = _native.load("ba")
    if kernels is not None:
        return kernels.schur_blocks(U, Vi, W, ci, pj, gc, gp, ptr, cols)
    C, c, P = len(U), U.shape[1], len(Vi)
    E = _E(W, ci, pj, C, P)
    Y = E @ sp.bsr_matrix((Vi, np.arange(P), np.arange(P + 1)), shape=(3 * P, 3 * P))
    B = (sp.bsr_matrix((U, np.arange(C), np.arange(C + 1)), shape=(C * c, C * c)) - Y @ E.T).tobsr((c, c))
    i = np.repeat(np.arange(C), np.diff(B.indptr))
    up = i <= B.indices
    keys = np.repeat(np.arange(C), np.diff(ptr)) * C + cols
    want = i[up] * C + B.indices[up]
    at = np.searchsorted(keys, want)
    if not (np.isin(want, keys).all() and np.isin(np.arange(C) * (C + 1), keys).all()):
        raise ValueError("a block that is needed is not in the pattern")
    blocks = np.zeros((len(cols), c, c))
    blocks[at] = B.data[up]
    return blocks, -gc.ravel() + Y @ gp.ravel()


class _Reduced:
    """S of one problem kept block-sparse: its pattern, order and symbolic factorisation, found once for all steps."""

    def __init__(self, ci, pj, C, P, c, pattern=None, most=np.inf):
        self.ci, self.pj, self.C, self.P = ci, pj, C, P
        self.ptr, self.cols = schur_pattern(ci, pj, C, P) if pattern is None else pattern
        i, K = np.repeat(np.arange(C), np.diff(self.ptr)), len(self.cols)
        self.matrix = core._Sparse(i, self.cols, np.full(C, c), np.arange(K) * c * c, np.full(K, c), most)

    def factor(self, U, V, W, gc, gp, free):
        """(solve, rhs, H_pp^-1): solve(b) = S^-1 b over all camera coordinates, zero where held."""
        kernels = _native.load("ba")
        Vi = np.linalg.inv(V) if kernels is None else kernels.inverse(V)
        blocks, rhs = schur_blocks(U, Vi, W, self.ci, self.pj, gc, gp, self.ptr, self.cols)
        return self.matrix.factor(blocks, free), rhs, Vi

    def step(self, U, V, W, gc, gp, free):
        """schur_solve with S block-sparse."""
        solve, rhs, Vi = self.factor(U, V, W, gc, gp, free)
        dc = solve(rhs)
        kernels = _native.load("ba")
        if kernels is not None:
            return dc, kernels.back_substitute(Vi, W, self.ci, self.pj, gp, dc)
        E = _E(W, self.ci, self.pj, self.C, self.P)
        return dc, np.einsum("pij,pj->pi", Vi, -gp - (E.T @ dc).reshape(-1, 3)).ravel()


class _Iterative(_Reduced):
    """S never formed: conjugate gradients on it, its products taken through the points (S v = U v - H_cp H_pp^-1 H_pc v),
    preconditioned by the diagonal block of S of each camera (Agarwal, Snavely, Seitz, Szeliski, "Bundle adjustment in
    the large", ECCV 2010). CG starts at 0 and ends when the preconditioned residual is eta times the first, so a step is
    inexact and Levenberg-Marquardt judges it by its gain ratio as any other. short: a sentence for every solve since it was last
    emptied that ended before that, and products: how many products with S all solves took. Both go into the report of ba.solve.
    trial, c: S would fit dense, with c unknowns a camera. A solve may then take half the arithmetic of a dense step, and the first that needs
    more hands over to the dense form (_Linear.solve): where S is badly conditioned, as in photo collections, that is the faster one."""

    def __init__(self, ci, pj, C, P, trial=False, c=6):
        self.ci, self.pj, self.C, self.P = ci, pj, C, P
        self.order = np.argsort(ci, kind="stable")                             # the observations camera by camera
        self.first = np.r_[0, np.cumsum(np.bincount(ci, minlength=C))]
        self.eta, self.most, self.trial = 0.1, 500, trial
        self.form = None                                                       # the kernel's, made at the first factor
        if trial:                                                              # n^3 / 3 to factorise and the pairs of cameras of every point
            step = (C * c) ** 3 / 3 + 3 * c * c * (np.bincount(pj, minlength=P).astype(float) ** 2).sum()
            self.most = max(20, int(0.5 * step / (12 * c * len(ci))))          # a product: F and F^T, 3 c multiplications and additions each
        self.short, self.products = [], 0

    def _judge(self, x, n, start, end):
        """x after n products, which took the squared residual from start to end: a tolerance that was missed is said, or raises."""
        self.products += n
        if not np.isfinite(end) or (self.eta < 0.1 and end > self.eta ** 2 * start):
            raise np.linalg.LinAlgError("conjugate gradients did not reach their tolerance")
        if end > self.eta ** 2 * start:
            self.short.append(f"conjugate gradients: {np.sqrt(end / start):.2g} of the first residual after {n} steps, {self.eta:g} was asked")
        return x

    def factor(self, U, V, W, gc, gp, free):
        """As _Reduced.factor: (solve, rhs, H_pp^-1), solve(b) being S^-1 b to the tolerance eta. Raises LinAlgError when
        S is seen not to be positive definite, and when a tolerance below 0.1 is not reached in `most` steps. One of 0.1 or
        more that is not reached gives the solution so far, which still lowers the model's cost, and a sentence in short.
        With the kernels, solve holds until the next factor: one memory is filled again each time."""
        C, P, c = self.C, self.P, U.shape[1]
        kernels = _native.load("ba")
        if kernels is not None:                                                # the lines below, compiled
            Vi = kernels.inverse(V)
            if self.form is None:
                card = _native.cuda("ba") if len(self.ci) >= _CUDA_UNFORMED else None
                self.form = (card or kernels).Unformed(self.ci, self.pj, C, P, c)
            form = self.form
            number = form.factor(U, Vi, W, free)                               # of this very factor, so that no later one is taken for it
            if not number:
                raise np.linalg.LinAlgError("reduced camera matrix is not positive definite")

            def solve(b):
                got = form.solve(b, self.eta, self.most, number)
                if got[4]:
                    raise np.linalg.LinAlgError("reduced camera matrix is not positive definite")
                return self._judge(*got[:4])
            return solve, form.rhs(gc, gp, number), Vi
        Vi = np.linalg.inv(V)
        pt, Wc = self.pj[self.order], W[self.order]
        E = sp.bsr_matrix((Wc, pt, self.first), shape=(C * c, 3 * P))          # H_cp
        ET = E.T
        def points(y):
            return np.einsum("pij,pj->pi", Vi, y.reshape(P, 3)).ravel()
        seen = np.diff(self.first) > 0
        D, Y = U.copy(), Wc @ Vi[pt]
        for a in range(c):                                                     # the diagonal blocks of S, a row at a time
            D[seen, a] -= np.add.reduceat(np.einsum("nk,nbk->nb", Y[:, a], Wc), self.first[:-1][seen])
        held = ~free.reshape(C, c)
        D[held[:, :, None] | held[:, None, :]] = 0.0
        D += np.eye(c) * held[:, :, None]
        Li = np.linalg.inv(np.linalg.cholesky(D))
        M = np.swapaxes(Li, 1, 2) @ Li

        def solve(b):
            r = np.where(free, b, 0.0)
            x, z = np.zeros(C * c), np.einsum("cij,cj->ci", M, r.reshape(C, c)).ravel()
            p, rz, n = z, r @ z, 0
            end, start = self.eta ** 2 * rz, rz
            while rz > end and n < self.most:
                q = np.einsum("cij,cj->ci", U, p.reshape(C, c)).ravel() - E @ points(ET @ p)
                q[~free] = 0.0
                curve = p @ q
                if not curve > 0:
                    raise np.linalg.LinAlgError("reduced camera matrix is not positive definite")
                x += rz / curve * p
                r -= rz / curve * q
                z = np.einsum("cij,cj->ci", M, r.reshape(C, c)).ravel()
                rz, old = r @ z, rz
                p, n = z + rz / old * p, n + 1
            return self._judge(x, n, start, rz)
        return solve, -gc.ravel() + E @ points(gp.ravel()), Vi


def _reduced(prob, C, P, sparse=None, pcg=None):
    """The form of S to use: None for the dense one, _Reduced for its blocks, _Iterative where it is not formed. sparse,
    pcg None: by the measured rule of solve._may_pay and solve._pays. Where the block-sparse form does not pay, or fit in
    solve.budget(), conjugate gradients: on trial while S would fit dense and the kernels are there. True or False: as asked, and a
    MemoryError where the machine has not enough left for it."""
    for name, value in (("sparse", sparse), ("pcg", pcg)):
        if isinstance(value, str):
            raise ValueError(f"{name} is None, True or False, not {value!r}")
    if pcg is not None and pcg:
        if sparse is not None:
            raise ValueError("with pcg no S is formed: leave sparse at None")
        return _Iterative(prob.ci, prob.pj, C, P)
    c = prob.cdim
    if sparse:
        return _Reduced(prob.ci, prob.pj, C, P, c, most=core.available())
    if sparse is not None or not core._may_pay(C * c, 0.0):                  # few cameras: nothing is even counted
        core._dense_fits(C * c)
        return None
    pattern = schur_pattern(prob.ci, prob.pj, C, P)
    if core._may_pay(C * c, (2 * len(pattern[1]) - C) / C ** 2):
        try:
            form = _Reduced(prob.ci, prob.pj, C, P, c, pattern, core.budget())
            if core._pays(form.matrix):
                return form
        except MemoryError:
            pass
    if pcg is None and C * c > core._dense_to():
        return _Iterative(prob.ci, prob.pj, C, P)
    if pcg is None and _native.load("ba") is not None:
        return _Iterative(prob.ci, prob.pj, C, P, True, c)
    core._dense_fits(C * c)
    return None


def full_hessian(U, V, W, ci, pj):
    """H as one sparse matrix (cameras first), for the full solve that the Schur step is checked and timed against."""
    C, c, P = len(U), U.shape[1], len(V)
    E = _E(W, ci, pj, C, P)
    return sp.bmat([[sp.block_diag([sp.coo_matrix(u) for u in U]), E], [E.T, sp.block_diag([sp.coo_matrix(v) for v in V])]], format="csc")


def free_mask(n_cams, cdim, fixed=()):
    """Boolean (n_cams cdim,): False for the coordinates held. fixed: camera indices, or a (n_cams, cdim) bool mask
    of held coordinates (to fix one coordinate of one camera, e.g. the scale of a monocular problem)."""
    fixed = np.asarray(fixed)
    if fixed.dtype == bool and fixed.shape == (n_cams, cdim):
        return ~fixed.ravel()
    m = np.ones((n_cams, cdim), bool)
    m[fixed.astype(int)] = False
    return m.ravel()


# ---------------------------------------------------------------- the solver

class _Linear:
    """What solve needs of a problem at its current state s, whose cost is F: linearise builds the normal equations and
    step solves them for one damping mu and tries the step. The arithmetic is that of the functions above."""

    def __init__(self, prob, s, kernel, free, scaling, reduced=None):
        self.prob, self.s, self.kernel, self.free, self.scaling, self.reduced = prob, s, kernel, free, scaling, reduced
        self.F = cost(prob, s, kernel)

    def linearise(self):
        """Returns the largest entry of the gradient, and of the diagonal of H."""
        kernels = _native.load("ba")
        p, s = self.prob, self.s
        own = kernels is not None and _plain(p)
        if own and p.K is None:                                                # normal_blocks in one loop
            w = 1.0 if self.kernel == L2 else np.sqrt(self.kernel.weight(np.linalg.norm(p.residual(s), axis=1)))
            self.H = kernels.bal_normal(s.T, s.X, s.c, p.z, w / p.s, p.ci, p.pj)
        elif own:                                                              # the same for a pinhole
            sw = np.ones_like(p.s)
            if self.kernel != L2:                  # of r (1 / s), the residuals of blocks, not of r / s: with sigma 1 (sw here), r as it is
                r = kernels.pinhole_residual(s.T, s.X, p.K, p.z, p.b, sw, p.ci, p.pj) * (1.0 / p.s)[:, None]
                sw = np.sqrt(self.kernel.weight(np.linalg.norm(r, axis=1)))
            self.H = kernels.pinhole_normal(s.T, s.X, p.K, p.z, p.b, p.s, sw, p.ci, p.pj)
        else:
            self.H = normal_blocks(p, s, self.kernel, len(s.T), len(s.X))
        U, V, _, gc, gp = self.H
        self.g = np.r_[gc.ravel()[self.free], gp.ravel()]
        hU, hV = np.einsum("cii->ci", U), np.einsum("pii->pi", V)
        self.dU, self.dV = (hU, hV) if self.scaling == "marquardt" else (np.ones_like(hU), np.ones_like(hV))
        self.d = np.r_[self.dU.ravel()[self.free], self.dV.ravel()]
        return np.abs(self.g).max(), np.r_[hU.ravel()[self.free], hV.ravel()].max()

    def solve(self, mu):
        """dc, dp of (H + mu D) dx = -g."""
        U, V, W, gc, gp = self.H
        if mu:
            U, V = U.copy(), V.copy()
            for B, D in ((U, self.dU), (V, self.dV)):
                i = np.arange(B.shape[1])
                B[:, i, i] += mu * D
        if self.reduced is not None:
            trial = isinstance(self.reduced, _Iterative) and self.reduced.trial
            try:
                step = self.reduced.step(U, V, W, gc, gp, self.free)
            except np.linalg.LinAlgError:
                if not trial:
                    raise
                step = None
            if not trial or (step is not None and not self.reduced.short):
                return step
            self.reduced = None                                # more work than the dense form: that one from here on
        return schur_solve(U, V, W, self.prob.ci, self.prob.pj, gc, gp, self.free)

    def step(self, mu):
        """Returns the cost after the step, the decrease the model predicts, L(0) - L(dx) (eq-gain), and |dx|."""
        dc, dp = self.solve(mu)
        self.last, self.s_new = (dc, dp), self.prob.retract(self.s, dc, dp)
        self.F_new = cost(self.prob, self.s_new, self.kernel)
        dx = np.r_[dc[self.free], dp]
        return self.F_new, 0.5 * dx @ (mu * self.d * dx - self.g), np.linalg.norm(dx)

    def accept(self):
        """Moves to the state of the last step."""
        self.s, self.F = self.s_new, self.F_new

    def arrived(self, g_tol, dx_tol):
        if isinstance(self.reduced, _Iterative):              # a loose step is short and would pass for having arrived
            self.reduced.eta, self.reduced.most = 1e-8, 2 * self.reduced.most if self.reduced.trial else 5000
        def undamped(mu):
            dc, dp = self.solve(mu)
            return np.r_[dc[self.free], dp]
        return at_minimum(self.g, self.d, self.F, undamped, g_tol, dx_tol)


class _LinearCuda:
    """_Linear on the GPU, for a BAL problem with the L2 kernel. The points, the observations and the normal equations stay
    there; only the cameras and their reduced system come here."""

    def __init__(self, cuda, prob, s, free, scaling):
        self.prob, self.free, self.cams, self.scaled = prob, free, State(s.T, np.zeros((0, 3)), s.c), scaling == "marquardt"
        self.card = cuda.Bal(s.T, s.X, s.c, prob.z, prob.s, prob.ci, prob.pj)
        self.F = self.card.cost()

    def linearise(self):
        U, gc, g_max, h_max = self.card.linearise()
        self.gc, hU = gc.ravel(), np.einsum("cii->ci", U).ravel()
        self.dU = hU if self.scaled else np.ones_like(hU)
        return np.r_[np.abs(self.gc[self.free]), g_max].max(), np.r_[hU[self.free], h_max].max()

    def step(self, mu):
        S, rhs = self.card.reduce(mu, self.scaled)
        self.dc = _solve_cameras(S, rhs, self.free)
        self.cams_new = self.prob.retract(self.cams, self.dc, np.zeros(0))
        self.F_new, model, sq = self.card.step(self.dc, self.cams_new.T, self.cams_new.c, mu, self.scaled)
        dc = self.dc[self.free]
        model += dc @ (mu * self.dU[self.free] * dc - self.gc[self.free])
        return self.F_new, 0.5 * model, np.sqrt(dc @ dc + sq)

    def accept(self):
        self.card.accept()
        self.cams, self.F = self.cams_new, self.F_new

    @property
    def s(self):
        return self.cams._replace(X=self.card.points()[0])

    def arrived(self, g_tol, dx_tol):
        _, gp, hV, _ = self.card.points()

        def undamped(mu):
            self.step(mu)
            return np.r_[self.dc[self.free], self.card.points()[3].ravel()]
        dV = hV if self.scaled else np.ones_like(hV)
        return at_minimum(np.r_[self.gc[self.free], gp.ravel()], np.r_[self.dU[self.free], dV.ravel()], self.F, undamped,
                          g_tol, dx_tol)


# Observations from which the GPU is the faster one. On simulated problems the two are equal at 1000 to 2000; with many
# cameras the gain stays small above that too, because the Cholesky factorisation stays on the CPU. The first call of a
# process also starts CUDA, 0.15 to 0.25 s, so a single short solve of a problem like BAL 21-11315 does not gain.
_CUDA_MIN = 3000
# Camera unknowns up to which it also comes before conjugate gradients on the processor (8 threads): 5.7 times faster at 630 unknowns, 1.4 at
# 1350, equal at 1620 and 1800, 0.4 at 2250.
_CUDA_TO = 1800
# Observations from which the unformed S of conjugate gradients is on the GPU (ba_cuda.Unformed), which gives the processor's bits.
# Whole ba.solve against 8 threads, 24 pairs each, cameras round one object: median 1.50 times as fast at 108 000 observations, where half
# of the pairs were below the 1.5 asked of a kernel on the GPU, 1.63 at 126 000 and 1.86 at 180 000 (i9-13980HX, laptop RTX 4090). The
# first such solve of a process also starts CUDA, about 0.13 s.
_CUDA_UNFORMED = 125000


def solve(prob, s, kernel=L2, fixed=(), method="lm", max_iter=100, tau=1e-3, update="nielsen", scaling="marquardt",
          g_tol=1e-10, dx_tol=1e-10, keep_steps=False, sparse=None, pcg=None):
    """Levenberg-Marquardt (or Gauss-Newton, method='gn') with the points eliminated by the Schur complement.
    The iteration is slamfoundry.opt.solve's, step for step: D = diag(H) ('marquardt') or I ('levenberg'), mu_0 = tau
    (marquardt) or tau max diag(H), gain ratio eq-gain, Nielsen's update, the same stopping tests. Only the linear
    solve differs. fixed: see free_mask. Returns the state and a SolveReport filled like opt.solve's; with keep_steps the
    accepted steps (dc, dp, D, mu) are kept (key "steps"), for the gauge identity of eq-ba-gauge-step. When the iterations run out,
    converged stays False without a last look: the look costs a linearisation, which local_ba would pay at every
    keyframe.

    sparse: the reduced camera matrix is kept dense, (C cdim)^2 numbers, or as its non-zero blocks, factorised by a sparse
    Cholesky. None lets the measured rule of docs/native-kernels.md choose, which keeps it dense for few cameras and where
    most cameras share points; True or False forces one. The two find the same minimum with other rounding. Block-sparse
    runs on the processor.

    pcg: S is not formed; each step is solved by preconditioned conjugate gradients to a tenth of its first residual
    (_Iterative), and the iterations end at the same minimum. None takes it from 600 camera unknowns where the
    block-sparse form does not pay or fit; while S would fit dense (12000 unknowns, less with a smaller solve.budget), the
    first solve that needs more work than half a dense factorisation hands over to the dense form. True or False forces it
    on or off. Where S cannot be kept, or with True, status cannot test for directions that nothing measures (it is the word
    of stop) and weakest is None, and failures has every step that conjugate gradients left before their tolerance. The
    report's key "products" counts the products with S."""
    one_of("method", method, ("lm", "gn"))
    one_of("update", update, ("nielsen", "marquardt"))
    one_of("scaling", scaling, ("marquardt", "levenberg"))
    free, cuda = free_mask(len(s.T), prob.cdim, fixed), _native.cuda("ba")
    reduced = _reduced(prob, len(s.T), len(s.X), sparse, pcg)
    card = cuda and _plain(prob) and prob.K is None and kernel == L2 and not keep_steps and len(prob.ci) >= _CUDA_MIN
    if card and isinstance(reduced, _Iterative) and reduced.trial and len(s.T) * prob.cdim <= _CUDA_TO:
        reduced, pcg = None, False
    if reduced is None and card:
        at = _LinearCuda(cuda, prob, s, free, scaling)
    else:
        at = _Linear(prob, s, kernel, free, scaling, reduced)
    hist = SolveReport(cost=[at.F], finite=bool(np.isfinite(at.F)), held=int((~free).sum()),
                       unknowns=int(free.sum()) + 3 * len(s.X))
    hist["steps"] = [] if keep_steps else None
    if not hist["finite"]:
        hist.stop = "not finite"
        return at.s, hist
    mu, nu, size, g_max = None, 2.0, np.inf, 0.0      # size, |dx|, is read after a failed first factorisation
    unformed = isinstance(reduced, _Iterative)
    short = reduced.short if unformed and not reduced.trial else []                     # what it says of its last solves; one on trial is replaced
    for it in range(max_iter):
        g_max, h_max = at.linearise()
        if g_max <= g_tol:
            hist["converged"], hist.stop = True, "gradient"
            break
        if method == "gn":
            try:
                F, _, size = at.step(0.0)
            except np.linalg.LinAlgError:
                hist["singular"], hist.stop = True, "singular"
                break
            finally:
                hist.failures += [(it, short.pop(0)) for _ in list(short)]
            at.accept()
            hist["factorisations"] += 1
            hist["cost"].append(F)
            hist["accepted"] += 1
            if keep_steps:
                hist["steps"].append((*at.last, None, 0.0))
            if not np.isfinite(F) or size <= dx_tol:
                hist["converged"] = hist["finite"] = bool(np.isfinite(F))
                hist.stop = "step" if hist["finite"] else "not finite"
                break
            continue
        if mu is None:
            mu = tau if scaling == "marquardt" else tau * h_max                                       # eq-mu0
            mu_min = 1e-20 * mu
        while True:
            try:
                F_new, pred, size = at.step(mu)
            except np.linalg.LinAlgError:
                hist["singular"] = True
                rho = -1.0
                break
            finally:
                hist.failures += [(it, short.pop(0)) for _ in list(short)]
            hist["factorisations"] += 1
            rho = (at.F - F_new) / pred if np.isfinite(F_new) else -1.0
            if rho > 0:
                at.accept()
                if keep_steps:
                    hist["steps"].append((*at.last, np.r_[at.dU.ravel(), at.dV.ravel()], mu))
                mu = max(mu * max(1 / 3, 1 - (2 * rho - 1) ** 3) if update == "nielsen" else mu / 10, mu_min)
                nu = 2.0
                hist["accepted"] += 1
                break
            mu, nu = (mu * nu, 2 * nu) if update == "nielsen" else (mu * 10, nu)
            if mu > 1e30 or size <= dx_tol:
                break
        hist["cost"].append(at.F)
        hist["mu"].append(mu)
        if hist["singular"] or rho <= 0 or size <= dx_tol:
            hist["converged"] = not hist["singular"] and at.arrived(g_tol, dx_tol)
            hist.stop = "singular" if hist["singular"] else "step" if size <= dx_tol else "damping"
            break
    hist.rejected = hist["factorisations"] - hist["accepted"]
    if not (hist["finite"] and np.isfinite(g_max)):   # after a step, or a Jacobian that holds NaN or inf
        hist.stop = "not finite"
    out = at.s
    if unformed:
        hist["products"] = reduced.products
        if not reduced.trial:                            # no S, and a factorisation of H would fill as S does
            return out, hist
        reduced, pcg = None, False                       # S fits dense: a look at the answer may form it
    if reduced is None and len(s.T) * prob.cdim < core._FROM:
        hist.normal_at(partial(_normal_matrix, prob, out, kernel, free), "COLAMD")   # minimum degree on A + A^T takes 9 x as long here
    else:   # points first, then the cameras: COLAMD fills 9 GB at 1000 cameras of a drive, where this takes 1.1 GB
        place = np.arange(len(s.T) * prob.cdim) if reduced is None else reduced.matrix.place
        hist.normal_at(partial(_normal_matrix, prob, out, kernel, free, place), "NATURAL")
    hist.factor_at(partial(_factor, prob, out, kernel, free, sparse, pcg), partial(_layout, prob, out, free))
    return out, hist


def _factor(prob, s, kernel, free, sparse=None, pcg=None):
    """SolveReport.weakest's factorisation at s: the points' blocks inverted and the reduced camera system factorised once, as in a
    step; solve(b) then costs two passes over the observations. b and x are over the free unknowns, cameras first."""
    U, V, W, _, _ = normal_blocks(prob, s, kernel, len(s.T), len(s.X))
    C, c, P, ci, pj = len(U), U.shape[1], len(V), prob.ci, prob.pj
    D = [np.einsum("nii->ni", B).copy() for B in (U, V)]
    for d in D:
        d[~(d > 0)] = 1.0
    kernels = _native.load("ba")
    nf = int(free.sum())
    seen = np.argsort(ci, kind="stable")                          # H_cp by blocks, row by camera: nothing to sum or convert
    E = sp.bsr_matrix((W[seen], pj[seen], np.r_[0, np.cumsum(np.bincount(ci, minlength=C))]), shape=(C * c, 3 * P))
    ET = E.T
    reduced = _reduced(prob, C, P, sparse, pcg)
    for mu in (1e-12, 1e-8):
        Um, Vm = U + mu * D[0][:, :, None] * np.eye(c), V + mu * D[1][:, :, None] * np.eye(3)
        try:
            if reduced is not None:
                back, _, Vi = reduced.factor(Um, Vm, W, np.zeros((C, c)), np.zeros((P, 3)), free)
            else:
                if kernels is None:
                    S, _, _, Vi = reduced_camera_matrix(Um, Vm, W, ci, pj)
                else:
                    Vi = kernels.inverse(Vm)
                    S = kernels.schur(Um, Vi, W, ci, pj, np.zeros((C, c)), np.zeros((P, 3)))[0]
                S = S[np.ix_(free, free)]
                q = 1.0 / np.sqrt(np.diag(S))
                back = partial(_scaled_cho_solve, cho_factor(S * q[:, None] * q[None, :]), q, free)
        except (np.linalg.LinAlgError, ValueError):
            continue

        def solve(b):
            bp = b[nf:].reshape(P, 3)
            rhs = np.zeros(C * c)
            rhs[free] = b[:nf] - (E @ np.einsum("pij,pj->pi", Vi, bp).ravel())[free]
            x = back(rhs)
            return np.r_[x[free], np.einsum("pij,pj->pi", Vi, bp - (ET @ x).reshape(P, 3)).ravel()]
        return solve, np.r_[D[0].ravel()[free], D[1].ravel()], mu
    return None


def _scaled_cho_solve(F, q, free, b):
    x = np.zeros(len(free))
    x[free] = q * cho_solve(F, q * b[free])
    return x


def _layout(prob, s, free):
    """SolveReport.weakest's variables, ("camera", i) and ("point", j), and sizes: the set of camera centres and points for positions,
    1 rad for rotations, the focal length for the focal length of a camera that carries its intrinsics."""
    C, P, c = len(s.T), len(s.X), prob.cdim
    centres = -np.einsum("cji,cj->ci", s.T[:, :3, :3], s.T[:, :3, 3])
    size = extent(np.r_[centres, s.X])
    cam = np.full((C, c), np.inf)
    cam[:, :3], cam[:, 3:6] = size, 1.0
    if s.c is not None and c > 6:
        cam[:, 6] = np.abs(s.c[:, 0])
    block = np.r_[np.repeat(np.arange(C), c)[free], C + np.repeat(np.arange(P), 3)]
    return [("camera", i) for i in range(C)] + [("point", j) for j in range(P)], block, np.r_[cam.ravel()[free], np.full(3 * P, size)]


def _normal_matrix(prob, s, kernel, free, place=None):
    """H of the free unknowns at s, built on the processor whichever path solved: cameras first, or with place, the order of
    the camera coordinates in a sparse factorisation, the points first and then the cameras in that order."""
    U, V, W, _, _ = normal_blocks(prob, s, kernel, len(s.T), len(s.X))
    E = _E(W, prob.ci, prob.pj, len(U), len(V))
    U, V = (sp.bsr_matrix((B, np.arange(len(B)), np.arange(len(B) + 1))) for B in (U, V))  # full_hessian's block_diag is 100 x slower
    keep = np.r_[free, np.ones(V.shape[0], bool)]
    H = sp.bmat([[U, E], [E.T, V]], format="csr")[keep][:, keep]
    if place is None:
        return H
    nf = int(free.sum())
    order = np.r_[np.arange(nf, H.shape[0]), np.argsort(place[free], kind="stable")]
    return H[order][:, order]


class FullProblem:
    """The same problem for slamfoundry.opt.solve, which builds the whole sparse Jacobian and factors the whole H:
    the full solve that check S4 compares the Schur solver with, iteration by iteration."""

    def __init__(self, prob, n_cams, n_pts, fixed=()):
        self.p, self.C, self.P = prob, n_cams, n_pts
        self.free = free_mask(n_cams, prob.cdim, fixed)
        self.cols = np.full(n_cams * prob.cdim, -1)
        self.cols[self.free] = np.arange(self.free.sum())

    def residual(self, s):
        return self.p.residual(s)

    def jacobian(self, s):
        _, Jc, Jp = self.p.blocks(s)
        m, d, c = Jc.shape
        nf = int(self.free.sum())
        cc = self.cols[(self.p.ci[:, None] * c + np.arange(c))]                  # (m, c), -1 where held
        rows = np.arange(m * d).reshape(m, d)
        rc = np.broadcast_to(rows[:, :, None], (m, d, c))
        cc3 = np.broadcast_to(cc[:, None, :], (m, d, c))
        keep = cc3 >= 0
        cp = nf + self.p.pj[:, None] * 3 + np.arange(3)
        rp, cp3 = np.broadcast_to(rows[:, :, None], (m, d, 3)), np.broadcast_to(cp[:, None, :], (m, d, 3))
        return sp.csr_matrix((np.r_[Jc[keep], Jp.ravel()], (np.r_[rc[keep], rp.ravel()], np.r_[cc3[keep], cp3.ravel()])),
                             shape=(m * d, nf + 3 * self.P))

    def retract(self, s, dx):
        dc = np.zeros(self.C * self.p.cdim)
        nf = int(self.free.sum())
        dc[self.free] = dx[:nf]
        return self.p.retract(s, dc, dx[nf:])


# ---------------------------------------------------------------- the same problem on the factor core (slamfoundry 2)

class Reprojection(factors.Factor):
    """Pixels of world points in a pinhole camera, or in a rectified stereo pair with baseline b: pinhole_blocks as a
    factor. Variables T = T_CW (right perturbation, (rho, theta)) and X (world, metres); r in pixels, prediction minus
    measurement. Breaks first when a point reaches the camera plane (z_C <= 0): the formula still gives a pixel."""

    def __init__(self, ci, pj, z, noise, K, b=None, kernel=L2):
        super().__init__([("T", ci), ("X", pj)], noise, kernel)
        self.z, self.K, self.b = np.asarray(z, float), K, b

    def error(self, T, X, jac=True):
        out = pinhole_blocks(T, X, self.K, self.z, self.b, jac)
        return (out[0], list(out[1:])) if jac else (out, None)


class BalReprojection(factors.Factor):
    """bal_blocks as a factor: variables T = T_CW, c = (f, k1, k2) and X. BAL's camera looks along -z, so a visible
    point has z_C < 0. Breaks first, like Reprojection, at the camera plane."""

    def __init__(self, ci, pj, z, noise, kernel=L2):
        super().__init__([("T", ci), ("c", ci), ("X", pj)], noise, kernel)
        self.z = np.asarray(z, float)

    def error(self, T, c, X, jac=True):
        out = bal_blocks(T, X, c, self.z, jac)
        return (out[0], [out[1][:, :, :6], out[1][:, :, 6:], out[2]]) if jac else (out, None)


def to_core(prob, s, kernel=L2, fixed=()):
    """A BA problem and its state as (solve.Problem, values) with the points eliminated; fixed as in free_mask.
    solve() above keeps slamfoundry 1's numbers; the core finds the same minimum with other rounding. Against solve()'s
    NumPy code it is about 4 times faster where many cameras see every point and equal on a sparse problem
    (tools/compare_ba.py); solve() with its compiled kernels is the faster of the two on both."""
    noise = factors.Noise.sigmas(prob.s[:, None])
    held = ~free_mask(len(s.T), prob.cdim, fixed).reshape(-1, prob.cdim)
    if prob.K is None:
        f, M = BalReprojection(prob.ci, prob.pj, prob.z, noise, kernel), {"T": lie.SE3, "c": 3, "X": 3}
    else:
        f, M = Reprojection(prob.ci, prob.pj, prob.z, noise, prob.K, prob.b, kernel), {"T": lie.SE3, "X": 3}
    values = {k: v for k, v in zip("TXc", s) if v is not None}
    return core.Problem(M, [f], {"T": held[:, :6], "c": held[:, 6:]}, eliminate="X"), values


# ---------------------------------------------------------------- the gauge

def gauge_basis(prob, s, scale=True):
    """The directions along which every residual is unchanged (eq-ba-gauge): a rigid motion G = Exp(eps) of the
    world, X -> G X and T_CW -> T_CW G^-1 = T_CW Exp(-eps), and with scale=True a change of scale exp(sigma),
    X -> e^sigma X and t -> e^sigma t, so rho = sigma R^T t. Columns: 6 or 7, rows: all camera then point coordinates."""
    C, P, c = len(s.T), len(s.X), prob.cdim
    G = np.zeros((C * c + 3 * P, 7 if scale else 6))
    Gc = G[:C * c].reshape(C, c, -1)
    Gc[:, :6, :6] = -np.eye(6)
    Gp = G[C * c:].reshape(P, 3, -1)
    Gp[:, :, :3] = np.eye(3)
    Gp[:, :, 3:6] = -lie.hat(s.X)
    if scale:
        Gc[:, :3, 6] = np.einsum("cji,cj->ci", s.T[:, :3, :3], s.T[:, :3, 3])
        Gp[:, :, 6] = s.X
    return G


def gauge_fix(prob, s, scale=True):
    """The smallest hold that removes the gauge (eq-ba-gauge): camera 0's pose (6 coordinates) and, with scale, the
    one translation coordinate of camera 1 that a change of scale moves most. A (C, cdim) bool mask for solve."""
    m = np.zeros((len(s.T), prob.cdim), bool)
    m[0, :6] = True
    if scale:                              # with camera 0 held the map scales about camera 0, wherever the world begins
        c0, c1 = (-T[:3, :3].T @ T[:3, 3] for T in s.T[:2])
        m[1, np.argmax(np.abs(c1 - c0))] = True
    return m


# ---------------------------------------------------------------- a synthetic scene

def synthetic_scene(n_cams=10, n_pts=400, sigma=1.0, stereo=False, outliers=0.0, seed=0, arc_deg=60.0, radius=20.0,
                    box=10.0, noise_init=(0.2, 0.02, 0.3)):
    """Cameras on an arc of the given radius around a cube of points, every camera looking at the cube's centre, all
    points seen by all cameras, KITTI 00's pinhole (and its 0.54 m baseline when stereo). Pixel noise sigma (sigma=0:
    noise-free data, whitened with 1 px); a share `outliers` of the observations is replaced by a pixel offset
    uniform in +-50 px. The start perturbs every camera
    but the first two by noise_init = (m, rad, -) and every point by noise_init[2] m (Gaussian per axis).
    Returns dict(prob, truth, init, K, outlier mask)."""
    rng = np.random.default_rng(seed)
    K = np.array([[718.856, 0, 607.1928], [0, 718.856, 185.2157], [0, 0, 1.0]])
    X = rng.uniform(-box / 2, box / 2, (n_pts, 3))
    a = np.radians(np.linspace(-arc_deg / 2, arc_deg / 2, n_cams))
    T = np.zeros((n_cams, 4, 4))
    for k, ak in enumerate(a):
        cpos = np.array([radius * np.sin(ak), 0.3 * np.sin(3 * ak), -radius * np.cos(ak)])
        zc = -cpos / np.linalg.norm(cpos)
        xc = np.cross([0, 1.0, 0], zc); xc /= np.linalg.norm(xc)
        Rwc = np.c_[xc, np.cross(zc, xc), zc]
        T[k] = inv_T(np.r_[np.c_[Rwc, cpos], [[0, 0, 0, 1]]])
    ci, pj = np.repeat(np.arange(n_cams), n_pts), np.tile(np.arange(n_pts), n_cams)
    Xc = np.einsum("nij,nj->ni", T[ci, :3, :3], X[pj]) + T[ci, :3, 3]
    z = project(Xc, K)
    if stereo:
        z = np.c_[z, project(Xc - [0.54, 0, 0], K)[:, 0]]
    z = z + rng.normal(0, sigma, z.shape)
    out = rng.random(len(z)) < outliers
    z[out, :2] += rng.uniform(-50, 50, (out.sum(), 2))
    T0 = T.copy()
    T0[2:] = T[2:] @ lie.exp_se3(np.c_[rng.normal(0, noise_init[0], (n_cams - 2, 3)),
                                        rng.normal(0, noise_init[1], (n_cams - 2, 3))])
    X0 = X + rng.normal(0, noise_init[2], X.shape)
    return dict(prob=BA(ci, pj, z, sigma or 1.0, K, 0.54 if stereo else None), truth=State(T, X), init=State(T0, X0),
                K=K, outlier=out)


# ---------------------------------------------------------------- BAL

def read_bal(path):
    """A BAL problem (bz2 text): header n_cams n_points n_obs, then (camera, point, x, y) per observation, then 9
    numbers per camera (Rodrigues r, t, f, k1, k2) and 3 per point. Returns the problem and its start state."""
    with bz2.open(path, "rt") as fh:
        nc, npt, no = (int(x) for x in fh.readline().split())
        obs = np.loadtxt(fh, max_rows=no)
        par = np.loadtxt(fh).ravel()
    cam = par[:9 * nc].reshape(nc, 9)
    T = np.tile(np.eye(4), (nc, 1, 1))
    T[:, :3, :3] = lie.exp_so3(cam[:, :3])
    T[:, :3, 3] = cam[:, 3:6]
    return BA(obs[:, 0].astype(int), obs[:, 1].astype(int), obs[:, 2:4]), State(T, par[9 * nc:].reshape(npt, 3), cam[:, 6:9].copy())


# ---------------------------------------------------------------- local BA on stereo VO keyframes

class _Obs:
    """Observations of map points by keyframes, appended in keyframe order (growable arrays)."""

    def __init__(self):
        self.n, self.kf, self.pt = 0, np.zeros(1024, int), np.zeros(1024, int)
        self.z, self.s, self.good = np.zeros((1024, 3)), np.zeros(1024), np.zeros(1024, bool)
        self.start = []                                                         # first observation of each keyframe

    def add(self, kf, pt, z, s):
        m = len(pt)
        while self.n + m > len(self.kf):
            for a in ("kf", "pt", "z", "s", "good"):
                v = getattr(self, a)
                setattr(self, a, np.concatenate([v, np.zeros_like(v)]))
        sl = slice(self.n, self.n + m)
        self.kf[sl], self.pt[sl], self.z[sl], self.s[sl], self.good[sl] = kf, pt, z, s, True
        self.start.append(self.n)
        self.n += m


def local_problem(kfT, X, ob, K, b, window=10, fix_gauge=True, lookback=40):
    """The local bundle-adjustment problem of eq-ba-local, built from the current map: the last `window` keyframes
    (the Handbook's K1) and every point they see, plus, with fix_gauge, every other keyframe that sees one of those
    points (K2, held). With no K2 keyframe the oldest keyframe of the window is held. Without fix_gauge only the
    window's observations are used and nothing is held. Returns (prob, state, cams, pts, held, idx)."""
    nk = len(kfT)
    lo = ob.start[max(0, nk - window - lookback)]      # ponytail: a point leaves the local map after `lookback` keyframes
    idx = np.arange(lo, ob.n)
    idx = idx[ob.good[idx]]
    win0 = max(0, nk - window)
    pts = np.unique(ob.pt[idx[ob.kf[idx] >= win0]])
    idx = idx[np.isin(ob.pt[idx], pts)]
    if not fix_gauge:
        idx = idx[ob.kf[idx] >= win0]
    cams = np.unique(ob.kf[idx])
    held = cams[cams < win0] if fix_gauge else np.zeros(0, int)
    if fix_gauge and len(held) == 0:
        held = cams[:1]
    ci, pj = np.searchsorted(cams, ob.kf[idx]), np.searchsorted(pts, ob.pt[idx])
    prob = BA(ci, pj, ob.z[idx], ob.s[idx], K, b)
    s = State(np.array([kfT[c] for c in cams]), X[pts].copy())
    return prob, s, cams, pts, np.searchsorted(cams, held), idx


def local_ba(kfT, X, ob, K, b, window=10, iters=10, k=2.0, fix_gauge=True, lookback=40):
    """eq-ba-local: solve local_problem with a Huber kernel for `iters` LM iterations. Updates kfT (list of T_CW)
    and X (map points) in place, marks observations with a whitened error above the 95 % chi-square bound (2 or 3
    rows) as outliers, and returns (number of keyframes, points, observations, LM iterations, seconds)."""
    import time
    t0 = time.time()
    prob, s, cams, pts, held, idx = local_problem(kfT, X, ob, K, b, window, fix_gauge, lookback)
    if len(idx) == 0:                                                       # a covered lens: the window's keyframes see nothing
        return 0, 0, 0, 0, time.time() - t0
    s, h = solve(prob, s, huber(k), held, max_iter=iters)
    for c, T in zip(cams, s.T):
        kfT[c] = T
    X[pts] = s.X
    e = np.linalg.norm(prob.residual(s), axis=1)
    dof3 = ~np.isnan(ob.z[idx, 2])
    ob.good[idx[e > np.where(dof3, np.sqrt(7.815), np.sqrt(5.991))]] = False
    return len(cams), len(pts), len(idx), len(h["cost"]) - 1, time.time() - t0


def stereo_vo_ba(frames, K, b, window=10, iters=10, fix_gauge=True, rule=("ratio", 0.7), n=2000, n_local=30,
                 max_depth=None, row_offset=None, log=None, snap=None):
    """Chapter 10's stereo_vo with a local bundle adjustment after every keyframe (local_ba). Tracking, keyframes and
    the map are slamfoundry.vo's, unchanged; window=0 runs no adjustment and reproduces vo.stereo_vo. Each keyframe
    records its observations: the tracked map points and its new stereo points, with u_R where the stereo match
    exists and sigma = 1.2^level. Every frame is stored relative to the keyframe current when it was tracked, and the
    trajectory is put together at the end from the adjusted keyframes, as ORB-SLAM writes its frame trajectory.
    With snap=k, a copy of the map (keyframe poses, points, observations) as it stands before the adjustment at the
    k-th keyframe is returned in the statistics as "snap", for rebuilding that local problem.
    Returns T_WC (N, 4, 4) and statistics."""
    import copy
    f = K[0, 0]
    max_depth = f * b if max_depth is None else max_depth
    M, ob, kfT = vo.LocalMap(n_local), _Obs(), []
    ref, rel = [], []
    st = {k: [] for k in ("inliers", "keyframe", "lost")}
    bast = []
    T_cw, v, n_kf, n_ref, since = np.eye(4), np.eye(4), 0, None, 0
    for i, (imL, imR) in enumerate(frames):
        pts, desc, oc = vo.orb_features(imL, n)
        lost, used, n_inl = False, np.zeros(len(pts), bool), 0
        im_g, ik = np.zeros(0, int), np.zeros(0, int)
        if i > 0:
            loc = M.local(n_kf)
            T_pred = v @ T_cw
            T, im, ik, _ = vo.track(M.X[loc], M.D[loc], pts, desc, oc, K, imL.shape, T_pred)
            if T is None or len(im) < 30:
                T, lost, ik = T_pred, True, np.zeros(0, int)
            else:
                used[ik], n_inl, im_g = True, len(im), loc[im]
                M.D[loc[im]] = desc[ik]
            v, T_cw = (np.eye(4) if lost else T @ inv_T(T_cw)), T
            since += 1
            if n_ref is None:
                n_ref = n_inl
        kf = i == 0 or lost or vo.need_keyframe(rule, n_inl, n_ref, since)
        if kf:
            if row_offset is None:
                row_offset = vo.stereo_row_offset(imL, imR, n)
            iL, z, d = vo.stereo(pts, desc, imL, imR, f, b, n, max_depth, row_offset)
            new = ~used[iL]
            Xw = (inv_T(T_cw) @ np.c_[vo.backproject(pts[iL[new]], z[new], K), np.ones(new.sum())].T).T[:, :3]
            n_kf += 1
            first = len(M.X)
            M.add(Xw, desc[iL[new]], n_kf)
            uR = np.full(len(pts), np.nan)
            uR[iL] = pts[iL, 0] - d
            kp = np.r_[ik, iL[new]]
            ob.add(len(kfT), np.r_[im_g, first + np.arange(new.sum())], np.c_[pts[kp], uR[kp]], 1.2 ** oc[kp])
            kfT.append(T_cw)
            if snap == len(kfT):
                snap = (list(kfT), M.X.copy(), copy.deepcopy(ob))
            if window:
                bast.append(local_ba(kfT, M.X, ob, K, b, window, iters, fix_gauge=fix_gauge))
                T_cw = kfT[-1]
            n_ref, since = None, 0
        ref.append(len(kfT) - 1)
        rel.append(T_cw @ inv_T(kfT[-1]))
        for k_, x in zip(st, (n_inl, kf, lost)):
            st[k_].append(x)
        if log and i % 500 == 0:
            log(f"frame {i}: {n_inl} inliers, {n_kf} keyframes, {sum(st['lost'])} lost")
    T_wc = np.array([inv_T(R_ @ kfT[k_]) for R_, k_ in zip(rel, ref)])
    out = {k_: np.array(x) for k_, x in st.items()}
    out["row_offset"], out["ba"] = row_offset, np.array(bast).reshape(-1, 5)
    if isinstance(snap, tuple):
        out["snap"] = snap
    return T_wc, out
