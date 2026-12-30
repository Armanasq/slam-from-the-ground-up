"""Factors: one protocol for every measurement in a least-squares problem, with its noise, its robust kernel and a
Jacobian check that every factor must pass (design C.2).

THE PROTOCOL
- `values` is a dict {variable type: stacked array}, for example {"x": poses (n, 4, 4), "p": points (P, 3)}.
- A manifold says how a type moves: a lie.Group (right perturbation, X Exp(d), tangent order of slamfoundry.core.lie: SE(3)
  is (rho, theta)) or an int n (vectors in R^n, x + d).
- A factor holds m measurements of one kind. keys = ((type, index array (m,)), ...) names the variables each one
  touches. error(*x) takes those variables already gathered, one array (m, ...) per key, and returns the raw residual
  r (m, d), prediction minus measurement, and a list of Jacobians (m, d, dim_k), all m at once. With jac=False the
  second value is None and the time to build it is saved: a trial step needs only the cost.
- linearize(values) returns r and J whitened: L r and L J with L^T L the information of the measurement.
- The kernel acts on u = |L r|, the Mahalanobis norm of a whole block, never on single rows, so its threshold is in
  sigmas of the whitened residual (chi with d degrees of freedom): opt.huber(1.345) is 1.345 sigma, not 1.345 pixels.

The cost is sum over blocks of rho(u); rho(u) = u^2 / 2 without a kernel.
"""
from typing import NamedTuple
import numpy as np
from .. import _native
from ..core import lie
from .opt import L2


def dim(M):
    return M if isinstance(M, int) else M.dim


def retract(M, x, d):
    """x (+) d for a stack: x Exp(d) on a group, x + d on R^n. # eq-plus"""
    return x + d if isinstance(M, int) else x @ M.exp(d)


# ---------------- noise ----------------

class Noise(NamedTuple):
    """Gaussian noise as its whitener L, L^T L = information = covariance^-1. L is (d, d) for all blocks or (m, d, d)
    for one each; when diag is True only the diagonal is stored, (d,) or (m, d). Units: 1 / unit of the residual.
    Breaks first when a covariance is singular (a direction measured exactly): hold the variable instead."""
    L: np.ndarray
    diag: bool = False

    @staticmethod
    def sigmas(s):
        """Independent rows with standard deviations s, (d,) or (m, d), in the unit of the residual; inf gives a row no weight.
        Raises ValueError for one that is zero, negative or NaN: to know something exactly, hold the variable. 1 / sigma, a variance,
        and degrees in place of radians are valid numbers here and pass. They show after the solve, as a chi2 far from
        dof (solve.SolveReport)."""
        s = np.asarray(s, float)
        if not (s > 0).all():
            raise ValueError(f"standard deviations must be positive, got {s[~(s > 0)].flat[0]:g}; to know a value exactly, hold its variable")
        return Noise(1.0 / s, True)

    @staticmethod
    def cov(C):
        """Covariance C = A A^T gives L = A^-1. Raises LinAlgError when C is not positive definite, ValueError when it is not
        symmetric. An information given as C passes."""
        C = _symmetric(C)
        return Noise(np.linalg.inv(np.linalg.cholesky(C)))

    @staticmethod
    def info(I):
        """Information I = A A^T gives L = A^T. Raises as cov does. A covariance given as I passes."""
        I = _symmetric(I)
        return Noise(np.swapaxes(np.linalg.cholesky(I), -1, -2))

    def whiten(self, M):
        """L M for residuals (m, d) or Jacobians (m, d, k)."""
        if self.diag:
            return self.L * M if M.ndim == 2 else self.L[..., None] * M
        return (self.L @ M[..., None])[..., 0] if M.ndim == 2 else self.L @ M


def _symmetric(S):
    """S (..., d, d), or ValueError: np.linalg.cholesky reads only the lower triangle, and would take a whitener for a covariance.
    The limit, 1e-4 of the largest entry, leaves room for the rounding of float32."""
    S = np.asarray(S, float)
    if (np.abs(S - np.swapaxes(S, -1, -2)) > 1e-4 * np.abs(S).max(initial=0.0)).any():
        raise ValueError("a covariance or an information is symmetric, this matrix is not; a whitener L goes into Noise(L)")
    return S


# ---------------- the protocol ----------------

class Factor:
    """Base of every factor; a subclass sets keys, noise and kernel through __init__ and writes error()."""

    def __init__(self, keys, noise, kernel=L2):
        if not hasattr(noise, "whiten"):
            raise TypeError(f"noise must be a factors.Noise, got {type(noise).__name__}: write Noise.sigmas(s), Noise.cov(C) or Noise.info(I)")
        self.keys = tuple((t, np.asarray(i, int)) for t, i in keys)
        self.noise, self.kernel = noise, kernel

    def error(self, *x, jac=True):
        """Raw residual (m, d) and one Jacobian (m, d, dim_k) per key (None if not jac), at the gathered variables x."""
        raise NotImplementedError

    def gather(self, values):
        return [values[t][i] for t, i in self.keys]

    def residual(self, values):
        return self.noise.whiten(self.error(*self.gather(values), jac=False)[0])

    def linearize(self, values):
        r, J = self.error(*self.gather(values))
        return self.noise.whiten(r), [self.noise.whiten(j) for j in J]


# ---------------- the pose factors ----------------

class Prior(Factor):
    """r = Log(Z^-1 X_i) on group G: a measured pose. X Exp(d) gives E Exp(d), E = Z^-1 X, so dr/dX = Jr^-1(r).
    # eq-prior
    Breaks first when the rotation of E nears pi, where Log jumps. exact=False drops Jr^-1, as GTSAM 4.2 does."""

    def __init__(self, G, name, i, Z, noise, kernel=L2, exact=True):
        super().__init__([(name, i)], noise, kernel)
        self.G, self.Zinv, self.exact = G, G.inv(np.asarray(Z, float)), exact

    def error(self, X, jac=True):
        r = self.G.log(self.Zinv @ X)
        return r, [_jr_inv(self.G, r, self.exact)] if jac else None


class Between(Factor):
    """r = Log(Z^-1 X_i^-1 X_j) on group G: a measured relative pose Z = X_i^-1 X_j (SE(2), SE(3) or Sim(3)).
    With E = Z^-1 X_i^-1 X_j, X_j Exp(d) gives E Exp(d), so dr/dX_j = Jr^-1(r); X_i Exp(d) gives
    Exp(-d) X_i^-1 X_j = X_i^-1 X_j Exp(-Ad(X_j^-1 X_i) d), so dr/dX_i = -Jr^-1(r) Ad(X_j^-1 X_i). # eq-between
    Breaks first when the rotation of E nears pi, where Log jumps. exact=False drops Jr^-1, as GTSAM 4.2 does."""

    def __init__(self, G, name, i, j, Z, noise, kernel=L2, exact=True):
        super().__init__([(name, i), (name, j)], noise, kernel)
        self.G, self.Zinv, self.exact = G, G.inv(np.asarray(Z, float)), exact

    def error(self, Xi, Xj, jac=True):
        kernel = _native.load("graph") if self.G in (lie.SE3, lie.SE2) else None
        if kernel:
            r, Ji, Jj = kernel.between(self.Zinv, Xi, Xj, self.exact, jac)
            return r, [Ji, Jj] if jac else None
        r = self.G.log(self.Zinv @ self.G.inv(Xi) @ Xj)
        if not jac:
            return r, None
        Jj = _jr_inv(self.G, r, self.exact)
        return r, [-Jj @ self.G.Ad(self.G.inv(Xj) @ Xi), Jj]


class Position(Factor):
    """r = t_i - z: the position of a pose is measured (GNSS after conversion to the map frame, metres), for SE(2) or
    SE(3) poses T_WB = [R, t; 0, 1]. T Exp(d) moves t by R rho, so dr/d(rho, theta) = [R, 0]. # eq-position
    arm: where the antenna sits in the body (m), one place or one per row. Then r = t_i + R_i l - z, and the rotation columns are
    -R l^. Without it the antenna is taken to sit at the body's origin, and a turn of the body looks like a motion of the arm's length."""

    def __init__(self, G, name, i, z, noise, kernel=L2, arm=None):
        super().__init__([(name, i)], noise, kernel)
        self.G, self.z = G, np.asarray(z, float)
        self.arm = None if arm is None else np.asarray(arm, float)
        if arm is not None and self.arm.shape[-1:] != self.z.shape[-1:]:
            raise ValueError(f"an arm of shape {self.arm.shape} for positions of {self.z.shape[-1]} coordinates")

    def error(self, X, jac=True):
        k = self.z.shape[-1]
        R = X[:, :k, :k]
        r = X[:, :k, k] - self.z
        if self.arm is not None:
            l = np.broadcast_to(self.arm, r.shape)
            r = r + np.einsum("mij,mj->mi", R, l)
        if not jac:
            return r, None
        J = np.zeros((len(X), k, self.G.dim))
        J[:, :, :k] = R
        if self.arm is not None:
            turn = np.stack([-l[:, 1], l[:, 0]], -1)[..., None] if k == 2 else -lie.hat(l)        # d(Exp(theta) l) / d theta
            J[:, :, k:k + turn.shape[-1]] = R @ turn
        return r, [J]


def _jr_inv(G, r, exact):
    return G.jr_inv(r) if exact else np.broadcast_to(np.eye(G.dim), (len(r), G.dim, G.dim))


# ---------------- the check every factor must pass ----------------

def check_factor(f, values, manifolds):
    """Largest relative error of f's Jacobians against central differences through the right retraction, one step h =
    eps^(1/3) max(1, |x|) per variable (|x| the largest entry). Blocks do not share variables here (each is gathered
    into its own copy), so all m are moved at once. The error of a column is relative to its own largest entry, or to
    1e-3 of the block's when the column is smaller than that; that floor keeps a true zero column from dividing 0 by
    rounding. A block that is all zero has nothing to be relative to, and its error is the largest difference itself. The
    method's own floor is about 1e-8, more where the residual curves within h of the point (depth near 0) or jumps
    (rotation within h of pi). A residual or Jacobian that is not finite, at the point or within h of it, gives inf."""
    x = f.gather(values)
    r0, J = f.error(*x)
    if not all(np.isfinite(a).all() for a in (r0, *J)):      # max(0.0, nan) is 0.0: a broken factor would score perfectly
        return np.inf
    worst = 0.0
    for k, (name, _) in enumerate(f.keys):
        M, m = manifolds[name], len(x[k])
        h = np.finfo(float).eps ** (1 / 3) * np.maximum(1.0, np.abs(x[k]).reshape(m, -1).max(1))
        N = np.empty_like(J[k])
        for c, e in enumerate(np.eye(dim(M))):
            r = [f.error(*x[:k], retract(M, x[k], s * h[:, None] * e), *x[k + 1:], jac=False)[0]
                 for s in (1, -1)]
            N[:, :, c] = (r[0] - r[1]) / (2 * h[:, None])
        if not np.isfinite(N).all():
            return np.inf
        col = np.abs(J[k]).max(1)
        scale = np.maximum(col, 1e-3 * col.max(1, keepdims=True))
        worst = max(worst, float((np.abs(J[k] - N).max(1) / np.where(scale > 0, scale, 1.0)).max()))
    return worst
