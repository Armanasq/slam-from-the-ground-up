"""Batch estimation (chapter 05): Gauss-Newton and Levenberg-Marquardt on manifolds, robust kernels as iteratively
reweighted least squares, a pose graph on SE(3), and covariance from the inverse Hessian.

Conventions (those of slamfoundry.lie, chapter 03):
- A problem supplies whitened residual blocks r (nb, d), so the cost is sum_i rho(|r_i|) with rho(u) = u^2 / 2 for
  plain least squares, a sparse or dense Jacobian of the stacked r with respect to the tangent of the free variables,
  and a retraction x (+) dx. For poses the retraction is the right one, T Exp(dx), tangent (rho, theta).
- Residuals are prediction minus measurement, r = Log(Z^-1 T_i^-1 T_j), so the normal equations read
  (J^T J) dx = -J^T r.
- The robust weight of a block is w(u) = rho'(u) / u, with u the Mahalanobis norm of the block [@barfoot2026state,
  pdf p. 210, eq. 5.70].
"""
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Callable, NamedTuple
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve, eigh_tridiagonal
from scipy.sparse.linalg import splu
from ..core import lie_single as lie
from ..core.pose import inv_T
from ..core.types import one_of


# ---------------- robust kernels ----------------

class Kernel(NamedTuple):
    name: str
    rho: Callable      # cost of a block as a function of its Mahalanobis norm u
    weight: Callable   # rho'(u) / u, the IRLS weight


L2 = Kernel("L2", lambda u: 0.5 * u**2, lambda u: np.ones_like(u))


def huber(k):
    """rho = u^2/2 inside k, k (u - k/2) outside; w = min(1, k/u). # eq-huber"""
    return Kernel(f"Huber({k:g})", lambda u: np.where(u <= k, 0.5 * u**2, k * (u - 0.5 * k)),
                  lambda u: np.minimum(1.0, k / np.maximum(u, 1e-300)))


def cauchy(c):
    """rho = c^2/2 ln(1 + u^2/c^2); w = 1 / (1 + u^2/c^2). # eq-cauchy"""
    return Kernel(f"Cauchy({c:g})", lambda u: 0.5 * c**2 * np.log1p((u / c) ** 2),
                  lambda u: 1.0 / (1.0 + (u / c) ** 2))


def geman_mcclure(c):
    """rho = c^2/2 u^2 / (c^2 + u^2); w = 1 / (1 + u^2/c^2)^2. # eq-gm"""
    return Kernel(f"Geman-McClure({c:g})", lambda u: 0.5 * c**2 * u**2 / (c**2 + u**2),
                  lambda u: 1.0 / (1.0 + (u / c) ** 2) ** 2)


# ---------------- the weakest direction of an answer ----------------

class Weakest(NamedTuple):
    """The direction that the measurements see worst, of those they see at all: SolveReport.weakest. The metric is that of the
    columns of the Jacobian scaled to unit length, H_s = D^-1/2 H D^-1/2 with D = diag(H), so metres, radians and pixels count alike."""
    sigma: float            # standard deviation along it in that metric, 1 / sqrt(smallest eigenvalue of H_s): 1 is a variable measured alone
    digits: float           # log10(sigma^2), the decimal digits of the 16 that solving with H loses along it
    weak: bool              # more than 8 digits lost (not single precision is left), or one sigma moves a variable by more than its size
    direction: np.ndarray   # unit eigenvector of H_s, one number per free unknown, in the solver's order
    move: np.ndarray        # the change of the unknowns at one sigma, in their own units when the residuals are whitened
    carriers: list          # [(variable, share of the direction)], largest first, until 0.9 is covered or five are named
    unseen: int             # directions that nothing sees, left out


def extent(points):
    """The size of a set of positions (n, d): the largest distance from their mean; inf where there is none, so nothing is larger than it."""
    P = np.asarray(points, float)
    r = float(np.linalg.norm(P - P.mean(0), axis=1).max()) if len(P) else 0.0
    return r if r > 0 else np.inf


def pose_layout(X, free):
    """SolveReport.factor_at's layout for a pose graph, poses (n, k, k) with tangent (rho, theta): every free pose is a variable,
    its translation has the size of the graph and its rotation 1 rad."""
    X = np.asarray(X)
    t = X.shape[1] - 1                                            # 2 or 3, with 1 or 3 angles
    one = np.r_[np.full(t, extent(X[:, :t, -1])), np.ones(1 if t == 2 else 3)]
    return [("pose", int(k)) for k in free], np.repeat(np.arange(len(free)), len(one)), np.tile(one, len(free))


def _largest(op, n, basis, tol=1e-10, k_max=120):
    """The largest eigenpair of the symmetric operator op on the complement of the orthonormal columns of basis, by Lanczos with full
    orthogonalisation: inverse iteration that keeps what it has seen. None when op gives no finite number."""
    k_max = min(k_max, n - basis.shape[1])
    V = np.zeros((k_max, n))
    a, b = np.zeros(k_max), np.zeros(k_max)
    v = np.random.default_rng(0).standard_normal(n)              # any start that is not orthogonal to the answer
    for j in range(k_max):
        v -= basis @ (basis.T @ v)
        v -= V[:j].T @ (V[:j] @ v)
        V[j] = v / np.linalg.norm(v)
        v = op(V[j])
        v -= basis @ (basis.T @ v)
        if not np.isfinite(v).all():
            return None
        a[j] = V[j] @ v
        for _ in range(2):                                        # twice is enough (Parlett)
            v -= V[:j + 1].T @ (V[:j + 1] @ v)
        b[j] = np.linalg.norm(v)
        theta, y = eigh_tridiagonal(a[:j + 1], b[:j], select="i", select_range=(j, j)) if j else (a[:1], np.ones((1, 1)))
        if b[j] * abs(y[-1, 0]) <= tol * abs(theta[0]) or j == k_max - 1:
            x = V[:j + 1].T @ y[:, 0]
            return float(theta[0]), x / np.linalg.norm(x)


def _weakest(solve, D, mu, names=None, block=None, size=None):
    """Weakest, from solve(b) = (H + mu diag(D))^-1 b: the largest eigenvalue of D^1/2 (H + mu D)^-1 D^1/2 = (H_s + mu)^-1 is
    1 / (smallest eigenvalue of H_s + mu), and mu does not turn its vectors. Eigenvalues of H_s up to 1e-13 are unseen directions
    (opt.SolveReport.status counts from 1e-14 of the largest column sum); they are projected out one by one. None when more than
    32 are unseen or the solve gives no number."""
    d = np.sqrt(np.where(D > 0, D, 1.0))
    n = len(d)
    basis = np.zeros((n, 0))
    while basis.shape[1] < min(n, 33):
        got = _largest(lambda v: d * solve(d * v), n, basis)
        if got is None:
            return None
        lam, v = 1.0 / got[0] - mu, got[1]
        if lam > 1e-13:
            break
        basis = np.column_stack([basis, v])
    else:
        return None
    sigma = float(1.0 / np.sqrt(lam))
    move = sigma * v / d
    block = np.arange(n) if block is None else block
    share = np.bincount(block, v * v)
    order = np.argsort(share)[::-1][:5]
    order = order[:np.searchsorted(np.cumsum(share[order]), 0.9) + 1]
    carriers = [(int(k) if names is None else names[k], float(share[k])) for k in order]
    weak = bool(lam < 1e-8 or (size is not None and (np.abs(move) > size).any()))
    return Weakest(sigma, float(-np.log10(lam)), weak, v, move, carriers, basis.shape[1])


def _factor_of(H, order="MMD_AT_PLUS_A"):
    """(solve, D, mu) of _weakest from the normal matrix itself, for a solver that keeps no factorisation."""
    D = np.where(H.diagonal() > 0, H.diagonal(), 1.0)
    for mu in (1e-12, 1e-8):
        try:
            if sp.issparse(H):
                lu = splu((H + mu * sp.diags(D)).tocsc(), permc_spec=order, diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
                return lu.solve, D, mu
            c = cho_factor(H + mu * np.diag(D))
            return partial(cho_solve, c), D, mu
        except (RuntimeError, np.linalg.LinAlgError):
            pass
    return None


# ---------------- the report every optimiser gives ----------------

@dataclass
class SolveReport(Mapping):
    """How a solve went, the same record from solve.solve, opt.solve, ba.solve, certify.newton and staircase, robust.gnc,
    calib.calibrate_rotation, vio.Window.optimize, vio.align and fusion.solve. status is the one word to read; stop and converged
    say why the iteration ended and whether the answer is at a minimum. report["cost"] is report.cost, so the histories that
    opt.solve, ba.solve, certify.newton and robust.gnc returned as dicts read as before, with their own extra keys.
    A field a solver does not fill keeps its default; only solve.solve fills nullity and chi2, and only it, certify.newton
    and ba.solve with conjugate gradients fill failures.
    nullity is the number of directions at the answer that no factor sees (6 for a 3-D map with
    nothing held, 7 with one camera): when it is not 0 the answer is one of a family, and a covariance does not exist.
    nullity_from says which test gave it, "svd" or "ldl"; nullity_sure is False when an eigenvalue sits where the LDL
    test cannot tell weak from unseen, or when the two tests disagree.
    chi2 is the sum of squared whitened residuals at the answer and dof the number of equations minus the unknowns that they
    determine. With the right noise chi2 / dof is near 1: far above, the stated noise is too small or a factor is wrong, and
    a covariance from this problem is too small with it. Both are None when a factor has a robust kernel, whose cost is no chi2.
    With rank=False the nullity is not known and dof is that of a fully determined problem. In opt.solve dof is equations minus
    free unknowns.
    weakest, a Weakest, is the direction seen worst of those seen: status says what nothing measures, weakest how little is left of
    the next. It is computed when read, of the undamped normal matrix at the answer (vio.Window: with the landmarks eliminated, so
    the variables are the keyframes). ba.solve factorises the reduced camera system there, solve.solve its last normal equations
    once more, the others the normal matrix. Reading it costs a linearisation, that factorisation and some 5 to 30 back
    substitutions: a few per cent of a solve of many iterations, but a sixth of ba.solve on a well posed problem, half of
    vio.Window.optimize, and as much as the whole of fusion.solve, whose own factor GTSAM does not give out; unseen directions add
    to it.
    None when the solve ended "not finite", when more than 32 directions are unseen, and after unpickling unless it was read before."""
    stop: str = "max_iter"          # why it stopped: "gradient", "step", "cost" (it falls no more), "max_iter", "singular" (no damping made
    #                                 H positive definite), "damping" (none made the cost fall) or "not finite" (a residual
    #                                 or a Jacobian holds NaN or inf; failures names the factor). robust.gnc also "weights" (all
    #                                 0 or 1) and "mu" (mu reached 1), certify.staircase "certificate"
    converged: bool = False         # opt.at_minimum at the answer: gradient or undamped step, whatever the stop was. None where
    #                                 the solver does not ask (Window, align, fusion)
    cost: list = field(default_factory=list)          # at the start and after every accepted step
    mu: list = field(default_factory=list)            # damping of every accepted step; in robust.gnc its control parameter
    accepted: int = 0
    rejected: int = 0
    unknowns: int = 0               # free scalar unknowns
    held: int = 0                   # tangent coordinates held constant
    nullity: int = None             # None when the rank test was switched off, or the solve ended "not finite"
    nullity_from: str = None
    nullity_sure: bool = None
    failures: list = field(default_factory=list)      # (iteration, what happened)
    chi2: float = None
    dof: int = None
    factorisations: int = 0
    finite: bool = True             # False when the cost is not a number
    singular: bool = False          # a factorisation failed, so a step or the whole solve was not there to take

    @property
    def status(self):
        """The same word for the same case from every optimiser: "not finite"; else "singular" when the normal matrix at the answer
        has no inverse (nothing measures some direction, so the answer is one of a family), whatever made the iteration end; else
        stop. Where nullity is not known the test is made when status is first read: one linearisation and one factorisation."""
        if self.stop == "not finite":
            return self.stop
        if self.singular or self.stop == "singular" or self.nullity:
            return "singular"
        normal = self.__dict__.get("_normal")
        if normal is not None and self.nullity is None and "_rank_deficient" not in self.__dict__:
            self._rank_deficient = _no_inverse(normal(), self.__dict__["_order"])
        return "singular" if self.__dict__.get("_rank_deficient") else self.stop

    def normal_at(self, f, order="MMD_AT_PLUS_A"):
        """f() returns the normal matrix J^T J of the free unknowns at the answer; status asks for it and factorises it in
        SuperLU's ordering `order`."""
        self._normal, self._order = f, order
        return self

    def factor_at(self, factor=None, layout=None):
        """What weakest needs beyond normal_at. factor() returns (solve, D, mu) with solve(b) = (H + mu diag(D))^-1 b over the free
        unknowns, or None; without it the normal matrix is factorised. layout() returns (names, block, size): a name per variable,
        the variable of every unknown, and the size of the problem in the unit of every unknown (inf where it has none)."""
        self._factor, self._layout = factor, layout
        return self

    @property
    def weakest(self):
        if "_weakest" not in self.__dict__:
            factor, normal = self.__dict__.get("_factor"), self.__dict__.get("_normal")
            if self.stop == "not finite" or (factor is None and normal is None):
                return None
            got = factor() if factor else _factor_of(normal(), self.__dict__["_order"])
            layout = self.__dict__.get("_layout")
            self._weakest = None if got is None else _weakest(*got, *(layout() if layout else ()))
        return self._weakest

    def __getitem__(self, key):
        if key.startswith("_") or key not in self.__dict__:
            raise KeyError(key)
        return self.__dict__[key]

    def __setitem__(self, key, value):
        self.__dict__[key] = value

    def __iter__(self):
        return (k for k in self.__dict__ if not k.startswith("_"))

    def __len__(self):
        return sum(1 for _ in self)

    def __getstate__(self):
        self.status                                   # the problem stays behind: make the test first
        return {k: v for k, v in self.__dict__.items() if k not in ("_normal", "_factor", "_layout")}


def _no_inverse(H, order="MMD_AT_PLUS_A"):
    """Whether the normal matrix H, its diagonal scaled to 1, has an eigenvalue below 1e-14 of its largest column sum, the level
    solve.nullity counts at: the negative pivots of an L D L^T of H - sigma I count the eigenvalues below sigma."""
    H = sp.csc_matrix(H, dtype=float)
    d = H.diagonal()
    if not np.isfinite(H.data).all():
        return False                                  # "not finite" is its own word
    if not (d > 0).all():
        return True
    Q = sp.diags(1.0 / np.sqrt(d))
    A = Q @ H @ Q
    try:
        lu = splu((A - 1e-14 * abs(A).sum(0).max() * sp.identity(len(d))).tocsc(), permc_spec=order,
                  diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    except RuntimeError:                              # singular to the last bit
        return True
    return bool((lu.perm_r != lu.perm_c).any() or (lu.U.diagonal() <= 0).any())   # a row exchange means a pivot was zero


# ---------------- the solver ----------------

class VectorProblem:
    """A problem in R^n: residual(x) -> (m,) or (nb, d) whitened residuals, jacobian(x) -> (m, n). Retraction is +."""

    def __init__(self, residual, jacobian):
        self.residual_fn, self.jacobian_fn = residual, jacobian

    def residual(self, x):
        r = np.asarray(self.residual_fn(x), float)
        return r.reshape(len(r), -1)

    def jacobian(self, x):
        return self.jacobian_fn(x)

    def retract(self, x, dx):
        return x + dx


def _solve(A, b):
    if sp.issparse(A):
        # SuperLU in symmetric mode with a minimum-degree ordering of A + A^T and no pivoting off the diagonal: for an
        # SPD matrix its factors have the fill of a sparse Cholesky factor (ponytail: CHOLMOD is not installed)
        return splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                    options=dict(SymmetricMode=True)).solve(b)
    return np.linalg.solve(A, b)


def _cost(r, kernel):
    return float(np.sum(kernel.rho(np.linalg.norm(r, axis=1))))


def at_minimum(g, d, cost, undamped, g_tol=1e-10, dx_tol=1e-10):
    """Whether a solve has arrived, judged without the damping: a step can be small only because mu is large, as it is
    after a run of rejections with a wrong Jacobian. # eq-converged
    g is the gradient, d = diag(H), cost = F, undamped(mu) the solution of (H + mu D) dx = -g for a tiny mu (it only
    keeps a free gauge solvable). True when one of three holds: max |g_i| / sqrt(d_i) <= g_tol (whitened units, so it
    does not depend on metres or radians); |dx| <= dx_tol; or the model promises less than 1e-8 of the cost,
    -g^T dx / 2 <= 1e-8 F. It trusts the Jacobian that made g: one whose wrong g is zero cannot be caught here
    (factors.check_factor does that)."""
    if np.abs(g / np.sqrt(np.where(d > 0, d, 1.0))).max() <= g_tol:
        return True
    for mu in (1e-12, 1e-8):
        try:
            dx = undamped(mu)
        except (np.linalg.LinAlgError, RuntimeError):
            continue
        return bool(np.linalg.norm(dx) <= dx_tol or 0 <= -0.5 * g @ dx <= 1e-8 * cost)
    return False


def solve(prob, x, method="lm", kernel=L2, max_iter=100, tau=1e-3, update="nielsen", scaling="marquardt",
          g_tol=1e-10, dx_tol=1e-10, keep_path=False):
    """Minimise sum_i rho(|r_i(x)|) by Gauss-Newton (method='gn') or Levenberg-Marquardt ('lm'). # eq-gn-step
    A kernel other than L2 makes each step a weighted least-squares step with w = rho'(u)/u evaluated at the current x
    (IRLS). LM solves (H + mu D) dx = -g with D = diag(H) ('marquardt') or I ('levenberg'). mu_0 = tau max diag(H) for D = I
    (Madsen et al. 2004, eq. 3.14); with D = diag(H) that scale is already in D, so mu_0 = tau. LM
    accepts a step only if the cost falls, and updates mu from the gain ratio by Nielsen's rule or Marquardt's x10.
    Returns x and a SolveReport: status, stop, cost after every iteration, mu, accepted steps, number of factorisations,
    singular (a factorisation failed), finite (False when the cost is not a number; if it is none at the start, x comes back
    as it was), dof (equations minus unknowns: with the L2 kernel and the right noise, twice the last cost is near it, and
    far above it when a measurement is wrong), and with keep_path the estimate after every iteration (key "x"). converged is
    at_minimum's verdict, not the size of the last damped step (it was until 2026-12-22), and it is asked for as well
    when the iterations run out."""
    one_of("method", method, ("lm", "gn"))
    one_of("update", update, ("nielsen", "marquardt"))
    one_of("scaling", scaling, ("marquardt", "levenberg"))
    r = prob.residual(x)
    cost = _cost(r, kernel)
    hist = SolveReport(cost=[cost], finite=bool(np.isfinite(cost)))
    hist["x"] = [x] if keep_path else None
    if not hist["finite"]:                               # a measurement or the start is not a number: no step can mend that
        hist.stop = "not finite"
        return x, hist
    mu, nu = None, 2.0
    for k in range(max_iter + 1):                        # the last round only asks whether x has arrived
        w = kernel.weight(np.linalg.norm(r, axis=1))
        sw = np.repeat(np.sqrt(w), r.shape[1])
        J = prob.jacobian(x)
        J = (sp.diags(sw) @ J) if sp.issparse(J) else sw[:, None] * J
        rw = sw * r.ravel()
        H = (J.T @ J).tocsc() if sp.issparse(J) else J.T @ J
        g = J.T @ rw
        hist["dof"], hist.unknowns = r.size - len(g), len(g)
        if np.abs(g).max() <= g_tol:
            hist["converged"], hist.stop = True, "gradient"
            break
        d = H.diagonal() if scaling == "marquardt" else np.ones(len(g))
        if k == max_iter:
            D = sp.diags(d) if sp.issparse(H) else np.diag(d)
            hist["converged"] = at_minimum(g, d, cost, lambda m: _solve(H + m * D, -g), g_tol, dx_tol)
            break
        if method == "gn":
            try:
                dx = _solve(H, -g)
            except (np.linalg.LinAlgError, RuntimeError):   # J^T J singular: GN has no step (Gao, pdf p. 124)
                hist["singular"], hist.stop = True, "singular"
                break
            hist["factorisations"] += 1
            x = prob.retract(x, dx)
            r = prob.residual(x)
            cost = _cost(r, kernel)
            hist["cost"].append(cost)
            if keep_path:
                hist["x"].append(x)
            hist["accepted"] += 1
            if not np.isfinite(cost):
                hist["finite"] = False
                break
            if np.linalg.norm(dx) <= dx_tol:
                hist["converged"], hist.stop = True, "step"
                break
            continue
        if mu is None:
            mu = tau if scaling == "marquardt" else tau * H.diagonal().max()   # eq-mu0
            mu_min = 1e-20 * mu      # a long run of good steps would otherwise take mu to 0, where a rejection cannot raise it
        while True:
            A = H + mu * (sp.diags(d) if sp.issparse(H) else np.diag(d))
            try:
                dx = _solve(A, -g)
            except (np.linalg.LinAlgError, RuntimeError):   # a zero column of J makes diag(H) scaling singular too
                hist["singular"] = True
                rho = -1.0
                break
            hist["factorisations"] += 1
            x_new = prob.retract(x, dx)
            r_new = prob.residual(x_new)
            c_new = _cost(r_new, kernel)
            pred = 0.5 * dx @ (mu * d * dx - g)              # L(0) - L(dx), eq-gain
            rho = (cost - c_new) / pred if np.isfinite(c_new) else -1.0
            if rho > 0:
                x, r, cost = x_new, r_new, c_new
                mu = max(mu * max(1 / 3, 1 - (2 * rho - 1) ** 3) if update == "nielsen" else mu / 10, mu_min)
                nu = 2.0
                hist["accepted"] += 1
                break
            mu, nu = (mu * nu, 2 * nu) if update == "nielsen" else (mu * 10, nu)
            if mu > 1e30 or np.linalg.norm(dx) <= dx_tol:
                break
        hist["cost"].append(cost)
        hist["mu"].append(mu)
        if keep_path:
            hist["x"].append(x)
        if hist["singular"] or rho <= 0 or np.linalg.norm(dx) <= dx_tol:      # no step lowers the cost any more, or the step is negligible
            D = sp.diags(d) if sp.issparse(H) else np.diag(d)
            hist["converged"] = not hist["singular"] and at_minimum(g, d, cost, lambda m: _solve(H + m * D, -g), g_tol, dx_tol)
            hist.stop = "singular" if hist["singular"] else "step" if np.linalg.norm(dx) <= dx_tol else "damping"
            break
    hist.rejected = hist["factorisations"] - hist["accepted"]
    if not (hist["finite"] and np.isfinite(g).all()):           # after a step, or a Jacobian that holds NaN or inf
        hist.stop = "not finite"
    hist.normal_at(partial(hessian, prob, x, kernel))
    if hasattr(prob, "layout"):
        hist.factor_at(layout=partial(prob.layout, x))
    if kernel is L2 and hasattr(prob, "question_noise"):
        prob.question_noise(x, 2 * cost, hist["dof"])
    return x, hist


def hessian(prob, x, kernel=L2):
    """Gauss-Newton Hessian J^T W J at x (with the IRLS weights of the kernel)."""
    r = prob.residual(x)
    sw = np.repeat(np.sqrt(kernel.weight(np.linalg.norm(r, axis=1))), r.shape[1])
    J = prob.jacobian(x)
    J = (sp.diags(sw) @ J) if sp.issparse(J) else sw[:, None] * J
    return (J.T @ J).tocsc() if sp.issparse(J) else J.T @ J


def marginal_cov(H, blocks, dim, joint=False):
    """Diagonal blocks of H^-1 for the variables in blocks (indices into the free variables, each of size dim), by
    solving H X = E for their columns only; with joint=True the whole (len(blocks) dim)^2 joint block. # eq-cov-hinv
    A block is counted among the free variables: with pose 0 held, pose 10 is block 9. graph.PoseGraph.covariance takes the numbers of
    the poses. Raises ValueError when H is singular to rounding, as when nothing holds the graph: H_kk (H^-1)_kk is at
    least 1, and beyond 1e12 rounding has eaten most digits of the variance."""
    cols = np.concatenate([np.arange(b * dim, (b + 1) * dim) for b in blocks])
    E = np.zeros((H.shape[0], len(cols)))
    E[cols, np.arange(len(cols))] = 1.0
    try:
        X = _solve(H, E)
    except (RuntimeError, np.linalg.LinAlgError):               # singular to the last bit
        X = np.full(E.shape, np.nan)
    grow = H.diagonal()[cols] * X[cols, np.arange(len(cols))]
    if not ((grow > 0.5) & (grow < 1e12)).all():
        raise ValueError("H is singular to rounding, so there is no covariance: does a prior or a fixed variable hold the graph?")
    if joint:
        return X[cols]
    return [X[b * dim:(b + 1) * dim, k * dim:(k + 1) * dim] for k, b in enumerate(blocks)]


# ---------------- a pose graph on SE(3) ----------------

def between_residual(Ti, Tj, Z, exact=True):
    """r = Log(Z^-1 T_i^-1 T_j) and its right Jacobians with respect to T_i and T_j. # eq-between
    T_j Exp(d) turns E = Z^-1 T_i^-1 T_j into E Exp(d), so dr/dT_j = Jr^-1(r). T_i Exp(d) turns T_i^-1 T_j into
    Exp(-d) T_i^-1 T_j = T_i^-1 T_j Exp(-Ad(T_j^-1 T_i) d), so dr/dT_i = -Jr^-1(r) Ad(T_j^-1 T_i).
    exact=False drops Jr^-1(r) (I and -Ad), the approximation GTSAM 4.2's BetweenFactorPose3 uses (measured in ch05)."""
    E = inv_T(Z) @ inv_T(Ti) @ Tj
    r = lie.log_se3(E)
    Jinv = lie.jr_inv_se3(r) if exact else np.eye(6)
    return r, -Jinv @ lie.Ad_se3(inv_T(Tj) @ Ti), Jinv


# Stacked copies of slamfoundry.lie's single-pose log_se3, jr_inv_se3 and Ad_se3, for PoseGraph. They reproduce lie's bits
# exactly: a stacked matmul gives the same bits as lie's per-pose matmul, and sqrt(v @ v) those of np.linalg.norm(v)
# (a BLAS dot), where einsum and norm(axis=-1) would not (measured; slamfoundry.lie's docstring says why the bits matter).
# ponytail: they exist only for speed (the per-factor loop was 90 % of chapter 05); tests/test_opt.py holds them to lie.

def _slots(A):
    """Copy of a stack (n, ...) with every item starting on a 16-byte boundary. OpenBLAS rounds a product differently
    when an operand is not 16-byte aligned, as every other 3-vector or 3x3 of a packed stack is; lie's single arrays
    always are. Measured: unpadded, a third of 3x3 matrix-vector products differ from lie's in the last bit."""
    n, k = len(A), A[0].size
    buf = np.empty((n, -(-k // 2) * 2))
    buf[:, :k] = A.reshape(n, -1)
    return buf[:, :k].reshape(A.shape)


def _mv(A, v):
    return (_slots(A) @ _slots(v)[..., None])[..., 0]


def _norm(v):
    """np.linalg.norm of each vector (a BLAS dot), for v already laid out in memory as lie's operand is."""
    return np.sqrt((v[..., None, :] @ v[..., :, None])[..., 0, 0])


def _log_se3_s(T):
    R = T[:, :3, :3]
    w = lie.vee(R - np.swapaxes(R, -1, -2)) / 2
    c = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    w = w / lie._A(np.arctan2(_norm(_slots(w)), c))[:, None]
    for k in np.flatnonzero(c < 0):                     # beyond 90 deg: lie.log_so3's other branch
        w[k] = lie.log_so3(R[k])
    return np.concatenate([_mv(lie.jl_inv_so3(w), T[:, :3, 3]), w], -1)


def _jr_inv_se3_s(xi):
    xi = -xi                                            # Jr^-1(xi) = Jl^-1(-xi)
    rho, th_v = xi[:, :3], xi[:, 3:]
    P, W = lie.hat(rho), lie.hat(th_v)
    buf = np.empty((len(xi), 8))                        # lie._q_se3's norm is of xi[3:], 24 bytes into an aligned
    buf[:, :6] = xi                                     # 6-vector, so 8 bytes off alignment: the same here
    th = _norm(buf[:, 3:6])[:, None, None]
    WP, PW, WPW = W @ P, P @ W, W @ P @ W
    Q = (0.5 * P + lie._C(th) * (WP + PW + WPW) - lie._D(th) * (W @ WP + PW @ W - 3 * WPW)
         - 0.5 * (lie._D(th) - 3 * lie._E(th)) * (WPW @ W + W @ WPW))
    Ji = lie.jl_inv_so3(th_v)
    out = np.zeros((len(xi), 6, 6))
    out[:, :3, :3] = out[:, 3:, 3:] = Ji
    out[:, :3, 3:] = -Ji @ Q @ Ji
    return out


def _Ad_se3_s(T):
    R = T[:, :3, :3]
    out = np.zeros((len(T), 6, 6))
    out[:, :3, :3] = out[:, 3:, 3:] = R
    out[:, :3, 3:] = lie.hat(T[:, :3, 3]) @ R
    return out


def question_noise(graph, X, chi2, dof):
    """Warn when the whiteners L of a pose graph look like covariances or informations, which have the same shape and hardly change the
    poses, while the variances come out wrong by orders of magnitude. chi2 and dof are those at the minimum X, without a robust kernel.
    A covariance: chi2 / dof is below 1e-4, that is, the errors are 100 times smaller than stated, and between 0.1 and 10 when L is
    read as a covariance. For a right L that takes a stated deviation above 10 m or rad as well. An information: above 100, and between
    0.1 and 10 when read as one, and L symmetric with entries off the diagonal, which a Cholesky factor never is.
    The other reading has its minimum elsewhere, so its chi2 is taken after one Gauss-Newton step with its own weights.
    What it cannot see: a diagonal information, because a wrong loop closure leaves the same trace (compare chi2 with dof),
    a covariance with deviations above about 0.2, and data without noise, where every reading gives 0."""
    if dof is None or dof <= 0 or not 0 < chi2 < np.inf or 1e-4 <= chi2 / dof <= 100:
        return
    L = np.array([f[-1] for f in [*graph.factors, *graph.priors]])
    off = np.abs(L * (1 - np.eye(L.shape[-1]))).max()
    if np.abs(L - np.swapaxes(L, 1, 2)).max() > 1e-9 * np.abs(L).max() or chi2 > dof and off == 0:
        return
    try:
        A = np.linalg.cholesky(L)
        name, right = ("covariance", np.linalg.inv(A)) if chi2 < dof else ("information", np.swapaxes(A, 1, 2))
        W = sp.block_diag(right @ np.linalg.inv(L), format="csr")               # from the whitening given to the other one
        J, r = W @ graph.jacobian(X), W @ graph.residual(X).ravel()
        other = np.sum((r - J @ _solve(J.T @ J, J.T @ r))**2)
    except (np.linalg.LinAlgError, RuntimeError):
        return
    if 0.1 < other / dof < 10:
        warnings.warn(f"chi2 is {chi2:.2g} with {dof} degrees of freedom, and {other:.2g} if L is a{'n' * (name[0] == 'i')} {name}. L must be "
                      "the whitener, L^T L = information: write factors.Noise.cov(C) or Noise.info(I) in its place", RuntimeWarning, stacklevel=3)


class PoseGraph:
    """Poses T_k (N, 4, 4); factors (i, j, Z, L) with L the inverse Cholesky factor of the measurement covariance
    (whitening, r_w = L r); priors (i, Z, L) with r = Log(Z^-1 T_i). Poses in `fixed` are held constant: that is
    how the gauge is fixed without a prior. The tangent of the free poses is stacked in pose order, 6 per pose. exact=False uses
    between_residual's GTSAM-style Jacobian (no Jr^-1) for the between factors. Every between factor is evaluated at
    once, with the same bits as between_residual one factor at a time."""

    question_noise = question_noise

    def layout(self, X):
        """Each free pose a variable, for SolveReport.weakest (pose_layout)."""
        return pose_layout(X, self.free)

    def __init__(self, n, factors, priors=(), fixed=(), exact=True):
        self.n, self.factors, self.priors, self.exact = n, list(factors), list(priors), exact
        self.fixed = set(fixed)
        self.free = [k for k in range(n) if k not in self.fixed]
        self.col = {k: c for c, k in enumerate(self.free)}
        f = self.factors
        self._I, self._J = np.array([q[0] for q in f], int), np.array([q[1] for q in f], int)
        self._Zinv = np.array([inv_T(q[2]) for q in f]).reshape(-1, 4, 4)
        self._L = np.array([q[3] for q in f]).reshape(-1, 6, 6)
        self._colarr = np.array([self.col.get(k, -1) for k in range(n)], int)

    @staticmethod
    def whitener(cov):
        return np.linalg.inv(np.linalg.cholesky(cov))

    def _E(self, X):
        """Z^-1 T_i^-1 T_j of every factor."""
        return self._Zinv @ np.array([inv_T(x) for x in X])[self._I] @ X[self._J]

    def residual(self, X):
        out = list(_mv(self._L, _log_se3_s(self._E(X))))
        out += [L @ lie.log_se3(inv_T(Z) @ X[i]) for i, Z, L in self.priors]
        return np.array(out)

    def jacobian(self, X):
        a, c = np.repeat(np.arange(6), 6), np.tile(np.arange(6), 6)     # row and column of each entry of a 6x6 block
        m = len(self.factors)
        Jinv = _jr_inv_se3_s(_log_se3_s(self._E(X))) if self.exact else np.broadcast_to(np.eye(6), (m, 6, 6))
        Ti_inv_Tj = np.array([inv_T(x) for x in X])[self._J] @ X[self._I]
        blk = np.stack([self._L @ (-Jinv @ _Ad_se3_s(Ti_inv_Tj)), self._L @ Jinv], 1).reshape(m, 2, 36)
        kk = np.stack([self._I, self._J], 1)                            # (m, 2): pose of each block, i then j
        keep = self._colarr[kk] >= 0
        b = np.broadcast_to(np.arange(m)[:, None], (m, 2))
        rows, cols, vals = [(6 * b[keep])[:, None] + a], [(6 * self._colarr[kk][keep])[:, None] + c], [blk[keep]]
        for b, (i, Z, L) in enumerate(self.priors, m):
            if i in self.col:
                M = L @ lie.jr_inv_se3(lie.log_se3(inv_T(Z) @ X[i]))
                rows.append((6 * b + a)[None]); cols.append((6 * self.col[i] + c)[None]); vals.append(M.ravel()[None])
        nb = m + len(self.priors)
        return sp.csr_matrix((np.concatenate(vals).ravel(), (np.concatenate(rows).ravel(), np.concatenate(cols).ravel())),
                             shape=(6 * nb, 6 * len(self.free)))

    def retract(self, X, dx):
        """T_k Exp(dx_k) for every free pose. # eq-plus"""
        X = X.copy()
        X[self.free] = X[self.free] @ lie.exp_se3(dx.reshape(-1, 6))
        return X


def kitti_pose_graph(T, stride=10, sig_odo=(0.05, 0.002), sig_loop=(0.1, 0.005), radius=5.0, gap=50, spacing=20,
                     seed=0):
    """A pose graph from ground-truth poses T (N, 4, 4): keyframes T[::stride], odometry between consecutive keyframes,
    and loop closures where the route revisits a place (keyframes at least `gap` apart and within `radius` m; for each
    later keyframe the nearest earlier one, then at most one closure per `spacing` keyframes). Every measurement is the
    true relative pose times Exp(n), n ~ N(0, diag(sig_t^2 x3, sig_r^2 x3)). Used by the chapter 05 lab and exercise,
    so both see the same data. Returns a dict with the true keyframes, factors (i, j, Z, L), the loop pairs, the
    covariances and the dead-reckoning start (odometry composed from the true first keyframe)."""
    rng = np.random.default_rng(seed)
    X = T[::stride]
    n = len(X)
    p = X[:, :3, 3]
    D = np.linalg.norm(p[:, None] - p[None], axis=2)
    best = {}
    for j in range(n):
        i = int(np.argmin(D[: max(j - gap + 1, 0), j])) if j >= gap else None
        if i is not None and D[i, j] < radius:
            best[j] = i
    loops, last = [], -spacing
    for j in sorted(best):
        if j - last >= spacing:
            loops.append((best[j], j))
            last = j
    cov = lambda s: np.diag([s[0] ** 2] * 3 + [s[1] ** 2] * 3)
    C_o, C_l = cov(sig_odo), cov(sig_loop)
    pairs = [(k, k + 1) for k in range(n - 1)] + loops
    sig = np.array([np.r_[[sig_odo[0]] * 3, [sig_odo[1]] * 3]] * (n - 1) + [np.r_[[sig_loop[0]] * 3, [sig_loop[1]] * 3]] * len(loops))
    rel = np.array([inv_T(X[i]) @ X[j] for i, j in pairs])
    Z = rel @ lie.exp_se3(rng.standard_normal((len(pairs), 6)) * sig)
    Lo, Ll = PoseGraph.whitener(C_o), PoseGraph.whitener(C_l)
    factors = [(i, j, Z[k], Lo if k < n - 1 else Ll) for k, (i, j) in enumerate(pairs)]
    X0 = np.empty_like(X)
    X0[0] = X[0]
    for k in range(n - 1):
        X0[k + 1] = X0[k] @ Z[k]
    return dict(X=X, factors=factors, loops=loops, X0=X0, cov_odo=C_o, cov_loop=C_l)
