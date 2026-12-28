"""Cumulative B-splines on SO(3) x R^3 (chapter 22): basis, evaluation with time derivatives, least-squares fit, and
the IMU signals a trajectory implies.

Conventions, as in slamfoundry.lie: rotations R_WB (body in world), perturbations on the right, so the angular velocity
returned is the body-frame rate omega_B with R_dot = R hat(omega_B), the quantity a gyroscope measures. The rotation
spline is the right-multiplied cumulative form of Sommer et al. [@sommer2020efficient, eq. 23]; the time derivatives
use their recursions (eqs. 38 and 46). Uniform knots: segment i covers [t0 + i dt, t0 + (i + 1) dt) and uses control
points i .. i + k - 1.
"""
from math import comb, factorial
from typing import NamedTuple
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from .lie_single import exp_so3

GRAVITY = 9.81      # m/s^2, the course's one value (slamfoundry.imu.GRAVITY)


def blending_matrix(k=4):
    """Uniform B-spline blending matrix M (k x k): p(u) = [p_i .. p_{i+k-1}] M (1, u, .., u^{k-1})^T.
    Entry formula of Sommer et al. [@sommer2020efficient, eq. 18]. # eq-blend"""
    M = np.zeros((k, k))
    for s in range(k):
        for n in range(k):
            M[s, n] = comb(k - 1, n) / factorial(k - 1) * sum(
                (-1) ** (l - s) * comb(k, l - s) * (k - 1 - l) ** (k - 1 - n) for l in range(s, k))
    return M


def cumulative_matrix(k=4):
    """Cumulative blending matrix: row j is the sum of rows j .. k-1 of M. Its first row is (1, 0, .., 0). # eq-cumulative"""
    return np.cumsum(blending_matrix(k)[::-1], axis=0)[::-1]


def lambdas(u, k=4):
    """Cumulative basis lambda_j(u) and its first and second derivatives with respect to u, each (n, k). # eq-lambda"""
    u = np.asarray(u, float)[:, None]
    n = np.arange(k)
    U = u ** n
    dU = n * u ** np.maximum(n - 1, 0)
    ddU = n * (n - 1) * u ** np.maximum(n - 2, 0)
    Mt = cumulative_matrix(k)
    return U @ Mt.T, dU @ Mt.T, ddU @ Mt.T


def log_so3_batch(R):
    """Rotation vectors of (..., 3, 3) rotations, vectorised, through scipy's Rotation.
    Not slamfoundry.core.lie.log_so3, and not interchangeable with it: scipy first projects the matrix onto SO(3) (through
    a unit quaternion), core.lie reads sin(th) a from the antisymmetric part and assumes an exact rotation. Chapter 22
    fits T_RB = T_RS T_BS^-1, and EuRoC's printed T_BS (vicon0/sensor.yaml) is off SO(3) by 7.4e-6, so the control
    points are too; on chapter 22's check D3 core.lie then gives an omega error of 4.6e-6 rad/s where this gives 2.8e-9
    (tests/test_core_lie.py::test_log_is_not_a_projection)."""
    R = np.asarray(R, float)
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))


class Spline(NamedTuple):
    t0: float               # time of the first knot (s)
    dt: float               # knot spacing (s)
    R: np.ndarray           # (N, 3, 3) rotation control points
    P: np.ndarray           # (N, 3) translation control points
    k: int = 4              # order (4 = cubic)

    @property
    def t_end(self):
        return self.t0 + (len(self.P) - self.k + 1) * self.dt


def _segment(t, t0, dt, n_ctrl, k):
    s = (np.asarray(t, float) - t0) / dt
    n_seg = n_ctrl - k + 1
    if s.min() < -1e-9 or s.max() > n_seg + 1e-9:
        raise ValueError(f"time outside the spline: [{t0}, {t0 + n_seg * dt}] s")
    i = np.clip(np.floor(s).astype(int), 0, n_seg - 1)
    return i, s - i


def so3_eval(R, t0, dt, t, k=4):
    """R(t), body angular velocity omega (rad/s) and angular acceleration (rad/s^2) at times t.
    R(u) = R_i prod_j Exp(lambda_j d_j), d_j = Log(R_{i+j-1}^T R_{i+j}) [@sommer2020efficient, eq. 23];
    omega and its derivative by the recursions of their eqs. 38 and 46, with respect to u, then divided by dt, dt^2."""
    i, u = _segment(t, t0, dt, len(R), k)
    lam, dlam, ddlam = lambdas(u, k)
    D = log_so3_batch(np.swapaxes(R[:-1], 1, 2) @ R[1:])        # d for every pair of neighbours
    Rt = R[i].copy()
    w = np.zeros((len(u), 3))
    a = np.zeros((len(u), 3))
    for j in range(1, k):
        d = D[i + j - 1]
        A = exp_so3(lam[:, j, None] * d)
        Rt = Rt @ A
        w = np.einsum("nji,nj->ni", A, w) + dlam[:, j, None] * d                     # eq-omega-rec
        a = (dlam[:, j, None] * np.cross(w, d) + np.einsum("nji,nj->ni", A, a)
             + ddlam[:, j, None] * d)                                               # eq-alpha-rec
    return Rt, w / dt, a / dt ** 2


def r3_eval(P, t0, dt, t, k=4):
    """Position, velocity and acceleration of the R^3 spline: p(u) = p_i + sum_j lambda_j (p_{i+j} - p_{i+j-1})."""
    i, u = _segment(t, t0, dt, len(P), k)
    lam, dlam, ddlam = lambdas(u, k)
    p, v, acc = P[i].copy(), np.zeros((len(u), 3)), np.zeros((len(u), 3))
    for j in range(1, k):
        dp = P[i + j] - P[i + j - 1]
        p += lam[:, j, None] * dp
        v += dlam[:, j, None] * dp
        acc += ddlam[:, j, None] * dp
    return p, v / dt, acc / dt ** 2


def evaluate(s, t):
    """All of it at times t: R (n,3,3), omega_B, alpha_B, p, v, a (world)."""
    R, w, al = so3_eval(s.R, s.t0, s.dt, t, s.k)
    p, v, a = r3_eval(s.P, s.t0, s.dt, t, s.k)
    return R, w, al, p, v, a


def predict_imu(s, t, g=GRAVITY):
    """Gyroscope and accelerometer readings the trajectory implies, without bias or noise, in the body frame:
    omega_B, and specific force R^T (a_W - g_W) with g_W = (0, 0, -g), as in slamfoundry.imu. # eq-imu-pred"""
    R, w, _, _, _, a = evaluate(s, t)
    return w, np.einsum("nji,nj->ni", R, a + np.array([0.0, 0.0, g]))


def knots_for(t, dt, k=4):
    """t0 and the number of control points so that segments of length dt cover [t[0], t[-1]]. The knot range is
    centred on the data: started at t[0], a span just over a whole number of segments leaves the last segment with
    samples only near u = 0, where the last control point's weight u^3/6 vanishes and the fit is singular."""
    span = t[-1] - t[0]
    n_seg = int(np.ceil(span / dt - 1e-9))
    return float(t[0] - (n_seg * dt - span) / 2), n_seg + k - 1


def _design(t, t0, dt, n_ctrl, k):
    """Sparse matrix B with p(t_m) = sum_s B[m, s] P[s] (ordinary, not cumulative, basis)."""
    i, u = _segment(t, t0, dt, n_ctrl, k)
    W = (u[:, None] ** np.arange(k)) @ blending_matrix(k).T          # (n, k): weight of control i + s
    rows = np.repeat(np.arange(len(t)), k)
    cols = (i[:, None] + np.arange(k)).ravel()
    return csr_matrix(coo_matrix((W.ravel(), (rows, cols)), shape=(len(t), n_ctrl)))


def fit_r3(t, p, dt, k=4):
    """Least-squares control points of an R^3 spline through samples p (n, 3). Linear: normal equations."""
    t0, n = knots_for(t, dt, k)
    B = _design(t, t0, dt, n, k)
    return t0, spsolve((B.T @ B).tocsc(), B.T @ p)


def fit_so3(t, Rm, dt, k=4, iters=10, tol=1e-7, h=1e-6):
    # ponytail: tol 1e-7 rad sits above the ~5e-9 rad step noise of the finite-difference Jacobian (V2_01: 3 iterations)
    """Least-squares rotation control points: minimise sum_m |Log(Rm_m^T R(t_m))|^2 by Gauss-Newton on right
    perturbations R_c <- R_c Exp(x_c). Each control point starts at the sample nearest its centre time.
    Jacobian by central differences: control points c, c + k, c + 2k, .. never share a sample, so perturbing all of
    them at once and reading each sample's change gives k x 3 columns per pair of evaluations. The normal equations
    are banded and solved directly. Returns t0, the control points and the number of iterations used."""
    t0, n = knots_for(t, dt, k)
    centre = t0 + (np.arange(n) - (k - 2) / 2) * dt
    Rc = Rm[np.clip(np.searchsorted(t, centre), 0, len(t) - 1)].copy()
    i, u = _segment(t, t0, dt, n, k)
    lam, Rmt = lambdas(u, k)[0], np.swapaxes(Rm, 1, 2)
    m = np.arange(len(t))
    rows = (3 * m[:, None, None, None] + np.arange(3)[None, None, :, None]).repeat(k, 1).repeat(3, 3)
    cols = (3 * (i[:, None, None, None] + np.arange(k)[None, :, None, None])
            + np.arange(3)[None, None, None, :]).repeat(3, 2)

    def resid(R):                                            # the rotation of so3_eval, without its derivatives
        D, Rt = log_so3_batch(np.swapaxes(R[:-1], 1, 2) @ R[1:]), R[i]
        for j in range(1, k):
            Rt = Rt @ exp_so3(lam[:, j, None] * D[i + j - 1])
        return log_so3_batch(Rmt @ Rt)

    for it in range(1, iters + 1):
        r = resid(Rc)
        blocks = np.zeros((len(t), k, 3, 3))                 # [sample, window slot, residual axis, control axis]
        for c in range(k):
            for a in range(3):
                x = np.zeros((n, 3))
                x[c::k, a] = h
                d = (resid(Rc @ exp_so3(x)) - resid(Rc @ exp_so3(-x))) / (2 * h)
                blocks[m, (c - i) % k, :, a] = d
        J = csr_matrix(coo_matrix((blocks.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * len(t), 3 * n)))
        dx = spsolve((J.T @ J).tocsc(), -(J.T @ r.ravel()))
        Rc = Rc @ exp_so3(dx.reshape(-1, 3))
        if np.abs(dx).max() < tol:
            break
    return t0, Rc, it


def fit(t, T, dt, k=4):
    """Spline on SO(3) x R^3 fitted to poses T (n, 4, 4) at times t (sorted, s), knot spacing dt."""
    t0, P = fit_r3(t, T[:, :3, 3], dt, k)
    _, R, _ = fit_so3(t, T[:, :3, :3], dt, k)
    return Spline(t0, dt, R, P, k)
