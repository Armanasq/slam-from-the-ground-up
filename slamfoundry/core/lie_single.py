"""Lie groups SO(3), SE(3) and Sim(3) (chapter 03): exp, log, adjoints, Jacobians, a finite-difference tester, and
first-order uncertainty propagation.

slamfoundry 1's module, kept as it was for the chapters that use it (design C.4, rules 3-4: a v1 name goes only when its
chapter is rewritten). slamfoundry 2's batched version of everything here, with SE(2) and SE_2(3), is slamfoundry.core.lie: the
same formulas and convention, but taking norms over stacks (np.linalg.norm(.., axis=-1)) where this module takes the
norm of one vector (a BLAS dot). The two differ in the last bit of about 6 % of angles, and chapter numbers depend on
those bits, so the functions here are not aliases of core.lie (on 2026-12-21, aliasing slamfoundry 1's copies to core.lie
changed smoke numbers in 15 chapters, among them 05's LM iteration counts). tests/test_surface.py holds this module to its slamfoundry 1 outputs bit for
bit; tests/test_core_lie.py holds core.lie to mpmath.

Conventions, checked by tests/test_lie.py and chapters/03-lie-groups/validate.py:
- Perturbations are on the right, in the local frame: X (+) tau = X Exp(tau) and Y (-) X = Log(X^-1 Y), as in Sola et al.
  [@sola2018micro, eq. 51]. A Jacobian named jr_* or jac_* is a right Jacobian in that sense; jl_* is the left one.
- Tangent order: SE(3) tau = (rho, theta), translation first, as Sola, Barfoot and Gao write it. Sim(3) tau =
  (rho, theta, sigma) with scale s = exp(sigma), as Gao. GTSAM orders Pose3 tangents (omega, v), rotation first:
  convert with GTSAM_PERM, never by hand.
- Elements are 3x3 rotation matrices (SO(3)) or 4x4 matrices [[s R, t], [0, 1]] (SE(3) with s = 1, and Sim(3)).
- Angles are in [0, pi]. The Log is discontinuous at pi, so no Jacobian of Log is defined there.
"""
from typing import Callable, NamedTuple
import numpy as np
from numpy.polynomial.polynomial import polyval
from .lie import inv_se3 as inv_T

# Below this angle every coefficient uses its Taylor series to theta^8. The closed forms lose about eps / theta^2 to
# rounding (worst in the SE(3) Jacobian, whose coefficient D has a 1/theta^4); the series' truncation error is below
# 3e-15 here (2.6e-15 for sin(th)/th at th = 0.2, measured against mpmath). A threshold of 1e-8, right for exp_so3, is wrong for the SE(3) Jacobian (chapter 03, the failure shown).
SERIES_BELOW = 0.2

# xi_gtsam = GTSAM_PERM @ xi_course for SE(3); a 6x6 matrix converts as GTSAM_PERM @ J @ GTSAM_PERM.T
GTSAM_PERM = np.block([[np.zeros((3, 3)), np.eye(3)], [np.eye(3), np.zeros((3, 3))]])


def hat(w):
    """(..., 3) -> (..., 3, 3) skew-symmetric matrix with hat(w) @ v == cross(w, v)."""
    w = np.asarray(w, float)
    if w.ndim == 1:              # one vector: same values, about 25x faster than the np.stack below (tests/test_lie.py)
        return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    z = np.zeros_like(w[..., 0])
    return np.stack([np.stack([z, -w[..., 2], w[..., 1]], -1),
                     np.stack([w[..., 2], z, -w[..., 0]], -1),
                     np.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def vee(W):
    """Inverse of hat for (..., 3, 3) skew-symmetric matrices."""
    return np.stack([W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]], -1)


def _coef(th, closed, taylor):
    """closed(th) above SERIES_BELOW, else the series sum taylor[k] th^(2k). Works on arrays."""
    th = np.asarray(th, float)
    big = np.abs(th) >= SERIES_BELOW          # A, B, C, D are even in th
    return np.where(big, closed(np.where(big, th, 1.0)), polyval(th * th, taylor))


def _A(th):  # sin(th) / th
    return _coef(th, lambda t: np.sin(t) / t, [1, -1 / 6, 1 / 120, -1 / 5040, 1 / 362880])


def _B(th):  # (1 - cos th) / th^2
    return _coef(th, lambda t: (1 - np.cos(t)) / t**2, [1 / 2, -1 / 24, 1 / 720, -1 / 40320, 1 / 3628800])


def _C(th):  # (th - sin th) / th^3
    return _coef(th, lambda t: (t - np.sin(t)) / t**3, [1 / 6, -1 / 120, 1 / 5040, -1 / 362880, 1 / 39916800])


def _D(th):  # (1 - th^2/2 - cos th) / th^4
    return _coef(th, lambda t: (1 - t**2 / 2 - np.cos(t)) / t**4,
                 [-1 / 24, 1 / 720, -1 / 40320, 1 / 3628800, -1 / 479001600])


def _E(th):  # (th - sin th - th^3/6) / th^5
    return _coef(th, lambda t: (t - np.sin(t) - t**3 / 6) / t**5,
                 [-1 / 120, 1 / 5040, -1 / 362880, 1 / 39916800, -1 / 6227020800])


def _F(th):  # 1/th^2 - (1 + cos th) / (2 th sin th), written with cot(th/2): 1 + cos th cancels near pi
    return _coef(th, lambda t: 1 / t**2 - 1 / (2 * t * np.tan(t / 2)),
                 [1 / 12, 1 / 720, 1 / 30240, 1 / 1209600, 1 / 47900160])


def _series(X):
    """sum_{n>=0} X^n / (n+1)!, the defining series of the left Jacobian (eq-jl-series). No small-angle case."""
    out = term = np.eye(len(X))
    for n in range(1, 200):
        term = term @ X / (n + 1)
        out = out + term
        if np.abs(term).max() < 1e-18 * np.abs(out).max():
            return out
    raise ValueError("series did not converge; the argument is too large")


def _theta(w):
    return np.linalg.norm(w, axis=-1)[..., None, None]


# ---------------- SO(3) ----------------

def exp_so3(w):
    """Rotation vector(s) (..., 3) to rotation matrices: Rodrigues' formula. # eq-exp-so3"""
    K, th = hat(w), _theta(w)
    return np.eye(3) + _A(th) * K + _B(th) * K @ K


def log_so3(R):
    """Rotation vector of R with angle in [0, pi]. # eq-log-so3
    The angle comes from atan2 of the antisymmetric and symmetric
    parts, accurate at every angle. Beyond 90 deg the axis is read
    from the symmetric part, R + R^T = 2 cos(th) I + 2 (1 - cos th) a a^T,
    because the antisymmetric part, sin(th) a, vanishes at pi."""
    w = vee(R - R.T) / 2                    # sin(th) a
    s, c = np.linalg.norm(w), (np.trace(R) - 1) / 2
    th = np.arctan2(s, c)
    if c >= 0:
        return w / _A(th)                   # sin(th) a / (sin(th) / th)
    B = (R + R.T) / 2 - c * np.eye(3)       # (1 - c) a a^T
    i = int(np.argmax(np.diag(B)))
    a = B[i] / np.sqrt(B[i, i] * (1 - c))   # a up to sign
    # the sign comes from sin(th) a; at exactly pi either sign is right
    return th * (a if a @ w >= 0 else -a)


def jr_so3(w):
    """Right Jacobian of SO(3) [@sola2018micro, eq. 143]. # eq-jr-so3"""
    K, th = hat(w), _theta(w)
    return np.eye(3) - _B(th) * K + _C(th) * K @ K


def jl_so3(w):
    """Left Jacobian, Jl(w) = Jr(-w) = Jr(w)^T [@sola2018micro, eq. 145]."""
    K, th = hat(w), _theta(w)
    return np.eye(3) + _B(th) * K + _C(th) * K @ K


def jr_inv_so3(w):
    """Inverse right Jacobian [@sola2018micro, eq. 144]. Singular at |w| = 2 pi, never reached for |w| <= pi."""
    K, th = hat(w), _theta(w)
    return np.eye(3) + 0.5 * K + _F(th) * K @ K


def jl_inv_so3(w):
    K, th = hat(w), _theta(w)
    return np.eye(3) - 0.5 * K + _F(th) * K @ K


def Ad_so3(R):
    return R


# ---------------- SE(3), tau = (rho, theta) ----------------

def hat_se3(xi):
    X = np.zeros(xi.shape[:-1] + (4, 4))
    X[..., :3, :3], X[..., :3, 3] = hat(xi[..., 3:]), xi[..., :3]
    return X


def exp_se3(xi):
    """(..., 6) tangent (rho, theta) to 4x4 poses: R = Exp(theta), t = Jl(theta) rho. # eq-exp-se3"""
    xi = np.asarray(xi, float)
    T = np.zeros(xi.shape[:-1] + (4, 4))
    T[..., :3, :3] = exp_so3(xi[..., 3:])
    T[..., :3, 3] = np.einsum("...ij,...j->...i", jl_so3(xi[..., 3:]), xi[..., :3])
    T[..., 3, 3] = 1.0
    return T


def log_se3(T):
    """4x4 pose to (rho, theta): theta = Log(R), rho = Jl(theta)^-1 t. # eq-log-se3"""
    w = log_so3(T[:3, :3])
    return np.concatenate([jl_inv_so3(w) @ T[:3, 3], w])


def Ad_se3(T):
    """Adjoint of SE(3) for tau = (rho, theta): [[R, t^ R], [0, R]] [@sola2018micro, eq. 175]. # eq-ad-se3"""
    R, t = T[:3, :3], T[:3, 3]
    return np.block([[R, hat(t) @ R], [np.zeros((3, 3)), R]])


def ad_se3(xi):
    """Small adjoint ad(xi) = [[theta^, rho^], [0, theta^]], so that Ad(Exp(xi)) = exp(ad(xi))."""
    return np.block([[hat(xi[3:]), hat(xi[:3])], [np.zeros((3, 3)), hat(xi[3:])]])


def _q_se3(rho, th_v):
    """The block Q(rho, theta) of the SE(3) left Jacobian [@sola2018micro, eq. 180; @barfoot2026state]. # eq-q-se3"""
    P, W = hat(rho), hat(th_v)
    th = np.linalg.norm(th_v)
    WP, PW, WPW = W @ P, P @ W, W @ P @ W
    return (0.5 * P + _C(th) * (WP + PW + WPW) - _D(th) * (W @ WP + PW @ W - 3 * WPW)
            - 0.5 * (_D(th) - 3 * _E(th)) * (WPW @ W + W @ WPW))


def jl_se3(xi):
    """Left Jacobian of SE(3): [[Jl(theta), Q], [0, Jl(theta)]] [@sola2018micro, eq. 179a]. # eq-jl-se3"""
    J = jl_so3(xi[3:])
    return np.block([[J, _q_se3(xi[:3], xi[3:])], [np.zeros((3, 3)), J]])


def jl_inv_se3(xi):
    Ji = jl_inv_so3(xi[3:])
    return np.block([[Ji, -Ji @ _q_se3(xi[:3], xi[3:]) @ Ji], [np.zeros((3, 3)), Ji]])


def jr_se3(xi):
    """Right Jacobian, Jr(xi) = Jl(-xi) [@sola2018micro, eq. 76]. GTSAM calls it Pose3::ExpmapDerivative."""
    return jl_se3(-np.asarray(xi, float))


def jr_inv_se3(xi):
    return jl_inv_se3(-np.asarray(xi, float))


# ---------------- Sim(3), tau = (rho, theta, sigma) ----------------

def hat_sim3(z):
    X = np.zeros((4, 4))
    X[:3, :3], X[:3, 3] = hat(z[3:6]) + z[6] * np.eye(3), z[:3]
    return X


def exp_sim3(z):
    """(rho, theta, sigma) to [[e^sigma R, W rho], [0, 1]], W = sum (sigma I + theta^)^n / (n+1)! [@gao2021slam,
    pdf p. 93, eq. 3.51]. W is evaluated from its series, so there is no small-angle or small-scale case. # eq-exp-sim3"""
    z = np.asarray(z, float)
    S = np.eye(4)
    S[:3, :3] = np.exp(z[6]) * exp_so3(z[3:6])
    S[:3, 3] = _series(hat(z[3:6]) + z[6] * np.eye(3)) @ z[:3]
    return S


def log_sim3(S):
    s = np.cbrt(np.linalg.det(S[:3, :3]))
    w = log_so3(S[:3, :3] / s)
    sigma = np.log(s)
    return np.concatenate([np.linalg.solve(_series(hat(w) + sigma * np.eye(3)), S[:3, 3]), w, [sigma]])


def inv_sim3(S):
    s = np.cbrt(np.linalg.det(S[:3, :3]))
    out = np.eye(4)
    out[:3, :3] = S[:3, :3].T / s**2
    out[:3, 3] = -out[:3, :3] @ S[:3, 3]
    return out


def Ad_sim3(S):
    """[[s R, t^ R, -t], [0, R, 0], [0, 0, 1]], from (S tau^ S^-1)^v. # eq-ad-sim3"""
    s = np.cbrt(np.linalg.det(S[:3, :3]))
    R, t = S[:3, :3] / s, S[:3, 3]
    A = np.zeros((7, 7))
    A[:3, :3], A[:3, 3:6], A[:3, 6] = s * R, hat(t) @ R, -t
    A[3:6, 3:6], A[6, 6] = R, 1.0
    return A


def ad_sim3(z):
    """ad(z) = [[theta^ + sigma I, rho^, -rho], [0, theta^, 0], [0, 0, 0]], from the Lie bracket of sim(3)."""
    A = np.zeros((7, 7))
    A[:3, :3], A[:3, 3:6], A[:3, 6] = hat(z[3:6]) + z[6] * np.eye(3), hat(z[:3]), -z[:3]
    A[3:6, 3:6] = hat(z[3:6])
    return A


def jl_sim3(z):
    """Left Jacobian of Sim(3) from its defining series in ad(z) (eq-jl-series)."""
    return _series(ad_sim3(np.asarray(z, float)))


def jr_sim3(z):
    return jl_sim3(-np.asarray(z, float))


def jl_inv_sim3(z):
    return np.linalg.inv(jl_sim3(z))


def jr_inv_sim3(z):
    return np.linalg.inv(jr_sim3(z))


# ---------------- the three groups, and Jacobians common to all of them ----------------

class Group(NamedTuple):
    name: str
    dim: int
    exp: Callable
    log: Callable
    Ad: Callable
    inv: Callable
    jr: Callable
    jl: Callable
    jr_inv: Callable
    jl_inv: Callable


SO3 = Group("SO(3)", 3, exp_so3, log_so3, Ad_so3, lambda R: R.T, jr_so3, jl_so3, jr_inv_so3, jl_inv_so3)
SE3 = Group("SE(3)", 6, exp_se3, log_se3, Ad_se3, inv_T, jr_se3, jl_se3, jr_inv_se3, jl_inv_se3)
Sim3 = Group("Sim(3)", 7, exp_sim3, log_sim3, Ad_sim3, inv_sim3, jr_sim3, jl_sim3, jr_inv_sim3, jl_inv_sim3)


def plus(G, X, d):
    """The course's retraction: X (+) d = X Exp(d). # eq-plus"""
    return X @ G.exp(d)


def minus(G, Y, X):
    """Y (-) X = Log(X^-1 Y), the tangent at X that plus() maps to Y."""
    return G.log(G.inv(X) @ Y)


def plus_left(G, X, d):
    return G.exp(d) @ X


def minus_left(G, Y, X):
    return G.log(Y @ G.inv(X))


def jac_inverse(G, X):
    """d(X^-1)/dX = -Ad(X) [@sola2018micro, eq. 62]."""
    return -G.Ad(X)


def jac_compose(G, X, Y):
    """d(XY)/dX = Ad(Y^-1) and d(XY)/dY = I [@sola2018micro, eqs. 65-66]. # eq-jac-compose"""
    return G.Ad(G.inv(Y)), np.eye(G.dim)


def jac_act(G, X, p):
    """Jacobians of the action X . p with respect to X (right perturbation) and to p. # eq-jac-act
    SO(3): R p; SE(3): R p + t; Sim(3): s R p + t."""
    M = X[:3, :3]                              # R, or s R for Sim(3)
    if G.dim == 3:
        return -M @ hat(p), M
    J = np.hstack([M, -M @ hat(p)] + ([(M @ p)[:, None]] if G.dim == 7 else []))
    return J, M


def act(X, p):
    return X @ p if X.shape == (3, 3) else X[:3, :3] @ p + X[:3, 3]


def numdiff(f, X, plus, minus, dim, h=1e-6):
    """Central-difference Jacobian of f at X.
    Column i is (f(X + h e_i) - f(X - h e_i)) / 2h, where '+' is the
    retraction plus(X, d) and '-' is minus(Y, f(X)) on the output.
    Passing the retraction makes the convention explicit: a right
    Jacobian only matches a tester that perturbs on the right."""
    Y0 = f(X)
    cols = []
    for i in range(dim):
        e = np.zeros(dim)
        e[i] = h
        up, down = minus(f(plus(X, e)), Y0), minus(f(plus(X, -e)), Y0)
        cols.append((up - down) / (2 * h))
    return np.stack(cols, axis=-1)


# ---------------- uncertainty: a Gaussian in the tangent space ----------------

def propagate_cov(dT, Q):
    """First-order covariance of T_N = T_0 prod_k dT_k Exp(n_k),
    n_k ~ N(0, Q), in the right tangent space at the noise-free end
    pose: Sigma <- Ad(dT_k^-1) Sigma Ad(dT_k^-1)^T + Q. # eq-cov-prop"""
    S = np.zeros((6, 6))
    for D in dT:
        A = Ad_se3(inv_T(D))
        S = A @ S @ A.T + Q
    return S


def sample_end_poses(T0, dT, Q, n, rng):
    """Monte Carlo of the same chain: n end poses T_0 prod_k dT_k Exp(n_k), each step's noise drawn exactly."""
    lam, V = np.linalg.eigh(Q)
    L = V * np.sqrt(np.clip(lam, 0, None))     # Q = L L^T; Q may be singular
    T = np.broadcast_to(T0, (n, 4, 4)).copy()
    for D in dT:
        T = T @ D @ exp_se3(rng.standard_normal((n, 6)) @ L.T)
    return T
