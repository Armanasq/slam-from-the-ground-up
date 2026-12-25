"""Matrix Lie groups for the whole of slamfoundry: SO(3), SE(3), Sim(3), SE(2) and SE_2(3), batched over leading axes.

THE CONVENTION (one, for every module; tests/test_core_lie.py checks each statement)
- Right perturbation, in the local frame: X (+) tau = X Exp(tau), Y (-) X = Log(X^-1 Y) [@sola2018micro, p. 6,
  eqs. 25-26]. A function named jr_* is the right Jacobian in that sense, jl_* the left one, and
  Jl(tau) = Ad(Exp(tau)) Jr(tau), Jr(tau) = Jl(-tau) [@sola2018micro, p. 10, eqs. 75-76].
- Tangent order: translation first, rotation after, then the rest.
    SO(3) theta (3) | SE(3) (rho, theta) (6) | Sim(3) (rho, theta, sigma) (7), scale s = exp(sigma)
    SE(2) (rho_x, rho_y, theta) (3) | SE_2(3) (rho, nu, theta) (9): position, velocity, rotation.
  GTSAM orders Pose3 tangents (omega, v): convert with slamfoundry.lie.GTSAM_PERM, never by hand.
- Elements are matrices: R (3x3); T = [[R, t], [0, 1]] (4x4); S = [[s R, t], [0, 1]] (4x4); SE(2) [[R2, t], [0, 1]]
  (3x3); SE_2(3) [[R, p, v], [0, 1, 0], [0, 0, 1]] (5x5), as Barfoot writes the extended pose [@barfoot2026state,
  pdf p. 439, eq. 9.197]. T_AB maps B coordinates to A.
- Angles from Log are in [0, pi] (SE(2): (-pi, pi]). Log is discontinuous at pi; no Jacobian of Log exists there.
- Every function takes stacks: a (..., dim) tangent or a (..., n, n) element gives (..., n, n) or (..., dim) back, and
  each slice of a stack equals the call on that slice alone, bit for bit.

PRECISION. Every closed form below divides by a power of theta and cancels near 0, so below SERIES_BELOW = 0.2 rad each
coefficient is its Taylor series to theta^8. Measured by tools/lie_precision.py (2026-12-21) over 10^4 tangents per
group, angle log-uniform in [1e-12, pi - 1e-6], against mpmath at 50 digits: worst relative error 7.4e-15 (SE_2(3),
skew part of exp near pi, beyond the float64 floor of R's entries); exp, log and Ad <= 2.6e-15 everywhere; Jacobians
and their inverses <= 4.1e-15, the worst just above 0.2 rad where the closed forms of D and E start (their eps/th^4
cancellation, damped by the th^2 they multiply). tests/test_core_lie.py asserts <= 1e-13 on fresh seeds.
"""
from typing import Callable, NamedTuple
import numpy as np
from numpy.polynomial.polynomial import polyval

# Below this angle every coefficient uses its Taylor series to theta^8. The closed forms lose about eps / theta^k to
# rounding (k = 2 for B, 4 for D, 5 for E); the series' truncation error, the theta^10 term, is below 3e-15 here
# (2.6e-15 for sin(th)/th at th = 0.2, measured against mpmath; chapter 03 shows what a 1e-8 threshold does to the SE(3)
# Jacobian). At the matrix level the coefficients with the worst rounding multiply theta^2 or theta^4, which is why one
# threshold serves all of them (tools/lie_precision.py measures it).
SERIES_BELOW = 0.2


def hat(w):
    """(..., 3) -> (..., 3, 3) skew-symmetric matrix with hat(w) @ v == cross(w, v) [@sola2018micro, p. 15, eq. 134]."""
    w = np.asarray(w, float)
    z = np.zeros_like(w[..., 0])
    return np.stack([np.stack([z, -w[..., 2], w[..., 1]], -1),
                     np.stack([w[..., 2], z, -w[..., 0]], -1),
                     np.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def vee(W):
    """Inverse of hat for (..., 3, 3) skew-symmetric matrices."""
    return np.stack([W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]], -1)


def _swap(M):
    return np.swapaxes(M, -1, -2)


def _mv(M, v):
    """Matrix times vector over stacks: (..., n, m) (..., m) -> (..., n)."""
    return np.einsum("...ij,...j->...i", M, v)


# ---------------- the scalar coefficients, even functions of theta ----------------
# Each one is a power series in theta^2 with alternating factorial coefficients; the arrays are the first five terms.
# Their closed forms come from the Rodrigues series: K^3 = -theta^2 K for K = hat(theta a), so every power series in K
# collapses to I + a(theta) K + b(theta) K^2 [@barfoot2026state, pdf p. 318, eqs. 8.81-8.82].

def _coef(th, closed, taylor):
    """closed(th) above SERIES_BELOW, else the series sum taylor[k] th^(2k). Works on arrays."""
    th = np.asarray(th, float)
    big = np.abs(th) >= SERIES_BELOW
    return np.where(big, closed(np.where(big, th, 1.0)), polyval(th * th, taylor))


def _A(th):  # sin(th) / th = sum (-1)^k th^2k / (2k+1)!
    return _coef(th, lambda t: np.sin(t) / t, [1, -1 / 6, 1 / 120, -1 / 5040, 1 / 362880])


def _B(th):  # (1 - cos th) / th^2 = sum (-1)^k th^2k / (2k+2)!
    return _coef(th, lambda t: (1 - np.cos(t)) / t**2, [1 / 2, -1 / 24, 1 / 720, -1 / 40320, 1 / 3628800])


def _C(th):  # (th - sin th) / th^3 = sum (-1)^k th^2k / (2k+3)!
    return _coef(th, lambda t: (t - np.sin(t)) / t**3, [1 / 6, -1 / 120, 1 / 5040, -1 / 362880, 1 / 39916800])


def _D(th):  # (1 - th^2/2 - cos th) / th^4 = sum (-1)^(k+1) th^2k / (2k+4)!
    return _coef(th, lambda t: (1 - t**2 / 2 - np.cos(t)) / t**4,
                 [-1 / 24, 1 / 720, -1 / 40320, 1 / 3628800, -1 / 479001600])


def _E(th):  # (th - sin th - th^3/6) / th^5 = sum (-1)^(k+1) th^2k / (2k+5)!
    return _coef(th, lambda t: (t - np.sin(t) - t**3 / 6) / t**5,
                 [-1 / 120, 1 / 5040, -1 / 362880, 1 / 39916800, -1 / 6227020800])


def _F(th):  # 1/th^2 - (1 + cos th) / (2 th sin th): the K^2 coefficient of Jl^-1 (Barfoot's (1 - (th/2) cot(th/2)) / th^2)
    # written with cot(th/2) = (1 + cos th) / sin th, because 1 + cos th cancels near pi; series = sum B_2k-type terms
    return _coef(th, lambda t: 1 / t**2 - 1 / (2 * t * np.tan(t / 2)),
                 [1 / 12, 1 / 720, 1 / 30240, 1 / 1209600, 1 / 47900160])


def _theta(w):
    return np.linalg.norm(w, axis=-1)[..., None, None]


def _series(X):
    """sum_{n>=0} X^n / (n+1)! for stacks (..., n, n): the defining series of the left Jacobian
    [@barfoot2026state, pdf p. 318, eq. 8.82b] and of Sim(3)'s W. It converges for every X (the coefficients fall
    factorially) and has no small-angle case. Each slice stops at its own term, so a stack equals its slices bit for bit."""
    X = np.asarray(X, float)
    shape = X.shape
    X = X.reshape(-1, shape[-1], shape[-1])
    out = np.broadcast_to(np.eye(shape[-1]), X.shape).copy()
    term = out.copy()
    active = np.ones(len(X), bool)
    for n in range(1, 200):
        k = np.flatnonzero(active)
        if not len(k):
            return out.reshape(shape)
        term[k] = term[k] @ X[k] / (n + 1)
        out[k] = out[k] + term[k]
        done = np.abs(term[k]).max(axis=(-2, -1)) < 1e-18 * np.abs(out[k]).max(axis=(-2, -1))
        active[k[done]] = False
    raise ValueError("series did not converge; the argument is too large")


# ---------------- SO(3) ----------------

def exp_so3(w):
    """Rotation vector(s) (..., 3) to rotation matrices, Rodrigues' formula R = I + A K + B K^2 with K = hat(w),
    A = sin(th)/th, B = (1 - cos th)/th^2 [@sola2018micro, p. 15, eq. 134 (with u th = w); @barfoot2026state, pdf p. 304].
    Derivation: Exp(w) = sum K^n / n!, and K^3 = -th^2 K folds the odd and even powers into sin and cos. # eq-exp-so3"""
    K, th = hat(w), _theta(w)
    return np.eye(3) + _A(th) * K + _B(th) * K @ K


def log_so3(R):
    """Rotation vectors of (..., 3, 3) rotations, angle in [0, pi] [@sola2018micro, p. 15, eq. 135]. # eq-log-so3
    From R = I + sin(th) [a]x + (1 - cos th) [a]x^2: the antisymmetric part is (R - R^T)/2 = sin(th) [a]x and the trace
    gives cos th = (tr R - 1)/2, so th = atan2(|vee(.)|, cos th), accurate at every angle (arccos is not, near 0 and pi).
    Up to 90 deg: w = sin(th) a / (sin(th)/th). Beyond, sin(th) a vanishes at pi, so the axis is read from the symmetric
    part (R + R^T)/2 - cos(th) I = (1 - cos th) a a^T [@barfoot2026state, pdf p. 305, eqs. 8.24a-b], from its largest
    diagonal entry, and its sign from sin(th) a (at exactly pi either sign is right).
    Precondition: R is a rotation to rounding. Nothing here projects onto SO(3): for R = Exp(w)(I + S) with S symmetric
    of size delta (a product with a matrix printed to few digits, say), the antisymmetric part gains hat(w) S + S hat(w),
    so the result errs by O(delta) relative, where a projection would leave rounding (tests/test_core_lie.py::
    test_log_is_not_a_projection). Project first (scipy's Rotation.from_matrix does) when that can happen."""
    R = np.asarray(R, float)
    shape = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    w = vee(R - _swap(R)) / 2                                  # sin(th) a
    s, c = np.linalg.norm(w, axis=-1), (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    th = np.arctan2(s, c)
    out = w / _A(th)[:, None]
    far = np.flatnonzero(c < 0)
    if len(far):
        cf, wf = c[far], w[far]
        B = (R[far] + _swap(R[far])) / 2 - cf[:, None, None] * np.eye(3)   # (1 - c) a a^T
        i = np.argmax(np.diagonal(B, axis1=-2, axis2=-1), -1)
        k = np.arange(len(far))
        a = B[k, i] / np.sqrt(B[k, i, i] * (1 - cf))[:, None]               # a up to sign
        a = np.where((np.sum(a * wf, -1) >= 0)[:, None], a, -a)
        out[far] = th[far, None] * a
    return out.reshape(shape + (3,))


def inv_so3(R):
    return _swap(np.asarray(R, float))


def Ad_so3(R):
    """Ad(R) = R [@sola2018micro, p. 15, eq. 139]."""
    return R


def jr_so3(w):
    """Right Jacobian Jr = I - B K + C K^2, C = (th - sin th)/th^3 [@sola2018micro, p. 15, eq. 143;
    @barfoot2026state, pdf p. 318, eq. 8.82a]. Derivation: Jr = sum (-K)^n / (n+1)!, folded with K^3 = -th^2 K. # eq-jr-so3"""
    K, th = hat(w), _theta(w)
    return np.eye(3) - _B(th) * K + _C(th) * K @ K


def jl_so3(w):
    """Left Jacobian Jl(w) = Jr(-w) = Jr(w)^T = I + B K + C K^2 [@sola2018micro, p. 15, eq. 145; @barfoot2026state,
    pdf p. 318, eq. 8.82b]."""
    K, th = hat(w), _theta(w)
    return np.eye(3) + _B(th) * K + _C(th) * K @ K


def jr_inv_so3(w):
    """Inverse right Jacobian I + K/2 + F K^2, F = 1/th^2 - (1 + cos th)/(2 th sin th) [@sola2018micro, p. 15, eq. 144;
    @barfoot2026state, pdf p. 318, eq. 8.81a, where it is (th/2) cot(th/2) I + ... ]. Singular at |w| = 2 pi, never
    reached for |w| <= pi."""
    K, th = hat(w), _theta(w)
    return np.eye(3) + 0.5 * K + _F(th) * K @ K


def jl_inv_so3(w):
    """Inverse left Jacobian I - K/2 + F K^2 [@sola2018micro, p. 15, eq. 146; @barfoot2026state, pdf p. 318, eq. 8.81b]."""
    K, th = hat(w), _theta(w)
    return np.eye(3) - 0.5 * K + _F(th) * K @ K


# ---------------- SE(3), tau = (rho, theta) ----------------

def hat_se3(xi):
    xi = np.asarray(xi, float)
    X = np.zeros(xi.shape[:-1] + (4, 4))
    X[..., :3, :3], X[..., :3, 3] = hat(xi[..., 3:]), xi[..., :3]
    return X


def exp_se3(xi):
    """(..., 6) tangents (rho, theta) to 4x4 poses: R = Exp(theta), t = Jl(theta) rho [@sola2018micro, p. 16, eqs. 172
    and 174 (V = Jl); @barfoot2026state, pdf p. 308, eqs. 8.33-8.34]. Derivation: hat(xi)^n has rotation block K^n and
    translation K^(n-1) rho, so the translation sums to sum K^n/(n+1)! rho = Jl(theta) rho. # eq-exp-se3"""
    xi = np.asarray(xi, float)
    T = np.zeros(xi.shape[:-1] + (4, 4))
    T[..., :3, :3] = exp_so3(xi[..., 3:])
    T[..., :3, 3] = _mv(jl_so3(xi[..., 3:]), xi[..., :3])
    T[..., 3, 3] = 1.0
    return T


def log_se3(T):
    """4x4 poses to (rho, theta): theta = Log(R), rho = Jl(theta)^-1 t [@sola2018micro, p. 16, eq. 173;
    @barfoot2026state, pdf p. 308, eq. 8.35]. # eq-log-se3"""
    T = np.asarray(T, float)
    w = log_so3(T[..., :3, :3])
    return np.concatenate([_mv(jl_inv_so3(w), T[..., :3, 3]), w], -1)


def inv_se3(T):
    """(R, t) -> (R^T, -R^T t), without a general matrix inverse [@sola2018micro, p. 16, eq. 170]. Works on (..., 4, 4)."""
    R, t = T[..., :3, :3], T[..., :3, 3]
    Ti = np.zeros_like(T)
    Ti[..., :3, :3] = np.swapaxes(R, -1, -2)
    Ti[..., :3, 3] = -np.einsum("...ji,...j->...i", R, t)
    Ti[..., 3, 3] = 1.0
    return Ti


def Ad_se3(T):
    """[[R, t^ R], [0, R]] [@sola2018micro, p. 16, eq. 175]. Derivation: T hat(tau) T^-1 has rotation block R K R^T =
    hat(R theta) and translation R rho - (R K R^T) t = R rho + t^ R theta. # eq-ad-se3"""
    T = np.asarray(T, float)
    R = T[..., :3, :3]
    out = np.zeros(T.shape[:-2] + (6, 6))
    out[..., :3, :3] = out[..., 3:, 3:] = R
    out[..., :3, 3:] = hat(T[..., :3, 3]) @ R
    return out


def ad_se3(xi):
    """Small adjoint [[theta^, rho^], [0, theta^]], the Lie bracket ad(a) b = [hat a, hat b]^v, so that
    Ad(Exp(xi)) = exp(ad(xi)) [@barfoot2026state, pdf p. 311, eqs. 8.45-8.50]."""
    xi = np.asarray(xi, float)
    out = np.zeros(xi.shape[:-1] + (6, 6))
    out[..., :3, :3] = out[..., 3:, 3:] = hat(xi[..., 3:])
    out[..., :3, 3:] = hat(xi[..., :3])
    return out


def _q_se3(rho, th_v):
    """The block Q(rho, theta) of the SE(3) left Jacobian, the double series sum_{n,m} theta^n rho^ theta^m / (n+m+2)!
    summed in closed form [@barfoot2026state, pdf p. 320, eq. 8.91a; @sola2018micro, p. 17, eq. 180]:
    Q = rho^/2 + C (W P + P W + W P W) - D (W W P + P W W - 3 W P W) - (D - 3E)/2 (W P W W + W W P W),
    with P = rho^, W = theta^, and C, D, E above (Barfoot's coefficients rewritten: (th^2 + 2 cos th - 2)/(2 th^4) =
    -D, (2th - 3 sin th + th cos th)/(2 th^5) = -(D - 3E)/2). # eq-q-se3"""
    P, W = hat(rho), hat(th_v)
    th = _theta(th_v)
    WP, PW = W @ P, P @ W
    WPW = WP @ W
    C, D, E = _C(th), _D(th), _E(th)
    return 0.5 * P + C * (WP + PW + WPW) - D * (W @ WP + PW @ W - 3 * WPW) - 0.5 * (D - 3 * E) * (WPW @ W + W @ WPW)


def jl_se3(xi):
    """Left Jacobian of SE(3): [[Jl(theta), Q], [0, Jl(theta)]] [@sola2018micro, p. 17, eq. 179a;
    @barfoot2026state, pdf p. 319, eq. 8.90]. # eq-jl-se3"""
    xi = np.asarray(xi, float)
    J = jl_so3(xi[..., 3:])
    out = np.zeros(xi.shape[:-1] + (6, 6))
    out[..., :3, :3] = out[..., 3:, 3:] = J
    out[..., :3, 3:] = _q_se3(xi[..., :3], xi[..., 3:])
    return out


def jl_inv_se3(xi):
    """[[Jl^-1, -Jl^-1 Q Jl^-1], [0, Jl^-1]], the block-triangular inverse [@barfoot2026state, pdf p. 321, eq. 8.100b]."""
    xi = np.asarray(xi, float)
    Ji = jl_inv_so3(xi[..., 3:])
    out = np.zeros(xi.shape[:-1] + (6, 6))
    out[..., :3, :3] = out[..., 3:, 3:] = Ji
    out[..., :3, 3:] = -Ji @ _q_se3(xi[..., :3], xi[..., 3:]) @ Ji
    return out


def jr_se3(xi):
    """Right Jacobian, Jr(xi) = Jl(-xi) [@sola2018micro, p. 10, eq. 76]. GTSAM calls it Pose3::ExpmapDerivative."""
    return jl_se3(-np.asarray(xi, float))


def jr_inv_se3(xi):
    return jl_inv_se3(-np.asarray(xi, float))


# ---------------- Sim(3), tau = (rho, theta, sigma) ----------------

def hat_sim3(z):
    z = np.asarray(z, float)
    X = np.zeros(z.shape[:-1] + (4, 4))
    X[..., :3, :3] = hat(z[..., 3:6]) + z[..., 6, None, None] * np.eye(3)
    X[..., :3, 3] = z[..., :3]
    return X


def exp_sim3(z):
    """(rho, theta, sigma) to [[e^sigma R, W rho], [0, 1]], W = sum (sigma I + theta^)^n / (n+1)! [@gao2021slam,
    pdf p. 93, eq. 3.51]: the same derivation as exp_se3 with the rotation generator sigma I + theta^. W is evaluated
    from its series, so there is no small-angle or small-scale case. # eq-exp-sim3"""
    z = np.asarray(z, float)
    S = np.zeros(z.shape[:-1] + (4, 4))
    S[..., :3, :3] = np.exp(z[..., 6])[..., None, None] * exp_so3(z[..., 3:6])
    S[..., :3, 3] = _mv(_series(hat(z[..., 3:6]) + z[..., 6, None, None] * np.eye(3)), z[..., :3])
    S[..., 3, 3] = 1.0
    return S


def _scale(S):
    return np.cbrt(np.linalg.det(S[..., :3, :3]))


def log_sim3(S):
    """s = det(sR)^(1/3), theta = Log(sR / s), sigma = ln s, rho = W^-1 t (the inverse of exp_sim3)."""
    S = np.asarray(S, float)
    s = _scale(S)
    w = log_so3(S[..., :3, :3] / s[..., None, None])
    sigma = np.log(s)
    W = _series(hat(w) + sigma[..., None, None] * np.eye(3))
    rho = np.linalg.solve(W, S[..., :3, 3, None])[..., 0]
    return np.concatenate([rho, w, sigma[..., None]], -1)


def inv_sim3(S):
    S = np.asarray(S, float)
    s = _scale(S)
    out = np.zeros(S.shape)
    out[..., :3, :3] = _swap(S[..., :3, :3]) / (s**2)[..., None, None]
    out[..., :3, 3] = -_mv(out[..., :3, :3], S[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def Ad_sim3(S):
    """[[s R, t^ R, -t], [0, R, 0], [0, 0, 1]], from (S hat(tau) S^-1)^v. # eq-ad-sim3"""
    S = np.asarray(S, float)
    s = _scale(S)
    R, t = S[..., :3, :3] / s[..., None, None], S[..., :3, 3]
    A = np.zeros(S.shape[:-2] + (7, 7))
    A[..., :3, :3], A[..., :3, 3:6], A[..., :3, 6] = s[..., None, None] * R, hat(t) @ R, -t
    A[..., 3:6, 3:6], A[..., 6, 6] = R, 1.0
    return A


def ad_sim3(z):
    """ad(z) = [[theta^ + sigma I, rho^, -rho], [0, theta^, 0], [0, 0, 0]], from the Lie bracket of sim(3)."""
    z = np.asarray(z, float)
    A = np.zeros(z.shape[:-1] + (7, 7))
    A[..., :3, :3] = hat(z[..., 3:6]) + z[..., 6, None, None] * np.eye(3)
    A[..., :3, 3:6], A[..., :3, 6] = hat(z[..., :3]), -z[..., :3]
    A[..., 3:6, 3:6] = hat(z[..., 3:6])
    return A


def jl_sim3(z):
    """Left Jacobian of Sim(3) from its defining series in ad(z) [@barfoot2026state, pdf p. 318, eq. 8.82b, the same
    series for any matrix Lie group]."""
    return _series(ad_sim3(z))


def jr_sim3(z):
    return jl_sim3(-np.asarray(z, float))


def jl_inv_sim3(z):
    return np.linalg.inv(jl_sim3(z))


def jr_inv_sim3(z):
    return np.linalg.inv(jr_sim3(z))


# ---------------- SE(2), tau = (rho_x, rho_y, theta) [@sola2018micro, p. 16, eqs. 152-164] ----------------

def _rot2(th):
    c, s = np.cos(th), np.sin(th)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def hat_se2(xi):
    xi = np.asarray(xi, float)
    X = np.zeros(xi.shape[:-1] + (3, 3))
    X[..., 0, 1], X[..., 1, 0], X[..., :2, 2] = -xi[..., 2], xi[..., 2], xi[..., :2]
    return X


def exp_se2(xi):
    """(..., 3) -> (..., 3, 3): R = Rot(theta), t = V(theta) rho, V = A I + theta B [1]x [@sola2018micro, p. 16,
    eqs. 156 and 158]. # eq-graph-expse2"""
    xi = np.asarray(xi, float)
    th = xi[..., 2]
    A, Bt = _A(abs(th)), th * _B(abs(th))                     # sin(th)/th and (1 - cos th)/th; both series are even
    T = np.zeros(xi.shape[:-1] + (3, 3))
    T[..., :2, :2] = _rot2(th)
    T[..., 0, 2] = A * xi[..., 0] - Bt * xi[..., 1]
    T[..., 1, 2] = Bt * xi[..., 0] + A * xi[..., 1]
    T[..., 2, 2] = 1.0
    return T


def log_se2(T):
    """(..., 3, 3) poses to (rho, theta), theta in (-pi, pi]: rho = V(theta)^-1 t [@sola2018micro, p. 16, eq. 157], with
    V^-1 = [[A, Bt], [-Bt, A]] / (A^2 + Bt^2)."""
    T = np.asarray(T, float)
    th = np.arctan2(T[..., 1, 0], T[..., 0, 0])
    A, Bt = _A(abs(th)), th * _B(abs(th))
    t, den = T[..., :2, 2], A * A + Bt * Bt
    return np.stack([(A * t[..., 0] + Bt * t[..., 1]) / den, (A * t[..., 1] - Bt * t[..., 0]) / den, th], -1)


def inv_se2(T):
    R, t = T[..., :2, :2], T[..., :2, 2]
    Ti = np.zeros_like(T)
    Ti[..., :2, :2] = np.swapaxes(R, -1, -2)
    Ti[..., :2, 2] = -np.einsum("...ji,...j->...i", R, t)
    Ti[..., 2, 2] = 1.0
    return Ti


def Ad_se2(T):
    """[[R, -[1]x t], [0, 1]] with [1]x = [[0, -1], [1, 0]] [@sola2018micro, p. 16, eq. 159]. # eq-graph-adse2"""
    A = np.zeros(T.shape)
    A[..., :2, :2] = T[..., :2, :2]
    A[..., 0, 2], A[..., 1, 2], A[..., 2, 2] = T[..., 1, 2], -T[..., 0, 2], 1.0
    return A


def ad_se2(xi):
    """[[theta [1]x, -[1]x rho], [0, 0]]: [hat a, hat b] has no rotation part (planar rotations commute) and translation
    theta_a [1]x rho_b - theta_b [1]x rho_a."""
    xi = np.asarray(xi, float)
    A = np.zeros(xi.shape[:-1] + (3, 3))
    A[..., 0, 1], A[..., 1, 0] = -xi[..., 2], xi[..., 2]
    A[..., 0, 2], A[..., 1, 2] = xi[..., 1], -xi[..., 0]
    return A


def jr_se2(xi):
    """Right Jacobian of SE(2) [@sola2018micro, p. 16, eq. 163], the 1/theta^2 terms through the series above.
    # eq-graph-jrse2"""
    xi = np.asarray(xi, float)
    r1, r2, th = xi[..., 0], xi[..., 1], xi[..., 2]
    a = abs(th)
    A, B, C = _A(a), _B(a), _C(a)                           # sin/th, (1-cos)/th^2, (th-sin)/th^3
    J = np.zeros(xi.shape[:-1] + (3, 3))
    J[..., 0, 0], J[..., 0, 1], J[..., 0, 2] = A, th * B, r1 * th * C - r2 * B
    J[..., 1, 0], J[..., 1, 1], J[..., 1, 2] = -th * B, A, r1 * B + r2 * th * C
    J[..., 2, 2] = 1.0
    return J


def jl_se2(xi):
    """Jl(xi) = Jr(-xi) [@sola2018micro, p. 10, eq. 76; eq. 164 written out]."""
    return jr_se2(-np.asarray(xi, float))


def _inv_upper_se2(J):
    """Inverse of [[V, c], [0, 1]] with V = [[A, b], [-b, A]] a scaled rotation: V^-1 = V^T / (A^2 + b^2), and the last
    column -V^-1 c. A^2 + b^2 = 2 (1 - cos th) / th^2 > 0 for |th| < 2 pi, so it never divides by zero on (-pi, pi]."""
    out = np.zeros(J.shape)
    den = J[..., 0, 0] ** 2 + J[..., 0, 1] ** 2
    out[..., :2, :2] = np.swapaxes(J[..., :2, :2], -1, -2) / den[..., None, None]
    out[..., :2, 2] = -_mv(out[..., :2, :2], J[..., :2, 2])
    out[..., 2, 2] = 1.0
    return out


def jr_inv_se2(xi):
    return _inv_upper_se2(jr_se2(xi))


def jl_inv_se2(xi):
    return _inv_upper_se2(jl_se2(xi))


# ---------------- SE_2(3), tau = (rho, nu, theta): position, velocity, rotation ----------------
# The extended pose [[R, p, v], [0, 1, 0], [0, 0, 1]] [@barfoot2026state, pdf pp. 439-440, eqs. 9.197-9.202]. It is two
# SE(3) translations that share one rotation and never act on each other, so every formula is the SE(3) one, twice.

def hat_se23(xi):
    xi = np.asarray(xi, float)
    X = np.zeros(xi.shape[:-1] + (5, 5))
    X[..., :3, :3], X[..., :3, 3], X[..., :3, 4] = hat(xi[..., 6:]), xi[..., :3], xi[..., 3:6]
    return X


def exp_se23(xi):
    """R = Exp(theta), p = Jl(theta) rho, v = Jl(theta) nu [@barfoot2026state, pdf p. 439, eq. 9.198]."""
    xi = np.asarray(xi, float)
    J = jl_so3(xi[..., 6:])
    X = np.zeros(xi.shape[:-1] + (5, 5))
    X[..., :3, :3] = exp_so3(xi[..., 6:])
    X[..., :3, 3], X[..., :3, 4] = _mv(J, xi[..., :3]), _mv(J, xi[..., 3:6])
    X[..., 3, 3] = X[..., 4, 4] = 1.0
    return X


def log_se23(X):
    X = np.asarray(X, float)
    w = log_so3(X[..., :3, :3])
    Ji = jl_inv_so3(w)
    return np.concatenate([_mv(Ji, X[..., :3, 3]), _mv(Ji, X[..., :3, 4]), w], -1)


def inv_se23(X):
    """[[R^T, -R^T p, -R^T v], [0, 1, 0], [0, 0, 1]] [@barfoot2026state, pdf p. 440, eq. 9.201]."""
    X = np.asarray(X, float)
    out = np.zeros(X.shape)
    out[..., :3, :3] = _swap(X[..., :3, :3])
    out[..., :3, 3:] = -out[..., :3, :3] @ X[..., :3, 3:]
    out[..., 3, 3] = out[..., 4, 4] = 1.0
    return out


def Ad_se23(X):
    """[[R, 0, p^ R], [0, R, v^ R], [0, 0, R]] [@barfoot2026state, pdf p. 440, eq. 9.199]."""
    X = np.asarray(X, float)
    R = X[..., :3, :3]
    out = np.zeros(X.shape[:-2] + (9, 9))
    out[..., :3, :3] = out[..., 3:6, 3:6] = out[..., 6:, 6:] = R
    out[..., :3, 6:], out[..., 3:6, 6:] = hat(X[..., :3, 3]) @ R, hat(X[..., :3, 4]) @ R
    return out


def ad_se23(xi):
    """[[theta^, 0, rho^], [0, theta^, nu^], [0, 0, theta^]] [@barfoot2026state, pdf p. 440, eq. 9.199]."""
    xi = np.asarray(xi, float)
    out = np.zeros(xi.shape[:-1] + (9, 9))
    out[..., :3, :3] = out[..., 3:6, 3:6] = out[..., 6:, 6:] = hat(xi[..., 6:])
    out[..., :3, 6:], out[..., 3:6, 6:] = hat(xi[..., :3]), hat(xi[..., 3:6])
    return out


def jl_se23(xi):
    """[[Jl, 0, Q(rho, theta)], [0, Jl, Q(nu, theta)], [0, 0, Jl]] with Q of eq-q-se3 [@barfoot2026state, pdf p. 440,
    eq. 9.202]."""
    xi = np.asarray(xi, float)
    J = jl_so3(xi[..., 6:])
    out = np.zeros(xi.shape[:-1] + (9, 9))
    out[..., :3, :3] = out[..., 3:6, 3:6] = out[..., 6:, 6:] = J
    out[..., :3, 6:], out[..., 3:6, 6:] = _q_se3(xi[..., :3], xi[..., 6:]), _q_se3(xi[..., 3:6], xi[..., 6:])
    return out


def jl_inv_se23(xi):
    """Block-triangular inverse, as for SE(3): off-diagonal blocks -Jl^-1 Q Jl^-1."""
    xi = np.asarray(xi, float)
    Ji = jl_inv_so3(xi[..., 6:])
    out = np.zeros(xi.shape[:-1] + (9, 9))
    out[..., :3, :3] = out[..., 3:6, 3:6] = out[..., 6:, 6:] = Ji
    out[..., :3, 6:] = -Ji @ _q_se3(xi[..., :3], xi[..., 6:]) @ Ji
    out[..., 3:6, 6:] = -Ji @ _q_se3(xi[..., 3:6], xi[..., 6:]) @ Ji
    return out


def jr_se23(xi):
    return jl_se23(-np.asarray(xi, float))


def jr_inv_se23(xi):
    return jl_inv_se23(-np.asarray(xi, float))


# ---------------- the groups, and operations common to all of them ----------------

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


SO3 = Group("SO(3)", 3, exp_so3, log_so3, Ad_so3, inv_so3, jr_so3, jl_so3, jr_inv_so3, jl_inv_so3)
SE3 = Group("SE(3)", 6, exp_se3, log_se3, Ad_se3, inv_se3, jr_se3, jl_se3, jr_inv_se3, jl_inv_se3)
Sim3 = Group("Sim(3)", 7, exp_sim3, log_sim3, Ad_sim3, inv_sim3, jr_sim3, jl_sim3, jr_inv_sim3, jl_inv_sim3)
SE2 = Group("SE(2)", 3, exp_se2, log_se2, Ad_se2, inv_se2, jr_se2, jl_se2, jr_inv_se2, jl_inv_se2)
SE23 = Group("SE_2(3)", 9, exp_se23, log_se23, Ad_se23, inv_se23, jr_se23, jl_se23, jr_inv_se23, jl_inv_se23)


def plus(G, X, d):
    """The retraction: X (+) d = X Exp(d) [@sola2018micro, p. 6, eq. 25]. # eq-plus"""
    return X @ G.exp(d)


def minus(G, Y, X):
    """Y (-) X = Log(X^-1 Y), the tangent at X that plus() maps to Y [@sola2018micro, p. 6, eq. 26]."""
    return G.log(G.inv(X) @ Y)


def plus_left(G, X, d):
    return G.exp(d) @ X


def minus_left(G, Y, X):
    return G.log(Y @ G.inv(X))


def interp(G, X0, X1, s):
    """Geodesic interpolation X(s) = X0 Exp(s Log(X0^-1 X1)), s in [0, 1] (s outside extrapolates along the same
    geodesic). It equals Barfoot's (X1 X0^-1)^s X0 [@barfoot2026state, pdf p. 326, eq. 8.128], because
    X0 (X0^-1 X1)^s X0^-1 = (X1 X0^-1)^s. It is exact for motion at constant body twist: X(t) = X0 Exp(t xi) gives
    X0^-1 X1 = Exp(xi) and X(s) = X0 Exp(s xi), provided |rotation of xi| < pi so that Log returns xi itself.
    Batched: s (...) broadcasts against stacks of X0 and X1."""
    d = G.log(G.inv(X0) @ X1)
    return X0 @ G.exp(np.asarray(s, float)[..., None] * d)


def jac_inverse(G, X):
    """d(X^-1)/dX = -Ad(X) [@sola2018micro, p. 10, eq. 62]."""
    return -G.Ad(X)


def jac_compose(G, X, Y):
    """d(XY)/dX = Ad(Y^-1) and d(XY)/dY = I [@sola2018micro, p. 10, eqs. 65-66]. # eq-jac-compose"""
    return G.Ad(G.inv(Y)), np.eye(G.dim)


def jac_act(G, X, p):
    """Jacobians of the action X . p with respect to X (right perturbation) and to p. # eq-jac-act
    SO(3): R p; SE(3): R p + t; Sim(3): s R p + t. Not defined here for SE(2) or SE_2(3), which act differently."""
    if G.name not in ("SO(3)", "SE(3)", "Sim(3)"):
        raise ValueError(f"jac_act is written for SO(3), SE(3) and Sim(3), not {G.name}")
    M = X[:3, :3]                              # R, or s R for Sim(3)
    if G.dim == 3:
        return -M @ hat(p), M
    J = np.hstack([M, -M @ hat(p)] + ([(M @ p)[:, None]] if G.dim == 7 else []))
    return J, M


def act(X, p):
    return X @ p if X.shape == (3, 3) else X[:3, :3] @ p + X[:3, 3]
