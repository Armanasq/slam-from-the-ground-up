"""Rotations and rigid transforms. T_ab maps coordinates in frame b to
frame a: p_a = T_ab p_b. Tangent vectors are (translation, rotation).
Every function accepts leading batch dimensions: (..., 3), (..., 6),
(..., 4, 4)."""

import numpy as np


def hat(w):
    """The matrix with hat(w) @ p == cross(w, p)."""
    w = np.asarray(w, float)
    W = np.zeros(w.shape[:-1] + (3, 3))
    W[..., 0, 1], W[..., 0, 2], W[..., 1, 2] = (
        -w[..., 2],
        w[..., 1],
        -w[..., 0],
    )
    W[..., 1, 0], W[..., 2, 0], W[..., 2, 1] = (
        w[..., 2],
        -w[..., 1],
        w[..., 0],
    )
    return W


def _coefficients(w):
    """sin(t)/t, (1 - cos t)/t^2 and (t - sin t)/t^3 for t = |w|, with
    their series near zero."""
    t2 = (w**2).sum(-1)[..., None, None]
    small = t2 < 1e-6
    s2 = np.where(small, 1.0, t2)
    t = np.sqrt(s2)
    a = np.where(small, 1 - t2 / 6, np.sin(t) / t)
    b = np.where(small, 0.5 - t2 / 24, (1 - np.cos(t)) / s2)
    c = np.where(small, 1 / 6 - t2 / 120, (t - np.sin(t)) / (s2 * t))
    return a, b, c


def exp_se3(xi):
    """Rigid transform from a tangent vector (rho, w)."""
    xi = np.asarray(xi, float)
    rho, w = xi[..., :3], xi[..., 3:]
    a, b, c = _coefficients(w)
    W = hat(w)
    WW = W @ W
    T = np.zeros(xi.shape[:-1] + (4, 4))
    T[..., :3, :3] = np.eye(3) + a * W + b * WW
    T[..., :3, 3] = ((np.eye(3) + b * W + c * WW) @ rho[..., None])[..., 0]
    T[..., 3, 3] = 1
    return T


def log_so3(R):
    """Rotation vector of R, for angles below pi."""
    v = (
        np.stack(
            [
                R[..., 2, 1] - R[..., 1, 2],
                R[..., 0, 2] - R[..., 2, 0],
                R[..., 1, 0] - R[..., 0, 1],
            ],
            -1,
        )
        / 2
    )
    s = np.linalg.norm(v, axis=-1)
    c = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    t = np.arctan2(s, c)  # accurate at both ends, unlike arccos(c)
    k = np.where(s < 1e-8, 1.0, t / np.where(s < 1e-8, 1.0, s))
    return k[..., None] * v


def log_se3(T):
    """The tangent vector xi with exp_se3(xi) == T."""
    w = log_so3(T[..., :3, :3])
    _, b, c = _coefficients(w)
    W = hat(w)
    V = np.eye(3) + b * W + c * (W @ W)
    rho = np.linalg.solve(V, T[..., :3, 3][..., None])[..., 0]
    return np.concatenate([rho, w], -1)


def inv(T):
    """Inverse of a rigid transform, without a general matrix inverse."""
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -(Rt @ T[..., :3, 3][..., None])[..., 0]
    out[..., 3, 3] = 1
    return out


def renormalise(T):
    """The nearest rigid transform. inv() uses R^T as the inverse of R;
    rounding makes that slowly untrue."""
    U, _, Vt = np.linalg.svd(T[..., :3, :3])
    out = T.copy()
    out[..., :3, :3] = U @ Vt
    return out


def act(T, p):
    """Transform points p (n, 3) by one pose (4, 4) or by one pose per
    point (n, 4, 4)."""
    return (T[..., :3, :3] @ p[..., None])[..., 0] + T[..., :3, 3]


def adjoint(T):
    """Ad with T exp(xi) T^-1 == exp(Ad xi)."""
    R = T[..., :3, :3]
    A = np.zeros(T.shape[:-2] + (6, 6))
    A[..., :3, :3] = A[..., 3:, 3:] = R
    A[..., :3, 3:] = hat(T[..., :3, 3]) @ R
    return A
