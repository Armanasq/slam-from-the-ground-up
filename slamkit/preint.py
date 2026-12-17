"""IMU preintegration on the manifold (chapter 19): preintegrated rotation, velocity and position between two keyframes,
their covariance, the first-order bias Jacobians, the bias correction, and the IMU factor's residual.

Follows Forster et al. 2017 [@forster2017preintegration] and the SLAM Handbook, section 11.2 [@carlone2026handbook],
with the course's conventions (chapter 03, slamkit.lie): rotations are perturbed on the right, R = R_bar Exp(phi).
- Measurement model as in slamkit.imu: w_m = w + b_g + n_g, a_m = R^T (a_W - g_W) + b_a + n_a, g_W = (0, 0, -g).
- Noise and residual order: (phi, v, p), as Forster and the Handbook write them; biases (b_g, b_a). With a bias
  random walk the state is (phi, v, p, b_g, b_a). GTSAM orders its preintegrated vector (theta, p, v) and its
  combined state (theta, p, v, b_a, b_g); convert with GTSAM_PERM9 / GTSAM_PERM15, never by hand. GTSAM's theta is
  a rotation vector, not a right perturbation: d phi = J_r(theta) d theta (chapter 19 measures this).
- Noise densities are continuous, as in sensor.yaml; each sample's covariance is density^2 / dt (eq-white-discrete).
Arrays may carry leading batch dimensions: gyro and acc (..., n, 3), biases (..., 3).
"""
from typing import NamedTuple
import numpy as np
from .imu import GRAVITY
from .lie import exp_so3, hat, jr_so3, log_so3

_I3 = np.eye(3)
# x_gtsam = GTSAM_PERM9 @ x_course for (phi, v, p) -> (theta, p, v); a covariance converts as P @ S @ P.T
GTSAM_PERM9 = np.kron(np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]), _I3)
# (phi, v, p, b_g, b_a) -> (theta, p, v, b_a, b_g)
GTSAM_PERM15 = np.kron(np.array([[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 1],
                                 [0, 0, 0, 1, 0]]), _I3)


class Preint(NamedTuple):
    dR: np.ndarray          # (..., 3, 3) Delta R_ij
    dv: np.ndarray          # (..., 3)    Delta v_ij, frame i, gravity removed
    dp: np.ndarray          # (..., 3)    Delta p_ij
    dt: float               # t_j - t_i
    bg: np.ndarray          # the biases the samples were integrated with
    ba: np.ndarray
    dR_dbg: np.ndarray      # (..., 3, 3) first-order bias Jacobians (eq-bias-jac)
    dv_dbg: np.ndarray
    dv_dba: np.ndarray
    dp_dbg: np.ndarray
    dp_dba: np.ndarray
    cov: np.ndarray         # (..., 9, 9) or (..., 15, 15) with a bias walk; None without noise


def _mv(M, x):
    return np.einsum("...ij,...j->...i", M, x)


def preintegrate(gyro, acc, dt, bg, ba, noise=None, walk=None):
    """Preintegrate n samples taken dt apart, with the biases (bg, ba) held constant over the interval.
    noise = (sigma_g, sigma_a): continuous white-noise densities (rad/s/sqrt(Hz), m/s^2/sqrt(Hz)); gives the 9x9
    covariance of (phi, v, p) (eq-cov-rec). walk = (sigma_bg, sigma_ba): bias random-walk densities; gives the
    15x15 covariance of (phi, v, p, b_g, b_a), with the bias drifting inside the interval."""
    gyro, acc = np.asarray(gyro, float), np.asarray(acc, float)
    bg, ba = np.asarray(bg, float), np.asarray(ba, float)
    n = gyro.shape[-2]
    shape = np.broadcast_shapes(gyro.shape[:-2], acc.shape[:-2], bg.shape[:-1], ba.shape[:-1])
    dR = np.broadcast_to(_I3, shape + (3, 3)).copy()
    dv, dp = np.zeros(shape + (3,)), np.zeros(shape + (3,))
    Z = np.zeros(shape + (3, 3))
    dR_dbg, dv_dbg, dv_dba, dp_dbg, dp_dba = Z.copy(), Z.copy(), Z.copy(), Z.copy(), Z.copy()
    m = 9 if walk is None else 15
    S = None if noise is None else np.zeros(shape + (m, m))
    if noise is not None:
        Q = np.zeros((m, m))                           # per-sample covariance of (n_g, n_a[, walk_g, walk_a])
        Q[:3, :3], Q[3:6, 3:6] = noise[0] ** 2 / dt * _I3, noise[1] ** 2 / dt * _I3      # eq-white-discrete
        if walk is not None:
            Q[9:12, 9:12], Q[12:15, 12:15] = walk[0] ** 2 * dt * _I3, walk[1] ** 2 * dt * _I3
    for k in range(n):
        w = gyro[..., k, :] - bg
        a = acc[..., k, :] - ba
        dRk = exp_so3(w * dt)
        Jr = jr_so3(w * dt)
        Ra = dR @ hat(a)                               # Delta R_ik a^
        if S is not None:                              # eq-cov-rec: Sigma <- A Sigma A^T + B Q B^T
            A = np.broadcast_to(np.eye(m), shape + (m, m)).copy()
            A[..., :3, :3] = np.swapaxes(dRk, -1, -2)
            A[..., 3:6, :3] = -Ra * dt
            A[..., 6:9, :3] = -0.5 * Ra * dt ** 2
            A[..., 6:9, 3:6] = _I3 * dt
            B = np.zeros(shape + (m, 6 if walk is None else 12))
            B[..., :3, :3] = Jr * dt
            B[..., 3:6, 3:6] = dR * dt
            B[..., 6:9, 3:6] = 0.5 * dR * dt ** 2
            if walk is not None:                       # the drifting bias enters like the white noise
                A[..., :9, 9:] = B[..., :9, :6]
                B[..., 9:, 6:] = np.eye(6)
                Qb = np.zeros((12, 12))
                Qb[:6, :6], Qb[6:, 6:] = Q[:6, :6], Q[9:, 9:]
            else:
                Qb = Q[:6, :6]
            S = A @ S @ np.swapaxes(A, -1, -2) + B @ Qb @ np.swapaxes(B, -1, -2)
        # eq-bias-jac, incrementally; position first, because it uses the values at k
        dp_dba = dp_dba + dv_dba * dt - 0.5 * dR * dt ** 2
        dp_dbg = dp_dbg + dv_dbg * dt - 0.5 * Ra @ dR_dbg * dt ** 2
        dv_dba = dv_dba - dR * dt
        dv_dbg = dv_dbg - Ra @ dR_dbg * dt
        dR_dbg = np.swapaxes(dRk, -1, -2) @ dR_dbg - Jr * dt
        # eq-preint: the measurements themselves
        dp = dp + dv * dt + 0.5 * _mv(dR, a) * dt ** 2
        dv = dv + _mv(dR, a) * dt
        dR = dR @ dRk
    return Preint(dR, dv, dp, n * dt, bg, ba, dR_dbg, dv_dbg, dv_dba, dp_dbg, dp_dba, S)


def correct(pim, bg, ba):
    """First-order bias correction (eq-bias-update): the preintegrated (dR, dv, dp) at new biases, without
    integrating again."""
    dbg, dba = np.asarray(bg, float) - pim.bg, np.asarray(ba, float) - pim.ba
    dR = pim.dR @ exp_so3(_mv(pim.dR_dbg, dbg))
    dv = pim.dv + _mv(pim.dv_dbg, dbg) + _mv(pim.dv_dba, dba)
    dp = pim.dp + _mv(pim.dp_dbg, dbg) + _mv(pim.dp_dba, dba)
    return dR, dv, dp


def predict(Ri, vi, pi, pim, bg, ba, g=GRAVITY):
    """State at keyframe j from the state at i and the bias-corrected preintegrated measurements (eq-predict)."""
    dR, dv, dp = correct(pim, bg, ba)
    gW, T = np.array([0.0, 0.0, -g]), pim.dt
    return Ri @ dR, vi + gW * T + _mv(Ri, dv), pi + vi * T + 0.5 * gW * T ** 2 + _mv(Ri, dp)


def residual(Ri, vi, pi, Rj, vj, pj, pim, bg, ba, g=GRAVITY):
    """The IMU factor's residual (r_phi, r_v, r_p) between keyframes i and j at the biases (bg, ba) of keyframe i
    (eq-residual). Zero when the states agree with the bias-corrected measurements; its squared Mahalanobis norm
    under pim.cov is the factor's cost."""
    dR, dv, dp = correct(pim, bg, ba)
    gW, T = np.array([0.0, 0.0, -g]), pim.dt
    RiT = np.swapaxes(Ri, -1, -2)
    E = np.swapaxes(dR, -1, -2) @ RiT @ Rj
    r_phi = np.array([log_so3(x) for x in E.reshape(-1, 3, 3)]).reshape(E.shape[:-1])   # log_so3 takes one matrix
    r_v = _mv(RiT, vj - vi - gW * T) - dv
    r_p = _mv(RiT, pj - pi - vi * T - 0.5 * gW * T ** 2) - dp
    return np.concatenate([r_phi, r_v, r_p], -1)
