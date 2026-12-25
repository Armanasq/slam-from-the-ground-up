"""IMU preintegration on the manifold (chapter 19): preintegrated rotation, velocity and position between two keyframes,
their covariance, the first-order bias Jacobians, the bias correction, and the IMU factor's residual.

Follows Forster et al. 2017 [@forster2017preintegration] and the SLAM Handbook, section 11.2 [@carlone2026handbook],
with the course's conventions (chapter 03, slamfoundry.lie): rotations are perturbed on the right, R = R_bar Exp(phi).
- Measurement model as in slamfoundry.imu: w_m = w + b_g + n_g, a_m = R^T (a_W - g_W) + b_a + n_a, g_W = (0, 0, -g).
- Noise and residual order: (phi, v, p), as Forster and the Handbook write them; biases (b_g, b_a). With a bias
  random walk the state is (phi, v, p, b_g, b_a). GTSAM orders its preintegrated vector (theta, p, v) and its
  combined state (theta, p, v, b_a, b_g); convert with GTSAM_PERM9 / GTSAM_PERM15, never by hand. GTSAM's theta is
  a rotation vector, not a right perturbation: d phi = J_r(theta) d theta (chapter 19 measures this).
- Noise densities are continuous, as in sensor.yaml; each sample's covariance is density^2 / dt (eq-white-discrete).
Arrays may carry leading batch dimensions: gyro and acc (..., n + 1, 3), biases (..., 3).
"""
from typing import NamedTuple
import numpy as np
from .imu import GRAVITY
from ..core.lie_single import exp_so3, hat, jr_so3, log_so3
from .. import _native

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
    """Preintegrate the n + 1 samples taken dt apart at t_i ... t_j (both keyframe stamps included), n intervals, with
    the biases (bg, ba) held constant. A sample is the rate and specific force at its own stamp, held over the
    interval centred on it (midpoint rule, O(dt^2); a forward hold over [t_k, t_k+1) lags half a sample): sample k
    covers h- = dt/2 before its stamp and h+ = dt/2 after it, the end samples only the half inside [t_i, t_j]. One step
    per sample: rotate by Exp(w h-) to the stamp, add the specific force rotated there over H = h- + h+, rotate by
    Exp(w h+); the bias Jacobians and the covariance follow the same step (eq-cov-rec with H in place of dt).
    noise = (sigma_g, sigma_a): continuous white-noise densities (rad/s/sqrt(Hz), m/s^2/sqrt(Hz)); each sample's
    covariance is density^2 / dt (eq-white-discrete), held over H, so the 9x9 covariance of (phi, v, p) is exact for
    the samples of this interval. An end sample is shared with the neighbouring interval (half its cell in each); the
    correlation this makes between consecutive factors is ignored, as factors are independent.
    walk = (sigma_bg, sigma_ba): bias random-walk densities; gives the 15x15 covariance of (phi, v, p, b_g, b_a), with
    the bias drifting inside the interval."""
    gyro, acc = np.asarray(gyro, float), np.asarray(acc, float)
    bg, ba = np.asarray(bg, float), np.asarray(ba, float)
    n = gyro.shape[-2] - 1
    if n < 1:
        raise ValueError("preintegrate needs the samples at both ends of the interval (at least 2)")
    native = _native.load("preint")                    # takes one interval with noise; the rest goes on in NumPy
    if native is not None and noise is not None and gyro.shape == acc.shape == (n + 1, 3) and bg.shape == ba.shape == (3,):
        sig = [noise[0], noise[1]] + ([] if walk is None else [walk[0], walk[1]])
        if dt and all(isinstance(x, (int, float)) for x in (dt, *sig)):
            dR, dv, dp, *J, S = native.preintegrate(gyro, acc, dt, bg, ba, sig)
            return Preint(dR, dv, dp, n * dt, bg, ba, *J, S)
    shape = np.broadcast_shapes(gyro.shape[:-2], acc.shape[:-2], bg.shape[:-1], ba.shape[:-1])
    dR = np.broadcast_to(_I3, shape + (3, 3)).copy()
    dv, dp = np.zeros(shape + (3,)), np.zeros(shape + (3,))
    Z = np.zeros(shape + (3, 3))
    dR_dbg, dv_dbg, dv_dba, dp_dbg, dp_dba = Z.copy(), Z.copy(), Z.copy(), Z.copy(), Z.copy()
    m = 9 if walk is None else 15
    S = None if noise is None else np.zeros(shape + (m, m))
    for k in range(n + 1):
        hm, hp = (0.0 if k == 0 else 0.5 * dt), (0.0 if k == n else 0.5 * dt)
        H = hm + hp
        w = gyro[..., k, :] - bg
        a = acc[..., k, :] - ba
        Em, E = exp_so3(w * hm), exp_so3(w * H)
        EmT = np.swapaxes(Em, -1, -2)
        Jc, J = jr_so3(w * hm) * hm, jr_so3(w * H) * H
        Rc = dR @ Em                                   # Delta R at the sample's stamp
        Rca = Rc @ hat(a)
        if S is not None:                              # eq-cov-rec: Sigma <- A Sigma A^T + B Q B^T
            A = np.broadcast_to(np.eye(m), shape + (m, m)).copy()
            A[..., :3, :3] = np.swapaxes(E, -1, -2)
            A[..., 3:6, :3] = -Rca @ EmT * H
            A[..., 6:9, :3] = -0.5 * Rca @ EmT * H ** 2
            A[..., 6:9, 3:6] = _I3 * H
            B = np.zeros(shape + (m, 6 if walk is None else 12))
            B[..., :3, :3] = J
            B[..., 3:6, :3] = -Rca @ Jc * H            # gyro noise before the stamp turns the specific force
            B[..., 6:9, :3] = -0.5 * Rca @ Jc * H ** 2
            B[..., 3:6, 3:6] = Rc * H
            B[..., 6:9, 3:6] = 0.5 * Rc * H ** 2
            Q = np.zeros((12, 12))
            Q[:3, :3], Q[3:6, 3:6] = noise[0] ** 2 / dt * _I3, noise[1] ** 2 / dt * _I3   # eq-white-discrete
            if walk is not None:                       # the drifting bias enters like the white noise
                A[..., :9, 9:] = B[..., :9, :6]
                B[..., 9:, 6:] = np.eye(6)
                Q[6:9, 6:9], Q[9:, 9:] = walk[0] ** 2 * H * _I3, walk[1] ** 2 * H * _I3
            else:
                Q = Q[:6, :6]
            S = A @ S @ np.swapaxes(A, -1, -2) + B @ Q @ np.swapaxes(B, -1, -2)
        # eq-bias-jac, incrementally; position first, because it uses the values before this sample
        dRc_dbg = EmT @ dR_dbg - Jc
        dp_dba = dp_dba + dv_dba * H - 0.5 * Rc * H ** 2
        dp_dbg = dp_dbg + dv_dbg * H - 0.5 * Rca @ dRc_dbg * H ** 2
        dv_dba = dv_dba - Rc * H
        dv_dbg = dv_dbg - Rca @ dRc_dbg * H
        dR_dbg = np.swapaxes(E, -1, -2) @ dR_dbg - J
        # eq-preint: the measurements themselves
        dp = dp + dv * H + 0.5 * _mv(Rc, a) * H ** 2
        dv = dv + _mv(Rc, a) * H
        dR = dR @ E
    return Preint(dR, dv, dp, n * dt, bg, ba, dR_dbg, dv_dbg, dv_dba, dp_dbg, dp_dba, S)


def correct(pim, bg, ba):
    """First-order bias correction (eq-bias-update): the preintegrated (dR, dv, dp) at new biases, without
    integrating again."""
    dbg, dba = np.asarray(bg, float) - pim.bg, np.asarray(ba, float) - pim.ba
    dR = pim.dR @ exp_so3(_mv(pim.dR_dbg, dbg))
    dv = pim.dv + _mv(pim.dv_dbg, dbg) + _mv(pim.dv_dba, dba)
    dp = pim.dp + _mv(pim.dp_dbg, dbg) + _mv(pim.dp_dba, dba)
    return dR, dv, dp


def persistent_cov(pim, s_rate, s_acc):
    """Covariance of (phi, v, p) when, besides the white noise, an unknown rate error (std s_rate per axis, rad/s) and an
    unknown specific-force error (std s_acc, m/s^2) stay constant over the interval. A constant error enters like a
    bias, so the bias Jacobians carry it. Successive factors given this covariance are still treated as independent;
    if the graph has bias states, put the error in their prior and walk instead, or it is counted twice."""
    J = np.concatenate([np.concatenate([pim.dR_dbg, np.zeros_like(pim.dR_dbg)], -1),
                        np.concatenate([pim.dv_dbg, pim.dv_dba], -1),
                        np.concatenate([pim.dp_dbg, pim.dp_dba], -1)], -2)
    return pim.cov + (J * np.repeat([s_rate ** 2, s_acc ** 2], 3)) @ np.swapaxes(J, -1, -2)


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
