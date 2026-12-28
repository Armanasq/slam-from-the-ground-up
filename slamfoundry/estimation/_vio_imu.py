"""The IMU of slamfoundry.vio between two stamps: the check of the input, preintegration, and the residual of the IMU factor with its
Jacobians. A part of slamfoundry.vio."""
import functools
import warnings
import math
from typing import NamedTuple
import numpy as np
from ..core.lie_single import hat
from ..sensors import preint as pre
from ._vio_sim import GW

# ---------------------------------------------------------------- IMU between keyframes

_ON = 1e-6                    # s: a stamp this close to a sample is that sample's (EuRoC's float stamps)


def _check_cover(t_imu, t0, t1):
    if t1 <= t0:
        raise ValueError(f"interval ends at {t1:.6f} s, before or at its start {t0:.6f} s")
    if min(t1, t_imu[-1]) - max(t0, t_imu[0]) < 0.5 * (t1 - t0):
        raise ValueError(f"the IMU log covers less than half of the interval {t0:.6f} to {t1:.6f} s")


def check_input(frames, cam=None, imu=None):
    """Look at the input of an estimator before it runs. IMU stamps spaced wider than the images raise, because the two
    clocks are not in the same unit, and so do stamps more than 1 s apart, which are not in seconds, and a NaN. What a robot seldom does but a wrong unit always does gives a warning: an accelerometer
    whose median is far from gravity, a gyro beyond the 35 rad/s that such sensors reach, a baseline over 2 m or under
    5 mm, or negative, as an inverted transform between the cameras makes it. An inverted extrinsic, or a clock that is late, cannot be seen here."""
    say = functools.partial(warnings.warn, category=RuntimeWarning, stacklevel=3)
    if imu is not None and len(frames) > 1 and len(imu[0]) > 1:
        t_imu, gyro, acc = imu
        gap, frame = np.median(np.diff(t_imu)), np.median(np.diff([f[0] for f in frames]))
        if not 0 < gap <= frame:
            raise ValueError(f"IMU samples {gap:g} apart and images {frame:g} apart: are the stamps in the same unit?")
        if gap > 1:
            raise ValueError(f"IMU samples {gap:g} apart: the stamps must be in seconds")
        if not (np.isfinite(gyro).all() and np.isfinite(acc).all()):
            raise ValueError("the IMU log holds a NaN or an infinite value")
        g, w = np.median(np.linalg.norm(acc, axis=1)), np.linalg.norm(gyro, axis=1).max()
        if not 5 < g < 15:
            say(f"the accelerometer's median is {g:.3g}; at rest it reads 9.8 m/s^2")
        if w > 35:
            say(f"the gyro reaches {w:.3g}; it should be in rad/s")
    if cam is not None and not 0.005 < cam.b < 2:
        say(f"the baseline is {cam.b:g}; it should be in metres, and positive: the second camera sits to the right")


def imu_steps(t_imu, gyro, acc, t0, t1):
    """The IMU between two stamps as steps (w0, a0, w1, a1, dt) that add up to exactly t1 - t0: the samples in between, and
    at a stamp that falls between two samples their linear interpolation (outside the log, its nearest sample). On the
    samples it is the samples themselves. A camera without hardware sync always needs this. eq-imu-steps"""
    _check_cover(t_imu, t0, t1)
    i0, i1 = np.searchsorted(t_imu, [t0 - _ON, t1 + _ON])
    t, w, a = t_imu[i0:i1], gyro[i0:i1], acc[i0:i1]

    def at(s):
        return [np.array([np.interp(s, t_imu, x[:, c]) for c in range(3)]) for x in (gyro, acc)]
    if i1 == i0 or t[0] > t0 + _ON:
        wa = at(t0); t, w, a = np.r_[t0, t], np.vstack([wa[0], w]), np.vstack([wa[1], a])
    if t[-1] < t1 - _ON:
        wa = at(t1); t, w, a = np.r_[t, t1], np.vstack([w, wa[0]]), np.vstack([a, wa[1]])
    for k in range(len(t) - 1):
        yield w[k], a[k], w[k + 1], a[k + 1], t[k + 1] - t[k]


def imu_between(t_imu, gyro, acc, t0, t1, bg, ba, noise, dt=None):
    """Preintegrate the IMU from t0 to t1 (slamfoundry.preint, eq-preint; each sample held over the interval centred on its
    stamp), with covariance at the noise densities. dt defaults to the median sample spacing. If both stamps are
    samples and none is missing between them, those samples are used as they are. Otherwise the log is interpolated linearly
    at round((t1 - t0) / dt) equal steps from t0 to t1: the integral of the noise keeps its variance to first order, because
    the interpolation weights of each sample add up to one."""
    i0, i1 = np.searchsorted(t_imu, [t0 - _ON, t1 + _ON])
    dt = float(np.median(np.diff(t_imu[:50]))) if dt is None else dt
    n = max(1, int(round((t1 - t0) / dt)))
    if i1 - i0 == n + 1 and abs(t_imu[i0] - t0) <= _ON and abs(t_imu[i1 - 1] - t1) <= _ON:
        w, a = gyro[i0:i1], acc[i0:i1]
    else:
        _check_cover(t_imu, t0, t1)
        s, dt = np.linspace(t0, t1, n + 1), (t1 - t0) / n
        w, a = (np.stack([np.interp(s, t_imu, x[:, c]) for c in range(3)], -1) for x in (gyro, acc))
    return pre.preintegrate(w, a, dt, bg, ba, noise=(noise.g, noise.a))


def _whiten(C):
    return np.linalg.cholesky(np.linalg.inv(C)).T          # W with W^T W = C^-1


def _exp(w):
    """Batched Rodrigues (..., 3) -> (..., 3, 3); the series below 1e-4 rad (slamfoundry.lie.exp_so3 is general and
    slower; tests/test_vio.py checks the two agree)."""
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    K = hat(w)
    small = th < 1e-4
    ts = np.where(small, 1.0, th)
    A = np.where(small, 1 - th**2 / 6, np.sin(ts) / ts)
    B = np.where(small, 0.5 - th**2 / 24, (1 - np.cos(ts)) / ts**2)
    return np.eye(3) + A * K + B * K @ K


def _log(R):
    """Batched rotation vector of (..., 3, 3) rotations with angle below about 3 rad (residuals and increments,
    never near pi); tests/test_vio.py checks it against slamfoundry.lie.log_so3."""
    w = 0.5 * np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.linalg.norm(w, axis=-1)
    c = 0.5 * (np.trace(R, axis1=-2, axis2=-1) - 1)
    th = np.arctan2(s, c)
    f = np.where(s < 1e-8, 1 + th**2 / 6, th / np.where(s < 1e-8, 1.0, s))
    return w * f[..., None]


def imu_residual(Ri, vi, pi, Rj, vj, pj, pim, bg, ba):
    """slamfoundry.preint.residual (eq-residual), batched with _exp and _log: (r_phi, r_v, r_p)."""
    dbg, dba = bg - pim.bg, ba - pim.ba
    dR = pim.dR @ _exp(np.einsum("ij,...j->...i", pim.dR_dbg, dbg))
    dv = pim.dv + np.einsum("ij,...j->...i", pim.dv_dbg, dbg) + np.einsum("ij,...j->...i", pim.dv_dba, dba)
    dp = pim.dp + np.einsum("ij,...j->...i", pim.dp_dbg, dbg) + np.einsum("ij,...j->...i", pim.dp_dba, dba)
    T = pim.dt
    RiT = np.swapaxes(Ri, -1, -2)
    r_phi = _log(np.swapaxes(dR, -1, -2) @ RiT @ Rj)
    r_v = np.einsum("...ij,...j->...i", RiT, vj - vi - GW * T) - dv
    r_p = np.einsum("...ij,...j->...i", RiT, pj - pi - vi * T - 0.5 * GW * T**2) - dp
    return np.concatenate([r_phi, r_v, r_p], -1)


def _imu_jac(xi, xj, pim, h=1e-6):
    """IMU factor residual (9) at (state i, state j) and its central-difference Jacobian wrt the 15 + 9 perturbation
    coordinates (phi, p, v, b_g, b_a of i; phi, p, v of j), all evaluated in one batched call."""
    n = 24
    E = np.concatenate([np.zeros((1, n)), h * np.eye(n), -h * np.eye(n)])
    Ri = xi.R @ _exp(E[:, 0:3]); pi = xi.p + E[:, 3:6]; vi = xi.v + E[:, 6:9]
    bg = xi.bg + E[:, 9:12]; ba = xi.ba + E[:, 12:15]
    Rj = xj.R @ _exp(E[:, 15:18]); pj = xj.p + E[:, 18:21]; vj = xj.v + E[:, 21:24]
    r = imu_residual(Ri, vi, pi, Rj, vj, pj, pim, bg, ba)
    return r[0], (r[1:n + 1] - r[n + 1:]).T / (2 * h)


def _so3_poly(x, y, z, a, b):
    """I + a K + b K^2 with K = hat((x, y, z)), one matrix at a time and in plain floats: Exp, J_r and J_r^-1 are all of
    this form, with the coefficients of _so3_coef."""
    xy, xz, yz, x2, y2, z2 = b * x * y, b * x * z, b * y * z, b * x * x, b * y * y, b * z * z
    x, y, z = a * x, a * y, a * z
    return np.array([[1 - y2 - z2, xy - z, xz + y], [xy + z, 1 - x2 - z2, yz - x], [xz - y, yz + x, 1 - x2 - y2]])


def _so3_coef(th):
    """A, B, C, F at angle th: Exp = I + A K + B K^2, J_r = I - B K + C K^2, J_r^-1 = I + K / 2 + F K^2 (slamfoundry.lie),
    with _exp's series below 1e-4 rad. B comes from the half angle: 1 - cos(th) keeps 8 digits at 1e-4 rad, and F would
    lose the other 8 (tests/test_vio.py, against GTSAM)."""
    if th < 1e-4:
        return 1 - th * th / 6, 0.5 - th * th / 24, 1 / 6, 1 / 12
    A, B = math.sin(th) / th, 2 * (math.sin(0.5 * th) / th) ** 2
    return A, B, (1 - A) / (th * th), (1 - 0.5 * A / B) / (th * th)


def _imu_jac_exact(xi, xj, pim):
    """The residual and the Jacobian of _imu_jac in closed form. With w = dR_dbg (b_g - b_g0), M = R_i^T R_j and
    E = (dR Exp(w))^T M, r_phi = Log(E). A step d of phi_j turns E into E Exp(d), one of phi_i into E Exp(-M^T d), and
    one of b_g into E Exp(-E^T J_r(w) dR_dbg d); each reaches r_phi through J_r^-1(r_phi). R_i Exp(d) turns
    y = R_i^T (...) into y + hat(y) d; the rest is linear. Checked against _imu_jac and GTSAM in tests/test_vio.py.
    _imu_jac stays what the NumPy window uses, because the chapters' published numbers came from it; the compiled one
    (slamfoundry._native.window) computes this."""
    T, RiT = pim.dt, xi.R.T
    dbg = xi.bg - pim.bg
    w = (pim.dR_dbg @ dbg).tolist()
    A, B, C, _ = _so3_coef(math.hypot(*w))
    M = RiT @ xj.R
    E = (pim.dR @ _so3_poly(*w, A, B)).T @ M
    (e00, e01, e02), (e10, e11, e12), (e20, e21, e22) = E.tolist()                  # _log
    x, y, z = 0.5 * (e21 - e12), 0.5 * (e02 - e20), 0.5 * (e10 - e01)
    s = math.hypot(x, y, z)
    th = math.atan2(s, 0.5 * (e00 + e11 + e22 - 1))
    f = 1 + th * th / 6 if s < 1e-8 else th / s
    x, y, z = f * x, f * y, f * z
    Ji = _so3_poly(x, y, z, 0.5, _so3_coef(th)[3])
    gT = GW * T
    yv, yp = RiT @ (xj.v - xi.v - gT), RiT @ (xj.p - xi.p - (xi.v + 0.5 * gT) * T)
    J = np.zeros((9, 24))
    J[:3, :3] = -Ji @ M.T
    J[:3, 9:12] = -Ji @ E.T @ _so3_poly(*w, -B, C) @ pim.dR_dbg
    J[:3, 15:18] = Ji
    J[3:6, :3], J[6:, :3] = hat(yv), hat(yp)
    J[3:6, 6:9] = J[6:, 3:6] = -RiT
    J[6:, 6:9] = -T * RiT
    J[3:6, 21:] = J[6:, 18:21] = RiT
    J[3:6, 9:12], J[3:6, 12:15], J[6:, 9:12], J[6:, 12:15] = -pim.dv_dbg, -pim.dv_dba, -pim.dp_dbg, -pim.dp_dba
    r_vp = np.concatenate([yv - pim.dv, yp - pim.dp]) + J[3:, 9:15] @ np.concatenate([dbg, xi.ba - pim.ba])
    return np.concatenate([(x, y, z), r_vp]), J


class _Pim(NamedTuple):         # a slamfoundry.preint.Preint with its whitening matrix attached
    dR: np.ndarray
    dv: np.ndarray
    dp: np.ndarray
    dt: float
    bg: np.ndarray
    ba: np.ndarray
    dR_dbg: np.ndarray
    dv_dbg: np.ndarray
    dv_dba: np.ndarray
    dp_dbg: np.ndarray
    dp_dba: np.ndarray
    cov: np.ndarray
    W: np.ndarray
