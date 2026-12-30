"""Camera-IMU calibration (chapter 21): the time offset t_d and the camera-to-body rotation R_BC estimated from gyro
and camera rotations, their information matrix (what the motion makes observable), the time-offset measurement model
of a pixel and its Jacobian, extrinsic errors injected into chapter 20's visual-inertial window, and a two-view
transfer residual to look at what an estimate leaves behind.

Conventions (chapters 01, 20; Li and Mourikis 2014, pdf p. 3):
- IMU time is the reference. An image stamped t was taken at IMU time t + t_d, so t_d > 0 means the camera stamps
  run early. Injecting an offset t_d therefore subtracts t_d from the true camera stamps.
- T_BC is the camera in the body (IMU) frame, R_WC = R_WB R_BC. The rotation estimate is R_BC = Exp(phi) R_BC0, a
  body-frame (left) perturbation of a starting value.
- A gyro sample is the rate at its own stamp; gyro_delta holds it over the interval centred on that stamp (midpoint
  rule), and simulate_rotation builds its truth the same way, so a noise-free simulation is reproduced exactly at any
  offset. slamfoundry.imu.strapdown, slamfoundry.preint and slamfoundry.vio use the same centred hold (since 2026-12-20).
"""
from collections import deque
from functools import partial

import numpy as np
from ..core.lie_single import _A, exp_so3, log_so3, hat, vee
from ..optim.opt import SolveReport, at_minimum
from . import vio
from ._vio_start import _check_extrinsic


# ---------------------------------------------------------------- gyro rotation between arbitrary times

def _exp_batch(w):
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    K = hat_batch(w)
    small = th < 1e-8
    ths = np.where(small, 1.0, th)
    A = np.where(small, 1.0 - th**2 / 6, np.sin(ths) / ths)
    B = np.where(small, 0.5 - th**2 / 24, (1 - np.cos(ths)) / ths**2)
    return np.eye(3) + A * K + B * (K @ K)


# hat is slamfoundry.core.lie's, bit for bit the same as slamfoundry 1's (tests/test_surface.py).
from ..core.lie import hat as hat_batch          # noqa: E402,F401


def log_batch(R):
    # lie_single.log_so3 of every matrix, bit for bit: core.lie.log_so3 on the stack rounds differently (core/lie_single.py). The norm there is a
    # dot product of BLAS, and matmul uses the same for 1 x 3 times 3 x 1. Its last bit depends on whether a vector starts at a multiple of 16
    # bytes, as a single one always does, so each row is given 32 bytes.
    w = np.zeros((len(R), 4))[:, :3]
    w[:] = vee(R - np.swapaxes(R, 1, 2)) / 2
    s, c = np.sqrt((w[:, None] @ w[:, :, None])[:, 0, 0]), (np.trace(R, axis1=1, axis2=2) - 1) / 2
    out = w / _A(np.arctan2(s, c))[:, None]
    for k in np.flatnonzero(~(c >= 0)):                                    # beyond 90 degrees
        out[k] = log_so3(R[k])
    return out


def gyro_delta(t_imu, gyro, ta, tb, bg):
    """Body rotation from IMU time ta to tb (arrays of intervals), integrating (gyro - bg) with each sample held over
    the interval centred on its own stamp (edges halfway between samples; the first and last samples cover half an
    interval inside the record). A sample is the rate at its stamp, so this is the midpoint rule, O(dt^2); a forward
    hold over [t_k, t_k+1) lags the rotation by half a sample. Vectorised over intervals. eq-td-rot"""
    t_imu = np.asarray(t_imu)
    edges = np.r_[t_imu[0], 0.5 * (t_imu[:-1] + t_imu[1:]), t_imu[-1]]     # sample j covers [edges[j], edges[j+1])
    if np.min(ta) < t_imu[0] or np.max(tb) >= t_imu[-1]:
        raise ValueError("interval outside the IMU record")
    j0 = np.searchsorted(edges, ta, "right") - 1
    j1 = np.searchsorted(edges, tb, "right") - 1
    w = gyro - bg
    D = np.tile(np.eye(3), (len(ta), 1, 1))
    for m in range(int((j1 - j0).max()) + 1):
        j = np.minimum(j0 + m, j1)
        s = np.maximum(edges[j], ta)
        e = np.minimum(edges[j + 1], tb)
        dur = np.where(j0 + m <= j1, np.clip(e - s, 0, None), 0.0)
        D = D @ _exp_batch(w[j] * dur[:, None])
    return D


# ---------------------------------------------------------------- rotation-only calibration (eq-td-rot)

def rot_residuals(x, t_cam, R_WC, imu, R_BC0):
    """r_k = Log(dR_gyro(t_k + td, t_k+1 + td)^T R_BC dR_C,k R_BC^T) for consecutive camera rotations, where
    x = (td, phi (3), bg (3)) and R_BC = Exp(phi) R_BC0. Returns (K - 1, 3). eq-td-rot"""
    td, phi, bg = x[0], x[1:4], x[4:7]
    R_BC = exp_so3(phi) @ R_BC0
    dC = np.einsum("nji,njk->nik", R_WC[:-1], R_WC[1:])
    dB_cam = R_BC @ dC @ R_BC.T
    dB_imu = gyro_delta(imu[0], imu[1], t_cam[:-1] + td, t_cam[1:] + td, bg)
    return log_batch(np.einsum("nji,njk->nik", dB_imu, dB_cam))


def _jac(f, x, h):
    J = []
    for i in range(len(x)):
        e = np.zeros(len(x)); e[i] = h[i]
        J.append((f(x + e) - f(x - e)) / (2 * h[i]))
    return np.stack(J, -1)


def coarse_offset(t_cam, R_WC, imu, grid):
    """Grid search for t_d on the frame-independent angular speed: |Log(dR_C)| per camera interval against the
    gyro's mean speed over the same interval shifted by t_d (needs no R_BC and no bias). Returns the grid value with
    the smallest mean squared difference, and the curve."""
    t_imu, gyro = imu[0], imu[1]
    dt = np.diff(t_cam)
    sc = np.linalg.norm(log_batch(np.einsum("nji,njk->nik", R_WC[:-1], R_WC[1:])), axis=1) / dt
    cs = np.r_[0, np.cumsum(np.linalg.norm(gyro, axis=1)[:-1] * np.diff(t_imu))]
    cost = []
    for d in grid:
        a, b = np.interp(t_cam[:-1] + d, t_imu, cs), np.interp(t_cam[1:] + d, t_imu, cs)
        cost.append(np.mean((sc - (b - a) / dt) ** 2))
    cost = np.array(cost)
    return float(grid[int(np.argmin(cost))]), cost


def calibrate_rotation(t_cam, R_WC, imu, R_BC0, td0=0.0, bg0=None, iters=15, huber=1.5, fix_td=False):
    """Gauss-Newton with a Huber weight on eq-td-rot for (td, phi, bg). t_cam (K,) camera stamps, R_WC (K, 3, 3)
    camera rotations from vision (any world frame), imu = (t, gyro, acc). Intervals whose shifted ends fall outside
    the IMU record are dropped. Returns a dict: td (s), R_BC, bg, cov (7 x 7, at the residual's own scale), info
    (J^T J / sigma^2), jtj (J^T J, for 1 rad of noise), sigma (robust residual level, rad), n (intervals), rms (rad),
    t_cam (the stamps kept) and report (a SolveReport: stop "step" or "max_iter"; status "singular" when the motion leaves an
    unknown open, and then cov is not to be read). A residual that is not finite raises."""
    t_cam, R_WC = np.asarray(t_cam, float), np.asarray(R_WC, float)
    t_imu = imu[0]
    keep = (t_cam - 0.5 > t_imu[0]) & (t_cam + 0.5 < t_imu[-1])
    t_cam, R_WC = t_cam[keep], R_WC[keep]
    x = np.r_[td0, np.zeros(3), np.zeros(3) if bg0 is None else bg0]
    f = lambda x_: rot_residuals(x_, t_cam, R_WC, imu, R_BC0).ravel()
    h = np.r_[1e-4, np.full(3, 1e-6), np.full(3, 1e-6)]
    free = np.arange(1, 7) if fix_td else np.arange(7)
    report = SolveReport()

    def finite(r):
        if not np.isfinite(r).all():
            raise ValueError("calibrate_rotation: the residual is not finite; look at the camera rotations, stamps and gyro")
        return r

    for _ in range(iters):
        r = finite(f(x))
        sig = 1.4826 * np.median(np.abs(r)) + 1e-12
        a = np.abs(r) / sig
        wts = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-12))
        J = _jac(f, x, h)[:, free]
        H = J.T @ (wts[:, None] * J)
        dx = -np.linalg.solve(H + 1e-12 * np.trace(H) * np.eye(len(free)), J.T @ (wts * r))
        x[free] += dx
        report.accepted += 1
        if np.abs(dx).max() < 1e-10:
            report.stop = "step"
            break
    r = finite(f(x))
    sig = max(1.4826 * np.median(np.abs(r)), 1e-12)
    J = _jac(f, x, h)
    info = J.T @ J / sig**2
    cov = np.linalg.pinv(info)
    w = np.minimum(1.0, huber * sig / np.maximum(np.abs(r), 1e-300)) / sig**2      # Huber's weights at the answer
    H, grad = J[:, free].T @ (w[:, None] * J[:, free]), J[:, free].T @ (w * r)
    report.converged = at_minimum(grad, np.diag(H), 0.5 * float(w @ r**2), lambda m: np.linalg.solve(H + m * np.diag(np.diag(H)), -grad))
    report.unknowns = len(free)
    report.normal_at(partial(_observable, J[:, free]))
    return {"td": float(x[0]), "R_BC": exp_so3(x[1:4]) @ R_BC0, "bg": x[4:7].copy(), "cov": cov, "info": info, "jtj": J.T @ J,
            "sigma": float(sig), "n": len(t_cam) - 1, "rms": float(np.sqrt(np.mean(r**2))), "t_cam": t_cam, "report": report}


def _observable(J):
    """J^T J for the singularity test. J is by central differences, so an unknown that nothing sees has a column of rounding
    noise, not of zeros: below 1e-7 of the largest column it is taken as zero."""
    n = np.linalg.norm(J, axis=0)
    J = np.where(n > 1e-7 * n.max(initial=0.0), J, 0.0)
    return J.T @ J


def marginal_info(info, idx):
    """Information left on the parameters idx after the others are eliminated (Schur complement): how well idx is
    determined when the rest are unknown too."""
    idx = np.atleast_1d(idx)
    rest = np.setdiff1d(np.arange(len(info)), idx)
    A, B, C = info[np.ix_(idx, idx)], info[np.ix_(idx, rest)], info[np.ix_(rest, rest)]
    return A - B @ np.linalg.pinv(C) @ B.T


# ---------------------------------------------------------------- the pixel model with a time offset (eq-td-pixel)

def project_td(K, R_WC, p_WC, w_C, v_W, X, td):
    """Pixel of world point X in an image stamped t but taken at t + td, with the camera pose at t propagated to first
    order: R(t + td) = R Exp(w_C td), p(t + td) = p + v_W td (w_C the camera's angular rate in its own frame, v_W its
    velocity in the world). Returns z (2,) and dz/dtd (2,). eq-td-pixel, eq-td-jac"""
    E = exp_so3(np.asarray(w_C) * td)
    Xc = E.T @ R_WC.T @ (X - p_WC - v_W * td)
    dXc = -np.cross(w_C, Xc) - E.T @ R_WC.T @ v_W               # eq-td-jac: -w x Xc - R(t + td)^T v
    x, y, z = Xc
    fx, fy = K[0, 0], K[1, 1]
    Jp = np.array([[fx / z, 0, -fx * x / z**2], [0, fy / z, -fy * y / z**2]])
    return np.array([fx * x / z + K[0, 2], fy * y / z + K[1, 2]]), Jp @ dXc


def feature_velocity(z0, z1, dt):
    """Qin and Shen's feature velocity on the image plane: (z1 - z0) / dt [@qin2018td, pdf p. 3, eq. 2]."""
    return (np.asarray(z1) - np.asarray(z0)) / dt


# ---------------------------------------------------------------- injected errors in chapter 20's window

def perturb(T_BC, axis, angle_deg=0.0, shift_m=0.0):
    """T_BC with a rotation error of angle_deg about the unit body-frame axis (left) and a translation error of
    shift_m along the same axis."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    T = T_BC.copy()
    T[:3, :3] = exp_so3(np.radians(angle_deg) * a) @ T_BC[:3, :3]
    T[:3, 3] = T_BC[:3, 3] + shift_m * a
    return T


def shift_tracks(tracks, td):
    """Inject a time offset: an image taken at IMU time t is stamped t - td."""
    return [(t - td, ids, z) for t, ids, z in tracks]


init_from_vision = vio.init_from_vision              # run_vio's start; it moved beside vio.init_at_rest


def run_vio(tracks, K, b, T_BC, imu, prior_sig):
    """Chapter 20's tightly coupled window with the extrinsic T_BC it is given, started by init_from_vision.
    Returns keyframe times and States. ValueError for a T_BC that is turned round, by the test of vio.StereoInertial, once the body has turned
    enough to tell; a rotation that is its own inverse, and any other error of T_BC, is not found."""
    x0 = init_from_vision(tracks, K, b, T_BC, imu)
    cam, turns = vio.Cam(K, b, T_BC, 1.0), deque(maxlen=20)
    for a, later in zip(tracks, tracks[1:]):
        if _check_extrinsic(turns, a, later, cam, imu, vio.Noise()):
            break
    return vio.run_window(tracks, cam, x0, imu=imu, prior_sig=prior_sig)


# ---------------------------------------------------------------- what an estimate leaves behind

def transfer_residual(tracks, K, b, T_BC, t_est, R_WB, p_WB, min_disp=3.0):
    """For consecutive keyframes k, k+1 of tracks [(t, ids, z)] that the estimate covers: stereo points of k carried
    into k+1 with the estimated camera poses and compared with where k+1 saw them. Returns times (of k+1) and the
    median pixel error per pair: a residual that needs no landmark from the estimator."""
    idx = {round(t, 6): i for i, t in enumerate(t_est)}
    fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    out_t, out_r = [], []
    for (ta, ia, za), (tb, ib, zb) in zip(tracks[:-1], tracks[1:]):
        i, j = idx.get(round(ta, 6)), idx.get(round(tb, 6))
        if i is None or j is None:
            continue
        common, a, c = np.intersect1d(ia, ib, return_indices=True)
        d = za[a, 0] - za[a, 2]
        ok = np.isfinite(d) & (d > min_disp)
        if ok.sum() < 10:
            continue
        Z = fx * b / d[ok]
        Xa = np.stack([(za[a][ok, 0] - cx) / fx * Z, (za[a][ok, 1] - cy) / K[1, 1] * Z, Z], 1)
        Ra, Rb = R_WB[i] @ T_BC[:3, :3], R_WB[j] @ T_BC[:3, :3]
        pa, pb = R_WB[i] @ T_BC[:3, 3] + p_WB[i], R_WB[j] @ T_BC[:3, 3] + p_WB[j]
        Xb = (Xa @ Ra.T + pa - pb) @ Rb
        uv = np.stack([fx * Xb[:, 0] / Xb[:, 2] + cx, K[1, 1] * Xb[:, 1] / Xb[:, 2] + cy], 1)
        out_t.append(tb)
        out_r.append(np.median(np.linalg.norm(uv - zb[c][ok, :2], axis=1)))
    return np.array(out_t), np.array(out_r)


# ---------------------------------------------------------------- simulated rotation data with exact truth

def simulate_rotation(omega, duration, R_BC, td=0.0, imu_hz=200.0, cam_every=20, gyro_sd=0.0, cam_sd=0.0, bg=None,
                      seed=0):
    """Gyro and camera rotations for a body turning at omega(t) (body frame, rad/s), integrated with the centred hold
    of gyro_delta. Camera frames every cam_every IMU samples, stamped t_true - td. gyro_sd is the white noise per
    sample (rad/s), cam_sd the rotation noise per frame (rad). Returns imu = (t, gyro, acc=None), t_cam, R_WC."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / imu_hz
    t = np.arange(int(round(duration * imu_hz)) + 1) * dt
    w = np.array([omega(tt) for tt in t])
    R = [np.eye(3)]
    for k in range(len(t) - 1):
        R.append(R[-1] @ exp_so3(w[k] * dt / 2) @ exp_so3(w[k + 1] * dt / 2))
    R = np.array(R)
    ks = np.arange(cam_every, len(t) - cam_every, cam_every)
    R_WC = R[ks] @ R_BC
    if cam_sd > 0:
        R_WC = np.array([r @ exp_so3(rng.normal(0, cam_sd, 3)) for r in R_WC])
    gyro = w + (0 if bg is None else bg) + (rng.normal(0, gyro_sd, w.shape) if gyro_sd > 0 else 0)
    return (t, gyro, None), t[ks] - td, R_WC
