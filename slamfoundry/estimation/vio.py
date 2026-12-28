"""Visual-inertial estimation (chapter 20): a simulator with exact truth, visual-inertial initialisation (gyro bias,
gravity, velocity, scale), a sliding-window optimiser with preintegrated IMU factors, stereo reprojection factors and
Schur marginalisation, an MSCKF with the landmark null-space projection and an optional first-estimates Jacobian (FEJ),
a loosely coupled EKF, a KLT stereo front end, the observability matrix of the linearised filter, and StereoInertial, which
joins rectification, front end, start and window into one object that takes one image pair at a time.

Conventions (chapters 01, 03, 19):
- States are body (IMU) poses in a z-up world, R = R_WB, p = p_WB, v in the world frame; biases (b_g, b_a) as in
  slamfoundry.imu and slamfoundry.preint, g_W = (0, 0, -GRAVITY).
- The camera is a rectified stereo pair: T_BC is the left camera in the body frame, z = (u_L, v_L, u_R) in pixels,
  u_R = NaN when the point has no stereo match.
- Window: per keyframe the perturbation is (phi, p, v, b_g, b_a), 15 numbers, with R <- R Exp(phi) (right, as
  slamfoundry.lie and slamfoundry.preint) and the others additive.
- Filters (MSCKF, loose EKF): the error state is (theta, p, v, b_g, b_a) with R = Exp(theta) R_hat, a world-frame
  (left) attitude error, as Huang et al. 2014 choose it so that the propagation Jacobian is a transition matrix
  [@huang2014towards, pdf p. 4]. A clone holds (theta, p) of the body at an image time.
"""
import collections
import functools
import warnings
import math
from typing import NamedTuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr
from scipy.stats import chi2
from ..sensors.imu import GRAVITY, ImuCheck, strapdown, strapdown_step
from ..core.lie_single import exp_so3, log_so3, hat, jr_so3
from ..core.pose import inv_T
from ..core.types import Health
from .. import _native
from ..sensors import preint as pre

GW = np.array([0.0, 0.0, -GRAVITY])
_chi2_ppf = functools.lru_cache(maxsize=None)(chi2.ppf)       # the gate asks for the same few quantiles all the time
_I3 = np.eye(3)


class Cam(NamedTuple):
    K: np.ndarray           # 3x3 rectified intrinsics
    b: float                # baseline (m)
    T_BC: np.ndarray        # left camera in the body frame
    sigma: float = 1.0      # pixel noise (px)


class Noise(NamedTuple):
    """Continuous densities, by default those of an EuRoC sensor.yaml: white noise of the gyroscope and accelerometer, then the
    random walks of their biases. They were measured on a sensor at rest. In flight the accelerometer is noisier, and with
    these numbers the filter is overconfident: on V2_01, a = 2.0e-2 took its velocity NEES from 186 to 2.2 (3 is right) and
    the ATE from 174 to 46 mm (docs/msckf-diagnosis.md). Ten times is a round number, not a
    recommendation: check the consistency on your own data."""
    g: float = 1.6968e-4
    a: float = 2.0e-3
    bg: float = 1.9393e-5
    ba: float = 3.0e-3


BEHIND = 1e3        # whitened error charged for a point less than 0.1 m in front of the camera; the same in window.cpp


class State(NamedTuple):
    R: np.ndarray
    p: np.ndarray
    v: np.ndarray
    bg: np.ndarray
    ba: np.ndarray


# ---------------------------------------------------------------- simulation with exact truth

def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def trajectory(t, kind="figure8"):
    """Analytic motion: world position, velocity, acceleration, R_WB = Rz(yaw) Ry(pitch) Rx(roll) and the body rate.
    'figure8' flies a 5 x 3 m figure eight at about 1 m/s with yaw turning 0.3 rad/s; 'const' moves at a constant
    0.5 m/s (zero acceleration) with the same rotation. The body rate is the closed form for ZYX Euler angles."""
    t = np.asarray(t, float)
    if kind == "figure8":
        w = 2 * np.pi / 12.0
        p = np.stack([2.5 * np.sin(w * t), 1.5 * np.sin(2 * w * t), 0.3 * np.sin(3 * w * t)], -1)
        v = np.stack([2.5 * w * np.cos(w * t), 3.0 * w * np.cos(2 * w * t), 0.9 * w * np.cos(3 * w * t)], -1)
        a = np.stack([-2.5 * w**2 * np.sin(w * t), -6.0 * w**2 * np.sin(2 * w * t), -2.7 * w**2 * np.sin(3 * w * t)], -1)
    elif kind == "const":
        p = np.stack([-2.0 + 0.4 * t, -1.0 + 0.3 * t, 0.0 * t], -1)
        v = np.broadcast_to([0.4, 0.3, 0.0], p.shape).copy()
        a = np.zeros_like(p)
    else:
        raise ValueError(kind)
    yaw, dyaw = 0.3 * t, 0.3 + 0 * t
    pit, dpit = 0.1 * np.sin(0.7 * t), 0.07 * np.cos(0.7 * t)
    rol, drol = 0.1 * np.sin(0.5 * t + 1.0), 0.05 * np.cos(0.5 * t + 1.0)
    R = np.array([_rz(y) @ _ry(q) @ _rx(r) for y, q, r in zip(np.atleast_1d(yaw), np.atleast_1d(pit), np.atleast_1d(rol))])
    wb = np.stack([drol - dyaw * np.sin(pit),
                   dpit * np.cos(rol) + dyaw * np.sin(rol) * np.cos(pit),
                   -dpit * np.sin(rol) + dyaw * np.cos(rol) * np.cos(pit)], -1)
    return p, v, a, R, wb


class Sim(NamedTuple):
    t: np.ndarray           # IMU times (n,)
    gyro: np.ndarray        # measured (n, 3)
    acc: np.ndarray
    R: np.ndarray           # truth at the sample stamps, (n, 3, 3): index k is the state at t[k]
    v: np.ndarray
    p: np.ndarray
    bg: np.ndarray          # true biases per sample (n, 3)
    ba: np.ndarray
    acc_w: np.ndarray       # true world acceleration R a + g per sample (n, 3), for the observability matrix
    L: np.ndarray           # landmarks (M, 3)
    frames: list            # per camera frame: (IMU index k, landmark ids, z (m, 3))
    cam: Cam
    dt: float


def default_cam(sigma=1.0):
    """EuRoC-like rectified stereo: 752 x 480, f = 460 px, 0.11 m baseline, camera looking along body x."""
    K = np.array([[460.0, 0, 376.0], [0, 460.0, 240.0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])     # columns: camera x, y, z in the body
    T[:3, 3] = [0.05, 0.0, 0.0]
    return Cam(K, 0.11, T, sigma)


def project(cam, R, p, X):
    """Stereo projection of world points X (m, 3) seen from body pose (R, p). Returns z (m, 3), the camera-frame
    points (m, 3) and their Jacobians: dz/dXc (m, 3, 3)."""
    RCB, tCB = cam.T_BC[:3, :3].T, -cam.T_BC[:3, :3].T @ cam.T_BC[:3, 3]
    Xc = (X - p) @ R @ RCB.T + tCB
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
    x, y, zc = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    z = np.stack([fx * x / zc + cx, fy * y / zc + cy, fx * (x - cam.b) / zc + cx], -1)
    J = np.zeros((len(X), 3, 3))
    J[:, 0, 0], J[:, 0, 2] = fx / zc, -fx * x / zc**2
    J[:, 1, 1], J[:, 1, 2] = fy / zc, -fy * y / zc**2
    J[:, 2, 0], J[:, 2, 2] = fx / zc, -fx * (x - cam.b) / zc**2
    return z, Xc, J


def simulate(duration=30.0, kind="figure8", imu_hz=200.0, cam_every=20, n_landmarks=800, noise=Noise(),
             sigma_px=1.0, bias=((0.01, -0.02, 0.015), (0.05, -0.04, 0.08)), walk=True, seed=0, max_depth=12.0):
    """IMU and stereo camera with exact truth. The true IMU samples come from trajectory(); the true states are those
    samples integrated with slamfoundry.imu.strapdown (each sample held over the interval centred on its stamp, the
    scheme slamfoundry.preint and Filter use), so a noise-free run makes every IMU factor exactly zero at the truth. Landmarks lie on the walls, floor and ceiling of a 12 x 10 x 5 m room.
    Measured samples add the biases (a random walk at the noise densities when walk) and white noise; pixels add
    Gaussian noise sigma_px. noise=None and sigma_px=0 give noise-free data."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / imu_hz
    n = int(round(duration * imu_hz))
    t = np.arange(n) * dt
    _, v0, a, R_an, wb = trajectory(t, kind)
    p0 = trajectory(np.array([0.0]), kind)[0][0]
    f_true = np.einsum("nji,nj->ni", R_an, a - GW)            # specific force R^T (a - g)
    Rs, vs, ps = strapdown(R_an[0], v0[0], p0, wb, f_true, dt)
    aw = np.einsum("nij,nj->ni", Rs, f_true) + GW
    bg = np.tile(np.asarray(bias[0], float), (n, 1))
    ba = np.tile(np.asarray(bias[1], float), (n, 1))
    if noise is not None and walk:
        bg += np.cumsum(rng.normal(0, noise.bg * np.sqrt(dt), (n, 3)), 0)
        ba += np.cumsum(rng.normal(0, noise.ba * np.sqrt(dt), (n, 3)), 0)
    gyro, acc = wb + bg, f_true + ba
    if noise is not None:
        gyro = gyro + rng.normal(0, noise.g / np.sqrt(dt), (n, 3))
        acc = acc + rng.normal(0, noise.a / np.sqrt(dt), (n, 3))
    # landmarks on the six faces of the room
    face = rng.integers(0, 6, n_landmarks)
    L = rng.uniform([-6, -5, -2], [6, 5, 3], (n_landmarks, 3))
    L[face == 0, 0], L[face == 1, 0], L[face == 2, 1] = -6, 6, -5
    L[face == 3, 1], L[face == 4, 2], L[face == 5, 2] = 5, -2, 3
    cam = default_cam(sigma_px if sigma_px > 0 else 1.0)     # the whitening sigma; 1 px for noise-free data
    frames = []
    for k in range(0, n, cam_every):
        z, Xc, _ = project(cam, Rs[k], ps[k], L)
        ok = (Xc[:, 2] > 0.3) & (Xc[:, 2] < max_depth) & (z[:, 0] > 0) & (z[:, 0] < 752) & (z[:, 1] > 0) \
            & (z[:, 1] < 480) & (z[:, 2] > 0)
        ids = np.nonzero(ok)[0]
        zz = z[ids] + (rng.normal(0, sigma_px, (len(ids), 3)) if sigma_px > 0 else 0)
        frames.append((k, ids, zz))
    return Sim(t, gyro, acc, Rs, vs, ps, bg, ba, aw, L, frames, cam, dt)


def sim_state(sim, k):
    return State(sim.R[k], sim.p[k], sim.v[k], sim.bg[min(k, len(sim.bg) - 1)], sim.ba[min(k, len(sim.ba) - 1)])


# ---------------------------------------------------------------- initialisation (eq-gyro-bias, eq-align)

def gyro_bias(R_B, pims):
    """Gyroscope bias from body rotations measured by vision (N, 3, 3) and the preintegrated rotations between them:
    minimise sum ||Log(dR_ij(b)^T R_i^T R_j)||^2 to first order, dR_ij(b) = dR_ij Exp(dR_dbg (b - b_bar))
    [@qin2018vinsmono, pdf p. 6]. Returns the bias (3,). Iterate (re-preintegrate) when the bias moved far."""
    A, y = [], []
    for i, m in enumerate(pims):
        A.append(m.dR_dbg)
        y.append(log_so3(m.dR.T @ R_B[i].T @ R_B[i + 1]))
    db = np.linalg.lstsq(np.concatenate(A), np.concatenate(y), rcond=None)[0]
    return pims[0].bg + db


def align(R_B, pc, pims, t_BC, g=None, s=None, refine=True, iters=4):
    """Velocity, gravity and scale from an up-to-scale visual trajectory: body rotations R_B (N, 3, 3) and camera
    positions pc (N, 3), with the IMU preintegrated between consecutive keyframes (biases already estimated). With
    the body position p_i = s pc_i - R_i t_BC, the definitions of eq-preint-def are linear in the unknowns
    (v_0..v_{N-1}, g, s) (eq-align) [@qin2018vinsmono, pdf p. 7, eqs. 16 to 18]. g or s may be given (known).
    refine: with g unknown, re-solve with |g| = GRAVITY and a 2-parameter correction of its direction
    [@qin2018vinsmono, pdf p. 7]. Returns dict(s, g, v, sv): sv are the singular values of the column-scaled
    linear system, whose smallest one says how well the problem is determined."""
    N = len(R_B)
    pc = np.asarray(pc, float)

    def solve(gdir=None):
        nv, ng = 3 * N, (0 if g is not None else (2 if gdir is not None else 3))
        cols = nv + ng + (0 if s is not None else 1)
        A, y = [], []
        for i, m in enumerate(pims):
            j, T, RiT = i + 1, m.dt, R_B[i].T
            Ap, Av = np.zeros((3, cols)), np.zeros((3, cols))
            yp = m.dp + RiT @ (R_B[j] - R_B[i]) @ t_BC
            yv = m.dv.copy()
            Ap[:, 3 * i:3 * i + 3] = -RiT * T
            Av[:, 3 * i:3 * i + 3], Av[:, 3 * j:3 * j + 3] = -RiT, RiT
            if g is not None:
                yp, yv = yp + 0.5 * RiT @ g * T**2, yv + RiT @ g * T
            elif gdir is None:
                Ap[:, nv:nv + 3], Av[:, nv:nv + 3] = -0.5 * RiT * T**2, -RiT * T
            else:
                g0, B = gdir
                yp, yv = yp + 0.5 * RiT @ g0 * T**2, yv + RiT @ g0 * T
                Ap[:, nv:nv + 2], Av[:, nv:nv + 2] = -0.5 * RiT @ B * T**2, -RiT @ B * T
            if s is None:
                Ap[:, -1] = RiT @ (pc[j] - pc[i])
            else:
                yp = yp - s * RiT @ (pc[j] - pc[i])
            A += [Ap, Av]; y += [yp, yv]
        A, y = np.concatenate(A), np.concatenate(y)
        sc = np.linalg.norm(A, axis=0)
        sc[sc == 0] = 1
        x = np.linalg.lstsq(A / sc, y, rcond=None)[0] / sc
        return x, np.linalg.svd(A / sc, compute_uv=False)

    x, sv = solve()
    nv = 3 * N
    gv = g if g is not None else x[nv:nv + 3]
    if g is None and refine:
        for _ in range(iters):                       # |g| known: g = |g| g_hat + B w
            gh = gv / np.linalg.norm(gv)
            a = np.array([1.0, 0, 0]) if abs(gh[0]) < 0.9 else np.array([0, 1.0, 0])
            b1 = np.cross(gh, a); b1 /= np.linalg.norm(b1)
            B = np.stack([b1, np.cross(gh, b1)], 1)
            x, sv = solve((GRAVITY * gh, B))
            gv = GRAVITY * gh + B @ x[nv:nv + 2]
            gv = GRAVITY * gv / np.linalg.norm(gv)
    sc = s if s is not None else x[-1]
    return {"s": float(sc), "g": np.asarray(gv, float), "v": x[:nv].reshape(N, 3), "sv": sv}


def gravity_rotation(g):
    """Smallest rotation R with R g = (0, 0, -|g|): rotates a frame in which gravity is g into a z-up world."""
    a = np.asarray(g, float) / np.linalg.norm(g)
    b = np.array([0.0, 0.0, -1.0])
    c = np.cross(a, b)
    s, co = np.linalg.norm(c), a @ b
    if s < 1e-12:
        return np.eye(3) if co > 0 else np.diag([1.0, -1.0, -1.0])
    return exp_so3(c / s * np.arctan2(s, co))


def init_from_vision(tracks, K, b, T_BC, imu, n_init=21):
    """Chapter 20's initialisation (its validate.py, init_from_vision) on the first n_init keyframes: stereo-only
    window, gyro bias (eq-gyro-bias), then alignment with s = 1 (eq-align). Uses the T_BC it is given."""
    cam = Cam(K, b, T_BC, 1.0)
    TCB = inv_T(T_BC)
    x0v = State(TCB[:3, :3], TCB[:3, 3], np.zeros(3), np.zeros(3), np.zeros(3))
    tv, xv = run_window(tracks[:n_init], cam, x0v, imu=None)
    R_B = np.array([x.R for x in xv])
    pc = np.array([x.R @ T_BC[:3, 3] + x.p for x in xv])
    bg = np.zeros(3)
    for _ in range(2):
        pims = [imu_between(*imu, tv[i], tv[i + 1], bg, np.zeros(3), Noise()) for i in range(len(tv) - 1)]
        bg = gyro_bias(R_B, pims)
    pims = [imu_between(*imu, tv[i], tv[i + 1], bg, np.zeros(3), Noise()) for i in range(len(tv) - 1)]
    al = align(R_B, pc, pims, T_BC[:3, 3], s=1.0)
    Rw = gravity_rotation(al["g"])
    return State(Rw @ xv[0].R, Rw @ xv[0].p, Rw @ al["v"][0], bg, np.zeros(3))


def init_at_rest(tracks, K, imu):
    """The state of a body that did not move during tracks, keyframes [(t, ids, z)] of klt_tracks over a second or so, or None if it did, or if that
    cannot be told. imu = (t, gyro, acc) must cover them. The mean of the gyro is then its bias, and the mean of the accelerometer points up.
    Of the accelerometer's bias only the part along gravity shows, as a length other than GRAVITY; the rest of it tilts the state, by 0.6 deg for
    0.1 m/s^2. Position and yaw are free and set to zero (the smallest turn that brings gravity down).

    The images decide whether the body moved: at least 15 tracks, half of them turned by less than 0.0025 rad per second of stretch since its
    first keyframe, half of the 0.005 rad/s to which the gyro's bias is wanted, and no more turn than that of the image about its
    centre, which moves the points near it too little to show. The IMU cannot decide alone: on EuRoC the accelerometer spreads
    by 1.5 m/s^2 before take-off, motors on, and by 0.4 in smooth flight at 0.4 m/s. It has to agree, though, because a view can stand still while
    the body moves: between the two halves of the stretch the gyro's mean may change by 0.01 rad/s and the accelerometer's by 0.34 m/s^2, twice 1 deg of
    gravity. A steady speed with a view that moves along is taken for rest.
    That images and IMU are both asked is also how OpenVINS starts (ov_init, StaticInitializer and InertialInitializer; GPL, read, not copied); its
    limits are 10 px and a spread of 1.5 m/s^2."""
    (t0, ids0, z0), t1 = tracks[0], tracks[-1][0]
    f = np.array([K[0, 0], K[1, 1]])
    for _, ids, z in tracks[1:]:
        _, a, b = np.intersect1d(ids0, ids, return_indices=True)
        if len(a) < 15:
            return None
        q = z0[a, :2] / f
        d, q = z[b, :2] / f - q, q - q.mean(0)
        roll = (q[:, 0] @ d[:, 1] - q[:, 1] @ d[:, 0]) / (q**2).sum()                # least squares, with a free shift
        if max(np.median(np.linalg.norm(d, axis=1)), abs(roll)) > 0.0025 * (t1 - t0):
            return None
    t, gyro, acc = imu
    half = [(t >= a - _ON) & (t <= b + _ON) for a, b in ((t0, 0.5 * (t0 + t1)), (0.5 * (t0 + t1), t1))]
    if min(h.sum() for h in half) < 2:
        return None
    for x, most in (gyro, 0.01), (acc, 0.34):
        if np.linalg.norm(x[half[0]].mean(0) - x[half[1]].mean(0)) > most:
            return None
    bg, up = (x[half[0] | half[1]].mean(0) for x in (gyro, acc))
    g = np.linalg.norm(up)
    return State(gravity_rotation(-up), np.zeros(3), np.zeros(3), bg, (g - GRAVITY) * up / g)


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


# ---------------------------------------------------------------- sliding window (eq-window-cost)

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


def _inv3(H):
    """Inverse of the landmarks' 3x3 blocks with a small ridge relative to each block's trace: a lone mono point is
    rank 2, and one close to the camera has entries near 1e8, where an absolute ridge is lost (ledger.md, M1)."""
    return np.linalg.inv(H + (1e-9 + 1e-9 * np.trace(H, axis1=1, axis2=2))[:, None, None] * np.eye(3))


def _pinv3(H):
    """The same without the ridge: a lone mono point (rank 2) takes the pseudo-inverse."""
    return np.linalg.pinv(H, 1e-12, hermitian=True)


def _ginv(H):
    """A generalised inverse of a keyframe's block (rows of three per unit). A keyframe that shares a single landmark with the others is tied in three of
    its six directions only; the rest is rounding, and dividing by it put -0.9 of information into the prior: a stereo-only run left MH_03 by 5.5 m.
    With every unit scaled to 1 that rounding is 1e-11 at most, and what was measured 9e-9 at least (tools/window_flights.py)."""
    s = np.repeat(np.diag(H).reshape(-1, 3).max(1), 3)
    s = 1 / np.sqrt(np.where(s > 0, s, 1.0))
    return np.linalg.pinv(H * np.outer(s, s), 1e-10, hermitian=True) * np.outer(s, s)


def _minus(X, X0):
    """States X minus the states X0 at the start of the same list, 15 numbers each."""
    return np.concatenate([np.r_[_log(b.R.T @ a.R), a.p - b.p, a.v - b.v, a.bg - b.bg, a.ba - b.ba] for a, b in zip(X, X0)])


class Window:
    """Fixed-lag smoother over the last n_win keyframes (eq-window-cost): preintegrated IMU factors and bias random
    walks between consecutive keyframes, stereo reprojection factors with a Huber kernel to world landmarks, and a
    Gaussian prior left by marginalisation. Landmarks are eliminated with the Schur complement in every solve; when
    the window is full, the oldest keyframe and the landmarks it sees are marginalised into the prior (eq-schur-marg).
    imu=False gives a stereo-only window (visual odometry) on the same code.

    fej: a keyframe that the prior touches keeps the point where its Jacobians are taken, the state it had when it entered
    the prior (first estimates), and landmarks are eliminated without a ridge. Without it every
    marginalisation is linearised elsewhere, and the prior gains information along global position and yaw that no
    measurement gives: 211 to 529 times that of a wide start in 20 s of simulated flight, against 1.0003 at most
    with it (tests/test_first_estimates.py). optimize must use the first estimates too: when it settled where the
    gradient of the present Jacobians is zero, the prior, which has that of the first ones, pushed the window away at every
    marginalisation, and stereo only went from 158 to 218 mm on V2_01 and from 206 to 395 mm on V2_02.
    None, the default, is on with an IMU and off without one, where six runs on each of five flights do not show which is
    better (tools/window_flights.py). fej=False is the window as it was before 28 December 2026."""

    def __init__(self, cam, noise=Noise(), n_win=10, imu=True, huber=1.5, iters=4, min_disp=3.0, fej=None):
        self.cam, self.noise, self.n_win, self.imu, self.k, self.iters = cam, noise, n_win, imu, huber, iters
        self.fej = bool(imu) if fej is None else fej
        self.min_disp = min_disp                                  # px; 3 px is 17 m at EuRoC's f b
        self.n_singular = 0
        self.X, self.t, self.pims, self.obs = [], [], [], []      # obs[k]: (landmark keys, z)
        self.L, self.key, self.next_key = {}, {}, 0               # landmark key -> X; track id -> current key
        self.prior = None                                         # (H, g, xlin list) over all window keyframes
        self.out = []                                             # (t, State) as each keyframe leaves the window

    # -- bookkeeping
    def add(self, t, ids, z, pim=None, x_guess=None):
        """Add a keyframe at time t with tracks ids (m,) observed at z (m, 3); pim is the preintegration from the
        previous keyframe (None for the first or with imu=False). x_guess: initial state (default: IMU prediction,
        or the previous pose)."""
        if x_guess is None:
            xp = self.X[-1]
            if self.imu and pim is not None:
                R, v, p = pre.predict(xp.R, xp.v, xp.p, pim, xp.bg, xp.ba)
                x_guess = State(R, p, v, xp.bg, xp.ba)
            else:
                x_guess = self._pnp(ids, z) or xp
        keys = np.empty(len(ids), int)
        for n_, tr in enumerate(ids):
            if tr not in self.key:
                self.key[tr] = self.next_key
                self.next_key += 1
            keys[n_] = self.key[tr]
        for kk, zz in zip(keys, z):                                 # stereo initialisation of new landmarks
            if kk in self.L or not np.isfinite(zz[2]) or zz[0] - zz[2] < self.min_disp:
                continue
            self.L[kk] = self._backproject(x_guess, zz)
        self.X.append(x_guess); self.t.append(t); self.pims.append(pim); self.obs.append((keys, np.asarray(z, float)))
        if len(self.X) > 1:
            self.optimize()
        if len(self.X) > self.n_win:
            self.marginalize()

    def _pnp(self, ids, z):
        """Body pose from the landmarks already in the window seen by this keyframe: P3P in RANSAC (slamfoundry.vo)."""
        from ..frontend.vo import pnp_ransac
        m = [(self.L[self.key[tr]], zz[:2]) for tr, zz in zip(ids, z) if tr in self.key and self.key[tr] in self.L]
        if len(m) < 10:
            return None
        T_cw, inl = pnp_ransac(np.array([a for a, _ in m]), np.array([u for _, u in m]), self.cam.K)
        if T_cw is None or inl.sum() < 10:
            return None
        T = inv_T(T_cw) @ inv_T(self.cam.T_BC)
        xp = self.X[-1]
        return State(T[:3, :3], T[:3, 3], xp.v, xp.bg, xp.ba)

    def _backproject(self, x, z):
        K, b = self.cam.K, self.cam.b
        d = z[0] - z[2]
        Z = K[0, 0] * b / d
        Xc = np.array([(z[0] - K[0, 2]) / K[0, 0] * Z, (z[1] - K[1, 2]) / K[1, 1] * Z, Z])
        Xb = self.cam.T_BC[:3, :3] @ Xc + self.cam.T_BC[:3, 3]
        return x.R @ Xb + x.p

    def set_prior(self, sig):
        """Prior on the first keyframe: sig = 15 standard deviations (phi, p, v, b_g, b_a). Fixes the gauge."""
        self.prior = (np.diag(1.0 / np.asarray(sig, float) ** 2), np.zeros(15), [self.X[0]])

    # -- linear system
    def _first(self):
        """Where the Jacobians of each keyframe are taken with fej: a state of the prior stays at its first estimate."""
        xl = self.prior[2] if self.prior is not None else []
        return [*xl, *self.X[len(xl):]]

    def _visual(self, kfs, keys_all, at=None):
        """Rows of every reprojection factor of keyframes kfs on landmarks keys_all: whitened residuals (m, 3) with
        the mono rows only where u_R is missing, Jacobians wrt (phi, p) of the keyframe (m, 3, 6) and wrt the
        landmark (m, 3, 3), keyframe index and landmark column. at: the states where the Jacobians are taken, if not
        at the estimate."""
        kidx, lidx, rs, Jc, Jl = [], [], [], [], []
        col = {kk: c for c, kk in enumerate(keys_all)}
        RCB = self.cam.T_BC[:3, :3].T
        for ki in kfs:
            keys, z = self.obs[ki]
            m = np.array([kk in col for kk in keys], bool)
            if not m.any():
                continue
            x = self.X[ki]
            Xw = np.array([self.L[kk] for kk in keys[m]])
            zh, Xc, Jz = project(self.cam, x.R, x.p, Xw)
            behind = Xc[:, 2] < 0.1                                   # a point behind the camera pulls on nothing,
            pulls = ~behind
            if at is not None:
                x = at[ki]
                _, Xf, Jz = project(self.cam, x.R, x.p, Xw)
                pulls &= ~(Xf[:, 2] < 0.1)
            y = (Xw - x.p) @ x.R                                     # R^T (X - p)
            dphi = RCB @ hat(y)                                       # d Xc / d phi
            dp = -RCB @ x.R.T
            r = (zh - z[m]) / self.cam.sigma
            mono = ~np.isfinite(z[m, 2])
            r[mono, 2] = 0
            r[behind] = BEHIND, 0, 0                                  # but costs what _cost charges for it
            J1 = np.concatenate([Jz @ dphi, np.broadcast_to(Jz @ dp, (len(y), 3, 3))], 2) / self.cam.sigma
            J2 = Jz @ (RCB @ x.R.T) / self.cam.sigma
            J1[mono, 2] = 0; J2[mono, 2] = 0
            J1[~pulls] = 0; J2[~pulls] = 0
            rs.append(r); Jc.append(J1); Jl.append(J2)
            kidx.append(np.full(m.sum(), ki)); lidx.append([col[kk] for kk in keys[m]])
        if not rs:
            return None
        return np.concatenate(rs), np.concatenate(Jc), np.concatenate(Jl), np.concatenate(kidx), np.concatenate(lidx)

    def _imu_terms(self, i, at=None):
        """Whitened IMU residual and bias-walk residual between keyframes i and i+1 with Jacobians (15 + 6 rows, 30
        columns: state i then state i+1), taken at the states at, if not at the estimate."""
        pim, xi, xj = self.pims[i + 1], self.X[i], self.X[i + 1]
        r9, J24 = _imu_jac(xi, xj, pim) if at is None else (_imu_jac_exact(xi, xj, pim)[0], _imu_jac_exact(at[i], at[i + 1], pim)[1])
        W = self._W(i + 1)
        J = np.zeros((15, 30))
        J[:9, :15], J[:9, 15:24] = W @ J24[:, :15], W @ J24[:, 15:24]
        sb = np.r_[np.full(3, self.noise.bg), np.full(3, self.noise.ba)] * np.sqrt(pim.dt)
        rb = (np.r_[xj.bg - xi.bg, xj.ba - xi.ba]) / sb
        J[9:, 9:15], J[9:, 24:30] = -np.diag(1 / sb), np.diag(1 / sb)
        return np.r_[W @ r9, rb], J

    def _W(self, i):
        """Whitening matrix of the IMU factor ending at keyframe i, computed once per factor."""
        pim = self.pims[i]
        if not hasattr(pim, "W"):
            self.pims[i] = pim = _Pim(*pim, W=_whiten(pim.cov))
        return pim.W

    def _prior_terms(self):
        H, g, xl = self.prior
        d = _minus(self.X, xl)
        return g + H @ d, H, 0.5 * d @ H @ d + g @ d             # gradient, Hessian, cost (to a constant)

    def _system(self, kfs=None, keys=None, imu=None, prior=True, freeze=True, at=None):
        """Normal equations of the current window: (Hcc, gc) over 15 per keyframe, the landmark blocks and the cost.
        kfs, keys restrict the visual factors; imu and prior switch those factors off (for marginalisation).
        at: as in _visual."""
        n = len(self.X)
        imu = self.imu if imu is None else imu
        kfs = range(n) if kfs is None else kfs
        keys = list(self.L) if keys is None else keys
        Hcc, gc = np.zeros((15 * n, 15 * n)), np.zeros(15 * n)
        Hll, gl, Hcl = np.zeros((len(keys), 3, 3)), np.zeros((len(keys), 3)), np.zeros((15 * n, 3 * len(keys)))
        cost = 0.0
        vis = self._visual(kfs, keys, at)
        if vis is not None:
            r, Jc, Jl, ki, li = vis
            e = np.linalg.norm(r, axis=1)
            w = np.where(e <= self.k, 1.0, self.k / np.maximum(e, 1e-12))   # Huber weights (IRLS)
            cost += np.where(e <= self.k, 0.5 * e**2, self.k * e - 0.5 * self.k**2).sum()
            Hc = np.einsum("n,nri,nrj->nij", w, Jc, Jc)
            Hx = np.einsum("n,nri,nrj->nij", w, Jc, Jl)
            for a in range(6):
                np.add.at(gc, 15 * ki + a, w * np.einsum("nr,nr->n", Jc[:, :, a], r))
                for b_ in range(6):
                    np.add.at(Hcc, (15 * ki + a, 15 * ki + b_), Hc[:, a, b_])
                for b_ in range(3):
                    np.add.at(Hcl, (15 * ki + a, 3 * li + b_), Hx[:, a, b_])
            np.add.at(Hll, li, np.einsum("n,nri,nrj->nij", w, Jl, Jl))
            np.add.at(gl, li, np.einsum("n,nri,nr->ni", w, Jl, r))
        if imu:
            for i in range(n - 1):
                if self.pims[i + 1] is None:
                    continue
                r, J = self._imu_terms(i, at)
                s = slice(15 * i, 15 * i + 30)
                Hcc[s, s] += J.T @ J; gc[s] += J.T @ r; cost += 0.5 * r @ r
        if prior and self.prior is not None:
            g, H, c = self._prior_terms()
            m = len(g)
            Hcc[:m, :m] += H; gc[:m] += g; cost += c
        if freeze and not self.imu:                                # ponytail: freeze v and biases without an IMU
            for i in range(n):
                Hcc[15 * i + 6:15 * i + 15, 15 * i + 6:15 * i + 15] += 1e9 * np.eye(9)
        return Hcc, gc, Hll, gl, Hcl, cost, keys

    def _retract(self, dx, keys, dl):
        X = [State(x.R @ _exp(dx[15 * i:15 * i + 3]), x.p + dx[15 * i + 3:15 * i + 6], x.v + dx[15 * i + 6:15 * i + 9],
                   x.bg + dx[15 * i + 9:15 * i + 12], x.ba + dx[15 * i + 12:15 * i + 15]) for i, x in enumerate(self.X)]
        L = {kk: self.L[kk] + dl[c] for c, kk in enumerate(keys)}
        return X, L

    def _cost(self):
        """The cost of eq-window-cost at the current estimate, without Jacobians."""
        c = 0.0
        for (keys, z), x in zip(self.obs, self.X):
            m = np.array([kk in self.L for kk in keys], bool)
            if not m.any():
                continue
            zh, Xc, _ = project(self.cam, x.R, x.p, np.array([self.L[kk] for kk in keys[m]]))
            r = (zh - z[m]) / self.cam.sigma
            r[~np.isfinite(z[m, 2]), 2] = 0
            e = np.linalg.norm(r, axis=1)
            e[Xc[:, 2] < 0.1] = BEHIND                             # a step that puts a point behind is refused
            c += np.where(e <= self.k, 0.5 * e**2, self.k * e - 0.5 * self.k**2).sum()
        if self.imu:
            for i in range(len(self.X) - 1):
                pim, xi, xj = self.pims[i + 1], self.X[i], self.X[i + 1]
                if pim is None:
                    continue
                r = self._W(i + 1) @ imu_residual(xi.R, xi.v, xi.p, xj.R, xj.v, xj.p, pim, xi.bg, xi.ba)
                sb = np.r_[np.full(3, self.noise.bg), np.full(3, self.noise.ba)] * np.sqrt(pim.dt)
                rb = np.r_[xj.bg - xi.bg, xj.ba - xi.ba] / sb
                c += 0.5 * (r @ r + rb @ rb)
        if self.prior is not None:
            c += self._prior_terms()[2]
        return c

    def _reduced(self, lam=0.0):
        """The normal equations of the window with the landmarks eliminated by the Schur complement (eq-ba-schur): S, b,
        the cost, and what _moved needs to find the landmarks' step. lam damps the landmarks' blocks before that."""
        Hcc, gc, Hll, gl, Hcl, cost, keys = self._system(at=self._first() if self.fej else None)
        Hll_i = (_pinv3 if self.fej else _inv3)(Hll * (1 + lam * np.eye(3)))
        HclD = np.einsum("cli,lij->clj", Hcl.reshape(len(gc), -1, 3), Hll_i).reshape(len(gc), -1)
        return Hcc - HclD @ Hcl.T, gc - HclD @ gl.ravel(), cost, (keys, Hll_i, gl, Hcl)

    def _moved(self, dx, el):
        """The states and landmarks after the step dx of the states and the landmarks' own step, solved back from it."""
        keys, Hll_i, gl, Hcl = el
        return self._retract(dx, keys, -np.einsum("lij,lj->li", Hll_i, gl + (Hcl.T @ dx).reshape(-1, 3)))

    def optimize(self):
        """Levenberg-Marquardt on the window with the landmarks eliminated by the Schur complement (eq-ba-schur). The
        damping goes on the landmarks too: with it on the states alone, one landmark whose full step overshoots makes
        every try fail, and the whole window stays where it is (tools/window_fej.py)."""
        kernel = _native.load("window")
        w = self if kernel is None else _Flat(self, kernel)
        lam = 1e-4
        for _ in range(self.iters):
            for _try in range(8):
                S, b, cost, el = w._reduced(lam)
                A = S + lam * np.diag(np.diag(S)) + 1e-9 * np.eye(len(S))
                try:
                    dx = -cho_solve(cho_factor(A), b)
                except np.linalg.LinAlgError:                      # an unconstrained direction: damp more
                    self.n_singular += 1
                    lam *= 10
                    continue
                X0, L0 = w.X, w.L
                w.X, w.L = w._moved(dx, el)
                if w._cost() < cost:
                    lam = max(lam / 10, 1e-8)
                    break
                w.X, w.L = X0, L0
                lam *= 10
            else:
                break
        if w is not self:
            self.X, self.L = w.states()

    def marginalize(self):
        """Marginalise the oldest keyframe and the landmarks it sees (eq-schur-marg): build the normal equations of
        every factor touching them at the current estimate (the old prior, the first IMU and bias factors, all
        observations of those landmarks), eliminate them with the Schur complement, and keep the result as the new
        prior over the remaining keyframes, linearised here (with fej: at their first estimates). Every observation of those landmarks is now inside the
        prior, so they leave the window with all their observations: keeping a continuing track's observations as
        factors would count them twice, once in the prior and once as factors, and make the window over-confident
        (tests/test_vio.py). A track that continues starts a new landmark from the next keyframe that sees it."""
        n = len(self.X)
        keys0 = [kk for kk in self.obs[0][0] if kk in self.L]
        at = self._first() if self.fej else None
        kernel = _native.load("window")
        Hcc = np.zeros((15 * n, 15 * n)); gc = np.zeros(15 * n)
        if kernel is not None:
            Hcc, gc, *_ = kernel.reduce(*_Flat(self, kernel, keys0, 1).args(), x_jac=None if at is None else _pack(at))
        elif keys0:
            Hcc, gc, Hll, gl, Hcl, _, _ = self._system(range(n), keys0, imu=False, prior=False, freeze=False, at=at)
            Hll_i = (_pinv3 if self.fej else _inv3)(Hll)             # the ridge would add information too, 1.2 times in 10 s
            HclD = np.einsum("cli,lij->clj", Hcl.reshape(15 * n, -1, 3), Hll_i).reshape(15 * n, -1)
            Hcc, gc = Hcc - HclD @ Hcl.T, gc - HclD @ gl.ravel()
        if kernel is None and self.imu and self.pims[1] is not None:
            r, J = self._imu_terms(0, at)
            Hcc[:30, :30] += J.T @ J; gc[:30] += J.T @ r
        if self.prior is not None:
            g, H, _ = self._prior_terms()
            m = len(g)
            Hcc[:m, :m] += H; gc[:m] += g
        if not self.imu:                                           # v and biases carry no information here
            for i in range(n):
                Hcc[15 * i + 6:15 * i + 15, 15 * i + 6:15 * i + 15] += 1e-6 * np.eye(9)
        Hmm, Hmr, Hrr = Hcc[:15, :15], Hcc[:15, 15:], Hcc[15:, 15:]
        Hmm_i = _ginv(Hmm) if self.fej else np.linalg.inv(Hmm + 1e-12 * np.eye(15))
        Hp = Hrr - Hmr.T @ Hmm_i @ Hmr
        gp = gc[15:] - Hmr.T @ Hmm_i @ gc[:15]
        self.prior = (0.5 * (Hp + Hp.T), gp, list(self.X[1:]))
        if at is not None:                                         # that gradient is at the estimate: moved to the first estimates
            H, g, X = self.prior
            self.prior = (H, g - H @ _minus(X, at[1:]), at[1:])
        self.out.append((self.t[0], self.X[0]))
        self.X, self.t, self.pims, self.obs = self.X[1:], self.t[1:], self.pims[1:], self.obs[1:]
        self.pims[0] = None
        for kk in keys0:                                           # all their observations are in the prior now
            self.L.pop(kk)
        live = set(np.concatenate([k_ for k_, _ in self.obs])) if self.obs else set()
        for kk in [kk for kk in self.L if kk not in live]:          # landmarks no keyframe sees any more
            self.L.pop(kk)
        self.key = {tr: kk for tr, kk in self.key.items() if kk in self.L}

    def covariance(self, k=-1):
        """Covariance (15, 15) of the error of keyframe k of the window, by default the newest, given everything the window
        has seen: the inverse of the reduced normal equations. Order (phi, p, v, b_g, b_a), with R_true = R Exp(phi) and the
        rest true minus estimate. The Huber weights count as they stand (tools/window_nees.py says what that does). With
        imu=False only phi and p mean anything."""
        Hcc, _, Hll, _, Hcl, _, _ = self._system(at=self._first() if self.fej else None)
        B = Hcl.reshape(len(Hcc), -1, 3)                            # exact: _inv3's ridge would show in the 6th digit
        H = Hcc - np.einsum("cli,dli->cd", np.einsum("cli,lij->clj", B, _pinv3(Hll)), B)
        k = range(len(self.X))[k]
        return cho_solve(cho_factor(H), np.eye(len(H))[:, 15 * k:15 * k + 15])[15 * k:15 * k + 15]

    def flush(self):
        """The keyframes still in the window, appended to the output at the end of a run."""
        self.out += list(zip(self.t, self.X))
        return self.out


def _pack(X):
    """States as rows of 21 numbers (R, p, v, b_g, b_a), the layout of slamfoundry/_native/window.cpp."""
    return np.array([np.concatenate([x.R.ravel(), x.p, x.v, x.bg, x.ba]) for x in X])


class _Flat:
    """A Window as flat arrays for the compiled kernel, built once per optimize: X (n, 21) and L (m, 3) are the estimate
    and move; observations, IMU factors and the prior stay. _reduced, _moved and _cost are Window's, on these arrays.
    keys restricts the landmarks and n_imu the IMU factors to the first few (for marginalisation)."""

    def __init__(self, w, kernel, keys=None, n_imu=None):
        self.w, self.kernel, self.keys = w, kernel, list(w.L) if keys is None else keys
        col = {kk: c for c, kk in enumerate(self.keys)}
        lm = [np.array([col.get(kk, -1) for kk in ks.tolist()], int) for ks, _ in w.obs]
        used = np.concatenate(lm) >= 0
        self.X, self.L = _pack(w.X), np.array([w.L[kk] for kk in self.keys]).reshape(-1, 3)
        at = [i for i in range(len(w.X) - 1)[:n_imu] if w.imu and w.pims[i + 1] is not None]
        pims = [(w._W(i + 1), w.pims[i + 1])[1] for i in at]                             # _W attaches the whitening
        pim = np.array([np.concatenate([np.ravel(a) for a in (*q[:11], q.W)]) for q in pims]).reshape(-1, 148)
        self.fixed = (np.repeat(np.arange(len(lm)), [len(a) for a in lm])[used], np.concatenate(lm)[used],
                      np.concatenate([z.reshape(-1, 3) for _, z in w.obs])[used], np.array(at, int), pim,
                      np.repeat([w.noise.bg, w.noise.ba], 3), w.cam.K, w.cam.T_BC, w.cam.b, w.cam.sigma, w.k)
        self.xl = _pack(w.prior[2]) if w.prior is not None else None

    def args(self):
        return self.X, self.L, *self.fixed

    def _prior_terms(self):
        H, g, _ = self.w.prior
        X, xl = self.X[:len(self.xl)], self.xl
        d = X[:, 6:] - xl[:, 6:]                                                         # columns 3 on: p, v, b_g, b_a
        d[:, :3] = _log(np.swapaxes(xl[:, :9].reshape(-1, 3, 3), 1, 2) @ X[:, :9].reshape(-1, 3, 3))
        d = d.ravel()
        Hd = H @ d
        return g + Hd, H, 0.5 * d @ Hd + g @ d

    def _reduced(self, lam=0.0):
        at = None
        if self.w.fej:                                              # as Window._first
            at = self.X if self.xl is None else np.concatenate([self.xl, self.X[len(self.xl):]])
        S, b, cost, l0, Y = self.kernel.reduce(*self.args(), lam, at)
        if self.xl is not None:
            g, H, c = self._prior_terms()
            m = len(g)
            S[:m, :m] += H; b[:m] += g; cost += c
        if not self.w.imu:                                          # as in Window._system
            i = np.arange(len(b)).reshape(-1, 15)[:, 6:].ravel()
            S[i, i] += 1e9
        return S, b, cost, (l0, Y)

    def _moved(self, dx, el):
        l0, Y = el
        d = dx.reshape(-1, 15)
        X = self.X.copy()
        X[:, :9] = (X[:, :9].reshape(-1, 3, 3) @ _exp(d[:, :3])).reshape(-1, 9)
        X[:, 9:] += d[:, 3:]
        return X, self.L - l0 - Y @ d[:, :6].ravel()

    def _cost(self):
        return self.kernel.cost(*self.args()) + (0.0 if self.xl is None else self._prior_terms()[2])

    def states(self):
        return ([State(x[:9].reshape(3, 3), x[9:12], x[12:15], x[15:18], x[18:]) for x in self.X],
                dict(zip(self.keys, self.L)))


def _keyframe(w, kf, imu, x0, sig, dt=None, noise=None):
    """Put keyframe kf = (t, track ids, z) into window w: the first at the state x0 with the prior sig, a later one with imu = (t, gyro, acc), or
    None, preintegrated since the one before with noise, by default the window's. run_window and StereoInertial both do it here."""
    t, ids, z = kf
    if not w.X:
        w.add(t, ids, z, None, x0)
        w.set_prior(sig)
        return
    xb = w.X[-1]
    w.add(t, ids, z, None if imu is None else imu_between(*imu, w.t[-1], t, xb.bg, xb.ba, noise or w.noise, dt))


def run_window(frames, cam, x0, imu=None, noise=Noise(), n_win=10, prior_sig=None, iters=4, log=None, fej=None):
    """Run the window over frames [(t, track ids, z)]; imu = (t, gyro, acc) or None for stereo-only. x0 is the state
    at the first keyframe, fej as in Window. Returns times (K,) and States per keyframe (the estimate when the keyframe left the
    window, a fixed-lag smoother's output)."""
    check_input(frames, cam, imu)
    w = Window(cam, noise, n_win, imu is not None, iters=iters, fej=fej)
    sig = prior_sig if prior_sig is not None else [1e-3] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3
    for n_, kf in enumerate(frames):
        _keyframe(w, kf, imu, x0, sig)
        if log and n_ % 200 == 0:
            log(f"window: keyframe {n_}, {len(w.L)} landmarks")
    out = w.flush()
    return np.array([o[0] for o in out]), [o[1] for o in out]


# ---------------------------------------------------------------- filters: MSCKF and loosely coupled EKF

def triangulate(cam, Rs, ps, z, X0, iters=8):
    """Gauss-Newton for one landmark seen from body poses (Rs, ps) at z (m, 3) (mono rows where u_R is NaN). A step that
    makes the squared pixel error larger is halved until it does not. Without that, a rough depth from one small disparity
    sent up to 4 of 1000 tracks kilometres away or onto the camera (docs/msckf-diagnosis.md)."""
    k = _native.load("msckf")
    if k is not None and len(z):
        return k.triangulate(cam.K, cam.b, cam.T_BC, Rs, ps, z, X0, iters)
    X = np.asarray(X0, float).copy()
    RCB = cam.T_BC[:3, :3].T
    best, c_best, dX, steps = X, np.inf, np.zeros(3), 0
    for _ in range(5 * iters):                                   # evaluations; the bad tracks seen needed at most 17
        H, g, c = np.zeros((3, 3)), np.zeros(3), 0.0
        for R, p, zz in zip(Rs, ps, z):
            zh, _, Jz = project(cam, R, p, X[None])
            J = Jz[0] @ (RCB @ R.T)
            r = zh[0] - zz
            if not np.isfinite(zz[2]):
                J, r = J[:2], r[:2]
            H += J.T @ J; g += J.T @ r; c += r @ r
        if c > c_best * (1 + 1e-9) + 1e-12:                      # the margins are for rounding at the minimum
            dX = 0.5 * dX
            X = best + dX
            continue
        best, c_best = X, c
        if steps == iters:
            return X
        dX = -np.linalg.solve(H + 1e-9 * _I3, g)
        X = X + dX
        steps += 1
        if np.linalg.norm(dX) < 1e-8:
            return X
    return best


def nullspace_project(Hx, Hf, r):
    """Project a feature's stacked residual onto the left null space of Hf (eq-nullspace): Q2^T r and Q2^T Hx, with
    Q2 the last rows - 3 columns of the full QR factor of Hf [@mourikis2007msckf, pdf p. 4, eq. 23]."""
    Q, _ = qr(Hf)                                    # full: Q is (m, m)
    Q2 = Q[:, Hf.shape[1]:]
    return Q2.T @ Hx, Q2.T @ r


class Filter:
    """Error-state EKF over the IMU state (theta, p, v, b_g, b_a) and n_clones body-pose clones (theta, p). With fej,
    the propagation Jacobian uses the first estimates of position and velocity, and every measurement Jacobian of a
    clone uses the clone's first estimate (eq-fej) [@huang2010observability, pdf p. 2; @huang2014towards, pdf p. 4].
    Without it the filter gains information along global position and yaw that no measurement gives: 1028 to 1632
    times that of a wide start in 20 s of simulated flight, against 1.0000 with it (tests/test_first_estimates.py).
    record=True keeps the propagation Jacobians and measurement blocks for the observability matrix."""

    def __init__(self, x0, P0, noise=Noise(), cam=None, n_clones=10, fej=True, record=False, chi2_p=0.95):
        self.R, self.p, self.v, self.bg, self.ba = (np.array(a, float) for a in x0)
        self.P = np.array(P0, float)
        self.noise, self.cam, self.n_clones, self.fej, self.chi2_p = noise, cam, n_clones, fej, chi2_p
        self.p_fe, self.v_fe = self.p.copy(), self.v.copy()          # first estimates of the current IMU state
        self.clones = []                                             # [R, p, R_fe, p_fe, frame, imu step]
        self.tracks = {}                                             # track id -> list of (frame, z)
        self.step, self.record = 0, record
        self.Phi, self.meas = [], []                                 # records for the observability matrix
        self.gate = []                                               # per image: tracks offered to the gate, tracks passed

    def propagate_interval(self, w0, a0, w1, a1, dt):
        """From the stamp of IMU sample (w0, a0) to the next one's (w1, a1), dt later: each sample held over the
        interval centred on its stamp, as slamfoundry.imu.strapdown and slamfoundry.preint hold it. One step of the filter (and
        of the observability records): the interval's Jacobian is the product of the two halves'."""
        F0 = self.propagate(w0, a0, 0.5 * dt)
        F = self.propagate(w1, a1, 0.5 * dt, to_stamp=True) @ F0
        self.step += 1
        if self.record:
            self.Phi.append(F)

    def propagate(self, w_m, a_m, dt, to_stamp=False):
        """One sample held for dt (eq-filter-prop). Mean: the strapdown step, with the specific force rotated by R at
        the start; to_stamp: the sample's stamp is at the end of dt, so the rotation comes first and the specific
        force is rotated by R there. Covariance: P <- Phi P Phi^T + Q. Returns Phi (15 x 15)."""
        k = _native.load("msckf")
        if k is not None:
            q = self.noise
            qd = [q.g**2 * dt] * 3 + [0.25 * q.a**2 * dt**3] * 3 + [q.a**2 * dt] * 3 + [q.bg**2 * dt] * 3 + [q.ba**2 * dt] * 3
            self.R, self.v, self.p, F, top = k.propagate(self.R, self.v, self.p, self.v_fe, self.p_fe, w_m - self.bg,
                                                         a_m - self.ba, GW, qd, self.P, dt, to_stamp, self.fej)
            self.P[:15] = top
            self.P[15:, :15] = top[:, 15:].T
            self.p_fe, self.v_fe = self.p.copy(), self.v.copy()
            return F
        w, a = w_m - self.bg, a_m - self.ba
        Jw = jr_so3(w * dt) * dt
        Rk = self.R @ exp_so3(w * dt) if to_stamp else self.R
        vk, pk = self.v, self.p
        Ra = Rk @ a
        R1, v1, p1 = strapdown_step(Rk, vk, pk, 0 * w if to_stamp else w, a, dt)
        F = np.eye(15)
        F[0:3, 9:12] = -R1 @ Jw
        if self.fej:                                                   # eq-fej
            F[6:9, 0:3] = -hat(v1 - self.v_fe - GW * dt)
            F[3:6, 0:3] = -hat(p1 - self.p_fe - self.v_fe * dt - 0.5 * GW * dt**2)
        else:
            F[6:9, 0:3] = -hat(Ra * dt)
            F[3:6, 0:3] = -hat(0.5 * Ra * dt**2)
        F[3:6, 6:9] = _I3 * dt
        F[3:6, 12:15] = -0.5 * Rk * dt**2
        F[6:9, 12:15] = -Rk * dt
        if to_stamp:                                                   # the gyro bias turned Rk before it rotated a
            F[3:6, 9:12] = 0.5 * hat(Ra) @ Rk @ Jw * dt**2
            F[6:9, 9:12] = hat(Ra) @ Rk @ Jw * dt
        Q = np.diag(np.r_[np.full(3, self.noise.g**2 * dt), np.full(3, 0.25 * self.noise.a**2 * dt**3),
                          np.full(3, self.noise.a**2 * dt), np.full(3, self.noise.bg**2 * dt),
                          np.full(3, self.noise.ba**2 * dt)])
        P = self.P
        PII = F @ P[:15, :15] @ F.T + Q
        P[:15, :15] = 0.5 * (PII + PII.T)
        P[:15, 15:] = F @ P[:15, 15:]
        P[15:, :15] = P[:15, 15:].T
        self.R, self.v, self.p = R1, v1, p1
        self.p_fe, self.v_fe = p1.copy(), v1.copy()                    # the propagated value is the first estimate
        return F

    def _correct(self, dx):
        self.R = exp_so3(dx[0:3]) @ self.R
        self.p, self.v, self.bg, self.ba = self.p + dx[3:6], self.v + dx[6:9], self.bg + dx[9:12], self.ba + dx[12:15]
        for c, cl in enumerate(self.clones):
            s = 15 + 6 * c
            cl[0] = exp_so3(dx[s:s + 3]) @ cl[0]
            cl[1] = cl[1] + dx[s + 3:s + 6]

    def _update(self, H, r, Rn):
        if len(r) > H.shape[1]:                                        # QR compression [@mourikis2007msckf, p. 5]
            Q1, T = qr(H, mode="economic")
            H, r, Rn = T, Q1.T @ r, Q1.T @ Rn @ Q1
        S = H @ self.P @ H.T + Rn
        K = np.linalg.solve(S, H @ self.P).T
        self._correct(K @ r)
        IKH = np.eye(len(self.P)) - K @ H
        P = IKH @ self.P @ IKH.T + K @ Rn @ K.T
        self.P = 0.5 * (P + P.T)          # rounding makes P asymmetric, and the asymmetry grows (ledger.md, D1)

    def update_pose(self, R_m, p_m, sig_th, sig_p):
        """Loose coupling: a pose from visual odometry as a direct measurement of (theta, p)."""
        r = np.r_[log_so3(R_m @ self.R.T), p_m - self.p]
        H = np.zeros((6, len(self.P)))
        H[:, :6] = np.eye(6)
        self._update(H, r, np.diag(np.r_[np.full(3, sig_th**2), np.full(3, sig_p**2)]))

    def update_position(self, p_m, sig_p, arm=None):
        """A position fix: p_m (3,) in the world frame in metres, with standard deviation sig_p, one number or (3,). arm (3,): where the
        antenna or prism that was measured sits in the body frame, m; None is the body origin. Left out, an arm of l metres is an error of up to l
        that turns with the body. For GNSS convert to the map first (fusion). The fix enters without a gate, so an outlier goes straight into the state."""
        H = np.zeros((3, len(self.P)))
        H[:, 3:6] = _I3
        r = p_m - self.p
        if arm is not None:
            l = self.R @ np.asarray(arm, float)
            H[:, :3], r = -hat(l), r - l                       # exp(theta) R arm = l + theta x l
        self._update(H, r, np.eye(3) * np.asarray(sig_p, float)**2)

    def clone(self, frame):
        n = len(self.P)
        J = np.zeros((6, n))
        J[:, :6] = np.eye(6)
        self.P = np.block([[self.P, self.P @ J.T], [J @ self.P, J @ self.P @ J.T]])
        self.clones.append([self.R.copy(), self.p.copy(), self.R.copy(), self.p_fe.copy(), frame, self.step])

    def _feature_rows(self, obs, keep_meas):
        """Residual and Jacobians of one feature track [(frame, z)] (eq-msckf-meas): triangulate with the current
        clone estimates, linearise each clone at its first estimate when fej, project onto the left null space."""
        cam, RCB = self.cam, self.cam.T_BC[:3, :3].T
        idx = {cl[4]: c for c, cl in enumerate(self.clones)}
        obs = [(f, z) for f, z in obs if f in idx]
        if len(obs) < 2:
            return None
        cs = [idx[f] for f, _ in obs]
        Z = np.array([z for _, z in obs])
        st = [o for o in range(len(obs)) if np.isfinite(Z[o, 2]) and Z[o, 0] - Z[o, 2] > 0.3]
        if not st:
            return None
        c0 = cs[st[0]]
        K, b = cam.K, cam.b
        d = Z[st[0], 0] - Z[st[0], 2]
        Zd = K[0, 0] * b / d
        Xc = np.array([(Z[st[0], 0] - K[0, 2]) / K[0, 0] * Zd, (Z[st[0], 1] - K[1, 2]) / K[1, 1] * Zd, Zd])
        X0 = self.clones[c0][0] @ (cam.T_BC[:3, :3] @ Xc + cam.T_BC[:3, 3]) + self.clones[c0][1]
        X = triangulate(cam, [self.clones[c][0] for c in cs], [self.clones[c][1] for c in cs], Z, X0)
        n = len(self.P)
        k = _native.load("msckf")
        if k is not None:
            cl, i = [self.clones[c] for c in cs], 2 if self.fej else 0      # i: where a clone keeps its linearisation point
            r, Hx, Hf = k.rows(cam.K, cam.b, cam.T_BC, [c[0] for c in cl], [c[1] for c in cl], [c[i] for c in cl],
                               [c[i + 1] for c in cl], Z, X, cam.sigma, [15 + 6 * c for c in cs], n)
            blocks, i = [], 0
            for c, z in zip(cs, Z if keep_meas else ()):
                j, s = i + (3 if np.isfinite(z[2]) else 2), 15 + 6 * c
                blocks.append((self.clones[c][5], Hx[i:j, s:s + 3], Hx[i:j, s + 3:s + 6], Hf[i:j]))
                i = j
            return *nullspace_project(Hx, Hf, r), X, blocks
        rows_r, rows_Hx, rows_Hf, blocks = [], [], [], []
        for c, z in zip(cs, Z):
            R, p, Rfe, pfe = self.clones[c][:4]
            zh = project(cam, R, p, X[None])[0][0]                     # residual at the current estimate
            Rl, pl = (Rfe, pfe) if self.fej else (R, p)
            _, _, Jz = project(cam, Rl, pl, X[None])
            A = RCB @ Rl.T
            Hth, Hp, Hf = Jz[0] @ A @ hat(X - pl), -Jz[0] @ A, Jz[0] @ A
            m = 3 if np.isfinite(z[2]) else 2
            Hx = np.zeros((m, n))
            Hx[:, 15 + 6 * c:18 + 6 * c], Hx[:, 18 + 6 * c:21 + 6 * c] = Hth[:m], Hp[:m]
            rows_r.append((z - zh)[:m]); rows_Hx.append(Hx); rows_Hf.append(Hf[:m])
            if keep_meas:
                blocks.append((self.clones[c][5], Hth[:m], Hp[:m], Hf[:m]))
        r, Hx, Hf = np.concatenate(rows_r) / cam.sigma, np.concatenate(rows_Hx) / cam.sigma, np.concatenate(rows_Hf) / cam.sigma
        Ho, ro = nullspace_project(Hx, Hf, r)
        if keep_meas:
            blocks = [(k, a / cam.sigma, b_ / cam.sigma, f / cam.sigma) for k, a, b_, f in blocks]
        return Ho, ro, X, blocks

    def camera(self, frame, ids, z, keep_meas=False):
        """An image: clone, add observations, update with every track that ended or would lose its oldest clone,
        then drop the oldest clone when there are more than n_clones."""
        self.clone(frame)
        seen = set(int(i) for i in ids)
        for i, zz in zip(ids, z):
            self.tracks.setdefault(int(i), []).append((frame, zz))
        oldest = self.clones[0][4] if len(self.clones) > self.n_clones else None
        done = [tr for tr, ob in self.tracks.items() if tr not in seen or (oldest is not None and ob[0][0] == oldest)]
        Hs, rs, offered = [], [], 0
        for tr in done:
            out = self._feature_rows(self.tracks.pop(tr), keep_meas)
            if out is None:
                continue
            Ho, ro, X, blocks = out
            offered += 1
            S = Ho @ self.P @ Ho.T + np.eye(len(ro))
            if ro @ np.linalg.solve(S, ro) > _chi2_ppf(self.chi2_p, len(ro)):
                continue
            Hs.append(Ho); rs.append(ro)
            if keep_meas:
                self.meas.append((tr, X, blocks))
        self.gate.append((offered, len(Hs)))
        if Hs:
            H, r = np.concatenate(Hs), np.concatenate(rs)
            self._update(H, r, np.eye(len(r)))
        if len(self.clones) > self.n_clones:
            keep = np.r_[np.arange(15), np.arange(21, len(self.P))]
            self.P = self.P[np.ix_(keep, keep)]
            f0 = self.clones.pop(0)[4]
            for tr in self.tracks:
                self.tracks[tr] = [o for o in self.tracks[tr] if o[0] != f0]

    def state(self):
        return State(self.R.copy(), self.p.copy(), self.v.copy(), self.bg.copy(), self.ba.copy())


def run_msckf(frames, cam, x0, P0, imu, noise=Noise(), n_clones=10, fej=True, record_until=None):
    """MSCKF over frames [(t, ids, z)] with imu = (t, gyro, acc). Returns times, States and the 6 x 6 (theta, p)
    covariance at every frame, and the filter (with its records when record_until, in seconds, is given). filter.gate has
    the tracks offered and used at every image. A right filter uses about chi2_p of them (87 % on EuRoC V2_01); below
    half it warns, because the state is then wrong by more than P says and the poses rest on the IMU.
    fej as in Filter."""
    frames = list(frames)
    check_input(frames, cam, imu)
    t_imu, gyro, acc = imu
    f = Filter(x0, P0, noise, cam, n_clones, fej, record=record_until is not None)
    ts, xs, Ps = [], [], []
    for n_, (t, ids, z) in enumerate(frames):
        for s in imu_steps(t_imu, gyro, acc, ts[-1], t) if ts else ():
            f.propagate_interval(*s)
        keep = record_until is not None and t - frames[0][0] <= record_until
        f.camera(n_, ids, z, keep_meas=keep)
        if record_until is not None and not keep:
            f.record = False
        ts.append(t); xs.append(f.state()); Ps.append(f.P[:6, :6].copy())
    offered, used = np.sum(f.gate, 0) if f.gate else (0, 0)
    if not used and len(frames) > 10:
        warnings.warn("no track was ever used, so the poses are the IMU's alone. Do the tracks have stereo matches (u_R)? Are left and right "
                      "swapped?", RuntimeWarning, stacklevel=2)
    elif offered >= 20 and used < 0.5 * offered:
        warnings.warn(f"the gate refused {offered - used} of {offered} tracks: the state is wrong by more than its covariance "
                      "says, often from the start velocity or the extrinsics", RuntimeWarning, stacklevel=2)
    return np.array(ts), xs, np.array(Ps), f


def run_loose(poses, x0, P0, imu, noise=Noise(), sig_th=0.01, sig_p=0.02, cov=False):
    """Loosely coupled EKF: IMU propagation, updated by visual-odometry body poses [(t, R, p)] in the same world. Returns
    times and States; with cov=True also the 6 x 6 (theta, p) covariance at every pose, as run_msckf does. The filter takes
    the errors of the poses as independent. Those of visual odometry are not, so the covariance is then too small."""
    poses = list(poses)
    check_input(poses, imu=imu)
    t_imu, gyro, acc = imu
    f = Filter(x0, P0, noise, fej=False)                         # the poses measure position and yaw
    ts, xs, Ps = [], [], []
    for t, R, p in poses:
        for s in imu_steps(t_imu, gyro, acc, ts[-1], t) if ts else ():
            f.propagate_interval(*s)
        f.update_pose(R, p, sig_th, sig_p)
        ts.append(t); xs.append(f.state()); Ps.append(f.P[:6, :6].copy())
    return (np.array(ts), xs, np.array(Ps)) if cov else (np.array(ts), xs)


# ---------------------------------------------------------------- observability (eq-obs-matrix)

def obs_matrix(Phis, meas):
    """Observability matrix M = [H_k Phi(k, 0)] of the IMU state at step 0 and the features (eq-obs-matrix)
    [@carlone2026handbook, pdf p. 340, eq. 11.50]. Phis: propagation Jacobians per IMU step (15 x 15); meas: per
    feature (id, X, [(imu step k, H_theta, H_p, H_f)]). Columns: 15 IMU-state columns, then 3 per feature."""
    steps = sorted({k for _, _, bl in meas for k, *_ in bl})
    acc, Phi_k, j = {}, np.eye(15), 0
    for k in range(max(steps) + 1):
        if k in steps:
            acc[k] = Phi_k.copy()
        if k < len(Phis):
            Phi_k = Phis[k] @ Phi_k
    rows = []
    nf = len(meas)
    for fi, (_, _, bl) in enumerate(meas):
        for k, Hth, Hp, Hf in bl:
            row = np.zeros((len(Hth), 15 + 3 * nf))
            row[:, :15] = Hth @ acc[k][0:3] + Hp @ acc[k][3:6]
            row[:, 15 + 3 * fi:18 + 3 * fi] = Hf
            rows.append(row)
    return np.concatenate(rows)


def null_basis(R0, p0, v0, feats):
    """The four unobservable directions of the linearised VIO at a state (eq-nullspace-vio): three global
    translations and the rotation about gravity, in the filter's error order, with 3 rows per feature
    [@huang2014towards, pdf p. 3, eq. 21; @carlone2026handbook, pdf p. 340, eq. 11.51]."""
    nf = len(feats)
    N = np.zeros((15 + 3 * nf, 4))
    N[3:6, :3] = _I3
    N[0:3, 3] = GW
    N[3:6, 3] = -hat(p0) @ GW
    N[6:9, 3] = -hat(v0) @ GW
    for i, X in enumerate(feats):
        N[15 + 3 * i:18 + 3 * i, :3] = _I3
        N[15 + 3 * i:18 + 3 * i, 3] = -hat(X) @ GW
    return N


def truth_records(sim, meas):
    """Propagation Jacobians and measurement blocks of the same features evaluated at the true states, for the
    ideal observability matrix."""
    Phis = []
    k_max = max(k for _, _, bl in meas for k, *_ in bl)
    h = 0.5 * sim.dt
    for k in range(k_max):                       # the two half steps of Filter.propagate_interval, at the truth
        F = []
        for j in (k, k + 1):
            Fh = np.eye(15)
            Ra = sim.acc_w[j] - GW
            Fh[6:9, 0:3], Fh[3:6, 0:3], Fh[3:6, 6:9] = -hat(Ra * h), -hat(0.5 * Ra * h**2), _I3 * h
            Fh[0:3, 9:12] = -sim.R[j] * h
            Fh[3:6, 12:15], Fh[6:9, 12:15] = -0.5 * sim.R[j] * h**2, -sim.R[j] * h
            F.append(Fh)
        Phis.append(F[1] @ F[0])
    out = []
    cam, RCB = sim.cam, sim.cam.T_BC[:3, :3].T
    for tr, _, bl in meas:
        X = sim.L[tr]
        nb = []
        for k, Hth, *_ in bl:
            R, p = sim.R[k], sim.p[k]
            _, _, Jz = project(cam, R, p, X[None])
            A = RCB @ R.T
            m = len(Hth)
            nb.append((k, (Jz[0] @ A @ hat(X - p))[:m] / cam.sigma, (-Jz[0] @ A)[:m] / cam.sigma, (Jz[0] @ A)[:m] / cam.sigma))
        out.append((tr, X, nb))
    return Phis, out


# ---------------------------------------------------------------- KLT stereo front end (real images)

def _lk():
    import cv2
    return dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def _on_card(kernel, image):
    """image where StereoTracker works: on the card if there is a kernel, else as an array."""
    if kernel is None:
        return image if image is None or isinstance(image, np.ndarray) else image.numpy()
    return image if image is None or isinstance(image, kernel.Image) else kernel.Image(image)


def _lk_both_ways(I, J, pts, fb_thr, lk):
    """Lucas-Kanade from I to J and back at pts (n, 1, 2): the points in J, and which of them return within fb_thr pixels. Images on the card
    (_on_card) are matched there, with the settings of _lk()."""
    if isinstance(I, np.ndarray):
        import cv2
        p1, s1, _ = cv2.calcOpticalFlowPyrLK(I, J, pts, None, **lk)
        p0, s0, _ = cv2.calcOpticalFlowPyrLK(J, I, p1, None, **lk)
    else:
        p1, s1, p0, s0 = (x[:, None] for x in _native.cuda("klt").flow(I, J, pts[:, 0]))
    return p1, (s1[:, 0] == 1) & (s0[:, 0] == 1) & (np.linalg.norm((p0 - pts)[:, 0], axis=1) < fb_thr)


def match_exposure(I, J, pts, fb_thr=1.0, lk=None):
    """Image J (uint8) brought to the brightness of I, for a second camera or a later frame with another exposure. Lucas-Kanade assumes equal
    brightness: an image 2 % darker already moves a quarter of the matches by more than 0.1 px, one half as bright loses nearly all.
    The mean and spread of the whole images give a first correction and first matches at pts (n, 1, 2); the patches around these, which
    show the same scene points, give the gain and offset that are used. One gain for the image: vignetting is not covered."""
    import cv2
    lk = lk or _lk()
    f, g = I.astype(np.float32), J.astype(np.float32)
    to_uint8 = lambda x: np.clip(x + 0.5, 0, 255).astype(np.uint8)
    first = to_uint8((g - g.mean()) * (f.std() / max(g.std(), 1e-3)) + f.mean())
    if len(pts) == 0:
        return first
    q, ok = _lk_both_ways(I, first, pts, fb_thr, lk)
    if ok.sum() < 8:
        return first

    def mean(A, p):                          # over the patch around each matched corner
        A = cv2.blur(A, lk["winSize"])
        return cv2.remap(A, p[ok, 0][None], None, cv2.INTER_LINEAR)[0]
    mf, mg = mean(f, pts), mean(g, q)
    vf, vg = mean(f * f, pts) - mf**2, mean(g * g, q) - mg**2
    gain = np.median(np.sqrt(np.maximum(vf, 1e-3) / np.maximum(vg, 1e-3)))
    return to_uint8(g * gain + np.median(mf - gain * mg))


class StereoTracker:
    """The tracker of klt_tracks, one image pair at a time; klt_tracks says what it does and what the settings mean."""

    def __init__(self, row_offset, n_max=150, min_dist=25, every=2, fb_thr=1.0, equal_exposure=True):
        self.row_offset, self.n_max, self.min_dist, self.every, self.fb_thr = row_offset, n_max, min_dist, every, fb_thr
        self.equal_exposure = equal_exposure
        self.lk = _lk()
        self.n = 0                                                    # images seen
        self.prev, self.pts, self.ids, self.next_id = None, np.zeros((0, 1, 2), np.float32), np.zeros(0, int), 0
        self.kf_pts, self.kf_ids = None, None

    @property
    def at_keyframe(self):
        """Whether the next image will be a keyframe, the only ones whose right image is used."""
        return self.n % self.every == 0

    def card(self):
        """The CUDA kernel if it was asked for and does this tracker's work: not another Lucas-Kanade, nor match_exposure, which needs arrays."""
        return _native.cuda("klt") if self.equal_exposure and self.lk == _lk() else None

    def _match(self, I, J, pts):
        return _lk_both_ways(I, J if self.equal_exposure else match_exposure(I, J, pts, self.fb_thr, self.lk), pts, self.fb_thr, self.lk)

    def step(self, t, L, Rr):
        """The next rectified pair (uint8), taken at t. Returns the keyframe (t, ids, z (m, 3)), or None between keyframes, where Rr may be None. L is
        kept until the next call and must not be written to."""
        import cv2
        card, key, pts, ids = self.card(), self.at_keyframe, self.pts, self.ids
        self.prev, L, Rr = _on_card(card, self.prev), _on_card(card, L), _on_card(card, Rr if key else None)
        if self.prev is not None and len(pts):
            p1, ok = self._match(self.prev, L, pts)
            ok &= (p1[:, 0, 0] >= 0) & (p1[:, 0, 0] < L.shape[1]) & (p1[:, 0, 1] >= 0) & (p1[:, 0, 1] < L.shape[0])
            pts, ids = p1[ok], ids[ok]
        self.prev, self.pts, self.ids, self.n = L, pts, ids, self.n + 1
        if not key:
            return None
        if self.kf_pts is not None and len(pts) >= 8:                # outliers against the last keyframe
            common, a, b_ = np.intersect1d(self.kf_ids, ids, return_indices=True)
            if len(common) >= 8:
                _, m = cv2.findFundamentalMat(self.kf_pts[a, 0], pts[b_, 0], cv2.FM_RANSAC, 1.0, 0.99)
                if m is not None:
                    bad = common[m[:, 0] == 0]
                    keep = ~np.isin(ids, bad)
                    pts, ids = pts[keep], ids[keep]
        if len(pts) < self.n_max:
            mask = np.full(L.shape, 255, np.uint8)
            for x, y in pts[:, 0]:
                cv2.circle(mask, (int(x), int(y)), self.min_dist, 0, -1)
            if card:
                new = card.corners(L, self.n_max - len(pts), 0.01, self.min_dist, mask)[:, None]
            else:
                new = cv2.goodFeaturesToTrack(L, self.n_max - len(pts), 0.01, self.min_dist, mask=mask)
            if new is not None:
                pts = np.concatenate([pts, new.astype(np.float32)])
                ids = np.r_[ids, np.arange(self.next_id, self.next_id + len(new))]
                self.next_id += len(new)
        z = np.full((len(pts), 3), np.nan)
        z[:, :2] = pts[:, 0]
        if len(pts):
            pr, ok = self._match(L, Rr, pts)
            d = pts[:, 0, 0] - pr[:, 0, 0]
            ok &= (np.abs(pr[:, 0, 1] - pts[:, 0, 1] - self.row_offset) < 1.5) & (d > 0.3) & (d < 150)
            z[ok, 2] = pr[ok, 0, 0]
        self.pts, self.ids, self.kf_pts, self.kf_ids = pts, ids, pts.copy(), ids.copy()
        return t, ids.copy(), z


def _check_stereo(tracks, stacklevel):
    share = np.isfinite(np.concatenate([z[:, 2] for _, _, z in tracks])).mean() if any(len(z) for _, _, z in tracks) else 1.0
    if share < 0.3:
        warnings.warn(f"only {share:.0%} of the tracks have a stereo match: is row_offset right (vo.stereo_row_offset measures it), and "
                      "is the left image given first, are both exposed alike (equal_exposure)?", RuntimeWarning, stacklevel=stacklevel + 1)


def klt_tracks(frames, row_offset, n_max=150, min_dist=25, every=2, fb_thr=1.0, log=None, equal_exposure=True):
    """Feature tracks over rectified stereo frames [(t, left, right)] (uint8): Shi-Tomasi corners kept min_dist
    apart, tracked frame to frame with pyramidal Lucas-Kanade and a forward-backward check, a fundamental-matrix
    RANSAC between keyframes, and a stereo match by Lucas-Kanade from left to right whose row differs from
    row_offset (vo.stereo_row_offset measures it) by less than 1.5 px. Every `every`-th frame is a keyframe. Returns [(t, ids, z (m, 3))], u_R NaN
    where the stereo match failed. equal_exposure=False corrects the brightness before every match, in time and from left to right
    (match_exposure): use it when the cameras set their exposure separately or change it quickly. StereoTracker does the same one pair at a time."""
    tracker, out = StereoTracker(row_offset, n_max, min_dist, every, fb_thr, equal_exposure), []
    for frame in frames:
        kf = tracker.step(*frame)
        if kf is None:
            continue
        out.append(kf)
        if log and len(out) % 200 == 0:
            log(f"front end: keyframe {len(out)}, {len(kf[1])} tracks, {np.isfinite(kf[2][:, 2]).sum()} stereo")
    _check_stereo(out, 2)
    return out


# ---------------------------------------------------------------- one object, one image pair at a time

START_SIG = (0.01,) * 3 + (1e-3,) * 3 + (0.05,) * 3 + (5e-3,) * 3 + (0.05,) * 3       # chapter 20's prior on EuRoC


class LiveState(State):
    """A State with two marks from StereoInertial. lost: nothing was tracked for 0.5 s, so it is the IMU's alone, and off by metres after 10 s.
    piece: 0 from the first start, one more after every new one. Positions and yaws of two pieces have no known relation. _replace drops the marks."""
    lost, piece = False, 0


class StereoInertial:
    """Stereo-inertial odometry beside the sensors: give it every IMU sample and every image pair in the order of their stamps, and images returns
    the newest state. It joins what this module has (chapter 20): rectification, row offset, StereoTracker, a start, and Window.

        est = vio.StereoInertial(io.kalibr.cameras("camchain-imucam.yaml"), vio.Noise(**io.kalibr.imu("imu.yaml").noise))
        est.imu(t, gyro, acc)                 # s, rad/s, m/s^2, in the axes of the IMU
        x = est.images(t, left, right)        # a State, or None before the start

    calibration: {"cam0": the left, "cam1": the right io.kalibr.Camera}, as io.kalibr.cameras reads or camera.euroc_cameras; radtan lenses only.
    cam0 needs T_BC, cam1 T_CC0. Stamps are seconds; t_d of cam0 is added to the images' (t_imu = t_cam + t_d), and all times in here are the IMU's.

    images returns the state (body in a z-up world) at the time of the image. At a keyframe, every `every`-th image, it is the newest in the window;
    in between the IMU carries that one on. The same keyframe gets better while it is in the window: `window.out` holds (t, State) of those that have
    left it, which is what run_window returns, `window.flush()` adds the rest at the end, and `window.covariance()` is that of the newest.

    The start is looked for at every keyframe. If the body was at rest for the last second, init_at_rest gives it. If not, and there are 21 keyframes
    with at least 15 tracks each, init_from_vision gives it from the motion. The keyframes since then go into the window at once, so
    that one image takes as long as 5 others after a rest and 20 after a motion. The origin of the world is the first place of the body after a rest,
    of the left camera after a motion; the yaw is arbitrary. x0, the State at the first image pair with a stereo match, skips the search. The first
    estimate waits for 50 IMU samples in any case, which give their spacing.

    ValueError, and the image or sample is not used: stamps that do not increase, an image before the first IMU sample or one that the IMU has not
    reached yet, more than half of the IMU missing between two keyframes, an image of another size or type than calibrated, a NaN. The next good one
    goes on. A shorter gap in the IMU is bridged by interpolation with a RuntimeWarning; check_input's warnings come at the start. ValueError also for a
    T_CC0 that puts the second camera on the left, at construction, and for a T_BC that is turned round, once the body has turned enough to tell;
    states returned before that are wrong.

    Lost tracks: a keyframe sees when it shares 15 tracks, as many as a start needs, with the one before. When none did for 0.5 s, the states that
    images returns are marked `lost`. After 5 s the window is given up and the start is looked for again: images returns None until there is one, and
    then the states of a new piece, with their number in `piece`, in a world of its own: where it lies relative to the earlier ones is not known.
    `window` is then a new one that goes on with the same `out`, in which the last 5 s of the old piece are the IMU's alone; `pieces` holds the
    time of the first keyframe of each, `ends` the last time that a piece given up saw something. A RuntimeWarning says both.
    Only the number of tracks is looked at: a view that moves with the body, or tracks on noise, is not noticed.

    The IMU's samples are checked as they come (sensors.imu.ImuCheck): imu_faults lists what was found, with the time and the reason, and a
    RuntimeWarning says it; for a gap the warning is the one above. The sample that shows a jump or a reading at the end of the range is left
    out, and the IMU is interpolated there. Only that first one: a step that stays is used from the next sample on. While an axis is stuck or
    stays at the end of its range, that sensor is given the noise BLIND, as large as a motion it may hide, and the images decide. imu_range: (gyro in rad/s, acc in m/s^2), the full scale of the
    sensor from its data sheet or settings; without it, range is not checked.

    fej: as in Window. Mono-inertial use is untested, and an image without a right one is not taken."""

    ENOUGH, LOST, GIVE_UP = 15, 0.5, 5.0                              # tracks; s without a keyframe that sees
    DROP = ("range", "jump")                                          # the faults whose sample is left out
    # noise density of a sensor with a stuck axis: an unseen 1 rad/s or 10 m/s^2, constant over a keyframe interval of 0.1 s, turns or pushes as
    # far as white noise of 1 sqrt(0.1) rad/s/sqrt(Hz) or 10 sqrt(0.1) m/s^2/sqrt(Hz)
    BLIND = (0.3, 3.0)

    def __init__(self, calibration, noise=Noise(), x0=None, prior_sig=START_SIG, every=2, equal_exposure=True, fej=True, imu_range=None):
        from ..frontend.vo import stereo_rectify
        left, right = calibration["cam0"], calibration["cam1"]
        if left.T_BC is None or right.T_CC0 is None:
            raise ValueError("cam0 needs T_BC and cam1 T_CC0: this calibration does not say where the cameras are")
        self.maps, K, b, T_BC = stereo_rectify(left, right)
        if not b > 0:
            raise ValueError(f"the baseline is {b:.3g} m: cam1 must sit to the right of cam0. Is T_CC0 turned round, or are the cameras swapped?")
        self.cam, self.size, self.t_d = Cam(K, b, T_BC), left.size, left.t_d or 0.0
        self.x0, self.prior_sig, self.every, self.equal_exposure = x0, prior_sig, every, equal_exposure
        self.window, self.tracker = Window(self.cam, noise, fej=fej), None
        self._imu, self._dt = ([], [], []), None                      # samples since the last keyframe; their median spacing
        self._kfs = []                                                # keyframes that wait for the start; afterwards the last one
        self._tables = None                                           # the maps on the card
        self._t = -np.inf                                             # the last image
        self._blind = False                                           # whether that was said
        self.pieces, self.ends = [], []
        self._seen, self._lost = -np.inf, False                       # the last keyframe that saw; whether that is too long ago
        self._turns = collections.deque(maxlen=20)                    # for _check_extrinsic; None once it has decided
        self._watch, self.imu_faults = ImuCheck(*(imu_range or ())), []
        self._given = -np.inf                                         # the last IMU stamp, of a sample left out too
        self._hid = [-np.inf, -np.inf]                                # when the gyro and the acc last had a stuck or saturated axis

    def imu(self, t, gyro, acc):
        """One IMU sample at t (s): gyro (3,) in rad/s and acc (3,) in m/s^2, the specific force, +9.8 upwards at rest."""
        times = self._imu[0]
        x = np.array([gyro, acc], float)                              # a copy: the caller may use its buffer again
        if x.shape != (2, 3) or not (np.isfinite(x).all() and math.isfinite(t)):
            raise ValueError(f"IMU sample at {t}: gyro and acc must be three finite numbers each, not {gyro} and {acc}")
        if t <= self._given:
            raise ValueError(f"IMU sample at {t:.6f} s out of order: the last one was at {self._given:.6f} s")
        self._given, faults = float(t), self._watch.step(t, *x)
        if not any(f.kind in self.DROP for f in faults):
            for a, v in zip(self._imu, (self._given, *x)):
                a.append(v)
            if len(times) == 50 and self._dt is None:
                self._dt = float(np.median(np.diff(times)))
            self._hid = [self._given if off else last for off, last in zip(self._watch.blind(), self._hid)]
        for fault in faults:
            self.imu_faults.append(fault)
            if fault.kind != "gap":                                   # _check says a gap, with what it does about it
                out = "; this sample is left out" if fault.kind in self.DROP else ""
                warnings.warn(f"IMU: {fault}{out}", RuntimeWarning, stacklevel=2)

    def images(self, t, left, right):
        """One image pair, uint8 as the cameras gave it, taken at t (s) on the camera's clock. Returns the State at t, or None before the start."""
        import cv2
        t = float(t) + self.t_d
        self._check(t, left, right)
        card = self.tracker and self.tracker.card()                   # the first pair is needed as arrays, for the row offset
        if card:
            self._tables = self._tables or [card.Maps(*m) for m in self.maps]
            rectify = lambda im, c: card.Image(im, self._tables[c])
        else:
            rectify = lambda im, c: cv2.remap(im, *self.maps[c], cv2.INTER_LINEAR)
        L = rectify(left, 0)
        key = self.tracker is None or self.tracker.at_keyframe
        R = rectify(right, 1) if key else None
        if self.tracker is None:
            from ..frontend.vo import stereo_row_offset
            off = stereo_row_offset(L, R)
            if not math.isfinite(off):                                # nothing to see: try the next pair
                if not self._blind:
                    warnings.warn("no stereo match in the first images, so no row offset and no start: are they dark, or left and right swapped?",
                                  RuntimeWarning, stacklevel=2)
                self._blind = True
                return None
            self.tracker = StereoTracker(off, every=self.every, equal_exposure=self.equal_exposure)
        self._t = t
        kf = self.tracker.step(t, L, R)
        imu, w = tuple(np.array(a) for a in self._imu), self.window
        if kf is not None:
            if self._kfs and self._turns is not None:
                self._check_extrinsic(self._kfs[-1], kf, imu)
            if w.X:
                w = self._look(kf)
            started = bool(w.X)
            self._kfs = [kf] if started else self._kfs + [kf]
            x0 = None if started else self._start(imu)
            if started or x0 is not None:
                if not started:
                    self.pieces.append(self._kfs[0][0])
                    self._seen, self._lost = t, False
                for k in self._kfs:
                    _keyframe(w, k, imu, x0, self.prior_sig, self._dt, self._noise(w))
                self._kfs = [kf]
            keep = self._kfs[0][0] if self._kfs else t                    # none is left when this one saw too little to start from
            i = max(np.searchsorted(imu[0], keep - _ON) - 1, 0)           # one before, to interpolate at the keyframe
            for a in self._imu:
                del a[:i]
        if not w.X:
            return None
        x = w.X[-1]
        if kf is None:
            R, v, p = pre.predict(x.R, x.v, x.p, imu_between(*imu, w.t[-1], t, x.bg, x.ba, w.noise, self._dt), x.bg, x.ba)
            x = State(R, p, v, x.bg, x.ba)
        x = LiveState(*x)
        x.lost, x.piece = self._lost, len(self.pieces) - 1
        return x

    def health(self):
        """types.Health of the last images. weak: too few tracks since a keyframe less than LOST s ago, or a stuck or saturated axis of the IMU since the
        keyframe before the last. Before the start, and after a piece was given up, there is no pose, and the piece is the one to come."""
        w, n = self.window, len(self.pieces)
        if not w.X:
            return Health("lost", n, "given up, the start is looked for again" if n else "not started yet")
        if self._lost:
            return Health("lost", n - 1, f"fewer than {self.ENOUGH} tracks since {self._seen:.3f} s, the pose is the IMU's alone")
        why = [f"fewer than {self.ENOUGH} tracks since {self._seen:.3f} s"] if self._seen < w.t[-1] else []
        why += [f"the {name} has a stuck or saturated axis" for name, hid in zip(("gyro", "acc"), self._hid) if hid > w.t[max(len(w.t) - 2, 0)]]
        return Health("weak" if why else "ok", n - 1, "; ".join(why))

    def _noise(self, w):
        """The noise for the IMU since the last keyframe of window w: BLIND for a sensor that had a stuck or saturated axis in that time."""
        if not w.X or max(self._hid) <= w.t[-1]:
            return w.noise
        g, a = (max(n, b) if hid > w.t[-1] else n for n, b, hid in zip((w.noise.g, w.noise.a), self.BLIND, self._hid))
        return w.noise._replace(g=g, a=a)

    def _look(self, kf):
        """Does keyframe kf still see what the one before saw? Returns the window to go on with, an empty one when nothing did for too long."""
        t, w = kf[0], self.window
        if len(np.intersect1d(self._kfs[-1][1], kf[1])) >= self.ENOUGH:
            self._seen = t
        dark, was = t - self._seen, self._lost
        self._lost = dark > self.LOST
        if self._lost and not was:
            warnings.warn(f"fewer than {self.ENOUGH} tracks from one keyframe to the next since {self._seen:.3f} s: the states are the IMU's alone, marked "
                          "lost", RuntimeWarning, stacklevel=3)
        if dark > self.GIVE_UP:
            warnings.warn(f"nothing tracked since {self._seen:.3f} s: given up at {t:.3f} s. The start is looked for again, and what follows is piece "
                          f"{len(self.pieces)}, whose position and yaw relative to what came before are not known", RuntimeWarning, stacklevel=3)
            w.flush()
            self.ends.append(self._seen)
            self.window = Window(self.cam, w.noise, fej=w.fej)
            self.window.out = w.out
            self.x0, self._kfs = None, []                             # x0 was for the first start
        return self.window

    def _check(self, t, left, right):
        """Refuse an image pair before anything has changed."""
        times = self._imu[0]
        for im in np.asarray(left), np.asarray(right):
            if im.dtype != np.uint8 or im.shape != self.size[::-1]:
                raise ValueError(f"image of {im.dtype} and size {im.shape[::-1]}: the calibration is for uint8 grey images of size {tuple(self.size)}")
        if not t > self._t:
            raise ValueError(f"image at {t:.6f} s out of order: the last one was at {self._t:.6f} s")
        if not times or t < times[0] - _ON:
            raise ValueError(f"image at {t:.6f} s before the first IMU sample" + (f", at {times[0]:.6f} s" if times else ""))
        if self._given < t - _ON:
            raise ValueError(f"image at {t:.6f} s, and the IMU has only reached {self._given:.6f} s: give imu every sample up to an image before it")
        if self._kfs and self.tracker.at_keyframe:
            t0 = self._kfs[-1][0]
            s = np.array(times)
            s = s[max(np.searchsorted(s, t0 - _ON) - 1, 0):]
            gaps, dt = np.diff(s), self._dt or float(np.median(np.diff(s)))
            k = int(np.argmax(gaps))
            if gaps[k] > 2.5 * dt:                                    # two samples in a row are missing
                said = f"IMU gap of {gaps[k]:.3f} s after {s[k]:.6f} s"
                if gaps[k] > 0.5 * (t - t0):
                    raise ValueError(f"{said}: more than half of the time between two keyframes, too long to bridge")
                warnings.warn(f"{said}, bridged by interpolation", RuntimeWarning, stacklevel=3)

    def _start(self, imu):
        """The state at self._kfs[0], or None as long as there is no start. Drops the keyframes before the one it starts from."""
        kfs = self._kfs
        if self._dt is None:
            return None
        x0 = self.x0
        if x0 is None:
            i = sum(kf[0] <= kfs[-1][0] - 1 + 1e-3 for kf in kfs) - 1              # the last one a second ago
            x0 = init_at_rest(kfs[i:], self.cam.K, imu) if i >= 0 else None
            if x0 is not None:
                del kfs[:i]
            else:
                k = max((n + 1 for n, kf in enumerate(kfs) if len(kf[1]) < self.ENOUGH), default=0)
                del kfs[:k]
                if len(kfs) < 21:
                    return None
                x0 = init_from_vision(kfs, self.cam.K, self.cam.b, self.cam.T_BC, imu)
        check_input(kfs, self.cam, imu)
        _check_stereo(kfs, 3)
        return x0

    def _check_extrinsic(self, a, b, imu):
        """Does T_BC turn the camera's rotations into the gyro's, or does its inverse? From keyframe a to b, P3P on the stereo points of a gives the camera's
        rotation without the window. The difference to the gyro's, per second, is the gyro's bias for the right one of the two and changes with the motion
        for the wrong one, so the spread decides, over 20 pairs of keyframes in which the two predictions spread by more than 0.1 rad/s; medians, for a
        pair with a wrong pose. A rotation that is its own inverse (none, or half a turn) never gets that far: then only the translation would be wrong."""
        from ..frontend.vo import pnp_ransac
        K, (_, i, j) = self.cam.K, np.intersect1d(a[1], b[1], return_indices=True)
        d = a[2][i, 0] - a[2][i, 2]
        i, j, d = i[d > 3], j[d > 3], d[d > 3]                        # NaN is not
        X = np.c_[(a[2][i, :2] - K[:2, 2]) / d[:, None], np.full(len(d), K[0, 0]) / d] * self.cam.b
        X[:, 1] *= K[0, 0] / K[1, 1]
        T, _ = pnp_ransac(X, b[2][j, :2], K)
        if T is None:
            return
        dC, dt = T[:3, :3].T, b[0] - a[0]
        dB = imu_between(*imu, a[0], b[0], np.zeros(3), np.zeros(3), self.window.noise, self._dt).dR
        R = self.cam.T_BC[:3, :3]
        self._turns.append([_log(dB.T @ Q @ dC @ Q.T) / dt for Q in (R, R.T)])
        x = np.array(self._turns)
        given, turned, between = (np.median(np.linalg.norm(v - np.median(v, 0), axis=1)) for v in (x[:, 0], x[:, 1], x[:, 0] - x[:, 1]))
        if len(x) < 20 or between < 0.1:
            return
        if given > turned:
            raise ValueError(f"T_BC is turned round: with it the camera's turns differ from the gyro's by {given:.2g} rad/s, with its inverse by {turned:.2g}. "
                             "It must take coordinates in the camera to coordinates in the IMU")
        self._turns = None


# ---------------------------------------------------------------- inputs of the chapter's exercise

def exercise_feature(d):
    """One recorded feature track as (Hx, Hf, r): Hx has 6 columns per observing clone (theta, p), r is a fixed
    test vector sin(1), sin(2), ... so that the exercise needs no random numbers."""
    Hth, Hp, Hf = (np.array(d[k], float) for k in ("Hth", "Hp", "Hf"))
    m = Hth.shape[1]
    Hx = np.zeros((m * len(Hth), 6 * len(Hth)))
    for i in range(len(Hth)):
        Hx[m * i:m * i + m, 6 * i:6 * i + 3], Hx[m * i:m * i + m, 6 * i + 3:6 * i + 6] = Hth[i], Hp[i]
    return Hx, Hf.reshape(-1, 3), np.sin(np.arange(1, m * len(Hth) + 1))


def exercise_pims(d):
    """Preintegrated (dR, dv, dp, dt) of the exercise's initialisation window, as Preint tuples without Jacobians."""
    z = np.zeros((3, 3))
    return [pre.Preint(np.array(a), np.array(b), np.array(c), t, np.zeros(3), np.zeros(3), z, z, z, z, z, None)
            for a, b, c, t in zip(d["dR"], d["dv"], d["dp"], d["dt"])]
