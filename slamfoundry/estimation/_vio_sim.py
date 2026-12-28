"""The camera, IMU noise and state types of slamfoundry.vio, and its simulator with exact truth. A part of slamfoundry.vio."""
from typing import NamedTuple
import numpy as np
from ..sensors.imu import GRAVITY, strapdown

GW = np.array([0.0, 0.0, -GRAVITY])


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
