"""The visual-inertial start of slamfoundry.vio: gyro bias, gravity, velocity and scale from motion, or the state of a body at rest.
A part of slamfoundry.vio."""
import numpy as np
from ..sensors.imu import GRAVITY
from ..core.lie_single import exp_so3, log_so3
from ..core.pose import inv_T
from ..optim.opt import SolveReport
from ._vio_sim import Cam, Noise, State
from ._vio_imu import _ON, _log, imu_between
from ._vio_window import run_window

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
    [@qin2018vinsmono, pdf p. 7]. Returns dict(s, g, v, sv, report): sv are the singular values of the column-scaled
    linear system, whose smallest one says how well the problem is determined; report is a SolveReport whose stop is "max_iter"
    where the correction ran its iters passes (there is no stopping test) and "step" where one linear solve was all. Its status is
    "singular" when the motion leaves an unknown open. Input that is not finite raises."""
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
        if not (np.isfinite(A).all() and np.isfinite(y).all()):
            raise ValueError("align: the rotations, positions or preintegration are not finite")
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
    passes = iters if g is None and refine else 0
    report = SolveReport(stop="max_iter" if passes else "step", converged=None if passes else True, accepted=passes,
                         singular=bool(sv[-1] <= 1e-7 * sv[0]))       # 1e-14 on the normal matrix
    return {"s": float(sc), "g": np.asarray(gv, float), "v": x[:nv].reshape(N, 3), "sv": sv, "report": report}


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


def _check_extrinsic(turns, a, b, cam, imu, noise, dt=None):
    """Does T_BC turn the camera's rotations into the gyro's, or does its inverse? From keyframe a to b, P3P on the stereo points of a gives the camera's
    rotation without the window. The difference to the gyro's, per second, is the gyro's bias for the right one of the two and changes with the motion
    for the wrong one, so the spread decides, over 20 pairs of keyframes in which the two predictions spread by more than 0.1 rad/s; medians, for a
    pair with a wrong pose. A rotation that is its own inverse (none, or half a turn) never gets that far: then only the translation would be wrong.
    turns: a deque of 20, the caller's, filled here. True once T_BC is judged right, False while that is open; ValueError when it is turned round."""
    from ..frontend.vo import pnp_ransac
    K, (_, i, j) = cam.K, np.intersect1d(a[1], b[1], return_indices=True)
    d = a[2][i, 0] - a[2][i, 2]
    i, j, d = i[d > 3], j[d > 3], d[d > 3]                        # NaN is not
    X = np.c_[(a[2][i, :2] - K[:2, 2]) / d[:, None], np.full(len(d), K[0, 0]) / d] * cam.b
    X[:, 1] *= K[0, 0] / K[1, 1]
    T, _ = pnp_ransac(X, b[2][j, :2], K)
    if T is None:
        return False
    dC, step = T[:3, :3].T, b[0] - a[0]
    dB = imu_between(*imu, a[0], b[0], np.zeros(3), np.zeros(3), noise, dt).dR
    R = cam.T_BC[:3, :3]
    turns.append([_log(dB.T @ Q @ dC @ Q.T) / step for Q in (R, R.T)])
    x = np.array(turns)
    given, turned, between = (np.median(np.linalg.norm(v - np.median(v, 0), axis=1)) for v in (x[:, 0], x[:, 1], x[:, 0] - x[:, 1]))
    if len(x) < 20 or between < 0.1:
        return False
    if given > turned:
        raise ValueError(f"T_BC is turned round: with it the camera's turns differ from the gyro's by {given:.2g} rad/s, with its inverse by {turned:.2g}. "
                         "It must take coordinates in the camera to coordinates in the IMU")
    return True
