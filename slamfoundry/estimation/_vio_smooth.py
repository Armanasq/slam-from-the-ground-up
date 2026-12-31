"""The whole flight of slamfoundry.vio adjusted at once, with old points found again: smooth. A part of slamfoundry.vio.

The window of run_window and StereoInertial never sees a point again that left it, and never goes back to a state that left it. smooth takes their keyframes
and states and solves one least-squares problem over all of them (optim.solve.Problem): stereo pixels with a Huber kernel, preintegrated IMU with the biases'
random walks, the first keyframe held near its state, the points eliminated by the Schur complement."""
import functools

import numpy as np

from ..core import lie
from ..optim import factors as fa
from ..optim.opt import huber
from ..optim.solve import Problem, solve
from ..sensors import preint as pre
from ._vio_sim import GW, Noise, State, project
from ._vio_imu import _log, _whiten, check_input, imu_between
from ._vio_window import BEHIND
from ._vio_tracker import _lk

_STATE = dict(x=lie.SE3, s=9)      # one of each per keyframe: the pose T_WB (4, 4), and (v, b_g, b_a); two variables, not five, assemble 3 times faster
MIN_DISP, HUBER = 3.0, 1.5                          # as Window: px of disparity that places a point; sigmas of the Huber kernel
BAD_PX, FEW, ROUNDS = 2.45, 1000, 8                 # in sigmas, the 95 % limit of an error with 2 dof; a round that drops 1 point in FEW ends it
ARRIVED, ON_THE_WAY = 1e-8, 1e-7                    # a solve stops when a step lowers the cost by less: of what is returned; of what is only a start


class _Pixels(fa.Factor):
    """Stereo pixels z (m, 3) = (u_L, v_L, u_R) of the points "l" from the body poses "x"; u_R NaN makes a row mono. The residual is prediction
    minus measurement in px. A point less than 0.1 m in front of the camera is charged BEHIND sigmas and pulls on nothing, as in Window."""

    def __init__(self, cam, kf, pt, z):
        super().__init__([("x", kf), ("l", pt)], fa.Noise.sigmas(np.full(3, cam.sigma)), huber(HUBER))
        self.cam, self.z = cam, z

    def error(self, T, X, jac=True):
        zh, Xc, Jz, y = _seen(self.cam, T, X)
        r = zh - self.z
        mono, behind = ~np.isfinite(self.z[:, 2]), Xc[:, 2] < 0.1
        r[mono, 2] = 0
        r[behind] = BEHIND * self.cam.sigma, 0, 0
        if not jac:
            return r, None
        Jy = Jz @ self.cam.T_BC[:3, :3].T                        # by the point in the body frame, y = R^T (X - p)
        J = [np.concatenate([-Jy, Jy @ lie.hat(y)], 2), Jy @ np.swapaxes(T[:, :3, :3], 1, 2)]      # by (rho, theta) of T Exp, and by the point
        for j in J:
            j[mono, 2] = 0
            j[behind] = 0
        return r, J


class _Imu(fa.Factor):
    """The IMU between keyframes i and i + 1 for every i: r = (r_phi, r_v, r_p) of eq-residual, then b_g and b_a of i + 1 minus those of i, whitened
    with the preintegration's covariance and the walk of the biases. Jacobians in closed form, as _imu_jac_exact, all intervals at once."""

    def __init__(self, pims, noises):
        i = np.arange(len(pims))
        q = pre.Preint(*(np.stack(a) for a in zip(*pims)))
        self.q = q = q._replace(dt=q.dt[:, None])
        L = np.zeros((len(pims), 15, 15))
        L[:, :9, :9] = np.stack([_whiten(c) for c in q.cov])
        walk = np.array([[n.bg] * 3 + [n.ba] * 3 for n in noises]) * np.sqrt(q.dt)
        L[:, np.arange(9, 15), np.arange(9, 15)] = 1 / walk
        super().__init__([("x", i), ("s", i), ("x", i + 1), ("s", i + 1)], fa.Noise(L))

    def error(self, Ti, si, Tj, sj, jac=True):
        q, T = self.q, self.q.dt
        Ri, pi, Rj, pj = Ti[:, :3, :3], Ti[:, :3, 3], Tj[:, :3, :3], Tj[:, :3, 3]
        (vi, bgi, bai), (vj, bgj, baj) = np.split(si, 3, 1), np.split(sj, 3, 1)
        dR, dv, dp = pre.correct(q, bgi, bai)
        RiT = np.swapaxes(Ri, 1, 2)
        M = RiT @ Rj
        E = np.swapaxes(dR, 1, 2) @ M
        r_phi = _log(E)
        yv = np.einsum("mij,mj->mi", RiT, vj - vi - GW * T)
        yp = np.einsum("mij,mj->mi", RiT, pj - pi - vi * T - 0.5 * GW * T**2)
        r = np.concatenate([r_phi, yv - dv, yp - dp, bgj - bgi, baj - bai], 1)
        if not jac:
            return r, None
        Ji = lie.SO3.jr_inv(r_phi)
        J = [np.zeros((len(r), 15, d)) for d in (6, 9, 6, 9)]
        x_i, s_i, x_j, s_j = J
        phi, v, p, bg, ba = (slice(k, k + 3) for k in range(0, 15, 3))           # rows of r
        rho, theta = slice(0, 3), slice(3, 6)                                    # columns of a pose
        x_i[:, phi, theta], x_i[:, v, theta], x_i[:, p, theta] = -Ji @ np.swapaxes(M, 1, 2), lie.hat(yv), lie.hat(yp)
        x_i[:, p, rho], x_j[:, phi, theta], x_j[:, p, rho] = -np.eye(3), Ji, M
        V, BG, BA = slice(0, 3), slice(3, 6), slice(6, 9)                        # columns of (v, b_g, b_a)
        w = np.einsum("mij,mj->mi", q.dR_dbg, bgi - q.bg)
        s_i[:, v, V], s_i[:, p, V], s_j[:, v, V] = -RiT, -T[:, :, None] * RiT, RiT
        s_i[:, phi, BG] = -Ji @ np.swapaxes(E, 1, 2) @ lie.SO3.jr(w) @ q.dR_dbg
        s_i[:, v, BG], s_i[:, p, BG], s_i[:, v, BA], s_i[:, p, BA] = -q.dv_dbg, -q.dp_dbg, -q.dv_dba, -q.dp_dba
        s_i[:, bg, BG] = s_i[:, ba, BA] = -np.eye(3)
        s_j[:, bg, BG] = s_j[:, ba, BA] = np.eye(3)
        return r, J


class _Start(fa.Factor):
    """The first keyframe held at the state x0 with the standard deviations sig (15,) of (phi, p, v, b_g, b_a); it fixes the gauge."""

    def __init__(self, x0, sig):
        super().__init__([("x", [0]), ("s", [0])], fa.Noise.sigmas(sig))
        self.x0 = x0

    def error(self, T, s, jac=True):
        x0, R = self.x0, T[:, :3, :3]
        r_phi = _log(x0.R.T @ R)
        r = np.concatenate([r_phi, T[:, :3, 3] - x0.p, s - np.r_[x0.v, x0.bg, x0.ba]], 1)
        if not jac:
            return r, None
        J = [np.zeros((1, 15, 6)), np.zeros((1, 15, 9))]
        J[0][:, :3, 3:], J[0][:, 3:6, :3], J[1][:, 6:] = lie.SO3.jr_inv(r_phi), R, np.eye(9)
        return r, J


def _seen(cam, T, X):
    """project for one pose per point: z, the points in the camera, dz/dXc, and the points in the body, all (m, ...)."""
    y = np.einsum("mi,mij->mj", X - T[:, :3, 3], T[:, :3, :3])
    return (*project(cam, np.eye(3), np.zeros(3), y), y)


def _median(group, value, n):
    """The median of value (m,) in each of the n groups; NaN for an empty one."""
    order = np.lexsort((value, group))
    count = np.bincount(group, minlength=n)
    first, some = np.cumsum(count) - count, count > 0
    out = np.full(n, np.nan)
    v = value[order]
    out[some] = 0.5 * (v[(first + (count - 1) // 2)[some]] + v[(first + count // 2)[some]])
    return out


def _place(cam, x, kf, pt, z, n):
    """The n points (n, 3): each the median, coordinate by coordinate, of its stereo back-projections; NaN for one with no disparity of MIN_DISP."""
    d = z[:, 0] - z[:, 2]
    ok = d >= MIN_DISP                                           # false for NaN
    z, kf, pt, d, K = z[ok], kf[ok], pt[ok], d[ok], cam.K
    Z = K[0, 0] * cam.b / d
    Xc = np.stack([(z[:, 0] - K[0, 2]) / K[0, 0] * Z, (z[:, 1] - K[1, 2]) / K[1, 1] * Z, Z], 1)
    Xw = np.einsum("mij,mj->mi", x["x"][kf, :3, :3], Xc @ cam.T_BC[:3, :3].T + cam.T_BC[:3, 3]) + x["x"][kf, :3, 3]
    return np.stack([_median(pt, Xw[:, k], n) for k in range(3)], 1)


def _misfits(cam, x, X, kf, pt, z):
    """Which points do not fit: a median error of the left pixel above BAD_PX sigmas, or an observation from less than 0.1 m in front."""
    zh, Xc, _, _ = _seen(cam, x["x"][kf], X[pt])
    bad = _median(pt, np.linalg.norm((zh - z)[:, :2], axis=1), len(X)) > BAD_PX * cam.sigma
    bad[pt[Xc[:, 2] < 0.1]] = True
    return bad


def _adjust(cam, x, X, alive, kf, pt, z, imu_factor, start, max_iter, f_tol):
    """Solve for the states x and the points X (both changed in place), dropping the points that do not fit (alive is cleared for them): once before,
    once after 5 steps, then after every solve until a round drops at most one point in FEW, and at most ROUNDS rounds; a last solve follows any drop.
    Returns the last solve's report, and in it dropped (per round) and settled (whether the rounds ended by themselves)."""
    def drop():
        m = alive[pt]
        bad = _misfits(cam, x, X, kf[m], pt[m], z[m]) & alive
        alive[bad] = False
        return int(bad.sum())

    def run(n):
        m = alive[pt]
        if not m.any():
            raise ValueError("smooth: no point fits; are the states those of these frames, in their order?")
        points, local = np.unique(pt[m], return_inverse=True)
        prob = Problem({**_STATE, "l": 3}, [_Pixels(cam, kf[m], local, z[m]), imu_factor, start], eliminate="l")
        values, report = solve(prob, {**x, "l": X[points]}, max_iter=n, tau=1e-6, f_tol=f_tol, rank=False)
        x.update({name: values[name] for name in _STATE})
        X[points] = values["l"]
        return report

    dropped = [drop()]
    run(5)
    dropped.append(drop())
    for _ in range(ROUNDS):
        report = None                             # it holds the whole of the solve before, its factor too
        report = run(max_iter)
        dropped.append(drop())
        settled = dropped[-1] <= alive.sum() // FEW
        if settled:
            break
    if dropped[-1]:
        report = None
        report = run(max_iter)
    report["dropped"], report["settled"] = dropped, settled
    return report


def _find(cam, t, x, X, alive, kf, pt, z, images, gap=2.0, step=2):
    """Points that were last tracked more than gap s before, found again: (keyframe, point, (u, v)) of every new observation.
    For every step-th keyframe k, the two earlier keyframes (every 2 step-th, at least gap before, within 1 m and 32 deg of viewing) that share most
    points expected in k's image: Lucas-Kanade from their image to k's, started at the projection, and back; then P3P in RANSAC on the points' positions,
    and only its inliers are taken, and only if they are 12 or more and half of the matches."""
    import cv2
    lk = dict(_lk(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    from ..frontend.vo import pnp_ransac
    T_WC = x["x"] @ cam.T_BC
    R_WC, C = T_WC[:, :3, :3], T_WC[:, :3, 3]
    axis, K = R_WC[:, :, 2], cam.K
    keep = alive[pt]
    kf, pt, u = kf[keep], pt[keep], z[keep, :2].astype(np.float32)
    last = np.zeros(len(X), int)
    np.maximum.at(last, pt, kf)
    first = np.searchsorted(kf, np.arange(len(t) + 1))           # kf is sorted: the observations of each keyframe
    image = functools.lru_cache(maxsize=64)(images)
    found = []                                                   # (k, points, pixels)
    for k in range(0, len(t), step):
        js = np.arange(0, k, 2 * step)
        js = js[(t[k] - t[js] >= gap) & (np.linalg.norm(C[js] - C[k], axis=1) <= 1.0) & (axis[js] @ axis[k] >= 0.85)]
        J = image(k) if len(js) else None
        if J is None:
            continue
        Y = (X - C[k]) @ R_WC[k]
        q = Y[:, :2] / np.maximum(Y[:, 2:], 0.1) * K.diagonal()[:2] + K[:2, 2]
        size = np.array(J.shape[::-1])
        open_ = (t[last] < t[k] - gap) & (Y[:, 2] > 0.3) & (q > 12).all(1) & (q < size - 12).all(1)
        candidates = []
        for j in js:
            o = np.arange(first[j], first[j + 1])
            o = o[open_[pt[o]]]
            a, b = X[pt[o]] - C[j], X[pt[o]] - C[k]
            la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
            o = o[((a * b).sum(1) > 0.94 * la * lb) & (la > 0.75 * lb) & (la < 1.33 * lb)]        # much the same view of the point
            if len(o) >= 15:
                candidates.append((j, o))
        for j, o in sorted(candidates, key=lambda c: -len(c[1]))[:2]:
            I = image(int(j))
            if I is None:
                continue
            at, guess = u[o][:, None], q[pt[o]].astype(np.float32)[:, None]
            to, s, _ = cv2.calcOpticalFlowPyrLK(I, J, at, guess.copy(), **lk)
            back, s2, _ = cv2.calcOpticalFlowPyrLK(J, I, to, at.copy(), **lk)
            g = (s[:, 0] == 1) & (s2[:, 0] == 1) & (np.linalg.norm((back - at)[:, 0], axis=1) < 0.5) & (np.linalg.norm((to - guess)[:, 0], axis=1) < 40)
            if g.sum() < 12:
                continue
            _, inliers = pnp_ransac(X[pt[o][g]], to[g, 0], K, 2.0, 200)
            if inliers.sum() >= max(12, 0.5 * g.sum()):
                found.append((np.full(inliers.sum(), k), pt[o][g][inliers], to[g, 0][inliers]))
    if not found:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2))
    k, i, q = (np.concatenate(a) for a in zip(*found))
    _, once = np.unique((k * len(X) + i)[::-1], return_index=True)            # found from both keyframes: the second's pixel
    once = len(k) - 1 - once
    new = ~np.isin(k[once] * len(X) + i[once], kf * len(X) + pt)              # a point that k tracks already stays as it was
    once = once[new]
    return k[once], i[once], q[once].astype(float)


def _smooth(frames, cam, states, imu, noises, prior_sig, images, max_iter):
    """smooth with one Noise for each keyframe: noises[k] is that of the IMU between keyframes k - 1 and k."""
    K = len(frames)
    if imu is None:
        raise ValueError("smooth: imu is (t, gyro, acc); a stereo-only run is not adjusted here")
    if K < 2 or len(states) != K:
        raise ValueError(f"smooth: {K} frames and {len(states)} states; it takes two keyframes or more and the state of each")
    if not all(np.isfinite(a).all() for s in states for a in s):
        raise ValueError("smooth: a state holds a NaN or an infinite value")
    check_input(frames, cam, imu)
    t = np.array([f[0] for f in frames], float)
    kf = np.repeat(np.arange(K), [len(f[1]) for f in frames])
    ids, pt = np.unique(np.concatenate([np.asarray(f[1], int) for f in frames]), return_inverse=True)
    z = np.concatenate([np.asarray(f[2], float).reshape(-1, 3) for f in frames])
    start = _Start(states[0], prior_sig)
    x = dict(x=np.tile(np.eye(4), (K, 1, 1)), s=np.array([np.r_[s.v, s.bg, s.ba] for s in states], float))
    x["x"][:, :3, :3], x["x"][:, :3, 3] = [s.R for s in states], [s.p for s in states]

    given = dict(x)

    def problem():
        """The points placed and the IMU preintegrated at the states x."""
        X = _place(cam, x, kf, pt, z, len(ids))
        alive = np.isfinite(X[:, 0])
        if not alive.any():
            raise ValueError("smooth: no track has a stereo match with 3 px of disparity, so no point can be placed")
        pims = [imu_between(*imu, t[k - 1], t[k], x["s"][k - 1, 3:6], x["s"][k - 1, 6:], noises[k]) for k in range(1, K)]
        return X, alive, _Imu(pims, noises[1:])

    def adjust(kf, pt, z, f_tol):
        report = _adjust(cam, x, X, alive, kf, pt, z, imu_factor, start, max_iter, f_tol)
        report["found"] = 0
        return report

    X, alive, imu_factor = problem()
    report = adjust(kf, pt, z, ARRIVED if images is None else ON_THE_WAY)
    if images is not None:
        report = None                                             # it holds the whole solve of the first pass: some 100 MB
        X, alive, imu_factor = problem()                          # every track again: placed better, some that did not fit now do
        alive &= ~_misfits(cam, x, X, kf, pt, z)
        k, i, q = _find(cam, t, x, X, alive, kf, pt, z, images)
        if len(k):
            order = np.argsort(np.r_[kf, k], kind="stable")
            kf2, pt2 = np.r_[kf, k][order], np.r_[pt, i][order]
            z2 = np.concatenate([z, np.c_[q, np.full(len(q), np.nan)]])[order]
            report = adjust(kf2, pt2, z2, ARRIVED)
            report["found"] = len(k)
        else:                                                     # nothing found: the same as without images, so from the start again
            x.update(given)
            X, alive, imu_factor = problem()
            report = adjust(kf, pt, z, ARRIVED)
    out = [State(T[:3, :3], T[:3, 3], *np.split(s, 3)) for T, s in zip(x["x"], x["s"])]
    return t, out, dict(zip(ids[alive].tolist(), X[alive])), report


def smooth(frames, cam, states, imu, noise=Noise(), prior_sig=None, images=None, max_iter=100):
    """Adjust a whole run at once. Returns times (K,), States (K,), the points {track id: (3,)} that fit, and a SolveReport.

    frames: [(t, track ids, z (m, 3))] as for run_window, t in seconds on the IMU's clock, z = (u_L, v_L, u_R) in px of the rectified left image, u_R NaN
    without a stereo match. A track id is one point for as long as it is tracked, and must not be used for another one later.
    states: the State of every keyframe (body in a z-up world), as run_window returns them; they are the start, and the first one is held with the
    standard deviations prior_sig, 15 numbers for (phi, p, v, b_g, b_a) in rad, m, m/s, rad/s, m/s^2 (default: those of run_window). A point that
    does not fit these states is dropped before the first solve, so states that are off by more than about two pixels lose points, and far off, all.
    imu: (t, gyro (n, 3) in rad/s, acc (n, 3) in m/s^2), as for run_window. The states returned are in the frame of states[0].
    images: images(k) returns the rectified left image (uint8) of frames[k], or None where there is none; it is asked for even k only, and may be asked
    again. With it, points that the tracker lost more than 2 s before are looked for again and the run is adjusted a second time (_find says how).
    None: no search, and images in which nothing is found give the same result.
    max_iter: the most accepted steps of one solve. One core does the solving. The cost grows faster than the length: V2_02 (117 s, 1174 keyframes) takes
    under a minute and about 0.7 GB, MH_01 (184 s, 1841 keyframes) a few minutes and about 2 GB.

    A point is placed from its stereo matches of 3 px of disparity or more; a track without one is left out. Points that do not fit (median error of
    the left pixel above 2.45 sigma, or behind the camera) are dropped before the solve, after 5 steps, and after each solve until a round drops at
    most one point in 1000, in at most 8 rounds. report is that of the last solve (converged says whether it arrived), with dropped (points per round, of
    the last adjustment), settled (False if the eighth round still dropped many) and found (observations that the search added).
    ValueError: fewer than two keyframes, a state missing or not finite, no imu, no point that can be placed, and what imu_between raises for the IMU.

        times, states = vio.run_window(frames, cam, x0, imu)
        times, states, points, report = vio.smooth(frames, cam, states, imu, images=lambda k: left[k])
    """
    sig = np.asarray(prior_sig if prior_sig is not None else [1e-3] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3, float)
    return _smooth(frames, cam, states, imu, [noise] * len(frames), sig, images, max_iter)
