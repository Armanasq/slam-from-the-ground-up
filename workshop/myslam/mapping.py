"""The map (keyframes, points, observations) and the bundle adjustment
that keeps it consistent."""

import numpy as np
import scipy.sparse as sp
from .frontend import backproject, project
from .geometry import act, exp_se3, hat, inv
from .tracking import GATE, huber_weight, whiten


class Map:
    """Arrays, not objects: point p is row p of X; observation k says
    keyframe kf[k] measured point pt[k] at z[k]."""

    def __init__(self, K, b):
        self.K, self.b = K, b
        self.T_cw = []  # one pose per keyframe
        self.frames = []  # the Frame of each keyframe
        self.X = np.zeros((0, 3))  # points in the world
        self.desc = np.zeros((0, 32), np.uint8)
        self.home = np.zeros(0, int)  # keyframe that created each point
        self.kf, self.pt = np.zeros(0, int), np.zeros(0, int)
        self.z, self.sigma = np.zeros((0, 3)), np.zeros(0)

    def observe(self, k, points, keypoints):
        f = self.frames[k]
        self.kf = np.r_[self.kf, np.full(len(points), k)]
        self.pt = np.r_[self.pt, points]
        self.z = np.vstack([self.z, f.z(keypoints)])
        self.sigma = np.r_[self.sigma, f.sigma[keypoints]]

    def add_keyframe(self, T_cw, frame, points, keypoints, max_depth):
        """Store the frame, its matches to known points, and new points
        for the unmatched keypoints that have depth."""
        k = len(self.T_cw)
        self.T_cw.append(T_cw)
        self.frames.append(frame)
        self.observe(k, points, keypoints)
        free = ~np.isnan(frame.ur)
        free[keypoints] = False
        new = np.flatnonzero(free)
        p = backproject(frame.z(new), self.K, self.b)
        near = p[:, 2] < max_depth
        new, p = new[near], p[near]
        ids = np.arange(len(self.X), len(self.X) + len(new))
        self.X = np.vstack([self.X, act(inv(T_cw), p)])
        self.desc = np.vstack([self.desc, frame.desc[new]])
        self.home = np.r_[self.home, np.full(len(new), k)]
        self.observe(k, ids, new)
        return k

    def local_points(self, last=20):
        """Points seen by the most recent keyframes."""
        recent = self.kf >= len(self.T_cw) - last
        return np.unique(self.pt[recent])


def block_diag(B):
    """Sparse block-diagonal matrix from blocks (n, r, c)."""
    n = len(B)
    return sp.bsr_matrix(
        (B, np.arange(n), np.arange(n + 1)),
        shape=(n * B.shape[1], n * B.shape[2]),
    )


def bundle_adjust(T, X, ci, pi, z, sigma, K, b, fixed, iters=8):
    """Levenberg-Marquardt over poses T (c, 4, 4) and points X (m, 3),
    with the points eliminated (Schur complement). Observation k: camera
    ci[k] measured point pi[k] at z[k]. fixed (c,) bool holds poses
    still."""
    C, P = len(T), len(X)
    free = np.flatnonzero(np.repeat(~fixed, 6))
    missing = np.isnan(z)

    def errors(T, X):
        p = act(T[ci], X[pi])
        zhat, Jp = project(p, K, b)
        e = whiten(zhat - z, sigma)
        n = np.linalg.norm(e, axis=1)
        # Huber cost
        rho = np.where(n < 2.8, n**2, 2 * 2.8 * n - 2.8**2)
        # a point behind a camera is never an improvement
        return p, e, Jp, np.where(p[:, 2] > 0.1, rho, 1e6).sum()

    p, e, Jp, cost = errors(T, X)
    mu = 1e-4
    for _ in range(iters):
        w = huber_weight(e)[:, None, None]
        Jp = Jp / sigma[:, None, None]
        Jp[missing] = 0
        # (k, 3, 6) by the pose
        A = Jp @ np.concatenate(
            [np.tile(np.eye(3), (len(p), 1, 1)), -hat(p)], 2
        )
        B = Jp @ T[ci][:, :3, :3]  # (k, 3, 3) by the point
        At, Bt = np.swapaxes(A, 1, 2) * w, np.swapaxes(B, 1, 2) * w
        U, V = np.zeros((C, 6, 6)), np.zeros((P, 3, 3))
        gc, gp = np.zeros((C, 6)), np.zeros((P, 3))
        np.add.at(U, ci, At @ A)
        np.add.at(V, pi, Bt @ B)
        np.add.at(gc, ci, (At @ e[..., None])[..., 0])
        np.add.at(gp, pi, (Bt @ e[..., None])[..., 0])
        order = np.lexsort((pi, ci))
        starts = np.r_[0, np.cumsum(np.bincount(ci, minlength=C))]
        blocks = ((At @ B)[order], pi[order], starts)
        W = sp.bsr_matrix(blocks, shape=(6 * C, 3 * P))
        for _ in range(6):  # raise the damping until a step lowers the cost
            Ud = U + mu * U * np.eye(6) + 1e-9 * np.eye(6)
            Vinv = np.linalg.inv(V + mu * V * np.eye(3) + 1e-9 * np.eye(3))
            Y = W @ block_diag(Vinv)
            S = (block_diag(Ud) - Y @ W.T).toarray()[np.ix_(free, free)]
            rhs = (-gc.ravel() + Y @ gp.ravel())[free]
            dc = np.zeros(6 * C)
            dc[free] = np.linalg.solve(S, rhs)
            dp = (Vinv @ (-gp.ravel() - W.T @ dc).reshape(P, 3, 1))[..., 0]
            T_new, X_new = exp_se3(dc.reshape(C, 6)) @ T, X + dp
            p_new, e_new, Jp_new, cost_new = errors(T_new, X_new)
            if cost_new < cost:
                break
            mu *= 10
        else:
            return T, X, (e**2).sum(1)
        done = cost - cost_new < 1e-4 * cost
        T, X, p, e, Jp, cost = T_new, X_new, p_new, e_new, Jp_new, cost_new
        mu = max(mu / 10, 1e-9)
        if done:
            break
    return T, X, (e**2).sum(1)


def local_ba(m, window=10):
    """Adjust the last `window` keyframes and the points they see. Older
    keyframes that see them are held fixed."""
    first = max(0, len(m.T_cw) - window)
    active = np.zeros(len(m.X), bool)
    active[m.pt[m.kf >= first]] = True
    use = np.flatnonzero(active[m.pt] & (m.kf >= first - 3 * window))
    seen = np.bincount(m.pt[use], minlength=len(m.X))
    # one view says nothing that is not already in the point
    use = use[seen[m.pt[use]] >= 2]
    if len(use) == 0:
        return
    cams, ci = np.unique(m.kf[use], return_inverse=True)
    pts, pi = np.unique(m.pt[use], return_inverse=True)
    fixed = cams < first
    if not fixed.any():
        fixed[0] = True  # something must hold the world still
    T, X, e2 = bundle_adjust(
        np.array([m.T_cw[c] for c in cams]),
        m.X[pts],
        ci,
        pi,
        m.z[use],
        m.sigma[use],
        m.K,
        m.b,
        fixed,
    )
    for c, Tc in zip(cams, T):
        m.T_cw[c] = Tc
    m.X[pts] = X
    keep = np.ones(len(m.kf), bool)
    # observations that still disagree were wrong matches
    keep[use[e2 > GATE]] = False
    m.kf, m.pt, m.z, m.sigma = (
        m.kf[keep],
        m.pt[keep],
        m.z[keep],
        m.sigma[keep],
    )
