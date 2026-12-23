"""Where is the camera, given a map? Match map points near their
predicted pixels, then minimise reprojection error."""

import numpy as np
from scipy.spatial import cKDTree
from .frontend import hamming, project
from .geometry import act, exp_se3, hat

HUBER = 2.8  # sqrt of the 95 % chi-square value for 3 numbers
GATE = 7.81  # that chi-square value itself


def whiten(r, sigma):
    """Residuals in units of their noise. A missing right column (nan)
    becomes a zero, so it pulls on nothing."""
    return np.where(np.isnan(r), 0.0, r) / sigma[:, None]


def huber_weight(e):
    """1 inside the kernel, HUBER / |e| outside. e (n, 3) whitened."""
    return np.minimum(
        1.0, HUBER / np.maximum(np.linalg.norm(e, axis=1), 1e-12)
    )


def pose_step(T_cw, X, z, sigma, K, b):
    """One Gauss-Newton step on the pose, T <- exp(d) T. Returns the new
    pose and the squared whitened errors before it."""
    p = act(T_cw, X)
    zhat, Jp = project(p, K, b)
    e = whiten(zhat - z, sigma)
    # how p moves with (rho, w), one 3x6 block per point
    dp = np.concatenate([np.tile(np.eye(3), (len(p), 1, 1)), -hat(p)], 2)
    J = Jp @ dp / sigma[:, None, None]
    J[np.isnan(z)] = 0
    w = huber_weight(e)
    H = np.einsum("n,nki,nkj->ij", w, J, J)
    g = np.einsum("n,nki,nk->i", w, J, e)
    d = np.linalg.solve(H + 1e-9 * np.eye(6), -g)
    return exp_se3(d) @ T_cw, (e**2).sum(1)


def solve_pose(T_cw, X, z, sigma, K, b, rounds=4, iters=5):
    """Pose from matches that contain errors: optimise, drop what does
    not fit, repeat. Returns T_cw and inliers."""
    good = np.ones(len(X), bool)
    for _ in range(rounds):
        for _ in range(iters):
            T_cw, _ = pose_step(T_cw, X[good], z[good], sigma[good], K, b)
        p = act(T_cw, X)
        front = p[:, 2] > 0.1
        e2 = np.full(len(X), np.inf)
        r = project(p[front], K, b)[0] - z[front]
        e2[front] = (whiten(r, sigma[front]) ** 2).sum(1)
        # a match dropped in one round may return in the next
        good = e2 < GATE
        if good.sum() < 10:
            break
    return T_cw, good


def match_projected(
    X, desc, frame, T_cw, K, b, shape, radius, max_hamming=60
):
    """Pairs (point, keypoint): each point's best descriptor among the 8
    keypoints nearest its predicted pixel."""
    p = act(T_cw, X)
    vis = np.flatnonzero(p[:, 2] > 0.1)
    zhat, _ = project(p[vis], K, b)
    uv = zhat[:, :2]
    inside = ((uv >= 0) & (uv < [shape[1], shape[0]])).all(1)
    vis, zhat = vis[inside], zhat[inside]
    if len(vis) == 0 or len(frame.uv) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    tree = cKDTree(frame.uv)
    dist, near = tree.query(zhat[:, :2], k=8, distance_upper_bound=radius)
    ok = np.isfinite(dist)  # the tree pads missing neighbours with index n
    cand = np.where(ok, near, 0)
    d = np.where(ok, hamming(desc[vis][:, None], frame.desc[cand]), 999)
    k = d.argmin(1)
    best, dbest = cand[np.arange(len(vis)), k], d[np.arange(len(vis)), k]
    order = np.argsort(dbest, kind="stable")
    order = order[dbest[order] < max_hamming]
    # one keypoint cannot be two points: keep the closest
    _, first = np.unique(best[order], return_index=True)
    keep = order[first]
    return vis[keep], best[keep]


def track(X, desc, frame, T_pred, K, b, shape):
    """Pose of a frame against map points. Returns T_cw, point indices,
    keypoint indices (inliers only)."""
    T = T_pred
    # wide while the prediction is poor, then narrow
    for radius in (25, 10):
        i, j = match_projected(X, desc, frame, T, K, b, shape, radius)
        if len(i) < 10:
            return T_pred, i[:0], j[:0]
        T, good = solve_pose(T, X[i], frame.z(j), frame.sigma[j], K, b)
    return T, i[good], j[good]
