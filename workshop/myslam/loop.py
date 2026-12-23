"""Recognise a place seen before, prove it with geometry, and spread the
correction over the trajectory."""

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from .data import rigid_fit
from .frontend import backproject, project
from .geometry import act, adjoint, inv, exp_se3, log_se3
from .tracking import GATE, solve_pose, whiten


class Places:
    """Bag of words over keyframes. The vocabulary is a random sample of
    descriptors from the first keyframes."""

    def __init__(self, n_words=4000, warmup=50, seed=0):
        self.n_words, self.warmup = n_words, warmup
        self.rng = np.random.default_rng(seed)
        self.words = None
        self.waiting = []
        self.vectors = []

    def _vector(self, desc):
        matches = cv2.BFMatcher(cv2.NORM_HAMMING).match(desc, self.words)
        w = [m.trainIdx for m in matches]
        v = np.bincount(w, minlength=self.n_words) * self.idf
        return v / max(np.linalg.norm(v), 1e-12)

    def add(self, desc):
        """Append a keyframe. Returns its similarity to every earlier
        keyframe, or None while warming up."""
        if self.words is None:
            self.waiting.append(desc)
            if len(self.waiting) < self.warmup:
                return None
            D = np.vstack(self.waiting)
            pick = self.rng.choice(len(D), self.n_words, replace=False)
            self.words = D[pick]
            self.idf = np.ones(self.n_words)
            present = sum(self._vector(d) > 0 for d in self.waiting)
            # a word seen everywhere tells nothing
            self.idf = np.log((1 + len(self.waiting)) / (1 + present))
            self.vectors = [self._vector(d) for d in self.waiting]
            return None
        v = self._vector(desc)
        s = np.array(self.vectors) @ v
        self.vectors.append(v)
        return s


def verify(old, new, K, b, rng, min_inliers=50, max_depth=40.0, tries=300):
    """Relative pose T_old_new from two stereo keyframes, or None. RANSAC
    on three 3D-3D pairs, scored in pixels."""
    least = K[0, 0] * b / max_depth  # disparity at max_depth
    a, c = (np.flatnonzero(f.uv[:, 0] - f.ur > least) for f in (old, new))
    if min(len(a), len(c)) < min_inliers:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(new.desc[c], old.desc[a], k=2)
    pairs = [m for m, n in pairs if m.distance < min(0.8 * n.distance, 60)]
    if len(pairs) < min_inliers // 2:
        return None
    i, j = c[[m.queryIdx for m in pairs]], a[[m.trainIdx for m in pairs]]
    P, Q = backproject(new.z(i), K, b), backproject(old.z(j), K, b)
    best, best_T = 0, None
    for _ in range(tries):
        s = rng.choice(len(P), 3, replace=False)
        R, t = rigid_fit(P[s], Q[s])
        p = P @ R.T + t
        ok = p[:, 2] > 0.1
        zhat, _ = project(np.where(ok[:, None], p, 1.0), K, b)
        e = whiten(zhat - old.z(j), 2 * old.sigma[j])
        n = int((ok & ((e**2).sum(1) < GATE)).sum())
        if n > best:
            best, best_T = n, (R, t)
    if best < min_inliers // 2:
        return None
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = best_T
    T, good = solve_pose(T, P, old.z(j), old.sigma[j], K, b)
    return T if good.sum() >= min_inliers // 2 else None


def pose_graph(T_wc, edges, iters=15):
    """Gauss-Newton on r = log(Z^-1 T_i^-1 T_j) for edges (i, j, Z,
    sigma6), T <- T exp(d), pose 0 held fixed."""
    T = T_wc.copy()
    n = len(T)
    I, J = (np.array([e[k] for e in edges]) for k in (0, 1))
    Zi = inv(np.array([e[2] for e in edges]))
    W = 1 / np.array([e[3] for e in edges])  # (m, 6)
    rows = np.arange(6 * len(edges)).reshape(-1, 6)

    def sparse(blocks, cols):
        r = np.repeat(rows[:, :, None], 6, 2)
        c = np.repeat((6 * cols[:, None] + np.arange(6))[:, None], 6, 1)
        return sp.csc_matrix(
            (blocks.ravel(), (r.ravel(), c.ravel())),
            shape=(6 * len(edges), 6 * n),
        )

    for _ in range(iters):
        r = log_se3(Zi @ inv(T[I]) @ T[J])
        # exact at r = 0, close enough for the small r of a loop
        JI = -adjoint(inv(T[J]) @ T[I]) * W[..., None]
        JJ = np.tile(np.eye(6), (len(edges), 1, 1)) * W[..., None]
        A = (sparse(JI, I) + sparse(JJ, J))[:, 6:]
        d = spsolve((A.T @ A).tocsc(), -A.T @ (r * W).ravel())
        d = np.r_[np.zeros(6), d].reshape(n, 6)
        T = T @ exp_se3(d)
        if np.abs(d).max() < 1e-6:
            break
    return T
