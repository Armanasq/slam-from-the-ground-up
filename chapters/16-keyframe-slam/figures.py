"""The drawings of chapter 16 that need no data. Usage: python chapters/16-keyframe-slam/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import lie, system

R = Results(__file__)
GREY = "#666666"


def pose(x, y, yaw):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = lie.exp_so3(np.array([0, 0, yaw])), (x, y, 0)
    return T


def lap(n=34, per_lap=30, r=25.0, m=1000):
    """Keyframes on a round route that runs a few keyframes into its second lap, and what each of them sees.
    A point that has been out of view for ten keyframes is mapped again under a new number, as this chapter's system does."""
    rng = np.random.default_rng(0)
    a = 2 * np.pi * np.arange(n) / per_lap
    T = np.array([pose(r * np.sin(t), r * (1 - np.cos(t)), t) for t in a])
    t, rad = rng.uniform(0, 2 * np.pi, m), r + np.where(rng.random(m) < 0.5, -1, 1) * rng.uniform(3, 9, m)
    P = np.c_[rad * np.sin(t), r - rad * np.cos(t), rng.uniform(-2, 3, m), np.ones(m)]
    kf, pt, last, number, fresh = [], [], np.full(m, -99), np.arange(m), m
    for k in range(n):
        q = P @ np.linalg.inv(T[k]).T
        d = np.hypot(q[:, 0], q[:, 1])
        for p in np.flatnonzero((d < 30) & (d > 2) & (np.abs(np.arctan2(q[:, 1], q[:, 0])) < np.radians(55))):
            if k - last[p] > 10 and last[p] >= 0:
                number[p] = fresh; fresh += 1
            last[p] = k
            kf.append(k); pt.append(number[p])
    return T, P, system.covisibility(np.array(kf), np.array(pt), n, fresh)


def graphs():
    """The covisibility graph and the essential graph of the same keyframes."""
    sees = (range(1, 7), range(4, 10), range(6, 11))
    H = system.covisibility(np.concatenate([[k] * len(v) for k, v in enumerate(sees)]), np.concatenate([list(v) for v in sees]), 3, 11).toarray()
    assert (H[0, 1], H[0, 2], H[1, 2]) == (3, 1, 4)                     # counted by hand in the text
    T, P, W = lap()
    n = len(T)
    parent = [-1] + [int(np.argmax(W[k, :k].toarray())) for k in range(1, n)]
    on = np.ones(n, bool)
    f, ax = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
    full = system.essential_edges(W, parent, on, 15)
    tree, ess = system.essential_edges(W, parent, on, np.inf), system.essential_edges(W, parent, on, 100)
    assert len(tree) == n - 1                                           # a spanning tree
    xy = T[:, :2, 3] * np.where(np.arange(n) >= 30, 1.12, 1)[:, None] - np.where(np.arange(n) >= 30, 0.12, 0)[:, None] * [0, 25]
    for a, E, name in zip(ax, (full, ess, tree), ("15 shared points or more", "100 or more, tree and loop", "tree and loop only")):
        for i, j in E:
            a.plot(*xy[[i, j]].T, color=C[0], lw=0.5 + W[i, j] / 250, zorder=1)
        if a is not ax[0]:
            a.plot(*xy[[0, 30]].T, color=C[1], lw=2.4, ls="--", zorder=3)
            a.annotate("loop", xy[[0, 30]].mean(0), textcoords="offset points", xytext=(-30, -9), color=REF)
        a.plot(*xy.T, "o", color=REF, ms=3.4, zorder=4)
        a.set_title(f"{name}\n{len(E) + (a is not ax[0])} edges"); a.set_aspect("equal"); a.set_xlabel("x (m)"); a.set_ylim(-7, 54); a.set_xlim(-29, 32)
    ax[0].set_ylabel("y (m)")
    f.tight_layout()
    R.fig(f, "graph-kinds")
    return T, W, ess


def correction(T, W, ess):
    """One loop correction in its steps: the drifted map, the rigid move of keyframe k and its neighbours, the pose graph."""
    n, k = len(T), len(T) - 1
    E = [T[0]]
    for i in range(n - 1):                                              # odometry that turns 0.8 degrees too little per keyframe
        E.append(E[-1] @ np.linalg.inv(T[i]) @ T[i + 1] @ pose(0, 0, np.radians(-0.8)))
    E = np.array(E)
    near = [i for i in range(n) if W[k, i] >= 15]
    Tk = E[3] @ np.linalg.inv(T[3]) @ T[k]                              # what the first pass says about keyframe k
    X0 = E.copy()
    for i in near + [k]:
        X0[i] = Tk @ np.linalg.inv(E[k]) @ E[i]
    X, _ = system.correct_loop(E, E, ess, [(3, k, np.linalg.inv(E[3]) @ Tk)], 3, near, Tk, k)
    f, ax = plt.subplots(1, 3, figsize=(9, 3.5), sharey=True)
    for a, Y, name in zip(ax, (E, X0, X), ("before", "1. move k and its neighbours", "2. spread it over the graph")):
        a.plot(*T[:, :2, 3].T, color="#bbbbbb", lw=3.5, zorder=0)
        a.plot(*Y[:, :2, 3].T, color=C[0], marker="o", ms=3.5, lw=1.3)
        m = np.array(near + [k])
        a.plot(*Y[m, :2, 3].T, "o", color=C[1], ms=5.5)
        a.plot(*Y[3, :2, 3], "s", mfc="white", mec=REF, ms=8, mew=1.6)
        a.set_title(name); a.set_aspect("equal"); a.set_xlabel("x (m)"); a.set_xlim(-33, 33); a.set_ylim(-14, 58)
    e = lambda Y: np.linalg.norm(Y[:, :2, 3] - T[:, :2, 3])
    assert e(X) < 0.6 * e(E)                                            # the last panel is nearer to the truth than the first
    ax[0].set_ylabel("y (m)")
    f.tight_layout()
    R.fig(f, "correction-steps")


def votes():
    """The four keyframes solved by hand, with the loop edge counted once, three times and ten times."""
    line = np.array([pose(x, 0, 0) for x in (0.0, 10, 20, 30)])
    T3 = pose(28.0, 0, 0)
    f, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot([0, 3], [-2, -2], color=REF, ls=":", lw=1.4); ax.annotate("what the loop measured for keyframe 3", (0.02, -2), textcoords="offset points", xytext=(0, -14), color=REF)
    ax.plot([0, 1, 2, 3], [0, 0, -2, -2], color=GREY, lw=1, ls="-", marker="x", ms=7, mew=1.6); ax.annotate("the start:\n2 and 3 moved", (1.42, -0.35), textcoords="offset points", xytext=(4, 0), color=REF)
    for w, c, ls, m in ((1, C[0], "-", "o"), (3, C[1], "--", "s"), (10, C[2], "-.", "^")):
        X, _ = system.correct_loop(line, line, [(0, 1), (1, 2), (2, 3)], [(0, 3, T3)] * w, 0, [2], T3, 3)
        d = X[:, 0, 3] - [0, 10, 20, 30]
        assert np.allclose(d, -2 * w / (1 + 3 * w) * np.arange(4), atol=1e-6)     # w = 1 is 9.5, 19, 28.5 m, solved by hand in the text
        ax.plot(range(4), d, color=c, ls=ls, marker=m, ms=6)
        ax.annotate(f"{w} vote" + "s" * (w > 1), (3, d[3]), textcoords="offset points", xytext=(9, {1: -3, 3: -1, 10: -5}[w]), color=REF)
    ax.set_xticks(range(4), [f"keyframe {k}" for k in range(4)]); ax.set_ylabel("moved by (m)"); ax.set_xlim(-0.1, 3.5); ax.set_ylim(-2.3, 0.12)
    R.fig(f, "loop-votes")


def descriptors():
    """A map point whose look changes a little from keyframe to keyframe, and how well a return to the first view still matches."""
    rng = np.random.default_rng(1)
    n, m, p = 40, 400, 0.012
    bits = np.zeros((n, m, 256), np.uint8)
    bits[0] = rng.integers(0, 2, (m, 256))
    for k in range(1, n):
        bits[k] = bits[k - 1] ^ (rng.random((m, 256)) < p)
    back = bits[0] ^ (rng.random((m, 256)) < p)                         # the camera returns to the first view
    D = np.packbits(bits, axis=2)
    dist = lambda d: np.array([np.unpackbits(d[i] ^ np.packbits(back[i])).sum() for i in range(m)]).mean()
    ks = np.r_[1:n:3]
    newest = [dist(D[k]) for k in ks]
    walk = 128 * (1 - (1 - 2 * p)**(ks + 1))
    assert np.allclose(newest, walk, rtol=0.08)                         # bits flipped at random: 128 (1 - (1 - 2p)^k)
    kept = []
    for k in ks:
        S = D[:k + 1].transpose(1, 0, 2).reshape(-1, 32)
        kept.append(dist(S[system.distinctive(S, np.repeat(np.arange(m), k + 1))]))
    f, ax = plt.subplots(figsize=(6.4, 3.4))
    for y, c, ls, mk, name, xy in ((newest, C[1], "--", "s", "the newest descriptor", (14, 58)), (kept, C[0], "-", "o", "the most typical one", (29, 26)),
                                   ([dist(D[0])] * len(ks), GREY, ":", None, "the first one", (27, 7))):
        ax.plot(ks, y, color=c, ls=ls, marker=mk, ms=5); ax.annotate(name, xy, color=REF, ha="center")
    ax.set_xlabel("keyframes that saw the point since"); ax.set_ylabel("bits that differ, of 256"); ax.set_ylim(0, 85); ax.set_xlim(0, 39)
    R.fig(f, "point-descriptor")


correction(*graphs())
votes()
descriptors()
