"""The drawings of chapter 29 that need no data. Usage: python chapters/29-dynamic-lifelong/figures.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ncx2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scratch                                                  # the simulated room of "Write it yourself"
from _common import C, REF, Results, plt
from slamfoundry import dynamic as dy
from slamfoundry import maps

R = Results(__file__)


def lost_vote():
    """RANSAC on points of which a share walks: whose motion wins, and the error that follows."""
    f, ax = plt.subplots(1, 2, figsize=(9.2, 3.9), width_ratios=(1, 1.15))
    P, Q, mover, Rt, t = scratch.pairs(0.3, 0.6, np.random.default_rng(1), n=40)
    flag = scratch.track(P, Q, np.random.default_rng(0))[2]
    static = P @ Rt.T + t                                         # where a static point must land
    for m, c, mk, name in ((~mover, C[0], "o", "background"), (mover, C[1], "s", "person")):
        ax[0].quiver(*P[m].T, *(4 * (Q - static)[m]).T, zorder=3, color=c, angles="xy", scale_units="xy", scale=1, width=0.005)
        ax[0].plot(*P[m].T, mk, color=c, ms=5, label=name)
    ax[0].plot(*P[flag].T, "o", mfc="none", color=REF, ms=11, mew=1.1, label="flagged as moving")
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)"); ax[0].set_xlim(-4.5, 5.8); ax[0].set_ylim(-4.5, 6.6)
    ax[0].legend(loc="upper left", ncol=2)
    s = np.linspace(0, 0.9, 19)
    for step, c, ls, m, name in ((0.3, C[1], "-", "s", "30 cm between the frames"), (0.03, C[2], "--", "^", "3 cm between the frames")):
        e = []
        for x in s:
            r = []
            for seed in range(15):
                rng = np.random.default_rng(seed)
                P, Q, _, Rt, t = scratch.pairs(step, x, rng)
                r.append(np.linalg.norm(scratch.track(P, Q, rng, 60)[1] - t))
            e.append(np.median(r))
        e = np.array(e) / step
        ax[1].plot(100 * s, e, color=c, ls=ls, marker=m, ms=4, label=name)
        if step == 0.3:
            assert e[s < 0.47].max() < 0.05 and abs(e[s > 0.55] - 1).max() < 0.05          # the majority wins, whole
    ax[1].axvline(50, color=REF, lw=1, ls=":")
    ax[1].set_xlabel("share of the points on the person (%)"); ax[1].set_ylabel("error of the camera's motion,\nin steps of the person")
    ax[1].set_ylim(-0.05, 1.42); ax[1].legend(loc="upper left", title="the person walks")
    f.tight_layout()
    R.fig(f, "lost-vote")


def blind_direction():
    """The keypoint of the hand example: the displacements in space that the test lets pass, without and with a depth residual."""
    K, z0 = dy.K_FR3, 2.0
    u0, T = np.array([[400.0, 300.0]]), np.eye(4)
    T[0, 3] = -0.05
    x0 = np.r_[(u0[0] - K[:2, 2]) / np.diag(K)[:2], 1]
    X1 = z0 * x0 + T[:3, 3]

    def d2(dx, dz):
        """Of a point that moves sideways by dx and along the viewing ray by dz in depth, seen without noise."""
        Y = X1 + dx[:, None] * [1, 0, 0] + dz[:, None] * x0
        u1 = Y[:, :2] / Y[:, 2:] * np.diag(K)[:2] + K[:2, 2]
        n = len(u1)
        d, _ = dy.mc_test(np.repeat(u0, n, 0), np.full(n, z0), np.ones(n), u1, np.ones(n), T, K)
        r, j = dy.mc_residual(np.repeat(u0, n, 0), np.full(n, z0), u1, T, K)
        s, r3, J = dy.DEPTH_C * z0**2, np.c_[r, dz], np.r_[j[0], 1.0]
        S = np.diag([2.0, 2.0, s**2]) + s**2 * np.outer(J, J)
        return d, np.einsum("ni,ij,nj->n", r3, np.linalg.inv(S), r3)
    far = d2(np.zeros(1), np.array([-0.30]))[0][0]
    assert abs(far - 2.8) < 0.05 and far < dy.chi2_threshold(0.01)                          # it passes, as worked out in the text
    g, h = np.meshgrid(np.linspace(-0.25, 0.25, 401), np.linspace(-0.6, 0.6, 601))
    a, b = (x.reshape(g.shape) for x in d2(g.ravel(), h.ravel()))
    f, ax = plt.subplots(figsize=(4.6, 6.2))
    ax.contourf(g, h, a, levels=[0, dy.chi2_threshold(0.01)], colors=[C[1]], alpha=0.35)
    ax.contour(g, h, a, levels=[dy.chi2_threshold(0.01)], colors=[C[1]], linewidths=1.8)
    ax.contour(g, h, b, levels=[dy.chi2_threshold(0.01, 3)], colors=[C[0]], linewidths=2.2)
    ax.annotate("", (0, 0), (0, -0.57), arrowprops=dict(arrowstyle="-|>", color=REF, lw=1, ls="--"))
    ax.annotate("viewing ray", (-0.03, -0.55), ha="right", color=REF)
    ax.annotate("passes the\npixel test", (0.055, 0.32), color=REF)
    ax.annotate("passes with a\ndepth residual too", (0.03, 0.02), xytext=(0.055, -0.13), color=REF)
    ax.plot(0, 0, "+", color=REF, ms=10, mew=1.6)
    ax.set_aspect("equal"); ax.set_xlabel("sideways step (m)"); ax.set_ylabel("step along the viewing ray, in depth (m)")
    f.tight_layout()
    R.fig(f, "blind-direction")


def step_and_gap():
    """Share of keypoints flagged against walking speed, for three gaps: 2 m away, still camera, sideways motion."""
    f, ax = plt.subplots(figsize=(7, 3.8))
    v, K, rng = np.linspace(0, 1.5, 200), dy.K_FR3, np.random.default_rng(0)
    lim = dy.chi2_threshold(0.01)
    for gap, c, ls, m in ((1, C[1], "-", "s"), (3, C[2], "--", "^"), (10, C[0], "-.", "o")):
        px = K[0, 0] * v * gap / 30 / 2
        ax.plot(v, 100 * ncx2.sf(lim, 2, np.maximum(px, 1e-9)**2 / 2), color=c, ls=ls, label=f"{gap} frame{'s' * (gap > 1)} apart")
        for w in (0, 0.3, 0.6, 0.9, 1.2):                          # the same by drawing keypoints and running the test
            n = 4000
            u0 = np.tile([400.0, 300.0], (n, 1))
            a, b = u0 + rng.normal(0, 1, (n, 2)), u0 + [K[0, 0] * w * gap / 30 / 2, 0] + rng.normal(0, 1, (n, 2))
            hit = 1 - dy.mc_test(a, np.full(n, 2.0), np.ones(n), b, np.ones(n), np.eye(4), K)[1].mean()
            assert abs(hit - ncx2.sf(lim, 2, max(K[0, 0] * w * gap / 60, 1e-9)**2 / 2)) < 0.03
            ax.plot(w, 100 * hit, m, color=c, ms=5)
    ax.set_xlabel("walking speed across the view (m/s)"); ax.set_ylabel("keypoints flagged (%)"); ax.set_ylim(-2, 104); ax.set_xlim(-0.02, 1.5)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42))
    R.fig(f, "step-and-gap")


def two_visits():
    """The room of "Write it yourself" on two visits, and the four states of every voxel that is occupied in one of them."""
    rng, v = np.random.default_rng(0), 0.1
    A = [(2.0, 1.5, 0.35), (-2.5, 1.2, 0.35), (-3.6, 2.4, 0.3)]     # a chair, a bin, a plant
    B = [(2.0, -2.0, 0.35), (-1.35, 0.55, 0.45), (-2.5, 1.2, 0.35), (-3.6, 2.4, 0.3)]     # the chair moved, a new cupboard hides the others
    M = []
    for objects, at in ((A, (0.0, 0.0)), (B, (0.2, -0.1))):
        m = maps.OccupancyMap(v)
        for a in np.radians(np.arange(0, 5, 0.25)):
            P = scratch.points((*at, a), scratch.scan((*at, a), objects, rng)[0])
            m.integrate(*maps.scan_update(np.r_[at, 0.05], np.c_[P, np.full(len(P), 0.05)], v))
        M.append(m)
    D = dy.difference(*M, l_free=-1.2)
    f, ax = plt.subplots(1, 3, figsize=(9.4, 3.3), sharey=True)
    for a, m, at, name in ((ax[0], M[0], (0, 0), "first visit"), (ax[1], M[1], (0.2, -0.1), "second visit")):
        I = np.full((90, 110), 0.55)                              # grey: never observed
        for k, g in ((m.free(), 0.93), (m.occupied(), 0.0)):
            i = maps.unpack(k)
            I[i[:, 1] + 45, i[:, 0] + 55] = g
        a.imshow(I, cmap="gray", vmin=0, vmax=1, origin="lower", extent=(-5.5, 5.5, -4.5, 4.5))
        a.plot(*at, "o", color=C[1], ms=6); a.set_title(name); a.grid(False)
    for key, c, m, name in (("persistent", "#9a9a9a", "s", "persistent"), ("unconfirmed_A", C[3], "D", "unconfirmed"), ("disappeared", C[0], "v", "disappeared"), ("appeared", C[1], "^", "appeared")):
        x = maps.centres(D[key], v)
        ax[2].plot(x[:, 0], x[:, 1], m, color=c, ms=2.6, label=name)
    chair = lambda k, c: (np.hypot(*(maps.centres(D[k], v)[:, :2] - c).T) < 0.55).sum()
    assert chair("disappeared", (2.0, 1.5)) > 5 and chair("appeared", (2.0, -2.0)) > 5              # the chair that was moved
    assert chair("unconfirmed_A", (-2.5, 1.2)) > 5 and chair("disappeared", (-2.5, 1.2)) == 0       # the bin behind the cupboard
    for a, x, y, name in ((ax[0], 2.3, 1.0, "chair"), (ax[0], -2.6, 0.2, "bin"), (ax[1], 2.3, -1.6, "chair"), (ax[1], -1.7, -0.6, "cupboard")):
        a.annotate(name, (x, y), color=REF, ha="left" if x > 0 else "center")
    ax[2].set_title("difference"); ax[2].set_aspect("equal"); ax[2].grid(False)
    for a in ax:
        a.set_xlabel("x (m)"); a.set_xlim(-5.5, 5.5); a.set_ylim(-4.5, 4.5)
    ax[0].set_ylabel("y (m)")
    f.legend(*ax[2].get_legend_handles_labels(), loc="lower center", ncol=4, markerscale=2.2, bbox_to_anchor=(0.5, -0.06))
    f.tight_layout()
    R.fig(f, "two-visits")


for draw in (lost_vote, blind_direction, step_and_gap, two_visits):
    draw()
