"""The drawings of chapter 22 that need no data. Usage: python chapters/22-continuous-time/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import lie, spline

R = Results(__file__)
GREY = "#666666"


def rows_with_their_own_pose():
    """A window front seen by a camera that reads its rows one after the other while it turns."""
    f0, W, H, read = 458.654, 752, 480, 0.030
    xs, ys = np.linspace(-3.2, 3.2, 9), np.linspace(-1.8, 1.8, 6)
    s = np.linspace(0, 1, 60)
    lines = [np.c_[np.full(60, x), ys[0] + s * np.ptp(ys), np.full(60, 4.6)] for x in xs]
    lines += [np.c_[xs[0] + s * np.ptp(xs), np.full(60, y), np.full(60, 4.6)] for y in ys]

    def image(P, yaw):
        """Pixels of P when row v is read at time read * v / H: the row decides the pose, the pose the row."""
        v = np.full(len(P), H / 2.0)
        for _ in range(30):
            q = np.einsum("nji,nj->ni", lie.exp_so3(np.c_[0 * v, yaw(read * v / H), 0 * v]), P)
            v = f0 * q[:, 1] / q[:, 2] + H / 2
        return f0 * q[:, 0] / q[:, 2] + W / 2, v

    f, ax = plt.subplots(1, 3, figsize=(9.0, 2.6), sharey=True)
    for a, (title, yaw) in zip(ax, (("at rest", lambda t: 0 * t), ("steady pan, 2 rad/s", lambda t: 2.0 * (t - read / 2)),
                                    ("vibration, 60 Hz", lambda t: 0.02 * np.sin(2 * np.pi * 60 * t)))):
        for P in lines:
            u, v = image(P, yaw)
            k = (u > 0) & (u < W)
            a.plot(np.where(k, u, np.nan), v, color=C[0], lw=1.2)
        a.set_xlim(0, W); a.set_ylim(H, 0); a.set_aspect("equal"); a.grid(False); a.set_title(title); a.set_xlabel("u (px)"); a.set_xticks([0, 250, 500, 750])
    ax[0].set_ylabel("v (px)")
    top, low = image(np.array([[0, -1.8, 4.6], [0, 1.8, 4.6]]), lambda t: 2.0 * (t - read / 2))
    slope = (top[0] - top[1]) / (low[1] - low[0])                   # f w / (rows per second), for a small turn
    assert abs(slope / (f0 * 2.0 * read / H) - 1) < 0.02
    f.tight_layout()
    R.fig(f, "rows-with-their-own-pose")


def one_point_moves():
    """A planar cubic B-spline, and the same with one control point moved."""
    P = np.array([[0, 0], [1, 1.3], [2.2, 1.5], [3.1, 0.2], [4.3, 0.0], [5.2, 1.2], [6.4, 1.6], [7.4, 0.4], [8.5, 0.2], [9.4, 1.2]])
    Q = P.copy(); Q[4] += [0.2, -1.5]
    n = len(P) - 3
    xy = lambda A, t: spline.r3_eval(np.c_[A, 0 * A[:, :1]], 0, 1.0, t)[0][:, :2]
    t = np.linspace(0, n - 1e-9, 1401)
    p, q = xy(P, t), xy(Q, t)
    moved = np.linalg.norm(p - q, axis=1) > 1e-12
    assert np.isclose(np.ptp(t[moved]), 4, atol=0.02)               # a cubic: four segments and no more
    f, ax = plt.subplots(figsize=(8.0, 3.4))
    ax.plot(*P.T, "o--", color=GREY, lw=0.8, ms=5)
    ax.plot(*Q[3:6].T, "--", color=C[1], lw=0.8)
    ax.plot(*q[moved].T, color=C[1], lw=2.4); ax.plot(*p.T, color=C[0], lw=2.4)
    k = np.arange(n + 1.0); k[-1] -= 1e-9
    ax.plot(*xy(P, k).T, "|", color=REF, ms=11, mew=1.6)
    ax.annotate("", Q[4], P[4], arrowprops=dict(arrowstyle="-|>", color=REF, lw=1.4, shrinkA=5, shrinkB=5))
    ax.plot(*Q[4], "o", color=C[1], ms=6)
    ax.annotate("one control point moved", Q[4], textcoords="offset points", xytext=(10, -4), color=REF)
    ax.annotate("control points", P[2], textcoords="offset points", xytext=(8, 5), color=REF)
    ax.annotate("knots", xy(P, k[-1:])[0], textcoords="offset points", xytext=(4, 13), ha="right", color=REF)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_ylim(-1.9, 2.2)
    R.fig(f, "one-point-moves")


def order_and_derivatives():
    """The hand example's kind of curve with orders 3 and 4: position, rate and acceleration over seven segments."""
    x = np.array([0, 0.1, 0.3, 0.6, 0.7, 0.6, 0.65, 0.9, 1.3, 1.5])[:, None] * [1, 0, 0]
    p, v, a = spline.r3_eval(x[:4], 0, 0.1, np.array([0.03]))
    assert np.allclose([p[0, 0], v[0, 0], a[0, 0]], [0.1661667, 1.8, 10], atol=1e-6)      # by hand in the text
    f, ax = plt.subplots(1, 3, figsize=(9.0, 3.0))
    for k, c, ls in ((3, C[1], "--"), (4, C[0], "-")):
        for seg in range(6 if k == 4 else 7):
            t = seg * 0.1 + np.linspace(1e-9, 0.1 - 1e-9, 40)
            y = spline.r3_eval(x[:9], 0, 0.1, t, k)
            shift = 0 if k == 4 else -0.05                          # so that each control point counts most at the same time
            for a_, z in zip(ax, y):
                a_.plot(t + shift, z[:, 0], color=c, ls=ls, label=f"order {k}" if seg == 0 else None)
    for a_, name in zip(ax, ("position (m)", "velocity (m/s)", "acceleration (m/s²)")):
        a_.set_xlabel("time (s)"); a_.set_ylabel(name)
    ax[0].legend(loc="upper left")
    f.tight_layout()
    R.fig(f, "order-and-derivatives")


def prior_between_the_poses():
    """Five measured positions and what two priors make of the time in between: white noise on velocity, and on acceleration."""
    tm, y, sd = np.array([0, 1.0, 2.0, 5.0, 6.0]), np.array([0, 0.9, 1.5, 1.2, 0.4]), 0.02
    t = np.linspace(0, 6.6, 331)

    def walk(a, b):
        return 0.05 * np.minimum.outer(a, b) + 1e4

    def velocity(a, b):
        m, M = np.minimum.outer(a, b), np.maximum.outer(a, b)
        return 0.05 * (m**2 * M / 2 - m**3 / 6) + 1e2 * (1 + np.multiply.outer(a, b))     # the integral of a random walk, any start

    f, ax = plt.subplots(figsize=(8.0, 3.6))
    for kern, c, ls, name in ((walk, C[1], "--", "white noise on the velocity"), (velocity, C[0], "-", "white noise on the acceleration")):
        G = np.linalg.solve(kern(tm, tm) + sd**2 * np.eye(5), kern(tm, t)).T
        m, s = G @ y, np.sqrt(np.maximum(np.diag(kern(t, t)) - np.einsum("ij,ji->i", G, kern(tm, t)), 0))
        ax.fill_between(t, m - 2 * s, m + 2 * s, color=c, alpha=0.18, lw=0)
        ax.plot(t, m, color=c, ls=ls, lw=2, label=name)
        if kern is walk:                                            # known: a random walk interpolates on a straight line
            chord = np.interp(t[(t > 2) & (t < 5)], [2, 5], [np.interp(2, t, m), np.interp(5, t, m)])
            assert np.abs(m[(t > 2) & (t < 5)] - chord).max() < 1e-6
    ax.plot(tm, y, "o", color=REF, ms=6, zorder=5, label="measured positions")
    ax.set_xlabel("time (s)"); ax.set_ylabel("position (m)"); ax.set_ylim(-0.95, 2.1); ax.legend(loc="lower left")
    R.fig(f, "prior-between-the-poses")


for draw in (rows_with_their_own_pose, one_point_moves, order_and_derivatives, prior_between_the_poses):
    draw()
