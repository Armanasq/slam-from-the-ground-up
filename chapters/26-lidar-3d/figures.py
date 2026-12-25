"""The drawings of chapter 26 that need no data. Usage: python chapters/26-lidar-3d/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import lie, lio, pose

R = Results(__file__)


def street_sweep():
    """One horizontal ring in a street with a side road, measured by a sensor that moves: as measured, and de-skewed both ways."""
    p = lio.deskew_cv(np.array([[10.0, 5, 0]]), np.array([0.9]), pose.make_T(lie.exp_so3([0, 0, 0.02]), [0.8, 0, 0]))
    np.testing.assert_allclose(p, [[10.27968, 5.07984, 0]], atol=1e-5)     # the point solved by hand in the text
    walls = np.array([[(-14, 6), (4, 6)], [(4, 6), (4, 13)], [(10, 13), (10, 6)], [(10, 6), (16, 6)], [(4, 13), (10, 13)],
                      [(-14, -5), (16, -5)], [(16, -5), (16, 6)], [(-14, -5), (-14, 6)]], float)
    v, w = np.array([1.5, 0, 0]), np.array([0, 0, np.radians(12)])           # motion over one sweep
    s = np.linspace(0, 1, 900, endpoint=False)
    a = np.pi + 2 * np.pi * s                                               # starts behind the car, counter-clockwise
    P = np.zeros((len(s), 3))
    for i, (f, b) in enumerate(zip(s - 0.5, a)):
        o, u = f * v[:2], (lie.exp_so3(f * w) @ [np.cos(b), np.sin(b), 0])[:2]
        e = walls[:, 1] - walls[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            D = u[0] * e[:, 1] - u[1] * e[:, 0]
            q = walls[:, 0] - o
            r, t = (q[:, 0] * e[:, 1] - q[:, 1] * e[:, 0]) / D, (q[:, 0] * u[1] - q[:, 1] * u[0]) / D
        r = r[(r > 0) & (t >= 0) & (t <= 1)].min()
        P[i, :2] = r * np.cos(b), r * np.sin(b)
    T = pose.make_T(lie.exp_so3(w), v)
    f, ax = plt.subplots(1, 3, figsize=(9.2, 3.5), sharey=True)
    for x, Q, c, name in ((ax[0], P, C[1], "as measured"), (ax[1], lio.deskew_cv(P, s, T), C[0], r"de-skewed, $\alpha = +1$"),
                          (ax[2], lio.deskew_cv(P, s, T, alpha=-1.0), C[3], r"wrong direction, $\alpha = -1$")):
        for g in walls:
            x.plot(*g.T, color=REF, lw=1)
        x.plot(*Q[:, :2].T, ".", color=c, ms=3)
        x.plot(0, 0, ">", color=REF, ms=7)
        x.set_aspect("equal"); x.set_xlim(-16, 17.5); x.set_ylim(-8, 14); x.set_title(name); x.set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    f.tight_layout()
    R.fig(f, "street-sweep")


def kernel_units():
    """The weight of eq-gm, and the form without the square, with the same residuals given in metres and in centimetres."""
    r = np.linspace(0, 1, 400)                                   # residual in m, association threshold 1 m
    k = 1 / 3
    without = lambda e, kt: (kt / (kt + e**2))**2
    f, ax = plt.subplots(figsize=(7, 3.6))
    for y, c, ls, name, x in ((lio.gm_weight(r, k), C[0], "-", "this chapter, in any unit", k),
                                  (without(r, k), C[1], "--", "without the square, in metres", np.sqrt(k)),
                                  (without(100 * r, 100 * k), C[2], "-.", "without the square, in centimetres", np.sqrt(100 * k) / 100)):
        ax.plot(r, y, color=c, ls=ls, label=name)
        assert abs(np.interp(x, r, y) - 0.25) < 1e-3                # a quarter at kappa, and at the root of kappa_t
        ax.plot(x, 0.25, "o", color=c, ms=6)
    ax.axhline(0.25, color="#666666", lw=0.8, ls=":"); ax.annotate("a quarter", (0.995, 0.262), ha="right", color="#666666")
    ax.set_xlabel("residual (m)"); ax.set_ylabel("weight"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.03); ax.legend(loc="upper right")
    R.fig(f, "kernel-units")


def about_what():
    """A turn of 5 degrees about the start of the drive and about the sensor, 100 m on."""
    t = np.array([500.0, 0, 0])
    assert abs(np.linalg.norm(lie.exp_so3(np.radians([0, 0, 1.0])) @ t - t) - 8.7) < 0.05     # 8.7 m per degree, as in the text
    f, ax = plt.subplots(figsize=(7.6, 3.6))
    c, Rz = np.array([100.0, 0, 0]), lie.exp_so3(np.radians([0, 0, 5.0]))
    scan = np.array([[-25, -8, 0], [30, -8, 0], [30, 8, 0], [12, 8, 0], [12, 16, 0], [6, 16, 0], [6, 8, 0], [-25, 8, 0], [-25, -8, 0]], float)
    for P, o, col, ls, name in ((scan + c, c, REF, "-", "scan and sensor, as guessed"), ((scan + c) @ Rz.T, Rz @ c, C[1], "--", "turned about the start"),
                                (scan @ Rz.T + c, c, C[0], "-.", "turned about the sensor")):
        ax.plot(*P[:, :2].T, color=col, ls=ls, label=name)
        ax.plot(*o[:2], "o", color=col, ms=7 if o is not c or col == REF else 0)
    arc = np.array([lie.exp_so3(np.radians([0, 0, a])) @ c for a in np.linspace(0, 5, 30)])
    ax.plot(*arc[:, :2].T, color="#666666", lw=1)
    for e in (c, Rz @ c):
        ax.plot([0, e[0]], [0, e[1]], color="#666666", lw=0.8, ls=":")
    ax.plot(0, 0, "+", color=REF, ms=12, mew=1.8)
    ax.annotate("start of\nthe drive", (0, 0), textcoords="offset points", xytext=(0, -32), ha="center", color=REF)
    ax.set_aspect("equal"); ax.set_xlim(-10, 140); ax.set_ylim(-18, 48); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(loc="upper left")
    R.fig(f, "about-what")


def off_the_manifold():
    """The prediction of eq-cv-predict in a loop: how far R is from a rotation, with three ways to run it."""
    def run(inverse, project, n):
        rng, last, delta, dev = np.random.default_rng(0), np.eye(4), np.eye(4), []
        for _ in range(n):
            xi = np.r_[rng.normal(0, 1e-3, 3), rng.normal(0, 1e-4, 3)]
            T = last @ delta
            if project:
                T = lio.apply_about(xi, T)
            else:
                T[:3, :3], T[:3, 3] = lie.exp_so3(xi[3:]) @ T[:3, :3], T[:3, 3] + xi[:3]
            delta, last = inverse(last) @ T, T
            dev.append(np.abs(T[:3, :3] @ T[:3, :3].T - np.eye(3)).max())
        return np.array(dev)
    f, ax = plt.subplots(figsize=(7, 3.8))
    for args, c, m, name, at, off in (((pose.inv_T, False), C[1], "s", "transpose as inverse", 26, (-8, 6)), ((np.linalg.inv, False), C[2], "^", "exact inverse", 56, (0, 9)),
                                      ((pose.inv_T, True), C[0], "o", "transpose, R projected after every update", 56, (0, -17))):
        n = 38 if c == C[1] else 60                                  # the first one has left SO(3) by then
        k, e = np.arange(1, n + 1), run(*args, n)
        shown = np.where(e > 0, e, np.nan)
        ax.semilogy(k, shown, color=c, marker=m, ms=3.5, lw=1.2)
        ax.annotate(name, (k[at], shown[at]), textcoords="offset points", xytext=off, ha="right", color=REF)
        if c == C[1]:
            g = np.exp(np.polyfit(k[10:33], np.log(e[10:33]), 1)[0])
            assert abs(g - (1 + np.sqrt(2))) < 0.05                       # the root solved in the text
    ax.set_xlabel("frame"); ax.set_ylabel(r"largest entry of $|R R^\top - I|$"); ax.set_ylim(1e-18, 3)
    R.fig(f, "off-the-manifold")


for draw in (street_sweep, kernel_units, about_what, off_the_manifold):
    draw()
