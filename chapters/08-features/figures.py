"""The drawings of chapter 08 that need no data. Usage: python chapters/08-features/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import features as ft

R = Results(__file__)


def smooth(d, w=1.2):
    """0 to 1 across a border at signed distance d (px), softened as a lens does it."""
    return 1 / (1 + np.exp(-d / w * 2))


def window_slides():
    """E(Delta), the squared change of a window that slides over a flat patch, an edge and a corner."""
    def scene(name, x, y):
        a, b = x * np.cos(0.4) + y * np.sin(0.4), -x * np.sin(0.4) + y * np.cos(0.4)     # everything is turned by 0.4 rad
        ripple = 3 * np.sin(0.9 * x + 0.3 * y) + 3 * np.sin(0.8 * y - 0.35 * x)          # faint texture of paint or paper
        return ripple + {"flat": 120, "edge": 60 + 120 * smooth(a), "corner": 60 + 120 * smooth(a) * smooth(b)}[name]

    h, s, t = 5, np.arange(-5, 5.01, 0.25), np.linspace(0, 2 * np.pi, 200)
    y, x = np.mgrid[-h:h + 1, -h:h + 1].astype(float)
    f, ax = plt.subplots(1, 3, figsize=(8.6, 4.0), sharey=True)
    f.subplots_adjust(left=0.07, right=0.99, bottom=0.12, top=0.72, wspace=0.12)
    for a, name in zip(ax, ("flat", "edge", "corner")):
        W = scene(name, x, y)
        E = np.array([[np.sqrt(((scene(name, x + u, y + v) - W)**2).mean()) for u in s] for v in s])
        a.contourf(s, s, E, levels=np.arange(0, 100, 10), cmap="Blues", vmin=-5, vmax=110)
        cs = a.contour(s, s, E, levels=np.arange(10, 100, 10), colors=C[0], linewidths=0.8)
        a.clabel(cs, levels=cs.levels[1::2], fontsize=8, colors=REF)
        gy, gx = np.gradient(scene(name, *np.meshgrid(np.arange(-h - 1.0, h + 2), np.arange(-h - 1.0, h + 2))))
        g = np.stack([q[1:-1, 1:-1].ravel() for q in (gx, gy)])
        lam, V = np.linalg.eigh(g @ g.T / x.size)
        el = V @ (10 / np.sqrt(lam) * np.stack([np.cos(t), np.sin(t)]).T).T              # Delta^T M Delta = 10^2 per pixel
        a.plot(*el, color=C[1], ls="--", lw=1.8)
        a.set_aspect("equal"); a.set_xlim(-5, 5); a.set_ylim(5, -5); a.grid(False)
        a.set_xticks([-4, 0, 4]); a.set_yticks([-4, 0, 4]); a.set_xlabel(r"$\Delta_u$ (px)")
        b = a.get_position()
        ins = f.add_axes([b.x0 + b.width / 2 - 0.05, 0.76, 0.1, 0.215])
        yy, xx = np.mgrid[-12:13, -12:13].astype(float)
        ins.imshow(scene(name, xx, yy), cmap="gray", vmin=30, vmax=210, extent=(-12.5, 12.5, 12.5, -12.5))
        ins.plot([-5.5, 5.5, 5.5, -5.5, -5.5], [-5.5, -5.5, 5.5, 5.5, -5.5], color=C[1], lw=1.4)
        ins.set_xticks([]); ins.set_yticks([]); ins.grid(False)
        ins.annotate(name, (1, 0.5), xycoords="axes fraction", textcoords="offset points", xytext=(8, 0), va="center", color=REF)
    ax[0].set_ylabel(r"$\Delta_v$ (px)")
    R.fig(f, "window-slides")


def two_scores():
    """Level lines of the two corner scores over the two eigenvalues, and two windows that they rank differently."""
    A, B = (1000.0, 120.0), (250.0, 200.0)
    har, small = (lambda p: ft.harris(p[0], 0.0, p[1])), (lambda p: ft.min_eig(p[0], 0.0, p[1]))
    assert abs(har(A) - (120000 - 0.04 * 1120**2)) < 1e-6 and har(A) > har(B) and small(A) < small(B)     # by hand
    l1, l2 = np.meshgrid(np.linspace(0, 1200, 500), np.linspace(0, 400, 400))
    out = l2 > l1
    f, ax = plt.subplots(figsize=(7.2, 3.7))
    S = np.ma.array(ft.harris(l1, 0.0, l2), mask=out)
    ax.contour(l1, l2, S, levels=[har(B), har(A)], colors=C[0], linewidths=1.8)
    ax.contour(l1, l2, S, levels=[0], colors=REF, linewidths=1.2, linestyles=":")
    for p in (A, B):
        ax.plot([p[1], 1200], [p[1], p[1]], color=C[1], ls="--", lw=1.8)
    ax.fill_between([0, 400], [0, 400], 400, color="#eeeeee", lw=0)
    for name, p, off in (("A", A, (0, 8)), ("B", B, (8, 7))):
        ax.plot(*p, "o", color=REF, ms=7, zorder=4)
        ax.annotate(name, p, textcoords="offset points", xytext=off, ha="center", color=REF, fontweight="bold")
    ax.annotate(r"$\lambda_1 \geq \lambda_2$ by definition", (12, 372), color=REF, va="center", fontsize=9)
    ax.annotate(r"equal $\lambda_{\min}$", (1195, 206), color=REF, ha="right", va="bottom")
    k = 0.04                                                   # on a level line: lambda_2 for a given lambda_1
    solve = lambda x, r: ((1 - 2 * k) * x - np.sqrt(((1 - 2 * k) * x)**2 - 4 * k * (k * x * x + r))) / (2 * k)
    ax.annotate("equal $R$", (560, solve(560, har(A))), textcoords="offset points", xytext=(4, 5), color=REF)
    ax.annotate("$R = 0$, an edge for Harris below it", (1195, 58), color=REF, ha="right", va="bottom", fontsize=9)
    ax.set_xlim(0, 1200); ax.set_ylim(0, 400)
    ax.set_xlabel(r"larger eigenvalue $\lambda_1$ (grey levels² / px²)"); ax.set_ylabel(r"smaller eigenvalue $\lambda_2$")
    f.tight_layout()
    R.fig(f, "two-scores")


def angle_of_a_patch():
    """The 5 x 5 patch worked by hand in the text and the same patch turned, with the angle and the angle of the printed listing."""
    P = np.array([[np.nan, 73, 72, 83, np.nan], [185, 93, 165, 238, 146], [199, 182, 255, 255, 158], [223, 252, 255, 255, 127], [np.nan, 238, 185, 102, np.nan]])
    f, ax = plt.subplots(1, 2, figsize=(7.6, 3.9), sharey=True)
    turned = "the patch turned 90° counter-clockwise"
    for a, Q, name, want in ((ax[0], P, "the patch of the text", 106.30), (ax[1], np.rot90(P), turned, 16.30)):
        th, sw = (ft.ic_angle(np.nan_to_num(Q), [(2, 2)], r=2, swap=w)[0] for w in (False, True))
        assert abs(th - want) < 0.005 and abs((sw - (90 - want)) % 360) < 0.005                        # the angles worked out in the text
        a.imshow(Q, cmap="gray", vmin=0, vmax=290, extent=(-2.5, 2.5, 2.5, -2.5), zorder=1)
        for ang, c, ls in ((th, C[1], "-"), (sw, C[0], "--")):
            d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
            a.annotate("", 2.95 * d, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.8, ls=ls, shrinkA=0, shrinkB=0), zorder=3)
            a.annotate(f"{ang:.1f}°", (3.1 if d[0] > 0.5 else 3.3) * d, ha="left" if d[0] > 0.5 else "center", va="center", color=REF)
        a.plot(0, 0, "o", color=REF, ms=5, zorder=4)
        a.grid(False); a.set_xlim(-3.2, 4.7); a.set_ylim(3.6, -3.0); a.set_title(name); a.set_xlabel("u (px)")
        a.set_xticks(range(-2, 3)); a.set_yticks(range(-2, 3))
    ax[0].set_ylabel("v (px)")
    f.tight_layout()
    R.fig(f, "angle-of-a-patch")


for draw in (window_slides, two_scores, angle_of_a_patch):
    draw()
