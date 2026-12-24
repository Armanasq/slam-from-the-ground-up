"""Drawings of chapter 36: the hand residual of task 2, and what a small group of readers can show.
Neither uses the exam's flight, its graph, its runs or its key.
Usage: python chapters/36-exam/figures.py"""
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt

R = Results(__file__)


def motion(x):
    c, s = np.cos(x[2]), np.sin(x[2])
    return np.array([[c, -s, x[0]], [s, c, x[1]], [0, 0, 1.0]])


def hand_residual():
    """The three poses of the hand example: the edge predicts one pose, X_j is another, and the residual is read in the predicted frame."""
    Xi, Xj, Z = motion((1, 2, 0.3)), motion((1.8, 2.9, 1.4)), motion((0.5, 0.7, 0.9))
    P = Xi @ Z
    E = np.linalg.inv(P) @ Xj
    assert np.allclose([E[0, 2], E[1, 2], np.arctan2(E[1, 0], E[0, 0])], [0.269588, -0.462972, 0.2], atol=2e-6)   # the text, by hand
    f, ax = plt.subplots(figsize=(7.2, 5.0))

    def frame(T, c, ls, n):
        for k, name in ((0, "x"), (1, "y")):
            a, b = T[:2, 2], T[:2, 2] + n * T[:2, k]
            ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8, ls=ls, shrinkA=0, shrinkB=0))
            ax.annotate(name, T[:2, 2] + (n + 0.045) * T[:2, k], color=c, ha="center", va="center")
        ax.plot(*T[:2, 2], "o", color=c, ms=7, zorder=5)

    frame(Xi, REF, "-", 0.3); frame(P, C[1], "-", 0.42); frame(Xj, C[0], "-", 0.3)
    ax.annotate("", P[:2, 2], Xi[:2, 2], arrowprops=dict(arrowstyle="->", color=C[1], lw=1.4, ls="--", shrinkA=5, shrinkB=5))
    corner = P[:2, 2] + E[0, 2] * P[:2, 0]
    ax.plot(*np.array([P[:2, 2], corner]).T, color=C[2], lw=5, alpha=0.55, solid_capstyle="butt", zorder=0)
    ax.plot(*np.array([corner, Xj[:2, 2]]).T, color=C[2], lw=5, alpha=0.55, solid_capstyle="butt", zorder=0)
    ax.annotate("$X_i$", Xi[:2, 2], textcoords="offset points", xytext=(-22, -8), color=REF, fontsize=12)
    ax.annotate("where the edge puts it,\n$X_i$ composed with $Z_{ij}$", P[:2, 2], textcoords="offset points", xytext=(12, -30), color=C[1])
    ax.annotate("$X_j$", Xj[:2, 2], textcoords="offset points", xytext=(8, -14), color=C[0], fontsize=12)
    ax.annotate("0.270 along x", (P[:2, 2] + corner) / 2, textcoords="offset points", xytext=(-10, 14), color="#008a67", ha="right")
    ax.annotate("0.463 along $-$y", corner, textcoords="offset points", xytext=(12, 7), color="#008a67")
    ax.set_aspect("equal"); ax.set_xlim(0.5, 2.3); ax.set_ylim(1.9, 3.35)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    f.tight_layout()
    R.fig(f, "hand-residual")


def detectable(n):
    """Smallest difference of two group means, in standard deviations, that a two-sided 5 % t test finds 80 % of the time."""
    v, c = 2 * n - 2, stats.t.ppf(0.975, 2 * n - 2)
    return optimize.brentq(lambda d: stats.nct.sf(c, v, d * np.sqrt(n / 2)) - 0.8, 1e-3, 20)


def small_group():
    """The smallest effect two groups of n readers can show, and what two of those effects look like."""
    assert detectable(64) <= 0.5 < detectable(63)                     # the textbook sample size for half a standard deviation
    n = np.unique(np.round(np.geomspace(3, 200, 60)).astype(int))
    f, ax = plt.subplots(1, 3, figsize=(9, 3.2), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    ax[0].plot(n, [detectable(k) for k in n], color=C[0])
    ax[0].set_xscale("log"); ax[0].set_xticks([3, 5, 10, 20, 64, 200], ["3", "5", "10", "20", "64", "200"]); ax[0].minorticks_off()
    ax[0].set_ylim(0, 3.5); ax[0].set_xlabel("readers in each group"); ax[0].set_ylabel("smallest effect found\n(standard deviations)")
    x = np.linspace(-3.5, 6, 400)
    for a, k, c, mk in ((ax[1], 5, C[1], "s"), (ax[2], 64, C[2], "^")):
        d = detectable(k)
        ax[0].plot(k, d, mk, color=c, ms=9, zorder=5)
        a.fill_between(x, stats.norm.pdf(x), color="#bbbbbb", alpha=0.6, lw=0)
        a.plot(x, stats.norm.pdf(x, d), color=c, lw=2)
        a.set_yticks([]); a.set_ylim(0, 0.46); a.set_xlabel("score (standard deviations)"); a.set_title(f"{k} in each group")
    f.tight_layout()
    R.fig(f, "small-group")


for draw in (hand_residual, small_group):
    draw()
