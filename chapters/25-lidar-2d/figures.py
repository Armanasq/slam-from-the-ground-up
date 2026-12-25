"""The drawings of chapter 25 that need no data. Usage: python chapters/25-lidar-2d/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scratch                                                  # the simulated building of "Write it yourself"
from _common import C, REF, Results, plt
from slamfoundry import grid as gd
from slamfoundry import registration as rg

R = Results(__file__)


def coarse_bound():
    """One row of the score table. Top: the two boxes for one point. Bottom: the score of a row of points and both bounds."""
    f, n, res = 8, 72, 0.1
    walls = np.array([22, 31, 45, 52])                           # cells of the reference points
    d = np.abs(np.arange(n)[:, None] - walls).min(1) * res
    L = np.maximum(-d**2 / (2 * 0.2**2), -4.5)
    L2 = np.tile(L[:, None], (1, 2 * f))                         # the same row many times: only the shift along x counts
    slide, fixed = gd.bound_table(L2, f)[:, 0], gd.bound_table(L2, f, aligned=True)[:, 0]
    g, ax = plt.subplots(2, 1, figsize=(7.4, 5.6), height_ratios=(1.15, 1))
    p = 15                                                       # the point falls in this cell at the first shift of the block
    c = np.arange(6, 30)
    ax[0].bar(c, L[c] + 4.5, bottom=-4.5, width=0.86, color="#cfd8e3")
    ax[0].bar(c[(c >= p) & (c < p + f)], (L[c] + 4.5)[(c >= p) & (c < p + f)], bottom=-4.5, width=0.86, color=C[0])
    for lo, y, m, col, name in ((p, 0.6, slide[p], C[2], "box that starts at the point"), (p // f * f, 1.9, fixed[p], C[1], "fixed block that holds the point")):
        ax[0].plot([lo - 0.45, lo + f - 0.55], [y, y], color=col, lw=5, solid_capstyle="butt")
        ax[0].annotate(f"{name}, maximum {m + 0:.1f}".replace("-", "\N{MINUS SIGN}"), (lo - 0.4, y + 0.22), color=REF)
    ax[0].plot(p, -4.5, "v", color=REF, ms=9, clip_on=False, zorder=5)
    ax[0].annotate("the point\nat shift 0", (p, -4.4), xytext=(p - 4.2, -2.6), ha="center", color=REF, arrowprops=dict(arrowstyle="-", color=REF, lw=0.8, shrinkB=7))
    ax[0].set_axisbelow(True); ax[0].set_ylim(-4.5, 2.7); ax[0].set_yticks([-4, -3, -2, -1, 0]); ax[0].set_xlim(5.4, 29.6); ax[0].set_xticks(range(8, 30, 4))
    ax[0].set_xlabel("cell of the table"); ax[0].set_ylabel("score of a point, L")
    P, starts = walls - 13, np.arange(-10, 22, f)                 # the scan fits at a shift of 13 cells
    a = np.arange(starts[0], starts[-1] + f)
    S = L[P[:, None] + a].sum(0)
    assert S.max() == 0 and a[S.argmax()] == 13
    for M, col, ls, name in ((slide, C[2], "-", "bound from the box"), (fixed, C[1], "--", "fixed blocks")):
        B = np.array([M[P + s].sum() for s in starts])
        ax[1].stairs(B, np.r_[starts, starts[-1] + f] - 0.5, baseline=None, color=col, ls=ls, lw=2.4, label=name)
        best = S.reshape(-1, f).max(1)
        assert (B >= best).all() == (M is slide)                 # eq-bound holds for the one and not for the other
        k = B.argmax()                                           # the first block that the search opens is also its last:
        assert np.sort(B)[-2] < best[k] and a[k * f + S.reshape(-1, f)[k].argmax()] == (13 if M is slide else 14)
    ax[1].set_axisbelow(True)
    ax[1].plot(a, S, color=C[0], marker="o", ms=4, lw=1.2, label="score at each shift")
    ax[1].set_xlabel("shift of the scan (cells)"); ax[1].set_ylabel("score of four points")
    ax[1].legend(loc="upper left")
    g.tight_layout()
    R.fig(g, "coarse-bound")


def basin_toy():
    """Starts around the true pose in the simulated building: where ICP and a window of 2 m still find it."""
    W, cloud = scratch.building(), lambda P: rg.Cloud(np.c_[P, np.zeros(len(P))])
    g, ax = plt.subplots(1, 3, figsize=(9.2, 3.5), width_ratios=(1, 1, 1.3))
    dist = np.r_[0:3.51:0.25]
    for i, (a, name, ls) in enumerate(((np.array([1.5, 1.5, 0]), "corner", "--"), (np.array([10.0, 1.5, 0]), "corridor", ":"))):
        rng = np.random.default_rng(25)
        b = scratch.compose(a, [0.5, 0.1, 0.1])
        ref, new = scratch.scan(a, W, rng), scratch.scan(b, W, rng)
        gt, cr, cn = gd.between(a, b), cloud(ref), cloud(new)

        def found(x):
            return np.hypot(*(x - gt)[:2]) < 0.2 and abs(x[2] - gt[2]) < np.radians(2)

        def icp(x0):
            T = np.eye(4)
            T[:2, :2], T[:2, 3] = gd.se2(*x0)[:2, :2], x0[:2]
            T, _ = rg.register(cn, cr, T, "point_to_point", max_dist=1.0)
            return found(gd.se2_params(T[[0, 1, 3]][:, [0, 1, 3]]))
        o = np.arange(-3, 3.01, 0.3)
        D = np.array([(x, y) for x in o for y in o])
        ok = np.array([icp(gt + [x, y, np.radians(5)]) for x, y in D])
        for w in W:
            ax[i].plot(*w.T, color=REF, lw=1.6)
        ax[i].plot(*(b[:2] + D[ok]).T, "o", color=C[0], ms=4)
        ax[i].plot(*(b[:2] + D[~ok]).T, "x", color=C[1], ms=4, mew=1.1)
        ax[i].plot(*(b[:2, None] + 2 * np.array([[-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1]])), color=C[2], lw=2)
        ax[i].plot(*b[:2], "*", color=REF, ms=13, mec="white")
        ax[i].set_aspect("equal"); ax[i].set_xlim(b[0] - 3.4, b[0] + 3.4); ax[i].set_ylim(b[1] - 3.4, b[1] + 3.4)
        ax[i].set_title(f"{name}: starts of ICP"); ax[i].set_xlabel("x (m)")
        ring = [[gt + [r * np.cos(t), r * np.sin(t), np.radians(5)] for t in np.radians(np.arange(5, 365, 15))] for r in dist]
        y = 100 * np.array([np.mean([icp(x) for x in r]) for r in ring])
        ax[2].plot(dist, y, color=C[1], ls=ls, marker="x", ms=5, label=f"ICP, {name}")
        m = 100 * np.array([np.mean([found(gd.match(ref, new, x, win_xy=2.0)[0]) for x in r]) for r in ring])
        ax[2].plot(dist, m, color=C[2], marker="o", ms=4, label="correlative,\nin both places", zorder=1) if i else None
        inside = 1 - 4 / np.pi * np.arccos(np.minimum(2.2 / np.maximum(dist, 1e-9), 1))
        assert np.abs(m / 100 - np.clip(inside, 0, 1)).max() < 0.15   # the share of a circle inside a square: 2 m, and 0.2 m that count as success
    ax[0].set_ylabel("y (m)")
    ax[2].set_xlabel("error of the start (m)"); ax[2].set_ylabel("starts that succeed (%)"); ax[2].set_ylim(-4, 104); ax[2].set_xlim(-0.1, 5.4)
    ax[2].legend(loc="upper right", bbox_to_anchor=(1.03, 0.98))
    ax[2].set_axisbelow(True)
    g.tight_layout()
    R.fig(g, "basin-toy")


for draw in (coarse_bound, basin_toy):
    draw()
