"""The drawings of chapter 28 that need no data. Usage: python chapters/28-maps-for-purpose/figures.py"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import lie, maps

R = Results(__file__)


def cells(ax, ijk, v, a, b, **kw):
    """Draw voxels (n, 3) of edge v as squares in the plane of their axes a and b."""
    for q in ijk:
        ax.add_patch(Rectangle((q[a] * v, q[b] * v), v, v, **kw))


def turned_wall():
    """The return worked by hand: a street of two walls, seen with the right heading and with one degree too much."""
    x = np.arange(4, 60, 0.35)
    P = np.r_[np.c_[x, 0 * x + 8.3, 0 * x], np.c_[x, 0 * x - 8.3, 0 * x]]
    p, Rz = np.array([49.3, 8.3, 0]), lie.exp_so3(np.radians([0, 0, 1.0]))
    q, Q = Rz @ p, P @ Rz.T
    np.testing.assert_allclose(q, [49.1476, 9.1591, 0], atol=1e-4)                             # the numbers of the hand example
    assert tuple(maps.unpack(maps.voxel_keys(np.array([p, q]), 0.4))[:, 1]) == (20, 22)
    f, ax = plt.subplots(2, 1, figsize=(8.4, 5.9), height_ratios=(1.25, 1))
    ax[0].plot(*P[:len(x), :2].T, color=REF); ax[0].plot(*P[len(x):, :2].T, color=REF)
    ax[0].plot(*Q[:len(x), :2].T, color=C[1], ls="--"); ax[0].plot(*Q[len(x):, :2].T, color=C[1], ls="--")
    ax[0].plot(0, 0, ">", color=REF, ms=9)
    ax[0].plot([0, p[0]], [0, p[1]], color=REF, lw=0.8); ax[0].plot([0, q[0]], [0, q[1]], color=C[1], lw=0.8, ls="--")
    ax[0].plot(*p[:2], "o", color=REF, ms=5); ax[0].plot(*q[:2], "s", color=C[1], ms=5)
    ax[0].plot([45.2, 52.4, 52.4, 45.2, 45.2], [7.4, 7.4, 10.2, 10.2, 7.4], color="#666666", lw=0.9)
    ax[0].set_aspect("equal"); ax[0].set_xlim(-2, 61); ax[0].set_ylim(-9.5, 11.2)
    v = 0.4
    for S, c, h in ((P, REF, None), (Q, C[1], "////")):
        k = np.unique(maps.unpack(maps.voxel_keys(S[S[:, 1] > 0], v)), axis=0)
        cells(ax[1], k, v, 0, 1, facecolor=c, alpha=0.3 if h is None else 0.35, edgecolor="white", hatch=h)
        ax[1].plot(*S[S[:, 1] > 0][:, :2].T, ".", color=c, ms=5)
    ax[1].plot(*p[:2], "o", color=REF, ms=7); ax[1].plot(*q[:2], "s", color=C[1], ms=7)
    ax[1].annotate("", q[:2], p[:2], arrowprops=dict(arrowstyle="-|>", color=C[0], lw=2, shrinkA=4, shrinkB=4))
    ax[1].set_aspect("equal"); ax[1].set_xlim(45.2, 52.4); ax[1].set_ylim(7.4, 10.2)
    ax[1].set_xticks(np.arange(45.2, 52.5, 0.8)); ax[1].set_yticks(np.arange(7.6, 10.3, 0.4))
    for a in ax:
        a.set_xlabel("along the street (m)"); a.set_ylabel("to the left (m)")
    f.tight_layout()
    R.fig(f, "turned-wall")


def skimmed_road():
    """The side view of a road of one voxel layer: two beams of the same ring, one metre apart, and the layer after a whole drive."""
    v, h, z = 0.2, 1.73, 0.03                                    # voxel, sensor above the road, road above the edge of its layer
    r = 20.0
    assert abs(np.degrees(np.arctan(h / r)) - 5) < 0.1             # about 5 degrees at 20 m, and about 2 m in the layer, as in the text
    assert abs((v - z) / (h / r) - 2) < 0.1
    f, ax = plt.subplots(2, 1, figsize=(8.6, 5.4), height_ratios=(1, 1.35))
    for x0, c in ((1.0, C[0]), (0.0, C[1])):
        o, p = np.array([x0, 0.1, h + z]), np.array([x0 + r, 0.1, z])
        hit, free = maps.scan_update(o, p[None], v)
        cells(ax[0], maps.unpack(free), v, 0, 2, facecolor=c, alpha=0.22, edgecolor="none")
        cells(ax[0], maps.unpack(hit), v, 0, 2, facecolor=c, edgecolor="none")
        ax[0].plot([o[0], p[0]], [o[2], p[2]], color=c, ls="-" if x0 else "--")
        ax[0].plot(p[0], p[2], "o" if x0 else "s", color=REF, ms=5, zorder=5)
    ax[0].axhline(z, color=REF, lw=1.6)
    ax[0].set_aspect("equal"); ax[0].set_xlim(16.6, 21.8); ax[0].set_ylim(0, 0.6); ax[0].set_xticks(np.arange(16.6, 21.9, 0.4)); ax[0].set_yticks([0, 0.2, 0.4, 0.6])
    ax[0].set_xlabel("along the road (m)"); ax[0].set_ylabel("height (m)")
    el = np.radians(np.linspace(2, -24.8, 64))
    el = el[el < np.radians(-2.2)]
    for short, c, m, name in ((1.5 * v, C[2], "o", "beams stop clearing 1.5 voxels above the road"), (0.0, C[3], "s", "every crossed voxel is cleared")):
        rng, M = np.random.default_rng(0), maps.OccupancyMap(v)
        for x0 in np.arange(0, 40.5, 1.0):
            o, e = np.array([x0, 0.1, h + z]), el + rng.normal(0, np.radians(0.1))
            P = np.c_[x0 + h / np.tan(-e), 0 * e + 0.1, z + rng.normal(0, 0.01, len(e))]
            hit = maps.scan_update(o, P, v)[0]
            free = np.unique(maps.traverse(o, P + (o - P) * (short / (o[2] - P[:, 2]))[:, None], v))
            M.integrate(hit, np.setdiff1d(free, hit))
        k = maps.unpack(M.keys)
        x = (k[:, 0] + 0.5) * v - 40                              # ahead of the last position of the sensor
        on = (k[:, 2] == 0) & (x > -8) & (x < 30)
        ax[1].plot(x[on], M.l[on], m, color=c, ms=4, label=name)
        far = on & (x > 12)
        assert (M.l[far] > 0).mean() > 0.9 if short else (M.l[far] > 0).mean() < 0.5
    ax[1].axhline(0, color=REF, lw=1)
    ax[1].plot(0, 0, ">", color=REF, ms=9)
    ax[1].annotate("occupied", (-9.3, 0.15), color="#666666"); ax[1].annotate("free", (-9.3, -0.6), color="#666666")
    ax[1].set_xlim(-9.5, 30); ax[1].set_ylim(-2.4, 5.6); ax[1].legend(loc="upper right")
    ax[1].set_xlabel("distance ahead of the car (m)"); ax[1].set_ylabel("log-odds, road layer")
    f.tight_layout()
    R.fig(f, "skimmed-road")


for draw in (turned_wall, skimmed_road):
    draw()
