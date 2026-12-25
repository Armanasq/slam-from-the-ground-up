"""The drawings of chapter 07 that need no data. Usage: python chapters/07-cameras/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import camera as cam, pose

R = Results(__file__)
EUROC = np.array([-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05])   # V2_01 cam0, sensor.yaml
TUMVI = np.array([0.0034823894, 0.0007150348, -0.0020532361, 0.00020293673])   # cam0 in ORB-SLAM3's TUM-VI.yaml


def lens_laws():
    """Where a ray at angle theta lands: on the plane z = 1 at tan(theta), along the unit circle at theta."""
    f, ax = plt.subplots(1, 2, figsize=(8.8, 4.0), gridspec_kw=dict(width_ratios=(1, 1.25)))
    a = ax[0]
    t = np.radians(np.linspace(0, 110, 200))
    a.plot(np.sin(t), np.cos(t), color=C[0])
    a.plot([0, 2.5], [1, 1], color=C[1], ls="--")
    for d in (20, 40, 60, 80, 100):
        s, c = np.sin(np.radians(d)), np.cos(np.radians(d))
        end = 2.5 if d >= 80 else np.tan(np.radians(d)) / s                # stop at the plane, or at the frame
        a.plot([0, end * s], [0, end * c], color="#999999", lw=0.9)
        a.plot(s, c, "o", color=C[0], ms=5)
        if d < 80:
            a.plot(np.tan(np.radians(d)), 1, "s", color=C[1], ms=5)
        a.annotate(f"{d}°", (1.25 * s, 1.25 * c) if d >= 80 else (0.72 * s, 0.72 * c), ha="center", va="center", color=REF, fontsize=9,
                   bbox=dict(fc="white", ec="none", pad=1))
    a.plot(0, 0, "o", color=REF, ms=4)
    a.annotate("plane $z = 1$", (2.5, 1), textcoords="offset points", xytext=(0, 6), ha="right", color=REF)
    a.annotate("unit circle", (np.sin(t[-1]), np.cos(t[-1])), textcoords="offset points", xytext=(-6, -12), ha="center", color=REF)
    a.set_aspect("equal"); a.set_xlim(-0.1, 2.6); a.set_ylim(-0.65, 1.35)
    a.set_xlabel("x (focal lengths)"); a.set_ylabel("z (focal lengths)")
    a = ax[1]
    th = np.radians(np.linspace(0, 115, 400))
    X = np.c_[np.sin(th), 0 * th, np.cos(th)]
    p = th < np.radians(66)
    e = th < np.arctan(np.hypot(367.215 / 458.654, 248.375 / 457.296))    # the top left corner of the EuRoC image, as a pinhole
    fish = cam.project(X, np.eye(3), TUMVI, "equidistant")[:, 0]
    euroc = cam.distort(np.c_[np.tan(th[e]), 0 * th[e]], EUROC)[:, 0]
    a.plot(np.degrees(th[p]), np.tan(th[p]), color=C[1], ls="--")
    a.plot(np.degrees(th), th, color=C[0])
    a.plot(np.degrees(th), fish, color=C[2], ls="-.", lw=2.2)
    a.plot(np.degrees(th[e]), euroc, color=REF, lw=3)
    a.plot([90, 90], [0, 1.8], color="#666666", ls=":", lw=1.2)
    for text, x, y, ha in ((r"pinhole, $\tan\theta$", 63, 2.2, "right"), (r"equidistant, $\theta$", 116, 2.13, "right"),
                           ("TUM-VI fisheye", 100, 1.55, "left"), ("EuRoC, to its corner", 32, 0.42, "left")):
        a.annotate(text, (x, y), ha=ha, va="center", color=REF)
    a.set_xlim(0, 130); a.set_ylim(0, 2.4); a.set_xticks(range(0, 121, 30))
    a.set_xlabel(r"angle $\theta$ between ray and axis (°)"); a.set_ylabel("radius in the image (focal lengths)")
    x, y = 2.992 / 8.155, 0.104 / 8.155                       # the point worked by hand in the text: radial factor 0.963148
    assert abs(np.interp(np.hypot(x, y), np.tan(th[e]), euroc) / np.hypot(x, y) - 0.963148) < 1e-4
    f.tight_layout(w_pad=2.5)
    R.fig(f, "lens-laws")


def small_turns():
    """Pixels moved by a turn of 0.1 degree about each axis, at f = 436 px."""
    K = np.array([[436.0, 0, 376], [0, 436, 240], [0, 0, 1]])
    u, v = np.meshgrid(np.linspace(40, 712, 9), np.linspace(40, 440, 6))
    uv = np.c_[u.ravel(), v.ravel()]
    ray = np.c_[cam.pixel_to_normalised(uv, K), np.ones(len(uv))]
    f, ax = plt.subplots(1, 3, figsize=(9, 2.9), sharey=True)
    for k, (a, name) in enumerate(zip(ax, ("about x: the rows move", "about y: the columns move", "about z: rows move at the sides"))):
        w = np.zeros(3); w[k] = np.radians(0.1)
        d = cam.project(ray @ pose.rotvec_to_R(w).T, K) - uv
        if k == 0:                                             # the 0.76 px that the text works out for the middle of the image
            assert abs(abs(d[np.abs(uv - [376, 240]).sum(1).argmin(), 1]) - 0.76) < 0.01
        a.quiver(*(uv - 30 * d).T, *d.T, color=C[k], angles="xy", scale_units="xy", scale=1 / 60, width=0.007, zorder=3)
        a.set_aspect("equal"); a.set_xlim(0, 752); a.set_ylim(480, 0); a.set_title(name); a.set_xlabel("u (px)")
        a.set_xticks([0, 376, 752]); a.set_yticks([0, 240, 480])
    ax[0].set_ylabel("v (px)")
    f.tight_layout()
    R.fig(f, "small-turns")


def stereo_cells():
    """Where a point can be when each camera only says which pixel it fell in: the cell between four rays, from above."""
    F, b = 20.0, 1.0                                          # 20 px and 1 m: far coarser than a real pair, so that a pixel can be seen
    uL, d = 4.0, np.array([10, 6, 3])
    f, ax = plt.subplots(figsize=(8.8, 3.1))

    def meet(ul, ur):
        z, *_ = np.linalg.solve([[ul / F, -1.0, 0], [ur / F, -1, 0], [0, 0, 1]], [0, -b, 0])   # x = z ul/F and x = b + z ur/F
        return z, z * ul / F

    h = np.array([-0.5, 0.5])
    for e in h:
        ax.plot([0, 11], [0, 11 * (uL + e) / F], color=C[0], lw=1.2)
    for k in d:
        for e in h:
            z = min(11, meet(uL - 0.5, uL - k + e)[0])                # as far as the left camera's wedge
            ax.plot([0, z], [b, b + z * (uL - k + e) / F], color=C[1], lw=1.0, ls="--")
        cell = np.array([meet(uL + p, uL - k + q) for p, q in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))])
        assert np.allclose((cell[:, 0].min(), cell[:, 0].max()), (F * b / (k + 1), F * b / (k - 1)))   # z = f b / d, one pixel each way
        ax.fill(*cell.T, color=C[2], alpha=0.55, lw=0, zorder=3)
        ax.plot(F * b / k, F * b / k * uL / F, "o", color=REF, ms=4, zorder=4)
        ax.annotate(f"d = {k} px", (F * b / k, F * b / k * uL / F), textcoords="offset points", xytext=(4, -28), ha="center", color=REF)
    ax.plot([0, 0], [0, b], "o", color=REF, ms=5)
    ax.annotate("left", (0, 0), textcoords="offset points", xytext=(-8, 0), ha="right", va="center", color=REF)
    ax.annotate("right", (0, b), textcoords="offset points", xytext=(-8, 0), ha="right", va="center", color=REF)
    ax.set_aspect("equal"); ax.set_xlim(-0.9, 11); ax.set_ylim(-0.5, 2.7); ax.set_xticks(range(0, 11, 2)); ax.set_yticks([0, 1, 2])
    ax.set_xlabel("depth z (m)"); ax.set_ylabel("x (m)")
    f.tight_layout()
    R.fig(f, "stereo-cells")


for draw in (lens_laws, small_turns, stereo_cells):
    draw()
