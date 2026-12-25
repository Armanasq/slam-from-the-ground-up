"""The geometric drawings of chapter 01. Usage: python chapters/01-frames/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import datasets, lie, pose

R = Results(__file__)
GREY = "#666666"


def arrow(ax, a, b, c, lw=1.8, ls="-"):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0))


def one_point_two_frames():
    """A point with coordinates (2, 1) in a frame B that stands at (3, 1) in A, turned by 30 degrees."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = pose.rotvec_to_R(np.radians([0, 0, 30.0])), [3.0, 1.0, 0]
    pB = np.array([2.0, 1.0, 0])
    pA = pose.transform(T, pB[None])[0]
    assert np.allclose(pA[:2], [3 + np.sqrt(3) - 0.5, 1 + 1 + np.sqrt(3) / 2])       # by hand: t + 2 (cos, sin) + 1 (-sin, cos)
    f, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.grid(False)
    o, t = np.zeros(2), T[:2, 3]
    ex, ey = T[:2, 0], T[:2, 1]
    for k in (1, 2, 3, 4, 5):                                   # the ruler of A
        ax.plot([k, k], [-0.05, 0.05], color=GREY, lw=1); ax.annotate(str(k), (k, 0), textcoords="offset points", xytext=(0, -15), ha="center", color=GREY)
        if k < 4:
            ax.plot([-0.05, 0.05], [k, k], color=GREY, lw=1); ax.annotate(str(k), (0, k), textcoords="offset points", xytext=(-13, -4), color=GREY)
    arrow(ax, o, [5.6, 0], REF, 1.4); arrow(ax, o, [0, 3.5], REF, 1.4)
    arrow(ax, t, t + 2.7 * ex, C[0], 1.4); arrow(ax, t, t + 1.9 * ey, C[0], 1.4)
    for k, (d, n) in enumerate(((ex, ey), (ex, ey))):
        q = t + (k + 1) * d
        ax.plot(*np.array([q - 0.05 * n, q + 0.05 * n]).T, color=C[0], lw=1); ax.annotate(str(k + 1), q, textcoords="offset points", xytext=(5, -13), ha="center", color=C[0])
    q = t + ey
    ax.plot(*np.array([q - 0.05 * ex, q + 0.05 * ex]).T, color=C[0], lw=1); ax.annotate("1", q, textcoords="offset points", xytext=(-11, -6), color=C[0])
    for foot, c, ls in (([pA[0], 0], REF, ":"), ([0, pA[1]], REF, ":"), (t + 2 * ex, C[0], "--"), (t + ey, C[0], "--")):
        ax.plot(*np.array([pA[:2], foot]).T, color=c, ls=ls, lw=1.2)
    arrow(ax, o, t, C[1], 2)
    ax.annotate("$t_{AB}$", t / 2, textcoords="offset points", xytext=(-6, 9), color=REF)
    ax.plot(*pA[:2], "o", color=C[1], ms=8, zorder=5)
    ax.annotate("p", pA[:2], textcoords="offset points", xytext=(8, 6), color=REF, weight="bold")
    ax.annotate("A", o, textcoords="offset points", xytext=(-14, -14), color=REF, weight="bold")
    ax.annotate("B", t, textcoords="offset points", xytext=(3, -15), color=C[0], weight="bold")
    ax.annotate("x", (5.6, 0), textcoords="offset points", xytext=(5, -3), color=REF); ax.annotate("y", (0, 3.5), textcoords="offset points", xytext=(-3, 5), color=REF)
    ax.annotate("x", t + 2.7 * ex, textcoords="offset points", xytext=(5, 0), color=C[0]); ax.annotate("y", t + 1.9 * ey, textcoords="offset points", xytext=(-8, 4), color=C[0])
    ax.set_aspect("equal"); ax.set_xlim(-0.45, 5.95); ax.set_ylim(-0.5, 3.9); ax.axis("off")
    R.fig(f, "one-point-two-frames")


def gimbal_lock():
    """Left: the axis of yaw and the axis of roll in the vertical plane through the nose. Right: the angles of a smooth turn."""
    f, ax = plt.subplots(1, 2, figsize=(9, 3.7), gridspec_kw=dict(width_ratios=[1, 1.1]))
    arrow(ax[0], (0, 0), (0, 1), REF, 2.4)
    ax[0].annotate("yaw axis", (0, 1), textcoords="offset points", xytext=(6, -4), color=REF)
    for deg, c, ls in ((0, C[0], "-"), (45, C[2], "-"), (90, C[1], "-")):
        a = pose.euler_zyx_to_R(0, np.radians(deg), 0)[:, 0]    # the x axis after yaw 0 and this pitch: roll turns about it
        arrow(ax[0], (0, 0), a[[0, 2]], c, 2.4, ls)
        ax[0].annotate(f"roll axis, pitch {deg}°", a[[0, 2]], textcoords="offset points", xytext={0: (-34, 9), 45: (7, -4), 90: (8, 2)}[deg], color=REF)
    assert np.allclose(a, [0, 0, -1])                           # at 90 degrees the roll axis is the yaw axis, reversed
    ax[0].set_aspect("equal"); ax[0].set_xlim(-0.25, 1.85); ax[0].set_ylim(-1.15, 1.15)
    ax[0].set_xlabel("horizontal, along the heading"); ax[0].set_ylabel("up"); ax[0].set_title("which way the two axes point")
    s = np.linspace(60, 120, 601)
    tilt = pose.rotvec_to_R(np.radians([0, 0, -60.0])) @ pose.rotvec_to_R(np.radians([2.0, 0, 0]))            # the nose passes the vertical at a distance of 2 degrees
    Rs = np.array([tilt @ pose.rotvec_to_R(np.radians([0, d, 0])) for d in s])
    e = np.degrees([pose.R_to_euler_zyx(M) for M in Rs])
    assert np.allclose([pose.euler_zyx_to_R(*np.radians(q)) for q in e], Rs, atol=1e-9)
    for y, c, ls, name in ((e[:, 0], C[1], "--", "yaw"), (e[:, 1], C[0], "-", "pitch"), (e[:, 2], C[2], "-.", "roll")):
        y = np.unwrap(y, period=360)
        ax[1].plot(s, y, color=c, ls=ls)
        ax[1].annotate(name, (s[-1], y[-1]), textcoords="offset points", xytext=(5, -4), color=REF)
    ax[1].set_xlim(58, 127)
    ax[1].set_xlabel("angle turned about one fixed axis (°)"); ax[1].set_ylabel("Euler angle (°)"); ax[1].set_title("a steady turn, nose passing 2° beside the vertical")
    f.tight_layout()
    R.fig(f, "gimbal-lock")


def wrong_after_a_turn():
    """The first 300 frames of KITTI 00 with two mistakes: the step on the wrong side, and the rotations transposed."""
    T = datasets.kitti_poses("00")[:301]
    dT = pose.inv_T(T[:-1]) @ T[1:]
    E = T.copy()
    for k in range(len(dT)):
        E[k + 1] = dT[k] @ E[k]
    e = np.linalg.norm(E[:, :3, 3] - T[:, :3, 3], axis=1)
    assert np.allclose(e[[10, 30, 100, 170]], [0.0008, 0.6008, 21.809, 82.2392], atol=5e-4)         # printed in the text
    f, ax = plt.subplots(1, 2, figsize=(9, 4.3), sharex=True, sharey=True)
    for a in ax:
        a.plot(*T[:, [0, 2], 3].T, color=REF, lw=2.2)
        a.set_aspect("equal"); a.set_xlabel("x (m)")
    ax[0].plot(*E[:, [0, 2], 3].T, color=C[1], ls="--")
    ax[0].set_title("steps multiplied on the wrong side"); ax[1].set_title("rotations stored transposed"); ax[0].set_ylabel("z, forward at start (m)")
    for k in range(20, 290, 35):
        p = T[k, [0, 2], 3]
        ax[1].plot(*p, "o", color=REF, ms=6)
        arrow(ax[1], p, p + 20 * T[k, 2, [0, 2]], C[1], 2)
    f.tight_layout()
    R.fig(f, "wrong-after-a-turn")


def which_points():
    """The first scan from above, and the points that land in the image with Tr and with its inverse."""
    X, cal = datasets.kitti_velodyne(0)[:, :3], datasets.kitti_calib("00")
    P0, T_CV = cal["P0"], cal["T_cam0_velo"]
    f, ax = plt.subplots(1, 2, figsize=(9, 4.4), sharex=True, sharey=True)
    for a, T, c, n, tit in ((ax[0], T_CV, C[0], 19362, "with $T_{CV}$"), (ax[1], pose.inv_T(T_CV), C[1], 11069, "with its inverse")):
        Xc = pose.transform(T, X)
        uvw = Xc @ P0[:, :3].T + P0[:, 3]
        front = Xc[:, 2] > 1.0
        u, v = (uvw[:, :2] / np.where(front, uvw[:, 2], 1.0)[:, None]).T
        ok = front & (u >= 0) & (u < 1241) & (v >= 0) & (v < 376)
        assert ok.sum() == n                                    # printed in the text
        a.plot(-X[::6, 1], X[::6, 0], ".", color="#c4c4c4", ms=1.2, rasterized=True)
        a.plot(-X[ok][::2, 1], X[ok][::2, 0], ".", color=c, ms=1.8, rasterized=True)
        arrow(a, (0, 0), (0, 9), REF, 2.4)
        a.set_aspect("equal"); a.set_xlim(-40, 40); a.set_ylim(-35, 45); a.set_xlabel("to the right of the car (m)"); a.set_title(tit)
    ax[0].set_ylabel("ahead of the car (m)")
    f.tight_layout()
    R.fig(f, "which-points")


for draw in (one_point_two_frames, gimbal_lock, wrong_after_a_turn, which_points):
    draw()
