"""The drawings of chapter 10: one tracked frame and sixty frames of KITTI 00, and what the formulas say. Usage: python chapters/10-visual-odometry/figures.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import camera as cam, datasets, pose, vo

R = Results(__file__)
CAL = datasets.kitti_calib("00")
K, (F, B) = CAL["P0"][:, :3], cam.stereo_from_P(CAL["P0"], CAL["P1"])
cv2.setNumThreads(1)


def read(i, c=0):
    return cv2.imread(str(datasets.kitti_dir() / f"image_{c}" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)


def one_tracked_frame():
    """The call site of the text: where frame 1000's points project before and after the pose of frame 1001 is found."""
    p0, d0, _ = vo.orb_features(read(1000))
    iL, z, _ = vo.stereo(p0, d0, read(1000), read(1000, 1), F, B, max_depth=F * B)
    X = vo.backproject(p0[iL], z, K)
    img = read(1001)
    p1, d1, lv = vo.orb_features(img)
    a, c = vo.match(d0[iL], d1)
    T, inl = vo.pnp_ransac(X[a], p1[c], K, thr=2.0)
    s = 1.2 ** lv[c]
    T, _ = vo.refine_pose(T, X[a][inl], p1[c][inl], K, sigma=s[inl])
    before, after = (vo.project_world(X[a], M, K)[0] for M in (np.eye(4), T))
    u = p1[c]
    q = np.abs(u - [959, 131]).sum(1).argmin()                         # the point worked by hand in the text
    assert np.abs(before[q] - u[q] - [-30, 3]).max() < 0.05 and np.abs(after[q] - u[q] - [-0.20, -0.63]).max() < 0.01
    f = plt.figure(figsize=(8.8, 6.6))
    g = f.add_gridspec(2, 2, height_ratios=(1.05, 1), hspace=0.18, wspace=0.3)
    ax = f.add_subplot(g[0, :])
    ax.imshow(img, cmap="gray", alpha=0.45, vmin=0, vmax=255)
    for k in range(len(u)):
        col = C[0] if inl[k] else C[1]
        ax.plot(*np.stack([before[k], u[k]]).T, color=col, lw=1.3, ls="-" if inl[k] else "--")
        ax.plot(*u[k], "o" if inl[k] else "x", color=col, ms=3)
    ax.set_xlim(0, 1240); ax.set_ylim(375, 0); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title("from the projection at the old pose to the feature found", loc="left")
    for cell, r, lim, title in ((g[1, 0], before - u, 60, "residuals at the old pose"), (g[1, 1], (after - u) / s[:, None], 3, "at the refined pose, whitened")):
        ax = f.add_subplot(cell)
        ax.plot(*r[inl].T, "o", color=C[0], ms=3.5, alpha=0.7, mew=0)
        ax.plot(*r[~inl].T, "x", color=C[1], ms=5)
        ax.set_aspect("equal"); ax.set_xlim(-lim, lim); ax.set_ylim(lim, -lim); ax.set_title(title, loc="left")
        ax.set_xlabel("$r_u$ (px)" if lim > 3 else "$r_u$ (standard deviations)"); ax.set_ylabel("$r_v$")
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(2 * np.cos(t), 2 * np.sin(t), color=REF, lw=1, ls=":")
    R.fig(f, "one-tracked-frame")


def far_and_near():
    """Pixels moved by a small shift and by a small turn, against the depth of the point."""
    z = np.logspace(np.log10(3), np.log10(300), 100)
    x = np.tan(np.radians(15))                                          # a point 15 degrees off the axis, at the height of the camera
    P = np.stack([x * z, 0 * z, z], 1)
    u0 = cam.project(P, K)[:, 0]
    Ry = pose.rotvec_to_R(np.radians([0, 0.1, 0]))
    f, ax = plt.subplots(figsize=(7.2, 3.9))
    moved = {}
    for name, Q, c, ls in (("10 cm sideways", P + [0.1, 0, 0], C[0], "-"), ("10 cm forward", P - [0, 0, 0.1], C[2], "-."), ("turn of 0.1°", P @ Ry.T, C[1], "--")):
        moved[name] = np.abs(cam.project(Q, K)[:, 0] - u0)
        ax.loglog(z, moved[name], color=c, ls=ls, lw=2)
    assert np.allclose(moved["10 cm sideways"], F * 0.1 / z)            # f t / z
    ax.axhspan(0.05, 0.5, color="#eeeeee", lw=0, zorder=0)
    ax.annotate("below half a pixel", (3.2, 0.36), color=REF, va="center")
    ax.annotate("10 cm sideways", (7, F * 0.1 / 7), textcoords="offset points", xytext=(6, 4), color=REF)
    ax.annotate("10 cm forward", (45, moved["10 cm forward"][np.searchsorted(z, 45)]), textcoords="offset points", xytext=(-2, -6), color=REF, ha="right", va="top")
    ax.annotate("turn of 0.1°", (290, moved["turn of 0.1°"][-1]), textcoords="offset points", xytext=(0, 6), color=REF, ha="right")
    ax.set_xlim(3, 300); ax.set_ylim(0.05, 30)
    ax.set_xticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"]); ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"]); ax.minorticks_off()
    ax.set_xlabel("depth of the point (m)"); ax.set_ylabel("motion in the image (px)")
    f.tight_layout()
    R.fig(f, "far-and-near")


def gate_selects():
    """The measured parallax of many points with the same true parallax, and the part that a gate of 1 degree keeps."""
    sig, gate = np.degrees(np.sqrt(2) / F), 1.0
    t = np.linspace(0.6, 1.7, 800)
    f, ax = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
    for a, th in zip(ax, (1.0, 1.3)):
        y = stats.norm.pdf(t, th, sig)
        med = stats.norm.ppf(1 - stats.norm.sf(gate, th, sig) / 2, th, sig)
        if th == gate:
            assert abs(med - (gate + 0.6745 * sig)) < 1e-4              # half are kept, so their median is the upper quartile
        a.plot(t, y, color=C[0])
        a.fill_between(t, 0, y, where=t >= gate, color=C[0], alpha=0.3, lw=0)
        a.axvline(gate, color="#666666", ls=":", lw=1.4)
        a.plot([th, th], [0, 4.0], color=REF, lw=1.8)
        a.plot([med, med], [0, 4.0], color=C[1], lw=1.8, ls="--")
        a.set_title(f"true parallax {th:.1f}°, depth × {th / med:.2f}"); a.set_xlabel("measured parallax (°)")
        a.set_xlim(0.6, 1.7); a.set_ylim(0, 4.6); a.set_yticks([])
    ax[0].annotate("truth", (1.0, 4.0), textcoords="offset points", xytext=(-4, 0), ha="right", color=REF)
    ax[0].annotate("median of those kept", (1.0 + 0.6745 * sig, 4.0), textcoords="offset points", xytext=(5, 0), color=REF)
    ax[0].annotate("dropped", (0.79, 0.95), ha="right", color=REF)
    ax[1].annotate("gate", (1.0, 4.0), textcoords="offset points", xytext=(-5, 0), ha="right", color=REF)
    ax[0].set_ylabel("share of the points")
    f.tight_layout()
    R.fig(f, "gate-selects")


def keyframe_sawtooth():
    """Inliers per frame of the stereo odometry over 40 frames, with the level that triggers the next keyframe."""
    fr = np.arange(1000, 1040)
    _, st = vo.stereo_vo(((read(i), read(i, 1)) for i in fr), K, B)
    n, kf = st["inliers"], np.flatnonzero(st["keyframe"])
    f, ax = plt.subplots(figsize=(8.2, 3.4))
    for a, b in zip(kf, np.r_[kf[1:], len(fr) - 1]):
        if a + 1 < len(fr):
            level = 0.7 * n[a + 1]
            ax.plot(fr[[a + 1, b]] + [-0.4, 0.4], [level, level], color=C[1], ls="--", lw=1.8)
            if b in kf:
                assert n[b] < max(level, 50) and np.all(n[a + 1:b] >= level)     # eq-vo-keyframe, from the counts alone
    ax.plot(fr[1:], n[1:], color="#999999", lw=1)
    k = np.isin(np.arange(len(fr)), kf)
    ax.plot(fr[1:][~k[1:]], n[1:][~k[1:]], "o", color=C[0], ms=5)
    ax.plot(fr[1:][k[1:]], n[1:][k[1:]], "s", color=REF, ms=6)
    ax.set_xlabel("frame of KITTI 00"); ax.set_ylabel("map points tracked"); ax.set_ylim(0, None)
    f.tight_layout()
    R.fig(f, "keyframe-sawtooth")


for draw in (one_tracked_frame, far_and_near, gate_selects, keyframe_sawtooth):
    draw()
