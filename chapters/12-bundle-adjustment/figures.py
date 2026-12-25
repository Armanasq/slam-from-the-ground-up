"""The drawings of chapter 12: simulated scenes, the hand example, and one window of KITTI 00. Usage: python chapters/12-bundle-adjustment/figures.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
from matplotlib.collections import LineCollection
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import ba, camera as cam, datasets, lie, opt
from slamfoundry.pose import inv_T

R = Results(__file__)
GREY = "#8a8a8a"
cv2.setNumThreads(1)


def centres(T):
    return np.array([inv_T(t)[:3, 3] for t in T])


def rays_that_meet():
    """The scene of the call site, start and minimum: from above, and as residuals in one image."""
    ex = ba.synthetic_scene(n_cams=6, n_pts=100, seed=3)
    p, s0, Xt = ex["prob"], ex["init"], ex["truth"].X
    s1, h = ba.solve(p, s0, fixed=[0, 1])
    F = h["cost"]
    assert abs(F[0] - 116724.5) < 0.05 and abs(2 * F[-1] - 842.8) < 0.1          # printed in the text
    assert abs(2 * F[-1] - 876) < 2 * np.sqrt(2 * 876)                           # chi-square with 1200 - 324 degrees of freedom
    f, ax = plt.subplots(2, 2, figsize=(8.8, 8.2), width_ratios=(1, 1.15), gridspec_kw=dict(hspace=0.38, wspace=0.3))
    j = np.argsort(-np.linalg.norm(s0.X - Xt, axis=1))[2]
    for a, s, name in ((ax[0], s0, "start"), (ax[1], s1, "minimum")):
        c = centres(s.T)
        for i in range(6):                                                       # the ray of the measured pixel, from the estimated camera
            k = np.flatnonzero((p.ci == i) & (p.pj == j))[0]
            d = s.T[i][:3, :3].T @ np.linalg.solve(p.K, np.r_[p.z[k], 1.0])
            e = c[i] + d * ((s.X[j] - c[i]) @ d) / (d @ d)                        # its closest approach to the estimated point
            q = np.stack([e - 1.2 * d / np.linalg.norm(d), e + 1.2 * d / np.linalg.norm(d)])
            a[0].plot(q[:, 0], q[:, 2], color=GREY, lw=1.2)
        a[0].plot(*s.X[j][[0, 2]], "o", color=C[0], ms=8); a[0].plot(*Xt[j][[0, 2]], "+", color=REF, ms=13, mew=2)
        a[0].set_aspect("equal"); a[0].set_xlabel("x (m)"); a[0].set_ylabel("z (m)")
        a[0].set_xlim(Xt[j, 0] - 1.15, Xt[j, 0] + 1.15); a[0].set_ylim(Xt[j, 2] - 1.15, Xt[j, 2] + 1.15)
        k = p.ci == 3
        z, r = p.z[k], p.residual(s)[k]
        a[1].add_collection(LineCollection(np.stack([z, z + r], 1), colors=C[1], lw=1.8))
        a[1].plot(*z.T, ".", color=REF, ms=4)
        a[1].set_aspect("equal"); a[1].set_xlabel("u (px)"); a[1].set_ylabel("v (px)")
        a[1].set_xlim(360, 860); a[1].set_ylim(400, -40)
        a[0].set_title(f"{name}: one point from above", fontsize=11); a[1].set_title(f"{name}: residuals in camera 3", fontsize=11)
    R.fig(f, "rays-that-meet")


def point_held_or_free():
    """The hand example: the cost of the two camera positions with the point held, and with the point always at its best place."""
    c0, c1 = np.meshgrid(np.linspace(-2.6, 2.6, 201), np.linspace(1.4, 6.6, 201))
    cost = lambda a, b, x: 0.5 * (a ** 2 + (x - a - 10) ** 2 + (x - b - 6) ** 2)
    free = lambda a, b: cost(a, b, ((a + 10) + (b + 6)) / 2)                     # the best x is the mean of the two predictions
    assert abs(minimize_scalar(lambda x: cost(1.3, 5.1, x)).fun - free(1.3, 5.1)) < 1e-9
    S = np.array([[1.5, -0.5], [-0.5, 0.5]])                                     # by hand in the text
    d = np.array([0.7, -1.1])
    assert abs(free(d[0], 4 + d[1]) - 0.5 * d @ S @ d) < 1e-12
    f, ax = plt.subplots(1, 2, figsize=(8.8, 4.3), sharey=True)
    for a, F, col in ((ax[0], cost(c0, c1, 10.0), C[0]), (ax[1], free(c0, c1), C[1])):
        a.contour(c0, c1, F, levels=[0.125, 0.5, 1.125, 2, 3.125], colors=GREY, linewidths=0.9)
        a.contour(c0, c1, F, levels=[0.5], colors=col, linewidths=2.6)
        a.plot(0, 4, "+", color=REF, ms=12, mew=2)
        a.set_aspect("equal"); a.set_xlabel("position of camera 0, $c_0$")
        in_ = np.where(F <= 0.5)
        lo, hi = c1[in_].min(), c1[in_].max()
        a.annotate("", (2.2, lo), (2.2, hi), arrowprops=dict(arrowstyle="<->", color=col, lw=1.8, shrinkA=0, shrinkB=0))
        assert abs((hi - lo) / 2 - (1 if col == C[0] else np.sqrt(3))) < 0.03     # one sigma: V^-1 of c_1 alone, and entry 3 of S^-1
    ax[0].set_ylabel("position of camera 1, $c_1$")
    ax[0].set_title("point held at $x$ = 10", fontsize=11); ax[1].set_title("point free, at its best $x$", fontsize=11)
    R.fig(f, "point-held-or-free")


def same_pixels():
    """One simulated monocular map moved, turned and scaled: the pixels stay. One camera moved alone: they do not."""
    ex = ba.synthetic_scene(n_cams=6, n_pts=60, seed=3)
    p, s = ex["prob"], ex["truth"]

    def moved(eps, scale):
        """The copy of the state after X -> scale * G X, T_CW -> T_CW G^-1 with the camera translations scaled."""
        G = lie.exp_se3(np.asarray(eps, float))
        T = s.T @ inv_T(G)
        T[:, :3, 3] *= scale
        return ba.State(T, scale * (s.X @ G[:3, :3].T + G[:3, 3]))

    copies = [s, moved([33, 0, -4, 0, 0.6, 0], 1.0), moved([-37, 0, -8, 0, -0.3, 0], 0.55)]
    F = [ba.cost(p, c) for c in copies]
    assert np.ptp(F) < 1e-8 * F[0]
    f, ax = plt.subplots(1, 2, figsize=(9, 4.0), width_ratios=(2.1, 1), gridspec_kw=dict(wspace=0.28))
    for c, col, mk, name in zip(copies, (REF, C[0], C[1]), "oss", ("the map", "moved and turned", "moved, turned,\nmade smaller")):
        o, m = centres(c.T), c.X.mean(0)
        ax[0].plot(c.X[:, 0], c.X[:, 2], ".", color=col, ms=4)
        ax[0].plot(o[:, 0], o[:, 2], ls="-", marker=mk, color=col, ms=6, lw=1.2)
        ax[0].annotate(name, (m[0], c.X[:, 2].max()), textcoords="offset points", xytext=(0, 7), ha="center", va="bottom", color=REF)
    ax[0].set_aspect("equal"); ax[0].set_ylim(None, 15); ax[0].set_xlim(-32, 42); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("z (m)")
    t = np.linspace(-0.05, 0.05, 41)
    e = np.array([1.0, 0, 0, 0, 0, 0])

    def one(x):
        T = s.T.copy(); T[3] = T[3] @ lie.exp_se3(x * e)
        return ba.cost(p, ba.State(T, s.X))
    ax[1].plot(100 * t, [ba.cost(p, moved(x * e, 1.0)) for x in t], color=C[0], lw=2.4)
    ax[1].plot(100 * t, [one(x) for x in t], color=C[1], ls="--", lw=2.4)
    ax[1].set_xlabel("move along x (cm)"); ax[1].set_ylabel("cost F"); ax[1].set_ylim(0, None)
    ax[1].annotate("the whole map moves", (0, F[0]), textcoords="offset points", xytext=(0, -16), ha="center", color=REF)
    ax[1].annotate("camera 3\nmoves alone", (0, 0.9 * one(t[-1])), ha="center", va="bottom", color=REF)
    R.fig(f, "same-pixels")


def outliers_leak():
    """Residuals in one image after least squares and after Cauchy, with a tenth of the observations wrong."""
    ex = ba.synthetic_scene(n_cams=10, n_pts=400, outliers=0.1, seed=7)
    p, bad = ex["prob"], ex["outlier"]
    f, ax = plt.subplots(1, 2, figsize=(9, 4.0), sharey=True)
    k = p.ci == 5
    med = []
    for a, kern, name in ((ax[0], opt.L2, "least squares"), (ax[1], opt.cauchy(np.sqrt(5.991)), "Cauchy")):
        s, _ = ba.solve(p, ex["init"], kernel=kern, fixed=[0, 1])
        r = p.residual(s)
        med.append(np.median(np.linalg.norm(r[~bad], axis=1)))
        w = k & ~bad
        a.add_collection(LineCollection(np.stack([p.z[w], p.z[w] + 5 * r[w]], 1), colors=C[1], lw=1.6, zorder=2))
        a.plot(*p.z[w].T, ".", color=REF, ms=3.5, zorder=3); a.plot(*p.z[k & bad].T, "x", color=GREY, ms=5, zorder=1)
        a.set_aspect("equal"); a.set_xlim(340, 880); a.set_ylim(440, -70); a.set_xlabel("u (px)")
        a.set_title(name, fontsize=11)
    assert 0.8 * 1.1774 < med[1] < 1.1774 < med[0]                               # median of a Rayleigh variable, sigma 1 px, minus fitted freedom
    ax[0].set_ylabel("v (px)")
    R.fig(f, "outliers-leak")


def one_window():
    """The local problem at keyframe 40 of KITTI 00 from above: what moves, what is held, and which points tie them."""
    cal = datasets.kitti_calib("00")
    K, (F, B) = cal["P0"][:, :3], cam.stereo_from_P(cal["P0"], cal["P1"])
    read = lambda i, c: cv2.imread(str(datasets.kitti_dir() / f"image_{c}" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
    _, st = ba.stereo_vo_ba(((read(i, 0), read(i, 1)) for i in range(160)), K, B, window=10, iters=5, snap=40)
    kfT, X, ob = st["snap"]
    p, s, cams, pts, held, _ = ba.local_problem(kfT, X, ob, K, B, 10)
    assert (len(cams), len(held), len(pts)) == (19, 9, 4317)                     # the title of the arrow figure
    o = centres(s.T)
    seen_held = np.zeros(len(pts), bool); seen_held[p.pj[np.isin(p.ci, held)]] = True
    f, ax = plt.subplots(figsize=(8.8, 5.4))
    for w, col, mk, name in ((~seen_held, C[0], ".", "only the window sees it"), (seen_held, C[1], "x", "a held keyframe sees it too")):
        ax.plot(s.X[w, 0], s.X[w, 2], ls="", marker=mk, color=col, ms=3.5, zorder=3, label=name)
    n = len(held)
    ax.plot(o[n:, 0], o[n:, 2], "-o", color=REF, ms=6, lw=1, zorder=4); ax.plot(o[:n, 0], o[:n, 2], "-o", color=REF, mfc="white", ms=6, lw=1, zorder=4)
    ax.set_xlim(-14, 76); ax.set_ylim(64, 116)
    ax.annotate("held keyframes", (o[n // 2, 0], o[n // 2, 2]), textcoords="offset points", xytext=(12, -8), color=REF)
    ax.annotate("window keyframes", (o[-3, 0], o[-3, 2] - 0.6), xytext=(15, 77.4), color=REF, arrowprops=dict(arrowstyle="-", color=REF, lw=0.9), zorder=5)
    ax.legend(title="map points", loc="lower right", markerscale=2.2, frameon=False, alignment="left")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
    R.fig(f, "one-window")


if __name__ == "__main__":
    for g in (rays_that_meet, point_held_or_free, same_pixels, outliers_leak, one_window):
        g()
