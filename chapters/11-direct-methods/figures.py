"""The drawings of chapter 11, from two frames of KITTI 00 and one formula. Usage: python chapters/11-direct-methods/figures.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import camera as cam, datasets, direct

R = Results(__file__)
CAL = datasets.kitti_calib("00")
K, (F, B) = CAL["P0"][:, :3], cam.stereo_from_P(CAL["P0"], CAL["P1"])
cv2.setNumThreads(1)


def read(i, c=0):
    return cv2.imread(str(datasets.kitti_dir() / f"image_{c}" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)


def one_step_by_hand():
    """The five-pixel template of the text slides along nine pixels of KITTI: where it lies after each step, and the cost it goes down."""
    I = np.array([35, 41, 45, 55, 67, 72, 77, 88, 105.0])               # row 142, columns 1076 to 1084
    assert np.array_equal(I, read(1000)[142, 1076:1085])
    col, T, x = np.arange(1076, 1085), I[2:7], np.arange(5)
    J, at = (I[3:8] - I[1:6]) / 2, lambda q: np.interp(q, col, I)
    p = [0.0]
    for _ in range(3):
        r = at(1077 + x + p[-1]) - T
        p.append(p[-1] - direct.ic_step(J[:, None], r, np.array([[J @ J]]))[0])
    assert np.allclose(p[1:], [0.9208, 0.9937, 0.9995], atol=6e-5)      # by hand in the text
    f, ax = plt.subplots(1, 2, figsize=(8.8, 3.7), gridspec_kw=dict(width_ratios=(1.45, 1)))
    a = ax[0]
    a.plot(col, I, color=REF, marker=".", ms=6)
    for q, c, m, name in ((p[0], C[1], "s", "$p = 0$"), (p[1], C[0], "o", "$p = 0.921$")):
        u = 1077 + x + q
        a.vlines(u, T, at(u), color=c, lw=1.4)
        a.plot(u, T, m, color=c, ms=6, label=f"template at {name}", ls="")
    a.legend(loc="upper left"); a.set_xlabel("column of the image"); a.set_ylabel("grey level"); a.set_xticks(col[::2])
    g = np.linspace(-0.9, 2.9, 300)
    cost = lambda q: ((at(1077 + x + q) - T)**2).sum()
    ax[1].plot(g, [cost(q) for q in g], color=REF)
    ax[1].plot(p[0], cost(p[0]), "s", color=C[1], ms=6); ax[1].plot(p[1], cost(p[1]), "o", color=C[0], ms=6)
    ax[1].annotate("start", (p[0], cost(p[0])), textcoords="offset points", xytext=(8, 2), color=REF)
    ax[1].annotate("one step", (p[1], cost(p[1])), textcoords="offset points", xytext=(0, 12), ha="center", color=REF)
    ax[1].set_xlabel("shift p (px)"); ax[1].set_ylabel("cost (grey levels²)"); ax[1].set_ylim(-40, None)
    f.tight_layout()
    R.fig(f, "one-step-by-hand")


def descent_images():
    """The template and the six columns of its Jacobian, as images."""
    img = read(1000).astype(float)
    cx, cy, h = 122, 108, 48                                            # a window on the left house, 97 x 97 px
    T = img[cy - h:cy + h + 1, cx - h:cx + h + 1]
    gy, gx = np.gradient(cv2.GaussianBlur(img, (0, 0), 1.0))
    g = np.stack([q[cy - h:cy + h + 1, cx - h:cx + h + 1].ravel() for q in (gx, gy)], 1)
    y, x = np.mgrid[-h:h + 1, -h:h + 1]
    J = np.einsum("ni,nij->nj", g, direct.affine_jacobian(np.stack([x.ravel(), y.ravel()], 1).astype(float)))
    f, ax = plt.subplots(1, 7, figsize=(9, 1.9))
    names = ("$p_1$: x stretch", "$p_2$: y shear", "$p_3$: x shear", "$p_4$: y stretch", "$p_5$: x shift", "$p_6$: y shift")
    assert np.abs(J[(x == 0).ravel()][:, :2]).max() == 0 and np.abs(J[(y == 0).ravel()][:, 2:4]).max() == 0   # a stretch leaves its axis where it is
    ax[0].imshow(T, cmap="gray"); ax[0].set_title("template", fontsize=9)
    for a, column, name in zip(ax[1:], J.T, names):
        m = np.percentile(np.abs(column), 98)
        a.imshow(column.reshape(T.shape), cmap="RdBu_r", vmin=-m, vmax=m); a.set_title(name, fontsize=9)
    for a in ax:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(True)
    f.tight_layout(w_pad=0.6)
    R.fig(f, "descent-images")


def residual_maps():
    """The photometric residuals of the call site in the text, before and after the alignment."""
    I1, I2 = read(1000), read(1001)
    u, z = direct.select_points(I1, direct.stereo_depth(I1, read(1000, 1), F, B))
    T, (a, b), _ = direct.align_se3(I1, I2, u, z, K)
    assert len(u) == 1249 and np.abs(1000 * T[:3, 3] - [0.4, 9.2, -932.0]).max() < 0.06      # printed in the text
    X = direct.backproject(u, z, K)
    f, ax = plt.subplots(2, 1, figsize=(9, 5.0))
    f.subplots_adjust(left=0.01, right=0.88, bottom=0.01, top=0.95, hspace=0.12)
    for axi, M, (aa, bb), name in ((ax[0], np.eye(4), (0, 0), "no motion"), (ax[1], T, (a, b), "aligned")):
        q = cam.project(X @ M[:3, :3].T + M[:3, 3], K)
        ok = direct.inside(q, I2.shape)
        r = direct.bilinear(I2.astype(float), q[ok, 0], q[ok, 1]) - np.exp(aa) * I1[u[ok, 1].astype(int), u[ok, 0].astype(int)] - bb
        axi.imshow(I2, cmap="gray", alpha=0.35, vmin=0, vmax=255)
        s = axi.scatter(*q[ok].T, c=r, cmap="RdBu_r", vmin=-60, vmax=60, s=11, edgecolors="#777777", linewidths=0.3)
        axi.set_title(name, loc="left"); axi.set_xticks([]); axi.set_yticks([]); axi.grid(False); axi.set_xlim(0, 1240); axi.set_ylim(375, 0)
    f.colorbar(s, cax=f.add_axes([0.9, 0.2, 0.016, 0.6]), label="residual (grey levels)")
    R.fig(f, "residual-maps")


def brightness_moves_the_minimum():
    """The photometric error of one template along a shift, when the second image is the same picture with 0.6 of the contrast, plus 15."""
    img = read(1000).astype(float)
    cx, cy, h = 284, 312, 20                                            # chosen because the minimum moves here
    y, x = np.mgrid[-h:h + 1, -h:h + 1].reshape(2, -1)
    T, I2, s = img[cy + y, cx + x], 0.6 * img + 15, np.arange(-10, 10.1, 0.25)
    const, model = [], []
    for q in s:
        v = direct.bilinear(I2, (cx + x + q).astype(float), (cy + y).astype(float))
        gain, bias = np.polyfit(T, v, 1)
        const.append(np.sqrt(np.mean((v - T)**2))); model.append(np.sqrt(np.mean((v - gain * T - bias)**2)))
        if q == 0:
            assert abs(gain - 0.6) < 1e-9 and abs(bias - 15) < 1e-6 and model[-1] < 1e-6             # the change that was made
    f, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(s, const, color=C[1], ls="--", lw=2); ax.plot(s, model, color=C[0], lw=2)
    for y_, c, m in ((const, C[1], "s"), (model, C[0], "o")):
        ax.plot(s[np.argmin(y_)], min(y_), m, color=c, ms=7, zorder=4)
    ax.axvline(0, color=REF, ls=":", lw=1.4)
    ax.annotate("the true shift", (0, 110), textcoords="offset points", xytext=(8, 0), color=REF, va="center")
    ax.annotate("same grey levels assumed", (9.8, const[-1]), textcoords="offset points", xytext=(0, 9), ha="right", color=REF)
    ax.annotate("gain and bias fitted", (9.8, model[-1]), textcoords="offset points", xytext=(0, 9), ha="right", color=REF)
    ax.set_ylim(-4, 1.18 * max(const)); ax.set_xlabel("shift of the template (px)"); ax.set_ylabel("RMS error (grey levels)")
    f.tight_layout()
    R.fig(f, "brightness-moves-the-minimum")


def what_n_pairs_resolve():
    """The deficit a one-sided paired test finds with 80 % power, against the number of pairs."""
    def detects(n, psi):                                                # n delta^2 = (1.645 sqrt(psi) + 0.842 sqrt(psi - delta^2))^2
        return brentq(lambda d: n * d * d - (1.645 * np.sqrt(psi) + 0.842 * np.sqrt(psi - d * d))**2, 1e-6, psi)
    assert abs(detects(200, 0.05) - 0.0391) < 1e-4                      # by hand: (1.645 * 0.2236 + 0.842 * 0.2203)^2 / 200
    f, ax = plt.subplots(figsize=(7, 3.7))
    for psi, c, ls in ((0.15, C[1], "--"), (0.05, C[0], "-")):
        n0 = (1.645 + 0.842 * np.sqrt(1 - psi))**2 / psi                # delta = psi: with fewer pairs not even a wholly one-sided disagreement is enough
        n = np.geomspace(1.0001 * n0, 2000, 100)
        d = [100 * detects(k, psi) for k in n]
        ax.loglog(n, d, color=c, ls=ls, lw=2); ax.plot(n[0], d[0], "o", color=c, ms=6)
        ax.annotate(f"disagree on {100 * psi:.0f} %", (n[0], d[0]), textcoords="offset points", xytext=(9, 4) if psi > 0.1 else (-4, -13), ha="left" if psi > 0.1 else "right", color=REF)
    n = np.array([10, 2000])
    ax.loglog(n, 100 / n, color=REF, ls=":", lw=1.6)
    ax.annotate("one pair", (80, 100 / 80), textcoords="offset points", xytext=(5, 3), color=REF)
    for k in (20, 200):
        ax.axvline(k, color="#999999", lw=1)
    ax.set_xlim(10, 2000); ax.set_ylim(0.3, 30)
    ax.set_xticks([10, 20, 50, 200, 500, 2000], ["10", "20", "50", "200", "500", "2000"]); ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"]); ax.minorticks_off()
    ax.set_xlabel("number of pairs"); ax.set_ylabel("smallest deficit found (% of pairs)")
    f.tight_layout()
    R.fig(f, "what-n-pairs-resolve")


for draw in (one_step_by_hand, descent_images, residual_maps, brightness_moves_the_minimum, what_n_pairs_resolve):
    draw()
