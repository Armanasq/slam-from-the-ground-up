"""The drawings of chapter 27 that need no data. Usage: python chapters/27-radar-events/figures.py"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Ellipse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scratch                                                  # the event film of "Write it yourself"
from _common import C, REF, Results, plt
from slamfoundry import exotic as ex

R = Results(__file__)


def doppler_cosine():
    """The four returns of the hand example: from above, and as radial velocity against azimuth."""
    az = np.radians([0.0, 30.0, -30.0, 10.0])
    vr = np.array([-7.95, -7.22, -6.65, 1.60])
    u = np.c_[np.cos(az), np.sin(az)]
    v3, v4 = ex.doppler_ls(u[:3], vr[:3]), ex.doppler_ls(u, vr)
    np.testing.assert_allclose(np.r_[v3, v4], [7.985, 0.570, 5.38, -1.72], atol=5e-3)      # the numbers worked by hand
    f, ax = plt.subplots(1, 2, figsize=(9, 3.7), width_ratios=(1, 1.15))
    for q, w, c in zip(u, vr, (C[0], C[0], C[0], C[1])):
        ax[0].plot([0, 13.5 * q[0]], [0, 13.5 * q[1]], color="#b5b5b5", lw=0.8)
        ax[0].annotate("", (11 + w) * q, 11 * q, arrowprops=dict(arrowstyle="-|>", color=c, lw=2, shrinkA=0, shrinkB=0))
        ax[0].plot(*(11 * q), "o" if c == C[0] else "s", color=c, ms=7)
    ax[0].plot(0, 0, ">", color=REF, ms=9)
    for a, w, q in zip((0, 30, -30, 10), vr, u):
        ax[0].annotate(f"{a}°".replace("-", "\N{MINUS SIGN}"), 14 * q, va="center", color=REF)
    ax[0].set_aspect("equal"); ax[0].set_xlim(-1, 16.5); ax[0].set_ylim(-8, 8); ax[0].set_xlabel("forward (m)"); ax[0].set_ylabel("left (m)")
    t = np.linspace(-60, 60, 200)
    T = np.c_[np.cos(np.radians(t)), np.sin(np.radians(t))]
    ax[1].plot(t, -T @ v3, color=C[0], label="fit to the three static returns")
    ax[1].plot(t, -T @ v4, color=C[1], ls="--", label="fit to all four")
    ax[1].plot(np.degrees(az[:3]), vr[:3], "o", color=C[0], ms=7)
    ax[1].plot(np.degrees(az[3]), vr[3], "s", color=C[1], ms=7)
    ax[1].annotate("crossing car", (10, 1.6), textcoords="offset points", xytext=(9, -4), color=REF)
    ax[1].set_xlabel("azimuth (°)"); ax[1].set_ylabel("radial velocity (m/s)"); ax[1].set_ylim(-9.5, 6.5); ax[1].legend(loc="upper left")
    f.tight_layout()
    R.fig(f, "doppler-cosine")


def event_staircase():
    """One pixel: its log intensity, the level it remembers and its events, seen continuously and through frames at 20 Hz."""
    t = np.linspace(0, 0.4, 4001)
    L = 0.75 * np.exp(-((t - 0.10) / 0.035)**2) + 0.55 * np.exp(-((t - 0.226) / 0.009)**2) + 0.62 / (1 + np.exp(-(t - 0.33) / 0.008))
    f, ax = plt.subplots(2, 1, figsize=(7.6, 5.2), sharex=True, sharey=True)
    n = []
    for a, k, name in ((ax[0], slice(None), "a pixel that watches all the time"), (ax[1], slice(None, None, 500), "events made from frames at 20 Hz")):
        x, y, te, p, last = ex.events_from_frames(L[k][:, None, None], t[k], 0.2)
        level = np.r_[0, np.cumsum(p) * 0.2] + L[0]
        assert abs(level[-1] - last[0, 0]) < 1e-9 and abs(L[-1] - level[-1]) < 0.2             # the sum of the events is the brightness, to within C
        n.append(len(te))
        a.plot(t, L, color=REF, lw=1.4)
        if k.step:
            a.plot(t[k], L[k], color="#888888", lw=1, ls=":", marker="s", ms=5)
        a.step(np.r_[0, te, t[-1]], np.r_[level, level[-1]], where="post", color=C[0], lw=1.6)
        for s, c, m in ((1, C[2], "^"), (-1, C[1], "v")):
            a.plot(te[p == s], np.full((p == s).sum(), -0.17), m, color=c, ms=8)
        a.set_ylabel("log intensity"); a.set_title(name); a.set_yticks(np.arange(0, 0.9, 0.2)); a.set_ylim(-0.27, 0.86)
    assert n[1] < n[0]
    ax[1].set_xlabel("time (s)")
    f.tight_layout()
    R.fig(f, "event-staircase")


def sharpest_image():
    """Contrast maximisation on the film of "Write it yourself": the events as they are, warped by the true motion, and the contrast of all motions."""
    true = np.array([30, -20])
    E = scratch.fire(*scratch.film(true))
    rng = np.random.default_rng(0)
    E = E + np.c_[rng.uniform(-0.5, 0.5, (len(E), 2)), 0 * E[:, 2:]]
    f, ax = plt.subplots(1, 3, figsize=(9.4, 3.5), width_ratios=(1, 1, 1.25))
    I = [scratch.gaussian_filter(scratch.image(scratch.warp(E, v), E[:, 3]), 1) for v in ((0, 0), true)]
    m = np.abs(I[1]).max() * 0.7
    for a, im, name in zip(ax, I, ("no warp", "warped by the true motion")):
        a.imshow(im, cmap="RdBu_r", vmin=-m, vmax=m, extent=(-16, 80, 80, -16))
        a.set_title(name); a.set_xlabel("x (px)"); a.grid(False)
    ax[0].set_ylabel("y (px)")
    g = np.arange(-60, 61, 4)
    S = np.array([[scratch.contrast(E, (x, y)) for x in g] for y in g])
    k = np.unravel_index(S.argmax(), S.shape)
    assert np.hypot(g[k[1]] - 30, g[k[0]] + 20) < 4                                           # the motion that made the film
    im = ax[2].pcolormesh(g, g, S, cmap="viridis", shading="nearest")
    ax[2].plot(*true, "+", color=C[1], ms=13, mew=2.2)
    ax[2].plot(0, 0, "o", color="white", ms=5)
    ax[2].set_aspect("equal"); ax[2].set_title("contrast of every motion"); ax[2].set_xlabel("motion in x (px/s)"); ax[2].set_ylabel("motion in y (px/s)"); ax[2].invert_yaxis(); ax[2].grid(False)
    f.colorbar(im, ax=ax[2], shrink=0.75, label="variance")
    f.tight_layout()
    R.fig(f, "sharpest-image")


def slow_mover():
    """300 scans of a radar at 10 m/s: velocity estimates against the predicted covariance, without and with a slow object."""
    rng, v = np.random.default_rng(0), np.array([10.0, 0, 0])
    cfg = ex.RADAR
    f, ax = plt.subplots(1, 2, figsize=(9, 3.9), width_ratios=(1, 1.1))
    for own, c, m in ((0.0, C[0], "o"), (0.35, C[1], "x")):
        out = []
        for _ in range(300):
            az, el = rng.uniform(-cfg["fov_az"], cfg["fov_az"], 400), rng.uniform(-cfg["fov_el"], cfg["fov_el"], 400)
            slow = (np.arange(400) < 40) if own else np.zeros(400, bool)
            az[slow] = np.radians(25) + rng.normal(0, np.radians(1.5), slow.sum())
            vr = -ex.unit_rays(az, el) @ v + own * slow + rng.normal(0, cfg["sig_vr"], 400)
            a, e = az + rng.normal(0, cfg["sig_az"], 400), el + rng.normal(0, cfg["sig_el"], 400)
            w, ok = ex.doppler_ransac(ex.unit_rays(a, e), vr, 0.5, 30, rng)
            out.append(w)
        out = np.array(out) - v
        if own:
            r = vr + ex.unit_rays(a, e) @ w
            ax[0].plot(np.degrees(a[~slow]), r[~slow], ".", color=C[0], ms=4)
            ax[0].plot(np.degrees(a[slow]), r[slow], "x", color=C[1], ms=5)
        S = ex.doppler_cov(az, el, v)[:2, :2]
        nees = np.einsum("ij,jk,ik->i", out[:, :2], np.linalg.inv(S), out[:, :2])
        if not own:
            assert abs((nees < 5.991).mean() - 0.95) < 0.04                                     # chi-square with 2 degrees of freedom
            l, V = np.linalg.eigh(S)
            ax[1].add_patch(Ellipse((0, 0), *(2 * np.sqrt(5.991 * l)), angle=np.degrees(np.arctan2(V[0, 0], V[1, 0])), fill=False, color=REF, lw=1.8, zorder=5))
        ax[1].plot(out[:, 1], out[:, 0], m, color=c, ms=3.5, mew=1)
    for g in (-0.5, 0.5):
        ax[0].axhline(g, color=REF, ls="--", lw=1)
    ax[0].set_xlabel("azimuth (°)"); ax[0].set_ylabel("residual (m/s)"); ax[0].set_ylim(-0.72, 0.72)
    ax[0].annotate("gate of RANSAC", (-39, 0.53), color=REF)
    ax[1].annotate("all returns static,\nand the prediction", (0.0, 0.0), xytext=(-0.005, 0.03), ha="center", color=REF)
    ax[1].annotate("with a slow object", (-0.09, -0.063), ha="center", color=REF)
    ax[1].set_ylabel("error forward (m/s)"); ax[1].set_xlabel("error to the left (m/s)"); ax[1].set_ylim(-0.08, 0.06); ax[1].set_aspect("equal")
    f.tight_layout()
    R.fig(f, "slow-mover")


for draw in (doppler_cosine, event_staircase, sharpest_image, slow_mover):
    draw()
