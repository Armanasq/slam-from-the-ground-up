"""The drawings of chapter 34 that need no data. Usage: python chapters/34-failure-atlas/figures.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import lie

R = Results(__file__)
GREY = "#8a8a8a"


def residual_fields():
    """The residual each of three faults leaves at the features of one keyframe, exact pinhole projections."""
    F, W, H, mag = 458.0, 752, 480, 10
    c = np.array([W / 2, H / 2])
    u, v = np.meshgrid(np.linspace(75, W - 75, 8), np.linspace(55, H - 55, 6))
    px = np.c_[u.ravel(), v.ravel()]
    x = (px - c) / F

    def turn(x, d):
        X = np.c_[x, np.ones(len(x))] @ lie.exp_so3(-np.asarray(d)).T            # the camera turns by d, the points stay
        return F * (X[:, :2] / X[:, 2:] - x)
    assert abs(turn(np.zeros((1, 2)), [0, 0.005, 0])[0, 0] + 2.29) < 1e-3          # by hand in the text
    k1 = F * 0.02 * (x**2).sum(1)[:, None] * x
    assert abs(np.linalg.norm(F * 0.02 * ((c / F)**2).sum() * (c / F)) - 8) < 0.6   # "8 px at the corner"
    g = np.random.default_rng(2)
    noise = g.normal(0, 0.3, px.shape)
    q = np.array([480.0, 290.0]) + g.uniform(-1, 1, (25, 2)) * [70, 55]
    f, ax = plt.subplots(1, 3, figsize=(9, 2.75), sharey=True)
    for a, p, r, name in ((ax[0], px, turn(x, [0, 0.005, 0]) + noise, "camera stamped 10 ms early"),
                          (ax[1], px, k1 + noise, "$k_1$ wrong by 0.02"),
                          (ax[2], px, noise, "an object that moves")):
        a.quiver(*p.T, *(mag * r).T, angles="xy", scale_units="xy", scale=1, color=C[0], width=0.007)
        a.set_xlim(0, W); a.set_ylim(H, 0); a.set_aspect("equal"); a.set_title(name); a.set_xlabel("u (px)"); a.grid(False)
        a.set_xticks([0, 250, 500, 750])
    r = np.tile([F * 0.05 / 2.5, 0], (len(q), 1)) + g.normal(0, 0.3, q.shape)       # 0.5 m/s for 0.1 s at 2.5 m
    ax[2].quiver(*q.T, *(mag * r).T, angles="xy", scale_units="xy", scale=1, color=C[1], width=0.007)
    ax[0].set_ylabel("v (px)")
    f.tight_layout()
    R.fig(f, "residual-fields")


def after_the_solve():
    """One loop on a chain in one dimension, the odometry between its ends three times as uncertain as the loop."""
    n, sl = 12, 0.1
    so = np.sqrt(3 * sl**2 / n)
    g = np.random.default_rng(4)
    truth = np.sin(np.linspace(0, np.pi, n + 1))
    step = np.diff(truth) + 0.045 + g.normal(0, so, n)
    odo = np.r_[0, np.cumsum(step)]
    e = odo[-1]                                       # the loop says: back at the start
    A = np.vstack([(np.eye(n) - np.eye(n, k=-1)) / so, np.eye(n)[-1:] / sl])
    x = np.r_[0, np.linalg.lstsq(A, np.r_[step / so, 0], rcond=None)[0]]
    assert abs(x[-1] / e - 0.25) < 1e-9                # keeps Sl / (Sl + So) of the disagreement
    f, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(odo, color=C[0], marker="o", ms=4, label="odometry"); ax[0].plot(x, color=C[1], marker="s", ms=4, ls="--", label="after the solve")
    ax[0].axhline(0, color=REF, lw=1, ls=":")
    for y, k, c, name, ha in ((e, n + 0.45, C[0], "before", "left"), (x[-1], n + 0.45, C[1], "after", "left")):
        ax[0].annotate("", (k, y), (k, 0), arrowprops=dict(arrowstyle="<->", color=c, lw=1.4, shrinkA=0, shrinkB=0))
        ax[0].text(k + 0.25, y - 0.03 if k > n and name == "before" else y / 2, name, color=REF, va="center")
    ax[0].text(0.2, -0.09, "where the loop puts the last pose", color=REF, va="center")
    ax[0].set_xlim(-0.4, n + 2.9); ax[0].set_ylim(-0.2, None); ax[0].set_xticks(range(0, n + 1, 3))
    ax[0].set_xlabel("keyframe"); ax[0].set_ylabel("position (m)"); ax[0].legend(loc="lower center", bbox_to_anchor=(0.4, 0.1))
    E = g.normal(0, 2 * sl, (40000, 6))
    pre, post = (E**2).sum(1) / (4 * sl**2), ((E / 4)**2).sum(1) / sl**2
    assert abs(pre.mean() - 6) < 0.1 and np.allclose(post, pre / 4)
    b = np.linspace(0, 25, 76)
    ax[1].hist(pre, b, density=True, color=C[0], alpha=0.35); ax[1].hist(post, b, density=True, color=C[1], alpha=0.35)
    t = np.linspace(0.01, 25, 300)
    ax[1].plot(t, chi2.pdf(t, 6), color=REF, lw=1.4)
    ax[1].axvline(chi2.ppf(0.99, 6), color=REF, ls="--", lw=1.2)
    ax[1].annotate("99 % point", (chi2.ppf(0.99, 6), 0.3), textcoords="offset points", xytext=(5, 0), color=REF)
    ax[1].annotate("after the solve", (2.4, 0.42), color=REF); ax[1].annotate("before the solve", (7.2, 0.115), color=REF)
    ax[1].set_xlabel("statistic of a true loop, 6 degrees of freedom"); ax[1].set_ylabel("probability density")
    f.tight_layout()
    R.fig(f, "after-the-solve")


def correlated_drift():
    """Sums of one-step errors of the same size, independent and correlated, against the band that assumes independence."""
    n, s, rho = 75, 1.3, 0.95
    g = np.random.default_rng(1)
    w = g.standard_normal((4000, n))
    ar = np.zeros_like(w); ar[:, 0] = w[:, 0]
    for k in range(1, n):
        ar[:, k] = rho * ar[:, k - 1] + np.sqrt(1 - rho**2) * w[:, k]
    k = np.arange(1, n + 1)
    var = np.array([m + 2 * sum((m - j) * rho**j for j in range(1, m)) for m in k])     # variance of the sum, closed form
    f, ax = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for a, x, v, name, c in ((ax[0], w, k, "independent steps", C[0]), (ax[1], ar, var, "steps that resemble the last one", C[1])):
        S = s * np.cumsum(x, axis=1)
        assert np.abs(S.std(0) / (s * np.sqrt(v)) - 1).max() < 0.06
        a.fill_between(k, -2.576 * s * np.sqrt(k), 2.576 * s * np.sqrt(k), color="#dddddd", alpha=0.7, lw=0)
        a.plot(k, S[:25].T, color=c, lw=0.8, alpha=0.8)
        a.set_title(name); a.set_xlabel("keyframes since the start")
    ax[0].set_ylabel("accumulated error (mm)"); ax[0].set_ylim(-150, 150)
    ax[0].annotate("99 % band from\nthe one-step error", (60, 2.576 * s * np.sqrt(60)), textcoords="offset points", xytext=(-62, 42), color=REF,
                   arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    f.tight_layout()
    R.fig(f, "correlated-drift")


def scale_collapse():
    """The scale as a slope: metric second differences of position against the noisy ones of vision, one line per motion."""
    dt, sig, n = 0.25, 0.01, 400
    t = dt * np.arange(n)
    g = np.random.default_rng(3)
    w = 2 * np.pi / 8
    eight = np.c_[np.sin(w * t), 0.5 * np.sin(2 * w * t)]
    line = np.c_[0.5 * t, 0.1 * t]
    f, ax = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True, sharex=True)
    for a, p, c, name in ((ax[0], eight, C[0], "figure eight"), (ax[1], line, C[1], "constant velocity")):
        y = np.diff(p, 2, axis=0).ravel() + g.normal(0, 1e-3, 2 * (n - 2))
        x = np.diff(p + g.normal(0, sig, p.shape), 2, axis=0).ravel()
        s = (x @ y) / (x @ x)
        v = np.diff(p, 2, axis=0).var()
        assert abs(s - v / (v + 6 * sig**2)) < 0.03                 # a second difference carries 6 times the noise variance
        a.plot(100 * x, 100 * y, "o", color=c, ms=3, alpha=0.45, mew=0)
        u = np.array([-11, 11])
        a.plot(u, u, color=REF, lw=1.2, ls=":", label="true scale"); a.plot(u, s * u, color=REF, lw=1.8, label="fitted scale")
        a.set_title(name); a.set_xlabel("vision, 1 cm of noise (cm)"); a.set_aspect("equal")
    ax[1].legend(loc="upper left")
    ax[0].set_ylabel("accelerometer (cm)"); ax[0].set_xlim(-11, 11); ax[0].set_ylim(-8, 8)
    f.tight_layout()
    R.fig(f, "scale-collapse")


for draw in (residual_fields, after_the_solve, correlated_drift, scale_collapse):
    draw()
