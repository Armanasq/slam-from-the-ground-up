"""The drawings of chapter 31 that need no network. Usage: python chapters/31-learned-slam/figures.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import datasets, lie
from slamfoundry import eval as ev

R = Results(__file__)
GREY = "#8a8a8a"
BOOK = json.loads((R.dir / "results.json").read_text())["values"]


def moving_minimum():
    """The weighted mean of the text: the cost for three weights, and the place of its minimum against the weight."""
    y, w2 = np.array([1.0, 3.0]), 3.0

    def mean(w1):
        return (w1 * y[0] + w2 * y[1]) / (w1 + w2)
    H = 1.0 + w2
    slope = -(mean(1.0) - y[0]) / H
    assert abs(slope + 0.375) < 1e-12 and abs(-(mean(1.0) - y[1]) / H - 0.125) < 1e-12    # worked by hand in the text
    f, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    x = np.linspace(0.6, 3.4, 200)
    for w1, c, ls in ((0.0, C[2], "-."), (1.0, C[0], "-"), (4.0, C[1], "--")):
        E = lambda q: 0.5 * (w1 * (q - y[0])**2 + w2 * (q - y[1])**2)
        ax[0].plot(x, E(x), color=c, ls=ls)
        ax[0].plot(mean(w1), E(mean(w1)), "o", color=c)
        ax[0].annotate(f"$w_1 = {w1:.0f}$", (mean(w1), E(mean(w1))), textcoords="offset points", xytext=(0, -16 if w1 < 2 else 9), ha="center", color=REF)
        ax[1].plot(w1, mean(w1), "o", color=c, zorder=4)
    ax[0].set_ylim(-0.9, 7); ax[0].set_xlabel("x"); ax[0].set_ylabel("cost E(x)")
    w = np.linspace(0, 6, 200)
    ax[1].plot(w, mean(w), color=REF)
    ax[1].plot(1 + np.array([-1, 2.2]), 2.5 + slope * np.array([-1, 2.2]), color=GREY, ls="--")
    ax[1].annotate("the minimum, solved\nagain for every weight", (3, mean(3)), textcoords="offset points", xytext=(4, 14), color=REF)
    ax[1].annotate("slope at $w_1 = 1$\nfrom $-H^{-1}\\,\\partial g/\\partial w_1$", (0.35, 1.72), color=REF)
    ax[1].set_xlabel("weight $w_1$ of the measurement at 1"); ax[1].set_ylabel("$x^*$"); ax[1].set_ylim(1.4, 3.1)
    f.tight_layout()
    R.fig(f, "moving-minimum")


def patch_lines():
    """What one inverse depth per patch can reach: the depths alone, then the depths and the pose, against the targets."""
    rng = np.random.default_rng(3)
    K = np.array([[320.0, 0, 320], [0, 320, 240], [0, 0, 1]])
    g = np.stack(np.meshgrid(np.linspace(200, 580, 4), np.linspace(80, 400, 3)), -1).reshape(-1, 2) + rng.uniform(-28, 28, (12, 2))
    ray = np.c_[g, np.ones(12)] @ np.linalg.inv(K).T
    true_d = rng.uniform(0.2, 0.6, 12)
    T_true = lie.exp_se3(np.r_[-0.5, 0.08, -0.12, np.radians([1.0, -3.0, 2.0])])
    T0 = T_true @ lie.exp_se3(np.r_[0.05, -0.04, 0.0, np.radians([-3.5, 2.5, -4.0])])

    def proj(T, d):
        X = ray @ T[:3, :3].T + np.asarray(d)[..., None] * T[:3, 3]
        return (X @ K.T)[..., :2] / X[..., 2:]
    target = proj(T_true, true_d)
    w = np.ones(12)
    target[5] += [60, 48]; w[5] = 0.02                    # one bad revision, which the confidence marks as bad
    d0 = np.full(12, 0.4)

    def solve(T, d, pose, steps=12):
        T, d = T.copy(), d.copy()
        n = 6 if pose else 0
        for _ in range(steps):
            r = (proj(T, d) - target).ravel()
            J = np.zeros((24, n + 12))
            h = 1e-6
            for k in range(n):
                e = np.eye(6)[k] * h
                J[:, k] = ((proj(T @ lie.exp_se3(e), d) - proj(T @ lie.exp_se3(-e), d)) / (2 * h)).ravel()
            for k in range(12):
                e = np.eye(12)[k] * h
                J[:, n + k] = ((proj(T, d + e) - proj(T, d - e)) / (2 * h)).ravel()
            W = np.repeat(w, 2)
            H = J.T @ (W[:, None] * J) + 1e-3 * np.eye(n + 12)
            s = -np.linalg.solve(H, J.T @ (W * r))
            if pose:
                T = T @ lie.exp_se3(s[:6])
            d = d + s[n:]
        return T, d
    f, ax = plt.subplots(1, 2, figsize=(9, 4.0), sharey=True)
    far = np.linspace(0, 1.0, 60)
    good = w > 0.5
    left = []
    for a, pose, name in ((ax[0], False, "depths only"), (ax[1], True, "depths and pose")):
        T, d = solve(T0, d0, pose)
        p = proj(T, d)
        left.append(np.abs(p - target)[good].max())
        for k in range(12):
            L = np.array([proj(T, np.full(12, s))[k] for s in far])
            a.plot(*L.T, color=GREY, lw=1)
            a.plot(*np.c_[p[k], target[k]], color=C[1], lw=1.4)
        a.plot(*target[good].T, "x", color=REF, ms=7, mew=1.8, ls="none", label="where the network puts it")
        a.plot(*target[~good].T, "x", color=C[3], ms=7, mew=1.8, ls="none", label="the same, confidence 0.02")
        a.plot(*p.T, "o", color=C[0], ms=5, ls="none", label="reprojected patch")
        a.set_xlim(0, 640); a.set_ylim(480, 0); a.set_aspect("equal"); a.set_xlabel("u (px)"); a.set_title(name)
    assert left[0] > 5 and left[1] < 0.5                 # noise-free targets: the right pose must reach all of them
    ax[0].set_ylabel("v (px)")
    f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    f.tight_layout(rect=(0, 0.07, 1, 1))
    R.fig(f, "patch-lines")


def camera_and_body():
    """EuRoC V2_01: the paths of the body and of its left camera, and the error of a perfect camera against the body."""
    t, T, _ = datasets.euroc_groundtruth("V2_01_easy")
    T_BC = datasets.yaml_T(datasets.euroc_dir("V2_01_easy") / "cam0" / "sensor.yaml")
    cam = T @ T_BC
    assert abs(np.linalg.norm(T_BC[:3, 3]) - 0.0689) < 1e-4                  # by hand from cam0/sensor.yaml
    A, _ = ev.align(T, cam, "sim3")
    e, rms = ev.ate(T, A)
    assert abs(1e3 * rms - float(BOOK["v201_lever_floor_mm"])) < 0.06
    t = t - t[0]
    yaw = np.unwrap(np.arctan2(T[:, 1, 0], T[:, 0, 0]))
    n = int(3.0 / np.median(np.diff(t)))
    i = np.argmax(np.abs(yaw[n:] - yaw[:-n]))            # the three seconds with the largest turn
    s = slice(i, i + n)
    f, ax = plt.subplots(1, 2, figsize=(9, 3.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    B, P = 100 * T[s, :2, 3], 100 * cam[s, :2, 3]
    o = B.mean(0)
    B, P = B - o, P - o
    for k in range(0, n, n // 14):
        ax[0].plot(*np.c_[B[k], P[k]], color=GREY, lw=1)
    ax[0].plot(*B.T, color=REF, label="body (IMU)"); ax[0].plot(*P.T, color=C[0], ls="--", label="left camera")
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x (cm)"); ax[0].set_ylabel("y (cm)"); ax[0].legend()
    ax[0].set_title(f"{abs(np.degrees(yaw[i + n] - yaw[i])):.0f}° of turn in 3 s, from above")
    ax[1].plot(t, 1e3 * e, color=C[0], lw=1.1)
    ax[1].axhline(1e3 * rms, color=C[1], ls="--"); ax[1].axhline(68.9, color=REF, ls=":")
    ax[1].set_ylim(0, 100); ax[1].set_xlim(0, t[-1]); ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("error after Sim(3) (mm)")
    ax[1].annotate("lever arm", (t[-1], 68.9), textcoords="offset points", xytext=(0, 4), ha="right", color=REF)
    ax[1].annotate("rms", (t[-1], 1e3 * rms), textcoords="offset points", xytext=(5, -3), color=REF, annotation_clip=False)
    ax[1].set_title("a perfect camera, scored against the body")
    f.tight_layout()
    R.fig(f, "camera-and-body")


def medians_of_five():
    """The held-out flights: twenty runs, and where a median of five of them can land."""
    rng = np.random.default_rng(0)
    m = np.median(rng.standard_normal((200000, 5)), axis=1)
    assert abs(m.std() - 0.5357) < 0.004                 # tabulated standard deviation of the median of five normal draws
    f, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True, sharey=True)
    for a, s, name in zip(ax, ("mh01", "mh03"), ("MH_01", "MH_03")):
        ours, theirs = (np.array(BOOK[f"{s}_{k}_mm"].split(", "), float) for k in ("runs", "authors_runs"))
        med = np.median(rng.choice(ours, (200000, 5)), axis=1)
        lo, hi = np.quantile(med, [0.005, 0.995])
        a.axvspan(lo, hi, color=C[0], alpha=0.13, lw=0)
        h, edge = np.histogram(med, np.arange(30, 185, 6))
        a.bar(edge[:-1], 0.85 * h / h.max(), 5.4, bottom=0.55, align="edge", color=C[0], alpha=0.75)
        a.plot(ours, np.full(20, 0.0), "o", color=C[0], ms=6, alpha=0.65, mew=0)
        a.plot(theirs, np.full(5, -0.55), "s", mfc="none", mec=C[1], ms=6)
        p = float(BOOK[f"{s}_paper_mm"])
        a.axvline(p, color=REF, ls="--", lw=1.3)
        a.annotate("Table 2", (p, 1.62), textcoords="offset points", xytext=(4, -4), color=REF)
        a.set_title(name); a.set_xlabel("ATE (mm)"); a.set_ylim(-0.9, 1.7); a.grid(axis="y", visible=False)
    ax[0].set_yticks([-0.55, 0, 0.95], ["the authors' 5 runs", "our 20 runs", "medians of 5\nof our runs"])
    f.tight_layout()
    R.fig(f, "medians-of-five")


for draw in (moving_minimum, patch_lines, camera_and_body, medians_of_five):
    draw()
