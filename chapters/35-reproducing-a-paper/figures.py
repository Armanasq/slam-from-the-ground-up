"""Drawings of chapter 35: the alignments, the median's interval and the verdict rule, from files the chapter already has.
Usage: python chapters/35-reproducing-a-paper/figures.py"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import datasets, repro
from slamfoundry import eval as ev

R = Results(__file__)
GREY = "#8a8a8a"
BOOK = json.loads((R.dir / "results.json").read_text())["values"]


def runs(key):
    return np.array([float(x) for x in BOOK[key].split(",")])


def cover(n, k):
    """Probability that the k-th smallest to the k-th largest of n draws hold the true median (eq-repro-median-ci)."""
    return 1 - 2 * sum(comb(n, j) for j in range(k)) / 2**n


def two_alignments():
    """The median V2_02 run from the side, after the yaw-only and the SE(3) alignment."""
    t_gt, T_gt, _ = datasets.euroc_groundtruth("V2_02_medium")
    t, T = repro.read_orbslam3_euroc(R.dir / "data" / "orbslam3_si_V2_02.txt")
    i, j = ev.associate(t_gt, t, 0.01)
    f, ax = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    G = T_gt[i, :3, 3]
    for a, mode, c, name in ((ax[0], "yaw", C[1], "yaw and translation"), (ax[1], "se3", C[0], "all of SE(3)")):
        A, (_, Q, _) = ev.align(T_gt[i], T[j], mode)
        P = A[:, :3, 3]
        a.plot(G[:, 0], G[:, 2], color=REF, lw=2.2 if mode == "se3" else 1.4, label="ground truth")
        a.plot(P[:, 0], P[:, 2], color=c, ls="--", lw=1.2, label="ORB-SLAM3")
        up = Q[:, 2]                                                  # the z axis of the file's first frame, in the room
        s = P[0]
        a.annotate("", (s[0] + 1.2 * up[0], s[2] + 1.2 * up[2]), (s[0], s[2]), arrowprops=dict(arrowstyle="-|>", color=C[2], lw=2.4, shrinkA=0, shrinkB=0), zorder=6)
        a.set_title(name); a.set_aspect("equal"); a.set_xlabel("x (m)")
        tilt = np.degrees(np.arccos(up[2]))
        if mode == "se3":
            z = T_gt[i[0], 2, 2]                                      # the body's own tilt, from the ground truth alone
            assert abs(tilt - np.degrees(np.arccos(z))) < 1.5
        else:
            assert abs(tilt) < 1e-6                                   # yaw cannot tilt anything
    ax[0].set_ylabel("z, up (m)")
    h, n = ax[0].get_legend_handles_labels()
    f.legend([h[0], h[1], ax[1].lines[1]], [n[0], "ORB-SLAM3, yaw only", "ORB-SLAM3, SE(3)"], loc="lower center", ncol=3)
    f.tight_layout(rect=(0, 0.08, 1, 1))
    R.fig(f, "two-alignments")


def median_interval():
    """Thirty repetitions of ten runs against the true median they come from, and the coverage for every number of runs."""
    assert np.allclose([cover(10, 1), cover(10, 2), cover(10, 3), cover(5, 1)], [0.9980, 0.9785, 0.8906, 0.9375], atol=5e-5)
    g = np.random.default_rng(12)
    m, sd = 30.0, 0.5                                                 # a skewed spread with median 30 mm
    x = np.sort(m * np.exp(sd * g.standard_normal((30, 10))), axis=1)
    f, ax = plt.subplots(1, 2, figsize=(9, 3.7), gridspec_kw=dict(width_ratios=[1.35, 1]))
    k = np.arange(30)
    hit = (x[:, 2] <= m) & (m <= x[:, 7])
    for ok, c in ((True, C[0]), (False, C[1])):
        q = hit == ok
        ax[0].vlines(k[q], x[q, 2], x[q, 7], color=c, lw=4, alpha=0.55, label="third to eighth run" if ok else "the same, missing the median")
    ax[0].plot(np.repeat(k, 10), x.ravel(), "o", color=REF, ms=2.2)
    ax[0].axhline(m, color=REF, ls="--", lw=1.2)
    ax[0].set_yscale("log"); ax[0].set_yticks([10, 20, 30, 50, 100], ["10", "20", "30", "50", "100"]); ax[0].minorticks_off()
    ax[0].set_ylim(6, 260)
    ax[0].set_xlabel("experiment of ten runs"); ax[0].set_ylabel("ATE (mm)"); ax[0].legend(loc="upper left", ncol=2, columnspacing=1.0)
    for kk, c, ls, mk, name in ((1, C[0], "-", "o", "smallest to largest"), (2, C[1], "--", "s", "second to second last"), (3, C[2], "-.", "^", "third to third last")):
        n = np.arange(2 * kk + 1, 21)
        ax[1].plot(n, [cover(v, kk) for v in n], color=c, ls=ls, marker=mk, ms=4, label=name)
    ax[1].axhline(0.95, color=GREY, lw=0.8)
    ax[1].set_xticks([5, 10, 15, 20]); ax[1].set_ylim(0.2, 1.03)
    ax[1].set_xlabel("number of runs"); ax[1].set_ylabel("chance to hold the true median"); ax[1].legend(loc="lower right")
    f.tight_layout()
    R.fig(f, "median-interval")


def rule_power():
    """How often the verdict rule says 'reproduced', for a method q times worse, with ten or a hundred runs on each side."""
    d, g = runs("si_v203r_runs_mm"), np.random.default_rng(0)
    q = np.array([1, 1.1, 1.2, 1.35, 1.5, 1.75, 2, 2.5, 3])
    f, ax = plt.subplots(figsize=(6.6, 3.9))
    for np_, no, c, ls, mk, name in ((10, 10, C[0], "-", "o", "10 theirs, 10 ours"), (10, 100, C[1], "--", "s", "10 theirs, 100 ours"),
                                         (100, 100, C[2], "-.", "^", "100 theirs, 100 ours")):
        p = np.median(g.choice(d, (20000, np_)), axis=1)
        o = g.choice(d, (20000, no))
        y = []
        for s in q:
            m, lo, hi = np.median(o, axis=1) * s, o.min(1) * s, o.max(1) * s
            y.append(((lo <= p) & (p <= hi) & (m <= 1.5 * p) & (m >= p / 1.5)).mean())
        ax.plot(q, y, color=c, ls=ls, marker=mk, ms=5, label=name)
        if no == 10:
            assert abs(100 * y[0] - float(BOOK["rule_pass_1_pct"])) < 2 and abs(100 * y[4] - float(BOOK["rule_pass_15_pct"])) < 2
    ax.axvline(1.5, color=GREY, lw=1, ls=":")
    ax.set_xlabel("our method is q times worse"); ax.set_ylabel("called reproduced"); ax.set_ylim(0, 1.03); ax.legend()
    f.tight_layout()
    R.fig(f, "rule-power")


def v203_pooled():
    """Every stereo-inertial V2_03 run, by the way it was made, with the interval of the median of each set."""
    sets = [("ten, three at a time", runs("si_v203_runs_mm"), 2), ("five, one at a time", runs("d1_runs_mm"), 1),
            ("ten, quiet machine", runs("si_v203r_runs_mm"), 2)]
    sets.append(("all twenty-five", np.concatenate([s[1] for s in sets]), 8))
    f, ax = plt.subplots(figsize=(8, 3.4))
    ax.axvspan(24 / 1.5, 24 * 1.5, color="#dddddd", alpha=0.6, lw=0)
    ax.axvline(24, color=REF, ls="--", lw=1.3)
    for y, (name, x, k) in enumerate(sets):
        s = np.sort(x)
        lo, hi = s[k - 1], s[-k]
        ax.plot([lo, hi], [y + 0.24] * 2, color=C[1], lw=2.4, solid_capstyle="butt")
        ax.plot(np.median(x), y + 0.24, "s", color=C[1], ms=7)
        ax.plot(x, np.full(len(x), y - 0.08), "o", color=C[0], ms=6, alpha=0.6, mew=0)
    assert len(sets[-1][1]) == 25 and abs(cover(25, 8) - 0.957) < 5e-4 and (round(lo), round(hi)) == (21, 38)      # the text's pooled interval
    ax.set_yticks(range(4), [s[0] for s in sets]); ax.set_ylim(3.6, -0.75); ax.grid(axis="y", visible=False)
    ax.set_xscale("log"); ax.set_xticks([20, 30, 50, 100, 200], ["20", "30", "50", "100", "200"]); ax.minorticks_off()
    ax.set_xlabel("ATE (mm)")
    ax.annotate("Table II", (24, -0.75), textcoords="offset points", xytext=(4, -10), color=REF)
    f.tight_layout()
    R.fig(f, "v203-pooled")


for draw in (two_alignments, median_interval, rule_power, v203_pooled):
    draw()
