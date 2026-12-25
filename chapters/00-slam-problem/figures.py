"""The drawings of chapter 00 that go with the hand calculations. Usage: python chapters/00-slam-problem/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import datasets, lie, opt, pose
from slamfoundry.eval import path_length

R = Results(__file__)


def one_wrong_turn():
    """KITTI 00 with the first step turned too far: by 10 degrees to see it, by 1 degree for the error."""
    T = datasets.kitti_poses("00")

    def turned(deg):
        dT = pose.inv_T(T[0]) @ T[1]
        dT[:3, :3] = pose.rotvec_to_R([0, np.radians(deg), 0]) @ dT[:3, :3]
        E = T.copy()
        E[1:] = T[0] @ dT @ pose.inv_T(T[1]) @ T[1:]          # every later step is the true one
        return E

    f, ax = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw=dict(width_ratios=[1, 1.15]))
    E, p = turned(10.0)[:, [0, 2], 3], T[:, [0, 2], 3]
    ax[0].plot(*p.T, color=REF, lw=2)
    ax[0].plot(*E.T, color=C[1], ls="--", lw=1.4)
    err = np.linalg.norm(turned(1.0)[:, :3, 3] - T[:, :3, 3], axis=1)
    L = path_length(T)
    assert np.allclose(err[[30, 120, 300, 4540]], [0.449, 1.539, 3.012, 1.680], atol=5e-4)          # the table of the text
    assert np.allclose(err[1:], 2 * np.linalg.norm(p[1:] - p[1], axis=1) * np.sin(np.radians(0.5)), atol=1e-9)
    ax[1].plot(L, err, color=C[1])
    far = int(err.argmax())
    for a, k, off, ha in (("A", 300, (4, 10), "left"), ("B", far, (6, 6), "left"), ("C", 4540, (-2, 10), "right")):
        ax[0].plot(*np.array([p[k], E[k]]).T, color=C[0], marker="o", ms=5, lw=2.2, zorder=4)
        ax[0].annotate(a, max(p[k], E[k], key=lambda q: q[1]), textcoords="offset points", xytext=(7, 5), color=REF, weight="bold")
        ax[1].plot(L[k], err[k], "o", color=C[0], ms=6)
        ax[1].annotate(a, (L[k], err[k]), textcoords="offset points", xytext=off, ha=ha, color=REF, weight="bold")
    ax[0].plot(*p[1], "s", color=REF, ms=6)
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("z, forward at start (m)")
    ax[0].set_title("first step turned 10° too far, to make it visible")
    ax[1].set_xlabel("distance driven (m)"); ax[1].set_ylabel("position error (m)"); ax[1].set_ylim(0, 10); ax[0].set_ylim(-65, 540)
    ax[1].set_title("first step turned 1° too far")
    f.tight_layout()
    R.fig(f, "one-wrong-turn")


def sum_of_a_sum():
    """Heading noise on a straight road, summed once and twice. The bands are the standard deviations of the text."""
    n, v, s = 400, 0.8, np.radians(0.057)
    w = np.random.default_rng(3).normal(0, s, (2000, n))
    head = np.cumsum(w, axis=1)                                 # after k = 1..n steps
    side = v * np.concatenate([np.zeros((len(w), 1)), np.cumsum(head, axis=1)[:, :-1]], axis=1)     # the turn of a step moves the next one
    k = np.arange(1, n + 1)
    sd = (np.full(n, s), s * np.sqrt(k), v * s * np.sqrt((k - 1) * k * (2 * k - 1) / 6))
    assert abs(side[:, -1].std() / sd[2][-1] - 1) < 0.05        # eq-drift-heading against 2000 runs
    f, ax = plt.subplots(1, 3, figsize=(9, 3.2))
    for a, y, u, lab, tit in zip(ax, (w, head, side), sd, ("turn in one step (°)", "heading error (°)", "sideways error (m)"),
                                 ("the noise", "its sum", "the sum of the sum")):
        q = 1 if a is ax[2] else 180 / np.pi
        a.fill_between(k, -2 * q * u, 2 * q * u, color="#d9d9d9", lw=0)
        for i, c, ls in ((0, C[0], "-"), (1, C[1], "--"), (6, C[2], "-."))[:1 if a is ax[0] else 3]:
            a.plot(k, q * y[i], color=c, ls=ls, lw=0.7 if a is ax[0] else 1.4)
        a.set_xlabel("frame k"); a.set_ylabel(lab); a.set_title(tit)
    f.tight_layout()
    R.fig(f, "sum-of-a-sum")


def two_laps(seed):
    """Two laps of a block of 100 m by 60 m: the noisy steps chained, and the same steps with the second lap tied to the first."""
    n, lap, s_t, s_r = 640, 320, 0.02, np.radians(0.6)
    step = np.tile(np.eye(4), (n, 1, 1))
    step[:, 0, 3] = 1.0
    corner = np.isin(np.arange(n) % lap, [99, 159, 259, 319])
    step[corner, :3, :3] = lie.exp_so3(np.array([0, 0, np.pi / 2]))
    rng = np.random.default_rng(seed)
    Z = step @ lie.exp_se3(np.c_[rng.normal(0, s_t, n), np.zeros((n, 4)), rng.normal(0, s_r, n)])

    def chain(S):
        X = [np.eye(4)]
        for s in S:
            X.append(X[-1] @ s)
        return np.array(X)

    X, X0 = chain(step), chain(Z)
    assert np.allclose(X[[lap, n], :3, 3], 0, atol=1e-9)                     # four sides, by hand: back at the start
    W, Wl = (opt.PoseGraph.whitener(np.diag([t**2] * 3 + [r**2] * 3)) for t, r in ((s_t, s_r), (0.1, s_r)))
    again = range(lap, n + 1, 20)
    loops = [(k - lap, k, lie.exp_se3(np.r_[rng.normal(0, 0.1, 2), 0, 0, 0, rng.normal(0, s_r)]), Wl) for k in again]
    x, hist = opt.solve(opt.PoseGraph(n + 1, [(i, i + 1, Z[i], W) for i in range(n)] + loops, fixed=[0]), X0)
    assert hist["converged"]
    e = [np.linalg.norm(Y[:, :3, 3] - X[:, :3, 3], axis=1) for Y in (X0, x)]
    return X, X0, x, e, again


def second_lap():
    X, X0, x, e, again = two_laps(3)
    f, ax = plt.subplots(1, 2, figsize=(9, 3.7), sharex=True, sharey=True)
    for a, Y, tit in ((ax[0], X0, "odometry only"), (ax[1], x, "the same steps with loop closures")):
        a.plot(*X[:, :2, 3].T, color=REF, lw=3.5, alpha=0.25, label="truth")
        a.plot(*Y[:321, :2, 3].T, color=C[0], label="first lap")
        a.plot(*Y[320:, :2, 3].T, color=C[1], ls="--", label="second lap")
        for k in again:
            a.plot(*np.array([Y[k - 320, :2, 3], Y[k, :2, 3]]).T, color="#666666", lw=0.9, marker=".", ms=4, zorder=1.6,
                   label="the same place" if k == 320 else None)
        a.set_aspect("equal"); a.set_xlabel("x (m)"); a.set_title(tit)
    ax[0].set_ylabel("y (m)")
    f.tight_layout()
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=4)
    R.fig(f, "second-lap")


def how_many_runs():
    """The check of the lab repeated 20,000 times with nothing wrong: the RMS over N runs against sqrt(3k) sigma_t."""
    rng = np.random.default_rng(0)
    f, ax = plt.subplots(figsize=(6.6, 3.4))
    b = np.linspace(0.7, 1.3, 91)
    for N, c, ls, xy in ((20, C[1], "--", (0.78, 1.7)), (200, C[0], "-", (1.045, 9.0))):
        r = np.sqrt(rng.chisquare(3 * N, 20000) / (3 * N))
        assert abs(r.std() * np.sqrt(6 * N) - 1) < 0.02          # sqrt(1 / 6N), derived in the text
        ax.hist(r, b, density=True, histtype="step", color=c, ls=ls, lw=1.8)
        ax.annotate(f"{N} runs", xy, color=REF)
    ax.axvspan(0.9, 1.1, color="#e9e9e9", lw=0, zorder=0)
    ax.annotate("passes", (1.0, 15.2), ha="center", color=REF)
    ax.axvline(1.155, color=REF, ls=":"); ax.annotate("first smoke run", (1.155, 8.5), textcoords="offset points", xytext=(5, 0), color=REF)
    ax.set_xlim(0.7, 1.3); ax.set_ylim(0, 16.5)
    ax.set_xlabel(r"RMS drift of N runs, divided by $\sqrt{3k}\,\sigma_t$"); ax.set_ylabel("how often (density)")
    R.fig(f, "how-many-runs")


for draw in (one_wrong_turn, sum_of_a_sum, second_lap, how_many_runs):
    draw()
