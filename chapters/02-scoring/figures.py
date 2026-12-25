"""The drawings of chapter 02 that go with its hand calculations. Usage: python chapters/02-scoring/figures.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import datasets, pose
from slamfoundry import eval as ev

R = Results(__file__)
GREY = "#666666"


def nearest_in_time():
    """The first frames of KITTI 00, the same frames stamped 0.30 s late, and the pairs made at three offsets."""
    t = datasets.kitti_times("00")[:12]
    f, ax = plt.subplots(3, 1, figsize=(8.4, 5.0), sharex=True)
    for a, off, name in zip(ax, (0.0, -0.25, -0.28), ("offset 0", "offset −0.25 s", "offset −0.28 s")):
        i, j = ev.associate(t, t + 0.30, max_dt=0.03, offset=off)
        a.grid(False)
        a.plot(t, np.ones(12), "o", color=REF, ms=6); a.plot(t + 0.30 + off, np.zeros(12), "s", color=C[0], ms=6)
        for k in range(12):
            if t[k] < 0.86:
                a.annotate(str(k), (t[k], 1), textcoords="offset points", xytext=(0, 6), ha="center", color=REF)
            if t[k] + 0.30 + off < 0.86:
                a.annotate(str(k), (t[k] + 0.30 + off, 0), textcoords="offset points", xytext=(0, -15), ha="center", color=C[0])
        for p, q in zip(i, j):
            a.plot([t[p], t[q] + 0.30 + off], [1, 0], color=C[2] if p == q else C[1], ls="-" if p == q else "--", lw=1.8, zorder=1)
        a.set_ylim(-0.65, 1.55); a.set_xlim(-0.03, 0.87); a.set_yticks([0, 1], ["estimate", "reference"])
        a.set_title(name, loc="left"); a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
        if off == 0:
            assert set(i - j) == {3}                            # "about three frames later" in the text
    ax[2].set_xlabel("time on the reference clock (s)")
    f.tight_layout()
    R.fig(f, "nearest-in-time")


def umeyama_by_hand():
    """The four points of the hand example, before alignment, with SE(3) and with Sim(3)."""
    Y = np.array([[1.0, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    X = 0.5 * Y @ pose.rotvec_to_R([0, 0, -np.pi / 2]).T + [3.0, 1.0, 0]
    f, ax = plt.subplots(1, 3, figsize=(9, 3.1), gridspec_kw=dict(width_ratios=[5.2, 2.8, 2.8]), sharey=True)
    for a, sc, tit in zip(ax, (None, False, True), ("as given", "turned and moved: SE(3)", "and scaled: Sim(3)")):
        c, Q, t = (1, np.eye(3), np.zeros(3)) if sc is None else ev.umeyama(X, Y, with_scale=sc)
        Z = c * X @ Q.T + t
        if sc is not None:
            assert np.allclose(np.linalg.norm(Z - Y, axis=1), 0 if sc else 0.5)              # solved by hand in the text
        for k in range(4):
            a.plot(*np.array([Y[k], Z[k]])[:, :2].T, color=C[1], lw=1.4, ls=":", zorder=1)
        cl = np.r_[0:4, 0]
        a.plot(*Y[cl, :2].T, color=REF, marker="o", ms=6); a.plot(*Z[cl, :2].T, color=C[0], marker="s", ms=5, ls="--")
        for k in range(4):
            a.annotate(str(k + 1), Y[k, :2], xytext=(1.12, -0.2) if k == 0 and sc is None else 1.17 * Y[k, :2], ha="center", va="center", color=REF)
            if not sc:
                m = Z[:, :2].mean(0)
                a.annotate(str(k + 1), Z[k, :2], xytext=m + (Z[k, :2] - m) * (1.38 if sc is None else 0.6), ha="center", va="center", color=C[0])
        a.set_aspect("equal"); a.set_title(tit); a.set_xlabel("x (m)"); a.set_ylim(-1.4, 1.8); a.set_xticks(np.arange(-1, 4))
        a.set_xlim(-1.4, 3.8 if sc is None else 1.4)
    ax[0].set_ylabel("y (m)")
    f.tight_layout()
    R.fig(f, "umeyama-by-hand")


def five_poses():
    """The hand example of ATE against RPE: the same five poses compared in three ways."""
    Q, P = [np.eye(4)], [np.eye(4)]
    for _ in range(4):
        Q.append(Q[-1] @ pose.make_T(np.eye(3), [1.0, 0, 0]))
        P.append(P[-1] @ pose.make_T(pose.rotvec_to_R([0, 0, 0.1]), [1.0, 0, 0]))
    Q, P = np.array(Q), np.array(P)
    A = ev.align(Q, P, "se3")[0]
    assert np.allclose(ev.ate(Q, P)[0], [0, 0, 0.100, 0.300, 0.598], atol=1e-3)               # by hand in the text
    assert np.allclose(ev.rpe(Q, P, 2)[0], 0.100, atol=1e-3)
    f, ax = plt.subplots(3, 1, figsize=(7.2, 4.9), sharex=True, gridspec_kw=dict(height_ratios=[0.82, 0.6, 0.42]))
    for a, Z, tit in ((ax[0], P, "ATE, no alignment"), (ax[1], A, "ATE after SE(3) alignment")):
        a.plot(*Q[:, :2, 3].T, color=REF, marker="o"); a.plot(*Z[:, :2, 3].T, color=C[0], marker="s", ls="--")
        for q, z in zip(Q, Z):
            a.plot(*np.array([q[:2, 3], z[:2, 3]]).T, color=C[1], lw=2.4, zorder=3)
        a.set_title(tit, loc="left")
    a = ax[2]
    a.set_title("RPE over two steps: every pair moved back to its own start", loc="left")
    a.plot(*Q[:, :2, 3].T, color=REF, marker="o")
    for k in range(3):
        B = Q[k] @ pose.inv_T(P[k]) @ P[k:k + 3]
        a.plot(*B[:, :2, 3].T, color=C[k if k != 1 else 2], ls=("--", "-.", ":")[k], marker="s", ms=4)
        a.plot(*np.array([Q[k + 2, :2, 3], B[2, :2, 3]]).T, color=C[1], lw=2.4, zorder=3)
    for a in ax:
        a.set_aspect("equal"); a.set_ylabel("y (m)"); a.set_xlim(-0.2, 4.2)
    ax[0].set_ylim(-0.12, 0.7); ax[1].set_ylim(-0.3, 0.3); ax[2].set_ylim(-0.12, 0.3); ax[2].set_xlabel("x (m)")
    f.tight_layout()
    R.fig(f, "five-poses")


def one_start_eight_segments():
    """The KITTI segment metric on KITTI 00 with 0.01 degrees too much turn per frame, for one start and for all."""
    T = datasets.kitti_poses("00")
    dT = pose.inv_T(T[:-1]) @ T[1:]
    dT[:, :3, :3] = pose.rotvec_to_R([0, np.radians(0.01), 0]) @ dT[:, :3, :3]
    E = [T[0]]
    for s in dT:
        E.append(E[-1] @ s)
    E = np.array(E)
    rows, s = ev.kitti_segment_errors(T, E), 1200
    book = json.loads((Path(__file__).parent / "results.json").read_text())["values"]
    assert abs(100 * rows[:, 2].mean() - float(book["s3_terr_pct"])) < 0.01                   # the devkit's C++ gives the same
    B, L = T[s] @ pose.inv_T(E[s]) @ E, ev.path_length(T)
    end = [np.nonzero(L > L[s] + d)[0][0] for d in range(100, 801, 100)]
    f, ax = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax[0].plot(*T[s:end[-1] + 1][:, [0, 2], 3].T, color=REF, lw=2)
    ax[0].plot(*B[s:end[-1] + 1][:, [0, 2], 3].T, color=C[0], ls="--")
    for k, d in zip(end, range(100, 801, 100)):
        g = np.array([T[k, [0, 2], 3], B[k, [0, 2], 3]])
        ax[0].plot(*g.T, color=C[1], lw=2.2, marker="o", ms=4)
        r = rows[(rows[:, 0] == s) & (rows[:, 1] == d)][0]
        assert np.isclose(np.linalg.norm(T[k, :3, 3] - B[k, :3, 3]) / d, r[2], rtol=1e-6)
        ax[0].annotate(f"{d}", g[0], textcoords="offset points", xytext=(6, 6), color=REF)
    ax[0].plot(*T[s, [0, 2], 3], "s", color=REF, ms=7); ax[0].set_aspect("equal"); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("z (m)")
    for q in np.unique(rows[:, 0])[::8]:
        m = rows[rows[:, 0] == q]
        ax[1].plot(m[:, 1], 100 * m[:, 2], color="#c9c9c9", lw=0.8)
    m = rows[rows[:, 0] == s]
    d = np.arange(100, 801, 100)
    ax[1].plot(m[:, 1], 100 * m[:, 2], color=C[1], marker="o", ls="--", label="the start on the left")
    ax[1].plot(d, [100 * rows[rows[:, 1] == x, 2].mean() for x in d], color=C[0], lw=2.4, label="mean over all starts")
    ax[1].set_xlabel("segment length L (m)"); ax[1].set_ylabel("translation error / L (%)"); ax[1].set_ylim(0, None); ax[1].legend(loc="upper left")
    f.tight_layout()
    R.fig(f, "eight-segments")


for draw in (nearest_in_time, umeyama_by_hand, five_poses, one_start_eight_segments):
    draw()
