"""The drawings of chapter 17 that need no images and no clock. Usage: python chapters/17-real-time/figures.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import lie, profile

R = Results(__file__)
GREY = "#666666"


def seven_frames():
    """The seven frames worked by hand, with both rules for a full queue."""
    a, s = 100.0 * np.arange(7), np.full(7, 250.0)
    f, ax = plt.subplots(2, 1, figsize=(7.4, 5.0), sharex=True)
    for p, rule, name, lost in zip(ax, ("drop_oldest", "drop_newest"), ("keep-last: a new frame pushes out the one that waits", "drop-newest: a new frame finds the queue full"),
                                   ([1, 3, 5], [2, 4, 6])):
        start, end, out = profile.simulate_queue(a, s, 1, rule)
        assert np.flatnonzero(out).tolist() == lost                     # by hand in the text
        for k in range(7):
            p.plot(a[k], k, "o", color=REF, ms=5, zorder=3)
            if out[k]:
                t = a[k + 1] if rule == "drop_oldest" else a[k]
                p.plot([a[k], t], [k, k], color=C[1], lw=1.4, ls=":")
                p.plot(t, k, "X", color=C[1], ms=9, zorder=4)
            else:
                p.plot([a[k], start[k]], [k, k], color=GREY, lw=1.4, ls=":")
                p.barh(k, end[k] - start[k], left=start[k], height=0.62, color=C[0], alpha=0.85)
                p.annotate(f"{end[k] - a[k]:.0f} ms late", (end[k], k), textcoords="offset points", xytext=(5, 0), va="center", color=REF, fontsize=9)
        p.set_yticks(range(7), [f"frame {k}" for k in range(7)]); p.invert_yaxis(); p.set_title(name); p.set_xticks(range(0, 1100, 100)); p.set_xlim(-30, 1130)
    ax[1].set_xlabel("time (ms)")
    f.tight_layout()
    R.fig(f, "seven-frames")


def depth_trade():
    """Constant service longer than the period: the share dropped and the largest latency, for three depths."""
    n, T = 3000, 1.0
    r = np.linspace(1.05, 4, 13)
    f, ax = plt.subplots(1, 2, figsize=(8.6, 3.6))
    ax[0].plot(np.linspace(1, 4, 100), 100 * (1 - 1 / np.linspace(1, 4, 100)), color=REF, lw=1.4)
    for d, c, m, ls in ((1, C[0], "o", "-"), (3, C[1], "s", "--"), (6, C[2], "^", "-.")):
        got = [profile.simulate_queue(T * np.arange(n), np.full(n, x), d) for x in r]
        share = np.array([g[2].mean() for g in got])
        late = np.array([np.nanmax(g[1] - T * np.arange(n)) for g in got])
        assert np.allclose(share, 1 - 1 / r, atol=0.004) and (late <= (d + 1) * r + 1e-9).all()      # both halves of eq-rt-drop
        ax[0].plot(r, 100 * share, m, color=c, ms={1: 10, 3: 6.5, 6: 3.5}[d], mfc="none" if d < 6 else c, mew=1.5, ls="none", label=f"depth {d}")
        ax[1].plot(r, late, color=c, marker=m, ms=5, ls=ls); ax[1].plot(r, (d + 1) * r, color=c, lw=1, ls=":")
        ax[1].annotate(f"depth {d}", (r[-1], late[-1]), textcoords="offset points", xytext=(8, -4), color=REF)
    ax[0].annotate("$1 - T/s$", (2.6, 55), color=REF); ax[0].legend(loc="lower right")
    ax[0].set_ylabel("frames dropped (%)"); ax[1].set_ylabel("largest latency (periods)")
    for p in ax:
        p.set_xlabel("service time $s$ (periods)"); p.set_xlim(1, 4.05)
    ax[1].set_xlim(1, 4.8); ax[1].set_xticks([1, 2, 3, 4]); ax[1].set_ylim(0, None); ax[0].set_ylim(0, 80)
    f.tight_layout()
    R.fig(f, "depth-trade")


def same_mean():
    """The same slow frames, spread out or in a row: equal mean, equal percentiles, different latency."""
    n = 40
    l = profile.simulate_queue(np.arange(2.0), [1.6, 1.6])
    assert np.allclose(l[1] - np.arange(2), [1.6, 2.2])                 # two slow frames in a row, by hand in the text
    f, ax = plt.subplots(2, 1, figsize=(7.4, 4.6), sharex=True, sharey=True)
    for p, slow, name in zip(ax, (range(3, 40, 6), range(12, 19)), ("seven slow frames, spread out", "the same seven in a row")):
        s = np.full(n, 0.3); s[list(slow)] = 1.6
        _, end, _ = profile.simulate_queue(np.arange(n, dtype=float), s)
        late = end - np.arange(n)
        lost = int(profile.simulate_queue(np.arange(n, dtype=float), s, 1)[2].sum())
        assert (lost > 0) == bool((late > 2 + 1e-9).any())              # eq-rt-nodrop
        p.bar(range(n), s, color=C[0], alpha=0.35, width=0.8); p.plot(range(n), late, color=C[0], marker="o", ms=4)
        p.axhline(2, color=C[1], ls="--", lw=1.4)
        p.set_title(f"{name}: mean {s.mean():.2f} periods, {lost} dropped at depth 1"); p.set_ylabel("periods")
    ax[0].annotate("limit for depth 1", (39.6, 2), textcoords="offset points", xytext=(0, 4), ha="right", color=REF)
    ax[1].annotate("latency without\na bound", (17.3, 4.6), textcoords="offset points", xytext=(34, 0), color=REF); ax[1].annotate("service time", (11.2, 1.2), color=REF, ha="right")
    ax[1].set_xlabel("frame"); ax[0].set_ylim(0, 6.2)
    f.tight_layout()
    R.fig(f, "same-mean")


def gap_prediction():
    """A car in a turn, four frames after the last tracked one: last motion used once, and scaled to the gap."""
    step = lie.exp_se3(np.array([0.9, 0, 0, 0, 0, np.radians(9.0)]))    # one frame: 0.9 m and 9 degrees
    X = [np.eye(4)]
    for _ in range(12):
        X.append(X[-1] @ step)
    X = np.array(X)
    k, g = 4, 4
    dT = np.linalg.inv(X[k - 1]) @ X[k]
    once, scaled = X[k] @ dT, X[k] @ lie.exp_se3(g * lie.log_se3(dT))
    assert np.allclose(scaled, X[k + g])                                # a constant twist is predicted exactly
    st = lie.exp_se3(np.array([0.78, 0, 0, 0, 0, 0]))
    assert np.isclose((np.linalg.matrix_power(st, 4) @ np.linalg.inv(st))[0, 3], 3 * 0.78)            # straight road: short by (g - 1) d
    f, ax = plt.subplots(figsize=(6.6, 4.4))

    def car(T, c, big=1.0, **kw):
        body = big * np.array([[-0.35, -0.18], [0.35, 0], [-0.35, 0.18], [-0.35, -0.18]]) @ T[:2, :2].T + T[:2, 3]
        ax.fill(*body.T, facecolor=c if kw.get("full", True) else "white", edgecolor=c, lw=1.6, zorder=3 if big == 1 else 2)
    for i in range(k + g + 1):
        gone = k < i < k + g
        car(X[i], "#bbbbbb" if gone else REF, full=not gone)
    car(once, C[1]); car(scaled, C[0], big=1.75, full=False)
    ax.plot(*X[:k + g + 1, :2, 3].T, color="#bbbbbb", lw=1, zorder=1)
    ax.annotate("", X[k + g, :2, 3], once[:2, 3], arrowprops=dict(arrowstyle="<->", color=C[1], lw=1.3, ls="--", shrinkA=12, shrinkB=14))
    ax.annotate("last tracked frame", X[k, :2, 3], textcoords="offset points", xytext=(14, -10), color=REF)
    ax.annotate("the last motion, once", once[:2, 3], textcoords="offset points", xytext=(14, -4), color=REF)
    ax.annotate("the frame that comes next,\nand the last motion four times", scaled[:2, 3], textcoords="offset points", xytext=(22, -8), color=REF)
    ax.annotate("dropped", X[k + 2, :2, 3], textcoords="offset points", xytext=(14, 2), color=REF)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_xlim(-0.8, 11.3)
    R.fig(f, "gap-prediction")


def budget():
    """Time against accuracy for each setting: the 99th percentile from validate.py, the ATE of eight starts from diag_sweep.py."""
    v = json.loads((R.dir / "results.json").read_text())["values"]
    runs = json.loads((R.dir / "data" / "sweep_starts.json").read_text())
    f, ax = plt.subplots(figsize=(7, 3.8))
    for n, lab, at, ha in (("base", "base", (8, -4), "left"), ("n1000", "1000 features", (-8, 0), "right"), ("n500", "500 features", (9, 0), "left"),
                           ("win3", "window 3", (-8, -4), "right"), ("rule05", "keyframe ratio 0.5", (8, 8), "left")):
        ate, x, c = [r[2] for r in runs if r[0] == n], float(v[f"sw_{n}_p99"]), C[0] if v[f"sw_{n}_meets"] == "yes" else REF
        ax.plot([x, x], [min(ate), max(ate)], color=c, lw=1.2)
        ax.plot(np.full(len(ate), x), ate, "_", color=c, ms=7)
        ax.plot(x, np.median(ate), "o" if c == C[0] else "s", color=c, ms=7)
        ax.annotate(lab, (x, np.median(ate)), xytext=at, textcoords="offset points", ha=ha)
    ax.axvspan(0, 100, color=C[0], alpha=0.08, lw=0)
    ax.axvline(100, color=C[1], ls="--", lw=1.4)
    ax.text(102, 0.97, "limit: 100 ms", va="top", color=REF, transform=ax.get_xaxis_transform())
    ax.set(xlim=(40, 215), ylim=(1.5, 24), yscale="log", xlabel="99th percentile of time per frame (ms)", ylabel="ATE (m)")
    ax.set_yticks([2, 3, 5, 10, 20], ["2", "3", "5", "10", "20"]); ax.minorticks_off()
    R.fig(f, "budget")


if __name__ == "__main__":
    for draw in (seven_frames, depth_trade, same_mean, gap_prediction):
        draw()
    budget()
