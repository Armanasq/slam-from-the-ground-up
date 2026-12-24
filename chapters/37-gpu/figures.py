"""Drawings of chapter 37, made on the processor from the times the chapter's checks already wrote down and from sums in float32.
Usage: python chapters/37-gpu/figures.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt

R = Results(__file__)
GREY = "#b5b5b5"
BOOK = json.loads((R.dir / "results.json").read_text())["values"]


def ms(key):
    return float(BOOK[key])


def match_ceiling():
    """One scan match as a bar of time: on one core, with the search moved, and with everything moved."""
    job, search, card = ms("job_cpu_ms"), ms("job_search_ms"), ms("job_gpu_ms")
    rest = job - search
    assert abs(1 / (1 - 0.33 + 0.33 / 10) - 1.42) < 0.005 and abs(job / rest - ms("job_ceiling")) < 0.05      # the hand value of eq-gpu-amdahl
    rows = [("one core", rest, search), ("search 10 times faster", rest, search / 10), ("search in no time", rest, 0), ("whole match on the card", 0, card)]
    f, ax = plt.subplots(figsize=(8, 2.9))
    for y, (name, a, b) in enumerate(rows):
        ax.barh(y, a, 0.6, color=GREY, label="everything else, on the core" if y == 0 else None)
        ax.barh(y, b, 0.6, left=a, color=C[0] if y == 0 else C[1], hatch=None if y == 0 else "//", edgecolor="white", lw=0,
                label={0: "search, on the core", 1: "on the card"}.get(y))
        ax.annotate(["", f"gain {job / (a + b):.1f}", f"gain {job / (a + b):.1f}", f"gain {BOOK['job_gain']}"][y], (a + b, y), textcoords="offset points", xytext=(6, 0), va="center")
    ax.axvline(rest, color=REF, ls=":", lw=1.2, zorder=3)
    ax.set_yticks(range(4), [r[0] for r in rows]); ax.set_ylim(3.6, -0.6); ax.grid(axis="y", visible=False)
    ax.set_xlabel("time of one scan match (ms)")
    f.legend(loc="lower center", ncol=3)
    f.tight_layout(rect=(0, 0.1, 1, 1))
    R.fig(f, "match-ceiling")


def split():
    """The two ways to make 40 million comparisons, to scale: threads side by side, each one's work upwards."""
    jobs = [(20000, 2000, C[0], "ms_wide"), (2000, 20000, C[1], "ms_long")]
    assert all(n * m == 40_000_000 for n, m, *_ in jobs) and BOOK["resident"] == 76 * 2048
    f, ax = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw=dict(width_ratios=[2.6, 1]))
    ax[0].axvspan(0, BOOK["resident"] / 1000, color="#ececec", lw=0, zorder=0)
    for n, m, c, _ in jobs:
        ax[0].bar(0, m / 1000, n / 1000, align="edge", color=c, alpha=0.8, lw=0, zorder=3 if n > m else 2)
    ax[0].annotate("20,000 threads, 2000 comparisons each", (20, 1.2), textcoords="offset points", xytext=(8, 0), color=C[0], va="center")
    ax[0].annotate("2000 threads, 20,000 comparisons each", (2, 17), textcoords="offset points", xytext=(8, 0), color=C[1], va="center")
    ax[0].annotate("room for threads that nobody uses", (88, 9), color="#6b6b6b", ha="center")
    ax[0].set_xlim(0, 165); ax[0].set_ylim(0, 21); ax[0].grid(False)
    ax[0].set_xlabel("threads side by side (thousands)"); ax[0].set_ylabel("comparisons one after\nanother (thousands)")
    ax[1].bar([0, 1], [ms(j[3]) for j in jobs], 0.55, color=[j[2] for j in jobs], alpha=0.8)
    ax[1].set_xticks([0, 1], ["20,000\nthreads", "2000\nthreads"]); ax[1].set_xlim(-0.6, 1.6); ax[1].set_ylabel("measured time (ms)"); ax[1].grid(axis="x", visible=False)
    f.tight_layout()
    R.fig(f, "split")


def clocks():
    """Processor and card on one time axis for 2000 by 2000 descriptors, and what three clocks would read."""
    tin, launch, kernel, tout = (ms(k) for k in ("ms_in", "ms_launch", "ms_2000", "ms_out"))
    end = tin + kernel + tout
    assert abs(kernel / launch - ms("launch_factor")) / ms("launch_factor") < 0.2                              # the ratio the chapter measured, from rounded times
    f, ax = plt.subplots(figsize=(8.4, 3.5))
    copy = dict(color=C[2], height=0.55)
    ax.barh(0, tin, left=0, **copy, label="copy"); ax.barh(0, tout, left=tin + kernel, **copy)
    ax.barh(0, kernel - launch, left=tin + launch, color="white", edgecolor=GREY, height=0.55, hatch="...", lw=0.8, label="processor waits")
    ax.barh(1, kernel, left=tin, color=C[0], height=0.55, label="kernel")
    ax.plot([tin, tin], [-0.42, 1.42], color=REF, lw=1.6)
    ax.annotate("launch", (tin, -0.42), textcoords="offset points", xytext=(4, 1), color=REF)
    for y, a, b, c in ((2.2, tin, tin + launch, C[1]), (2.9, tin + launch, end, C[1]), (3.6, tin, tin + kernel, REF)):
        ax.plot([a, b], [y, y], color=c, lw=3, solid_capstyle="butt")
        ax.plot([a, b], [y, y], "|", color=c, ms=10, mew=1.6)
        ax.annotate(f"{b - a:.3f} ms", (b, y), textcoords="offset points", xytext=(8, 0), color=c, va="center")
    ax.set_yticks([0, 1, 2.2, 2.9, 3.6], ["processor", "card", "clock around\nthe launch", "clock around\nthe copy out", "clock with\na wait"])
    ax.set_ylim(4.1, -0.75); ax.set_xlim(-0.005, 0.36); ax.grid(axis="y", visible=False); ax.set_xlabel("time (ms)")
    f.legend(loc="lower center", ncol=3)
    f.tight_layout(rect=(0, 0.08, 1, 1))
    R.fig(f, "clocks")


def float_steps():
    """What a float sum does with one more term, and the error that grows while simulated residuals are added in random orders."""
    big = np.float32(2**24)
    assert (big + np.float32(1)) + np.float32(1) == big and big + (np.float32(1) + np.float32(1)) == 2**24 + 2   # by hand in the text
    f, ax = plt.subplots(1, 2, figsize=(9, 3.7))
    x = np.linspace(0, 4, 2001, dtype=np.float32)
    ax[0].plot([0, 4], [0, 4], color=REF, lw=1, label="the term itself")
    for s, c, ls, n in ((2**21, C[2], "-.", "two million"), (2**23, C[0], "-", "eight million"), (2**24, C[1], "--", "seventeen million")):
        ax[0].plot(x, np.float32(s) + x - np.float32(s), color=c, ls=ls, lw=1.8, label=f"sum at {n}")
    ax[0].set_xlabel("term to add (px²)"); ax[0].set_ylabel("what the sum gains (px²)"); ax[0].legend(loc="upper left")
    g = np.random.default_rng(3)
    t = np.exp(0.653 + 2.879 * g.standard_normal(int(BOOK["g3_terms"]))).astype(np.float32)                      # mean and share under 0.5 near the lab's
    exact = math.fsum(t.tolist())
    k = np.arange(1, len(t) + 1)
    for r in range(6):
        p = g.permutation(t)
        e = np.cumsum(p, dtype=np.float32).astype(float) - np.cumsum(p.astype(float))
        ax[1].plot(k[::50] / 1000, e[::50], color=C[1], lw=1.1, alpha=0.8, label="float, six orders" if r == 0 else None)
    u = np.round(t.astype(float) * 2**32).astype(np.int64)
    assert abs(int(u.sum()) / 2**32 - exact) <= len(t) * 2.0**-33 and int(g.permutation(u).sum()) == int(u.sum())   # the bound of eq-gpu-fixed
    ax[1].axhline(0, color=C[0], lw=2, label="fixed point, any order")
    ax[1].set_xlabel("terms added so far (thousands)"); ax[1].set_ylabel("error of the running sum (px²)"); ax[1].legend(loc="lower left")
    f.tight_layout()
    R.fig(f, "float-steps")


for draw in (match_ceiling, split, clocks, float_steps):
    draw()
