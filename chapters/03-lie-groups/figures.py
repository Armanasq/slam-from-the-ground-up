"""The drawings of chapter 03 that need no data. Usage: python chapters/03-lie-groups/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import lie

R = Results(__file__)


def rz(deg):
    return lie.exp_so3(np.radians([0, 0, deg]))


def axes_2d(ax, R_, p, c, name="", size=0.5, ls="-"):
    """The x and y axis of a frame that turns about z; x is the long one."""
    for k, s in ((0, size), (1, 0.6 * size)):
        ax.annotate("", p + s * R_[:2, k], p, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8, ls=ls, shrinkA=0, shrinkB=0))
    if name:
        ax.annotate(name, p, textcoords="offset points", xytext=(-4, -14), color=REF, ha="center")


def exp_as_a_limit():
    """(I + K/n)^n for a turn of 90 degrees, and the cut series of Exp."""
    w = np.array([0, 0, np.pi / 2])
    K, p = lie.hat(w), np.array([1.0, 0, 0])
    f, ax = plt.subplots(1, 2, figsize=(8.2, 4.0), sharey=True)
    arc = np.array([lie.exp_so3(s * w) @ p for s in np.linspace(0, 1, 100)])
    for a in ax:
        a.plot(*arc[:, :2].T, color=REF, lw=2.4)
        a.plot(0, 0, "o", color=REF, ms=4)
        a.set_aspect("equal"); a.set_xlabel("x"); a.set_xlim(-0.45, 1.25); a.set_ylim(-0.1, 1.72)
    for n, c, m in ((1, C[1], "s"), (3, C[2], "^"), (10, C[0], "o")):
        x = [p]
        for _ in range(n):
            x.append((np.eye(3) + K / n) @ x[-1])
        x = np.array(x)
        ax[0].plot(*x[:, :2].T, color=c, marker=m, ms=5, lw=1.4)
        ax[0].annotate(f"n = {n}", x[-1, :2], textcoords="offset points", xytext=(6, 5) if n > 1 else (-42, -4), color=REF)
    ax[0].set_ylabel("y"); ax[0].set_title("n straight steps, $(I + K/n)^n$")
    s = np.linspace(0, 1, 60)
    for m, c, ls in ((1, C[1], "--"), (2, C[2], "-."), (3, C[0], ":")):
        x = np.array([sum(np.linalg.matrix_power(t * K, j) / np.prod(np.arange(1, j + 1)) for j in range(m + 1)) @ p for t in s])
        ax[1].plot(*x[:, :2].T, color=c, ls=ls, lw=2)
        ax[1].annotate(f"up to $K^{m}$", x[-1, :2], textcoords="offset points", xytext={1: (-62, -6), 2: (-14, 6), 3: (-12, -15)}[m], color=REF)
    ax[1].set_title("the series, cut after a power of K")
    f.tight_layout()
    R.fig(f, "exp-as-a-limit")


def which_side():
    """The same tangent vector applied on the right and on the left of one pose."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rz(60), [2.0, 1.0, 0]
    tau = np.array([0.8, 0, 0, 0, 0, np.radians(30)])
    f, ax = plt.subplots(figsize=(6.4, 3.9))
    o = np.zeros(2)
    axes_2d(ax, np.eye(3), o, "#666666", "world")
    axes_2d(ax, T[:3, :3], T[:2, 3], REF, "X")
    for S, c, name in ((np.array([T @ lie.exp_se3(s * tau) for s in np.linspace(0, 1, 40)]), C[0], r"right, $X\,\mathrm{Exp}(\tau)$"),
                       (np.array([lie.exp_se3(s * tau) @ T for s in np.linspace(0, 1, 40)]), C[1], r"left, $\mathrm{Exp}(\tau)\,X$")):
        ax.plot(*S[:, :2, 3].T, color=c, ls="-" if c == C[0] else "--")
        axes_2d(ax, S[-1, :3, :3], S[-1, :2, 3], c)
        ax.annotate(name, S[-1, :2, 3], textcoords="offset points", xytext=(12, -4) if c == C[0] else (12, 14), color=REF)
    G = np.array([lie.exp_se3(s * tau)[:2, 3] for s in np.linspace(0, 1, 40)])
    ax.plot(*G.T, color="#666666", lw=1, ls=":")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_xlim(-0.4, 4.0); ax.set_ylim(-0.4, 3.0)
    R.fig(f, "which-side")


def right_jacobian():
    """Left: the small turns made on the way, seen from the final body frame, and their mean J_r d. Right: what is left over."""
    w, d = np.radians([0, 0, 120.0]), np.array([1.0, 0, 0])
    f, ax = plt.subplots(1, 2, figsize=(8.6, 3.8))
    s = np.linspace(0, 1, 9)
    v = np.array([lie.exp_so3(-(1 - t) * w) @ d for t in s])
    for t, x in zip(s, v):
        ax[0].annotate("", x[:2], (0, 0), arrowprops=dict(arrowstyle="-|>", color=C[0], lw=1.2, alpha=0.35 + 0.65 * t, shrinkA=0, shrinkB=0))
    m = lie.jr_so3(w) @ d
    ax[0].annotate("", m[:2], (0, 0), arrowprops=dict(arrowstyle="-|>", color=C[1], lw=3, shrinkA=0, shrinkB=0))
    ax[0].annotate(r"mean: $J_r(\omega)\,\delta$", m[:2], textcoords="offset points", xytext=(22, 2), color=REF)
    ax[0].annotate("made at the end", v[-1, :2], textcoords="offset points", xytext=(-8, 8), ha="center", color=REF)
    ax[0].annotate("made at\nthe start", v[0, :2], textcoords="offset points", xytext=(-24, -4), ha="center", color=REF)
    ax[0].set_aspect("equal"); ax[0].set_xlim(-1.0, 1.6); ax[0].set_ylim(-1.3, 0.4)
    ax[0].set_xlabel(r"$\delta_x$ in the final body frame"); ax[0].set_ylabel(r"$\delta_y$"); ax[0].set_title(r"one $\delta$, spread over a turn of 120°")
    w, u = np.array([0.5, -0.8, 1.2]), np.array([2.0, 1.0, -1.0]) / np.sqrt(6)
    e = np.logspace(-6, -0.5, 40)
    for name, g, c, ls in ((r"$\delta$ itself", lambda x: x, C[1], "--"), (r"$J_l\,\delta$, the wrong side", lambda x: lie.jl_so3(w) @ x, C[2], "-."),
                           (r"$J_r\,\delta$", lambda x: lie.jr_so3(w) @ x, C[0], "-")):
        y = [np.linalg.norm(lie.log_so3((lie.exp_so3(w) @ lie.exp_so3(g(h * u))).T @ lie.exp_so3(w + h * u))) for h in e]
        ax[1].loglog(e, y, color=c, ls=ls, label=name)
    ax[1].set_xlabel(r"$|\delta|$ (rad)"); ax[1].set_ylabel("rotation left over (rad)"); ax[1].set_title(r"$\mathrm{Exp}(\omega+\delta)$ against $\mathrm{Exp}(\omega)\,\mathrm{Exp}(\cdot)$")
    ax[1].legend(loc="upper left")
    f.tight_layout()
    R.fig(f, "right-jacobian")


def two_closures():
    """The robot of ten turns: its cost along equal turns has two minima, one on each side of the jump."""
    def res(a):
        close = np.degrees(lie.log_so3(rz(10 * a))[2])
        return np.r_[np.full(10, a - 56.0), close]
    a = np.linspace(30, 80, 2001)
    r = np.array([res(x) for x in a])
    cost = 0.5 * (r**2).sum(1)
    f, ax = plt.subplots(2, 1, figsize=(6.8, 5.2), sharex=True)
    q = r[:, -1].copy()
    q[1:][np.abs(np.diff(q)) > 180] = np.nan
    ax[0].plot(a, q, color=C[0]); ax[0].axhline(0, color="#666666", lw=0.8)
    ax[0].set_ylabel("closure residual (°)"); ax[0].set_yticks([-180, -90, 0, 90, 180])
    ax[1].plot(a, cost, color=C[0]); ax[1].set_ylabel("cost (°²)"); ax[1].set_xlabel("each of the ten turns (°)")
    for x, name in ((36 + 20 / 11, "right"), (72 - 16 / 11, "wrong,\nand lower")):
        y = 0.5 * (res(x)**2).sum()
        assert y <= cost[np.abs(a - x) < 10].min() + 1e-6            # the values solved by hand in the text
        ax[1].plot(x, y, "o", color=C[1], ms=7); ax[1].annotate(name, (x, y), textcoords="offset points", xytext=(0, 12), ha="center", color=REF)
    for b in ax:
        b.axvline(56, color=REF, ls=":", lw=1.2)
    ax[1].annotate("dead reckoning", (56, cost.max()), textcoords="offset points", xytext=(5, -6), color=REF)
    ax[1].set_ylim(0, None)
    f.tight_layout()
    R.fig(f, "two-closures")


for draw in (exp_as_a_limit, which_side, right_jacobian, two_closures):
    draw()
