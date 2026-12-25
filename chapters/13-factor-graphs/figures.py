"""The drawings of chapter 13 that need no data. Usage: python chapters/13-factor-graphs/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import graph

R = Results(__file__)
GREY = "#666666"


def first_move():
    """The four poses solved by hand: the graph, and what is left after the first elimination of each order."""
    H = np.array([[2., -1, 0, 0], [-1, 3, -1, -1], [0, -1, 2, -1], [0, -1, -1, 2]])
    p = np.array([[0, 0.5], [1.0, 0.5], [2.0, 1.3], [2.0, -0.3]])
    f, ax = plt.subplots(1, 3, figsize=(8.8, 2.9))
    for a, drop, title in zip(ax, (None, 0, 1), ("H, four edges", "order A: $x_0$ goes first", "order B: $x_1$ goes first")):
        M, keep = (H, range(4)) if drop is None else graph.marginalize(H, np.zeros(4), [drop])[::2]
        keep = list(map(int, keep))
        for r, i in enumerate(keep):
            for s, j in enumerate(keep[:r]):
                if abs(M[r, s]) < 1e-12:
                    continue
                new = H[i, j] == 0
                a.plot(*p[[i, j]].T, color=C[1] if new else GREY, ls="--" if new else "-", lw=2.4 if new else 1.8, zorder=1)
                a.annotate(f"{M[r, s]:.2f}".replace("-", "\N{MINUS SIGN}"), p[[i, j]].mean(0), textcoords="offset points", color=REF, fontsize=9, ha="center", va="center",
                           bbox=dict(fc="white", ec="none", pad=1.2), xytext=(0, 0))
        for i in range(4):
            there = i in keep
            a.plot(*p[i], "o", ms=23, mfc="white", mec=REF if there else "#bbbbbb", mew=1.6 if there else 1.0, ls="none", zorder=2)
            a.annotate(f"$x_{i}$", p[i], ha="center", va="center", color=REF if there else "#bbbbbb", zorder=3)
        a.set_title(title); a.set_aspect("equal"); a.set_xlim(-0.3, 2.35); a.set_ylim(-0.6, 1.6); a.axis("off")
        if drop == 1:
            assert np.allclose(M, [[5 / 3, -1 / 3, -1 / 3], [-1 / 3, 5 / 3, -4 / 3], [-1 / 3, -4 / 3, 5 / 3]])   # by hand in the text
    f.tight_layout()
    R.fig(f, "first-move")


def soft_directions():
    """Three ways to move the poses of one lap, all by the same RMS distance, and what each one costs."""
    G, n = graph.SE2, 40
    side = [graph.exp_se2_params(1.0, 0, np.pi / 2 if k % 10 == 9 else 0) for k in range(n - 1)]
    X = [np.eye(3)]
    for Z in side:
        X.append(X[-1] @ Z)
    X = np.array(X)
    L = np.diag([1 / 0.05, 1 / 0.05, 1 / 0.01])
    prob = graph.PoseGraph(G, n, [(k, k + 1, Z, L) for k, Z in enumerate(side)])
    _, s, Vt = np.linalg.svd(prob.jacobian(X).toarray())
    s, Vt = np.r_[s, np.zeros(3 * n - len(s))][::-1], Vt[::-1]             # a chain has three rows fewer than unknowns
    assert (s[:3] < 1e-10 * s[-1]).all() and s[3] > 1e-6 * s[-1]           # three rigid motions of the plane, no more
    cost = lambda Y: 0.5 * (prob.residual(Y)**2).sum()
    rms = lambda Y: np.sqrt(((Y - X)[:, :2, 2]**2).sum(1).mean())
    def scaled(move, d=0.8):
        lo, hi = 0.0, 1.0
        while rms(move(hi)) < d:
            hi *= 2
        for _ in range(60):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if rms(move(m)) < d else (lo, m)
        return move(hi)
    c = X[:, :2, 2].mean(0)
    at = lambda T: np.block([[np.eye(2), c[:, None]], [np.zeros((1, 2)), 1]]) @ T @ np.block([[np.eye(2), -c[:, None]], [np.zeros((1, 2)), 1]])
    one = np.zeros(3 * n); one[3 * 25 + 1] = -1
    f, ax = plt.subplots(1, 3, figsize=(8.8, 3.3), sharey=True)
    for a, name, Y in zip(ax, ("all poses, rigidly", "the softest direction left", "one pose alone"),
                          (scaled(lambda h: at(graph.exp_se2_params(0, 0, h)) @ X), scaled(lambda h: prob.retract(X, h * Vt[3])),
                           scaled(lambda h: prob.retract(X, h * one)))):
        a.plot(*X[:, :2, 2].T, color=REF, lw=1.2, marker=".", ms=4)
        a.plot(*Y[:, :2, 2].T, color=C[1], lw=1.8, marker=".", ms=6)
        k = cost(Y)
        a.set_title(f"{name}\ncost {k:,.0f}"); a.set_aspect("equal"); a.set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    f.tight_layout()
    R.fig(f, "soft-directions")


def shadow_and_slice():
    """Two scalar poses: prior and odometry with unit information. Marginalising x0 is the shadow on x1, holding it the slice."""
    H = np.array([[2., -1], [-1, 1]])
    var = 1 / graph.marginalize(H, np.zeros(2), [0])[0][0, 0]
    assert np.isclose(var, 1 + 1)                                       # two independent steps of variance 1
    f, ax = plt.subplots(2, 1, figsize=(6.4, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1]))
    t = np.linspace(0, 2 * np.pi, 400)
    e = np.linalg.cholesky(np.linalg.inv(H)) @ np.array([np.cos(t), np.sin(t)])
    ax[0].plot(e[1], e[0], color=REF)
    ax[0].axhline(0, color=GREY, lw=0.8)
    for sd, c, ls, touch in ((np.sqrt(var), C[0], "-", 1 / np.sqrt(2)), (1 / np.sqrt(H[1, 1]), C[1], "--", 0.0)):   # x0 where the line meets the ellipse
        x = np.linspace(-4, 4, 400)
        ax[1].plot(x, np.exp(-0.5 * (x / sd)**2) / sd / np.sqrt(2 * np.pi), color=c, ls=ls)
        for q in (-sd, sd):
            for a, lim in ((ax[0], (-1.5, np.sign(q) * touch)), (ax[1], (np.exp(-0.5) / sd / np.sqrt(2 * np.pi), 0.46))):
                a.plot([q, q], lim, color=c, ls=ls, lw=1.1)
    ax[0].plot([-1, 1], [0, 0], color=C[1], lw=3, solid_capstyle="butt")
    ax[0].set_ylabel("old pose $x_0$ (m)"); ax[0].set_ylim(-1.5, 1.5); ax[0].set_aspect("equal")
    ax[1].set_xlabel("kept pose $x_1$ (m)"); ax[1].set_ylabel("density (1/m)"); ax[1].set_ylim(0, 0.46); ax[1].set_xlim(-4, 4)
    ax[1].annotate("$x_0$ marginalised:\nthe shadow", (1.9, 0.2), textcoords="offset points", xytext=(0, 0), color=REF)
    ax[1].annotate("$x_0$ held at 0:\nthe slice", (-3.4, 0.35), textcoords="offset points", xytext=(0, 0), color=REF)
    f.tight_layout()
    R.fig(f, "shadow-and-slice")


def bayes_tree():
    """A route of three lobes through one junction: its Bayes tree, and the cliques that a new factor opens."""
    loops = [(0, 4), (0, 8), (0, 12)]
    pairs = [(k, k + 1) for k in range(12)] + loops
    order = [1, 3, 5, 7, 9, 11, 2, 6, 10, 4, 8, 0, 12]
    pos = {v: k for k, v in enumerate(order)}
    adj, sep = graph.adjacency(13, pairs), {}
    nb = {v: {u for u in range(13) if adj[v] >> u & 1} for v in range(13)}
    for v in order:                                                     # eq-graph-elim, keeping the separators
        sep[v] = {u for u in nb[v] if pos[u] > pos[v]}
        for u in sep[v]:
            nb[u] |= sep[v] - {u}
    assert sum(map(len, sep.values())) == graph.eliminate(adj, order)[0]
    front, parent, home = [], [], {}                                    # cliques, from the last variable eliminated to the first
    for v in reversed(order):
        p = home[min(sep[v], key=pos.get)] if sep[v] else None
        if p is not None and sep[v] == set(front[p]) | (set().union(*(sep[u] for u in front[p])) - set(front[p])):
            front[p].insert(0, v); home[v] = p
        else:
            front.append([v]); parent.append(p); home[v] = len(front) - 1

    def opened(vs):
        out = set()
        for c in (home[v] for v in vs):
            while c is not None:
                out.add(c); c = parent[c]
        return out

    def factor(ps):                                                     # numeric check: rows outside the opened cliques must not change
        H = 1e-3 * np.eye(13)
        for i, j in ps:
            H[np.ix_([i, j], [i, j])] += [[1, -0.9], [-0.9, 1]]
        return np.linalg.cholesky(H[np.ix_(order, order)])
    child = {c: [k for k in range(len(front)) if parent[k] == c] for c in range(len(front))}
    xy, leaf = {}, [0]

    def place(c, depth):
        for k in sorted(child[c], key=lambda k: min(front[k])):
            place(k, depth + 1)
        if child[c]:
            x = np.mean([xy[k][0] for k in child[c]])
        else:
            x = leaf[0]; leaf[0] += 1
        xy[c] = (x, -depth)
    place(0, 0)
    f = plt.figure(figsize=(9, 5.6))
    gs = f.add_gridspec(2, 2, width_ratios=[1, 2.1])
    m = f.add_subplot(gs[:, 0])
    P = np.zeros((13, 2))
    for k in range(3):
        a0 = np.radians(90 - 120 * k)
        for q, (r, da) in enumerate(((1.15, 32), (1.75, 0), (1.15, -32))):
            P[4 * k + q + 1] = r * np.cos(a0 + np.radians(da)), r * np.sin(a0 + np.radians(da))
    for v, a0 in ((4, 30), (8, -90), (12, 150)):
        P[v] = 0.55 * np.cos(np.radians(a0)), 0.55 * np.sin(np.radians(a0))
    m.plot(*P.T, color=GREY, lw=1.6, zorder=1)
    for i, j in loops:
        m.plot(*P[[i, j]].T, color=GREY, lw=1.4, ls=":", zorder=1)
    m.plot(*P[[12, 2]].T, color=C[1], ls="--", zorder=1)
    for v in range(13):
        m.plot(*P[v], "o", ms=15, mfc="white", mec=REF, zorder=2)
        m.annotate(str(v), P[v], ha="center", va="center", fontsize=8.5, color=REF, zorder=3)
    m.set_aspect("equal"); m.axis("off"); m.set_title("the route")
    f0 = factor(pairs)
    for row, (new, name) in enumerate((((12,), "a new pose after 12, by odometry"), ((12, 2), "a loop closure between 12 and 2"))):
        a = f.add_subplot(gs[row, 1])
        hot = opened(new)
        f1 = factor(pairs + ([new] if len(new) == 2 else []))
        if len(new) == 2:
            changed = {order[k] for k in range(13) if not np.allclose(f0[:, k], f1[:, k], atol=1e-12)}
            assert changed and changed <= {v for c in hot for v in front[c]}
        for c, p in enumerate(parent):
            if p is not None:
                a.plot(*np.array([xy[c], xy[p]]).T, color=GREY, lw=1.2, zorder=1)
        for c in range(len(front)):
            on = c in hot
            s = set().union(*(sep[u] for u in front[c])) - set(front[c])
            a.annotate(" ".join(map(str, front[c])) + (" | " + " ".join(map(str, sorted(s))) if s else ""), xy[c], ha="center", va="center", fontsize=9,
                       color=REF, zorder=3, bbox=dict(boxstyle="round,pad=0.35", fc="#fde3d6" if on else "white", ec=C[1] if on else C[0], lw=2.2 if on else 1.2))
        a.set_xlim(-0.6, leaf[0] - 0.4); a.set_ylim(min(y for _, y in xy.values()) - 0.4, 0.4); a.axis("off"); a.set_title(name)
    f.tight_layout()
    R.fig(f, "bayes-tree")


for draw in (first_move, soft_directions, shadow_and_slice, bayes_tree):
    draw()
