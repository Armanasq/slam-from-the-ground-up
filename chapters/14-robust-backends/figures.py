"""The drawings of chapter 14 that need no data. Usage: python chapters/14-robust-backends/figures.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2 as chi2_dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import graph, opt, robust

R = Results(__file__)
GREY = "#666666"
G = graph.SE2


class Line:
    """One unknown position x on a line: block 0 is the odometry, the others are loop closures that claim x = z."""

    def __init__(self, z, sd):
        self.z, self.sd = np.asarray(z, float), np.asarray(sd, float)

    def residual(self, x):
        return ((x[0] - self.z) / self.sd)[:, None]

    def jacobian(self, x):
        return (1 / self.sd)[:, None]

    def retract(self, x, dx):
        return x + dx


def landscape():
    """GNC with truncated least squares on one unknown: the surrogate cost of three stages and the estimate it carries."""
    rng = np.random.default_rng(1)
    z = np.r_[9.0, rng.normal(0, 1, 7), 10.4, 11.0, 17.0]             # odometry, seven true closures near 0, three false ones
    prob, loop, c2 = Line(z, np.r_[6.0, np.ones(10)]), np.arange(11) > 0, chi2_dist.ppf(0.99, 1)
    X, w, h = robust.gnc(prob, np.array([9.0]), loop, c2, keep=True)
    xs = np.linspace(-6, 20, 900)

    def cost(x, mu):
        r2 = robust.chi2(prob, np.array([x]))
        if mu is None:                                                  # the kernel itself, truncated least squares
            return 0.5 * r2[0] + 0.5 * np.minimum(r2[1:], c2).sum()
        v = robust.gnc_weights(r2[1:], mu, c2, "tls")
        return 0.5 * r2[0] + 0.5 * (v * r2[1:] + mu * (1 - v) / (mu + v) * c2).sum()
    one = robust.gnc_weights(6.41, 1.0, chi2_dist.ppf(0.99, 3), "tls")
    assert np.isclose(one, 0.8814, atol=5e-5)                           # the weight worked by hand in the text
    direct = opt.solve(prob, np.array([9.0]), kernel=robust.on_loops(
        opt.Kernel("TLS", lambda u: 0.5 * np.minimum(u * u, c2), lambda u: (u * u <= c2) * 1.0), loop))[0]
    assert abs(X[0] - z[1:8].mean()) < 0.5 < abs(direct[0])
    f, ax = plt.subplots(1, 3, figsize=(9, 3.3), sharex=True)
    k = [0, next(i for i, m in enumerate(h["mu"]) if m > 0.12), len(h["mu"]) - 1]
    for a, i in zip(ax, k):
        mu = h["mu"][i]
        y = np.array([cost(x, None if i == k[2] else mu) for x in xs])
        a.plot(xs, y, color=C[0])
        lo, hi = y.min(), y.max()
        a.set_ylim(lo - 0.22 * (hi - lo), hi + 0.05 * (hi - lo))
        for q, c, m in ((z[1:8], REF, "|"), (z[8:], C[1], "x")):
            a.plot(q, np.full(len(q), lo - 0.14 * (hi - lo)), m, color=c, ms=8, ls="none", mew=1.6)
        x = h["X"][i + 1][0]
        a.plot(x, cost(x, None if i == k[2] else mu), "o", color=C[0], ms=8, zorder=4)
        a.set_xlabel("x (m)")
        a.set_title((f"stage {i + 1}, $\\mu$ = {mu:.2g}" if i < k[2] else f"last stage, $\\mu$ = {mu:.2g}"))
    ax[2].plot(direct[0], cost(direct[0], None), "s", color=C[1], ms=8, zorder=4)
    ax[2].annotate("the kernel alone,\nfrom dead reckoning", (direct[0], cost(direct[0], None)), textcoords="offset points", xytext=(-6, -52), ha="center", color=REF, fontsize=9)
    ax[2].annotate("GNC", (X[0], cost(X[0], None)), textcoords="offset points", xytext=(9, -4), color=REF, fontsize=9)
    ax[0].set_ylabel("cost")
    f.tight_layout()
    R.fig(f, "gnc-landscape")


def route():
    """Two laps round a room, one metre per step, the second one metre inside the first; and the dead-reckoned version."""
    way = [(0, 0), (10, 0), (10, 7), (0, 7), (0, 1), (9, 1), (9, 6), (1, 6)]
    X = []
    for (x0, y0), (x1, y1) in zip(way[:-1], way[1:]):
        m, th = int(abs(x1 - x0) + abs(y1 - y0)), np.arctan2(y1 - y0, x1 - x0)
        X += [graph.exp_se2_params(x0 + k * np.cos(th), y0 + k * np.sin(th), th) for k in range(m)]
    X = np.array(X)
    odo = np.tile(np.diag([0.03, 0.03, 0.01])**2, (len(X) - 1, 1, 1))
    rng = np.random.default_rng(3)
    D = [X[0]]
    for k in range(len(X) - 1):
        D.append(D[-1] @ G.inv(X[k]) @ X[k + 1] @ G.exp(rng.multivariate_normal(np.zeros(3), odo[k])))
    return X, np.array(D), odo, rng


def at(X, x, y, first=True):
    k = np.flatnonzero(np.hypot(X[:, 0, 2] - x, X[:, 1, 2] - y) < 0.1)
    return int(k[0] if first else k[-1])


def cycles():
    """The cycle of eq-robust-pcm walked from pose a0: two true closures, a true and a false one, two false ones of one group."""
    X, D, odo, rng = route()
    S = robust.odometry_prefix(G, D, odo)
    sd = np.diag([0.1, 0.1, 0.02])
    rel = lambda i, j, claim: (i, j, G.inv(X[i]) @ claim @ X[j] @ G.exp(sd @ rng.standard_normal(3)), sd**2)
    I = np.eye(3)
    i0, i1, i2 = at(X, 3, 0), at(X, 10, 3), at(X, 7, 7)
    j0, j1 = at(X, 3, 1), at(X, 9, 3)
    F = X[i2] @ graph.exp_se2_params(0, 1, 0) @ G.inv(X[j0])           # the false claim: the stretch from j0 runs beside the stretch from i2
    d = j1 - j0
    a, b = rel(i0, j0, I), rel(i1, j1, I)
    fa, fb = rel(i2, j0, F), rel(i2 + d, j0 + d, F)
    gate = chi2_dist.ppf(0.99, 3)
    assert np.isclose(gate, 11.34, atol=0.005)
    f, ax = plt.subplots(1, 3, figsize=(9, 3.7), sharey=True)
    for k, (p, (u, v), title) in enumerate(zip(ax, ((a, b), (a, fb), (fa, fb)), ("both true", "one true, one false", "both false, one group"))):
        q = robust.pcm_consistency(G, D, S, [u, v])[0, 1]
        assert (q < gate) == (k != 1)
        p.plot(D[:, 0, 2], D[:, 1, 2], color="#cccccc", lw=3.5, zorder=0)
        P = D[u[0]]
        walk = [P[:2, 2]]
        def link(P, Z, c, ls):
            Q = P @ Z
            p.plot(*np.array([P[:2, 2], Q[:2, 2]]).T, color=c, ls=ls, lw=2.4, zorder=3)
            return Q
        def along(P, i, j, c):
            step = 1 if j > i else -1
            T = np.array([P @ G.inv(D[i]) @ D[m] for m in range(i, j + step, step)])
            p.plot(T[:, 0, 2], T[:, 1, 2], color=c, lw=1.8, zorder=2)
            m = len(T) // 2
            p.annotate("", T[m, :2, 2], T[m - 1, :2, 2], arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8, shrinkA=0, shrinkB=0))
            return T[-1]
        start = P[:2, 2]
        P = link(P, u[2], C[2] if k < 2 else C[1], "-" if k < 2 else "--")
        P = along(P, u[1], v[1], C[0])
        P = link(P, G.inv(v[2]), C[2] if k < 1 else C[1], "-" if k < 1 else "--")
        P = along(P, v[0], u[0], C[0])
        p.plot(*start, "o", color=REF, ms=7, zorder=5); p.plot(*P[:2, 2], "s", mfc="white", mec=REF, ms=8, mew=1.6, zorder=4)
        p.set_title(f"{title}\nstatistic {q:,.{0 if q > 100 else 1}f}, gate {gate:.1f}"); p.set_aspect("equal"); p.set_xlabel("x (m)")
        p.set_xlim(-2, 11); p.set_ylim(-0.8, 8.6); p.set_xticks(range(0, 11, 5))
    ax[0].set_ylabel("y (m)")
    f.tight_layout()
    R.fig(f, "pcm-cycle")


def phi_scale():
    """The chi-square of a true six-dof closure, and the DCS weight at two values of Phi."""
    x = np.linspace(0, 25, 1000)
    law = chi2_dist(6)
    assert np.isclose(law.sf(1), 0.986, atol=5e-4) and np.isclose(law.sf(10), 0.125, atol=5e-4)     # the shares in the text
    f, ax = plt.subplots(2, 1, figsize=(6.6, 4.8), sharex=True)
    ax[0].plot(x, law.pdf(x), color=REF)
    ax[0].fill_between(x, law.pdf(x), where=x >= 10, color=C[0], alpha=0.35, lw=0)
    ax[0].fill_between(x, law.pdf(x), where=(x >= 1) & (x <= 10), color=C[1], alpha=0.25, lw=0)
    ax[0].annotate("turned down only\nby $\\Phi = 1$", (5, 0.045), ha="center", color=REF)
    ax[0].annotate("turned down\nby both", (11.8, 0.05), color=REF)
    ax[0].set_ylabel("density"); ax[0].set_ylim(0, 0.145); ax[0].set_title("$\\chi^2$ of a true closure with six degrees of freedom")
    for phi, c, ls, xy in ((1, C[1], "--", (3.4, 0.28)), (10, C[0], "-", (13.6, 0.76))):
        ax[1].plot(x, robust.dcs_scale(x, phi)**2, color=c, ls=ls); ax[1].annotate(f"$\\Phi = {phi}$", xy, color=REF)
    ax[1].set_ylabel("DCS weight $s^2$"); ax[1].set_xlabel("$\\chi^2$ of the closure"); ax[1].set_ylim(0, 1.08); ax[1].set_xlim(0, 25)
    for a in ax:
        a.axvline(law.ppf(0.99), color=GREY, ls=":", lw=1.2)
    ax[0].annotate("99 % gate", (law.ppf(0.99), 0.13), textcoords="offset points", xytext=(5, 0), color=REF)
    f.tight_layout()
    R.fig(f, "phi-scale")


def near_misses():
    """Share of pairs (true closure, false closure) that pass the PCM gate, against how far the false one is off."""
    X, _, odo, _ = route()
    rng = np.random.default_rng(5)
    sd = np.diag([0.05, 0.05, 0.01])
    gate, off = chi2_dist.ppf(0.99, 3), np.r_[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    ks, n = (0.25, 1.0, 4.0), 400
    odo = 4 * odo
    got = np.zeros((len(ks), len(off)))
    i0, j0, i1, j1 = at(X, 3, 0), at(X, 3, 1), at(X, 3, 7), at(X, 4, 6)
    for _ in range(n):
        D = [X[0]]
        for k in range(len(X) - 1):
            D.append(D[-1] @ G.inv(X[k]) @ X[k + 1] @ G.exp(rng.multivariate_normal(np.zeros(3), odo[k])))
        D = np.array(D)
        loops = [(i0, j0, G.inv(X[i0]) @ X[j0] @ G.exp(sd @ rng.standard_normal(3)), sd**2)]
        for d in off:
            th = rng.uniform(-np.pi, np.pi)
            Z = G.inv(X[i1]) @ X[j1] @ G.exp(sd @ rng.standard_normal(3))
            Z[:2, 2] += d * np.array([np.cos(th), np.sin(th)])
            loops.append((i1, j1, Z, sd**2))
        for r, k in enumerate(ks):
            got[r] += robust.pcm_consistency(G, D, robust.odometry_prefix(G, D, k * odo), loops)[0, 1:] < gate
    got *= 100 / n
    assert abs(got[1, 0] - 99) < 3 * np.sqrt(99 * 1 / n)                # the exact covariance passes 99 % of the true pairs
    assert abs(got[0, 0] - 100 * chi2_dist(3).cdf(gate / 4)) < 8      # a covariance 4 times too small multiplies the statistic by 4
    f, ax = plt.subplots(figsize=(6.6, 3.7))
    for y, k, c, ls, m, name, xy in zip(got, ks, (C[1], REF, C[0]), ("--", "-", "-."), "s^o", ("understated,\nk = 0.25", "exact, k = 1", "overstated, k = 4"),
                                        ((0.08, 12), (1.45, 55), (2.95, 70))):
        ax.plot(off, y, color=c, ls=ls, marker=m, ms=5); ax.annotate(name, xy, color=REF)
    ax.set_xlabel("error of the second closure (m)"); ax.set_ylabel("pairs that pass the gate (%)"); ax.set_ylim(-2, 104); ax.set_xlim(-0.05, 5.05)
    R.fig(f, "pcm-near-misses")


for draw in (landscape, cycles, phi_scale, near_misses):
    draw()
