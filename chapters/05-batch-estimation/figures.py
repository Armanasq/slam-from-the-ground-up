"""The drawings of chapter 05 that need no data. Usage: python chapters/05-batch-estimation/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import opt

R = Results(__file__)
GREY = "#666666"
X, Y = np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.7, 7.4])     # the three points of the hand example
prob = opt.VectorProblem(lambda p: np.exp(p[0] * X + p[1]) - Y, lambda p: np.exp(p[0] * X + p[1])[:, None] * np.c_[X, np.ones(3)])


def cost(p):
    return 0.5 * np.sum(prob.residual(np.asarray(p)).ravel()**2)


J, r = prob.jacobian(np.zeros(2)), prob.residual(np.zeros(2)).ravel()
H, g = J.T @ J, J.T @ r
GN = np.linalg.solve(H, -g)
assert np.allclose(H, [[5, 3], [3, 3]]) and np.allclose(GN, [3.2, -0.5])                       # by hand in the text


def model(d):
    return cost(np.zeros(2)) + g @ d + 0.5 * d @ H @ d


def along_the_step():
    """The cost and its quadratic model along the first Gauss-Newton step of the hand example."""
    s = np.linspace(0, 1, 400)
    f, ax = plt.subplots(figsize=(6.6, 3.7))
    F, L = np.array([cost(t * GN) for t in s]), np.array([model(t * GN) for t in s])
    assert np.isclose(L[-1], 0.75) and 6.3e4 < F[-1] < 6.5e4                                    # by hand in the text
    ax.semilogy(s, F, color=REF, lw=2); ax.semilogy(s, L, color=C[0], ls="--")
    ax.plot(0, F[0], "o", color=REF, ms=7); ax.plot(1, F[-1], "o", color=C[1], ms=8); ax.plot(1, L[-1], "s", color=C[0], ms=8)
    ax.axhline(F[0], color=GREY, lw=0.9, ls=":")
    k = F.argmin()
    ax.plot(s[k], F[k], "v", color=C[2], ms=9)
    ax.annotate("true cost", (0.66, 1.4e3), color=REF, ha="right"); ax.annotate("model", (0.73, 0.85), color=REF, ha="right")
    ax.annotate("cost at the start", (0.99, F[0]), textcoords="offset points", xytext=(0, 5), ha="right", color=REF)
    ax.annotate("lowest true cost on this line", (s[k], F[k]), textcoords="offset points", xytext=(11, -4), color=REF)
    ax.set_xlabel("part of the Gauss-Newton step taken"); ax.set_ylabel("cost"); ax.set_ylim(0.008, 2e5)
    R.fig(f, "along-the-step")


def damped_steps():
    """All the steps that damping can make from the start of the hand example, and the ones the solver tries."""
    step = lambda mu: np.linalg.solve(H + mu * np.diag(np.diag(H)), -g)
    trial, mu, nu = [1e-3], 1e-3, 2.0
    ratio = lambda mu: (cost(np.zeros(2)) - cost(step(mu))) / (0.5 * step(mu) @ (mu * np.diag(H) * step(mu) - g))
    while ratio(mu) <= 0:                                       # Nielsen's rule for rejected steps
        mu, nu = mu * nu, 2 * nu
        trial.append(mu)
    h = opt.solve(prob, np.zeros(2), max_iter=1)[1]
    assert h["factorisations"] == len(trial) and np.isclose(h["cost"][1], cost(step(mu))) and abs(h["cost"][1] - 19.9) < 0.05    # printed in the text
    f, ax = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a, b = np.linspace(-0.4, 3.7, 220), np.linspace(-1.4, 1.5, 160)
    Z = np.array([[cost((p, q)) for p in a] for q in b])
    ax[0].contour(a, b, np.log10(Z), levels=np.arange(-1, 6.1, 0.5), colors="#c9c9c9", linewidths=0.8, linestyles="-")
    ax[0].contour(a, b, Z, levels=[cost(np.zeros(2))], colors=[C[2]], linewidths=1.6)
    m = np.logspace(-4, 3, 300)
    q = np.array([step(u) for u in m])
    ax[0].plot(*q.T, color=C[0], lw=2)
    ax[0].plot(0, 0, "s", color=REF, ms=7); ax[0].plot(1.00546, -0.00962, "*", color=REF, ms=13)
    d = -g / np.linalg.norm(g)
    for k, u in enumerate(trial):
        ok = u == trial[-1]
        ax[0].plot(*step(u), "o" if ok else "X", color=C[2] if ok else C[1], ms=8, mec="white", zorder=5)
        ax[1].plot(u, ratio(u), "o" if ok else "X", color=C[2] if ok else C[1], ms=8, mec="white", zorder=5, clip_on=False)
    ax[0].annotate("start", (0, 0), textcoords="offset points", xytext=(-9, -18), ha="center", color=REF, bbox=dict(fc="white", ec="none", pad=1)); ax[0].annotate("minimum", (1.005, -0.0096), textcoords="offset points", xytext=(0, -21), ha="center", color=REF, bbox=dict(fc="white", ec="none", pad=1))
    ax[0].annotate("Gauss-Newton\nstep", GN, textcoords="offset points", xytext=(-4, -36), ha="center", color=REF, bbox=dict(fc="white", ec="none", pad=1))
    ax[0].set_xlabel("a"); ax[0].set_ylabel("b"); ax[0].set_xlim(-0.4, 3.7); ax[0].set_ylim(-1.4, 1.5)
    ax[1].semilogx(m, [ratio(u) for u in m], color=C[0], lw=2); ax[1].axhline(0, color=GREY, lw=0.9)
    ax[1].set_yscale("symlog", linthresh=1); ax[1].set_ylim(-1e4, 3)
    ax[1].set_xlabel(r"damping $\mu$"); ax[1].set_ylabel(r"gain ratio $\varrho$")
    f.tight_layout()
    R.fig(f, "damped-steps")


def damping_rules():
    """What the next damping is multiplied by, as a function of the gain ratio, in three of the rules of the table."""
    x = np.linspace(-0.3, 1.3, 1601)
    niel = np.where(x > 0, np.maximum(1 / 3, 1 - (2 * x - 1)**3), 2.0)
    marq = np.where(x > 0.75, 1 / 3, np.where(x < 0.25, 2.0, 1.0))
    ten = np.where(x > 0, 0.1, 10.0)
    assert np.isclose(niel[np.argmin(abs(x - 0.5))], 1) and np.isclose(niel[np.argmin(abs(x - 1e-3))], 2, atol=0.02)
    f, ax = plt.subplots(figsize=(6.8, 3.8))
    for y, c, ls in ((ten, C[2], ":"), (marq, C[1], "--"), (niel, C[0], "-")):
        ax.semilogy(x, y, color=c, ls=ls, lw=2.2)
    ax.axvline(0, color=GREY, lw=0.9)
    ax.annotate("rejected", (-0.02, 0.055), ha="right", color=GREY); ax.annotate("accepted", (0.02, 0.055), color=GREY)
    ax.annotate("×10 rule", (0.5, 0.115), color=REF); ax.annotate("Marquardt's rule", (0.27, 1.12), color=REF, va="bottom"); ax.annotate("Nielsen's rule", (0.88, 0.62), color=REF)
    ax.set_yticks([0.1, 1 / 3, 1, 2, 10], ["1/10", "1/3", "1", "2", "10"]); ax.minorticks_off(); ax.set_ylim(0.045, 16); ax.set_xlim(-0.3, 1.3)
    ax.set_xlabel(r"gain ratio $\varrho$"); ax.set_ylabel(r"next $\mu$ divided by this one")
    R.fig(f, "damping-rules")


def shared_bias():
    """The end of a chain of n steps with the same standard deviation per step: independent errors, and 5 % of the variance shared."""
    f, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    n, rng = np.arange(1, 101), np.random.default_rng(4)
    for a, fr, tit in ((ax[0], 0.0, "independent errors"), (ax[1], 0.05, "5 % of the variance is common")):
        w = np.sqrt(1 - fr) * rng.normal(size=(4000, 100)) + np.sqrt(fr) * rng.normal(size=(4000, 1))
        e, sd = np.cumsum(w, axis=1), np.sqrt((1 - fr) * n + fr * n**2)                     # eq-common-bias
        assert abs(e[:, -1].std() / sd[-1] - 1) < 0.04
        a.fill_between(n, -2 * np.sqrt(n), 2 * np.sqrt(n), color="#d9d9d9", lw=0)
        a.plot(n, e[:40].T, color=C[0] if fr == 0 else C[1], lw=0.7, alpha=0.7)
        for s in (-2, 2):
            a.plot(n, s * sd, color=REF, ls="--", lw=1.6)
        a.set_title(tit); a.set_xlabel("step n")
    assert np.isclose(sd[-1]**2, 595)                           # by hand in the text
    ax[0].set_ylabel(r"position error, in units of $\sigma$")
    f.tight_layout()
    R.fig(f, "shared-bias")


def two_minima():
    """The cost of one unknown measured five times near 0 and once at 12, under three kernels."""
    z = np.array([-1.2, -0.5, 0.1, 0.6, 1.0, 12.0])
    x = np.linspace(-6, 16, 2201)
    f, ax = plt.subplots(3, 1, figsize=(6.8, 5.4), sharex=True)
    for a, k, name, c in zip(ax, (opt.L2, opt.huber(1.5), opt.geman_mcclure(1.5)), ("least squares", "Huber", "Geman-McClure"), (REF, C[0], C[2])):
        F = np.array([sum(k.rho(np.array([abs(t - q)]))[0] for q in z) for t in x])
        a.plot(x, F, color=c, lw=2)
        low = np.nonzero((F[1:-1] < F[:-2]) & (F[1:-1] <= F[2:]))[0] + 1
        a.plot(x[low], F[low], "o", color=C[1], ms=7)
        if name == "least squares":
            assert np.isclose(x[low][0], z.mean(), atol=0.011)  # the mean, by hand 2.0
        a.plot(z, np.full(6, F.min() - 0.13 * (F.max() - F.min())), "|", color=REF, ms=9, mew=1.6)
        a.set_ylabel("cost"); a.set_title(name, loc="left"); a.set_ylim(F.min() - 0.22 * (F.max() - F.min()), None)
    ax[2].set_xlabel("unknown x (standard deviations)")
    f.tight_layout()
    R.fig(f, "two-minima")


for draw in (along_the_step, damped_steps, damping_rules, shared_bias, two_minima):
    draw()
