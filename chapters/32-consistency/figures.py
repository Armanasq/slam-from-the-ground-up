"""The drawings of chapter 32 that need no data. Usage: python chapters/32-consistency/figures.py"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import consistency as cs

R = Results(__file__)
GREY = "#8a8a8a"
BOOK = json.loads((R.dir / "results.json").read_text())["values"]


def nees_as_distance():
    """The three errors worked by hand, against contours of equal NEES, and the same errors whitened."""
    P = np.array([[0.04, 0.02], [0.02, 0.09]])
    E = np.array([[0.3, -0.15], [-0.1, -0.2], [0.1, 0.1]])
    n = cs.nees(E, P)
    assert np.allclose(n, [3.375, 0.53125, 0.28125], atol=1e-12)         # by hand in the text
    L = np.linalg.cholesky(P)
    a = np.linspace(0, 2 * np.pi, 200)
    circle = np.c_[np.cos(a), np.sin(a)]
    off = [(11, -4), (-7, 5), (-2, 7)]
    f, ax = plt.subplots(1, 2, figsize=(8.8, 4.1))
    for v, c, ls in ((1.0, C[0], "-"), (n[0], C[1], "--"), (-2 * np.log(0.025), REF, ":")):
        q = np.sqrt(v) * circle
        for x, k in ((q @ L.T, 0), (q, 1)):
            ax[k].plot(*x.T, color=c, ls=ls)
            top = x[np.argmax(x[:, 1])]
            ax[k].annotate(f"NEES {v:.3g}", top, textcoords="offset points", xytext=(0, 3), ha="center", color=REF, fontsize=9)
    for x, k in ((E, 0), (np.linalg.solve(L, E.T).T, 1)):
        for p, name, o in zip(x, "ABC", off):
            ax[k].plot(*np.c_[[0, 0], p], color=GREY, lw=1)
            ax[k].plot(*p, "o", color=REF)
            ax[k].annotate(name, p, textcoords="offset points", xytext=o, ha="center", color=REF, weight="bold")
        ax[k].set_aspect("equal")
    ax[0].set_xlabel("error in x (m)"); ax[0].set_ylabel("error in y (m)"); ax[0].set_title("the errors")
    ax[0].text(1.12, 0.5, "\n".join(f"{k}: {v:.3f}" for k, v in zip("ABC", n)), transform=ax[0].transAxes, va="center", color=REF)
    ax[1].set_xlabel("$w_1$"); ax[1].set_ylabel("$w_2$"); ax[1].set_title(r"whitened, $w = L^{-1}\hat e$")
    ax[0].set_ylim(-0.95, 0.95); ax[1].set_ylim(-3.1, 3.1)
    f.tight_layout()
    R.fig(f, "nees-as-distance")


def power():
    """A covariance half as large as it should be, seen by 3 and by 32 runs, and the power against the factor (d = 2)."""
    d, lam = 2, 2.0
    lo, hi = cs.band(3, d)
    assert abs(lo - 0.4124) < 1e-4 and abs(hi - 4.816) < 1e-3               # by hand in the text
    f, ax = plt.subplots(1, 3, figsize=(9, 3.3), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for a, n in zip(ax, (3, 32)):
        lo, hi = cs.band(n, d)
        x = np.linspace(0.01, 9.5, 900)
        for s, c, ls in ((1.0, REF, "-"), (lam, C[1], "--")):
            y = chi2.pdf(x * n / s, n * d) * n / s
            a.plot(x, y, color=c, ls=ls)
            if s > 1:
                a.fill_between(x, 0, y, where=x > hi, color=c, alpha=0.35, lw=0)
        a.axvspan(lo, hi, color="#dddddd", alpha=0.6, lw=0, zorder=0)
        a.set_title(f"{n} runs"); a.set_xlabel("mean NEES"); a.set_ylim(0, None); a.set_xlim(0, 9.5)
    ax[0].set_ylabel("probability density")
    ax[0].annotate("covariance right", (2.6, 0.32), textcoords="offset points", xytext=(4, 2), color=REF)
    ax[0].annotate("truth twice\nas large", (4.9, 0.14), textcoords="offset points", xytext=(4, 4), color=REF)
    s = np.geomspace(1, 8, 300)
    for n, c, ls in ((3, C[2], "-."), (10, C[1], "--"), (32, C[0], "-")):
        lo, hi = np.array(cs.band(n, d)) * n
        p = chi2.sf(hi / s, n * d) + chi2.cdf(lo / s, n * d)
        ax[2].semilogx(s, p, color=c, ls=ls)
        m = cs.mde(n, d)[0]
        assert abs(chi2.sf(hi / m, n * d) - 0.8) < 1e-9
        ax[2].plot(m, 0.8, "o", color=c, ms=5)
        i = np.argmin(np.abs(p - 0.5))
        ax[2].annotate(f"{n}", (s[i], p[i]), textcoords="offset points", xytext=(5, -9) if n < 32 else (-18, 4), color=REF)
    ax[2].axhline(0.8, color=GREY, lw=0.8); ax[2].set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"]); ax[2].minorticks_off()
    ax[2].set_xlabel(r"true covariance / reported, $\lambda$"); ax[2].set_ylabel("chance to notice"); ax[2].set_title("number of runs")
    f.tight_layout()
    R.fig(f, "power")


def recursion():
    """Ten scalar poses in a chain with two loop closures: what row 3 of the factor needs from the covariance."""
    n, i = 10, 3
    H = np.zeros((n, n)); H[0, 0] = 1.0
    for a, b in [(k, k + 1) for k in range(n - 1)] + [(1, 6), (2, 9)]:
        H[np.ix_([a, b], [a, b])] += [[1, -1], [-1, 1]]
    U = np.linalg.cholesky(H).T
    U[np.abs(U) < 1e-12] = 0
    S = cs.cov_from_factor(sp.csr_matrix(U))
    on = np.isfinite(S)
    assert np.allclose(S[on], np.linalg.inv(H)[on], atol=1e-12) and (~on).any()      # the dense inverse
    J = [j for j in range(i + 1, n) if U[i, j]]
    f, ax = plt.subplots(1, 2, figsize=(8.4, 4.4))
    grid = np.zeros((n, n), int)
    grid[U != 0] = 1
    grid[(U != 0) & (H == 0)] = 2
    cov = on.astype(int)
    for M, a, col in ((grid, ax[0], ["white", C[0], "#9cc5f2"]), (cov, ax[1], ["white", "#cfe2f8", "#cfe2f8"])):
        a.imshow(M, cmap=ListedColormap(col), vmin=0, vmax=2, extent=(-0.5, n - 0.5, n - 0.5, -0.5))
        a.grid(False)
        a.set_xticks(range(n)); a.set_yticks(range(n)); a.tick_params(length=0)
        for k in range(n + 1):
            a.axhline(k - 0.5, color="#dddddd", lw=0.6); a.axvline(k - 0.5, color="#dddddd", lw=0.6)
        for s in a.spines.values():
            s.set_visible(False)
        a.set_xlabel("column")
    ax[0].set_ylabel("row"); ax[0].set_title("the factor R")
    ax[1].set_title(r"the covariance $\Sigma$")
    ax[0].add_patch(Rectangle((i - 0.5, i - 0.5), n - i, 1, fill=False, ec=C[1], lw=2.6, zorder=5))
    for j in J:
        for k in J:
            ax[1].add_patch(Rectangle((j - 0.5, k - 0.5), 1, 1, fc=C[1], ec="white"))
        ax[1].text(j, i, "=", ha="center", va="center", color=REF, weight="bold")
    ax[1].text(i, i, "=", ha="center", va="center", color=REF, weight="bold")
    f.tight_layout()
    R.fig(f, "recursion")


def whiteness():
    """Normalised innovations of the two filters that both pass on NEES: q tuned to hide a bias, and the bias in the state."""
    dt, every, r, q, sb, qt = 0.1, 30, 0.25, 0.2, 0.5, float(BOOK["k_q_tuned"])
    A = np.array([[1, dt, dt**2 / 2], [0, 1, dt], [0, 0, 1]])

    def Q(s):
        M = np.zeros((3, 3)); M[:2, :2] = s * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        return M

    def run(aug, steps, runs, bias=None, seed=1):
        g = np.random.default_rng(seed)
        S0 = np.diag([0.25, 0.04, sb**2])
        y = g.standard_normal((runs, 3)) * np.sqrt(np.diag(S0))
        if bias is not None:
            y[:, 2] = bias
        P = S0.copy()
        if not aug:
            P[2, 2] = 0                            # the filter believes there is no bias
        L, x, out = np.linalg.cholesky(Q(q)[:2, :2]), np.zeros((runs, 3)), []
        for k in range(steps):
            if k:
                y = y @ A.T
                y[:, :2] += g.standard_normal((runs, 2)) @ L.T
                x, P = x @ A.T, A @ P @ A.T + Q(q if aug else qt)
            if k % every == 0:
                s = P[0, 0] + r
                G, nu = P[:, 0] / s, y[:, 0] + np.sqrt(r) * g.standard_normal(runs) - x[:, 0]
                x, P = x + nu[:, None] * G, P - np.outer(G, G) * s
                out.append(nu / np.sqrt(s))
        return np.array(out)[1:]
    f, ax = plt.subplots(1, 3, figsize=(9, 3.4), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    rho = []
    for a, aug, c, m, name in ((ax[1], False, C[1], "s", "q tuned"), (ax[2], True, C[0], "o", "bias in the state")):
        one = run(aug, 1200, 1, bias=0.5)[:, 0]
        ax[0].plot(3.0 * np.arange(1, len(one) + 1), one, color=c, marker=m, ms=4, lw=1, ls="--" if m == "s" else "-", label=name)
        n = run(aug, 300, 20000)
        rho.append(np.mean([np.corrcoef(n[k], n[k + 1])[0, 1] for k in range(len(n) - 1)]))
        a.plot(n[-2, :500], n[-1, :500], m, color=c, ms=3, alpha=0.55, mew=0)
        a.axhline(0, color=GREY, lw=0.8); a.axvline(0, color=GREY, lw=0.8)
        a.set_xlim(-4.2, 4.2); a.set_ylim(-4.2, 4.2); a.set_aspect("equal"); a.set_title(name); a.set_xticks([-4, -2, 0, 2, 4])
        a.set_xlabel("innovation at one fix"); a.set_ylabel("at the next fix")
    assert abs(rho[1]) < 0.02 and abs(rho[0] - float(BOOK["k_rho_t"])) < 0.03   # zero for the optimal filter, by theory
    ax[0].axhline(0, color=GREY, lw=0.8); ax[0].set_ylim(-3.2, 4.6); ax[0].legend(loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.6)
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("normalised innovation"); ax[0].set_title("one run")
    f.tight_layout()
    R.fig(f, "whiteness")


def noise_found():
    """What noise_found.py stored: per flight, the likelihood of the innovations and the velocity NEES against the density."""
    d = json.loads((Path(__file__).resolve().parent / "data" / "noise-found.json").read_text())
    f, ax = plt.subplots(2, 5, figsize=(11, 4.6), sharex=True, sharey="row")
    for i, (s, q) in enumerate(d.items()):
        a, ll = np.array(q["a"]), np.array(q["ll"])
        ax[0, i].plot(a, np.maximum(ll.max() - ll, 10), "-", color=C[0], lw=1.6)
        ax[0, i].plot(q["found"], 10, "o", color=C[1], ms=7, clip_on=False, zorder=5)
        ax[1, i].plot(a, q["nees"], "-", color=C[0], lw=1.6)
        ax[1, i].plot(q["found"], q["nees_found"], "o", color=C[1], ms=7, zorder=5)
        ax[1, i].axhline(3, color=REF, lw=1, ls=":")
        ax[0, i].axvline(q["found"], color=C[1], lw=0.8, ls="--"); ax[1, i].axvline(q["found"], color=C[1], lw=0.8, ls="--")
        ax[0, i].set_title(s.rsplit("_", 1)[0])
    ax[0, 0].set_yscale("log"); ax[0, 0].invert_yaxis(); ax[0, 0].set_ylabel("log-likelihood\nbelow its maximum")
    ax[1, 0].set_yscale("log"); ax[1, 0].set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"]); ax[1, 0].set_ylabel("mean velocity NEES")
    ax[1, 0].set_xscale("log"); ax[1, 0].set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    for x in ax.flat:
        x.minorticks_off()
    f.supxlabel("accelerometer noise density / the data sheet's", fontsize=10)
    f.tight_layout()
    R.fig(f, "noise-found")


for draw in (nees_as_distance, power, recursion, whiteness, noise_found):
    draw()
