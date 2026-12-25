"""The drawings of chapter 04 that need no data. Usage: python chapters/04-probability/figures.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import filters as fl

R = Results(__file__)


def ellipse(P, level):
    """Points of the curve e' P^-1 e = level."""
    a = np.linspace(0, 2 * np.pi, 200)
    return np.sqrt(level) * np.linalg.cholesky(P) @ np.array([np.cos(a), np.sin(a)])


def two_updates():
    """The hand example: position is measured at step 0 and at step 1, and only at step 1 does the velocity move."""
    ch = fl.linear_chain(100, seed=0)
    x, P = ch["x0"], ch["P0"]
    lev = -2 * np.log(1 - 0.6827)                               # the ellipse holds 68 % of the probability
    f, ax = plt.subplots(1, 2, figsize=(9, 4.1))
    for k, a in enumerate(ax):
        z, s = ch["zs"][k][0], np.sqrt(ch["R"][0, 0])
        x1, P1 = fl.kf_update(x, P, ch["zs"][k], ch["H"], ch["R"])
        a.axvspan(z - s, z + s, color="#e4e4e4", lw=0); a.axvline(z, color="#666666", ls=":")
        for m, Q, c, ls, name in ((x, P, C[1], "--", "prediction" if k else "prior"), (x1, P1, C[0], "-", "after the update")):
            e = ellipse(Q, lev)
            a.plot(m[0] + e[0], m[1] + e[1], color=c, ls=ls, lw=2); a.plot(*m, "o", color=c, ms=6)
        g = np.array([-2.0, 2.0])                               # where the mean goes for any measured position
        slope = P[1, 0] / P[0, 0]
        a.plot(x[0] + g, x[1] + slope * g, color=REF, lw=1.2)
        assert np.isclose(x[1] + slope * (x1[0] - x[0]), x1[1])
        a.set_xlabel("position (m)"); a.set_title(f"step {k}")
        if k == 0:
            a.annotate("prior", (-1.05, 1.36), color=REF); a.annotate("after the\nupdate", (0.57, 0.62), color=REF); a.annotate("measured", (z + 0.25, 1.87), color=REF)
            a.set_xlim(-1.7, 1.7); a.set_ylim(0, 2.0)
            x, P = fl.kf_predict(x1, P1, ch["F"], ch["Q"])
        else:
            assert np.allclose(x1, [0.3185, 0.9829], atol=1e-4)                              # by hand in the text
            assert np.allclose(P1, [[0.02028, 0.01356], [0.01356, 0.2907]], atol=5e-5)
            a.annotate("prediction", (0.65, 1.5), color=REF); a.annotate("after the\nupdate", x1 + ellipse(P1, lev)[:, 170], xytext=(0.62, 0.3), color=REF, arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8)); a.annotate("measured", (z + 0.21, 1.87), color=REF)
            a.set_xlim(-0.2, 0.9); a.set_ylim(0, 2.0)
    ax[0].set_ylabel("velocity (m/s)")
    f.tight_layout()
    R.fig(f, "two-updates")


def tangent_at_the_prior():
    """One measurement z = 9 of y = x^2 with the prior N(5, 1.5^2): the EKF's straight line and what each filter then claims."""
    mu, s2, r, z = 5.0, 2.25, 1.0, 9.0
    K = 2 * mu * s2 / (4 * mu**2 * s2 + r)
    m_e, P_e = mu + K * (z - mu**2), (1 - K * 2 * mu) * s2
    m_u, P_u = fl.ukf_update(np.array([mu]), np.array([[s2]]), np.array([z]), lambda x: x**2, np.array([[r]]), 2.0)[:2]
    m_u, P_u = float(np.ravel(m_u)[0]), float(np.ravel(P_u)[0])
    S = 4 * mu**2 * s2 + 2 * s2**2 + r                          # the exact variance of y in the text, 235.125, plus r
    assert np.isclose(S - r, 235.125) and np.isclose(m_u, mu + 2 * mu * s2 / S * (z - 27.25)) and np.isclose(P_u, s2 - (2 * mu * s2)**2 / S)
    f, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    x = np.linspace(1.0, 8.0, 1200)
    ax[0].plot(x, x**2, color=REF, lw=2); ax[0].plot(x, mu**2 + 2 * mu * (x - mu), color=C[1], ls="--")
    ax[0].axhline(z, color="#666666", ls=":")
    ax[0].plot(mu, mu**2, "o", color=REF, ms=6); ax[0].plot(3, 9, "o", color=REF, ms=6); ax[0].plot(3.4, 9, "s", color=C[1], ms=6)
    ax[0].annotate("$y = x^2$", (6.0, 40), color=REF, ha="right"); ax[0].annotate("tangent at the\nprior mean", (5.0, 15.0), color=REF)
    ax[0].annotate("measured", (7.9, z), textcoords="offset points", xytext=(0, -14), ha="right", color=REF)
    ax[0].set_xlim(1, 8); ax[0].set_ylim(-10, 50); ax[0].set_xlabel("x"); ax[0].set_ylabel("y")
    d = x[1] - x[0]
    post = norm.pdf(x, mu, np.sqrt(s2)) * norm.pdf(z, x**2, np.sqrt(r))
    post /= post.sum() * d
    for y, c, ls in ((post, REF, "-"), (norm.pdf(x, m_e, np.sqrt(P_e)), C[1], "--"), (norm.pdf(x, m_u, np.sqrt(P_u)), C[0], "-.")):
        ax[1].plot(x, y, color=c, ls=ls, lw=2)
    ax[1].annotate("EKF", (m_e, norm.pdf(0) / np.sqrt(P_e)), textcoords="offset points", xytext=(12, -12), color=REF)
    ax[1].annotate("exact", (2.95, 2.5), ha="right", xytext=(2.82, 2.2), color=REF); ax[1].annotate("UKF", (3.8, 0.42), color=REF)
    ax[1].set_xlim(2, 4.75); ax[1].set_ylim(0, 4.4); ax[1].set_xlabel("x"); ax[1].set_ylabel("posterior density")
    f.tight_layout()
    R.fig(f, "tangent-at-the-prior")


def chain_errors():
    """The errors of the correct filter over 20,000 runs of the chain: those of step 4 with their covariance, and every NEES."""
    ch = fl.linear_chain(100, seed=0)
    rng = np.random.default_rng(1)
    P, n = ch["P0"], 20000
    e = rng.multivariate_normal([0, 0], P, n)
    out = []
    for k in range(5):                                          # the error of the correct filter, and its covariance
        if k:
            e = e @ ch["F"].T + rng.multivariate_normal([0, 0], ch["Q"], n)
            P = ch["F"] @ P @ ch["F"].T + ch["Q"]
        K = P @ ch["H"].T / (ch["H"] @ P @ ch["H"].T + ch["R"])
        e = e @ (np.eye(2) - K @ ch["H"]).T - rng.normal(0, np.sqrt(ch["R"][0, 0]), (n, 1)) @ K.T
        P = (np.eye(2) - K @ ch["H"]) @ P
        out.append(np.einsum("ni,ij,nj->n", e, np.linalg.inv(P), e))
    return e, P, np.array(out)


def honest_or_not(e, P, N):
    """400 errors at one step, against the covariance the filter claims and two dishonest ones."""
    f, ax = plt.subplots(figsize=(6.4, 4.2))
    lev = -2 * np.log(0.05)                                     # 95 % of chi-square with 2 degrees of freedom, closed form
    assert np.isclose(lev, chi2.ppf(0.95, 2)) and abs(np.mean(N[-1] < lev) - 0.95) < 0.006
    ax.plot(*e[:400].T, ".", color="#9a9a9a", ms=3.5)
    for q, c, ls, name in ((1, C[0], "-", "honest"), (0.25, C[1], "--", "σ half as large"), (4, C[2], "-.", "σ twice as large")):
        ax.plot(*ellipse(q * P, lev), color=c, ls=ls, lw=2, label=f"{name}: mean NEES {N[-1].mean() / q:.1f}")
    ax.set_xlabel("position error (m)"); ax.set_ylabel("velocity error (m/s)"); ax.legend(loc="upper left"); ax.set_ylim(-2.8, 3.9)
    R.fig(f, "honest-or-not")


def five_from_one_run(e, P, N):
    """The sum of five NEES values, taken from five separate runs and from the first five steps of one."""
    f, ax = plt.subplots(figsize=(6.4, 3.5))
    one = N.sum(0)
    five = sum(np.roll(N[k], 1000 * k) for k in range(5))       # step k taken from another run each time
    lo, hi = chi2.ppf([0.025, 0.975], 10)
    assert np.allclose([lo, hi], [3.247, 20.48], atol=5e-3)     # the printed table in the text
    b = np.linspace(0, 40, 61)
    ax.axvspan(lo, hi, color="#e9e9e9", lw=0)
    ax.hist(five, b, density=True, histtype="step", color=C[0], lw=1.8); ax.hist(one, b, density=True, histtype="step", color=C[1], ls="--", lw=1.8)
    out = [np.mean((s < lo) | (s > hi)) for s in (five, one)]
    assert abs(out[0] - 0.05) < 0.006 and abs(out[1] - 0.25) < 0.02          # one in twenty, and about one in four
    ax.set_xlim(0, 40); ax.set_xlabel("sum of five NEES values"); ax.set_ylabel("how often (density)")
    ax.annotate("from five runs", (11.8, 0.09), color=REF); ax.annotate("from one run", (22.5, 0.018), color=REF)
    R.fig(f, "five-from-one-run")


two_updates()
tangent_at_the_prior()
err = chain_errors()
honest_or_not(*err)
five_from_one_run(*err)
