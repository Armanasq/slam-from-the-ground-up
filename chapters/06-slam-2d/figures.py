"""The drawings of chapter 06 that go with its geometry. Usage: python chapters/06-slam-2d/figures.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import assoc

R = Results(__file__)
GREY = "#666666"


def ellipse(P, level):
    a = np.linspace(0, 2 * np.pi, 200)
    return np.sqrt(level) * np.linalg.cholesky(P) @ np.array([np.cos(a), np.sin(a)])


def robot(ax, x, c, size=0.45, **kw):
    t, p = x[2], np.array([[1, 0], [-0.7, 0.55], [-0.7, -0.55], [1, 0]]) * size
    q = p @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + x[:2]
    ax.fill(*q.T, color=c, zorder=5, lw=0, **kw)


def inherited_error():
    """The landmark of the hand example: placed from 40 possible robots, and the two gates for the second measurement."""
    Px, Rz = np.diag([0.01, 0.01, 0.0025]), np.diag([0.1**2, np.radians(1.0)**2])
    mu, P = assoc.ekf_augment(np.zeros(3), Px, np.array([4.0, 0]), Rz)
    assert np.allclose(np.diag(P)[3:], [0.02, 0.05487], atol=1e-5)                               # by hand in the text
    f, ax = plt.subplots(1, 2, figsize=(9, 3.3), gridspec_kw=dict(width_ratios=[1.9, 1]))
    rng = np.random.default_rng(2)
    for x in rng.multivariate_normal(np.zeros(3), Px, 40):
        l = assoc.inverse_observe(x, np.array([4.0, 0]))[0]
        c = C[1] if x[2] > 0 else C[0]
        ax[0].plot([x[0], l[0]], [x[1], l[1]], color=c, lw=0.6, alpha=0.6)
        ax[0].plot(*x[:2], "." if x[2] > 0 else "x", color=c, ms=5); ax[0].plot(*l, "." if x[2] > 0 else "x", color=c, ms=6)
    ax[0].plot(4 + ellipse(P[3:, 3:], 5.991)[0], ellipse(P[3:, 3:], 5.991)[1], color=REF, lw=1.8)
    ax[0].plot(ellipse(Px[:2, :2], 5.991)[0], ellipse(Px[:2, :2], 5.991)[1], color=REF, lw=1.8)
    ax[0].annotate("robot", (0, -0.55), ha="center", color=REF); ax[0].annotate("landmark", (4, -0.86), ha="center", color=REF)
    ax[0].set_aspect("equal"); ax[0].set_xlim(-0.5, 4.7); ax[0].set_ylim(-1.0, 1.0); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)")
    z = np.array([4.1, 0.08])
    for Q, c, ls, d2 in ((P, C[0], "-", 11.0), (assoc.decorrelate(P), C[1], "--", 1.18)):
        _, _, nu, S = assoc.ekf_update(mu, Q, z, 0, Rz)
        assert np.isclose(assoc.gate(nu, S)[0], d2, atol=0.006)                                  # by hand in the text
        e = ellipse(S, 9.21)
        ax[1].plot(e[0], np.degrees(e[1]), color=c, ls=ls, lw=2)
    ax[1].plot(nu[0], np.degrees(nu[1]), "*", color=REF, ms=13)
    ax[1].annotate("second\nmeasurement", (nu[0], np.degrees(nu[1])), textcoords="offset points", xytext=(-6, 9), ha="center", color=REF)
    ax[1].annotate("with correlations", (0, -0.4), ha="center", color=REF); ax[1].annotate("correlations\ndeleted", (0, -10.8), ha="center", color=REF)
    ax[1].set_xlabel("range against the prediction (m)"); ax[1].set_ylabel("bearing against the prediction (°)")
    ax[1].set_xlim(-0.75, 0.75); ax[1].set_xticks([-0.5, 0, 0.5]); ax[1].set_ylim(-17, 17)
    f.tight_layout()
    R.fig(f, "inherited-error")


def one_measurement():
    """What one measurement of an old landmark does at the loop closure, with the full covariance and with the diagonal blocks."""
    L, _ = assoc.make_world()
    sim = assoc.simulate(L, sig_u=(0.02, 0.01, 1.6), seed=3)
    first = {}
    for k, (ids, _) in enumerate(sim["obs"]):
        for i in ids:
            first.setdefault(int(i), k)
    kc = next(k for k, (ids, _) in enumerate(sim["obs"]) if k > 100 and any(first[int(i)] < 20 for i in ids))
    ids, Z = sim["obs"][kc]
    m = next(i for i, q in enumerate(ids) if first[int(q)] < 20)
    run = assoc.run_ekf(sim, stop=kc)
    mu, P, j = run["mu"], run["P"], run["slot"][int(ids[m])]
    f, ax = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True)
    for a, Q, tit in ((ax[0], P, "full covariance"), (ax[1], assoc.decorrelate(P), "cross-correlations deleted")):
        new = assoc.ekf_update(mu, Q, Z[m], j, sim["R"])[0]
        T, x = L[run["ids"]], sim["x"][kc]
        A, B = (T + 3 * (v[3:].reshape(-1, 2) - T) for v in (mu, new))                          # errors three times as large
        a.plot([x[0], T[j, 0]], [x[1], T[j, 1]], color=C[2], ls=":", lw=2.2, label="the measurement")
        robot(a, x, "#b5b5b5", 0.9)
        for q, c, w, lab in ((A, C[0], 1.6, "error before"), (B, C[1], 3.2, "error after")):
            for i in range(len(T)):
                a.plot(*np.array([T[i], q[i]]).T, color=c, lw=w, zorder=3 if c == C[0] else 2.5, label=lab if i == 0 else None)
            a.plot(*q.T, "o" if c == C[0] else "s", color=c, ms=4 if c == C[0] else 5.5, zorder=3 if c == C[0] else 2.5)
        a.plot(*T.T, "x", color=REF, ms=5, mew=1.3, zorder=4, label="true landmark")
        moved = np.hypot(*(new[3:] - mu[3:]).reshape(-1, 2).T) > 1e-3
        assert moved.sum() > 20 if a is ax[0] else (np.flatnonzero(moved) == [j]).all()         # block-diagonal gain: nothing else can move
        a.set_aspect("equal"); a.set_title(tit); a.set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    f.tight_layout()
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=4)
    R.fig(f, "one-measurement")


def same_measurements():
    """A robot and four landmarks, moved and turned together: every range and bearing stays the same."""
    x, L = np.array([0.0, 0, np.radians(20)]), np.array([[3.2, 2.4], [4.4, 0.2], [2.6, -1.2], [0.6, 2.6]])
    g = np.array([1.3, -0.5, np.radians(35)])                   # the motion of the whole world
    x2 = assoc.compose(g, x)
    L2 = np.array([assoc.compose(g, np.r_[l, 0])[:2] for l in L])
    z, z2 = (np.array([assoc.observe(a, l)[0] for l in b]) for a, b in ((x, L), (x2, L2)))
    assert np.allclose(z, z2, atol=1e-12)
    f, ax = plt.subplots(figsize=(6.6, 4.6))
    for a, b, c, ls, mk in ((x, L, C[0], "-", "o"), (x2, L2, C[1], "--", "s")):
        for l in b:
            ax.plot([a[0], l[0]], [a[1], l[1]], color=c, ls=ls, lw=1)
        ax.plot(*b.T, mk, color=c, ms=7)
        robot(ax, a, c, 0.3)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    R.fig(f, "same-measurements")


def together_or_alone():
    """Two pairs of twins seen from a robot that is not where it thinks: nearest neighbour and JCBB on the same scan."""
    L = np.array([[4.0, 2.2], [5.0, 2.2], [4.6, -2.4], [4.6, -1.4]])                            # twins 1 m apart
    true = np.array([0.62, 0.1, 0.0])                           # the robot believes that it is at the origin
    Rz = np.diag([0.1**2, np.radians(1.0)**2])
    mu = np.r_[0, 0, 0, L.ravel()]
    P = np.diag(np.r_[0.4**2, 0.4**2, np.radians(0.5)**2, np.full(8, 0.02**2)])
    rng = np.random.default_rng(0)
    seen = [1, 2, 3]
    Z = np.array([assoc.observe(true, L[j])[0] for j in seen]) + rng.normal(size=(3, 2)) * [0.03, np.radians(0.3)]
    nn, jc = assoc.nearest_neighbour(mu, P, Z, Rz), assoc.jcbb(mu, P, Z, Rz)[0]
    assert list(nn) == [0, 2, 3] and list(jc) == seen           # one twin swapped alone, none when judged together
    f, ax = plt.subplots(1, 2, figsize=(9, 4.0), sharex=True, sharey=True)
    W = np.array([assoc.inverse_observe(np.zeros(3), z)[0] for z in Z])
    for a, h, tit in ((ax[0], nn, "nearest neighbour"), (ax[1], jc, "joint compatibility")):
        a.plot(*L.T, "o", color=REF, ms=9, mfc="none", mew=1.8, label="landmarks in the map")
        a.plot(*W.T, "x", color=C[0], ms=8, mew=2, label="this scan, drawn from the believed pose")
        for k, j in enumerate(h):
            a.annotate("", L[j], W[k], arrowprops=dict(arrowstyle="-|>", color=C[2] if j == seen[k] else C[1], lw=2, ls="-" if j == seen[k] else "--", shrinkA=3, shrinkB=6))
        robot(a, np.zeros(3), C[0], 0.35); robot(a, true, "#b5b5b5", 0.35)
        a.set_aspect("equal"); a.set_title(tit); a.set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    f.tight_layout()
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=2)
    R.fig(f, "together-or-alone")


def wrong_noise():
    """What wrong_noise.py measured: NEES and NIS of a filter told other sigmas, and the sigmas found from the innovations."""
    d = json.loads((Path(__file__).resolve().parent / "data" / "wrong-noise.json").read_text())
    s, m = d["s"], d["s"].index(1.0)
    f, ax = plt.subplots(1, 3, figsize=(11, 3.5))
    for a, key, right, name in ((ax[0], "nees", 3, "mean NEES of the pose"), (ax[1], "nis", 1, "mean NIS per degree of freedom")):
        plan, got = (np.reshape(d[k], (len(s), len(s))) for k in (f"{key}_plan", key))
        for c, ls, mk, p, g, lab in ((C[0], "-", "o", plan[:, m], got[:, m], "odometry"), (C[1], "--", "s", plan[m], got[m], "measurements")):
            a.plot(s, p, ls, color=c, lw=1.6)
            a.plot(s, g, mk, color=c, ms=6, label=f"sigma of the {lab} changed")
        a.axhline(right, color=REF, lw=1, ls=":")
        a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xticks(s, ["1/4", "1/2", "1", "2", "4"])
        a.set_yticks([0.1, 0.3, 1, 3, 10, 30], ["0.1", "0.3", "1", "3", "10", "30"]); a.minorticks_off(); a.set_ylim(0.05, 60)
        a.set_xlabel("sigma told / true sigma"); a.set_ylabel(name)
    q, r = np.array(d["fit"]).T
    ax[2].plot(q, r, "o", color=C[2], ms=5, alpha=0.7, label="found from one drive")
    ax[2].plot(1, 1, "+", color=REF, ms=14, mew=2, label="true")
    ax[2].set_xlabel("odometry: sigma found / true sigma"); ax[2].set_ylabel("measurements: sigma found / true"); ax[2].set_xlim(0.5, 1.5)
    ax[2].set_ylim(0.5, 1.5); ax[2].set_aspect("equal")
    f.tight_layout()
    h = [x for a in (ax[0], ax[2]) for x in zip(*a.get_legend_handles_labels())]
    f.legend(*zip(*h), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=4)
    R.fig(f, "wrong-noise")


for draw in (inherited_error, one_measurement, same_measurements, together_or_alone, wrong_noise):
    draw()
