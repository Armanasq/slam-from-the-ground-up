"""The drawings of chapter 23 that need no data. Usage: python chapters/23-wheels-legs-gnss/figures.py"""
import sys
from pathlib import Path

import gtsam
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import fusion, lie

R = Results(__file__)
GREY = "#666666"


def satellites_and_the_fix():
    """Three skies seen from the south, and the ellipse of the fix that eq-fix-cov gives for each."""
    def look(az, el):
        az, el = np.radians(az), np.radians(el)
        return np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], -1)      # east, north, up

    def cov(u):
        H = np.c_[-u, np.ones(len(u))]
        return np.linalg.inv(H.T @ H)

    # known answer: one satellite overhead and three at 30 degrees give var(up) = (1 + 1/3) / (1 - sin 30)^2
    assert np.isclose(cov(look([0, 0, 120, 240], [90, 30, 30, 30]))[2, 2], (4 / 3) / 0.25)
    skies = (("open sky", [20, 75, 130, 200, 250, 310, 0, 95], [20, 35, 15, 30, 22, 40, 70, 60]),
             ("street running north", [15, 345, 194, 166, 20, 340], [28, 30, 35, 32, 65, 72]),
             ("wall to the west", [20, 55, 80, 110, 140, 165], [25, 50, 15, 65, 35, 20]))
    f, ax = plt.subplots(1, 3, figsize=(9.0, 3.4), sharey=True)
    for a, (title, az, el) in zip(ax, skies):
        u = look(np.array(az), np.array(el))
        S = cov(u)[np.ix_([0, 2], [0, 2])]
        t = np.linspace(0, 2 * np.pi, 200)
        e = np.linalg.cholesky(S) @ np.stack([np.cos(t), np.sin(t)])
        a.plot(6.5 * np.cos(t[:100]), 6.5 * np.sin(t[:100]), color="#cccccc", lw=1)
        for x in 6.5 * u[:, [0, 2]]:
            a.plot([0, x[0]], [0, x[1]], color="#cccccc", lw=0.8, zorder=1); a.plot(*x, "o", color=C[1], ms=7)
        a.fill(*e, color=C[0], alpha=0.35, zorder=3); a.plot(*e, color=C[0], lw=1.8, zorder=3)
        a.axhline(0, color=GREY, lw=0.8)
        a.set_aspect("equal"); a.set_xlim(-7.4, 7.4); a.set_ylim(-4.6, 7.4); a.set_title(title); a.set_xlabel("east (m)")
    ax[0].set_ylabel("up (m)")
    f.tight_layout()
    R.fig(f, "satellites-and-the-fix")


def directions_left_free():
    """Copies of one trajectory that satisfy every factor, with no fix, one fix and two fixes."""
    s = np.linspace(0, 1, 40)
    p = np.array([8 * s, 3.2 * np.sin(2.2 * np.pi * s), 0 * s]).T
    head = np.arctan2(np.gradient(p[:, 1]), np.gradient(p[:, 0]))
    T = [gtsam.Pose3(gtsam.Rot3.Rz(h), x) for h, x in zip(head, p)]
    odo = [a.between(b) for a, b in zip(T, T[1:])]
    n0, n1 = 0, 27
    view = lie.exp_so3([-0.95, 0, 0]) @ lie.exp_so3([0, 0, -0.45])                       # an oblique look at the ground plane
    flat = lambda q: (q @ view.T)[:, :2]
    axis = (p[n1] - p[n0]) / np.linalg.norm(p[n1] - p[n0])
    rng = np.random.default_rng(4)
    f, ax = plt.subplots(1, 3, figsize=(9.0, 3.3), sharex=True, sharey=True)
    for a, (title, free, held) in zip(ax, (("no fix, 6 free", 6, []), ("one fix, 3 free", 3, [n0]), ("two fixes, 1 free", 1, [n0, n1]))):
        g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
        for k, m in enumerate(odo):
            g.add(gtsam.BetweenFactorPose3(k, k + 1, m, gtsam.noiseModel.Isotropic.Sigma(6, 0.01)))
        for k, t in enumerate(T):
            v.insert(k, t)
        for k in held:
            g.add(fusion.gnss_factor(k, p[k], 1.0))
        assert fusion.nullity(g, v)[0] == free                                          # the counts of the text
        for i in range(7):
            if len(held) == 2:
                Q, d = lie.exp_so3(axis * (i + 1) * np.pi / 4), 0
            else:
                Q, d = lie.exp_so3(rng.normal(0, 0.28, 3)), rng.normal(0, [1.2, 1.2, 1.2]) * (len(held) == 0)
            q = (p - p[n0]) @ Q.T + p[n0] + d
            moved = gtsam.Values()
            for k, t in enumerate(T):
                moved.insert(k, gtsam.Pose3(gtsam.Rot3(Q @ t.rotation().matrix()), q[k]))
            assert g.error(moved) < 1e-9                                                 # as good as the true one
            a.plot(*flat(q).T, color=C[0], lw=1.1, alpha=0.75)
        a.plot(*flat(p).T, color=REF, lw=2.4)
        for k in held:
            a.plot(*flat(p[k:k + 1]).T, "o", color=C[1], ms=8, zorder=5)
        a.set_title(title); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
    f.tight_layout()
    R.fig(f, "directions-left-free")


def forward_backward():
    """Sigma of one axis with a fix every 100 frames and one gap, for the filter, the filter run backwards and the smoother."""
    q, r, N, K = 0.02**2, 1.0, 100, 2400
    fixes = [k for k in range(0, K + 1, N) if not 900 < k < 1700]

    def run(at):
        """Variance after and before the fix at every frame, starting long ago."""
        P, before, after = fusion.rw_fix(q, r, N)["Pm"], [], []
        for k in range(K + 1):
            P = P + q if k else P
            before.append(P)
            if k in at:
                P = P * r / (P + r)
            after.append(P)
        return np.array(before), np.array(after)

    fb, fa = run(set(fixes))
    bb = run({K - k for k in fixes})[0][::-1]
    sm = 1 / (1 / fa + 1 / bb)
    w = fusion.rw_fix(q, r, N)
    assert np.isclose(fb[800], w["Pm"], rtol=1e-3) and np.isclose(fa[800], w["Pp"], rtol=1e-3)
    ten = fusion.rw_fix(q, r, 10)
    assert np.allclose([ten["Pm"], ten["Pp"]], [0.0653, 0.0613], atol=5e-5)              # printed in the text
    x = np.arange(K + 1)
    f, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.axvspan(900, 1700, color="#eeeeee", lw=0)
    ax.plot(np.repeat(x, 2), np.sqrt(np.c_[fb, fa].ravel()), color=C[1], lw=1.6)
    ax.plot(x, np.sqrt(bb), color=C[2], ls="--", lw=1.4); ax.plot(x, np.sqrt(sm), color=C[0], lw=2.2)
    ax.plot(fixes, np.full(len(fixes), 0.03), "|", color=REF, ms=9, mew=1.5)
    ax.annotate("filter, earlier fixes", (1715, 0.70), color=REF, ha="left", va="bottom")
    ax.annotate("backwards, later fixes", (885, 0.70), color=REF, ha="right", va="bottom")
    ax.annotate("both together: the smoother", (1300, 0.33), color=REF, ha="center"); ax.annotate("fixes", (1300, 0.02), color=REF, ha="center")
    ax.set_xlim(300, 2300); ax.set_ylim(0, 0.85); ax.set_xlabel("frame"); ax.set_ylabel("sigma of the position (m)")
    R.fig(f, "forward-backward")


def error_follows_the_chord():
    """A heading error at the last fix turns the whole path that follows: the error is the chord times the angle."""
    psi = np.radians(6.0)
    step = np.full(320, 1.0)
    turn = np.zeros(320); turn[100:140] = np.pi / 80; turn[180:220] = np.pi / 80
    th = np.cumsum(turn)
    p = np.r_[[[0, 0]], np.cumsum(np.c_[np.cos(th), np.sin(th)] * step[:, None], 0)]
    rot = lie.exp_so3([0, 0, psi])[:2, :2]
    q = p @ rot.T
    err = np.linalg.norm(q - p, axis=1)
    assert np.allclose(err, 2 * np.sin(psi / 2) * np.linalg.norm(p, axis=1))              # a chord of a circle about the last fix
    f, ax = plt.subplots(1, 2, figsize=(8.8, 3.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax[0].plot(*p.T, color=REF, lw=2.4); ax[0].plot(*q.T, color=C[0], ls="--", lw=2)
    for k in (60, 110, 160, 210, 260, 310):
        ax[0].plot(*np.array([p[k], q[k]]).T, color=C[1], lw=2.2)
    ax[0].plot(0, 0, "o", color=REF, ms=7)
    ax[0].annotate("last fix", (0, 0), textcoords="offset points", xytext=(4, -15), color=REF)
    ax[0].annotate("road", (60, -12), color=REF); ax[0].annotate("dead reckoning", (8, 103), color=REF)
    ax[0].set_aspect("equal"); ax[0].set_ylim(-17, 113); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)")
    d = np.arange(len(p))
    ax[1].plot(d, 2 * np.sin(psi / 2) * d, color=GREY, ls=":", lw=1.8); ax[1].plot(d, err, color=C[1], lw=2.2)
    ax[1].annotate("straight road", (205, 25), color=REF, ha="right"); ax[1].annotate("this road", (250, 5.6), color=REF, ha="center")
    ax[1].set_xlabel("distance driven since the last fix (m)"); ax[1].set_ylabel("position error (m)"); ax[1].set_ylim(0, None); ax[1].set_xlim(0, 330)
    f.tight_layout()
    R.fig(f, "error-follows-the-chord")


for draw in (satellites_and_the_fix, directions_left_free, forward_backward, error_follows_the_chord):
    draw()
