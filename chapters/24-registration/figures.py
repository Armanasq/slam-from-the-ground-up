"""The drawings of chapter 24 that need no data. Usage: python chapters/24-registration/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import registration as rg

R = Results(__file__)
GREY = "#666666"


def what_one_pair_asks():
    """Level lines of the cost of one pair, and how much GICP still counts a pair whose normals disagree."""
    f, ax = plt.subplots(1, 3, figsize=(9, 3.5), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    g = np.linspace(-0.5, 0.5, 201)
    X, Y = np.meshgrid(g, g)
    p = np.array([0.33, 0.25])
    for a, d, foot, name in ((ax[0], np.hypot(X, Y), [0.0, 0.0], "point-to-point"),
                             (ax[1], np.abs(Y), [p[0], 0.0], "point-to-plane")):
        a.axhline(0, color=REF, lw=3, alpha=0.25)
        a.contour(X, Y, d, levels=[0.1, 0.2, 0.3, 0.4], colors=C[0], linewidths=1.2)
        end = p + (np.array(foot) - p) * 0.93
        a.annotate("", end, p, arrowprops=dict(arrowstyle="-|>", color=C[1], lw=2, shrinkA=0, shrinkB=0))
        a.plot(*p, "o", color=C[1], ms=7)
        a.plot(0, 0, "s", color=REF, ms=7)
        a.text(-0.03, -0.075, "q", ha="center", color=REF)
        a.text(p[0] + 0.04, 0.245, "p", color=C[1], va="center")
        a.set(title=name, xlabel="along the wall (m)", xlim=(-0.5, 0.5), ylim=(-0.5, 0.5), aspect="equal")
        a.grid(False)
    ax[0].set_ylabel("across the wall (m)")

    eps = 1e-3                                                   # the value of the lab
    ang = np.radians(np.linspace(0, 90, 181))
    Q = np.array([[c, -s] for c, s in zip(np.cos(ang), np.sin(ang))])
    Rm = np.stack([Q, np.c_[np.sin(ang), np.cos(ang)]], 1)       # turns the source covariance by the angle
    Cq = np.diag([1.0, eps])                                     # the wall runs along x, its normal is y
    M = np.linalg.inv(Cq + Rm @ Cq @ Rm.transpose(0, 2, 1))
    w = M[:, 1, 1] / M[0, 1, 1]
    # known answer by hand: 1 / (2 eps) along the normal when the walls agree, 1 / (1 + eps) when they are square
    assert np.isclose(M[0, 1, 1], 1 / (2 * eps)) and np.isclose(w[-1], 2 * eps / (1 + eps))
    ax[2].semilogy(np.degrees(ang), w, color=C[0], lw=2)
    ax[2].axhline(1, color=C[1], ls="--", lw=1.8)
    ax[2].text(88, 1.18, "the other two costs", ha="right", color=C[1], fontsize=9)
    ax[2].text(40, 0.0125, "GICP", color=C[0], fontsize=9)
    ax[2].set(title="weight across the wall", xlabel="angle between normals (deg)", ylabel="weight / weight at 0°",
              xticks=[0, 30, 60, 90], xlim=(0, 90), ylim=(1e-3, 2.2))
    f.tight_layout()
    R.fig(f, "what-one-pair-asks")


def what_ndt_sees():
    """Two walls as NDT stores them, and its score against the point-to-plane cost as a wall is moved across."""
    rng = np.random.default_rng(3)
    n = 500
    a = np.c_[rng.uniform(0, 10, n), 1 + rng.normal(0, 0.02, n), rng.uniform(0, 2, n)]
    b = np.c_[9 + rng.normal(0, 0.02, n // 2), rng.uniform(2, 8, n // 2), rng.uniform(0, 2, n // 2)]
    T = np.vstack([a, b])
    m = rg.NDTMap(T, cell=2.0)

    def score(P):                                                # ndt_score, one value per point
        d, j = m.tree.query(P, 3, distance_upper_bound=m.cell)
        out = np.zeros(len(P))
        for k in range(3):
            i = np.nonzero(np.isfinite(d[:, k]))[0]
            q = P[i] - m.mu[j[i, k]]
            out[i] -= np.exp(-np.einsum("ni,nij,nj->n", q, m.info[j[i, k]], q) / 2)
        return out

    probe = rng.uniform([0, 0, 0], [10, 8, 2], (50, 3))
    assert np.isclose(score(probe).sum(), rg.ndt_score(probe, m))
    f, ax = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1.15, 1]})
    gx, gy = np.meshgrid(np.linspace(6.5, 10.5, 401), np.linspace(0, 4, 401))
    S = score(np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)]).reshape(gx.shape)
    im = ax[0].pcolormesh(gx, gy, -S, cmap="Blues", vmin=0, vmax=1, shading="auto", rasterized=True)
    ax[0].plot(T[:, 0], T[:, 1], ".", color=REF, ms=2)
    ax[0].plot(m.mu[:, 0], m.mu[:, 1], "o", color=C[1], ms=7)
    ax[0].set(xlim=(6.5, 10.5), ylim=(0, 4), aspect="equal", xlabel="x (m)", ylabel="y (m)", xticks=[8, 10],
              yticks=[0, 2, 4], title="score of one point, seen from above")
    ax[0].grid(color=GREY, lw=0.6, alpha=0.6)
    f.colorbar(im, ax=ax[0], label="score with its sign changed", shrink=0.85)

    # move the long wall across: every source point is a target point shifted by d
    ds = np.linspace(-2.5, 2.5, 501)
    src = a[(a[:, 0] > 2) & (a[:, 0] < 6)]
    ndt = np.array([score(src + [0, d, 0]).mean() for d in ds])
    pl = np.minimum(np.abs(ds), 2.0) ** 2                        # exact normal, pairs beyond d_max = 2 m add a constant
    # known answer: across the wall the floored sigma is a tenth of a uniform 2 m cell's, 0.1 * 2 / sqrt(12)
    s_in = 1 / np.sqrt(np.linalg.eigvalsh(m.info))               # largest sigma first in information order
    long = m.mu[:, 1] < 1.5
    assert np.allclose(s_in[long].min(1), 0.1 * 2 / np.sqrt(12), rtol=0.12)
    ax[1].plot(ds, pl / pl.max(), color=C[0], label="point-to-plane")
    ax[1].plot(ds, 1 - ndt / ndt.min(), color=C[1], ls="--", label="NDT")
    ax[1].set(xlabel="wall moved across itself by (m)", ylabel="cost (0 at best, 1 at most)", ylim=(-0.04, 1.3),
              title="cost of the whole wall")
    ax[1].legend(loc="upper center", ncols=2)
    f.tight_layout()
    R.fig(f, "what-ndt-sees")


def the_open_trough():
    """Point-to-plane cost of a corridor against a shift of the scan, without and with two niches."""
    h = 0.02
    def wall(p0, p1, n):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        k = round(np.linalg.norm(p1 - p0) / h)
        s = (np.arange(k) + 0.5) / k
        return p0 + s[:, None] * (p1 - p0), np.tile(n, (k, 1)).astype(float)

    L, W, depth = 10.0, 2.0, 0.8
    plain = [wall([-L, s * W], [L, s * W], [0, 1]) for s in (1, -1)]
    niche = []
    for s in (1, -1):
        niche += [wall([-L, s * W], [-1.5, s * W], [0, 1]), wall([1.5, s * W], [L, s * W], [0, 1]),
                  wall([-1.5, s * (W + depth)], [1.5, s * (W + depth)], [0, 1]),
                  wall([-1.5, s * W], [-1.5, s * (W + depth)], [1, 0]),
                  wall([1.5, s * W], [1.5, s * (W + depth)], [1, 0])]

    def info(parts):                                             # eq-schur in the plane, divided by the number of points
        P, N = (np.vstack([q[k] for q in parts]) for k in (0, 1))
        J = np.c_[N, P[:, 0] * N[:, 1] - P[:, 1] * N[:, 0]]
        H = J.T @ J / len(P)
        return H[:2, :2] - np.outer(H[:2, 2], H[2, :2]) / H[2, 2]

    S0, S1 = info(plain), info(niche)
    # known answers: nothing along the corridor; with the niches, the share of wall that faces along it
    assert abs(S0[0, 0]) < 1e-12 and np.isclose(S1[0, 0], 4 * depth / (4 * L + 4 * depth), rtol=1e-6)
    f, ax = plt.subplots(1, 3, figsize=(9, 3.5))
    for pts, n in niche:
        ax[0].plot(*pts[[0, -1]].T, color=C[1] if n[0, 0] else C[0], lw=4 if n[0, 0] else 2, solid_capstyle="butt")
    ax[0].plot(0, 0, "o", color=REF, ms=6)
    ax[0].text(0.35, 0.3, "sensor", color=REF, fontsize=9)
    ax[0].set(xlim=(-5, 5), ylim=(-5, 5), aspect="equal", xlabel="along (m)", ylabel="across (m)",
              title="corridor with two niches")
    g = np.linspace(-1, 1, 201)
    X, Y = np.meshgrid(g, g)
    for a, S, name in ((ax[1], S0, "without the niches"), (ax[2], S1, "with the niches")):
        rms = np.sqrt(np.maximum(S[0, 0] * X**2 + 2 * S[0, 1] * X * Y + S[1, 1] * Y**2, 0))
        cs = a.contour(X, Y, 100 * rms, levels=[10, 20, 40, 80], colors=C[0], linewidths=1.2)
        a.clabel(cs, fmt="%d cm", fontsize=8, manual=[(-0.6, v) for v in (0.1, 0.2, 0.4, 0.8)] if name == "without the niches"
                 else [(0.0, 0.1), (0.0, 0.21), (0.0, 0.41), (0, 0.83)])
        a.plot(0, 0, "o", color=REF, ms=6)
        a.set(xlabel="shift along (m)", aspect="equal", title=name, xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        a.grid(False)
    ax[1].set_ylabel("shift across (m)")
    f.tight_layout()
    R.fig(f, "the-open-trough")


def one_sweep_while_moving():
    """A rectangular room measured in one sweep, by a sensor that drives and by one that turns in place."""
    box = np.array([12.0, 7.0])                                  # half length and half width of the room
    s = (np.arange(360) + 0.5) / 360
    az = np.pi + 2 * np.pi * s                                   # seam at 180 degrees, counter-clockwise
    period = 0.1
    tau = (s - 0.5) * period

    def sweep(v, w):
        """Points in the sensor's own frame at the time of each, and where they are in the mid-sweep frame."""
        th = w * tau
        pos = np.c_[v * tau, 0 * tau] if w == 0 else v / w * np.c_[np.sin(th), 1 - np.cos(th)]
        d = np.c_[np.cos(az + th), np.sin(az + th)]
        r = np.min((np.sign(d) * box - pos) / d, axis=1)
        return np.c_[r * np.cos(az), r * np.sin(az), 0 * r], np.c_[pos + r[:, None] * d, 0 * r]

    f, ax = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    for a, v, w, name in ((ax[0], 10.0, 0.0, "driving to the right at 10 m/s"), (ax[1], 0.0, 2.0, "turning left in place at 2 rad/s")):
        raw, true = sweep(v, w)
        fixed = rg.deskew(raw, rg.sweep_fraction(raw), np.array([v, 0, 0]), np.array([0, 0, w]))
        assert np.abs(fixed - true).max() < 1e-9                 # eq-deskew is exact for a pure translation or rotation
        if w == 0:                                               # the text: at 10 m/s the two ends of a sweep are 1 m apart
            assert np.isclose(raw[-1, 0] - raw[0, 0], -1.0, atol=0.01)
        a.plot(*(box * [[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]).T, color=REF, lw=1.2)
        sc = a.scatter(raw[:, 0], raw[:, 1], c=1000 * s * period, cmap="viridis", s=9, zorder=3)
        a.plot(0, 0, "o", color=C[1], ms=7)
        a.plot([0, -14.6], [0, 0], color=GREY, ls=":", lw=1.2)
        a.text(-7, 0.5, "seam", color=GREY, fontsize=9)
        if v:
            a.annotate("", (4, 0), (0.6, 0), arrowprops=dict(arrowstyle="-|>", color=C[1], lw=2))
        else:
            a.annotate("", (0.0, 2.6), (2.6, 0.0), arrowprops=dict(arrowstyle="-|>", color=C[1], lw=2, connectionstyle="arc3,rad=0.4"))
        a.set(xlim=(-15, 15), ylim=(-10, 10), aspect="equal", xlabel="x (m)", title=name)
    ax[0].set_ylabel("y (m)")
    f.colorbar(sc, ax=ax, label="time in the sweep (ms)", shrink=0.62)
    # the text: with both motions the first-order translation of eq-deskew is off by about 6 mm at the ends of the sweep
    raw, true = sweep(10.0, 0.5)
    fixed = rg.deskew(raw, rg.sweep_fraction(raw), np.array([10.0, 0, 0]), np.array([0, 0, 0.5]))
    assert abs(1000 * np.linalg.norm(fixed - true, axis=1).max() - 6.25) < 0.2
    R.fig(f, "one-sweep-while-moving")


if __name__ == "__main__":
    what_one_pair_asks()
    what_ndt_sees()
    the_open_trough()
    one_sweep_while_moving()
