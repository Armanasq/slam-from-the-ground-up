"""The drawings of chapter 33 that need no data. Usage: python chapters/33-certificates/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import certify as cf
from slamfoundry import lie

R = Results(__file__)
GREY = "#8a8a8a"


def loop(phi):
    """The triangle of the text, three measured rotations that add to 360 degrees plus phi, in complex form: the 3x3 matrix
    of the quadratic cost."""
    w = np.exp(1j * (2 * np.pi + phi) / 3)
    Q = np.zeros((3, 3), complex)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        r = np.zeros(3, complex)                   # residual z_j - w z_i
        r[j], r[i] = 1, -w
        Q += np.outer(r.conj(), r)
    return Q


def chordal(phi):
    """z_1 and z_2 of the relaxed least squares with z_0 = 1."""
    Q = loop(phi)
    return np.r_[1, np.linalg.solve(Q[1:, 1:], -Q[1:, 0])]


def chordal_triangle():
    """The relaxed answer leaves the circle, and the projection puts it back at the wrong angle."""
    z = chordal(np.radians(30))
    assert np.allclose(np.abs(z[1:]), 0.9698, atol=5e-5)                    # both by hand in the text
    assert np.allclose(np.degrees(np.angle(z[1:])) % 360, [120.104, 239.896], atol=5e-4)
    f, ax = plt.subplots(1, 3, figsize=(9, 3.5), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    a = np.linspace(0, 2 * np.pi, 200)
    for x, deg in zip(ax, (30, 120)):
        z = chordal(np.radians(deg))
        x.plot(np.cos(a), np.sin(a), color=REF, lw=1.2)
        for k in range(3):
            best, u = np.exp(2j * np.pi * k / 3), z[k] / abs(z[k])
            x.plot(*np.c_[[0, 0], [z[k].real, z[k].imag]], color=C[0], lw=1.4)
            x.plot(*np.c_[[z[k].real, z[k].imag], [u.real, u.imag]], color=C[1], lw=1.4, ls=":")
            x.plot(best.real, best.imag, "o", mfc="none", mec=REF, ms=10, label="optimum" if k == 0 else None)
            x.plot(z[k].real, z[k].imag, "o", color=C[0], ms=5, label="relaxed" if k == 0 else None)
            x.plot(u.real, u.imag, "s", color=C[1], ms=5, label="projected" if k == 0 else None)
            t = 1.26 * best
            x.annotate(f"$z_{k}$", (t.real, t.imag), ha="center", va="center", color=REF)
        x.set_aspect("equal"); x.set_xlim(-1.45, 1.5); x.set_ylim(-1.45, 1.45); x.set_xticks([-1, 0, 1]); x.set_yticks([-1, 0, 1])
        x.set_xlabel("real part"); x.set_title(f"loop error {deg}°")
    ax[0].set_ylabel("imaginary part")
    phi = np.radians(np.linspace(1, 175, 100))
    share = []
    for q in phi:
        h = np.angle(chordal(q))
        w = (2 * np.pi + q) / 3
        share.append([np.angle(np.exp(1j * (w - (h[(k + 1) % 3] - h[k])))) for k in range(3)])
    share, deg = np.degrees(share), np.degrees(phi)
    ax[2].plot(deg, deg / 3, color=REF, label="optimum, every edge")
    ax[2].plot(deg, share[:, 0], color=C[0], ls="--", label="edges at $z_0$")
    ax[2].plot(deg, share[:, 1], color=C[1], ls="-.", label="edge $z_1$ to $z_2$")
    ax[2].set_xlabel("loop error (°)"); ax[2].set_ylabel("error left on an edge (°)"); ax[2].legend(loc="upper left")
    ax[2].set_xticks([0, 60, 120, 180])
    f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.34, -0.01))
    f.tight_layout(rect=(0, 0.06, 1, 1))
    R.fig(f, "chordal-triangle")


def eigenvalue_crossing():
    """One loop: the cost of its three stationary answers and the certificate of the first, against the loop error."""
    phi = np.linspace(0, 360, 241)
    F, lam = [], []
    for p in np.radians(phi):
        Q = loop(p)
        cost, low = [], []
        for k in (0, -1, 1):                                       # each edge keeps (phi + 360 k) / 3 of error
            z = np.exp(1j * np.arange(3) * (2 * np.pi / 3 - 2 * np.pi * k / 3))
            L = (z.conj() * (Q @ z)).real                          # multipliers, one per pose
            cost.append(2 * L.sum())
            low.append(np.linalg.eigvalsh(Q - np.diag(L))[0])
        F.append(cost); lam.append(low)
    F, lam = np.array(F), np.array(lam)
    i = 20                                                         # 30 degrees, worked by hand in the text
    assert phi[i] == 30 and abs(F[i, 0] - 0.182307) < 1e-6 and abs(lam[i, 0]) < 1e-12
    assert np.allclose(np.linalg.eigvalsh(loop(np.radians(30))), [0.0304, 2.6840, 3.2856], atol=5e-5)
    assert abs(phi[np.nonzero(lam[:, 0] < -1e-9)[0][0]] - 180) <= 1.5       # closes at half a turn
    f, ax = plt.subplots(1, 2, figsize=(9, 3.7))
    for k, (c, ls) in enumerate(((C[0], "-"), (C[1], "--"), (C[2], "-."))):
        ax[0].plot(phi, F[:, k], color=c, ls=ls)
        ax[1].plot(phi, lam[:, k], color=c, ls=ls, lw=1.6 if k else 2.2)
    for a in ax:
        a.axvline(180, color=GREY, lw=1, ls=":"); a.set_xticks([0, 90, 180, 270, 360]); a.set_xlabel(r"loop error $\varphi$ (°)")
    ax[0].set_ylabel("cost F"); ax[1].set_ylabel(r"$\lambda_{\min}(\tilde S)$")
    for x, y, name in ((62, 2.0, r"$\varphi/3$"), (4, 8.4, r"$(\varphi - 360°)/3$"), (190, 20.2, r"$(\varphi + 360°)/3$")):
        ax[0].text(x, y, name, color=REF, ha="right" if x == 62 else "left")
    ax[1].annotate("zero: proven best", (90, 0), textcoords="offset points", xytext=(0, 5), ha="center", color=REF, fontsize=9)
    ax[1].annotate("negative:\nnot proven", (268, lam[179, 0]), textcoords="offset points", xytext=(10, 4), color=REF, fontsize=9)
    ax[1].set_ylim(None, 0.8)
    f.tight_layout()
    R.fig(f, "eigenvalue-crossing")


def tight_or_not():
    """The relaxation with signs in place of rotations: three poses, two edges say 'same', one with weight a says 'opposite'."""
    def relaxed(a, n=100000):
        """The minimum of the linear cost over the drawn slice of the feasible set, by search along its boundary."""
        x = np.linspace(-1, 1, n)
        z = np.r_[2 * x**2 - 1, np.ones(n)]
        x = np.r_[x, x]
        F = 4 * (1 - x) + 2 * a * (1 + z)
        k = np.argmin(F)
        return x[k], z[k], F[k]
    f, ax = plt.subplots(1, 2, figsize=(9, 3.9))
    x = np.linspace(-1, 1, 200)
    ax[0].fill_between(x, 2 * x**2 - 1, 1, color=C[0], alpha=0.15, lw=0)
    ax[0].plot(x, 2 * x**2 - 1, color=C[0]); ax[0].plot([-1, 1], [1, 1], color=C[0])
    for a, c, ls, m in ((0.3, C[2], "--", "s"), (0.8, C[1], "-.", "^")):
        px, pz, F = relaxed(a)
        Z = np.array([[1, px, px], [px, 1, pz], [px, pz, 1]])
        assert np.linalg.eigvalsh(Z)[0] > -1e-9
        u = np.array([-0.6, 0.6]) if a < 0.5 else np.array([-0.95, 1.15])
        ax[0].plot(px + a * u / np.hypot(a, 2), pz + 2 * u / np.hypot(a, 2), color=c, ls=ls, lw=1.2)
        ax[0].plot(px, pz, m, color=c, ms=8, zorder=5)
    ax[0].plot([-1, 1], [1, 1], "o", mfc="none", mec=REF, ms=13)
    ax[0].annotate("rank 1", (-1, 1), textcoords="offset points", xytext=(4, 11), color=REF)
    ax[0].annotate("$a = 0.8$", relaxed(0.8)[:2], textcoords="offset points", xytext=(12, -6), color=REF)
    ax[0].annotate("$a = 0.3$", (1, 1), textcoords="offset points", xytext=(13, -4), color=REF)
    ax[0].text(0, 0.35, "matrices allowed\nby the relaxation", ha="center", va="center", color=REF)
    ax[0].set_xlim(-1.3, 1.75); ax[0].set_ylim(-1.2, 1.45); ax[0].set_xlabel("$Z_{01} = Z_{02}$"); ax[0].set_ylabel("$Z_{12}$")
    s = np.linspace(0, 1.4, 141)
    lo = np.array([relaxed(a, 20001)[2] for a in s])
    signs = np.array([min(np.sum([1, 1, a] * (np.array([p, q, p * q]) - [1, 1, -1])**2) for p in (1, -1) for q in (1, -1)) for a in s])
    want = np.where(s <= 0.5, 4 * s, 4 - 1 / np.maximum(s, 0.1))              # worked out on paper: cos(theta) = 1 / (2 a)
    assert np.abs(lo - want).max() < 1e-6 and np.allclose(signs, 4 * np.minimum(s, 1))
    ax[1].plot(s, signs, color=REF, label="best signs")
    ax[1].plot(s, lo, color=C[0], ls="--", label="relaxation")
    ax[1].fill_between(s, lo, signs, color=C[0], alpha=0.15, lw=0)
    ax[1].axvline(0.5, color=GREY, lw=1, ls=":")
    ax[1].annotate("tight", (0.25, 3.2), ha="center", color=REF); ax[1].annotate("not tight", (0.72, 4.15), ha="center", color=REF)
    ax[1].set_xlabel("weight $a$ of the edge that disagrees"); ax[1].set_ylabel("lowest cost"); ax[1].legend(loc="lower right")
    ax[1].set_ylim(0, 4.5)
    f.tight_layout()
    R.fig(f, "tight-or-not")


def soft_anchor():
    """Chordal rotations of one 3D graph with pose 0 fixed, against the same system with pose 0 on a spring."""
    n = 40
    g = np.random.default_rng(0)
    truth = np.array([lie.exp_so3(v) for v in g.uniform(-2, 2, (n, 3))])
    pairs = [(k, k + 1) for k in range(n - 1)] + [tuple(sorted(g.choice(n, 2, replace=False))) for _ in range(25)]
    noise = g.standard_normal((len(pairs), 3))

    def solve(sig, w):
        rows, rhs = [], []
        for (i, j), e in zip(pairs, noise):                       # R_j^T - R~^T R_i^T = 0
            B = np.zeros((3, 3 * n))
            B[:, 3 * j:3 * j + 3] = np.eye(3)
            B[:, 3 * i:3 * i + 3] -= (truth[i].T @ truth[j] @ lie.exp_so3(np.radians(sig) * e)).T
            rows.append(B); rhs.append(np.zeros((3, 3)))
        A, b = np.vstack(rows), np.vstack(rhs)
        if w is None:
            X = np.linalg.lstsq(A[:, 3:], -A[:, :3], rcond=None)[0]
            X = np.vstack([np.eye(3), X])
        else:
            P = np.zeros((3, 3 * n)); P[:, :3] = np.sqrt(w) * np.eye(3)
            X = np.linalg.lstsq(np.vstack([A, P]), np.vstack([b, np.sqrt(w) * np.eye(3)]), rcond=None)[0]
        Q = np.array([cf.project_so(X[3 * k:3 * k + 3].T[None])[0] for k in range(n)])
        return Q[0].T @ Q                                         # both seen from their own pose 0
    s = np.array([0, 2, 4, 7, 10, 15, 20, 25, 30.0])
    f, ax = plt.subplots(figsize=(6.4, 3.8))
    for w, c, ls, m in ((1.0, C[1], "-", "o"), (10.0, C[0], "--", "s"), (1000.0, C[2], "-.", "^")):
        d = []
        for q in s:
            H, S = solve(q, None), solve(q, w)
            d.append(np.degrees(max(np.linalg.norm(lie.log_so3(x.T @ y)) for x, y in zip(H, S))))
        assert d[0] < 1e-5                                         # no inconsistency, no difference, whatever the weight
        ax.plot(s, d, color=c, ls=ls, marker=m, ms=5)
        ax.annotate(f"weight {w:g}", (s[-1], d[-1]), textcoords="offset points", xytext=(6, -3), color=REF, annotation_clip=False)
    ax.set_xlabel("noise of the measured rotations (° per axis)"); ax.set_ylabel("largest difference from\na fixed pose 0 (°)")
    f.tight_layout()
    R.fig(f, "soft-anchor")


for draw in (chordal_triangle, eigenvalue_crossing, tight_or_not, soft_anchor):
    draw()
