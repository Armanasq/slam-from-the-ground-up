"""The drawings of chapter 19 that need no data. Usage: python chapters/19-preintegration/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import lie, preint

R = Results(__file__)
GREY = "#666666"
Z3 = np.zeros(3)


def motion(t):
    """A closed-form flight in the x-z plane: pitch, velocity, position, body rate and specific force at the times t."""
    t = np.atleast_1d(np.asarray(t, float))
    o = np.zeros_like(t)
    p = np.stack([1.2 * np.sin(1.6 * t), o, 0.25 * np.sin(5.0 * t)], -1)
    v = np.stack([1.92 * np.cos(1.6 * t), o, 1.25 * np.cos(5.0 * t)], -1)
    a = np.stack([-3.072 * np.sin(1.6 * t), o, -6.25 * np.sin(5.0 * t)], -1)
    pitch, rate = 0.5 * np.sin(4.0 * t), 2.0 * np.cos(4.0 * t)
    Rt = lie.exp_so3(np.stack([o, pitch, o], -1))
    f = np.einsum("nji,nj->ni", Rt, a + [0, 0, 9.81])
    return Rt, v, p, np.stack([o, rate, o], -1), f


def arrow(ax, a, b, c, lw=2.0, ls="-"):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0))


def one_increment_two_starts():
    """eq-predict for the position, drawn as a sum of arrows from two different estimates of the state at i."""
    T, n = 0.5, 100
    _, V, P, w, f = motion(0.1 + np.linspace(0, T, n + 1))
    R0, v0, p0 = motion(0.1)[0][0], V[0], P[0]
    pim = preint.preintegrate(w, f, T / n, Z3, Z3)
    path = [preint.preintegrate(w[:k + 1], f[:k + 1], T / n, Z3, Z3) for k in range(1, n + 1)]
    f_, ax = plt.subplots(1, 2, figsize=(8.6, 4.5), sharex=True, sharey=True)
    turn = lie.exp_so3(np.radians([0, -20.0, 0]))
    body = []
    for a, (Ri, vi, title) in zip(ax, ((R0, v0, "one estimate of the state at i"),
                                       (R0 @ turn, v0 + [-0.7, 0, 0.2], "after the optimiser moved it"))):
        xz = lambda x: np.asarray(x)[[0, 2]]
        curve = np.array([xz(Z3)] + [xz(preint.predict(Ri, vi, Z3, q, Z3, Z3)[2]) for q in path])
        a.plot(*curve.T, color=REF, lw=2.2)
        c1 = vi * T
        c2 = c1 + 0.5 * np.array([0, 0, -9.81]) * T**2
        end = c2 + Ri @ pim.dp
        assert np.allclose(end, preint.predict(Ri, vi, Z3, pim, Z3, Z3)[2])
        body.append(Ri.T @ (end - c2))
        arrow(a, xz(Z3), xz(c1), C[1]); arrow(a, xz(c1), xz(c2), C[2]); arrow(a, xz(c2), xz(end), C[0], 2.6)
        for k, name in ((0, "x"), (2, "z")):                # the body frame of keyframe i
            arrow(a, xz(Z3), xz(0.3 * Ri[:, k]), GREY, 1.5)
            a.annotate(name, xz(0.37 * Ri[:, k]), ha="center", va="center", color=GREY)
        a.plot(*xz(Z3), "o", color=REF, ms=5); a.plot(*xz(end), "o", color=REF, ms=5)
        a.annotate("i", xz(Z3), textcoords="offset points", xytext=(-12, -6), color=REF)
        a.annotate("j", xz(end), textcoords="offset points", xytext=(8, -2), color=REF)
        a.annotate(r"$v_i T$", xz(0.6 * c1), textcoords="offset points", xytext=(6, -14), color=REF)
        a.annotate(r"$\frac{1}{2} g_W T^2$", xz(0.5 * (c1 + c2)), textcoords="offset points", xytext=(7, 0), color=REF)
        a.annotate(r"$R_i\,\Delta p_{ij}$", xz(0.5 * (c2 + end)), textcoords="offset points", xytext=(-46, -8), color=REF)
        a.set_title(title); a.set_aspect("equal"); a.set_xlim(-0.2, 1.25); a.set_ylim(-0.75, 0.72); a.set_xlabel("world x (m)")
    assert np.allclose(*body)
    ax[0].set_ylabel("world z (m)")
    f_.tight_layout()
    R.fig(f_, "one-increment-two-starts")


def what_a_sample_covers():
    """A rate held after its stamp and around its stamp, and the error each makes in the turn against the sample spacing."""
    T = 0.5
    rate = lambda t: 0.4 + 1.5 * np.sin(4.0 * t)
    turn = 0.4 * T + 1.5 / 4 * (1 - np.cos(4.0 * T))
    fine = np.linspace(0, T, 400)
    f, ax = plt.subplots(1, 3, figsize=(9.0, 3.3), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    t = np.linspace(0, T, 6)
    cells = {"held after the stamp": (t[:-1], t[1:], t[:-1]),
             "held around the stamp": (np.maximum(t - 0.05, 0), np.minimum(t + 0.05, T), t)}
    for a, (title, (lo, hi, at)), c in zip(ax, cells.items(), (C[1], C[0])):
        for l, h, s in zip(lo, hi, at):
            u = np.linspace(l, h, 40)
            a.fill_between(u, rate(u), rate(s), color=c, alpha=0.3, lw=0)
            a.plot([l, h], [rate(s)] * 2, color=c, lw=2.2, solid_capstyle="butt")
        a.plot(fine, rate(fine), color=REF, lw=1.6)
        a.plot(at, rate(at), "o", color=c, ms=5)
        a.set_title(title); a.set_xlabel("time since keyframe i (s)"); a.set_ylim(0, 2.1)
    ax[0].set_ylabel("rate (rad/s)")
    N = np.array([5, 10, 20, 50, 100, 200])
    err = {k: [] for k in ("after", "around")}
    for n in N:
        w = np.zeros((n + 1, 3)); w[:, 2] = rate(np.linspace(0, T, n + 1))
        err["after"].append(abs(w[:-1, 2].sum() * T / n - turn))
        err["around"].append(abs(lie.log_so3(preint.preintegrate(w, 0 * w, T / n, Z3, Z3).dR)[2] - turn))
    dt = 1000 * T / N
    for (k, e), c, m, ls, xy in zip(err.items(), (C[1], C[0]), "so", ("--", "-"), ((-34, 6), (8, -12))):
        ax[2].loglog(dt, e, color=c, marker=m, ms=5, ls=ls)
        ax[2].annotate(k, (dt[3], e[3]), textcoords="offset points", xytext=xy, color=REF)
    assert abs(err["after"][3] / err["after"][4] - 2) < 0.05 and abs(err["around"][3] / err["around"][4] - 4) < 0.05
    ax[2].set_xlabel("sample spacing (ms)"); ax[2].set_ylabel("error of the turn (rad)"); ax[2].set_title("error over 0.5 s")
    f.tight_layout()
    R.fig(f, "what-a-sample-covers")


def correction_is_a_tangent():
    """The velocity increment of a hovering body when the gyroscope bias about y moves: an arc, and its tangent."""
    T, n, g = 0.5, 100, 9.81
    w, a = np.zeros((n + 1, 3)), np.tile([0, 0, g], (n + 1, 1))
    pim = preint.preintegrate(w, a, T / n, Z3, Z3)
    at = lambda s: preint.preintegrate(w, a, T / n, [0, s, 0], Z3).dv[[0, 2]]
    line = lambda s: preint.correct(pim, [0, s, 0], Z3)[1][[0, 2]]
    s = np.linspace(-2.4, 2.4, 121)
    f, ax = plt.subplots(figsize=(8.0, 3.2))
    arc, tan = np.array([at(x) for x in s]), np.array([line(x) for x in s])
    ax.plot(*tan.T, color=C[1], ls="--"); ax.plot(*arc.T, color=C[0])
    for x in (-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2):
        p, q = at(x), line(x)
        ax.plot(*np.array([p, q]).T, color=REF, lw=1.0, ls=":")
        ax.plot(*q, "s", color=C[1], ms=5); ax.plot(*p, "o", color=C[0], ms=5)
        if x in (-2, -1, 0, 1, 2):
            ax.annotate(f"{x:+d}".replace("-", "\u2212") if x else "0", q, textcoords="offset points", xytext=(0, 7), ha="center", color=REF)
    exact = np.array([-g / 2 * (1 - np.cos(2 * T)), g / 2 * np.sin(2 * T)])           # closed form of the arc at 2 rad/s
    assert np.allclose(at(2), exact, atol=1e-3)
    small = np.linalg.norm(at(0.1) - line(0.1))
    assert abs(small / (g * 0.1**2 * T**3 / 6) - 1) < 0.01                             # eq-second-order
    ax.annotate("first-order correction", line(-1.5), textcoords="offset points", xytext=(0, 22), ha="center", color=REF)
    ax.annotate("integrated again", at(2), textcoords="offset points", xytext=(14, -8), color=REF)
    ax.set_aspect("equal"); ax.set_xlim(-3.2, 3.2); ax.set_ylim(3.4, 5.5)
    ax.set_xlabel(r"$\Delta v_x$ (m/s)"); ax.set_ylabel(r"$\Delta v_z$ (m/s)")
    R.fig(f, "correction-is-a-tangent")


def the_shared_sample():
    """What each sample adds to the variance of a turn over a chain of intervals, in the truth and in the two conventions."""
    n, K = 4, 2
    k = np.arange(n * K + 1)
    share = lambda cell: cell**2                            # one draw of variance s^2/dt held over cell*dt adds cell^2 s^2 dt
    cell = np.ones(n + 1); cell[[0, -1]] = 0.5
    truth = np.ones(len(k)); truth[[0, -1]] = 0.5; truth = share(truth)
    course, gtsam = np.zeros(len(k)), np.zeros(len(k))
    for i in range(K):
        course[i * n:i * n + n + 1] += share(cell)
        gtsam[i * n:i * n + n + 1] += cell                  # half steps of independent noise s^2/(dt/2): each adds s^2 dt/2
    f, ax = plt.subplots(1, 2, figsize=(8.8, 3.5), gridspec_kw=dict(width_ratios=[1.5, 1]))
    for y, c, m, d, name in ((truth, REF, "s", -0.2, "one draw per sample"), (course, C[0], "o", 0, "this course"),
                             (gtsam, C[1], "^", 0.2, "half steps, as fed to GTSAM")):
        ax[0].vlines(k + d, 0, y, color=c, lw=2.2); ax[0].plot(k + d, y, m, color=c, ms=5, label=name)
    for x in range(0, n * K + 1, n):
        ax[0].axvspan(x - 0.42, x + 0.42, color="#eeeeee", zorder=0)
        ax[0].annotate("keyframe", (x, 1.06), ha="center", color=GREY)
    ax[0].set_ylim(0, 1.18); ax[0].set_xlim(-1.1, n * K + 1.1); ax[0].set_xticks(k); ax[0].set_xlabel("sample"); ax[0].set_ylabel(r"added variance / ($\sigma_g^2\,\Delta t$)")
    ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0, handletextpad=0.3); ax[0].grid(axis="x", visible=False)
    n, dt, sg = 20, 0.005, 1.7e-4                           # 0.1 s between keyframes at 200 Hz
    one = preint.preintegrate(np.zeros((n + 1, 3)), np.zeros((n + 1, 3)), dt, Z3, Z3, noise=(sg, 2e-3)).cov[2, 2]
    assert np.isclose(one, sg**2 * (n * dt - dt / 2), rtol=1e-9)                       # the value by hand in the text
    m = np.arange(1, 21)
    true = sg**2 * (m * n * dt - dt / 2)
    ax[1].axhline(1, color=REF, lw=1.4)
    ax[1].plot(m, m * one / true, "o-", color=C[0], ms=4); ax[1].plot(m, m * sg**2 * n * dt / true, "^--", color=C[1], ms=4)
    ax[1].annotate("this course", (10, 0.9795), ha="center", va="bottom", color=REF)
    ax[1].annotate("half steps", (4, 1.009), color=REF); ax[1].annotate("one draw per sample", (20.3, 0.9985), ha="right", va="top", color=REF)
    ax[1].set_xlabel("intervals of 0.1 s in the chain"); ax[1].set_ylabel("variance of the turn / true variance")
    ax[1].set_xticks([1, 5, 10, 15, 20])
    f.tight_layout()
    R.fig(f, "shared-sample")


for draw in (one_increment_two_starts, what_a_sample_covers, correction_is_a_tangent, the_shared_sample):
    draw()
