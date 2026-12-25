"""The drawings of chapter 18 that need no data. Usage: python chapters/18-imu/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import imu

R = Results(__file__)
GREY = "#666666"
G = imu.GRAVITY
N_G, K_G = 1.6968e-4, 1.9393e-5                                          # gyroscope densities of sensor.yaml


def specific_force():
    """What an accelerometer reads: the acceleration minus gravity, in the axes of its own box."""
    f, ax = plt.subplots(figsize=(8.8, 4.3))
    g_W = np.array([0, -G])
    cases = (("on a table", np.zeros(2), 0), ("in free fall", g_W, 0), ("pushed sideways\nat 6 m/s²", np.array([6.0, 0]), 0), ("at rest, tilted 30°", np.zeros(2), 30))
    want = ([0, G], [0, 0], [6, G], [G / 2, G * np.sqrt(3) / 2])         # by hand: +g up at rest, zero in free fall, sin and cos of 30 degrees
    for i, ((name, a_W, deg), w) in enumerate(zip(cases, want)):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        Rwb = np.array([[c, -s], [s, c]])
        read = Rwb.T @ (a_W - g_W)                                       # eq-imu-model without bias and noise
        assert np.allclose(read, w)
        o = np.array([15.0 * i + 4 * (i == 3), 0])
        ax.fill(*(o + np.array([[-2, -2], [2, -2], [2, 2], [-2, 2]]) @ Rwb.T).T, facecolor="#eeeeee", edgecolor=GREY, lw=1.2, zorder=1)
        for v, col, lw in ((-g_W, C[1], 5), (a_W, C[0], 2.4), (a_W - g_W, REF, 1.8)):
            if np.linalg.norm(v) > 1e-9:
                ax.annotate("", o + v, o, arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=9 + 2 * lw, alpha=0.55 if lw == 5 else 1), zorder=3)
        ax.plot(*o, "o", color=REF, ms=4, zorder=4)
        ax.text(o[0], 15.2, name, ha="center", va="center", color=REF)
        ax.text(o[0], -12.6, f"reads\n({read[0]:.2f}, {read[1]:.2f})", ha="center", va="center", color=REF)
    for v, d in ((Rwb[:, 0] * read[0], (1.0, -1.2)), (Rwb[:, 1] * read[1], (-1.2, 0.2))):                                        # the reading along the axes of the tilted box
        ax.plot(*np.array([o, o + v]).T, color=REF, lw=1.4, ls="--", zorder=3); ax.plot(*np.array([o + v, o + a_W - g_W]).T, color=GREY, lw=1, ls=":", zorder=2)
        ax.text(*(o + v + d), f"{np.abs(v @ v) ** 0.5:.2f}", color=REF, ha="left" if d[0] > 0 else "right")
    ax.text(-0.9, 6.5, "$-g_W$", color=REF, ha="right"); ax.text(16, -7, "$a_W$", color=REF); ax.text(34, -1.7, "$a_W$", color=REF, va="top")
    ax.text(34.8, 5.2, "sum", color=REF)
    ax.set_aspect("equal"); ax.set_xlim(-7, 58); ax.set_ylim(-15.5, 17.5); ax.axis("off")
    R.fig(f, "specific-force")


def densities():
    """One density, two sampling rates: the samples differ, the one-second averages do not. The walk grows as the root of time."""
    assert np.isclose(imu.white_discrete(N_G, 1 / 200), 2.3996e-3, rtol=1e-4) and np.isclose(imu.walk_discrete(K_G, 1 / 200), 1.3713e-6, rtol=1e-4)      # by hand in the text
    rng = np.random.default_rng(0)
    f, ax = plt.subplots(1, 2, figsize=(8.8, 3.7), width_ratios=(1.25, 1))
    x0 = 0.0
    for fs, col, m in ((200, C[0], "."), (20, C[1], "o")):
        sd = imu.white_discrete(N_G, 1 / fs)
        long = sd * rng.standard_normal((4000, fs))
        assert abs(long.mean(1).std() / N_G - 1) < 4 / np.sqrt(2 * 4000)                 # the density is the deviation of a one-second mean
        t = np.arange(fs) / fs
        ax[0].plot(x0 + t, 1e3 * long[0], m, color=col, ms=5)
        ax[0].fill_between([x0, x0 + 1], -1e3 * sd, 1e3 * sd, color=col, alpha=0.18, lw=0)
        ax[0].errorbar(x0 + 1.12, 0, 1e3 * N_G, color=REF, capsize=4, lw=2)
        ax[0].text(x0 + 0.5, 8.3, f"{fs} Hz", ha="center", color=REF)
        x0 += 1.5
    ax[0].set_xticks([0, 0.5, 1, 1.5, 2, 2.5], ["0", "0.5", "1", "0", "0.5", "1"]); ax[0].set_ylim(-8, 9.5)
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("gyroscope noise (mrad/s)"); ax[0].set_title("white noise, one density, two rates")
    t = np.arange(0, 61, 1.0)
    walk = np.cumsum(np.vstack([np.zeros(400), imu.walk_discrete(K_G, 1.0) * rng.standard_normal((60, 400))]), 0)
    assert abs(walk[-1].std() / (K_G * np.sqrt(60)) - 1) < 4 / np.sqrt(800)
    ax[1].plot(t, 1e3 * walk[:, :25], color=C[0], lw=0.8, alpha=0.6)
    for s in (-1, 1):
        ax[1].plot(t, s * 1e3 * K_G * np.sqrt(t), color=REF, ls="--", lw=1.8)
    ax[1].text(61.5, 1e3 * K_G * np.sqrt(60), "$\\sigma_b\\sqrt{t}$", color=REF, va="center")
    ax[1].set_xlim(0, 60); ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("change of the bias (mrad/s)"); ax[1].set_title("random walk, 25 runs")
    f.tight_layout()
    R.fig(f, "densities")


def allan_read():
    """The Allan deviation of white noise plus a random walk, with both lines known, from two hours and from two minutes."""
    fs, rng = 20.0, np.random.default_rng(3)
    n = int(2 * 3600 * fs)
    white = imu.white_discrete(N_G, 1 / fs) * rng.standard_normal(n)
    x = white + np.cumsum(imu.walk_discrete(K_G, 1 / fs) * rng.standard_normal(n))
    model = lambda tau: np.sqrt(N_G ** 2 / tau + K_G ** 2 * tau / 3)
    cross = np.sqrt(3) * N_G / K_G
    assert abs(cross - 15) < 0.2                                        # by hand in the text
    f, ax = plt.subplots(1, 2, figsize=(9, 3.9), width_ratios=(1, 1.15))
    marks = ((1, C[2], "^"), (15, C[3], "s"), (225, C[1], "D"))
    for i, (tau, col, mk) in enumerate(marks):
        m = int(tau * fs)
        d = np.diff(x[:n // m * m].reshape(-1, m).mean(1)) / np.sqrt(2)                                                          # its mean square is eq-avar
        ax[0].plot(i + np.linspace(-0.3, 0.3, 31), 1e3 * d[:31], mk, color=col, ms=5)
        ax[0].errorbar(i + 0.4, 0, 1e3 * np.sqrt(np.mean(d ** 2)), color=REF, capsize=4, lw=2)
        ax[1].plot(tau, imu.allan_deviation(x, fs, [m])[1][0], mk, color=col, ms=8, mec=REF, zorder=5)
    ax[0].set_xticks(range(3), [f"$\\tau$ = {q[0]} s" for q in marks]); ax[0].set_xlim(-0.45, 2.55)
    ax[0].set_ylabel("adjacent averages, difference / √2 (mrad/s)")
    tt = np.logspace(-1.3, 3, 100)
    ax[1].loglog(tt, N_G / np.sqrt(tt), color=REF, ls="-.", lw=1.2); ax[1].loglog(tt, K_G * np.sqrt(tt / 3), color=REF, ls=":", lw=1.4)
    for k, col, ls, name in ((n, C[0], "-", "2 hours"), (int(120 * fs), GREY, "--", "2 minutes")):
        tau, ad, _ = imu.allan_deviation(x[:k], fs)
        e = imu.adev_rel_error(k, tau * fs)
        if k == n:
            assert (np.abs(ad / model(tau) - 1) < 4 * e + 0.01).all()   # both slopes at once, inside the error of the estimate
        ax[1].fill_between(tau, ad * (1 - e), ad * (1 + e), color=col, alpha=0.2, lw=0); ax[1].plot(tau, ad, color=col, ls=ls, label=name)
    ax[1].plot([cross] * 2, [3e-6, N_G / np.sqrt(cross)], color=GREY, lw=1)
    ax[1].text(cross * 1.12, 3.8e-6, "$\\sqrt{3}\\,N/K$", color=REF)
    ax[1].text(0.055, 2.6e-4, "$N/\\sqrt{\\tau}$", color=REF); ax[1].text(0.075, 7e-6, "$K\\sqrt{\\tau/3}$", color=REF)
    ax[1].set_xlim(0.045, 1000); ax[1].set_ylim(3e-6, 1.2e-3); ax[1].legend(loc="upper right"); ax[1].set_xlabel("averaging time $\\tau$ (s)"); ax[1].set_ylabel("Allan deviation (rad/s)")
    f.tight_layout()
    R.fig(f, "allan-read")


def hold_rule():
    """Each sample held after its stamp or around it, on a turn with a known answer."""
    W, om, T, a = 1.2, 3.0, 2.0, np.array([2.0, 0, 0])                  # rate W sin(om t) about z, constant world acceleration a
    rate = lambda t: W * np.sin(om * t)
    ang = lambda t: W / om * (1 - np.cos(om * t))

    def run(n, forward):
        dt = T / n; t = dt * np.arange(n + 1)
        w = np.stack([0 * t, 0 * t, rate(t)], -1)
        Rt = imu.so3_exp(np.stack([0 * t, 0 * t, ang(t)], -1))
        s = np.einsum("nji,j->ni", Rt, a + [0, 0, G])
        if forward:
            X = np.eye(3), np.zeros(3), np.zeros(3)
            for k in range(n):
                X = imu.strapdown_step(*X, w[k], s[k], dt)
            p = X[2]
        else:
            p = imu.strapdown(np.eye(3), np.zeros(3), np.zeros(3), w, s, dt)[2][-1]
        return np.linalg.norm(p - 0.5 * a * T ** 2)
    ns = np.array([25, 50, 100, 200, 400, 800])
    err = np.array([[run(n, fw) for n in ns] for fw in (True, False)])
    assert np.allclose(err[0, 1:-1] / err[0, 2:], 2, atol=0.1) and np.allclose(err[1, 1:-1] / err[1, 2:], 4, atol=0.1)          # first and second order
    f, ax = plt.subplots(1, 2, figsize=(8.8, 3.7), width_ratios=(1.2, 1))
    d = 0.2; tk = d * np.arange(6); t = np.linspace(0, 1, 200)
    ax[0].plot(t, rate(t), color=REF, lw=2); ax[0].plot(tk, rate(tk), "o", color=REF, ms=6, zorder=4)
    ax[0].stairs(rate(tk[:-1]), tk, color=C[1], ls="--", lw=1.6, zorder=2.5, baseline=None, label="held after the stamp")
    ax[0].stairs(rate(tk), np.r_[0, tk[:-1] + d / 2, 1], color=C[0], lw=1.6, zorder=2.5, baseline=None, label="held around the stamp")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("angular rate (rad/s)"); ax[0].legend(loc="lower center"); ax[0].set_xlim(0, 1.02)
    for e, col, mk, ls, name in ((err[0], C[1], "s", "--", "after"), (err[1], C[0], "o", "-", "around")):
        ax[1].loglog(1e3 * T / ns, 1e3 * e, color=col, marker=mk, ls=ls, ms=5); ax[1].annotate(name, (1e3 * T / 25, 1e3 * e[0]), textcoords="offset points", xytext=(9, -3), color=REF)
    ax[1].set_xlim(2, 230); ax[1].set_xlabel("sample interval $\\Delta t$ (ms)"); ax[1].set_ylabel("position error after 2 s (mm)")
    f.tight_layout()
    R.fig(f, "hold-rule")


for draw in (specific_force, densities, allan_read, hold_rule):
    draw()
