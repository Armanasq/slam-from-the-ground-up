"""The drawings of chapter 21 that need no data. Usage: python chapters/21-calibration-time/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import calib, lie, vio

R = Results(__file__)
GREY = "#666666"
Z3 = np.zeros(3)
RBC = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])              # camera axes in the body: x right, y down, z forward


def offset_in_the_image():
    """The pixel shift of an image read 10 ms late, over the whole image, for three motions of the camera."""
    K, td = np.array([[436.24, 0, 364.44], [0, 436.24, 256.95], [0, 0, 1]]), 0.01    # V2_01's rectified left camera
    zc, _ = calib.project_td(K, np.eye(3), Z3, np.array([0, 1.0, 0]), Z3, np.array([0, 0, 3.0]), td)
    assert np.isclose(K[0, 2] - zc[0], 4.3626, atol=1e-4)            # f tan(0.01), by hand in the text
    f, ax = plt.subplots(1, 3, figsize=(9.0, 2.75), sharey=True)
    u, v = np.meshgrid(np.linspace(116, 672, 6), np.array([60, 170, 310, 420.0]))
    for a, w, vel, title in ((ax[0], [0, 1.0, 0], Z3, "pan, 1 rad/s"), (ax[1], [0, 0, 1.0], Z3, "roll, 1 rad/s"),
                             (ax[2], Z3, [2.0, 0, 0], "to the right, 2 m/s")):
        for Z, c in ((3.0, C[0]), (9.0, C[1])):
            z0 = np.stack([u.ravel(), v.ravel()], -1)
            z0 = z0[(z0[:, 1] > 240) == (Z == 9.0)]                  # the far points in the lower half of the image
            X = np.c_[(z0 - K[:2, 2]) / K[0, 0], np.ones(len(z0))] * Z
            z1 = np.array([calib.project_td(K, np.eye(3), Z3, np.array(w, float), np.array(vel, float), x, td)[0] for x in X])
            a.quiver(*z0.T, *(z1 - z0).T, color=c, angles="xy", scale_units="xy", scale=1 / 15, width=0.006, headwidth=4, headlength=5)
            a.plot(*z0.T, ".", color=c, ms=3)
        a.axhline(240, color=GREY, lw=0.8, ls=":")
        a.set_xlim(0, 752); a.set_ylim(480, 0); a.set_aspect("equal"); a.set_title(title); a.set_xlabel("u (px)"); a.set_xticks([0, 250, 500, 750])
        a.grid(False)
    ax[0].set_ylabel("v (px)"); ax[2].text(766, 120, "3 m\naway", color=REF, va="center"); ax[2].text(766, 360, "9 m\naway", color=REF, va="center")
    f.tight_layout()
    R.fig(f, "offset-in-the-image")


def two_slivers():
    """A gyro interval read 10 ms late loses a strip at its start and gains one at its end."""
    rate = lambda t: 0.6 + 0.5 * np.sin(2 * np.pi * 1.5 * np.asarray(t))
    td, h = 0.02, 0.1
    f, ax = plt.subplots(1, 3, figsize=(9.0, 3.2), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for a, w, title in ((ax[0], lambda t: 0 * np.asarray(t) + 0.8, "constant rate"), (ax[1], rate, "changing rate")):
        t = np.linspace(-0.03, 0.17, 300)
        a.plot(1000 * t, w(t), color=REF)
        for lo, hi, c in ((0.0, td, C[1]), (h, h + td, C[0])):
            s = np.linspace(lo, hi, 30)
            a.fill_between(1000 * s, 0, w(s), color=c, alpha=0.75, lw=0)
            a.annotate("lost" if c == C[1] else "gained", (500 * (lo + hi), 0), textcoords="offset points", xytext=(0, 8), ha="center", color=REF, rotation=90)
        s = np.linspace(td, h, 60)
        a.fill_between(1000 * s, 0, w(s), color="#e5e5e5", lw=0)
        a.set_ylim(0, 1.3); a.set_title(title); a.set_xlabel("time since the first stamp (ms)"); a.set_xticks([0, 50, 100, 150])
    ax[0].set_ylabel("rate (rad/s)")
    td = 0.01
    imu, tc, Rc = calib.simulate_rotation(lambda t: np.array([0, 0, rate(t)]), 3.0, RBC, td=0.0)
    r = calib.rot_residuals(np.r_[td, np.zeros(6)], tc, Rc, imu, RBC)[:, 2]
    pred = rate(tc[:-1]) * td - rate(tc[1:]) * td                   # eq-td-rot-jac times the offset
    assert np.abs(r - pred).max() < 0.15 * np.abs(r).max()
    flat = calib.simulate_rotation(lambda t: np.array([0, 0, 0.8]), 3.0, RBC, td=0.0)
    assert np.abs(calib.rot_residuals(np.r_[td, np.zeros(6)], flat[1], flat[2], flat[0], RBC)).max() < 1e-12
    m = 0.5 * (tc[:-1] + tc[1:])
    ax[2].plot(m, 1000 * pred, color=REF, lw=1.2, label="predicted")
    ax[2].plot(m, 1000 * r, "o", color=C[0], ms=5, label="changing rate")
    ax[2].axhline(0, color=C[1], ls="--", label="constant rate"); ax[2].set_ylim(-5.5, 8.5)
    ax[2].legend(loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.4, fontsize=8.5)
    ax[2].set_xlabel("time (s)"); ax[2].set_ylabel("rotation residual (mrad)"); ax[2].set_title("offset of 10 ms, 0.1 s intervals")
    f.tight_layout()
    R.fig(f, "two-slivers")


def between_two_samples():
    """The two partial pieces at the ends of an IMU factor, and the velocity that is missing when they are left out."""
    dt, T, g = 0.005, 0.1, 9.81
    t = np.arange(0, 0.3 + dt / 2, dt)
    gyro, acc = np.zeros((len(t), 3)), np.tile([0, 0, g], (len(t), 1))
    f, ax = plt.subplots(1, 2, figsize=(8.8, 3.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
    s, e = 0.002, 0.032                                             # a short interval, so that the samples can be counted
    k = t[t < 0.0401]
    ax[0].vlines(1000 * k, 0.0, 0.35, color=GREY, lw=1.6)
    for x, name in ((s, "image k"), (e, "image k+1")):
        ax[0].vlines(1000 * x, 0, 1.45, color=REF, lw=2); ax[0].annotate(name, (1000 * x, 1.5), ha="center", color=REF)
    inside = k[(k >= s) & (k <= e)]
    ax[0].plot(1000 * np.array([inside[0], inside[-1]]), [0.65, 0.65], color=C[1], lw=7, solid_capstyle="butt")
    ax[0].plot(1000 * np.array([s, e]), [1.1, 1.1], color=C[0], lw=7, solid_capstyle="butt")
    ax[0].annotate("samples only", (17, 0.73), ha="center", color=REF); ax[0].annotate("stamp to stamp", (17, 1.18), ha="center", color=REF)
    ax[0].annotate("IMU samples", (41.5, 0.17), va="center", color=REF)
    ax[0].set_xlim(-2, 54); ax[0].set_ylim(0, 1.75); ax[0].set_yticks([]); ax[0].grid(False); ax[0].spines["left"].set_visible(False)
    ax[0].set_xlabel("time (ms)"); ax[0].set_xticks([0, 10, 20, 30, 40])
    d = np.arange(0, 10.01, 0.25) / 1000
    whole, only = [], []
    for x in d:
        a, b = 0.05 + x, 0.05 + x + T
        pim = vio.imu_between(t, gyro, acc, a, b, Z3, Z3, vio.Noise())
        whole.append(g * T - pim.dv[2])
        n = ((t > a - 1e-9) & (t < b + 1e-9)).sum()                # the samples that lie between the stamps
        only.append(g * T - g * (n - 1) * dt)
    assert np.isclose(max(only), 9.81 * 0.005) and np.abs(whole).max() < 1e-12                       # 0.05 m/s by hand in the text
    on = np.isclose(np.asarray(only), 0)
    ax[1].plot(1000 * d, np.where(on, np.nan, 1000 * np.asarray(only)), "s", color=C[1], ms=5); ax[1].plot(1000 * d[on], 0 * d[on], "s", color=C[1], ms=9)
    ax[1].plot(1000 * d, 1000 * np.asarray(whole), "o", color=C[0], ms=4)
    ax[1].annotate("samples only", (2.5, 43), ha="center", color=REF); ax[1].annotate("stamp to stamp", (2.5, 4), ha="center", color=REF)
    ax[1].set_ylim(-4, 60); ax[1].set_xticks([0, 2.5, 5, 7.5, 10]); ax[1].set_xlabel("stamps moved by (ms)"); ax[1].set_ylabel("velocity missing after 0.1 s (mm/s)")
    f.tight_layout()
    R.fig(f, "between-two-samples")


def what_the_motion_shows():
    """The residual left when R_BC is held wrong about one body axis and the offset and the bias are fitted again."""
    motions = (("one axis", lambda t: np.array([np.sin(t), 0, 0])), ("constant rate", lambda t: np.array([0.4, 0.3, 0.5])),
               ("three axes, varying", lambda t: np.array([np.sin(t), 0.8 * np.cos(1.7 * t), 0.6 * np.sin(2.3 * t + 1)])))
    ang = np.arange(0, 5.1, 1.0)
    f, ax = plt.subplots(1, 3, figsize=(9.0, 3.2), sharey=True)
    for a, (title, w) in zip(ax, motions):
        imu, tc, Rc = calib.simulate_rotation(w, 12.0, RBC)
        for i, (c, m, ls) in enumerate(zip(C, "os^", ("-", "--", "-."))):
            y = []
            for deg in ang:
                x = np.zeros(7); x[1 + i] = np.radians(deg)
                res = lambda q: calib.rot_residuals(np.r_[q[0], x[1:4], q[1:]], tc[2:-2], Rc[2:-2], imu, RBC).ravel()
                q = np.zeros(4)
                for _ in range(3):
                    J = np.stack([(res(q + h) - res(q - h)) / 2e-5 for h in 1e-5 * np.eye(4)], -1)
                    q = q - np.linalg.lstsq(J, res(q), rcond=1e-9)[0]
                y.append(1000 * np.sqrt(np.mean(res(q)**2)))
            a.plot(ang, y, color=c, marker=m, ls=ls, ms=(5, 8, 5)[i], label="xyz"[i])
            if title == "constant rate" or (title == "one axis" and i == 0):
                assert max(y) < 1e-6                                # the directions that Li and Mourikis prove lost
            else:
                assert y[-1] > 0.5
        a.set_title(title); a.set_xlabel(r"error of $R_{BC}$ (°)")
    ax[0].set_ylabel("residual that remains (mrad)"); ax[0].legend(title="error about body", loc="upper left")
    f.tight_layout()
    R.fig(f, "what-the-motion-shows")


for draw in (offset_in_the_image, two_slivers, between_two_samples, what_the_motion_shows):
    draw()
