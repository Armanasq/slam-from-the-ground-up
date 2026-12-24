"""The drawings of chapter 20 that need no data set. Usage: python chapters/20-visual-inertial/figures.py"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamkit import consistency, lie, preint, vio

R = Results(__file__)
GREY = "#666666"
Z3 = np.zeros(3)


def who_sees_what():
    """Move the whole world, trajectory and points together, and ask each sensor by how much its measurements change."""
    sim = vio.simulate(5.0, noise=None, sigma_px=0, bias=(Z3, Z3), walk=False)
    T = sim.cam.T_BC.copy(); T[:3, 3] = 0                          # the camera sits at the IMU, so no lever arm gives a scale away
    cam, noise = sim.cam._replace(T_BC=T), vio.Noise()
    ks = [f[0] for f in sim.frames]
    fig8 = [(sim.R[k], sim.v[k], sim.p[k]) for k in ks]
    pims8 = [preint.preintegrate(sim.gyro[a:b + 1], sim.acc[a:b + 1], sim.dt, Z3, Z3, noise=noise[:2]) for a, b in zip(ks, ks[1:])]
    v = np.array([1.0, 0, 0])
    line = [(np.eye(3), v, 0.1 * i * v) for i in range(len(ks))]
    pims0 = [preint.preintegrate(np.zeros((21, 3)), np.tile([0, 0, 9.81], (21, 1)), 0.005, Z3, Z3, noise=noise[:2])] * (len(ks) - 1)

    def change(states, pims, Q=np.eye(3), d=Z3, s=1.0):
        """RMS change in units of the noise: left image only, stereo pair, IMU factors of 0.1 s."""
        new = [(Q @ a, s * Q @ b, s * Q @ c + d) for a, b, c in states]
        px = []
        for (Ra, _, pa), (Rb, _, pb), (_, ids, _) in zip(states, new, sim.frames):
            X = sim.L[ids] if states is fig8 else np.c_[np.full(20, 8.0), np.linspace(-3, 3, 20), np.tile([-1, 1.0], 10)] + pa
            px.append(vio.project(cam, Rb, pb, s * X @ Q.T + d)[0] - vio.project(cam, Ra, pa, X)[0])
        px, imu, tilt = np.concatenate(px), [], []
        for a, b, m in zip(new, new[1:], pims):
            r = preint.residual(*a, *b, m, Z3, Z3)
            imu.append(np.linalg.solve(np.linalg.cholesky(m.cov), r)); tilt.append(r[3:6])
        return [np.sqrt(np.mean(np.square(x))) for x in (px[:, :2], px, imu)], np.array(tilt)

    a = np.radians(1.0)
    rows = [("shift by 1 m", change(fig8, pims8, d=np.array([1.0, 0, 0]))[0]),
            ("turn by 10° about gravity", change(fig8, pims8, Q=lie.exp_so3(np.radians([0, 0, 10.0])))[0]),
            ("tilt by 1°", change(fig8, pims8, Q=lie.exp_so3(np.array([a, 0, 0])))[0]),
            ("1 % larger", change(fig8, pims8, s=1.01)[0]),
            ("1 % larger,\nconstant velocity", change(line, pims0, s=1.01)[0])]
    dv = change(fig8, pims8, Q=lie.exp_so3(np.array([a, 0, 0])))[1]
    assert np.allclose(np.linalg.norm(dv, axis=1), 2 * np.sin(a / 2) * 9.81 * 0.1, rtol=1e-6)       # the chord of gravity
    f, ax = plt.subplots(figsize=(7.6, 3.7))
    ax.axvspan(1e-17, 1e-6, color="#eeeeee", zorder=0)
    for i, (name, y) in enumerate(rows):
        for j, (x, c, m) in enumerate(zip(y, C, "os^")):
            ax.plot(max(x, 1e-16), i + 0.22 * (j - 1), m, color=c, ms=8, label=("left camera", "stereo pair", "IMU")[j] if i == 0 else None)
    ax.set_xscale("log"); ax.set_xlim(1e-17, 1e4); ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.grid(axis="y", visible=False)
    for i in range(1, len(rows)):
        ax.axhline(i - 0.5, color="#e5e5e5", lw=0.8)
    ax.set_xlabel("RMS change of the measurements / their noise")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.text(1e-10, 3.12, "nothing but rounding", ha="center", va="center", color=GREY)
    f.tight_layout()
    R.fig(f, "who-sees-what")


def scale_from_the_bend():
    """Three visual positions, scaled by three candidates: only a bend in the motion can choose between them."""
    T, t = 0.5, np.array([0, 0.5, 1.0])
    f, ax = plt.subplots(1, 2, figsize=(8.4, 3.7), sharey=True)
    for a, acc, v0, title in ((ax[0], 2.0, 0.0, "speeding up, 2 m/s²"), (ax[1], 0.0, 1.0, "constant velocity, 1 m/s")):
        p = v0 * t + 0.5 * acc * t**2
        pim = preint.preintegrate(np.zeros((101, 3)), np.tile([acc, 0, 9.81], (101, 1)), T / 100, Z3, Z3)
        bend = pim.dp[0] - pim.dp[0] + T * pim.dv[0]                # eq-scale-hand: what the IMU says the second difference is
        for s, c, m, ls in ((1, C[1], "s", "--"), (2, C[0], "o", "-"), (3, C[2], "^", "-.")):
            q = s * p / 2                                           # the camera reports half the true size
            a.plot(t, q, color=c, marker=m, ls=ls, ms=6)
            mid = 0.5 * (q[0] + q[2])
            a.plot(0.5, mid - bend / 2, "x", color=REF, ms=10, mew=2.2, zorder=5)
            a.annotate(f"s = {s}", (1, q[2]), textcoords="offset points", xytext=(8, -4), color=REF)
            fits = np.isclose(q[2] - 2 * q[1] + q[0], bend)
            assert fits == (acc == 0 or s == 2)                     # s = 2 by hand in the text
        a.set_title(title); a.set_xlabel("time (s)"); a.set_xlim(-0.06, 1.24); a.set_xticks(t)
    ax[0].set_ylabel("scaled camera position (m)")
    ax[0].annotate("where the IMU\nputs the middle", (0.49, 0.52), xytext=(0.2, 1.05), color=REF, ha="center",
                   arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    f.tight_layout()
    R.fig(f, "scale-from-the-bend")


def projected_residual():
    """One mono track of five clones: its residual for many errors of the point, before and after the projection."""
    cam, rng = vio.default_cam(), np.random.default_rng(3)
    X = np.array([[6.0, 0.8, 0.5]])
    ps = np.array([[0.0, 0.25 * k, 0.05 * k] for k in range(5)])
    Rs = [lie.exp_so3([0, 0, 0.03 * k]) for k in range(5)]
    dR, dp = rng.normal(0, 2e-3, (5, 3)), rng.normal(0, 0.01, (5, 3))
    seen = np.concatenate([vio.project(cam, Q @ lie.exp_so3(e), p + d, X)[0][0, :2] for Q, p, e, d in zip(Rs, ps, dR, dp)])
    res = lambda P: seen - np.concatenate([vio.project(cam, Q, p, P)[0][0, :2] for Q, p in zip(Rs, ps)])
    Hf = np.array([(res(X - h) - res(X + h)) / 2e-5 for h in 1e-5 * np.eye(3)[:, None]]).T
    P2 = lambda r: vio.nullspace_project(np.zeros((10, 1)), Hf, r)[1]
    pts = [X + e for e in rng.normal(0, 1, (12, 1, 3)) * [0.10, 0.03, 0.03]]
    left, right = np.array([res(P) for P in pts]), np.array([P2(res(P)) for P in pts])
    assert right.shape[1] == 2 * 5 - 3 and np.ptp(right, 0).max() < 0.1 * np.ptp(left, 0).max()      # 2M - 3 rows
    f, ax = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True, gridspec_kw=dict(width_ratios=[10, 7]))
    for a, Y, y0, title in ((ax[0], left, res(X), "residual $r$ of the track, 10 numbers"), (ax[1], right, P2(res(X)), r"$Q_2^\top r$, 7 numbers")):
        k = np.arange(1, Y.shape[1] + 1)
        a.plot(k, Y.T, color=C[0], lw=1.0, alpha=0.55)
        a.plot(k, y0, "o", color=C[1], ms=6, zorder=5)
        a.axhline(0, color=GREY, lw=0.8); a.set_xticks(k); a.set_xlabel("row"); a.set_title(title)
    ax[0].set_ylabel("pixels")
    f.tight_layout()
    R.fig(f, "projected-residual")


def window_consistency():
    """NEES of the sliding window at the last frame of the 64 flights of tools/window_nees.py, against chi-square."""
    d = json.loads((Path(__file__).resolve().parents[2] / "tools" / "window_nees.json").read_text())
    f, ax = plt.subplots(2, 2, figsize=(8.6, 4.8), sharex="col", gridspec_kw=dict(height_ratios=[3.2, 1]))
    for j, (key, dof, name, hi) in enumerate((("pose", 6, "pose, 6 degrees of freedom", 26), ("vel", 3, "velocity, 3 degrees of freedom", 26))):
        x = np.linspace(0, hi, 300)
        ax[0, j].plot(x, chi2.cdf(x, dof), color=REF, lw=2, label=r"$\chi^2$, an honest covariance")
        lo, up = consistency.band(d["flights"], dof, 0.995)
        ax[1, j].axvspan(lo, up, color="#d9d9d9", lw=0)
        for k, (arm, c, ls, m, lab) in enumerate((("plain", C[1], "--", "s", "least squares"), ("huber", C[0], "-", "o", "Huber weights, the default"))):
            v = np.sort(d["nees"][arm][key])
            assert len(v) == 64
            ax[0, j].step(np.r_[0, v, max(hi, v[-1])], np.r_[0, np.arange(1, 65), 64] / 64, where="post", color=c, ls=ls, label=lab)
            ax[1, j].plot(v.mean(), k, m, color=c, ms=7)
        ax[0, j].set_xlim(0, hi); ax[0, j].set_ylim(0, 1.02); ax[0, j].set_title(name)
        ax[1, j].set_ylim(1.7, -0.7); ax[1, j].set_yticks([0, 1], ["least squares", "Huber"] if j == 0 else ["", ""]); ax[1, j].grid(axis="y", visible=False)
        ax[1, j].set_xlabel("NEES")
    m = np.mean(d["nees"]["plain"]["pose"]), np.mean(d["nees"]["plain"]["vel"])
    assert np.allclose(m, (6.83, 5.76), atol=0.005)                 # the means in the ledger's entry
    ax[0, 0].set_ylabel("share of flights below"); ax[1, 0].set_ylabel("mean")
    ax[0, 1].legend(loc="lower right")
    f.align_ylabels(ax[:, 0]); f.tight_layout()
    R.fig(f, "window-consistency")


for draw in (who_sees_what, scale_from_the_bend, projected_residual, window_consistency):
    draw()
