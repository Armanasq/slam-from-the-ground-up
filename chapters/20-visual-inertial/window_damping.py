"""What one landmark does to a sliding window whose damping forgets the landmarks (@sec-vio-window-stuck).
Usage: python chapters/20-visual-inertial/window_damping.py [smoke]

The 64 simulated flights of tools/window_nees.py (seeds 900 on) and 64 others (2000 on), 15 s, least squares, each solved twice:
with the damping on the keyframes' states only, as slamfoundry.vio.Window had it until 2026-12-24, and on the landmarks too. A third
pair of arms marginalises nothing (5 s). The criteria and the search for the cause are in tools/window_fej.py; this script measures again what
the chapter quotes. A solve counts as stuck when a full step still promises to lower the cost by more than 1.
smoke: 8 flights of 5 s at a tenth of the noise. Nothing gets stuck, so both solvers have to agree (to 1 micrometre)."""
import json
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "tools")]
import numpy as np
from _common import diagnostic
from slamfoundry import consistency as cs, vio
from slamfoundry.lie import exp_so3, log_so3
from window_nees import SD

REDUCED = vio.Window._reduced, vio._Flat._reduced


def flight(job):
    seed, both, s, T, n_win = job
    for c, f in zip((vio.Window, vio._Flat), REDUCED):
        c._reduced = f if both else lambda w, lam=0.0, f=f: f(w)
    noise = vio.Noise(*(s * np.array(vio.Noise())))
    sim = vio.simulate(T, seed=seed, noise=noise, sigma_px=s)
    xt, e = vio.sim_state(sim, 0), np.random.default_rng(seed).normal(0, s * SD)
    x0 = vio.State(xt.R @ exp_so3(-e[:3]), xt.p - e[3:6], xt.v - e[6:9], xt.bg - e[9:12], xt.ba - e[12:15])
    w = vio.Window(sim.cam, noise, n_win=n_win, huber=1e9, fej=False)       # the window of that day: first estimates came on 2026-12-28
    left, pos = [], []
    marginalize = w.marginalize

    def look():
        S, b, _, _ = w._reduced()
        left.append(0.5 * b @ np.linalg.solve(S + 1e-9 * np.eye(len(S)), b))
    w.marginalize = lambda: (look(), marginalize())                 # after the solve, before the keyframe leaves
    for i, (f, ids, z) in enumerate(sim.frames):
        pim = None if i == 0 else vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[i - 1][0]], sim.t[f], w.X[-1].bg, w.X[-1].ba, noise)
        w.add(sim.t[f], ids, z, pim, x0 if i == 0 else None)
        if i == 0:
            w.set_prior(s * SD)
        pos.append(np.linalg.norm(w.X[-1].p - sim.p[f]))
    x, P = w.X[-1], w.covariance()
    return (float(cs.nees(np.r_[log_so3(x.R.T @ sim.R[f]), sim.p[f] - x.p], P[:6, :6])), float(cs.nees(sim.v[f] - x.v, P[6:9, 6:9])),
            1000 * float(np.sqrt(np.mean(np.square(pos)))), int(np.sum(np.array(left) > 1)), len(left))


def run(seeds, both, s=1.0, T=15.0, n_win=10):
    with mp.get_context("fork").Pool(16) as P:
        r = np.array(P.map(flight, [(k, both, s, T, n_win) for k in seeds], chunksize=1))
    q = dict(pose=r[:, 0], vel=r[:, 1], rms=r[:, 2], stuck=int(r[:, 3].sum()), solves=int(r[:, 4].sum()))
    print(f"seeds {seeds[0]} on, damping on {'states and landmarks' if both else 'states only         '}, {n_win} keyframes: pose NEES {q['pose'].mean():.2f}, "
          f"velocity {q['vel'].mean():.2f}, largest {q['vel'].max():.0f}, position {q['rms'].mean():.1f} mm, stuck {q['stuck']} of {q['solves']}", flush=True)
    return q


if "smoke" in sys.argv:
    a, b = (run(range(900, 908), k, s=0.1, T=5.0) for k in (False, True))
    ok = a["stuck"] == b["stuck"] == 0 and np.abs(a["rms"] - b["rms"]).max() < 1e-3
    print("smoke", "PASS" if ok else "FAIL", f"largest difference {np.abs(a['rms'] - b['rms']).max():.1e} mm")
    sys.exit(not ok)

v, out = {}, {}
for name, seeds, kw in (("a", range(900, 964), {}), ("b", range(2000, 2064), {}), ("w", range(900, 964), dict(T=5.0, n_win=99))):
    for arm in ("states", "both"):
        q = run(seeds, arm == "both", **kw)
        out[f"{name}_{arm}"] = {k: np.round(q[k], 3).tolist() for k in ("pose", "vel")}
        v |= {f"wd_{name}_{arm}_pose": f"{q['pose'].mean():.2f}", f"wd_{name}_{arm}_vel": f"{q['vel'].mean():.2f}", f"wd_{name}_{arm}_max": f"{q['vel'].max():.0f}",
              f"wd_{name}_{arm}_mm": f"{q['rms'].mean():.1f}", f"wd_{name}_{arm}_stuck": str(q["stuck"])}
        if name != "w":
            v["wd_solves"] = str(q["solves"])
for d, n in ((6, "pose"), (3, "vel")):
    lo, hi = cs.band(64, d, 0.995)
    v |= {f"wd_{n}_lo": f"{lo:.2f}", f"wd_{n}_hi": f"{hi:.2f}"}
(HERE / "data").mkdir(exist_ok=True)
(HERE / "data" / "window-damping.json").write_text(json.dumps(out) + "\n")
diagnostic(__file__, v)
