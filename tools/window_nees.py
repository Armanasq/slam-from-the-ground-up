"""Is the covariance of the sliding window (slamfoundry.vio.Window, chapter 20) honest? Its NEES on simulated flights.
Usage: python tools/window_nees.py [--smoke]

Written before the first run (2026-12-24). Simulator of chapter 20, 15 s, 10 Hz keyframes, window of 10, so 141 keyframes are
marginalised. The start is drawn from the prior, chapter 20's P0. Scored once per flight, at the newest keyframe of the last
frame: pose (6 dof) and velocity (3 dof), truth minus estimate against Window.covariance().
What it can see: with 64 flights and a 99.5 % band per quantity (99 % for both), a variance wrong by the factor the script
prints is found with 80 % power. A smaller error stays unseen.
  K1  known answer: every noise the window assumes halved, prior included, without Huber: the estimate stays and the
      covariance is a quarter, so each flight's NEES is 4 times as large (to 1 %)
  K2  Window.covariance equals the block of the inverse of the full normal equations, landmarks included (to 1e-6 relative).
      The first smoke failed this with 2.1e-6: the ridge that steadies the landmarks' elimination was in it. The method now
      eliminates them exactly; the limit is unchanged
  C1  huber = 1e9, never reached (inf would compute inf - inf), so the model is the simulator's: mean pose and velocity NEES inside the band
  C2  huber = 1.5, the default: the pixel noise is Gaussian, so weights below 1 only discard information the covariance also
      leaves out. Theory (M-estimator of an isotropic 3-vector): the errors' variance is q = B E[w] / A^2 of the claimed one,
      with A = E[psi'], B = E[psi^2] / 3. The IMU and the prior are not reweighted, so the mean NEES per dof divided by
      C1's has to lie between q and 1, up to the paired 99 % interval of the 64 flights
  F1  written 2026-12-28, before its run: first estimates (Window(fej=True)), 30 s, without Huber: mean pose and velocity NEES inside the same bands, pose 4.86 to
      7.29 and velocity 2.21 to 3.93. The same flights without them are printed beside it. NEES cannot show the fault that first estimates
      cure, information gained along global position and yaw, because this start is known to 1 mrad and 1 mm: tests/test_first_estimates.py does.
      Result: pose 5.41 and velocity 2.93 with first estimates, 5.42 and 2.93 without
Smoke: 4 flights of 3 s; K1 and K2 must pass, C1 and C2 are printed only."""
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi

from slamfoundry import consistency as cs, vio
from slamfoundry.lie import exp_so3, log_so3

SMOKE = "--smoke" in sys.argv
N, T = (4, 3.0) if SMOKE else (64, 15.0)
SEEDS = range(900, 900 + N)
SD = np.r_[np.full(3, 1e-3), np.full(3, 1e-3), np.full(3, 1e-2), np.full(3, 1e-3), np.full(3, 1e-2)]
ARMS = {"plain": (1e9, 1.0, T, False), "half": (1e9, 0.5, T, False), "huber": (1.5, 1.0, T, False),
        "long": (1e9, 1.0, 2 * T, False), "first": (1e9, 1.0, 2 * T, True)}  # Huber's k, scale of the assumed noise, seconds, first estimates


def dense(w):
    """The newest keyframe's block of the inverse of the whole system, landmarks not eliminated."""
    Hcc, _, Hll, _, Hcl, _, _ = w._system(at=w._first() if w.fej else None)
    n = len(Hcc)
    H = np.zeros((n + 3 * len(Hll),) * 2)
    H[:n, :n], H[:n, n:], H[n:, :n] = Hcc, Hcl, Hcl.T
    for i, h in enumerate(Hll):
        H[n + 3 * i:n + 3 * i + 3, n + 3 * i:n + 3 * i + 3] = h
    return np.linalg.inv(H)[n - 15:n, n - 15:n]


def flight(job):
    seed, arm = job
    k, s, seconds, fej = ARMS[arm]
    sim = vio.simulate(seconds, seed=seed)
    xt = vio.sim_state(sim, 0)
    e = np.random.default_rng(seed).normal(0, SD)
    x0 = vio.State(xt.R @ exp_so3(-e[:3]), xt.p - e[3:6], xt.v - e[6:9], xt.bg - e[9:12], xt.ba - e[12:15])
    noise = vio.Noise(*(s * np.array(vio.Noise())))
    w = vio.Window(sim.cam._replace(sigma=s * sim.cam.sigma), noise, huber=k, fej=fej)
    for i, (f, ids, z) in enumerate(sim.frames):
        pim = None if i == 0 else vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[i - 1][0]], sim.t[f], w.X[-1].bg, w.X[-1].ba, noise)
        w.add(sim.t[f], ids, z, pim, x0 if i == 0 else None)
        if i == 0:
            w.set_prior(s * SD)
    x, P, D = w.X[-1], w.covariance(), dense(w)
    pose = np.r_[log_so3(x.R.T @ sim.R[f]), sim.p[f] - x.p]
    return dict(pose=float(cs.nees(pose, P[:6, :6])), vel=float(cs.nees(sim.v[f] - x.v, P[6:9, 6:9])), out=len(w.out),
                dense=float(np.abs(D - P).max() / np.abs(D).max()), singular=w.n_singular)


def huber_ratio(k):
    """q of C2, by quadrature over e = |r|, r a standard normal 3-vector."""
    e = (np.arange(200000) + 0.5) * 1e-4
    f = chi(3).pdf(e) * 1e-4
    w = np.minimum(1, k / e)
    A = (f * np.where(e <= k, 1, 2 * w / 3)).sum()                       # psi = w r: slope 0 along r beyond k, w across it
    return (f * w**2 * e**2).sum() / 3 * (f * w).sum() / A**2


if __name__ == "__main__":
    out, fails = {"smoke": SMOKE, "flights": N}, []

    def check(name, ok, detail, counts=True):
        print(f"{'PASS' if ok else 'FAIL' if counts else 'info'}  {name}: {detail}", flush=True)
        out.setdefault("checks", []).append({"name": name, "pass": bool(ok), "detail": detail})
        if counts and not ok:
            fails.append(name.split()[0])

    q = huber_ratio(1.5)
    out["mde"] = {d: cs.mde(N, d, 0.995) for d in (6, 3)}
    out["q"] = float(q)
    print(f"detectable factors {out['mde']}; theory for Huber q = {q:.3f}", flush=True)
    jobs = [(s, a) for a in ARMS for s in SEEDS]
    with mp.get_context("fork").Pool(int(os.environ.get("SLAM_PROCS", 8))) as pool:
        res = pool.map(flight, jobs, chunksize=1)
    r = {a: [x for x, j in zip(res, jobs) if j[1] == a] for a in ARMS}
    v = {a: {c: np.array([x[c] for x in r[a]]) for c in ("pose", "vel")} for a in ARMS}
    out["nees"] = {a: {c: v[a][c].tolist() for c in v[a]} for a in ARMS}
    print(f"marginalised keyframes {r['plain'][0]['out']}, refused factorisations {sum(x['singular'] for x in res)}")
    rat = np.concatenate([v["half"][c] / v["plain"][c] for c in ("pose", "vel")])
    check("K1 half the noise, four times the NEES", np.abs(rat / 4 - 1).max() < 0.01, f"ratios {rat.min():.4f} to {rat.max():.4f}")
    worst = max(x["dense"] for x in res)
    check("K2 covariance equals the full inverse", worst < 1e-6, f"{worst:.1e}")
    for c, d in (("pose", 6), ("vel", 3)):
        lo, hi = cs.band(N, d, 0.995)
        m = v["plain"][c].mean()
        check(f"C1 {c}", lo <= m <= hi, f"mean NEES {m:.2f}, band {lo:.2f} to {hi:.2f}", not SMOKE)
    for a in ("long", "first"):
        for c, d in (("pose", 6), ("vel", 3)):
            lo, hi = cs.band(N, d, 0.995)
            m = v[a][c].mean()
            check(f"F1 {c}, {ARMS[a][2]:.0f} s, {'first estimates' if a == 'first' else 'without'}", lo <= m <= hi, f"mean NEES {m:.2f}, band {lo:.2f} to {hi:.2f}", a == "first" and not SMOKE)
    rng = np.random.default_rng(0)
    for c in ("pose", "vel"):
        a, b = v["huber"][c], v["plain"][c]
        i = rng.integers(0, N, (4000, N))
        lo, hi = np.percentile(a[i].mean(1) / b[i].mean(1), [0.5, 99.5])
        check(f"C2 {c}", hi >= min(q, 1) and lo <= max(q, 1), f"NEES ratio {a.mean() / b.mean():.3f} ({lo:.3f} to {hi:.3f}), theory between {q:.3f} and 1; mean {a.mean():.2f}", not SMOKE)
    if not SMOKE:
        Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print("open:", fails or "none")
    sys.exit(bool(fails))
