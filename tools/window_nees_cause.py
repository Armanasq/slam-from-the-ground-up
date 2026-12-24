"""Why is the sliding window's velocity overconfident without Huber weights (window_nees.py, C1)? One change at a time, on the
same 64 flights. Diagnosis after that result, no check reads it. Usage: python tools/window_nees_cause.py"""
import multiprocessing as mp

import numpy as np

from slamkit import consistency as cs, vio
from slamkit.lie import exp_so3, log_so3
from window_nees import SD

#        iterations, scale of the simulated and the assumed noise, keyframes in the window, seconds, smallest disparity (px)
ARMS = {"as tested": (4, 1.0, 10, 15.0, 3.0), "20 iterations": (20, 1.0, 10, 15.0, 3.0), "a tenth of the noise": (4, 0.1, 10, 15.0, 3.0),
        "5 s": (4, 1.0, 10, 5.0, 3.0), "5 s, nothing marginalised": (4, 1.0, 99, 5.0, 3.0), "disparity over 10 px": (4, 1.0, 10, 15.0, 10.0)}


def flight(job):
    seed, iters, s, n_win, T, min_disp = job
    noise = vio.Noise(*(s * np.array(vio.Noise())))
    sim = vio.simulate(T, seed=seed, noise=noise, sigma_px=s)
    xt, e = vio.sim_state(sim, 0), np.random.default_rng(seed).normal(0, s * SD)
    x0 = vio.State(xt.R @ exp_so3(-e[:3]), xt.p - e[3:6], xt.v - e[6:9], xt.bg - e[9:12], xt.ba - e[12:15])
    w = vio.Window(sim.cam, noise, n_win=n_win, huber=1e9, iters=iters, min_disp=min_disp)
    for i, (f, ids, z) in enumerate(sim.frames):
        pim = None if i == 0 else vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[i - 1][0]], sim.t[f], w.X[-1].bg, w.X[-1].ba, noise)
        w.add(sim.t[f], ids, z, pim, x0 if i == 0 else None)
        if i == 0:
            w.set_prior(s * SD)
    x, P = w.X[-1], w.covariance()
    return cs.nees(np.r_[log_so3(x.R.T @ sim.R[f]), sim.p[f] - x.p], P[:6, :6]), cs.nees(sim.v[f] - x.v, P[6:9, 6:9])


if __name__ == "__main__":
    print("99.5 % band of the mean: pose {:.2f} to {:.2f}, velocity {:.2f} to {:.2f}".format(*cs.band(64, 6, 0.995), *cs.band(64, 3, 0.995)))
    with mp.get_context("fork").Pool(8) as pool:
        for name, arm in ARMS.items():
            pose, vel = np.array(pool.map(flight, [(s, *arm) for s in range(900, 964)], chunksize=1)).T
            print(f"{name:26} pose {pose.mean():8.2f}  velocity {vel.mean():7.2f}, median {np.median(vel):.2f}, largest {vel.max():.0f}", flush=True)
