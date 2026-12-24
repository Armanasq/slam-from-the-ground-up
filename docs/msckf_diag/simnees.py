"""Step 1. 32 simulated flights of 60 s (seeds 700 to 731, not used by chapters 20 or 32), initial error drawn from P0.
Known answer: mean NEES = d. Prints the band and the smallest detectable variance factor first."""
import sys
from multiprocessing import get_context
from diag import *
SD = np.r_[np.full(6, 1e-3), np.full(3, 1e-2), np.full(3, 1e-3), np.full(3, 1e-2)]


def one(a):
    seed, big = a
    sd = SIG_EU if big else SD
    sim = vio.simulate(60.0, seed=seed); e0 = np.random.default_rng(seed).normal(0, sd); xt = vio.sim_state(sim, 0)
    x0 = vio.State(exp_so3(-e0[:3]) @ xt.R, xt.p - e0[3:6], xt.v - e0[6:9], xt.bg - e0[9:12], xt.ba - e0[12:15])
    ts, xs, Ps, _, nis = run([(k * sim.dt, i, z) for k, i, z in sim.frames], sim.cam, x0, np.diag(sd ** 2),
                             (sim.t, sim.gyro, sim.acc))
    ks = [f[0] for f in sim.frames]
    ev_ = np.array([sim.v[k] - x.v for k, x in zip(ks, xs)])
    ep = np.array([np.r_[log_so3(sim.R[k] @ x.R.T), sim.p[k] - x.p] for k, x in zip(ks, xs)])
    return cs.nees(ev_, Ps[:, 6:9, 6:9]), cs.nees(ep, Ps[:, :6, :6]), nis[:, 1].sum() / nis[:, 2].sum(), \
        np.mean(nis[:, 1] > chi2.ppf(.95, nis[:, 2])), 1e3 * np.sqrt((ev_ ** 2).mean())


if __name__ == "__main__":
    n = 32
    for d in (3, 6):
        print("d", d, "band", np.round(cs.band(n, d), 2), "mde", np.round(cs.mde(n, d), 2))
    with get_context("fork").Pool(6) as P:
        for big in (False, True):
            r = P.map(one, [(700 + s, big) for s in range(n)], chunksize=1)
            print("start sigma", "chapter 20 EuRoC" if big else "chapter 20 simulation", "velocity NEES at 20, 40, 60 s",
                  np.round(np.mean([[x[0][k] for k in (200, 400, -1)] for x in r], 0), 2), "pose",
                  np.round(np.mean([[x[1][k] for k in (200, 400, -1)] for x in r], 0), 2), "NIS/dof",
                  round(np.mean([x[2] for x in r]), 3), "gated", round(np.mean([x[3] for x in r]), 3), "v err mm/s",
                  round(np.mean([x[4] for x in r]), 1), flush=True)
