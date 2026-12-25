"""Why the linear prediction of wrong_noise.py misses the corner sq = 4, sr = 1/4 (its check N1, failed).

Suspected: the prediction is linear, and this filter follows its measurements so closely that its Jacobians are taken
at a poor estimate. Written before running: (a) with every sigma divided by 10, the same draws and the same wrong
ratios, the mean NEES lies inside the predicted interval; if not, the cause is another one. (b) With the full noise
and the Jacobians at the true state, the NEES falls most of the way back to the interval.
"""
from multiprocessing import Pool
import numpy as np
import wrong_noise as w
from slamfoundry import assoc, filters

Q = (4.0, 0.25)


def drive(r, c):
    return assoc.simulate(w.L, n_steps=235, steps_per_loop=188, sig_u=(0.02 * c, 0.01 * c, 0.1 * c),
                          sig_z=(0.1 * c, 1.0 * c), p0_sig=1e-3 * c, seed=w.SEED + r)


def one(task):
    r, c, ideal = task
    sim = drive(r, c)
    e = assoc.run_ekf(w.told(sim, *Q), ideal=ideal)
    err = e["mu"][:3] - sim["x"][-1]
    err[2] = assoc.wrap(err[2])
    return float(filters.nees(err, e["P"][:3, :3]))


if __name__ == "__main__":
    with Pool(12) as pool:
        for name, c, ideal in (("full noise, EKF", 1.0, False), ("noise / 10, EKF", 0.1, False),
                               ("full noise, Jacobians at the truth", 1.0, True)):
            P, C, _ = w.predict_errors(drive(0, c), *Q)
            lo, hi = w.interval(P, C, 50, 0.05 / 25)
            v = np.array(pool.map(one, [(r, c, ideal) for r in range(50)]))
            print(f"{name:36s} mean NEES {v.mean():6.2f}  median {np.median(v):6.2f}  largest {np.sort(v)[-3:].round(0)}"
                  f"  predicted {np.trace(np.linalg.solve(P, C)):.2f}, interval {lo:.2f} to {hi:.2f}")
