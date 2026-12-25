"""What makes the sliding window's velocity overconfident without Huber weights (window_nees.py, C1: NEES 5.76, band 2.21 to 3.93)?
Usage: python tools/window_fej.py [smoke | cause | damped | fresh]  (cause and fresh: 2 to 5 minutes)

Written before running (2026-12-24). The 64 flights of window_nees.py (cause), then 64 new ones (fresh, seeds 2000 on).
  smoke  the Python window with every hook in place and all switched off equals vio.Window bit for bit (since the fix: the arm damped); a tenth of the noise gives NEES inside both bands with every hook
  oracle marginalise with states and landmarks at their true values, which no filter can. If the velocity stays outside the band, the linearisation of the prior is not the cause and no
         choice of Jacobians cures it
  fej    keep the Jacobians of every state that is in the prior at the value it entered with (first estimates). Cured if both means are inside their bands
  far    no landmarks with a disparity below 10 px, whose depth is far from Gaussian. The cause if both means are inside
Result: oracle, fej and far all stay outside (velocity 5.34, 5.79, 9.41), so the prior's linearisation is not the cause. In the worst flights landmarks were metres off after 11 observations,
with residuals up to 97 px. First suspect, a landmark behind a camera blocks every step: refuted, 0 of 9536 solves had one. But 950 solves took no step and 768 ended with more than 1 of
cost still to gain. The damping of Window.optimize is added to the states only, so a landmark that overshoots makes every try fail, whatever the damping.
  damped the same solver with the damping on the landmarks' blocks too (written before its run). The cause if fewer than 1 % of the solves (768 of 9536 before) end with more than 1 to gain
         and both means are inside
Result: unconverged 768 -> 0 of 9536, velocity 5.76 -> 3.22 and pose 6.83 -> 5.15, both inside. Fresh flights: unconverged 866 -> 0, velocity 5.94 -> 3.22, pose 7.95 -> 6.17, position RMS smaller
by 2.6 mm (99 % interval 0.7 to 4.6). Window.optimize damps the landmarks since; every arm here without `damped` keeps the old damping. chapters/20-visual-inertial/window_damping.py has the
fast version of the comparison.
A cure counts only if it holds on the fresh flights too, and its position error there is not larger (paired, 99 %)."""
import os
import sys
import multiprocessing as mp

os.environ["SLAMFOUNDRY_NATIVE"] = "0"                                 # the hooks are in the Python window
import numpy as np
from scipy.stats import t as t_dist

from slamfoundry import consistency as cs, vio
from slamfoundry.lie import exp_so3, log_so3
from window_nees import SD


def minus(a, b):
    """a [-] b in the error coordinates of the state."""
    return np.r_[log_so3(b.R.T @ a.R), a.p - b.p, a.v - b.v, a.bg - b.bg, a.ba - b.ba]


class Hooked(vio.Window):
    fej, damped, truth = False, False, None                                        # truth: (state at time t, landmark of a track)

    def _at_first(self, f, *a):
        """f(*a) with the states of the prior where they entered it."""
        X, lin = self.X, self.prior[2] if self.prior is not None else []
        self.X = list(lin) + X[len(lin):]
        try:
            return f(*a)
        finally:
            self.X = X

    def _visual(self, kfs, keys):
        a = super()._visual(kfs, keys)
        if not self.fej or a is None:
            return a
        b = self._at_first(super()._visual, kfs, keys)
        seen = a[1].any((1, 2))[:, None, None]                    # a point behind the camera now has no Jacobian
        return a[0], b[1] * seen, b[2] * seen, a[3], a[4]

    def _imu_terms(self, i):
        r, J = super()._imu_terms(i)
        return (r, self._at_first(super()._imu_terms, i)[1]) if self.fej else (r, J)

    def _reduced(self, lam=0.0):
        """Without `damped` as the library had it until this test: no damping on the landmarks' blocks."""
        return super()._reduced(lam if self.damped else 0.0)

    def optimize(self):
        super().optimize()
        S, b, _, _ = super()._reduced()
        self.left.append(0.5 * b @ np.linalg.solve(S + 1e-9 * np.eye(len(S)), b))         # the cost a full step still promises

    def marginalize(self):
        X, L, lin = self.X, self.L, list(self.prior[2]) if self.prior is not None else []
        if self.truth is not None:
            self.X, self.L = [self.truth[0](t) for t in self.t], {k: self.truth[1][tr] for tr, k in self.key.items() if k in L}
            keep = L
            super().marginalize()
            self.X, self.L = X[1:], {k: keep[k] for k in self.L}
            return
        super().marginalize()
        if self.fej:                                                # the gradient at the estimate, moved to the first estimates
            H, g, _ = self.prior
            lin = (lin + X[len(lin):])[1:]
            self.prior = (H, g - H @ np.concatenate([minus(x, l) for x, l in zip(self.X, lin)]), lin)


def flight(job):
    seed, arm, s, T = job
    noise = vio.Noise(*(s * np.array(vio.Noise())))
    sim = vio.simulate(T, seed=seed, noise=noise, sigma_px=s)
    xt, e = vio.sim_state(sim, 0), np.random.default_rng(seed).normal(0, s * SD)
    x0 = vio.State(xt.R @ exp_so3(-e[:3]), xt.p - e[3:6], xt.v - e[6:9], xt.bg - e[9:12], xt.ba - e[12:15])
    w = (vio.Window if arm == "library" else Hooked)(sim.cam, noise, huber=1.5 if "huber" in arm else 1e9, min_disp=10.0 if "far" in arm else 3.0)
    w.fej, w.damped, w.left = "fej" in arm, "damped" in arm, []
    if "oracle" in arm:
        w.truth = (lambda t: vio.sim_state(sim, int(np.argmin(np.abs(sim.t - t)))), sim.L)
    pos = []
    for i, (f, ids, z) in enumerate(sim.frames):
        pim = None if i == 0 else vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[i - 1][0]], sim.t[f], w.X[-1].bg, w.X[-1].ba, noise)
        w.add(sim.t[f], ids, z, pim, x0 if i == 0 else None)
        if i == 0:
            w.set_prior(s * SD)
        pos.append(np.linalg.norm(w.X[-1].p - sim.p[f]))
    x, P = w.X[-1], w.covariance()
    return dict(left=np.array(w.left), pose=float(cs.nees(np.r_[log_so3(x.R.T @ sim.R[f]), sim.p[f] - x.p], P[:6, :6])), vel=float(cs.nees(sim.v[f] - x.v, P[6:9, 6:9])), rms=float(np.sqrt(np.mean(np.square(pos)))),
                sd=np.sqrt(np.diag(P)[:9]), x=np.r_[x.R.ravel(), x.p, x.v])


def run(arms, seeds, s=1.0, T=15.0):
    J = [(k, a, s, T) for a in arms for k in seeds]
    with mp.get_context("fork").Pool(int(os.environ.get("SLAM_PROCS", 20))) as P:
        R = P.map(flight, J, chunksize=1)
    out = {a: R[i * len(seeds):(i + 1) * len(seeds)] for i, a in enumerate(arms)}
    for a in arms:
        n = len(seeds)
        m = {c: np.array([r[c] for r in out[a]]) for c in ("pose", "vel", "rms")}
        b = {c: cs.band(n, d, 0.995) for c, d in (("pose", 6), ("vel", 3))}
        left = np.concatenate([r["left"] for r in out[a]])
        ok = all(b[c][0] <= m[c].mean() <= b[c][1] for c in b)
        print(f"{a:12s} pose NEES {m['pose'].mean():5.2f} ({b['pose'][0]:.2f} to {b['pose'][1]:.2f})  velocity {m['vel'].mean():5.2f} ({b['vel'][0]:.2f} to {b['vel'][1]:.2f}), largest {m['vel'].max():5.1f}  "
              f"{'inside' if ok else 'OUTSIDE'}  position RMS {1000 * m['rms'].mean():.1f} mm  unconverged {(left > 1).sum()} of {len(left)}", flush=True)
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke":
        o = run(["library", "damped"], range(900, 904), T=5.0)
        print("smoke, hooks off:", "PASS" if all(np.array_equal(a["x"], b["x"]) and a["pose"] == b["pose"] for a, b in zip(o["library"], o["damped"])) else "FAIL")
        run(["plain", "fej", "oracle"], range(900, 916), s=0.1, T=5.0)
    if mode == "cause":
        run(["plain", "oracle", "fej", "far"], range(900, 964))
    if mode == "damped":
        run(["plain", "damped"], range(900, 904), s=0.1, T=5.0)       # smoke: converged problems, so the same answer
        run(["damped"], range(900, 964))
    if mode == "fresh":
        o = run(["plain", "damped"], range(2000, 2064))
        d = 1000 * np.array([b["rms"] - a["rms"] for a, b in zip(o["plain"], o["damped"])])
        h = t_dist.ppf(0.995, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        print(f"position RMS, damped minus plain: {d.mean():+.2f} mm, 99 % interval {d.mean() - h:+.2f} to {d.mean() + h:+.2f}")
