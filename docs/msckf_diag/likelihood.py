"""Can the accelerometer noise of a flight be found from the filter's own innovations, without ground truth?

    python likelihood.py smoke | sim | width | width2 | ratio | real_smoke | real | fresh

The log-likelihood of a flight is summed over every feature the filter tries, so that all noise settings explain the
same data although the gate rejects different features. In a frame, with P the covariance before the update:
  accepted features, stacked          log N(r; 0, H P H^T + I)
  each rejected one, given the others the larger of log N(r - H dx; 0, H P+ H^T + I) and log(0.05 N(r; 0, (10 px)^2 I))
dx and P+ belong to the update with the accepted features, so without the outlier term the sum is the joint density of
all features by the chain rule. The outlier density is the same for every setting. (r and H are in units of the pixel
sigma; dividing by it adds -n log sigma.)

Criteria, written before the first run (2026-12-24). a is the accelerometer's white-noise density over the sheet's.
  L0 (a) collecting the sum leaves the states of vio.run_msckf unchanged, bit for bit; (b) chain rule: accepting all
     features, or treating a third of them as "rejected" with the outlier term off, gives the same sum to 1e-6
  L1 simulation, true a = 10, 12 flights of 60 s: the mean of log(found / true) is within 3 standard errors of 0 or
     below 0.1 in size, and every flight is found within a factor 1.5
  L2 the same with true a = 1: found within a factor 1.5 of 1 on every flight. It must not ask for noise that is not there
  Stop if L1 or L2 fails: then the method is not good enough where its model is exactly right.
Real flights, only if both pass; no ground truth enters the fit. Velocity NEES as in diag.score (3 is right, "se3"):
  R1 on each of the five flights of the diagnosis the maximum lies inside the grid, and the NEES there is at least 10
     times below the sheet's
  R2 the five values agree within a factor 3 (largest over smallest)
  R3 V2_03, never used here before: with the geometric mean of the five, its NEES is at least 10 times below the
     sheet's and between 1.5 and 6
Outcome: L0, L1, R1 and R2 pass, L2 and R3 fail. The author waived the stop after L2 on 2026-12-24 (docs/msckf-diagnosis.md, steps 10 to 12).
Answerability: on real flights the sheet's NEES is 58 to 186 and 23 samples detect a factor 1.61, so R1 and R3 can
fail and can pass. If a maximum lies at the edge of the grid or R2 fails, the method is reported as not usable for this.
"""
import sys
from multiprocessing import get_context

from diag import *

GRID = np.array([1, 2, 4, 7, 10, 14, 20, 40.0])
OUT_SD, EPS = 10.0, 0.05                                         # outliers: pixels, and their share
L2PI = np.log(2 * np.pi)
SD = np.r_[np.full(6, 1e-3), np.full(3, 1e-2), np.full(3, 1e-3), np.full(3, 1e-2)]


def logn(r, S):
    c = np.linalg.cholesky(S)
    return -0.5 * (len(r) * L2PI + np.sum(np.linalg.solve(c, r) ** 2)) - np.log(np.diag(c)).sum()


class Scored(vio.Filter):
    """vio.Filter that adds up the log-likelihood of its innovations. split: for the test of the chain rule."""
    ll, n_acc, n_rej, n_out, split = 0.0, 0, 0, 0, False

    def _feature_rows(self, obs, keep_meas):
        out = super()._feature_rows(obs, keep_meas)
        if out is not None:
            self.rows.append(out[:2])
        return out

    def camera(self, frame, ids, z, keep_meas=False):
        self.rows = []
        super().camera(frame, ids, z, keep_meas)
        P = self.P_frame                                         # with the new clone, before the update
        ok = [r @ np.linalg.solve(H @ P @ H.T + np.eye(len(r)), r) <= vio._chi2_ppf(self.chi2_p, len(r)) for H, r in self.rows]
        if self.split:
            ok = [i % 3 != 0 for i in range(len(ok))]
        A = [q for q, k in zip(self.rows, ok) if k]
        dx, P1 = np.zeros(len(P)), P
        if A:
            H, r = np.concatenate([q[0] for q in A]), np.concatenate([q[1] for q in A])
            S = H @ P @ H.T + np.eye(len(r))
            K = np.linalg.solve(S, H @ P).T
            self.ll += logn(r, S)
            dx, P1 = K @ r, P - K @ H @ P
        B = [q for q, k in zip(self.rows, ok) if not k]
        if self.split and B:                                     # one stack, no outliers: the exact chain rule
            B = [(np.concatenate([q[0] for q in B]), np.concatenate([q[1] for q in B]))]
        for H, r in B:
            inl = logn(r - H @ dx, H @ P1 @ H.T + np.eye(len(r)))
            s = OUT_SD / self.cam.sigma
            out = np.log(EPS) - 0.5 * (len(r) * (L2PI + 2 * np.log(s)) + r @ r / s**2)
            self.ll += inl if self.split else max(inl, out)
            self.n_out += out > inl
        self.ll -= np.log(self.cam.sigma) * sum(len(r) for _, r in self.rows)
        self.n_acc += len(A); self.n_rej += len(ok) - len(A)

    def clone(self, frame):
        super().clone(frame)
        self.P_frame = self.P.copy()


def fly(tracks, cam, x0, P0, imu, a, split=False, chi2_p=0.95):
    f = Scored(x0, P0, vio.Noise()._replace(a=a * vio.Noise().a), cam, 10, True, chi2_p=chi2_p)
    f.split = split
    ts, xs, Ps = [], [], []
    for n_, (t, ids, z) in enumerate(tracks):
        for s in vio.imu_steps(*imu, ts[-1], t) if ts else ():
            f.propagate_interval(*s)
        f.camera(n_, ids, z)
        ts.append(t); xs.append(f.state()); Ps.append(f.P[:15, :15].copy())
    return np.array(ts), xs, np.array(Ps), f


def sim_flight(seed, a, T=60.0):
    s = vio.simulate(T, seed=seed, noise=vio.Noise()._replace(a=a * vio.Noise().a))
    e, x = np.random.default_rng(seed).normal(0, SD), vio.sim_state(s, 0)
    x0 = vio.State(exp_so3(-e[:3]) @ x.R, x.p - e[3:6], x.v - e[6:9], x.bg - e[9:12], x.ba - e[12:15])
    return [(k * s.dt, i, z) for k, i, z in s.frames], s.cam, x0, np.diag(SD**2), (s.t, s.gyro, s.acc)


def sim_job(q):
    seed, true, a = q
    f = fly(*sim_flight(seed, true), a)[3]
    return f.ll, f.n_acc, f.n_rej, f.n_out


def peak(g, ll):
    """The maximum of ll over log g: a parabola through the best grid point and its neighbours. nan at an edge."""
    i = int(np.argmax(ll))
    if i in (0, len(g) - 1):
        return np.nan
    c = np.polyfit(np.log(g[i - 1:i + 2]), ll[i - 1:i + 2], 2)
    return float(np.exp(-c[1] / (2 * c[0])))


def smoke():
    d = sim_flight(990, 10, 10.0)
    ts, xs, Ps, f = fly(*d, 10)
    ref = vio.run_msckf(*d, vio.Noise()._replace(a=2e-2), fej=True)
    same = all(np.array_equal(p, q) for x, y in zip(xs, ref[1]) for p, q in zip(x, y))
    a, b = (fly(*d, 10, split=s, chi2_p=1.0)[3].ll for s in (False, True))
    print(f"L0a {'PASS' if same else 'FAIL'} states equal; L0b {'PASS' if abs(a - b) < 1e-6 else 'FAIL'} {a:.6f} {b:.6f}")
    print("accepted, rejected, of these outliers", f.n_acc, f.n_rej, f.n_out)
    with get_context("fork").Pool(8) as P:
        print("ll - max over a =", GRID, np.round((x := np.array([q[0] for q in P.map(sim_job, [(990, 10, g) for g in GRID])])) - x.max(), 1), "found", peak(GRID, x))


def sim():
    G = {10: GRID[2:], 1: np.array([0.25, 0.5, 1, 2, 4])}
    J = [(9100 + s, t, a) for t in G for s in range(12) for a in G[t]]
    with get_context("fork").Pool(14) as P:
        r = P.map(sim_job, J, chunksize=1)
    for t, g in G.items():
        L = np.array([q[0] for q, j in zip(r, J) if j[1] == t]).reshape(12, len(g))
        e = np.log([peak(g, l) / t for l in L]); se = e.std(ddof=1) / 12**0.5
        ok = np.abs(e).max() < np.log(1.5) and (t == 1 or abs(e.mean()) < max(0.1, 3 * se))
        rej = np.array([q[2] / (q[1] + q[2]) for q, j in zip(r, J) if j[1] == t and j[2] == t])
        print(f"{'L1' if t == 10 else 'L2'} {'PASS' if ok else 'FAIL'} true {t}: found / true {np.exp(e).round(2)}, mean log {e.mean():.3f} +- {se:.3f}, "
              f"rejected at the true noise {rej.mean():.3f}", flush=True)


def width(first=9100, n=12, truths=(1, 10)):
    """Why L2 fails. Written before running: if a flight holds too little about a noise this small, the likelihood's own
    width, sd = (-d2 ll / d(log a)2)^-1/2 at the maximum, predicts the scatter: the RMS of log(found / true) / sd over
    12 flights lies in [0.61, 1.39] (95 %). A larger one means that the method is at fault. L1's flights are the control.
    Result: 1.40 at a = 1, just outside, and 1.22 at a = 10. Repeat, declared before running: 36 new flights at a = 1
    (`width2`, seeds 9200 to 9235), interval [0.77, 1.23]. Its outcome decides, and there is no third run.
    Result: 1.40, outside. The width does not explain the scatter."""
    for t in truths:
        g = np.array([0.25, 0.5, 1, 2, 4]) if t == 1 else np.array([4, 7, 10, 14, 20.0])
        J = [(first + s, t, a) for s in range(n) for a in g]
        with get_context("fork").Pool(14) as P:
            L = np.array([q[0] for q in P.map(sim_job, J, chunksize=1)]).reshape(n, len(g))
        x, sd = [], []
        for l in L:
            i = int(np.clip(np.argmax(l), 1, len(g) - 2))
            c = np.polyfit(np.log(g[i - 1:i + 2]), l[i - 1:i + 2], 2)
            x.append(-c[1] / (2 * c[0]) - np.log(t)); sd.append((-2 * c[0]) ** -0.5)
        z = np.array(x) / sd
        print(f"true {t}: sd from the width {np.mean(sd):.3f}, scatter found {np.std(x, ddof=1):.3f}, mean {np.mean(x):.3f}, "
              f"RMS of error / sd {np.sqrt(np.mean(z**2)):.2f}, at the edge of the grid {sum(np.argmax(l) in (0, len(g) - 1) for l in L)}\n"
              f"  errors {np.round(x, 2).tolist()}\n  sd {np.round(sd, 2).tolist()}", flush=True)


def climb(seed, g=(-2.5, 1.0)):
    """The maximum over log a for a flight with true a = 1, searched and not interpolated, and ll there less ll at a = 1."""
    from scipy.optimize import minimize_scalar
    d = sim_flight(seed, 1)
    at = lambda x: fly(*d, float(np.exp(x)))[3].ll
    m = minimize_scalar(lambda x: -at(x), bounds=g, method="bounded", options=dict(xatol=0.05, maxiter=9))
    return m.x, max(-m.fun - at(0.0), 0.0), m.nfev


def ratio():
    """Another suspect for L2 and `width`: `peak` puts a parabola through three points a factor 2 apart, and the curve at
    a = 1 is lopsided (flights found too high have a width of 0.13, the others 0.3 to 0.9). Written before running, on
    the 36 flights of `width2`: with the maximum searched, 2 (ll_max - ll_true) follows chi-square with one degree of
    freedom if the likelihood is sound, so its mean lies in [0.59, 1.51] (95 %). Outside: the likelihood itself is at
    fault. Either way L2 stays failed."""
    with get_context("fork").Pool(14) as P:
        r = np.array(P.map(climb, range(9200, 9236), chunksize=1))
    print(f"mean of 2 (ll_max - ll_true) {2 * r[:, 1].mean():.2f}, largest {2 * r[:, 1].max():.1f}, above 3.84 {np.sum(2 * r[:, 1] > 3.84)} of 36 "
          f"(1.8 expected)\nlog(found / true): mean {r[:, 0].mean():.3f}, scatter {r[:, 0].std(ddof=1):.3f}\n{np.sort(r[:, 0]).round(2).tolist()}")


FIVE = ("V2_01_easy", "V2_02_medium", "V1_01_easy", "MH_01_easy", "MH_03_medium")
KEEP = CACHE / "likelihood.json"                                 # one entry per flight and a


def real_job(q):
    s, a = q
    fe, imu = frontend(s), datasets.euroc_imu(s)
    cam = vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0)
    ts, xs, Ps, f = fly(fe["tracks"], cam, init(fe, imu), np.diag(SIG_EU**2), imu, a)
    r = score(s, ts, xs, Ps)
    return dict(seq=s, a=float(a), ll=float(f.ll), ate=r["ate_se3"], nees=r["nees_se3"], nees32=r["nees_ch32"], speed=r["nees_speed"],
                n=r["n_samp"], rej=f.n_rej / (f.n_acc + f.n_rej), out=f.n_out / (f.n_acc + f.n_rej))


def fly_all(J):
    """Runs the (flight, a) of J that are not stored yet; returns all stored ones."""
    D = json.loads(KEEP.read_text()) if KEEP.exists() else []
    J = [q for q in J if not any(d["seq"] == q[0] and abs(d["a"] - q[1]) < 1e-9 for d in D)]
    with get_context("fork").Pool(12) as P:
        for d in P.imap_unordered(real_job, J, chunksize=1):
            D.append(d)
            KEEP.write_text(json.dumps(D))
    return D


def table(D, s):
    d = sorted((q for q in D if q["seq"] == s), key=lambda q: q["a"])
    m = max(q["ll"] for q in d)
    print(s)
    for q in d:
        print(f"  a {q['a']:6.2f}  ll - max {q['ll'] - m:9.1f}  velocity NEES {q['nees']:7.2f} (speed {q['speed']:.2f})  ATE {q['ate']:.1f} mm  rejected {q['rej']:.3f}, outliers {q['out']:.3f}")
    return d


def real_smoke():
    D = fly_all([("V2_01_easy", 1.0), ("V2_01_easy", 10.0)])
    d = {q["a"]: q for q in D if q["seq"] == "V2_01_easy"}
    ok = d[1]["ate"] == 174.0 and abs(d[1]["nees32"] - 139.27) < 0.02 and d[10]["ate"] == 46.4 and abs(d[10]["nees"] - 2.22) < 0.02
    print("real smoke", "PASS" if ok else "FAIL", "V2_01 against the published 174.0 mm, 139.27 and the recorded 46.4 mm, 2.22"); table(D, "V2_01_easy")


def real():
    """R1 and R2. The stop after L2's failure was waived by the author on 2026-12-24; L2 stays failed."""
    D = fly_all([(s, a) for s in FIVE for a in GRID])
    fit = {}
    for s in FIVE:
        d = [q for q in table(D, s) if q["a"] in GRID]
        fit[s] = peak(GRID, np.array([q["ll"] for q in d]))
    D = fly_all([(s, a) for s, a in fit.items() if np.isfinite(a)])
    ok = True
    for s, a in fit.items():
        base = next(q for q in D if q["seq"] == s and q["a"] == 1)
        q = next((q for q in D if q["seq"] == s and abs(q["a"] - a) < 1e-9), None)
        good = q is not None and q["nees"] <= base["nees"] / 10
        ok &= good
        print(f"R1 {'PASS' if good else 'FAIL'} {s}: a = {a:.2f}, velocity NEES {base['nees']:.1f} -> {q['nees'] if q else float('nan'):.2f}, "
              f"ATE {base['ate']:.1f} -> {q['ate'] if q else float('nan'):.1f} mm, band {np.round(cs.band(base['n'], 3), 2)}")
    v = np.array(list(fit.values()))
    print(f"R1 {'PASS' if ok else 'FAIL'}; R2 {'PASS' if np.isfinite(v).all() and v.max() / v.min() <= 3 else 'FAIL'} largest over smallest {v.max() / v.min():.2f}, "
          f"geometric mean {np.exp(np.log(v).mean()):.3f}")
    return float(np.exp(np.log(v).mean()))


def fresh():
    """R3 on V2_03, with the geometric mean of the five; its own likelihood is run afterwards and only reported."""
    a, s = real(), "V2_03_difficult"
    D = fly_all([(s, 1.0), (s, a)])
    b, q = (next(q for q in D if q["seq"] == s and abs(q["a"] - x) < 1e-9) for x in (1.0, a))
    print(f"R3 {'PASS' if q['nees'] <= b['nees'] / 10 and 1.5 <= q['nees'] <= 6 else 'FAIL'} {s}: a = {a:.2f}, velocity NEES {b['nees']:.1f} -> {q['nees']:.2f}, "
          f"ATE {b['ate']:.1f} -> {q['ate']:.1f} mm")


if __name__ == "__main__":
    dict(smoke=smoke, sim=sim, width=width, width2=lambda: width(9200, 36, (1,)), ratio=ratio, real_smoke=real_smoke, real=real, fresh=fresh)[sys.argv[1]]()
