"""Chapter 06: EKF-SLAM that is given the wrong noise, and the noise recovered from the innovations.

The filter is told sq times the odometry sigmas and sr times the measurement sigmas; the simulator keeps the true
ones. Heading noise 0.1 deg per step, where the linearisation is known to hold (E1a, E2), association known.

    python wrong_noise.py --plan    the predictions alone: no filter is run on any data
    python wrong_noise.py --smoke   6 runs, end to end
    python wrong_noise.py           50 runs, writes its values and data/wrong-noise.json (about 1 min)

Known answer. For a linear filter with any assumed noise the true error covariance C follows from the gains the filter
computes, C <- (I - KH) C (I - KH)^T + K R K^T with the true R, next to the filter's own P. Taken along the true
path, it predicts mean NEES = tr(P^-1 C), the RMS error and the mean NIS before any data exist.

Criteria, written before the first run on data (2026-12-24). Outcome: N0, N2 and N3 pass. N1 fails at one point of
25, sq = 4 and sr = 1/4; wrong_noise_cause.py finds why.

  N0 (a) with the true noise the recursion gives C = P to 1e-9 relative; (b) Q, R and P0 all scaled by c^2 = 4 leave
     every pose of the filter unchanged to 1e-9 and divide its NEES by 4 to 1e-9 relative
  N1 the mean NEES of the final pose lies, at every point of the grid sq, sr in {1/4, 1/2, 1, 2, 4}, inside the
     interval that the prediction gives for the mean of the runs (weighted chi-square, 95 % for all 25 together)
  N2 noise from one run without ground truth: (sq, sr) that maximise the likelihood of the innovations. Over the
     runs the mean of log sq and of log sr is within 3 standard errors of 0
  N3 the filter run again with the noise it estimated from the same run has a mean NEES inside the band of a
     consistent filter
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import diagnostic
from slamkit import assoc, filters

HERE = Path(__file__).resolve().parent
SMOKE = "--smoke" in sys.argv
N = 6 if SMOKE else 50
S = [0.25, 0.5, 1.0, 2.0, 4.0]
L = assoc.make_world()[0]
SEED = 90000


def drive(seed):
    return assoc.simulate(L, n_steps=235, steps_per_loop=188, sig_u=(0.02, 0.01, 0.1), seed=seed)


def told(sim, sq, sr, s0=1.0):
    """The same data, handed to a filter that believes other sigmas."""
    return dict(sim, Q=sim["Q"] * sq**2, R=sim["R"] * sr**2, P0=sim["P0"] * s0**2)


def predict_errors(sim, sq, sr):
    """The filter's own P and the true covariance C of its error, Jacobians along the true path. Returns the pose
    blocks of both at the end and the predicted mean NIS per degree of freedom."""
    f, x, Lt = told(sim, sq, sr), sim["x"], sim["L"]
    P, C, slot, nis = f["P0"].copy(), sim["P0"].copy(), {}, []
    for k in range(len(x)):
        if k:
            F, G = assoc.motion_jac(x[k - 1], assoc.between(x[k - 1], x[k]))
            A = np.eye(len(P))
            A[:3, :3] = F
            P, C = A @ P @ A.T, A @ C @ A.T
            P[:3, :3] += G @ f["Q"] @ G.T
            C[:3, :3] += G @ sim["Q"] @ G.T
        for i in sim["obs"][k][0]:
            z, Hx, Hl = assoc.observe(x[k], Lt[i])
            n = len(P)
            if i not in slot:
                _, Gx, Gz = assoc.inverse_observe(x[k], z)
                A = np.vstack([np.eye(n), np.hstack([Gx, np.zeros((2, n - 3))])])
                P, C = A @ P @ A.T, A @ C @ A.T
                P[n:, n:] += Gz @ f["R"] @ Gz.T
                C[n:, n:] += Gz @ sim["R"] @ Gz.T
                slot[i] = n
                continue
            H = np.zeros((2, n))
            H[:, :3], H[:, slot[i]:slot[i] + 2] = Hx, Hl
            Sf = H @ P @ H.T + f["R"]
            nis.append(np.trace(np.linalg.solve(Sf, H @ C @ H.T + sim["R"])) / 2)
            K = np.linalg.solve(Sf, H @ P).T
            B = np.eye(n) - K @ H
            P = B @ P @ B.T + K @ f["R"] @ K.T
            C = B @ C @ B.T + K @ sim["R"] @ K.T
    return P[:3, :3], C[:3, :3], float(np.mean(nis))


def interval(P, C, n, alpha):
    """Interval of the mean over n runs of e^T P^-1 e with e ~ N(0, C): a weighted sum of chi-squares."""
    w = np.linalg.eigvals(np.linalg.solve(P, C)).real
    m = np.random.default_rng(0).chisquare(n, size=(400000, 3)) @ w / n
    return np.quantile(m, [alpha / 2, 1 - alpha / 2])


def point(q):
    P, C, nis = predict_errors(drive(0), *q)
    lo, hi = interval(P, C, N, 0.05 / len(S) ** 2)
    return dict(sq=q[0], sr=q[1], nees=float(np.trace(np.linalg.solve(P, C))), lo=float(lo), hi=float(hi), nis=nis,
                rms_cm=float(100 * np.sqrt(C[0, 0] + C[1, 1])), said_cm=float(100 * np.sqrt(P[0, 0] + P[1, 1])),
                rel=float(np.abs(C / P - 1).max()) if q == (1.0, 1.0) else None)


def run(sim):
    """The course's EKF, with the log-likelihood and the NIS of its innovations collected on the way."""
    ll, d2 = [], []

    def update(*a, **kw):
        out = assoc.ekf_update(*a, **kw)
        nu, Sf = out[2:]
        d2.append(nu @ np.linalg.solve(Sf, nu))
        ll.append(-0.5 * (d2[-1] + np.log(np.linalg.det(2 * np.pi * Sf))))
        return out

    e = assoc.run_ekf(sim, update=update)
    err = e["mu"][:3] - sim["x"][-1]
    err[2] = assoc.wrap(err[2])
    return dict(nees=float(filters.nees(err, e["P"][:3, :3])), nis=float(np.mean(d2) / 2), ll=float(np.sum(ll)),
                d2=float(err[:2] @ err[:2]), pose=e["pose"], n=len(d2))


def one(r):
    """Every point of the grid on the data of run r, and the noise found from that run's innovations."""
    sim = drive(SEED + r)
    g = [run(told(sim, a, b)) for a in S for b in S]
    fit = minimize(lambda q: -run(told(sim, *np.exp(q)))["ll"], np.log([4.0, 0.25]), method="Nelder-Mead",
                   options=dict(xatol=0.003, fatol=0.003, maxiter=200))
    assert fit.success
    scaled, base = run(told(sim, 2, 2, 2)), g[S.index(1.0) * len(S) + S.index(1.0)]
    return dict(nees=[p["nees"] for p in g], nis=[p["nis"] for p in g], d2=[p["d2"] for p in g], fit=np.exp(fit.x),
                fit_nees=run(told(sim, *np.exp(fit.x)))["nees"], n=g[0]["n"],
                same_pose=float(np.abs(scaled["pose"] - base["pose"]).max()),
                quarter=abs(4 * scaled["nees"] / base["nees"] - 1))


if __name__ == "__main__":
    t0 = time.time()
    grid = [(a, b) for a in S for b in S]
    with Pool(8) as pool:
        plan = pool.map(point, grid)
    band = [float(chi2.ppf(p, 3 * N) / N) for p in (0.025, 0.975)]
    if "--plan" in sys.argv:
        print(f"consistent band {band[0]:.2f} to {band[1]:.2f}, C = P to {[p['rel'] for p in plan if p['rel'] is not None][0]:.1e}")
        for key in ("nees", "nis", "rms_cm", "said_cm"):
            print(key, "(rows sq, columns sr)")
            print(np.array([p[key] for p in plan]).reshape(5, 5).round(2))
        print(f"{time.time() - t0:.0f} s")
        sys.exit()
    with Pool(12) as pool:
        runs = pool.map(one, range(N), chunksize=1)
    nees, nis = (np.array([r[k] for r in runs]).mean(0) for k in ("nees", "nis"))
    rms = 100 * np.sqrt(np.array([r["d2"] for r in runs]).mean(0))
    fit = np.log([r["fit"] for r in runs])
    se = fit.std(0, ddof=1) / np.sqrt(N)
    fit_nees = float(np.mean([r["fit_nees"] for r in runs]))
    out = [i for i, p in enumerate(plan) if not p["lo"] <= nees[i] <= p["hi"]]
    rel = next(p["rel"] for p in plan if p["rel"] is not None)
    same, quarter = max(r["same_pose"] for r in runs), max(r["quarter"] for r in runs)
    checks = {
        "N0": (rel < 1e-9 and same < 1e-9 and quarter < 1e-9, f"C = P to {rel:.1e}, pose {same:.1e}, NEES / 4 to {quarter:.1e}"),
        "N1": (not out, f"{len(plan) - len(out)} of {len(plan)} inside; outside: " + str(
            [(plan[i]["sq"], plan[i]["sr"], round(nees[i], 2), round(plan[i]["lo"], 2), round(plan[i]["hi"], 2)) for i in out])),
        "N2": (bool((np.abs(fit.mean(0)) < 3 * se).all()), f"mean log {fit.mean(0).round(4)}, standard error {se.round(4)}"),
        "N3": (band[0] <= fit_nees <= band[1], f"mean NEES {fit_nees:.2f}, band {band[0]:.2f} to {band[1]:.2f}")}
    for k, (ok, text) in checks.items():
        print(k, "PASS" if ok else "FAIL", text)
    print("measured NEES\n", nees.reshape(5, 5).round(2), "\nmeasured NIS\n", nis.reshape(5, 5).round(2),
          "\nmeasured RMS cm\n", rms.reshape(5, 5).round(1))
    # the trap: the odometry is believed twice as good as it is, and sr is tuned until the NIS is right
    trap = brentq(lambda b: predict_errors(drive(0), 0.5, b)[2] - 1, 0.8, 1.3, xtol=1e-4)
    P, C, _ = predict_errors(drive(0), 0.5, trap)
    trap_nees = float(np.trace(np.linalg.solve(P, C)))
    print(f"trap: sr {trap:.3f}, NEES {trap_nees:.2f}; spread of the estimates {fit.std(0, ddof=1).round(3)}; "
          f"{runs[0]['n']} updates per run; {time.time() - t0:.0f} s")
    if not SMOKE:
        at = lambda a, b: S.index(a) * len(S) + S.index(b)
        v = {f"wn_{n}_{k}": f"{m[at(*q)]:.2f}" for n, m in (("nees", nees), ("nis", nis))
             for k, q in (("true", (1, 1)), ("half_q", (0.5, 1)), ("double_q", (2, 1)), ("half_r", (1, 0.5)), ("double_r", (1, 2)),
                          ("half_both", (0.5, 0.5)), ("corner", (4, 0.25)))}
        v |= {f"wn_rms_{k}_cm": f"{rms[at(*q)]:.1f}" for k, q in (("true", (1, 1)), ("half_q", (0.5, 1)), ("double_q", (2, 1)), ("half_r", (1, 0.5)),
                                                             ("double_r", (1, 2)), ("half_both", (0.5, 0.5)))}
        corner, sd = plan[at(4, 0.25)], fit.std(0, ddof=1)
        v |= dict(wn_n=N, wn_updates=runs[0]["n"], wn_nis_sd=f"{runs[0]['n'] ** -0.5:.2f}", wn_corner_hi=f"{corner['hi']:.0f}",
                  wn_corner_pred=f"{corner['nees']:.0f}", wn_inside=len(plan) - len(out), wn_points=len(plan),
                  wn_trap_sr=f"{trap:.2f}", wn_trap_nees=f"{trap_nees:.1f}", wn_fit_nees=f"{fit_nees:.2f}",
                  wn_fit_q=f"{np.exp(fit[:, 0].mean()):.2f}", wn_fit_r=f"{np.exp(fit[:, 1].mean()):.2f}",
                  wn_fit_q_sd_pct=f"{100 * sd[0]:.0f}", wn_fit_r_sd_pct=f"{100 * sd[1]:.1f}")
        diagnostic(__file__, v)
        (HERE / "data" / "wrong-noise.json").write_text(json.dumps(dict(
            s=S, band=band, nees=nees.tolist(), nis=nis.tolist(), fit=np.exp(fit).tolist(), nees_plan=[p["nees"] for p in plan],
            nis_plan=[p["nis"] for p in plan])) + "\n")
    sys.exit(not all(ok for ok, _ in checks.values()))
