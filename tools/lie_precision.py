"""Pre-registered acceptance 1.1 of the slamfoundry 2 design (C.6): the worst relative error of exp, log, Ad, Jl, Jr and
their inverses for SO(3), SE(3), Sim(3), SE(2) and SE_2(3) over 10^4 tangents per group whose angle sweeps
[1e-12, pi - 1e-6] on a log scale, against mpmath at 50 digits (tests/lie_reference.py). Seeds 1100-1104 are used
nowhere else. Pass: every worst error <= 1e-13.

    python tools/lie_precision.py [n_per_group=10000] [processes=16]"""
import json, pathlib, sys, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import lie_reference as R                     # noqa: E402
from slamfoundry.core import lie as L             # noqa: E402

GROUPS = list(R.HAT)
SEEDS = dict(zip(GROUPS, range(1100, 1105)))


def one(args):
    G, tau = args
    return G, tau, R.errors(L, G, tau)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    jobs = [(G, tau) for G in GROUPS for tau in R.sample(G, n, SEEDS[G])]
    t0 = time.time()
    worst = {}
    with Pool(procs) as pool:
        for G, tau, e in pool.imap_unordered(one, jobs, chunksize=20):
            for k, v in e.items():
                if v > worst.get((G, k), (-1,))[0]:
                    th = abs(tau[R.ROT[G]]).max() if G == "SE(2)" else float(np.linalg.norm(tau[R.ROT[G]]))
                    worst[(G, k)] = (v, th)
    ok = all(v <= 1e-13 for v, _ in worst.values())
    for G in GROUPS:
        print(f"{G:8s}", "  ".join(f"{k} {worst[(G, k)][0]:.1e}@{worst[(G, k)][1]:.1e}"
                                   for k in sorted({k for g, k in worst if g == G})))
    print(f"{len(jobs)} tangents, {time.time() - t0:.0f} s; criterion <= 1e-13: {'PASS' if ok else 'FAIL'}")
    out = {f"{G} {k}": {"max_rel": v, "at_theta": th} for (G, k), (v, th) in sorted(worst.items())}
    print(json.dumps({"n_per_group": n, "pass": ok, "worst": out}))
