"""python runs.py GROUP: named sets of EuRoC runs, one change against `base` each."""
import sys
from multiprocessing import get_context
from diag import *
N = vio.Noise()
ALL5 = ["MH_01_easy", "MH_03_medium", "V1_01_easy", "V2_01_easy", "V2_02_medium"]
SETS = {
    "step3": [(s, "base", {}) for s in ALL5 if s != "V2_01_easy"],
    "calib": [(s, "cal_" + c, dict(cal=c)) for s in ("V2_01_easy", "V2_02_medium", "V1_01_easy", "MH_01_easy", "MH_03_medium") for c in ("abcdt",)]
    + [(s, "cal_" + c, dict(cal=c)) for s in ("V2_01_easy", "V2_02_medium") for c in ("a", "ab", "c", "t")],
    "scatter": [("V2_01_easy", f"{t}_k{k}", dict(noise=n, skip=k)) for k in range(1, 7) for t, n in (("base", N), ("a10", N._replace(a=10 * N.a)))],
    "heldout": [("V1_03_difficult", t, dict(noise=n)) for t, n in (("base", N), ("a10", N._replace(a=10 * N.a)))],
    "imu10": [(s, "imu10", dict(noise=N._replace(g=10 * N.g, a=10 * N.a))) for s in ALL5 if s not in ("V2_01_easy", "V1_01_easy")],
    "split": [(s, t, dict(noise=N._replace(**k))) for s in ("V2_01_easy", "V2_02_medium") for t, k in (("g10", dict(g=10 * N.g)), ("a10", dict(a=10 * N.a)))],
    "noise": [(s, t, k) for s in ("V2_01_easy", "V1_01_easy") for t, k in (
        ("sig2", dict(sigma=2.0)), ("walk10", dict(noise=N._replace(bg=10 * N.bg, ba=10 * N.ba))),
        ("imu10", dict(noise=N._replace(g=10 * N.g, a=10 * N.a))), ("imu2", dict(noise=N._replace(g=2 * N.g, a=2 * N.a))), ("nogate", dict(chi2_p=1.0)),
        ("win20", dict(n_clones=20)), ("ba_gt", dict(ba_gt=True)), ("ba02", dict(ba_sd=0.2)))],
}


def f(a):
    s, t, k = a
    try:
        o = euroc(s, t, **k)
    except Exception as e:
        o = {"seq": s, "tag": t, "error": repr(e)}
    return o


if __name__ == "__main__":
    J = SETS[sys.argv[1]]
    with get_context("fork").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as P:
        P.map(frontend, sorted({j[0] for j in J}), chunksize=1)
        for o in P.imap_unordered(f, J, chunksize=1):
            print(json.dumps(o), flush=True)
