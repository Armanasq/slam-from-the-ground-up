"""The first 12 s of V2_01's motion with exact truth: which part of the filter makes the start inconsistent? Seeds 100 to 123."""
import simreal
from simreal import *
SMALL = np.r_[np.full(6, 1e-3), np.full(3, 1e-2), np.full(3, 1e-3), np.full(3, 1e-2)]
V = SIG_EU.copy(); V[6:9] = 1e-2
A = SIG_EU.copy(); A[:3] = 1e-3
VAR = {"base": {}, "std_jacobian": dict(fej=False), "gate_off": dict(chi2_p=1.0), "small_start": dict(sd=SMALL), "small_v": dict(sd=V), "small_tilt": dict(sd=A)}


def j(a):
    nm, seed = a; os.environ["SAVE"] = "st_" + nm
    job(("V2_01_easy", seed, dict(T=12.0, **VAR[nm])))
    ts, ne, *_ = pickle.loads((CACHE / f"simreal_V2_01_easy_{seed}_st_{nm}.pkl").read_bytes())
    return nm, ne[[2, 5, 10, 20, 40, 80, 118]]


if __name__ == "__main__":
    n = 24; print("band", np.round(cs.band(n, 3), 2), "detectable", np.round(cs.mde(n, 3)[0], 2), "columns: mean NEES at 0.2 0.5 1 2 4 8 11.8 s; then medians")
    with get_context("fork").Pool(int(os.environ.get("NP", 2))) as P:
        r = P.map(j, [(k, 100 + i) for k in (sys.argv[1:] or VAR) for i in range(n)], chunksize=2)
    for k in (sys.argv[1:] or VAR):
        x = np.array([q[1] for q in r if q[0] == k]); print(f"{k:14s}", x.mean(0).round(2), np.median(x, 0).round(2), flush=True)
