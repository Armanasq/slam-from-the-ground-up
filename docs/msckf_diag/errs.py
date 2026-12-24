"""What the velocity error looks like: v_est - v_gt in the body frame regressed on the terms a model error would leave, and
the ground truth's own velocity against its positions. Usage: errs.py TAG SEQ..."""
import sys
from diag import *


def go(seq, tag):
    ts, xs, Ps, cals, nis = pickle.loads((CACHE / f"run_{seq}_{tag}.pkl").read_bytes())
    tg, Tg, raw = datasets.euroc_groundtruth(seq); i, j = ev.associate(tg, ts, 0.003); u = ts[j] > ts[0] + 2; i, j = i[u], j[u]
    A, B = np.array([x.p for x in xs])[j], Tg[i, :3, 3]; C = (B - B.mean(0)).T @ (A - A.mean(0))
    y = np.arctan2(C[1, 0] - C[0, 1], C[0, 0] + C[1, 1]); Ry = exp_so3(np.array([0, 0, y]))
    v = np.array([x.v for x in xs])[j]; R = np.array([x.R for x in xs])[j]; vg = raw[i, 8:11] @ Ry; eb = np.einsum("nji,nj->ni", R, v - vg)
    ti, gy, ac = datasets.euroc_imu(seq); k = np.searchsorted(ti, ts[j] - 1e-6)
    w = gy[k] - np.array([x.bg for x in xs])[j]
    ker = np.ones(5) / 5; vs = np.stack([np.convolve(raw[:, 8 + a], ker, "same") for a in range(3)], 1)
    aw = (np.gradient(vs, tg, axis=0)[i]) @ Ry; ab = np.einsum("nji,nj->ni", R, aw); vb = np.einsum("nji,nj->ni", R, vg)
    n = len(i); r = eb.ravel(); tot = np.mean(r ** 2)
    print(seq, tag, "e_v rms mm/s", np.round(1e3 * np.sqrt((eb ** 2).mean(0)), 1))
    cand = {"time offset (ms)": -ab.reshape(-1, 1), "rotation (mrad)": np.stack([np.cross(np.eye(3)[a], vb) for a in range(3)], -1).reshape(-1, 3),
            "lever (mm)": np.stack([np.cross(w, np.eye(3)[a]) for a in range(3)], -1).reshape(-1, 3), "scale (1e-3)": vb.reshape(-1, 1)}
    cand["all"] = np.hstack(list(cand.values()))
    for nm, M in cand.items():
        x, *_ = np.linalg.lstsq(M, r, rcond=None); print(f"   {nm:18s} {np.round(1e3 * x, 2)} explains {100 * (1 - np.mean((r - M @ x) ** 2) / tot):.0f} %")
    # correlation time of the world-frame error
    ew = v - vg; dt = np.median(np.diff(ts[j])); f = lambda L: np.mean([(ew[:-L, a] * ew[L:, a]).mean() / (ew[:, a] ** 2).mean() for a in range(3)])
    print("   autocorr at 0.1 0.3 0.5 1 2 5 s", np.round([f(max(1, int(round(q / dt)))) for q in (.1, .3, .5, 1, 2, 5)], 2))
    # displacement over T: estimate and ground truth, independent of the ground truth's velocity
    for T in (0.5, 1.0, 2.0):
        L = int(round(T / dt)); de = (A[L:] - A[:-L]) - (B[L:] - B[:-L]) @ Ry
        iv = np.array([raw[a:b, 8:11].mean(0) for a, b in zip(i[:-L], i[L:])]) * (ts[j][L:] - ts[j][:-L])[:, None] - (B[L:] - B[:-L])
        print(f"   over {T} s: displacement error / T {1e3 * np.sqrt((de ** 2).mean()) / T:.1f} mm/s; ground truth velocity integral - positions {1e3 * np.sqrt((iv ** 2).mean()) / T:.1f} mm/s")


for s in sys.argv[2:]:
    go(s, sys.argv[1])
