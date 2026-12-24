"""Step 4c: propagation only (see the log)."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from diag import *


def spans(t, gy, ac, R, p, v, bg, ba, L, step=50):
    out, raw_, th = [], [], []
    for k in range(0, len(t) - L - 1, step):
        f = vio.Filter(vio.State(R[k], p[k], v[k], bg[k], ba[k]), np.zeros((15, 15)))
        e = [np.zeros(3)]
        for m in range(k, k + L):
            f.propagate_interval(gy[m], ac[m], gy[m + 1], ac[m + 1], t[m + 1] - t[m]); e.append(f.v - v[m + 1])
        e = np.array(e); s = np.linspace(-1, 1, L + 1); A = np.stack([np.ones(L + 1), s], 1)
        out.append(e - A @ np.linalg.lstsq(A, e, rcond=None)[0]); raw_.append(e[-1]); th.append(log_so3(f.R @ R[k + L].T))
    return 1e3 * np.sqrt(np.mean(np.array(out) ** 2, axis=(0, 1))), 1e3 * np.sqrt(np.mean(np.array(raw_) ** 2, 0)), 1e3 * np.sqrt(np.mean(np.array(th) ** 2, 0))


LS = (20, 60, 100, 200)
ref = {}
for seed in (801, 802):
    s = vio.simulate(60.0, seed=seed, n_landmarks=5)
    r = {L: spans(s.t, s.gyro, s.acc, s.R, s.p, s.v, s.bg, s.ba, L) for L in LS}
    if ref:
        print("known answer (simulated, other seed) ratio", {L: np.round(np.mean(r[L][0]) / np.mean(ref[L][0]), 2) for L in LS})
    ref = ref or r
print("simulated: detrended mm/s", {L: ref[L][0].round(2).tolist() for L in LS}, "end velocity mm/s", ref[200][1].round(1), "attitude mrad", ref[200][2].round(3))
for seq in sys.argv[1:]:
    t, gy, ac = datasets.euroc_imu(seq); tg, Tg, raw = datasets.euroc_groundtruth(seq)
    d = np.diff(t); i = np.searchsorted(tg, t - 1e-6); ok = (i < len(tg)); ok[ok] = np.abs(tg[i[ok]] - t[ok]) < 1e-4
    a, b = np.nonzero(ok)[0][[0, -1]]; i = i[a:b + 1]
    print(seq, "IMU gaps > 6 ms:", int((d > 6e-3).sum()), "longest", round(1e3 * d.max(), 1), "ms; ground-truth stamps on IMU stamps", round(ok[a:b + 1].mean(), 4))
    if not ok[a:b + 1].all():
        i = np.clip(i, 0, len(tg) - 1)
    T, G, A = t[a:b + 1], gy[a:b + 1], ac[a:b + 1]; R, p, v, bg, ba = Tg[i, :3, :3], Tg[i, :3, 3], raw[i, 8:11], raw[i, 11:14], raw[i, 14:17]
    r = {L: spans(T, G, A, R, p, v, bg, ba, L) for L in LS}
    print("   detrended ratio to simulation", {L: np.round(r[L][0] / ref[L][0].mean(), 1).tolist() for L in LS})
    print("   detrended mm/s", {L: r[L][0].round(2).tolist() for L in LS}, "end velocity (1 s)", r[200][1].round(1), "attitude mrad", r[200][2].round(2))
    n = vio.Noise(); fly = np.linalg.norm(v, axis=1) > 0.2; still = np.linalg.norm(v, axis=1) < 0.01
    for nm, x, sd in (("acc", A, n.a / np.sqrt(0.005)), ("gyro", G, n.g / np.sqrt(0.005))):
        h = (x[2:] - 2 * x[1:-1] + x[:-2]) / np.sqrt(6)                # second difference: white noise of variance s^2 keeps s^2
        print(f"   {nm}: sample noise / sheet, still {np.round(h[still[1:-1]].std(0) / sd, 1)} (n {still.sum()}), flying {np.round(h[fly[1:-1]].std(0) / sd, 1)}")
