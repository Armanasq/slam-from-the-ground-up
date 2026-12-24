"""Step 4d: is the accelerometer's in-flight error deterministic or noise? (see the log)"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from diag import *


def go(nm, t, gy, ac, R, v, bg, ba, W=20):
    n = (len(t) - 1) // W * W; am = ac - ba; dt = 0.005
    adot = np.gradient(am, dt, axis=0); ker = np.ones(5) / 5; adot = np.stack([np.convolve(adot[:, k], ker, "same") for k in range(3)], 1)
    w = np.full(W + 1, dt); w[[0, -1]] /= 2                                      # trapezoid = centred hold
    def integ(x):                                                               # integral of a world vector over each window
        return np.stack([np.tensordot(w, x[k:k + W + 1], 1) for k in range(0, n, W)])
    y = v[W:n + 1:W] - v[:n:W] - integ(np.einsum("nij,nj->ni", R, am) + vio.GW)          # truth minus prediction
    cols = [integ(R[:, :, i] * am[:, j:j + 1]) for i in range(3) for j in range(3)] + [integ(np.einsum("nij,nj->ni", R, adot))] + [integ(R[:, :, i]) for i in range(3)]
    M = np.stack(cols, -1); h = len(y) // 2
    def fit(c):
        x, *_ = np.linalg.lstsq(M[:h][:, :, c].reshape(-1, len(c)), y[:h].ravel(), rcond=None)
        return x, 1 - np.mean((y[h:] - M[h:][:, :, c] @ x) ** 2) / np.mean((y[h:] - 0) ** 2)
    s = 1e3 * np.sqrt((y ** 2).mean(0)); d = vio.Noise().a * np.sqrt(W * dt) * 1e3
    print(f"{nm}: dv error over {W * dt:.1f} s, mm/s {s.round(2)}, modelled {d:.2f}")
    for lab, c in (("bias", [10, 11, 12]), ("matrix", list(range(9))), ("time shift", [9]), ("all", list(range(13)))):
        x, e = fit(c); print(f"   {lab:10s} held-out variance explained {100 * e:5.1f} %", (1e3 * x).round(1) if len(c) < 4 else "")
    y0 = y - y.mean(0); g = [np.mean([(y0[k:k + m].sum(0) ** 2).mean() for k in range(0, len(y0) - m, m)]) / m / (d / 1e3) ** 2 for m in (1, 3, 10, 30)]
    print("   variance of the summed error / modelled white-noise variance over 0.1, 0.3, 1, 3 s:", np.round(g, 1))


s = vio.simulate(100.0, seed=803, n_landmarks=5); go("simulated (known answer: ratios 1)", s.t, s.gyro, s.acc, s.R, s.v, s.bg, s.ba)
for seq in sys.argv[1:]:
    t, gy, ac = datasets.euroc_imu(seq); tg, Tg, raw = datasets.euroc_groundtruth(seq)
    i = np.searchsorted(tg, t - 1e-6); ok = i < len(tg); ok[ok] = np.abs(tg[i[ok]] - t[ok]) < 1e-4; i = i[ok]
    go(seq, t[ok], gy[ok], ac[ok], Tg[i, :3, :3], raw[i, 8:11], raw[i, 11:14], raw[i, 14:17])
