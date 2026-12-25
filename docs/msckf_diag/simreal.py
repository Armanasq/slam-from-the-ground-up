"""Step 7a: the filter on the motion of a real sequence with exact truth. A smooth trajectory (cubic spline through
ground-truth samples every 0.1 s, rotation spline likewise) is differentiated to give rate and specific force at the IMU
stamps; the truth is then those samples integrated with slamfoundry.imu.strapdown over the whole flight, re-anchored to the
spline by differentiating the spline itself, so every state is exact. Pixels: the real tracks' landmarks, 1 px white."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import get_context
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline
from diag import *


def job(a):
    seq, seed, kw = a
    rng = np.random.default_rng(seed); n = vio.Noise(); fe = frontend(seq); tg, Tg, raw = datasets.euroc_groundtruth(seq)
    k = np.arange(0, len(tg), 20); t0 = tg[0]; ps = CubicSpline(tg[k] - t0, Tg[k, :3, 3]); rs = RotationSpline(tg[k] - t0, Rotation.from_matrix(Tg[k, :3, :3]))
    t = np.arange(0, tg[k[-1]] - t0 - 1e-6, 0.005); dt = 0.005; R = rs(t).as_matrix(); v = ps(t, 1); p = ps(t)
    w = rs(t, 1); f = np.einsum("nji,nj->ni", R, ps(t, 2) - vio.GW)                      # body rate, specific force
    m = len(t); bg = raw[0, 11:14] + np.cumsum(rng.normal(0, n.bg * np.sqrt(dt), (m, 3)), 0); ba = raw[0, 14:17] + np.cumsum(rng.normal(0, n.ba * np.sqrt(dt), (m, 3)), 0)
    gy = w + bg + rng.normal(0, n.g / np.sqrt(dt), (m, 3)); ac = f + ba + rng.normal(0, n.a / np.sqrt(dt), (m, 3))
    cam = vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0); lm, tr, K = {}, [], cam.K; RBC, tBC = cam.T_BC[:3, :3], cam.T_BC[:3, 3]
    for tt, ids, z in fe["tracks"]:
        j = int(round((tt - t0) / dt))
        if j < 0 or j >= m:
            continue
        I, Zs = [], []
        for i, zz in zip(ids, z):
            if int(i) not in lm:
                if not (np.isfinite(zz[2]) and zz[0] - zz[2] > 3):                      # depth below 16 m
                    continue
                d = K[0, 0] * cam.b / (zz[0] - zz[2]); lm[int(i)] = R[j] @ (RBC @ np.array([(zz[0] - K[0, 2]) / K[0, 0] * d, (zz[1] - K[1, 2]) / K[1, 1] * d, d]) + tBC) + p[j]
            zh, Xc, _ = vio.project(cam, R[j], p[j], lm[int(i)][None])
            if Xc[0, 2] > 0.2 and np.abs(zh).max() < 2000:
                I.append(i); Zs.append(np.where(np.isfinite(zz), zh[0] + rng.normal(0, 1, 3), np.nan))
        tr.append((j * dt, np.array(I), np.array(Zs).reshape(-1, 3)))
    j = int(round(tr[0][0] / dt)); sd = np.array(kw.pop('sd', SIG_EU)); e = rng.normal(0, 1, 15) * sd; T_ = kw.pop('T', None)
    if T_:
        tr = [q for q in tr if q[0] <= tr[0][0] + T_]
    x0 = vio.State(exp_so3(-e[:3]) @ R[j], p[j] - e[3:6], v[j] - e[6:9], bg[j] - e[9:12], ba[j] - e[12:])
    ts, xs, Ps, _, nis = run(tr, cam, x0, np.diag(sd ** 2), (t, gy, ac), **kw)
    J = np.round(ts / dt).astype(int); ev_ = v[J] - np.array([x.v for x in xs]); ne = cs.nees(ev_, Ps[:, 6:9, 6:9]); q = ts > ts[0] + 2
    if os.environ.get('SAVE'):
        (CACHE / f"simreal_{seq}_{seed}_{os.environ['SAVE']}.pkl").write_bytes(pickle.dumps((ts, ne, ev_, Ps, nis, e, [x.p for x in xs], p[J])))
    ep = p[J] - np.array([x.p for x in xs])
    return seq, float(ne[q][::50].mean()), float(ne[q].mean()), 1e3 * np.sqrt((ev_[q] ** 2).mean()), float(np.mean(nis[:, 1] > chi2.ppf(.95, nis[:, 2]))), 1e3 * np.sqrt((ep ** 2).sum(1).mean())


if __name__ == "__main__":
    n = int(sys.argv[1]); S = sys.argv[2:]
    with get_context("fork").Pool(2) as P:
        r = P.map(job, [(s, int(os.environ.get("SEED0", 40)) + i, {}) for s in S for i in range(n)], chunksize=1)
    for q in r:
        print(*[round(y, 3) if isinstance(y, float) else y for y in q], flush=True)
    for s in S:
        x = np.array([q[1:] for q in r if q[0] == s]); k = 22 * n
        print(s, f"{n} runs, velocity NEES at 5 s samples {x[:, 0].mean():.2f} (band for {k}: {np.round(cs.band(k, 3), 2)}, detectable factor {cs.mde(k, 3)[0]:.2f}), all frames {x[:, 1].mean():.2f}, v err {x[:, 2].mean():.1f} mm/s, gated {x[:, 3].mean():.3f}, p rms {x[:, 4].mean():.0f} mm", flush=True)
