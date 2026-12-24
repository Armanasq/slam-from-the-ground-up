"""Step 4b: component swap (see the log). swap.py KIND SEQ... with KIND in syn1, synraw, synmad, stats."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import get_context
from scipy.spatial.transform import Rotation, Slerp
from diag import *


def build(seq, kind, seed=0):
    """Tracks with ground-truth-based pixels, and the residual table (track, frame, du, dv, duR) of the real ones."""
    fe = frontend(seq); tg, Tg, _ = datasets.euroc_groundtruth(seq); T_BC = fe["T_BC"]; cam = vio.Cam(fe["K"], fe["b"], T_BC, 1.0)
    fr = fe["tracks"]; t = np.array([f[0] for f in fr]); inside = (t >= tg[0]) & (t <= tg[-1]); tc = np.clip(t, tg[0], tg[-1])
    R = Slerp(tg, Rotation.from_matrix(Tg[:, :3, :3]))(tc).as_matrix(); p = np.stack([np.interp(tc, tg, Tg[:, a, 3]) for a in range(3)], 1)
    rng = np.random.default_rng(seed); obs = {}
    for n, (_, ids, z) in enumerate(fr):
        for m, i in enumerate(ids):
            obs.setdefault(int(i), []).append((n, m))
    out = [np.full((len(f[1]), 3), np.nan) for f in fr]; res = []; K = cam.K
    for i, ob in obs.items():
        ob = [o for o in ob if inside[o[0]]]
        # pieces no longer than the filter uses, so the landmark is fitted over the same span
        for c in range(0, len(ob), 11):
            q = ob[c:c + 11]; n = np.array([o[0] for o in q]); Z = np.array([fr[a][2][b] for a, b in q])
            st = np.nonzero(np.isfinite(Z[:, 2]) & (Z[:, 0] - Z[:, 2] > 0.3))[0]
            if len(q) < 2 or not len(st):
                continue
            s = st[0]; Zd = K[0, 0] * cam.b / (Z[s, 0] - Z[s, 2]); Xc = np.array([(Z[s, 0] - K[0, 2]) / K[0, 0] * Zd, (Z[s, 1] - K[1, 2]) / K[1, 1] * Zd, Zd])
            X = vio.triangulate(cam, R[n], p[n], Z, R[n[s]] @ (T_BC[:3, :3] @ Xc + T_BC[:3, 3]) + p[n[s]])
            zh = np.array([vio.project(cam, R[a], p[a], X[None])[0][0] for a in n]); e = Z - zh
            if not np.isfinite(zh).all() or np.abs(zh).max() > 5e3:
                continue
            res += [(i, a, *x) for a, x in zip(n, e)]
            if kind == "syn1":
                w = zh + rng.normal(0, 1, Z.shape)
            elif kind == "synraw":
                w = zh + np.stack([rng.permutation(e[:, a]) for a in range(3)], 1)
            elif kind == "synmad":
                w = Z if np.nanmax(np.abs(e)) < 2 else np.full(Z.shape, np.nan)
            else:
                w = Z
            w = np.where(np.isfinite(Z), w, np.nan)
            for (a, b), x in zip(q, w):
                out[a][b] = x
    new = []
    for (tt, ids, _), z in zip(fr, out):
        k = np.isfinite(z[:, 0]); new.append((tt, ids[k], z[k]))
    first = np.argmax(inside)
    return new[first:], np.array(res), cam


def job(a):
    kind, seq, seed = a
    tr, _, cam = build(seq, kind, seed); imu = datasets.euroc_imu(seq); tg, Tg, raw = datasets.euroc_groundtruth(seq)
    k = np.argmin(np.abs(tg - tr[0][0])); rng = np.random.default_rng(seed)
    x0 = vio.State(Tg[k, :3, :3], Tg[k, :3, 3], raw[k, 8:11], raw[k, 11:14], raw[k, 14:17])      # start at the ground truth
    ts, xs, Ps, cals, nis = run(tr, cam, x0, np.diag(SIG_EU ** 2), imu)
    (CACHE / f"run_{seq}_{kind}.pkl").write_bytes(pickle.dumps((ts, xs, Ps, cals, nis)))
    o = {"seq": seq, "tag": kind, "seed": seed, **score(seq, ts, xs, Ps, nis)}
    with open(CACHE / "results.jsonl", "a") as fh:
        fh.write(json.dumps(o) + "\n")
    return o


def stats(seq):
    _, r, _ = build(seq, "real"); o = {"seq": seq, "n": len(r)}
    for a, nm in ((2, "uL"), (3, "vL"), (4, "uR")):
        x = r[np.isfinite(r[:, a])]; e = x[:, a]
        same = (x[1:, 0] == x[:-1, 0]) & (x[1:, 1] == x[:-1, 1] + 1); w = np.abs(e) < 3
        o[nm] = {"rms": round(float(np.sqrt(np.mean(e ** 2))), 2), "robust_sd": round(1.4826 * float(np.median(np.abs(e))), 3),
                 "over3px_%": round(100 * float(np.mean(~w)), 2), "lag1_corr": round(float(np.corrcoef(e[:-1][same & w[:-1] & w[1:]], e[1:][same & w[:-1] & w[1:]])[0, 1]), 2)}
    return o


if __name__ == "__main__":
    kinds, seqs = sys.argv[1].split(","), sys.argv[2:]
    with get_context("fork").Pool(6) as P:
        if kinds == ["stats"]:
            J = P.imap_unordered(stats, seqs)
        else:
            J = P.imap_unordered(job, [(k, s, 0) for k in kinds for s in seqs])
        for o in J:
            print(json.dumps(o), flush=True)
