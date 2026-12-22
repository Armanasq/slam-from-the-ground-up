"""Velocity NEES (3 dof, SE(3) alignment of positions) from 20 s after the start only, so that no start-up transient enters."""
from diag import *
for seq in ("V2_01_easy", "V2_02_medium", "V1_01_easy", "MH_01_easy", "MH_03_medium"):
    for tag in ("base", "a10", "imu10"):
        f = CACHE / f"run_{seq}_{tag}.pkl"
        if not f.exists():
            continue
        ts, xs, Ps, *_ = pickle.loads(f.read_bytes()); tg, Tg, raw = datasets.euroc_groundtruth(seq); i, j = ev.associate(tg, ts, 0.01)
        A, B = np.array([x.p for x in xs])[j], Tg[i, :3, 3]; C = (B - B.mean(0)).T @ (A - A.mean(0)); U, _, Vt = np.linalg.svd(C); R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        n = cs.nees(raw[i, 8:11] @ R - np.array([x.v for x in xs])[j], Ps[j][:, 6:9, 6:9])
        print(seq, tag, "all", n[ts[j] > ts[0] + 2].mean().round(1), "after 20 s", n[ts[j] > ts[0] + 20].mean().round(1), "median", np.median(n[ts[j] > ts[0] + 20]).round(1))
