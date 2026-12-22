"""Noise floor for the proposal 28-H1r, on H1's own scans (frames 2300 to 3419, already seen; the proposed check uses
others). Per held-out scan: the share of hit voxels that read occupied, of hit voxels that are not ground, and of crossed voxels
that read free; the same with the scan moved sideways by one and by two voxels; the spread over scans and the standard error over blocks
of 3 neighbouring held-out scans (75 frames), which see the same street. Run: python docs/plan/proposals/28-H1r_floor.py
"""
import importlib.util
from multiprocessing import Pool
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("h1_cause", Path(__file__).resolve().parents[3] / "chapters/28-maps-for-purpose/h1_cause.py")
hc = importlib.util.module_from_spec(spec)
import sys  # noqa: E402
sys.modules["h1_cause"] = hc                                           # so that the pool can pickle hc.update
spec.loader.exec_module(hc)

if __name__ == "__main__":
    hc.POOL = Pool(4)
    m = hc.build(hc.S, hc.kept)
    rows = []
    for shift in (0.0, 0.2, 0.4):
        P = hc.S.copy()
        P[:, :3, 3] += shift * P[:, :3, 1]                              # to the left of the car, across the street
        E = hc.POOL.map(hc.update, [(k, P[k], hc.V, False, False, False) for k in hc.hold])
        r = []
        for hit, free, lab, _ in E:
            a, b = m.state(hit), m.state(free)
            o = ~np.isin(lab, hc.GROUND) & (lab < 252)
            r.append([(a == 1).sum() / (a != 0).sum(), (a[o] == 1).sum() / (a[o] != 0).sum(), (b == -1).sum() / (b != 0).sum()])
        rows.append(np.array(r))
    n = len(rows[0]) // 3 * 3
    rng = np.random.default_rng(0)
    B = rng.integers(0, n // 3, (4000, n // 3))
    se = lambda x: x[:n].reshape(n // 3, 3).mean(1)[B].mean(1).std()
    for shift, r in zip((0.0, 0.2, 0.4), rows):
        print(f"shift {shift} m, mean over {len(r)} scans: " + ", ".join(
            f"{nm} {100 * x.mean():.1f} % (sd {100 * x.std():.1f}, SE {100 * se(x):.2f}, independent {100 * x.std() / len(x) ** 0.5:.2f})"
            for nm, x in zip(("hit", "hit, not ground", "crossed"), r.T)))
    for nm, i in (("one voxel", 1), ("two voxels", 2)):
        d = rows[0] - rows[i]
        j = d[:, 1] + d[:, 2]
        print(f"unmoved minus moved by {nm}: hit not ground {100 * d[:, 1].mean():.1f}, crossed {100 * d[:, 2].mean():.1f}, "
              f"sum {100 * j.mean():.1f} points (SE {100 * se(j):.2f}, detectable {280 * se(j):.1f})")
    hc.POOL.close()
