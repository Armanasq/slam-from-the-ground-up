"""Check H1r of validate.py (proposal docs/plan/proposals/28-H1r.md; criterion in validate.py's docstring).

For each stretch: H1's map (every 5th scan, minus every 5th of those, 0.2 m voxels, ground-truth poses), then per held-out scan the
share of hit voxels that read occupied and of crossed voxels that read free, among those the map knows, with the scan where
it belongs and moved 0.2 m to its left. Called by validate.py, which owns the check; not a script of its own.
"""
import numpy as np

import h1_cause as hc
from slamkit import datasets, maps

NEW = [0, 1180, 3420]                                     # first frames of the three stretches, 1120 frames each
OLD = [hc.A0]                                             # the lab's own stretch, for the smoke run
N, STRIDE, SHIFT, BLOCK, RESAMPLES, SEED = 1120, 5, 0.2, 3, 10000, 28
KNOWN = {"hit": 65.5, "obst": 72.5, "crossed": 95.0, "obst moved": 59.9, "crossed moved": 94.5, "diff": 13.2,
         "n_hit": 1006586, "n_crossed": 14783041}         # 28-H1r_floor.py and the ledger (2026-12-22), old stretch
COL = ["hit", "obst", "ground", "crossed"]


def stretch(a, pool):
    """(held-out scans, 2 placements, 4 shares in COL's order) and the known hit and crossed voxels of the first placement."""
    S = maps.sensor_poses(datasets.kitti_poses("00")[a:a + N], hc.Tcv)
    used = np.arange(0, N, STRIDE)
    hold = used[4::5]
    job = lambda T, k: (a - hc.A0 + k, T, hc.V, False, False, False)     # hc.update counts frames from hc.A0
    m = maps.OccupancyMap(hc.V)
    for hit, free, *_ in pool.imap(hc.update, [job(S[k], k) for k in np.setdiff1d(used, hold)]):
        m.integrate(hit, free)
    out, n = [], np.zeros(2, int)
    for shift in (0.0, SHIFT):
        P = S[hold].copy()
        P[:, :3, 3] += shift * P[:, :3, 1]                 # the sensor's y axis points left
        for hit, free, lab, _ in pool.imap(hc.update, [job(T, k) for T, k in zip(P, hold)]):
            s, f, g = m.state(hit), m.state(free), np.isin(lab, hc.GROUND)
            o = ~g & (lab < 252)
            out.append([100 * (x == w).sum() / (x != 0).sum() for x, w in ((s, 1), (s[o], 1), (s[g], 1), (f, -1))])
            if shift == 0:
                n += [(s != 0).sum(), (f != 0).sum()]
    return np.array(out).reshape(2, len(hold), 4).transpose(1, 0, 2), n


def interval(x, block):
    """Mean of x, 95 % percentile interval and standard error, resampling whole blocks."""
    ids, rng = np.unique(block), np.random.default_rng(SEED)
    tot, cnt = np.array([x[block == b].sum() for b in ids]), np.array([(block == b).sum() for b in ids])
    j = rng.integers(0, len(ids), (RESAMPLES, len(ids)))
    b = tot[j].sum(1) / cnt[j].sum(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5]), b.std()


def run(pool, starts):
    """Per stretch and pooled: name -> (mean, lower, upper, SE); names COL, "<name> moved" and "diff"."""
    X, blk, n = [], [], np.zeros(2, int)
    for s, a in enumerate(starts):
        x, ns = stretch(a, pool)
        X.append(x)
        n += ns
        blk.append(1000 * s + np.arange(len(x)) // BLOCK)                # a block never crosses a stretch
    X, blk = np.concatenate(X), np.concatenate(blk)
    assert np.isfinite(X).all()
    col = {c: X[:, 0, i] for i, c in enumerate(COL)} | {c + " moved": X[:, 1, i] for i, c in enumerate(COL)}
    col["diff"] = col["obst"] + col["crossed"] - col["obst moved"] - col["crossed moved"]
    res = {k: interval(v, blk) for k, v in col.items()}
    each = [{k: float(v[blk // 1000 == s].mean()) for k, v in col.items()} for s in range(len(starts))]
    return res, each, dict(n_hit=int(n[0]), n_crossed=int(n[1]), scans=len(X), blocks=len(np.unique(blk)))
