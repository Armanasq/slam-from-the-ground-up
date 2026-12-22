"""Noise floor and headroom for the proposal 29-R3 (rejection of movers scored on single relative poses). The proposed
comparison itself (person mask against no mask) is NOT run here.

Every pair (k, k + 5) of a sequence: ORB matches, depth from frame k, PnP in RANSAC, translation error against the
motion capture. Two arms: no rejection, and a null rejection that drops as many matches as lie on people, chosen at random, so the
share of moving points stays the same. The paired difference null - none is what the design would measure if knowing where
the people are did nothing, on real frames. (A first version moved the mask 320 px sideways instead; that removes only
background, raises the people's share and adds 5 mm of error on walking_static, so it was not a null.) Run: python docs/plan/proposals/29-R3_floor.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np
from slamkit import dynamic as dy
from slamkit import eval as ev
from slamkit import vo
from slamkit.pose import inv_T

cv2.setNumThreads(1)
SEQS, G, K, BLOCK = ["sitting_static", "walking_static", "walking_xyz", "walking_halfsphere"], 5, dy.K_FR3, 60
MASKS = Path(os.environ["SLAM_EXTRA"]) / "tum" / "masks_ch29"


def pnp(p0, z0, p1):
    if len(p0) < 12:
        return None
    cv2.setRNGSeed(0)
    X = vo.backproject(p0, z0, K).astype(np.float64)
    ok, r, t, inl = cv2.solvePnPRansac(X, p1.astype(np.float64), K, None, iterationsCount=500, reprojectionError=3.0, confidence=0.999)
    if not ok or inl is None or len(inl) < 10:
        return None
    r, t = cv2.solvePnPRefineLM(X[inl[:, 0]], p1[inl[:, 0]].astype(np.float64), K, None, r, t)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(r)[0], t[:, 0]
    return T                                                          # X1 = T X0


def sequence(s):
    S, M = dy.tum_sequence(s), dy.person_masks(dy.tum_sequence(s), MASKS / f"{s}.npz")
    ir, ie = ev.associate(S["t_gt"], S["t"], 0.02)
    gt = {int(e): S["T_gt"][r] for r, e in zip(ir, ie)}
    F, rows = {}, []
    for k in range(len(S["t"])):
        img, _, dep = dy.tum_frame(S, k)
        p, d, _ = vo.orb_features(img, 1000)
        F[k] = p, d, dy.depth_at(dep, p)
        j = k - G
        if j < 0 or j not in gt or k not in gt:
            continue
        (p0, d0, z0), (p1, d1, _) = F.pop(j), F[k]
        a, b = dy.match_frames(p0, d0, p1, d1)
        ok = np.isfinite(z0[a])
        a, b = a[ok], b[ok]
        if not len(a):
            continue
        on = dy.at(dy.grow(M[j], 5), p0[a])
        null = np.random.default_rng(k).permutation(on)
        Tg = inv_T(gt[k]) @ gt[j]
        e = []
        for keep in (np.ones(len(a), bool), ~null):
            T = pnp(p0[a[keep]], z0[a[keep]], p1[b[keep]])
            e.append(np.nan if T is None else 1e3 * np.linalg.norm((inv_T(Tg) @ T)[:3, 3]))
        rows.append((k, *e, on.mean(), null.mean()))
    return s, np.array(rows)


if __name__ == "__main__":
    with Pool(4) as p:
        for s, x in p.imap(sequence, SEQS):
            k, e0, en, on, nl = x.T
            ok = np.isfinite(e0) & np.isfinite(en)
            d = (en - e0)[ok]
            blk = k[ok].astype(int) // BLOCK
            rng = np.random.default_rng(0)
            ids = np.unique(blk)
            mean = lambda y: [np.concatenate([y[blk == b] for b in rng.choice(ids, len(ids))]).mean() for _ in range(2000)]
            se_iid, se_b = d.std() / np.sqrt(len(d)), float(np.std(mean(d)))
            hi, lo = e0[ok][on[ok] >= 0.3], e0[ok][on[ok] < 0.05]
            q = np.percentile(e0[ok], [50, 90, 99]).round(1)
            print(f"{s}: {ok.sum()} pairs ({(~ok).sum()} failed), {len(ids)} blocks; error without rejection mean {e0[ok].mean():.1f} mm, "
                  f"50/90/99 % {q}; pairs with >= 30 % of matches on people {len(hi)}: mean {hi.mean() if len(hi) else np.nan:.1f} mm, "
                  f"with < 5 % {len(lo)}: {lo.mean() if len(lo) else np.nan:.1f} mm; matches on people {100 * on.mean():.0f} %; "
                  f"null - none {d.mean():+.2f} mm, SE {se_iid:.2f} (independent) "
                  f"{se_b:.2f} (blocks of {BLOCK}), detectable {2.8 * se_b:.2f} mm", flush=True)
