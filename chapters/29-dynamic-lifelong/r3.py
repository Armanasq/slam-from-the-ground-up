"""Check R3 of validate.py (proposal docs/plan/proposals/29-R3.md; criterion in validate.py's docstring).

Every pair (k, k + 5) of a sequence: ORB matches, depth of frame k, PnP in RANSAC, translation error against the motion
capture. Arm A keeps every match, arm B drops the matches on people (the person mask of frame k grown by 5 px), arm N drops
as many matches drawn at random. Arms A and N are the code of 29-R3_floor.py, unchanged. In the smoke run arm B is a
second random draw, so that no result with the person masks is seen before the full run: there B - N must be about zero.
Called by validate.py, which owns the check.
"""
from multiprocessing import get_context

import cv2
import numpy as np
from slamkit import dynamic as dy
from slamkit import eval as ev
from slamkit import vo
from slamkit.pose import inv_T

SEQS, G, K, BLOCK, RESAMPLES, SEED = ["sitting_static", "walking_static", "walking_xyz", "walking_halfsphere"], 5, dy.K_FR3, 60, 10000, 29
KNOWN = {"sitting_static": (671, 6.3, 0.21), "walking_static": (709, 12.3, -0.33), "walking_xyz": (759, 32.9, 1.06),
         "walking_halfsphere": (930, 31.0, 1.54)}         # pairs, mean error of A, N - A in mm (29-R3_floor.py, 2026-12-22)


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


def sequence(a):
    """Rows (frame, error of A, N, B in mm with NaN for no pose, share of matches dropped by B)."""
    s, masks, smoke = a
    cv2.setNumThreads(1)
    S = dy.tum_sequence(s)
    M = dy.person_masks(S, masks / f"{s}.npz")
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
        drop = np.random.default_rng(100000 + k).permutation(on) if smoke else on
        Tg = inv_T(gt[k]) @ gt[j]
        e = []
        for keep in (np.ones(len(a), bool), ~null, ~drop):
            T = pnp(p0[a[keep]], z0[a[keep]], p1[b[keep]])
            e.append(np.nan if T is None else 1e3 * np.linalg.norm((inv_T(Tg) @ T)[:3, 3]))
        rows.append((k, *e, on.mean()))
    return s, np.array(rows)


def summary(x):
    k, eA, eN, eB, on = x.T
    an, ok = np.isfinite(eA) & np.isfinite(eN), np.isfinite(x[:, 1:4]).all(1)
    blk, rng = k[ok].astype(int) // BLOCK, np.random.default_rng(SEED)
    ids = np.unique(blk)
    n = np.array([(blk == b).sum() for b in ids])
    j = rng.integers(0, len(ids), (RESAMPLES, len(ids)))

    def ci(y):
        t = np.array([y[blk == b].sum() for b in ids])
        b = t[j].sum(1) / n[j].sum(1)
        return float(y.mean()), *map(float, np.percentile(b, [2.5, 97.5])), float(b.std())
    return dict(known=(int(an.sum()), float(eA[an].mean()), float((eN - eA)[an].mean())), pairs=int(ok.sum()), blocks=len(ids),
                lost=dict(zip("ANB", (~np.isfinite(x[:, 1:4])).sum(0).tolist())), A=float(eA[ok].mean()), N=float(eN[ok].mean()),
                B=float(eB[ok].mean()), BN=ci((eB - eN)[ok]), BA=ci((eB - eA)[ok]), on=float(100 * on.mean()),
                median=[float(np.median(e[ok])) for e in (eA, eN, eB)])


def run(masks, smoke):
    with get_context("fork").Pool(4) as p:
        return {s: summary(x) for s, x in p.imap(sequence, [(s, masks, smoke) for s in SEQS])}


def verdict(r):
    """The registered rule on the results of run(): "pass", "fail" or "undecided"."""
    if 2.8 * r["walking_static"]["BN"][3] > 4.6:
        return "undecided"
    return "pass" if r["walking_static"]["BN"][2] < 0 and r["sitting_static"]["BN"][2] < 1.0 else "fail"
