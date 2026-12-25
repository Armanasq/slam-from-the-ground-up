"""Diagnostic for ledger D3: the constant-velocity prediction across a gap of g frames, on KITTI 00.

Frames 0 .. N-1 are tracked in blocks: 10 consecutive frames, then g - 1 frames skipped (g = 1: every frame). At the
first frame after each gap the prediction T_pred handed to vo.track is recorded and compared with the ground-truth
motion since the last tracked frame.

Expected relation, written before the first run: the per-call model predicts one frame of motion whatever the gap, so
its translation error after a gap of g frames is (g - 1) d, d the distance driven in one frame (from the ground truth,
independent of slamfoundry). Pass for the reproduction: for g = 2, 4, 8 the median error is within 30 % of the median
(g - 1) d and it grows with g. With the frame index passed to step(), the prediction scales the velocity by the gap,
and the median error for g = 4 and 8 must fall below 25 % of (g - 1) d.

--oracle: vo.track is handed the ground-truth motion since the last tracked frame instead of the prediction, to see
whether the losses that remain come from the prediction.
Run: python chapters/17-real-time/diag_gap.py [N] [--no-index] [--oracle] [gaps...]
"""
import os
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slamfoundry import camera as cam, datasets, eval as ev, place, system, vo
from slamfoundry.pose import inv_T

warnings.simplefilter("error")
cv2.setNumThreads(1)
N = int(next((a for a in sys.argv[1:] if a.isdigit()), 300))
USE_K = "--no-index" not in sys.argv
ORACLE = "--oracle" in sys.argv
GAPS = [int(a[2:]) for a in sys.argv[1:] if a.startswith("-g")] or [1, 2, 4, 8]
KD, CAL, TG = datasets.kitti_dir("00"), datasets.kitti_calib("00"), datasets.kitti_poses("00")
K = CAL["P0"][:, :3]
_, B_M = cam.stereo_from_P(CAL["P0"], CAL["P1"])
z = np.load(Path(os.environ["SLAM_EXTRA"]) / "ch16_cache" / "voc_euroc.npz", allow_pickle=True)
VOC = place.Vocabulary.__new__(place.Vocabulary)
VOC.k, VOC.L, VOC.centres, VOC.word, VOC.idf = 10, 4, z["centres"], z["word"], z["idf"]
VOC.children = [np.array(c[1:], int) for c in z["children"]]
VOC.W = len(VOC.idf)

preds, cur = [], {}


def _track(*a, _t=vo.track):
    preds.append(a[-1].copy())
    if ORACLE and "gt" in cur:
        a = a[:-1] + (cur["gt"] @ cur["T_prev"],)
    out = _t(*a)
    cur["n_im"] = 0 if out[0] is None else len(out[1])
    return out


vo.track = _track


def frames(g):
    ix = [0]
    while True:
        nxt = ix[-1] + (g if len(ix) % 10 == 0 else 1)
        if nxt >= N:
            return np.array(ix)
        ix.append(nxt)


print(f"N {N}, frame index passed: {USE_K}, oracle {ORACLE}, load {os.getloadavg()}")
for g in GAPS:
    ix = frames(g)
    s = system.KeyframeSLAM(K, B_M, VOC)
    preds.clear()
    err, ref, lost = [], [], 0
    for j, k in enumerate(ix):
        T_prev = s.T_cw.copy()
        if j:
            cur.update(T_prev=T_prev, gt=inv_T(TG[k]) @ TG[ix[j - 1]])
        imL = cv2.imread(str(KD / "image_0" / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE)
        imR = cv2.imread(str(KD / "image_1" / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE)
        s.step(imL, imR, int(k)) if USE_K else s.step(imL, imR)
        if j >= 10 and j % 10 == 0:                     # first frame after a gap (every 10th frame when g = 1)
            gt = inv_T(TG[k]) @ TG[ix[j - 1]]
            pr = preds[-1] @ inv_T(T_prev)
            err.append(np.linalg.norm((pr @ inv_T(gt))[:3, 3]))
            ref.append((g - 1) * np.linalg.norm(TG[k][:3, 3] - TG[k - 1][:3, 3]))
            if s.st["lost"][-1] or s.st["reloc"][-1]:
                lost += 1
                print(f"  frame {k}: prediction error {err[-1]:.2f} m, tracker matched {cur['n_im']}, "
                      f"{'lost' if s.st['lost'][-1] else 'relocalised'}")
    T = s.trajectory()
    ate = ev.ate(TG[ix], ev.align(TG[ix], T, "se3")[0])[1]
    e, r = np.median(err), np.median(ref)
    print(f"gap {g}: {len(err)} gaps, median prediction error {e:.3f} m, (g-1) d {r:.3f} m, ratio "
          f"{e / r if r else float('nan'):.2f}, lost/reloc after gap {lost}, ATE {ate:.2f} m")
