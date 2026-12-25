"""Diagnostic for ledger D3: the ledger's fixed-gap test, without threads. KITTI 00 frames 0 to 599, keeping 2g frames
and dropping g, for g = 1, 3, 8 (a third dropped in each). Prints the ATE with the poses at their own frames, the
frames lost and relocalised, and the mean time per step.

Expected, written before running: without the frame index (as before the fix) the ledger's numbers, ATE 1.66, 3.82
and 5.37 m; with it, the prediction spans each gap, so tracking is lost less often and the ATE stays nearer the
no-drop run of the same frames (0.99 m in the last full run).
Run: python chapters/17-real-time/diag_d3.py [--no-index]
"""
import os
import sys
import time
import warnings
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slamfoundry import camera as cam, datasets, eval as ev, place, system

warnings.simplefilter("error")
cv2.setNumThreads(1)
USE_K = "--no-index" not in sys.argv
KD, CAL, TG = datasets.kitti_dir("00"), datasets.kitti_calib("00"), datasets.kitti_poses("00")
K = CAL["P0"][:, :3]
_, B_M = cam.stereo_from_P(CAL["P0"], CAL["P1"])
z = np.load(Path(os.environ["SLAM_EXTRA"]) / "ch16_cache" / "voc_euroc.npz", allow_pickle=True)
VOC = place.Vocabulary.__new__(place.Vocabulary)
VOC.k, VOC.L, VOC.centres, VOC.word, VOC.idf = 10, 4, z["centres"], z["word"], z["idf"]
VOC.children = [np.array(c[1:], int) for c in z["children"]]
VOC.W = len(VOC.idf)
print(f"frame index passed: {USE_K}, load {os.getloadavg()}", flush=True)
for g in (1, 3, 8):
    ix = np.array([k for k in range(600) if k % (3 * g) < 2 * g])
    s = system.KeyframeSLAM(K, B_M, VOC)
    t = []
    for k in ix:
        im = [cv2.imread(str(KD / d / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE) for d in ("image_0", "image_1")]
        t0 = time.perf_counter()
        s.step(*im, int(k)) if USE_K else s.step(*im)
        t.append(time.perf_counter() - t0)
    T = s.trajectory()
    ate = ev.ate(TG[ix], ev.align(TG[ix], T, "se3")[0])[1]
    print(f"keep {2 * g} drop {g}: {len(ix)} frames, ATE {ate:.2f} m, lost {sum(s.st['lost'])}, relocalised "
          f"{sum(s.st['reloc'])}, mean step {1000 * np.mean(t):.0f} ms, load {os.getloadavg()}", flush=True)
