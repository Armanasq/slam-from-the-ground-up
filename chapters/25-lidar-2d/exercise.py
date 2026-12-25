"""Chapter 25, the reader's lab. Fill in the two functions below, then run

    python chapters/25-lidar-2d/exercise.py              # your functions
    python chapters/25-lidar-2d/exercise.py --reference  # slamfoundry's, which must print "all agree"

It builds a 0.4 m occupancy grid from 20 KITTI 00 scans (frames 1000 to 1038, every second one) placed with ground-truth
poses, using your log-odds update, and matches scan 1001 to 1000 and 1301 to 1300 with your brute-force correlative
search. Your counts and poses are printed beside the book's (chapters/25-lidar-2d/results.json)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, maps
from slamfoundry import grid as gd


def update(l, hit, free, l_occ=maps.L_OCC, l_free=maps.L_FREE, l_min=maps.L_MIN, l_max=maps.L_MAX):
    raise NotImplementedError(
        "eq-logodds-2d with eq-ism: hit and free are (k, 2) integer cell indices, each cell listed once. Add l_occ to "
        "the log-odds l[i, j] of every hit cell and l_free to every free cell, clamp to [l_min, l_max], change l in place")


def search(table, Q, x0, win_xy, win_th, dth):
    raise NotImplementedError(
        "eq-csm-score, brute force in 2D slices: for each rotation th = x0[2] + k dth, |k dth| <= win_th, rotate and "
        "translate the scan once (gd.transform((x0[0], x0[1], th), Q)) and take its cells with table.index; then for "
        "every integer shift (a, b), |a|, |b| <= round(win_xy / table.res), the score is sum_k table.L[i_k + a, j_k + b] "
        "(clip indices to the table). Return the best pose (x0[0] + a res, x0[1] + b res, th) and its score")


if "--reference" in sys.argv:
    def update(l, hit, free, l_occ=maps.L_OCC, l_free=maps.L_FREE, l_min=maps.L_MIN, l_max=maps.L_MAX):
        l[hit[:, 0], hit[:, 1]] = np.clip(l[hit[:, 0], hit[:, 1]] + l_occ, l_min, l_max)
        l[free[:, 0], free[:, 1]] = np.clip(l[free[:, 0], free[:, 1]] + l_free, l_min, l_max)

    def search(table, Q, x0, win_xy, win_th, dth):
        pose, score, _ = gd.correlate(table, Q, x0, win_xy, win_th, dth)
        return pose, score

A0 = 100                                    # ground truth in the frame of scan 100, as in validate.py
T = datasets.kitti_poses("00")
X2 = gd.to_2d(maps.sensor_poses(T, datasets.kitti_calib("00")["T_cam0_velo"], T_ref=T[A0]))


def scan(i):
    return gd.scan_2d(datasets.kitti_velodyne(i))[0]


idx = np.arange(1000, 1040, 2)
g = gd.Grid(*np.r_[X2[idx, :2].min(0) - 82, X2[idx, :2].max(0) + 82], 0.4)
for i in idx:
    hit, free = g.cells(X2[i], scan(i))
    update(g.l, hit, free)
rows = [("ex_occ", int((g.l > 0).sum()), 0, 0), ("ex_free", int((g.l < 0).sum()), 0, 0)]
for i in (1000, 1300):
    ref, Q = gd.thin(scan(i), 0.1), gd.thin(scan(i + 1), 0.25)
    box = np.r_[np.minimum(ref.min(0), Q.min(0)) - 2, np.maximum(ref.max(0), Q.max(0)) + 2]
    tab = gd.Table(ref, 0.1, 0.2, 0.6, box)
    p, s = search(tab, Q, np.zeros(3), 2.0, np.radians(2.0), np.radians(0.1))
    rows += [(f"ex_{i}_x", f"{p[0]:.2f}", 0, 0.006), (f"ex_{i}_y", f"{p[1]:.2f}", 0, 0.006),
             (f"ex_{i}_th_deg", f"{np.degrees(p[2]):.2f}", 0, 0.006), (f"ex_{i}_score", f"{s:.1f}", 1e-4, 0.06)]
sys.exit(0 if compare(rows, __file__) else 1)
