"""ledger.md, K1: the devkit accumulates the ground-truth path length in float (evaluate_odometry.cpp,
trajectoryDistances), slamfoundry in double. Where a segment's length is exceeded by less than the float rounding, the two
end the segment on different frames. This lists those segments on KITTI 00 (ground truth only, a few seconds).
Run: python chapters/26-lidar-3d/k1_cause.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slamfoundry import datasets
from slamfoundry import eval as ev

TC = datasets.kitti_poses("00")
X = np.array([[float("%.9e" % v) for v in T[:3, 3]] for T in TC])     # what the devkit reads from the text file
d32 = [np.float32(0)]
for i in range(1, len(X)):
    d = (X[i - 1] - X[i]).astype(np.float32)
    d32.append(np.float32(d32[-1] + np.sqrt((d * d).sum(dtype=np.float32))))
d32, d64 = np.array(d32, dtype=np.float32), ev.path_length(TC)
for f in range(0, len(TC), 10):
    for L in range(100, 900, 100):
        a, b = np.nonzero(d64 > d64[f] + L)[0], np.nonzero(d32 > d32[f] + np.float32(L))[0]
        if len(a) and len(b) and a[0] != b[0]:
            print(f"first frame {f}, {L} m: slamfoundry ends at {a[0]}, devkit at {b[0]} "
                  f"(double distance past L by {1000 * (d64[a[0]] - d64[f] - L):.2f} mm)")
