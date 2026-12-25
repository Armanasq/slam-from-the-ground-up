"""Chapter 16, F1r3 (registered 2026-12-21 after the defect found by F1r2). Written before any F1r3 run.

Question: with slamfoundry/pipeline/system.py's map-point descriptors fixed (each point keeps ORB-SLAM's distinctive descriptor of
its keyframe observations, recomputed at keyframe insertion; tracking no longer overwrites it), does the system
relocalise at real revisits it has never been judged on? F1r2's FAIL (6 of 8 on KITTI 05 and 06) stands; 05 and 06
are not reused, because the fix was designed after seeing their two failures.

Data: KITTI 00 revisits. F1 and F1r used 00 only at dropped windows judged as non-revisit gaps; F1r2 did not use 00.
Disclosed reuse: revisits.py read 00's revisit images to set d* = 2.5 m and yaw* = 10 deg (relocaliser range, with the
old descriptors) and the bag-of-words hit rate; F1's dropped window 3545..3559 lies inside 00's stretch 3276..3850,
49 frames after F1r3's gap 3474..3533. No F1r3 gap has been run before this registration.
Design: f1r2.py's, unchanged (same code through f1r2.main): same test-frame rule (first frame of every revisit stretch
and then every L + 60), same known-fail rule, runs nogap, gaps, noreloc, oracle; same statistic (pose of the frame
after the gap relative to c*, against the ground truth); same bound (95th percentile no-gap floor plus chapter 25's
ground-truth error at KITTI 00's revisits, 2.25 m and 1.68 deg, measured on this sequence); same premise (at least 3
test gaps lost in noreloc); same pass (every lost gap relocalised within the bound) and same controls (oracle
known-pass, known-fail, noreloc exceeds the bound); S1 to S4, W1. Its result stands whatever it is.
L, by construction: gapL.py --seq00 (data/gapL00.json, run with the fixed system; full run PASS, controls held):
10 non-revisit places of 00, L* = 60 (at 45, place 524 was still tracked with 111 inliers). N = ceil(30 x 3.65) + 60
= 170.
Plan from poses only (no image read): stretches 1573-1634, 2448-2463, 3294-3845, 4452-4530; test frames 1573, 2448,
3294, 3414, 3534, 3654, 3774, 4452 (8 in 4 stretches); known-fail gap 649 (t = 709). Gaps span 24 to 73 m.
Answerability: as F1r2, if all 8 pass the 95 % upper bound on the failure rate is 31 % (53 % counting stretches); it
tells "relocalises at a revisit" from "does not", not a rate, and cannot show a difference from F1r2's 6 of 8.
Smoke (--smoke): 00's first test gap (1573) and the known-fail gap, all four runs, plus B on 07. Pass: B, S1 to S4,
W1; F1r3 (smoke) is reported, not a pass criterion (as F1r2's smoke).
Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python chapters/16-keyframe-slam/f1r3.py [--smoke]
Writes data/f1r3.json (smoke/data with --smoke).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f1r2                                                     # noqa: E402

f1r2.SEQS = ("00",)
f1r2.L = json.loads((f1r2.rv.HERE / "data" / "gapL00.json").read_text())["L_star"]
f1r2.N = int(np.ceil(30 * f1r2.RV["frames_per_kf"])) + f1r2.L

if __name__ == "__main__":
    assert (f1r2.L, f1r2.N) == (60, 170), (f1r2.L, f1r2.N)      # as registered
    f1r2.main("F1r3", "registered 2026-12-21 after the defect found by F1r2", "f1r3.json")
