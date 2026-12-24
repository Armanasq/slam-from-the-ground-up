"""Smoke test for the second implementations (GTSAM, evo), on KITTI 00 if you have it.

Criteria, written before the first run (2026-12-17):
  T1 GTSAM Pose3.Expmap equals scipy.linalg.expm of the 4x4 twist matrix, max abs diff < 1e-10, 200 random twists
     (independent: a generic matrix exponential, not a Lie-group library)
  T2 GTSAM Rot3 from Expmap equals scipy Rotation.from_rotvec, max abs diff < 1e-12
  T3 (skipped, and said so, when SLAM_KITTI is not set) KITTI 00 accounting: poses.txt has 4541 lines of 12 floats, times.txt 4541 lines, image_0 and velodyne
     4541 files each (KITTI odometry: sequence 00 has 4541 frames)
  T4 evo Sim(3) alignment of KITTI 00 ground truth, or without it of a spiral of 1000 poses, against a copy moved by a known Sim(3) (s=0.5) recovers
     the scale, |s_hat*0.5 - 1| < 1e-9, and APE translation RMSE after alignment < 1e-6 m
  T5 no warnings raised during T1 to T4
Run: .venv/bin/python tools/smoke_install.py
"""
import os, sys, warnings, copy
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

warnings.simplefilter("always")
caught = []
warnings.showwarning = lambda *a, **k: caught.append(str(a[0]))

import gtsam
from evo.core.trajectory import PoseTrajectory3D
from evo.core import metrics

KITTI = Path(os.environ["SLAM_KITTI"]) / "00" if os.environ.get("SLAM_KITTI") else None
res = {}

def hat(xi):  # GTSAM order: [omega, v]
    w, v = xi[:3], xi[3:]
    W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    M = np.zeros((4, 4)); M[:3, :3] = W; M[:3, 3] = v
    return M

rng = np.random.default_rng(0)
xis = np.hstack([rng.uniform(-3, 3, (200, 3)) / np.sqrt(3), rng.normal(0, 2, (200, 3))])
d1 = max(np.abs(gtsam.Pose3.Expmap(x).matrix() - expm(hat(x))).max() for x in xis)
d2 = max(np.abs(gtsam.Rot3.Expmap(x[:3]).matrix() - Rotation.from_rotvec(x[:3]).as_matrix()).max() for x in xis)
res["T1"] = (d1 < 1e-10, f"max diff {d1:.2e}")
res["T2"] = (d2 < 1e-12, f"max diff {d2:.2e}")

if KITTI:
    P = np.loadtxt(KITTI / "poses.txt"); t = np.loadtxt(KITTI / "times.txt")
    n_img = len(list((KITTI / "image_0").iterdir())); n_vel = len(list((KITTI / "velodyne").iterdir()))
    res["T3"] = (P.shape == (4541, 12) and t.shape == (4541,) and n_img == n_vel == 4541,
                 f"poses {P.shape}, times {t.shape}, image_0 {n_img}, velodyne {n_vel}")
    T = np.tile(np.eye(4), (len(P), 1, 1)); T[:, :3, :] = P.reshape(-1, 3, 4)
else:
    print("T3 SKIP  SLAM_KITTI is not set; T4 uses a spiral")
    t = np.arange(1000) / 10
    T = np.tile(np.eye(4), (len(t), 1, 1)); T[:, :3, :3] = Rotation.from_rotvec(np.outer(t, [0, 0, 0.3])).as_matrix()
    T[:, :3, 3] = np.c_[t * np.cos(0.3 * t), t * np.sin(0.3 * t), 0.1 * t]
# orthonormalise: the file stores 7 significant digits, evo checks SO(3) validity
U, _, Vt = np.linalg.svd(T[:, :3, :3]); T[:, :3, :3] = U @ Vt
ref = PoseTrajectory3D(poses_se3=list(T), timestamps=t)
s, R, tt = 0.5, Rotation.from_rotvec([0.3, -0.2, 1.0]).as_matrix(), np.array([10.0, -5.0, 2.0])
S = np.eye(4); S[:3, :3] = s * R; S[:3, 3] = tt
Te = np.array([S @ Ti for Ti in T]); Te[:, :3, :3] /= s  # orientation gets R only
est = PoseTrajectory3D(poses_se3=list(Te), timestamps=t)
est_al = copy.deepcopy(est)
_, _, s_hat = est_al.align(ref, correct_scale=True)
ape = metrics.APE(metrics.PoseRelation.translation_part); ape.process_data((ref, est_al))
rmse = ape.get_statistic(metrics.StatisticsType.rmse)
res["T4"] = (abs(s_hat * s - 1) < 1e-9 and rmse < 1e-6, f"s_hat*s-1 {s_hat*s-1:.2e}, RMSE {rmse:.2e} m")
res["T5"] = (not caught, f"{len(caught)} warnings {caught[:3]}")

for k, (ok, msg) in res.items():
    print(f"{k} {'PASS' if ok else 'FAIL'}  {msg}")
ok = all(v[0] for v in res.values())
print("SMOKE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
