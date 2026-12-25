"""Chapter 10, the reader's lab. Fill in the two functions, then run:

    python chapters/10-visual-odometry/exercise.py               # your functions
    python chapters/10-visual-odometry/exercise.py --reference   # slamfoundry's, which must print "all agree"

It runs the course's stereo VO (slamfoundry.vo.stereo_vo) on KITTI 00 frames 1000 to 1299 with your pose refinement
inside the tracking step and your keyframe rule, then scores the trajectory with the KITTI segment error and prints
your numbers beside the book's (results.json). Everything else (features, stereo, RANSAC, the map) is the book's.
About 30 s.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import camera as cam, datasets, vo
from slamfoundry import eval as ev


def refine_pose(T_cw, X, u, K, sigma=1.0, k=2.0, iters=10):
    """Gauss-Newton on the reprojection error with a Huber kernel at k (whitened pixels), started at T_cw (4 x 4).
    X (N, 3) world points, u (N, 2) pixels, sigma (N,) or a scalar: each residual is divided by its sigma.
    p = vo.PnP(X, u, K, sigma) gives p.residual(T) (N, 2) and p.jacobian(T) (2N, 6) for the right perturbation
    T Exp(d), d = (rho, theta), with slamfoundry.lie.exp_se3. Each iteration:
    1. e_i = |r_i| (whitened), Huber weight w_i = min(1, k / e_i)
    2. H = J^T W J and g = J^T W r with W repeating each w_i for both rows of point i
    3. d = solve(H, -g); T = T Exp(d); stop when |g| <= 1e-10 (before solving) or |d| <= 1e-10 (after the step).
    Return T and the whitened error norms |r_i| at T. With iters=0, return T_cw unchanged and its norms."""
    raise NotImplementedError("eq-vo-robust: the IRLS form of Gauss-Newton; slamfoundry.opt.huber has the weight")


def need_keyframe(rule, n_inl, n_ref, since, b_over_z=np.inf):
    """True when the current frame should become a keyframe. rule is 'every', ('ratio', tau) or ('every_n', n).
    n_inl: inliers of this frame; n_ref: inliers of the first frame tracked against the current keyframe;
    since: frames since that keyframe; b_over_z: baseline over median depth (monocular only, inf for stereo).
    Order: no keyframe while b_over_z < 0.02; then always one below 50 inliers; then the rule."""
    raise NotImplementedError("eq-vo-keyframe: ratio means n_inl < tau n_ref; every_n means since >= n")


if "--reference" in sys.argv:
    refine_pose, need_keyframe = vo.refine_pose, vo.need_keyframe
vo.refine_pose, vo.need_keyframe = refine_pose, need_keyframe     # stereo_vo and track call these by name

I0, I1 = 1000, 1300
cv2.setNumThreads(1)
KD = datasets.kitti_dir("00")
CAL = datasets.kitti_calib("00")
K = CAL["P0"][:, :3]
f, b = cam.stereo_from_P(CAL["P0"], CAL["P1"])
frames = ((cv2.imread(str(KD / "image_0" / f"{i:06d}.png"), 0), cv2.imread(str(KD / "image_1" / f"{i:06d}.png"), 0))
          for i in range(I0, I1))
T, st = vo.stereo_vo(frames, K, b)
TG = datasets.kitti_poses("00")[I0:I1]
TG = np.linalg.inv(TG[0]) @ TG                                    # both start at the identity
rows = ev.kitti_segment_errors(TG, T)
et, er = ev.rpe(TG, T, 1)

ok = compare([
    ("ex_kf", int(st["keyframe"].sum()), 0, 2),
    ("ex_lost", int(st["lost"].sum()), 0, 0),
    ("ex_segments", len(rows), 0, 0),
    ("ex_terr", f"{100 * rows[:, 2].mean():.3f}", 0, 0.05),
    ("ex_rerr", f"{np.degrees(rows[:, 3].mean()) * 100:.4f}", 0, 0.02),
    ("ex_rpe1_mm", f"{1000 * np.median(et):.2f}", 0, 0.5),
], __file__)
sys.exit(0 if ok else 1)
