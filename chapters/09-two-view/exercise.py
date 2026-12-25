"""Chapter 09, the reader's lab. Fill in the two functions, then run:

    python chapters/09-two-view/exercise.py               # your functions
    python chapters/09-two-view/exercise.py --reference   # slamfoundry's, which must print "all agree"

It matches SIFT features between KITTI 00 frames 1000 and 1002, keeps the inliers of the course's RANSAC, fits the
fundamental matrix to them with your normalised eight-point algorithm, turns it into a pose and scores that pose
against the ground truth. Then it triangulates the same matches with your linear triangulation and the ground-truth
pose. Your numbers are printed beside the book's (results.json).
"""
import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import camera as cam, datasets, features as ft, pose, twoview as tv


def eight_point(u1, u2):
    """F (3 x 3) with u1~^T F u2~ = 0 from N >= 8 pixel matches u1, u2 (N, 2); u~ is u with a 1 appended.
    1. Normalise each image's points: centroid to the origin, mean distance from it sqrt(2) (a similarity T).
    2. One row per match: kron(y1~, y2~), so that the row times F flattened row by row is y1~^T F y2~.
    3. F is the right singular vector of the smallest singular value, reshaped 3 x 3 row by row.
    4. Undo the normalisation: F = T1^T F T2. 5. Set the smallest singular value to zero (rank 2)."""
    raise NotImplementedError("eq-hartley-T, eq-eight-row, eq-eight-point: np.linalg.svd gives the null vector")


def triangulate_linear(T12, x1, x2):
    """Points (N, 3) in camera 1 from normalised coordinates x1, x2 (N, 2). T12 maps camera 2 into camera 1
    (X1 = R X2 + t), so the cameras are P1 = [I | 0] and P2 = [R^T | -R^T t]."""
    raise NotImplementedError("eq-tri-linear: rows x P[2] - P[0] and y P[2] - P[1] of each camera; "
                              "the null vector of the 4 x 4 system, divided by its last entry")


if "--reference" in sys.argv:
    eight_point = lambda u1, u2: tv.eight_point(u1, u2, normalise=True)  # noqa: E731
    triangulate_linear = tv.triangulate_linear


def ang(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


# ---- SIFT matches of KITTI 00 frames 1000 and 1002 (as chapter 08: 2000 features, ratio test at 0.8)
cv2.setNumThreads(1)
img = lambda i: cv2.imread(str(datasets.kitti_dir() / "image_0" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
sift = cv2.SIFT_create(2000)
k1, d1 = sift.detectAndCompute(img(1000), None)
k2, d2 = sift.detectAndCompute(img(1002), None)
m = [a for a, b in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2) if a.distance < 0.8 * b.distance]
u1, u2 = np.array([k1[a.queryIdx].pt for a in m]), np.array([k2[a.trainIdx].pt for a in m])

K = datasets.kitti_calib("00")["P0"][:, :3]
x1, x2 = cam.pixel_to_normalised(u1, K), cam.pixel_to_normalised(u2, K)
_, inl, _ = tv.ransac_essential(x1, x2, K, 1.0, 0.999, rng=np.random.default_rng(0))   # the book's inliers

# ---- your eight-point on the inliers: F in pixels, then E = K^T F K, then the pose with the cheirality test
F = eight_point(u1[inl], u2[inl])
T = tv.relative_pose(K.T @ F @ K, x1[inl], x2[inl])[0]
TK = datasets.kitti_poses("00")
Tg = pose.inv_T(TK[1000]) @ TK[1002]

# ---- your triangulation with the ground-truth pose
X = triangulate_linear(Tg, x1[inl], x2[inl])
front = (X[:, 2] > 0) & (((X - Tg[:3, 3]) @ Tg[:3, :3])[:, 2] > 0)

ok = compare([
    ("ex_n_inl", int(inl.sum()), 0, 0),
    ("ex_epi", f"{np.median(ft.epipolar_distance(F, u1[inl], u2[inl])):.6f}", 1e-4, 1e-6),
    ("ex_rot_err", f"{np.degrees(pose.rotation_angle(T[:3, :3].T @ Tg[:3, :3])):.6f}", 1e-3, 1e-5),
    ("ex_dir_err", f"{ang(T[:3, 3], Tg[:3, 3]):.6f}", 1e-3, 1e-5),
    ("ex_tri_z", f"{np.median(X[:, 2]):.6f}", 1e-6, 1e-6),
    ("ex_tri_front", int(front.sum()), 0, 0),
], __file__)
sys.exit(0 if ok else 1)
