"""Chapter 08, the reader's lab. Fill in the two functions, then run:

    python chapters/08-features/exercise.py               # your functions
    python chapters/08-features/exercise.py --reference   # slamfoundry's, which must print "all agree"

It computes the Harris response of KITTI 00 frame 1000 and counts its corners, then matches ORB features between
EuRoC V2_01 cam0 frames 700 and 701, labels every candidate match by the ground-truth epipolar geometry, and scores
your ratio test by precision and recall against the book's numbers (results.json).
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import camera as cam, datasets, features as ft, pose


def harris_response(img, block=3, k=0.04):
    """Harris response of every pixel of a uint8 image, in grey levels^4 per pixel^4.
    Gradients: Sobel divided by 8, borders reflected without repeating the edge pixel (scipy mode "mirror").
    Window: the plain sum over block x block pixels around each pixel."""
    raise NotImplementedError("eq-structure-tensor then eq-harris: sum gx^2, gx gy, gy^2 over the window, "
                              "then det - k trace^2 (scipy.ndimage.correlate1d and uniform_filter help)")


def ratio_test(dist, r=0.8):
    """dist: (N, 2) distances to the nearest and second-nearest descriptor. True where the match is kept."""
    raise NotImplementedError("eq-ratio: keep when nearest < r times second nearest")


if "--reference" in sys.argv:
    harris_response = lambda img, block=3, k=0.04: ft.harris(*ft.structure_tensor(img, block), k)  # noqa: E731
    ratio_test = ft.ratio_test

# ---- Harris on KITTI 00 frame 1000: the strongest response and the number of corners (3x3 maxima above 1 %)
img = cv2.imread(str(datasets.kitti_dir() / "image_0" / "001000.png"), cv2.IMREAD_GRAYSCALE)
Hr = harris_response(img)
n_corners = int(((Hr > 0.01 * Hr.max()) & (Hr == ndimage.maximum_filter(Hr, 3))).sum())

# ---- ORB matches of EuRoC frames 700 and 701, labelled by ground truth (tau = 2 px times the keypoint scale)
K, D, _, _ = cam.euroc_camera()
_, files, T_RC, _ = ft.euroc_camera_poses()
ka, da = cv2.ORB_create(2000).detectAndCompute(cv2.imread(str(files[700]), cv2.IMREAD_GRAYSCALE), None)
kb, db = cv2.ORB_create(2000).detectAndCompute(cv2.imread(str(files[701]), cv2.IMREAD_GRAYSCALE), None)
idx, dist = ft.knn(ft.hamming(da, db), 2)


def undistorted(kps):
    xn, _ = cam.undistort(cam.pixel_to_normalised(np.array([k.pt for k in kps]), K), D)
    return xn @ K[:2, :2].T + K[:2, 2]


u1, u2 = undistorted(ka), undistorted(kb)[idx[:, 0]]
scale = np.maximum([1.2 ** k.octave for k in ka], np.array([1.2 ** k.octave for k in kb])[idx[:, 0]])
F = ft.fundamental(pose.inv_T(T_RC[700]) @ T_RC[701], K, K)
inlier = ft.epipolar_distance(F, u1, u2) <= 2.0 * scale
keep = np.asarray(ratio_test(dist, 0.8), bool)

ok = compare([
    ("ex_harris_max", f"{Hr.max():.6e}", 1e-6, 0),
    ("ex_harris_n", n_corners, 0, 0),
    ("ex_n_inl", int(inlier.sum()), 0, 0),
    ("ex_n_acc", int(keep.sum()), 0, 0),
    ("ex_precision", f"{np.mean(inlier[keep]):.6f}", 0, 1e-6),
    ("ex_recall", f"{(keep & inlier).sum() / inlier.sum():.6f}", 0, 1e-6),
], __file__)
sys.exit(0 if ok else 1)
