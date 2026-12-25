"""Chapter 11, the reader's lab. Fill in the three functions, then run:

    python chapters/11-direct-methods/exercise.py               # your functions
    python chapters/11-direct-methods/exercise.py --reference   # slamfoundry's, which must print "all agree"

Part 1 aligns five 96 x 96 templates of KITTI 00 frame 1000 to an image warped by a known affine warp, with your
inverse-compositional step and update inside the book's three-level pyramid (slamfoundry.direct.align_affine), and
scores each result by Baker and Matthews' corner error. Part 2 aligns frame 1000 to frame 1001 darkened by a known
gain and bias (I' = 0.6 I + 15), with your affine brightness terms inside the book's SE(3) alignment
(slamfoundry.direct.align_se3). Your warps, brightness and pose are printed beside the book's (results.json). About 5 s.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import camera as cam, datasets, direct, pose
from slamfoundry import features as ft


def ic_step(J, r, H):
    """eq-lk-ic: the inverse-compositional increment dp (6,) of the affine warp.
    J (N, 6): the template's steepest-descent images, one row per template pixel x (its gradient times dW/dp at p = 0).
    r (N,): I(W(x; p)) - T(x), the current image sampled through the current warp minus the template.
    H (6, 6): the Gauss-Newton Hessian of the template, J^T J, computed once before the iterations."""
    raise NotImplementedError("eq-lk-ic: one linear solve; no inverse of H is needed")


def ic_update(p, dp):
    """eq-lk-ic-update: the new warp parameters (6,) of W(x; p) o W(x; dp)^-1.
    direct.affine_matrix(p) gives the 3 x 3 matrix of a warp and direct.affine_params(A) its six parameters."""
    raise NotImplementedError("eq-lk-ic-update: compose the matrices; the increment is undone first, then p applied")


def brightness_terms(ref, a, b):
    """eq-direct-affine: with the residual r = I2(u') - (e^a I1 + b), return three arrays shaped like ref (the
    reference intensities I1): the prediction e^a I1 + b, dr/da and dr/db."""
    raise NotImplementedError("eq-direct-affine: a is the log of the gain, b the bias, in grey levels")


if "--reference" in sys.argv:
    ic_step, ic_update, brightness_terms = direct.ic_step, direct.ic_update, direct.brightness_terms
direct.ic_step, direct.ic_update, direct.brightness_terms = ic_step, ic_update, brightness_terms  # called by name

P_TRUE, SIZE = np.array([0.02, -0.015, 0.01, -0.02, 2.3, -1.6]), 96
cv2.setNumThreads(1)
KD = datasets.kitti_dir("00")
CAL = datasets.kitti_calib("00")
K = CAL["P0"][:, :3]
f, b = cam.stereo_from_P(CAL["P0"], CAL["P1"])
kimg = lambda i, c=0: cv2.imread(str(KD / f"image_{c}" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)


def template_centers(img, n=5, margin=40, stride=16):
    """The book's template choice (validate.py): greedily by the smaller eigenvalue of the structure tensor."""
    gx, gy = ft.scharr(img.astype(float))
    A, B, C = [cv2.boxFilter(x, -1, (SIZE, SIZE), normalize=False) for x in (gx * gx, gx * gy, gy * gy)]
    lam, h = ft.min_eig(A, B, C), SIZE // 2 + margin
    cand = [(lam[y, x], x, y) for y in range(h, img.shape[0] - h, stride) for x in range(h, img.shape[1] - h, stride)]
    out = []
    for _, x, y in sorted(cand, reverse=True):
        if all(abs(x - a) >= SIZE or abs(y - b_) >= SIZE for a, b_ in out):
            out.append((x, y))
        if len(out) == n:
            break
    return np.array(out, float)


def warped_image(img, c, p):
    """I with I(c + W(x - c; p)) = img(x), by OpenCV's cubic warpAffine."""
    S = np.array([[1, 0, c[0]], [0, 1, c[1]], [0, 0, 1.0]])
    M = S @ np.linalg.inv(direct.affine_matrix(p)) @ np.linalg.inv(S)
    return cv2.warpAffine(img.astype(np.float32), M[:2].astype(np.float32), img.shape[::-1],
                          flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT).astype(float)


rows = []
img = kimg(1000)
for n, c in enumerate(template_centers(img)):                           # part 1
    p, _ = direct.align_affine(img.astype(float), warped_image(img, c, P_TRUE), c, SIZE, np.zeros(6), "ic", levels=3,
                               iters=30)
    rows.append((f"ex_w{n}", f"{direct.corner_rms(p, P_TRUE, SIZE):.4f}", 0, 0.002))
DP = np.array([0.05, -0.03, 0.02, 0.04, 3.0, -2.0])                    # one composition, no iterations to hide in
rows.append(("ex_upd", f"{direct.corner_rms(direct.ic_update(P_TRUE, DP), P_TRUE, SIZE):.4f}", 0, 0.0005))
L = kimg(1000)                                                           # part 2
u, z = direct.select_points(L, direct.stereo_depth(L, kimg(1000, 1), f, b))
Lg = np.clip(np.round(0.6 * kimg(1001).astype(float) + 15), 0, 255).astype(np.uint8)
T, (a, b_), _ = direct.align_se3(L, Lg, u, z, K)
rows += [("ex_a", f"{a:.4f}", 0, 0.002), ("ex_b", f"{b_:.3f}", 0, 0.2)]
rows += [(k, f"{1000 * x:.2f}", 0, 0.5) for k, x in zip(("ex_tx", "ex_ty", "ex_tz"), T[:3, 3])]
rows.append(("ex_rdeg", f"{np.degrees(pose.rotation_angle(T[:3, :3])):.4f}", 0, 0.003))
sys.exit(0 if compare(rows, __file__) else 1)
