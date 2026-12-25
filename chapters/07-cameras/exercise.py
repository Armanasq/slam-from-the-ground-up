"""Chapter 07, the reader's lab. Fill in the four functions, then run:

    python chapters/07-cameras/exercise.py               # your functions
    python chapters/07-cameras/exercise.py --reference   # slamfoundry's, which must print "all agree"

It projects a point through EuRoC cam0, undistorts the image corner, and scores stereo depth on KITTI 00 frame 0
against the Velodyne, then prints your numbers beside the book's (results.json).
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import camera as cam, datasets, pose


def distort(xn, dist):
    """Undistorted normalised (N, 2) to distorted normalised (N, 2), radial-tangential, dist = (k1, k2, p1, p2)."""
    raise NotImplementedError("eq-radtan: radial factor 1 + k1 r^2 + k2 r^4, then the two tangential terms")


def project(X, K, dist):
    """Camera-frame points (N, 3) to pixels (N, 2): normalise, distort, then apply K."""
    raise NotImplementedError("eq-pinhole: x = X/Z, y = Y/Z; distort; u = fx xd + cx, v = fy yd + cy")


def undistort(xd, dist, iters=20):
    """Distorted normalised (N, 2) to undistorted normalised (N, 2)."""
    raise NotImplementedError("eq-undistort-newton: start at xd, Newton steps with the 2x2 Jacobian of distort() "
                              "(a finite-difference Jacobian is fine)")


def depth_from_disparity(d, f, b):
    """Disparity (px) to depth (m); NaN where d <= 0 or d is NaN."""
    raise NotImplementedError("eq-depth-disparity: z = f b / d")


if "--reference" in sys.argv:
    distort = lambda xn, dist: cam.distort(xn, dist)                    # noqa: E731
    project = cam.project
    undistort = lambda xd, dist, iters=20: cam.undistort(xd, dist, iters=iters)[0]   # noqa: E731
    depth_from_disparity = cam.depth_from_disparity

# ---- EuRoC cam0: one projection and the undistorted image corner
K, D, _, _ = cam.euroc_camera()
u, v = project(np.array([[0.7, 0.45, 1.0]]), K, D)[0]
xe = undistort(cam.pixel_to_normalised(np.array([[0.0, 0.0]]), K), D)
shift = np.linalg.norm(xe[0] * [K[0, 0], K[1, 1]] + K[:2, 2])

# ---- KITTI 00 frame 0: SGBM depth against the Velodyne, 5 to 20 m
cal = datasets.kitti_calib("00")
f, b = cam.stereo_from_P(cal["P0"], cal["P1"])
L = (datasets.kitti_image(0, 0) * 255).round().astype(np.uint8)
Rr = (datasets.kitti_image(0, 1) * 255).round().astype(np.uint8)
disp = cam.sgbm_disparity(L, Rr)
Xc = pose.transform(cal["T_cam0_velo"], datasets.kitti_velodyne(0)[:, :3])
Xc = Xc[Xc[:, 2] > 1.0]
uv = cam.project(Xc, cal["P0"][:, :3])
ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
inside = (ui >= 0) & (ui < L.shape[1]) & (vi >= 0) & (vi < L.shape[0])
zv = Xc[inside, 2]
zs = depth_from_disparity(disp[vi[inside], ui[inside]], f, b)
m = np.isfinite(zs) & (zv >= 5) & (zv < 20)
e = zs[m] - zv[m]

ok = compare([
    ("ex_proj_u", f"{u:.6f}", 0, 1e-5),
    ("ex_proj_v", f"{v:.6f}", 0, 1e-5),
    ("ex_undist_x", f"{xe[0, 0]:.8f}", 0, 1e-7),
    ("ex_undist_y", f"{xe[0, 1]:.8f}", 0, 1e-7),
    ("ex_corner_shift_px", f"{shift:.6f}", 0, 1e-4),
    ("ex_k0_n", int(m.sum()), 0, 0),
    ("ex_k0_med_m", f"{np.median(e):.6f}", 0, 1e-5),
    ("ex_k0_spread_m", f"{1.4826 * np.median(np.abs(e - np.median(e))):.6f}", 0, 1e-5),
], __file__)
sys.exit(0 if ok else 1)
