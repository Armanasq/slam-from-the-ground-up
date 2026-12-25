"""Chapter 26, the reader's lab. Fill in the two functions below, then run

    python chapters/26-lidar-3d/exercise.py              # your functions
    python chapters/26-lidar-3d/exercise.py --reference  # slamfoundry's, which must print "all agree"

It runs scan-to-map odometry over KITTI 00 frames 100 to 159 after giving every scan one sweep of skew (the motion
taken from the ground truth), de-skews each scan with your constant-velocity function and registers it with your
scan-to-map step, and prints the errors against ground truth beside the book's (chapters/26-lidar-3d/results.json)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slamfoundry import datasets, lio, pose
from slamfoundry import eval as ev
from slamfoundry import registration as rg
from slamfoundry.lie import log_so3


def deskew_cv(P, s, T_delta, alpha=1.0, s_ref=0.5):
    raise NotImplementedError(
        "eq-deskew-cv: tau_i = alpha (s_i - s_ref) is the fraction of one frame's motion T_delta between point i and "
        "the reference time. Move point i by that fraction of the twist: rotate it by Exp(tau_i Log(R_delta)) "
        "(Rodrigues, one angle per point) and add tau_i t_delta. Return the moved points (N, 3)")


def scan_to_map_step(P, lmap, max_dist, o, k=5):
    raise NotImplementedError(
        "eq-p2pl-w: query lmap.tree for the k nearest map points of every row of P (distance_upper_bound=max_dist), "
        "keep rows whose k-th neighbour is finite, fit planes with lio.plane_fit (normal, centroid, eq-planar flag) "
        "and keep the planar ones, r = n . (p - c), weight w = (c0^2 / (c0^2 + r^2))^2 with c0 = max_dist / 3, "
        "Jacobian rows (n, (p - o) x n), and return xi = -(J^T W J)^-1 J^T W r and the number of rows used")


FRAMES = np.arange(100, 160)


def harness(deskew_cv, scan_to_map_step):
    """The measurement both runs share. Returns the book's keys and the reader's values."""
    TC, TR = datasets.kitti_poses("00"), datasets.kitti_calib("00")["T_cam0_velo"]
    TV = pose.inv_T(TR) @ TC @ TR
    lmap, poses, delta = lio.LocalMap(), [], np.eye(4)
    for n, i in enumerate(FRAMES):
        X = datasets.kitti_velodyne(i)[:, :3].astype(float)
        r = np.linalg.norm(X, axis=1)
        P = lio.kitti_vertical_correction(X[(r > 2.5) & (r < 100)])   # as validate.py's scan()
        D = pose.inv_T(TV[i]) @ TV[i + 1]                         # the true motion of this frame, used to skew
        P = lio.skew(P, rg.sweep_fraction(P, 180.0), D[:3, 3], log_so3(D[:3, :3]), 0.5, 1.0)
        if poses:
            P = deskew_cv(P, rg.sweep_fraction(P, 180.0), delta)
        merge = P[lio.keep_first_per_voxel(P, 0.5)]
        src = merge[lio.keep_first_per_voxel(merge, 1.5)]
        T = np.eye(4)
        if poses:
            T = poses[-1] @ delta                                 # constant-velocity prediction
            for _ in range(50):
                xi, _ = scan_to_map_step(pose.transform(T, src), lmap, 2.0 if n == 1 else 1.0, T[:3, 3])
                T = lio.apply_about(xi, T)
                if np.linalg.norm(xi[:3]) < 1e-4 and np.linalg.norm(xi[3:]) < 1e-4:
                    break
            delta = pose.inv_T(poses[-1]) @ T
        lmap.add(pose.transform(T, merge), T[:3, 3])
        poses.append(T)
    E = TR @ np.array(poses) @ pose.inv_T(TR)
    G = pose.inv_T(TC[FRAMES[0]]) @ TC[FRAMES]
    _, ate = ev.ate(G, E)
    rt, rr = ev.rpe(G, E, 1)
    return {"ex_ate_cm": f"{100 * ate:.2f}", "ex_rpe_med_cm": f"{100 * np.median(rt):.2f}",
            "ex_rpe_med_deg": f"{np.degrees(np.median(rr)):.3f}"}


if __name__ == "__main__":
    from _common import compare
    if "--reference" in sys.argv:
        deskew_cv, scan_to_map_step = lio.deskew_cv, lio.scan_to_map_step
    out = harness(deskew_cv, scan_to_map_step)
    rows = [("ex_ate_cm", out["ex_ate_cm"], 0, 0.011), ("ex_rpe_med_cm", out["ex_rpe_med_cm"], 0, 0.011),
            ("ex_rpe_med_deg", out["ex_rpe_med_deg"], 0, 0.0011)]
    sys.exit(0 if compare(rows, __file__) else 1)
