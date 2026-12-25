"""Chapter 27, the reader's lab: Doppler ego-velocity by least squares.

Fill in doppler_ls below, then run
    python chapters/27-radar-events/exercise.py
It simulates the same radar returns as the chapter (every 50th frame of KITTI 00, same random seeds), solves for the
sensor velocity with your function, once on all returns and once on the returns RANSAC kept, and prints your median
errors against the ground truth beside the book's. With --reference it uses slamfoundry's function; that run must print
"all agree".
"""
import os
import sys
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, exotic as ex


def doppler_ls(u, vr):
    """Velocity v (3,) of the sensor from N static returns: unit rays u (N, 3) and radial velocities vr (N,),
    with vr = d(range)/dt, positive when the target recedes.
    eq-doppler: each return gives one linear equation in v. Stack them and solve in the least-squares sense."""
    raise NotImplementedError("eq-doppler: write vr_i as a dot product of u_i with v (mind the sign), stack the N rows "
                              "into A v = vr, and solve with np.linalg.lstsq")


if "--reference" in sys.argv:
    doppler_ls = ex.doppler_ls   # noqa: F811

cfg = ex.RADAR
T, t = datasets.kitti_poses("00"), datasets.kitti_times("00")
TV = T @ datasets.kitti_calib("00")["T_cam0_velo"]
err_all, err_inl = [], []
for k in range(50, len(T) - 1, 50):
    v_gt, _ = ex.body_rates(TV, t, k)
    P = datasets.kitti_velodyne(k)[:, :3].astype(float)
    r = np.linalg.norm(P, axis=1)
    P = P[(np.abs(np.arctan2(P[:, 1], P[:, 0])) < cfg["fov_az"]) & (np.abs(np.arcsin(P[:, 2] / r)) < cfg["fov_el"])
          & (r > cfg["r_min"]) & (r < cfg["r_max"])]
    rng = np.random.default_rng(k)                    # the chapter's seed for frame k
    s = ex.radar_scan(P, v_gt, rng)
    u = ex.unit_rays(s["az"], s["el"])
    err_all.append(np.linalg.norm(doppler_ls(u, s["vr"]) - v_gt))
    _, inl = ex.doppler_ransac(u, s["vr"], 0.5, 100, rng)     # which returns look static
    err_inl.append(np.linalg.norm(doppler_ls(u[inl], s["vr"][inl]) - v_gt))

print(f"{len(err_all)} frames of KITTI 00")
ok = compare([("ex_err_rs_med_ms", f"{np.median(err_inl):.6f}", 1e-4, 1e-6),
              ("ex_err_ls_med_ms", f"{np.median(err_all):.6f}", 1e-4, 1e-6)], __file__)
sys.exit(0 if ok else 1)
