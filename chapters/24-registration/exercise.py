"""Chapter 24, the reader's lab. Fill in the two functions below, then run

    python chapters/24-registration/exercise.py              # your functions
    python chapters/24-registration/exercise.py --reference  # slamfoundry's, which must print "all agree"

It registers KITTI 00 scan 1 to scan 0 and scan 2 to scan 0 with point-to-plane ICP from the identity, using your
association and your Gauss-Newton step, and prints the errors against ground truth beside the book's
(chapters/24-registration/results.json)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, pose
from slamfoundry import registration as rg


def associate(P, tree, max_dist):
    raise NotImplementedError(
        "eq-nn: query the target's k-d tree (scipy cKDTree) for the nearest neighbour of every row of P, with "
        "distance_upper_bound=max_dist; misses come back with distance inf. Return two integer arrays (i, j): "
        "P[i] is paired with target point j")


def point_to_plane_step(P, Q, N):
    raise NotImplementedError(
        "eq-p2pl and eq-p2pl-jac: residual r_i = n_i . (p_i - q_i); Jacobian row (n_i, p_i x n_i) for the update "
        "xi = (rho, phi); H = J^T J; return xi = -H^-1 J^T r and H")


if "--reference" in sys.argv:
    associate, point_to_plane_step = rg.associate, rg.point_to_plane_step


def icp(src, tgt, max_dist=2.0, max_iter=60, tol=1e-6):
    """The loop of slamfoundry.registration.register for method 'point_to_plane', written out."""
    T = np.eye(4)
    for _ in range(max_iter):
        P = pose.transform(T, src.P)
        i, j = associate(P, tgt.tree, max_dist)
        xi, _ = point_to_plane_step(P[i], tgt.P[j], tgt.N[j])
        T = rg.apply_update(xi, T)
        if np.linalg.norm(xi[:3]) < tol and np.linalg.norm(xi[3:]) < tol:
            break
    return T


TC, TR = datasets.kitti_poses("00"), datasets.kitti_calib("00")["T_cam0_velo"]


def cloud(i, voxel):
    X = datasets.kitti_velodyne(i)[:, :3].astype(float)
    return rg.Cloud(rg.voxel_downsample(X[np.linalg.norm(X, axis=1) > 2.5], voxel))


tgt = cloud(0, 0.5)
rows = []
for g in (1, 2):
    T = icp(cloud(g, 1.0), tgt)
    te, re = rg.pose_error(T, rg.kitti_velo_relative(TC, TR, 0, g))
    rows += [(f"ex_g{g}_terr_m", f"{te:.4f}", 0, 0.0011), (f"ex_g{g}_rerr_deg", f"{np.degrees(re):.4f}", 0, 0.0011)]
sys.exit(0 if compare(rows, __file__) else 1)
