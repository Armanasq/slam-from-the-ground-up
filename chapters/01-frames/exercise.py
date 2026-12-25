"""Chapter 01, the reader's lab. Fill in inv_T, compose and quat_to_R below, then run

    python chapters/01-frames/exercise.py               # your functions
    python chapters/01-frames/exercise.py --reference   # the book's; must print "all agree"

Your inv_T and compose place camera 0 in the Velodyne frame from KITTI's calib.txt and turn every pose of KITTI 00
into a step in the earlier camera frame, whose median forward share is the K3 statistic. Your quat_to_R reads the
EuRoC V2_01 ground-truth quaternions and predicts gravity in the body frame: the K4 window (three samples, the check
that fails), the two wrong readings of K5, and the 0.5 s blocks over the whole sequence. Each number is printed
beside the book's. About 3 s.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, pose


def inv_T(T):
    """Inverse of a rigid transform (4, 4), or of a stack of them (..., 4, 4), without a general matrix inverse."""
    raise NotImplementedError("eq-compose: T_BA = [[R^T, -R^T t], [0, 1]]; on a stack, transpose the last two axes "
                              "(np.swapaxes) and use np.einsum or @ with t[..., None]")


def compose(T_ab, T_bc):
    """T_AC from T_AB and T_BC, single (4, 4) or stacks (..., 4, 4)."""
    raise NotImplementedError("eq-compose: the inner subscripts cancel, T_AC = T_AB T_BC (np.matmul works on stacks)")


def quat_to_R(q):
    """Rotation matrix (3, 3) of a Hamilton quaternion q = (w, x, y, z), scalar first as in EuRoC; normalise q first."""
    raise NotImplementedError("Hamilton, scalar first: first row 1 - 2(y^2 + z^2), 2(xy - wz), 2(xz + wy); "
                              "check your matrix on q = (cos 45 deg, 0, 0, sin 45 deg), which must turn x into y")


if "--reference" in sys.argv:
    inv_T, quat_to_R = pose.inv_T, pose.quat_to_R
    compose = np.matmul


def angle_deg(x, y):
    return np.degrees(np.arccos(np.clip(x @ y / np.linalg.norm(x) / np.linalg.norm(y), -1, 1)))


# ---- KITTI: camera 0 in the Velodyne frame, and the forward axis (K3)
Tcv = datasets.kitti_calib("00")["T_cam0_velo"]
T = datasets.kitti_poses("00")
d = compose(inv_T(T[:-1]), T[1:])[:, :3, 3]
moving = np.linalg.norm(d, axis=1) > 0.5
fwd = np.median(d[moving, 2] / np.linalg.norm(d[moving], axis=1))

# ---- EuRoC: gravity in the body frame (K4, K5), selection as in validate.py
tg, _, raw = datasets.euroc_groundtruth()
ti, gyro, acc = datasets.euroc_imu()
j = np.searchsorted(ti, tg)
ok = j < len(ti)
still = ok.copy()
still[ok] = (np.linalg.norm(raw[ok, 8:11], axis=1) < 0.02) & (np.linalg.norm(gyro[j[ok]], axis=1) < 0.05)
idx = np.nonzero(still)[0]
idx = idx[tg[idx] < tg[idx[0]] + 1.0]
a = (acc[j[idx]] - raw[idx, 14:17]).mean(0)
z = np.array([0.0, 0.0, 1.0])
g = {name: angle_deg(a, np.mean([quat_to_R(f(q)).T @ z for q in raw[idx, 4:8]], axis=0))
     for name, f in [("ok", lambda q: q), ("conj", lambda q: q * [1, -1, -1, -1]), ("xyzw", lambda q: np.roll(q, -1))]}

# ---- the same prediction over the whole sequence, motion included, in 0.5 s blocks (the diagnostic after K4)
Rg = np.array([quat_to_R(q) for q in raw[:, 4:8]])
fp = np.einsum("nji,nj->ni", Rg, np.gradient(raw[:, 8:11], tg, axis=0) + [0, 0, 9.81])
fm = acc[np.clip(j, 0, len(ti) - 1)] - raw[:, 14:17]
nb = len(tg) // 100
P, M = fp[:nb * 100].reshape(nb, 100, 3).mean(1), fm[:nb * 100].reshape(nb, 100, 3).mean(1)
blocks = np.degrees(np.arccos(np.clip((P * M).sum(1) / np.linalg.norm(P, axis=1) / np.linalg.norm(M, axis=1), -1, 1)))

ok = compare([
    ("velo_in_cam_m", ", ".join(f"{x:.2f}" for x in inv_T(Tcv)[:3, 3]), 0, 0),
    ("fwd_median", f"{fwd:.4f}", 0, 0),
    ("g_angle_deg", f"{g['ok']:.2f}", 0, 0),
    ("g_conj_deg", f"{g['conj']:.0f}", 0, 0),
    ("g_xyzw_deg", f"{g['xyzw']:.0f}", 0, 0),
    ("diag_median_deg", f"{np.median(blocks):.2f}", 0, 0),
], __file__)
sys.exit(0 if ok else 1)
