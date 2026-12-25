"""Chapter 00, the reader's lab. Fill in dead_reckon and path_length below, then run

    python chapters/00-slam-problem/exercise.py               # your functions
    python chapters/00-slam-problem/exercise.py --reference   # the book's; must print "all agree"

Your path_length measures the whole of KITTI 00. Your dead_reckon chains the true relative motions of its first 100
frames, once with translation noise (2 cm per frame) and once with heading noise (0.001 rad per frame), 200 runs each
with the seed and the noise draws of validate.py. From the RMS errors it prints the growth slopes over frames 2 to 30
and the frame where heading noise overtakes translation noise, beside the book's. About 5 s.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, pose
from slamfoundry import eval as ev


def dead_reckon(T0, dT, noise_t, noise_yaw):
    """Chain the relative motions dT (K, 4, 4) from the start pose T0 (4, 4). Before step k is applied, add
    noise_t[k] (3,) to its translation and turn its rotation by noise_yaw[k] rad about the camera's y axis (down in
    KITTI). Return the K + 1 poses (K + 1, 4, 4)."""
    raise NotImplementedError(
        "eq-drift-sum: out[0] = T0; step = dT[k].copy(); step[:3, 3] += noise_t[k]; "
        "step[:3, :3] = pose.rotvec_to_R([0, noise_yaw[k], 0]) @ step[:3, :3]; out[k + 1] = out[k] @ step. "
        "The step is expressed in the frame at its start, so it multiplies on the right")


def path_length(T):
    """Distance driven up to each pose (N,), starting at 0: the running sum of the straight-line steps between
    consecutive positions T[:, :3, 3]."""
    raise NotImplementedError("path length: np.diff of the positions, np.linalg.norm along axis 1, "
                              "np.cumsum, and a 0 in front")


if "--reference" in sys.argv:
    path_length = ev.path_length

    def dead_reckon(T0, dT, noise_t, noise_yaw):   # validate.py's loop, with the start pose passed in
        out = np.empty((len(dT) + 1, 4, 4))
        out[0] = T0
        for k in range(len(dT)):
            step = dT[k].copy()
            step[:3, 3] += noise_t[k]
            step[:3, :3] = pose.rotvec_to_R([0.0, noise_yaw[k], 0.0]) @ step[:3, :3]
            out[k + 1] = out[k] @ step
        return out

T = datasets.kitti_poses("00")
dT_all = pose.inv_T(T[:-1]) @ T[1:]   # each step in the camera frame at its start
N = 101                               # frames 0 to 100 of the 4541; validate.py runs the whole sequence
dT, Tn = dT_all[:N - 1], T[:N]
sig_t, sig_r, n_runs = 0.02, 0.001, 200
rng = np.random.default_rng(0)
err_t, err_r = np.empty((n_runs, N)), np.empty((n_runs, N))
for i in range(n_runs):
    # draw the full-length noise exactly as validate.py does, so the random numbers are the same; use the first N - 1
    nt, nr = rng.normal(0, sig_t, (len(dT_all), 3)), rng.normal(0, sig_r, len(dT_all))
    A = dead_reckon(T[0], dT, nt[:N - 1], np.zeros(N - 1))
    B = dead_reckon(T[0], dT, np.zeros((N - 1, 3)), nr[:N - 1])
    err_t[i] = np.linalg.norm(A[:, :3, 3] - Tn[:, :3, 3], axis=1)
    err_r[i] = np.linalg.norm(B[:, :3, 3] - Tn[:, :3, 3], axis=1)

rms_t, rms_r = np.sqrt((err_t ** 2).mean(0)), np.sqrt((err_r ** 2).mean(0))
kw = np.arange(2, 31)                 # frames 2 to 30: the car drives straight here
ok = compare([
    ("length_m", f"{path_length(T)[-1]:.0f}", 0, 0),
    ("slope_t", f"{np.polyfit(np.log(kw), np.log(rms_t[kw]), 1)[0]:.2f}", 0, 0),
    ("slope_r", f"{np.polyfit(np.log(kw), np.log(rms_r[kw]), 1)[0]:.2f}", 0, 0),
    ("cross_frame", next((k for k in range(2, N) if rms_r[k] > rms_t[k]), -1), 0, 0),   # -1: never crossed
], __file__)
sys.exit(0 if ok else 1)
