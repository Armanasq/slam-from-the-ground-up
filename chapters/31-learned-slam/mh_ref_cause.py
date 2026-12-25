"""Ledger entry 10 test (2026-12-21): why does the R-MH_03 smoke's reference check miss by 1.3e-5 m?
Hypothesis, written before this ran: as on V2_03 (entry 6), the misses are rows where EuRoC's body rotation is near
180 deg. Prediction: every row of the authors' MH_03 file more than 1e-6 m from T_WB T_BC (nearest stamp) has
|q_w| of the body below 0.01, and no row with |q_w| >= 0.01 exceeds 1e-6 m. Same test on MH_01 as a control.
Run: python chapters/31-learned-slam/mh_ref_cause.py"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slamfoundry import datasets

D = Path(os.environ["SLAM_EXTRA"]) / "dpvo" / "DPVO" / "datasets" / "euroc_groundtruth"
for s in ["MH_01_easy", "MH_03_medium"]:
    t, T, raw = datasets.euroc_groundtruth(s)
    ns = raw[:, 0].astype(np.int64)
    a = np.loadtxt(D / f"{s}.txt")
    k = np.clip(np.searchsorted(ns, a[:, 0].astype(np.int64)), 1, len(ns) - 1)
    k = np.where(np.abs(ns[k - 1] - a[:, 0]) < np.abs(ns[k] - a[:, 0]), k - 1, k)
    e = np.abs(a[:, 1:4] - (T[k] @ datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml"))[:, :3, 3]).max(1)
    w = np.abs(raw[k, 4])
    bad = e > 1e-6
    holds = bool((w[bad] < 0.01).all() and not (e[w >= 0.01] > 1e-6).any())
    print(f"{s}: {len(a)} rows; {bad.sum()} rows > 1e-6 m (largest {e.max():.1e} m), their body |q_w| "
          f"{np.round(w[bad], 5).tolist()}; rows with |q_w| < 0.01: {(w < 0.01).sum()}; largest error among |q_w| >= 0.01: "
          f"{e[w >= 0.01].max():.1e} m; hypothesis {'holds' if holds else 'FAILS'}")

# Second test, written 2026-12-21 after the hypothesis above failed (post hoc). Entry 8: the authors' rows are poses at
# the image stamp, interpolated between the bracketing ground-truth rows. Prediction for each MH_03 row > 1e-6 m:
# linear interpolation of the cam0 positions T_WB T_BC between the bracketing rows reproduces it within 1e-9 m.
# For a row it does not reproduce: is the body position the file implies (p - R_WB t_BC, R_WB from the file's own
# quaternion) on EuRoC's trajectory at all? Each axis's position is solved for the time of the bracketing interval
# where it is reached (linear); the axes agreeing on one time would put it on the trajectory.
from scipy.spatial.transform import Rotation as Rot
s = "MH_03_medium"
t, T, raw = datasets.euroc_groundtruth(s)
ns = raw[:, 0].astype(np.int64)
T_BC = datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml")
P = (T @ T_BC)[:, :3, 3]
a = np.loadtxt(D / f"{s}.txt")
nt = np.array([int(l.split()[0].split(".")[0]) for l in (D / f"{s}.txt").read_text().splitlines() if l and l[0] != "#"])
k = np.clip(np.searchsorted(ns, nt, side="right") - 1, 0, len(ns) - 2)
w = (nt - ns[k]) / (ns[k + 1] - ns[k])
e_int = np.abs(a[:, 1:4] - ((1 - w)[:, None] * P[k] + w[:, None] * P[k + 1])).max(1)
for i in np.where(e_int > 1e-6)[0].tolist() + [708]:
    print(f"row {i}: stamp - bracket {nt[i] - ns[k[i]]} ns of {ns[k[i] + 1] - ns[k[i]]}; interpolated error {e_int[i]:.1e} m; "
          f"ground-truth step across the bracket {1e3 * np.linalg.norm(P[k[i] + 1] - P[k[i]]):.1f} mm")
R_WB = Rot.from_quat(a[0, [5, 6, 7, 4]]).inv().as_matrix() @ T_BC[:3, :3].T
pb = a[0, 1:4] - R_WB @ T_BC[:3, 3]
print("row 0 implied body position", np.round(pb, 9), "csv row 0", raw[0, 1:4])
for ax in range(3):
    seg = [j for j in range(30) if min(raw[j, 1 + ax], raw[j + 1, 1 + ax]) <= pb[ax] <= max(raw[j, 1 + ax], raw[j + 1, 1 + ax])]
    print(f"  axis {'xyz'[ax]}: reached between csv rows {seg} (first 30 rows); before row 0 if empty and outside")
