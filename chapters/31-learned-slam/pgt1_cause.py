"""Ledger entry 6: which rows of DPVO's V2_0x ground truth miss T_WB T_BC by more than 1e-6 m, and why."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slamfoundry import datasets
from scipy.spatial.transform import Rotation as Rot
D = os.environ["SLAM_EXTRA"] + "/dpvo/DPVO/datasets/euroc_groundtruth/"
for s in ["V2_01_easy", "V2_02_medium", "V2_03_difficult"]:
    raw = np.loadtxt(datasets.euroc_dir(s) / "state_groundtruth_estimate0" / "data.csv", delimiter=",")
    ns = raw[:, 0].astype(np.int64)
    rows = [l.split() for l in open(D + s + ".txt") if l.strip() and not l.startswith("#")]
    nt = np.array([int(r[0].split(".")[0]) for r in rows]); a = np.array([[float(x) for x in r[1:]] for r in rows])
    k = np.searchsorted(ns, nt); k = np.clip(k, 1, len(ns) - 1)
    k = np.where(np.abs(ns[k - 1] - nt) < np.abs(ns[k] - nt), k - 1, k)
    T_BC = datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml")
    p, q = raw[k, 1:4], raw[k, 4:8]                       # w x y z
    qn = np.linalg.norm(q, axis=1)
    R_unit = Rot.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()  # scipy normalises
    R_raw = R_unit * (qn ** 2)[:, None, None]             # rotation matrix built from the unnormalised quaternion
    e_unit = np.abs(a[:, :3] - (p + R_unit @ T_BC[:3, 3])).max(1)
    e_raw = np.abs(a[:, :3] - (p + R_raw @ T_BC[:3, 3])).max(1)
    Tg = datasets.euroc_groundtruth(s)[1][k]
    e_sk = np.abs(a[:, :3] - (Tg @ T_BC)[:, :3, 3]).max(1)
    print(s, f"|q|-1 max {np.abs(qn-1).max():.1e}  err unit {e_unit.max():.1e}  err raw-q {e_raw.max():.1e}  slamfoundry {e_sk.max():.1e}",
          "worst row", int(e_sk.argmax()), "of", len(a), f"dt {abs(ns[k]-nt).max()} ns")
# the loop leaves V2_03's arrays in scope
bad = np.where(e_sk > 1e-6)[0]
print("rows > 1e-6:", len(bad), bad[:20], "errors", np.round(e_sk[bad][:10] * 1e6, 1), "um")
for i in bad[:3]:
    print(rows[i][:4]); print(" csv", raw[k[i], :4], "neighbours dt", ns[k[i]-1:k[i]+2] - nt[i])
d = np.diff(ns); print("csv dt (ns): min", d.min(), "median", np.median(d), "dupes", (d == 0).sum())
i = 943
print("row 943: |q|-1", qn[i] - 1, "err unit", e_unit[i], "err raw", e_raw[i], "next worst unit", np.sort(e_unit)[-2])
print("authors q", rows[i][4:], "\n csv q", raw[k[i], 4:8])
qa = np.array([float(x) for x in rows[i][4:8]])
Rb = Rot.from_quat(q[i, [1, 2, 3, 0]]); Rc = Rb * Rot.from_matrix(T_BC[:3, :3])
qc = Rc.as_quat()[[3, 0, 1, 2]]
print(" q_WB*q_BC", qc, "angle diff to authors (deg)", np.degrees((Rot.from_quat(qa[[1,2,3,0]]).inv() * Rc).magnitude()))
print("row of min |w| in csv over file rows:", int(np.abs(q[:, 0]).argmin()), "min |w|", np.abs(q[:, 0]).min(), "; 2nd smallest", np.sort(np.abs(q[:, 0]))[1])
A = np.array([[float(x) for x in r[4:8]] for r in rows])
Rc_all = Rot.from_quat(q[:, [1, 2, 3, 0]]) * Rot.from_matrix(T_BC[:3, :3])
for name, order in (("wxyz", [1, 2, 3, 0]), ("xyzw", [0, 1, 2, 3])):
    ang = np.degrees((Rot.from_quat(A[:, order]).inv() * Rc_all).magnitude())
    print(name, "median angle diff deg", np.median(ang), "max", ang.max(), "argmax", int(ang.argmax()), "row943", ang[943])
ang = np.degrees((Rot.from_quat(A[:, [1, 2, 3, 0]]) * Rc_all).magnitude())   # file quaternion read as R_CW
print("file quaternion as the inverse (R_CW), w first: median angle deg", np.median(ang), "max", ang.max())
