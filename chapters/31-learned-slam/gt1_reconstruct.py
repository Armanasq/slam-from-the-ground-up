"""GT1 (open): rebuild the authors' ground-truth files from EuRoC's, by every candidate transformation.
Written 2026-12-21, after the owner's direction ("establish sufficiency, not plausibility"), before it was run.

Facts measured first (asserted below): every row of DPVO's datasets/euroc_groundtruth/V2_0x.txt is stamped at a cam0
image time (cam0/data.csv), not at a ground-truth time; the file holds exactly the cam0 images inside the ground
truth's time span; 1944 of its rows (672 + 693 + 579) are images whose stamp is 256 ns before or after the nearest
ground-truth stamp (EuRoC's own camera and ground-truth clocks; nothing on the authors' side). Columns 0 to 6 print 10
decimals; column 7 prints 12 significant digits (Python 2 str(float), e.g. 5.00376337105e-05).
Candidates, crossed: (time) pose at the image stamp by the nearest ground-truth row, or by linear interpolation
between the bracketing rows with the weight in int64 ns or float64 s; (rotation) slerp, normalised lerp, linear
interpolation of the absolute rotation vectors, or of absolute xyz Euler angles; (where) body poses interpolated then
moved to cam0, or cam0 poses interpolated; (quaternion of R_CW, w >= 0) scipy, transformations.py's eigenvector
method (isprecise=False) or its Shepperd branch (isprecise=True), from the inverted 4x4 T_WB T_BC.
[The rotation-vector and Euler candidates and the transformations.py extractors were added on 2026-12-21 after the
first version of this script ran with slerp/nlerp and scipy only, best 4616 of 6439 rows.]
Criterion (pass for a candidate): every row of all three files, all 7 numbers, within half a unit of the row's last
printed digit (0.5 x 10^-decimals) plus 1e-13 of float64 slack; quaternions up to one sign per row.
If one candidate passes, GT1's mechanism is established; otherwise the best candidate's misses are counted by
category. Run: python chapters/31-learned-slam/gt1_reconstruct.py"""
import itertools
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slamkit import datasets

DPVO = Path(os.environ.get("DPVO_DIR", Path(os.environ["SLAM_EXTRA"]) / "dpvo" / "DPVO"))
SEQS = ["V2_01_easy", "V2_02_medium", "V2_03_difficult"]


def quat_from_matrix(M, isprecise):
    """transformations.py (C. Gohlke) quaternion_from_matrix, w x y z, w >= 0; also inside evo and ROS tf."""
    if isprecise:
        q = np.empty(4)
        t = np.trace(M)
        if t > M[3, 3]:
            q[0], q[3], q[2], q[1] = t, M[1, 0] - M[0, 1], M[0, 2] - M[2, 0], M[2, 1] - M[1, 2]
        else:
            i, j, k = 0, 1, 2
            if M[1, 1] > M[0, 0]:
                i, j, k = 1, 2, 0
            if M[2, 2] > M[i, i]:
                i, j, k = 2, 0, 1
            t = M[i, i] - (M[j, j] + M[k, k]) + M[3, 3]
            q[i], q[j], q[k], q[3] = t, M[i, j] + M[j, i], M[k, i] + M[i, k], M[k, j] - M[j, k]
            q = q[[3, 0, 1, 2]]
        q *= 0.5 / math.sqrt(t * M[3, 3])
    else:
        m = M[:3, :3]
        K = np.array([[m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
                      [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
                      [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
                      [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]]]) / 3.0
        w, V = np.linalg.eigh(K)
        q = V[[3, 0, 1, 2], np.argmax(w)]
    return -q if q[0] < 0 else q


def load(s):
    f = DPVO / "datasets" / "euroc_groundtruth" / f"{s}.txt"
    rows = [l.split() for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")]
    nt = np.array([int(r[0].split(".")[0]) for r in rows], np.int64)
    a = np.array([[float(x) for x in r[1:8]] for r in rows])
    dec = lambda x: len(x.lower().split("e")[0].split(".")[1]) - (int(x.lower().split("e")[1]) if "e" in x.lower() else 0)
    tol = np.array([[0.5 * 10.0 ** -dec(x) for x in r[1:8]] for r in rows]) + 1e-13
    gt = datasets.euroc_dir(s) / "state_groundtruth_estimate0" / "data.csv"
    raw = np.loadtxt(gt, delimiter=",")
    ns = np.array([int(l.split(",")[0]) for l in gt.read_text().splitlines() if l and not l.startswith("#")], np.int64)
    cam = np.array([int(l.split(",")[0]) for l in (datasets.euroc_dir(s) / "cam0" / "data.csv").read_text().splitlines()
                    if l and not l.startswith("#")], np.int64)
    assert np.array_equal(nt, cam[(cam >= ns[0]) & (cam <= ns[-1])]), "file is not the cam0 images inside the gt span"
    return nt, a, tol, raw, ns


def candidate(raw, ns, nt, T_BC, time, rot, where, conv):
    p = raw[:, 1:4]
    R = Rot.from_quat(raw[:, [5, 6, 7, 4]])                         # scipy normalises EuRoC's 6-decimal quaternions
    if where == "camera":
        p, R = p + R.apply(T_BC[:3, 3]), R * Rot.from_matrix(T_BC[:3, :3])
    k = np.clip(np.searchsorted(ns, nt, side="right") - 1, 0, len(ns) - 2)
    if time == "nearest":
        w = (nt - ns[k] > ns[k + 1] - nt).astype(float)            # 0 or 1: the nearer bracketing row
    elif time == "int ns":
        w = (nt - ns[k]) / (ns[k + 1] - ns[k])
    else:
        t, tg = nt * 1e-9, ns * 1e-9
        w = (t - tg[k]) / (tg[k + 1] - tg[k])
    k1 = np.minimum(k + 1, len(ns) - 1)
    P = (1 - w)[:, None] * p[k] + w[:, None] * p[k1]
    if rot == "slerp":
        RI = R[k] * Rot.from_rotvec(w[:, None] * (R[k].inv() * R[k1]).as_rotvec())
    elif rot == "nlerp":
        qa, qb = R[k].as_quat(), R[k1].as_quat()
        qb *= np.sign(np.sum(qa * qb, 1))[:, None]
        RI = Rot.from_quat((1 - w)[:, None] * qa + w[:, None] * qb)
    elif rot == "rotvec":
        v = R.as_rotvec()
        RI = Rot.from_rotvec((1 - w)[:, None] * v[k] + w[:, None] * v[k1])
    else:
        e = R.as_euler("xyz")
        RI = Rot.from_euler("xyz", (1 - w)[:, None] * e[k] + w[:, None] * e[k1])
    if where == "body":
        P = P + RI.apply(T_BC[:3, 3])
        RWC = RI.as_matrix() @ T_BC[:3, :3]
    else:
        RWC = RI.as_matrix()
    M = np.tile(np.eye(4), (len(nt), 1, 1))
    M[:, :3, :3], M[:, :3, 3] = RWC, P
    Mi = np.linalg.inv(M)
    if conv == "scipy":
        Q = Rot.from_matrix(Mi[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
    elif conv == "eig":                                             # transformations.py, isprecise=False, batched
        m = Mi[:, :3, :3]
        K = np.zeros((len(nt), 4, 4))
        K[:, 0, 0] = m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2]
        K[:, 1, 0], K[:, 1, 1] = m[:, 0, 1] + m[:, 1, 0], m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2]
        K[:, 2, 0], K[:, 2, 1], K[:, 2, 2] = m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1], m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1]
        K[:, 3] = np.stack([m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1],
                            m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]], 1)
        w_, V = np.linalg.eigh(K / 3.0)                             # lower triangle, as numpy.linalg.eigh reads
        Q = V[np.arange(len(nt)), :, np.argmax(w_, 1)][:, [3, 0, 1, 2]]
        Q[Q[:, 0] < 0] *= -1
    else:
        Q = np.array([quat_from_matrix(x, True) for x in Mi])
    return np.column_stack([P, Q])


data = {s: load(s) for s in SEQS}
results = []
for time, rot, where, conv in itertools.product(["nearest", "int ns", "float s"], ["slerp", "nlerp", "rotvec", "euler"],
                                                ["body", "camera"], ["scipy", "eig", "precise"]):
    if time == "nearest" and rot != "slerp":
        continue                                                    # no interpolation, rotation scheme irrelevant
    per = {}
    for s in SEQS:
        nt, a, tol, raw, ns = data[s]
        out = candidate(raw, ns, nt, datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml"), time, rot, where, conv)
        out[:, 3:] *= np.where(np.sum(out[:, 3:] * a[:, 3:7], 1) < 0, -1, 1)[:, None]
        err = np.abs(out - a)
        per[s] = {"ok": (err <= tol).all(1), "err": err, "unm": ~np.isin(nt, ns)}
    nok = sum(int(v["ok"].sum()) for v in per.values())
    results.append(((time, rot, where, conv), nok, per))
    print(f"{time:7s} {rot:6s} {where:6s} {conv:7s}: rows reproduced {nok}/6439; stamp-unmatched "
          f"{sum(int((v['ok'] & v['unm']).sum()) for v in per.values())}/1944", flush=True)

cand, nok, per = max(results, key=lambda r: r[1])
print(f"\nbest: {cand}, {nok} of 6439 rows")
cats = {}
for s in SEQS:
    nt, a, tol, raw, ns = data[s]
    v = per[s]
    bad = ~v["ok"]
    pos = (v["err"][:, :3] > tol[:, :3]).any(1)
    small_w = np.abs(a[:, 3]) < 0.1
    for name, m in [("unmatched, reproduced", v["unm"] & ~bad),
                    ("unmatched, missed, quaternion only, camera |q_w| < 0.1", v["unm"] & bad & ~pos & small_w),
                    ("unmatched, missed, quaternion only, camera |q_w| >= 0.1", v["unm"] & bad & ~pos & ~small_w),
                    ("unmatched, missed, position", v["unm"] & bad & pos),
                    ("matched, missed, quaternion only, camera |q_w| < 0.1", ~v["unm"] & bad & ~pos & small_w),
                    ("matched, missed, other", ~v["unm"] & bad & ~(~pos & small_w))]:
        cats.setdefault(name, {})[s] = int(m.sum())
    for i in np.where(bad & ~(small_w & ~pos))[0][:6]:
        r = v["err"][i] / tol[i]
        print(f"  {s} row {i}: unmatched {bool(v['unm'][i])}, worst column {int(r.argmax())} at {r.max():.2f} x half-digit")
for name, c in cats.items():
    print(f"{name}: {c}, sum {sum(c.values())}")
n_unm = sum(c for name, d in cats.items() if name.startswith("unmatched") for c in d.values())
print("stamp-unmatched rows accounted for:", n_unm, "(1944 expected)")
print("GT1 mechanism", "ESTABLISHED: one transformation reproduces every row" if nok == 6439 else
      f"NOT established: {6439 - nok} rows unexplained by the best candidate")
