"""GT1 (open, no ruling): one targeted test of the frame hypothesis, written 2026-12-20 before it was run.

Hypothesis: every row of DPVO's datasets/euroc_groundtruth/V2_0x.txt is EuRoC's ground truth moved to cam0, that is
position of T_WB T_BC and quaternion (w first) of its inverse rotation R_CW, at the EuRoC stamp nearest the row's.
Prediction, if it holds: on every sequence at least 99 % of rows match within GT1's own 1e-9 (positions in m,
quaternions up to sign), because the file prints 10 decimals (rounding at most 5e-11, computed below from the digits).
Control that must fail: the same rows against the body pose (GT1's own comparison) match on no row's position.
Stamps are not part of this test (gt1_stamp_cause.py: 256 ns, one float64 step, in the file's text).
Run: python chapters/31-learned-slam/gt1_frame_test.py"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slamfoundry import datasets

DPVO = Path(os.environ.get("DPVO_DIR", Path(os.environ["SLAM_EXTRA"]) / "dpvo" / "DPVO"))
TOL = 1e-9
for s in ["V2_01_easy", "V2_02_medium", "V2_03_difficult"]:
    raw = np.loadtxt(datasets.euroc_dir(s) / "state_groundtruth_estimate0" / "data.csv", delimiter=",")
    ns = raw[:, 0].astype(np.int64)
    rows = [l.split() for l in (DPVO / "datasets" / "euroc_groundtruth" / f"{s}.txt").read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    nt = np.array([int(r[0].split(".")[0]) for r in rows])
    a = np.array([[float(x) for x in r[1:8]] for r in rows])
    decimals = min(len(x.split(".")[1]) for r in rows for x in r[1:8])
    k = np.clip(np.searchsorted(ns, nt), 1, len(ns) - 1)
    k = np.where(np.abs(ns[k - 1] - nt) < np.abs(ns[k] - nt), k - 1, k)
    T_BC = datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml")
    T_WB = datasets.euroc_groundtruth(s)[1][k]
    T_WC = T_WB @ T_BC
    q_cw = Rot.from_matrix(np.transpose(T_WC[:, :3, :3], (0, 2, 1))).as_quat()[:, [3, 0, 1, 2]]
    q_cw *= np.sign(np.sum(q_cw * a[:, 3:7], axis=1))[:, None]     # quaternion sign is free
    e_p = np.abs(a[:, :3] - T_WC[:, :3, 3]).max(1)
    e_q = np.abs(a[:, 3:7] - q_cw).max(1)
    e_body = np.abs(a[:, :3] - T_WB[:, :3, 3]).max(1)
    ok = (e_p < TOL) & (e_q < TOL)
    print(f"{s}: {len(a)} rows, {decimals} decimals (rounding {0.5 * 10.0 ** -decimals:.0e}); camera frame: "
          f"{ok.mean() * 100:.2f} % within {TOL:.0e} (positions median {np.median(e_p):.1e}, max {e_p.max():.1e}; "
          f"quaternions median {np.median(e_q):.1e}, max {e_q.max():.1e}); body frame (control): "
          f"{(e_body < TOL).mean() * 100:.2f} % of positions within, median {np.median(e_body):.3f} m; "
          f"hypothesis {'holds' if ok.mean() >= 0.99 and (e_body < TOL).sum() == 0 else 'FAILS'}")
