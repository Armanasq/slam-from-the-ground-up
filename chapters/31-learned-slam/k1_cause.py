"""Ledger entry 7: K1's 3 runs miss DPV-SLAM's 113.21 m by 0.6 m. Three more seeds (3 to 5), written to
runs/ch31/kitti_00_cause so K1 itself is untouched, scored with validate.py's ATE: is 113.21 m inside DPVO's spread?"""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slamfoundry import datasets
from slamfoundry import eval as ev
from slamfoundry.pose import quat_to_R

R = Path(os.environ["SLAM_EXTRA"]) / "dpvo" / "runs" / "ch31"
t_k, T_k = datasets.kitti_times("00"), datasets.kitti_poses("00")
out = {}
for d in sorted((R / "kitti_00").glob("run_*")) + sorted((R / "kitti_00_cause").glob("run_*")):
    a = np.loadtxt(d / "traj.txt", ndmin=2)
    T = np.tile(np.eye(4), (len(a), 1, 1)); T[:, :3, 3] = a[:, 1:4]
    T[:, :3, :3] = [quat_to_R(q) for q in a[:, [7, 4, 5, 6]]]
    i, j = ev.associate(t_k, a[:, 0], 0.01)
    A, _ = ev.align(T_k[i], T[j], "sim3")
    out[f"{d.parent.name}/{d.name}"] = ev.ate(T_k[i], A)[1]
for k, v in out.items():
    print(f"{k}: {v:.2f} m")
x = np.array(list(out.values()))
print(f"all {len(x)}: median {np.median(x):.2f}, range {x.min():.2f} to {x.max():.2f}; 113.21 inside: {x.min() <= 113.21 <= x.max()}")
