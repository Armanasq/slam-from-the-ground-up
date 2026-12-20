"""Ledger entry 5 test (2026-12-20): are GT1's unmatched rows made by reading nanosecond stamps as float64?
Both files' stamps are read as text into int64 and compared exactly, then compared with the float64 path GT1 uses.
Run: python chapters/31-learned-slam/gt1_stamp_cause.py"""
import os
from pathlib import Path

import numpy as np

DPVO = Path(os.environ.get("DPVO_DIR", Path(os.environ["SLAM_EXTRA"]) / "dpvo" / "DPVO"))
for s in ["V2_01_easy", "V2_02_medium", "V2_03_difficult"]:
    csv = Path(os.environ["SLAM_EUROC"]) / s / "mav0" / "state_groundtruth_estimate0" / "data.csv"
    f = DPVO / "datasets" / "euroc_groundtruth" / f"{s}.txt"
    rows = lambda p, sep: [l.split(sep)[0] for l in p.read_text().splitlines() if l and not l.startswith("#")]
    ns = np.array([int(x) for x in rows(csv, ",")], dtype=np.int64)
    txt = np.array([int(x.split(".")[0]) for x in rows(f, None)], dtype=np.int64)
    miss_int = int((~np.isin(txt, ns)).sum())
    miss_float = int((~np.isin(np.loadtxt(f)[:, 0].astype(np.int64), np.loadtxt(csv, delimiter=",")[:, 0].astype(np.int64))).sum())
    k = np.clip(np.searchsorted(ns, txt), 1, len(ns) - 1)
    near = np.minimum(np.abs(ns[k] - txt), np.abs(ns[k - 1] - txt))
    on_grid = bool((txt % 256 == 0).all() and (ns % 256 == 0).all())     # float64 spacing at 1.4e18 ns is 256 ns
    print(f"{s}: {len(txt)} rows; unmatched as int64 text {miss_int}, as float64 {miss_float}; "
          f"unmatched rows' nearest EuRoC stamp {near[near > 0].min() if (near > 0).any() else 0} to {near.max()} ns; "
          f"all stamps exactly representable in float64: {on_grid}")
    assert miss_int == miss_float, "the float64 path changes the match count"
