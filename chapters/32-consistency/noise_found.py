"""The accelerometer density that the MSCKF's own innovations ask for, on five EuRoC flights, and on V2_03 with their geometric mean.
Reads the runs that `python docs/msckf_diag/likelihood.py fresh` stored (criteria, method and outcome there), and those of brightness.py beside it (`final`, `retrack`
on MH_01 and V2_03: the images tracked again with other noise of 1 grey level, 6 seeds); writes values and data/noise-found.json.
Usage: python chapters/32-consistency/noise_found.py"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import diagnostic

HERE = Path(__file__).resolve().parent
D = json.loads((Path(os.environ["SLAM_EXTRA"]) / "msckf_diag" / "likelihood.json").read_text())
GRID = [1, 2, 4, 7, 10, 14, 20, 40]
FLIGHTS = dict(v201="V2_01_easy", v202="V2_02_medium", v101="V1_01_easy", mh01="MH_01_easy", mh03="MH_03_medium")
v, out, found = {}, {}, []
for k, s in FLIGHTS.items():
    d = {q["a"]: q for q in D if q["seq"] == s}
    fit = next(a for a in d if a not in GRID)                     # the one run that is not on the grid
    found.append(fit)
    v |= {f"nf_{k}_a": f"{fit:.1f}", f"nf_{k}_nees1": f"{d[1]['nees']:.0f}", f"nf_{k}_nees": f"{d[fit]['nees']:.1f}",
          f"nf_{k}_ate1": f"{d[1]['ate']:.0f}", f"nf_{k}_ate": f"{d[fit]['ate']:.0f}"}
    out[s] = dict(a=GRID, ll=[d[a]["ll"] for a in GRID], nees=[d[a]["nees"] for a in GRID], found=fit, nees_found=d[fit]["nees"])
mean = float(np.exp(np.mean(np.log(found))))
d = {q["a"]: q for q in D if q["seq"] == "V2_03_difficult"}
q = next(d[a] for a in d if a != 1)
assert abs(q["a"] - mean) < 1e-6
v |= dict(nf_mean=f"{mean:.1f}", nf_ratio=f"{max(found) / min(found):.1f}", nf_v203_nees=f"{q['nees']:.1f}", nf_v203_ate_m=f"{q['ate'] / 1000:.1f}",
          nf_v203_ate1_m=f"{d[1]['ate'] / 1000:.0f}")
B = lambda n: json.loads((Path(os.environ["SLAM_EXTRA"]) / "msckf_diag" / f"brightness_{n}.json").read_text())
for k, s in (("mh01", "MH_01_easy"), ("v203", "V2_03_difficult")):
    for h in ("none", "time"):
        q = [x for x in B(f"retrack_{s}") if x["how"] == h]
        a = np.array([x["ate"] for x in q])
        v |= {f"nf_re_{k}_{h}": f"{np.median(a):.0f}", f"nf_re_{k}_{h}_lo": f"{a.min():.0f}", f"nf_re_{k}_{h}_hi": f"{a.max():.0f}", f"nf_re_{k}_{h}_sd": f"{100 * a.std(ddof=1) / a.mean():.0f}",
              f"nf_re_{k}_{h}_nees": f"{np.median([x['nees'] for x in q]):.1f}"}
v["nf_v203_nees20"] = f"{next(x['nees'] for x in B('final') if x['a'] == 20):.1f}"
(HERE / "data" / "noise-found.json").write_text(json.dumps(out) + "\n")
diagnostic(__file__, v)
print(v)
