"""Pilot: how far apart can two halves of the SAME system's runs be?

Data: ATE of repeated ORB-SLAM3 runs, chapters/35-reproducing-a-paper/results.json
(same binary, same settings, same sequence). Exploratory: it sizes the problem
and is not evidence for a tool.

Written before the first run
  smoke  The medians recomputed here equal the medians chapter 35 stores (to the
         0.1 mm that is stored). Two identical sets of runs give a gap of 0 %
         and a permutation p-value of 1. Two fully separated sets of 5 give
         2/252, two of 3 give 2/20 (counted by hand).
  output For each set of 10 runs, all 126 ways to split it into 5 and 5: the
         gap between the two medians, as a share of the larger one.
"""
import json
from itertools import combinations
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
RES = HERE.parents[3] / "chapters/35-reproducing-a-paper/results.json"
V = json.loads(RES.read_text())["values"]


def runs(key):
    """A failed run is stored as "fail" and ranks behind every finished run."""
    return np.array([np.inf if x.strip() == "fail" else float(x)
                     for x in V[key + "_runs_mm"].split(",")])


def gap(a, b):
    m = sorted((np.median(a), np.median(b)))
    return (m[1] - m[0]) / m[1] if m[1] > 0 else 0.0


def p_value(a, b):
    """Exact two-sided permutation test on the difference of mean ranks."""
    x = np.concatenate([a, b])
    r = np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x])
    n, mid = len(a), r.mean()
    d = abs(r[:n].mean() - mid)
    s = [abs(r[list(c)].mean() - mid) for c in combinations(range(len(x)), n)]
    return np.mean(np.array(s) >= d - 1e-12)


def smoke(keys):
    for k in keys:
        assert abs(np.median(runs(k)) - float(V[k + "_median_mm"])) <= 0.051, k
    a = np.arange(5.0)
    assert gap(a, a) == 0 and p_value(a, a) == 1
    assert abs(p_value(a, a + 10) - 2 / 252) < 1e-12
    assert abs(p_value(a[:3], a[:3] + 10) - 2 / 20) < 1e-12
    print("smoke: PASS")


if __name__ == "__main__":
    keys = [k[:-8] for k in V if k.endswith("_runs_mm") and "scored" not in k]
    finite = [k for k in keys if np.isfinite(runs(k)).all()]
    smoke(finite)
    print("sets with 10 finite runs, all 5 + 5 splits of the same system")
    for k in finite:
        x = runs(k)
        if len(x) != 10:
            continue
        g = [gap(x[list(c)], np.delete(x, c))
             for c in combinations(range(10), 5) if 0 in c]
        print(f"  {k:9s} median gap {np.median(g):4.0%}  one split in ten above"
              f" {np.quantile(g, .9):4.0%}  largest {max(g):4.0%}")
    print("two modes on the same sequence, medians and exact p")
    for s in ("v201", "v202", "v203"):
        for a, b in (("si", "st"), ("si", "mi"), ("mi", "st")):
            if f"{a}_{s}_runs_mm" in V and f"{b}_{s}_runs_mm" in V:
                x, y = runs(f"{a}_{s}"), runs(f"{b}_{s}")
                print(f"  {s} {a}/{b}: n {len(x)}/{len(y)}  {np.median(x):.1f}"
                      f" / {np.median(y):.1f} mm  p {p_value(x, y):.3f}")
