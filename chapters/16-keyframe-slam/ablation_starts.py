"""Do the verdicts of the ablation hold when every configuration runs from eight start frames? validate.py runs each once and takes its
resolution floor from two runs of the full system. Chapter 17 found on 25 December that a weakened system scatters far more than the full one.
Known answers: start 0 of each configuration gives the values of validate.py; the eight runs of the full system are chapter 17's.
Rule, written before the run (chapter 17's, diag_sweep.py): the median differs by more than 1 m in ATE or 0.2 points in segment error, and
the exact rank-sum test over 8 + 8 runs gives p < 0.05 / 3. Expected: local BA resolved in the segment error, loop closing in the ATE, culling not.
Run: python chapters/16-keyframe-slam/ablation_starts.py [--smoke]"""
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "17-real-time"))
from diag_sweep import S, SMOKE, STARTS, diagnostic, judge, run                # sets one thread per process, then loads numpy
REMOVED = {"nolba": S(window=0), "noloop": S(loops=False), "nocull": S(cull=False)}

if __name__ == "__main__":
    full = [r for r in json.loads((HERE.parent / "17-real-time/data/sweep_starts.json").read_text()) if r[0] == "base"]
    with get_context("spawn").Pool(int(os.environ.get("SLAM_PROCS", 10))) as pool:
        runs = full + pool.map(run, [(n, s, c) for s in STARTS for n, c in REMOVED.items()], chunksize=1)
    v = judge(runs, "as")
    for n in ("base", *REMOVED):
        print(n, {k.split("_", 2)[2]: x for k, x in v.items() if k.startswith(f"as_{n}_")})
    if not SMOKE:
        book = json.loads((HERE / "results.json").read_text())["values"]
        at = {tuple(r[:2]): r[2:4] for r in runs}
        for n in ("base", *REMOVED):
            name, mine = f"k_{'full' if n == 'base' else n}", tuple(f"{x:.2f}" for x in at[n, 0])
            assert mine == (book[f"{name}_ate"], book[f"{name}_terr"]), (name, mine)
        print("the four known answers agree")
        (HERE / "data" / "ablation_starts.json").write_text(json.dumps(runs) + "\n")
        diagnostic(__file__, v)
