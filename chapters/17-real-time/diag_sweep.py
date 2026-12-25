"""Does a cheaper setting cost accuracy? One run per setting cannot say. The ATE of 1000 features was 2.70, 4.04 and 2.47 m in the full runs
of 19, 22 and 25 December, with small changes of the program between them, and the resolution floor of the sweep was measured on the base
setting only. Here every setting runs over all of KITTI 00 from eight start frames, 0 to 7.
Known answers: start 0 of every setting and start 1 of the base (`jitter`) give the values of validate.py's sweep.
Rule, written before the full run: a setting differs from the base when its median differs by more than the reference can be trusted (1 m in
ATE, 0.2 points in segment error) and the exact rank-sum test over the 8 + 8 runs gives p < 0.0125, which is 0.05 for four settings.
What this can see: a shift of about 1.6 standard deviations. The three values above scatter by 0.8 m, so about 1.3 m in ATE.
Run: python chapters/17-real-time/diag_sweep.py [--smoke]; the smoke run takes frames 0 to 299 and two starts, without the known answers."""
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import cv2
import numpy as np
from scipy.stats import mannwhitneyu
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import diagnostic
from slamfoundry import eval as ev, system
from diag_spread import setup
SMOKE = "--smoke" in sys.argv
S = system.Settings
SETTINGS = {"base": S(), "n1000": S(n=1000), "n500": S(n=500), "win3": S(window=3), "rule05": S(rule=("ratio", 0.5))}
STARTS, END = (range(2), 300) if SMOKE else (range(8), 4541)


def score(truth, T):
    """validate.py's: ATE after SE(3) alignment (m) and KITTI segment error (%)."""
    rows = ev.kitti_segment_errors(truth, T)
    return float(ev.ate(truth, ev.align(truth, T, "se3")[0])[1]), float(100 * rows[:, 2].mean()) if len(rows) else np.nan


def run(item):
    name, start, settings = item
    KD, TG, K, B, V = setup()
    slam, ix = system.KeyframeSLAM(K, B, V, settings), np.arange(start, END)
    for k in ix:
        slam.step(*[cv2.imread(str(KD / d / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE) for d in ("image_0", "image_1")])
    ate, terr = score(TG[ix], slam.trajectory())
    loops = len(getattr(slam, "closures", []))              # the list exists from the first loop on
    print(f"{name:<8}start {start}: ATE {ate:.2f} m, segment error {terr:.2f} %, {len(slam.kfT)} keyframes, {loops} loops", flush=True)
    return name, start, ate, terr, loops


def judge(runs, key="ds"):
    """{setting: medians, ranges, and whether it differs from the base}, by the rule above."""
    col = {n: np.array([r[2:4] for r in runs if r[0] == n]) for n in dict.fromkeys(r[0] for r in runs)}
    level = 0.05 / (len(col) - 1)
    out = {}
    for n, x in col.items():
        d = np.median(x, 0) - np.median(col["base"], 0)
        p = [mannwhitneyu(x[:, i], col["base"][:, i], method="exact").pvalue for i in (0, 1)]
        out |= {f"{key}_{n}_ate": f"{np.median(x[:, 0]):.2f}", f"{key}_{n}_range": f"{x[:, 0].min():.2f} to {x[:, 0].max():.2f}",
                f"{key}_{n}_terr": f"{np.median(x[:, 1]):.2f}", f"{key}_{n}_date": f"{d[0]:+.2f}", f"{key}_{n}_dterr": f"{d[1]:+.2f}",
                f"{key}_{n}_p_ate": f"{p[0]:.4f}", f"{key}_{n}_p_terr": f"{p[1]:.4f}",
                f"{key}_{n}_res": "resolved" if any(abs(d[i]) > f and p[i] < level for i, f in enumerate((1.0, 0.2))) else "unresolved"}
    return out


if __name__ == "__main__":
    with get_context("spawn").Pool(int(os.environ.get("SLAM_PROCS", 10))) as pool:
        runs = pool.map(run, [(n, s, c) for s in STARTS for n, c in SETTINGS.items()], chunksize=1)
    v = judge(runs) | {"ds_n": len(STARTS)}
    for n in SETTINGS:
        print(n, {k.split("_", 2)[2]: x for k, x in v.items() if k.startswith(f"ds_{n}_")})
    if not SMOKE:
        book = json.loads((Path(__file__).parent / "results.json").read_text())["values"]
        at = {r[:2]: r[2:4] for r in runs}
        for (n, s), name in {**{(n, 0): n for n in SETTINGS}, ("base", 1): "jitter"}.items():
            mine = tuple(f"{x:.2f}" for x in at[n, s])
            assert mine == (book[f"sw_{name}_ate"], book[f"sw_{name}_terr"]), (name, mine, book[f"sw_{name}_ate"], book[f"sw_{name}_terr"])
        print("the six known answers agree")
        (Path(__file__).parent / "data" / "sweep_starts.json").write_text(json.dumps(runs) + "\n")
        diagnostic(__file__, v)
