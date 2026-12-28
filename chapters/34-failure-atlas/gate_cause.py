# Run: set -a; source .env.local; set +a; python chapters/34-failure-atlas/gate_cause.py   (two minutes after validate.py, which caches the runs)
"""Why P5 passes and B1 falls since the window keeps first estimates (28 December 2026). The loop gate takes two things from the window: the trajectory,
and its noise model, the one-step error on the clean V2_01 runs. Both changed. Here each is swapped alone, on the clean segments: the trajectories with and
without first estimates, the noise model from either. The 48 blind runs, with first estimates, are diagnosed with both noise models too.
Known answers, from results.json before and now: with both old 4 of 20 true loops on V2_01 lie over the bound (20.0 %) and 1 of 6 clean V2_02 runs is called a false
loop; with both new 1 of 20, 4 of 6 and 18 of 48. Expected for the swap: P5 follows the trajectories, the clean runs of V2_02 follow the noise model, and
B1 with the old noise model is back near its 21 of 48. Diagnostic, no pass mark."""
import multiprocessing as mp
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import diagnostic
from slamfoundry import datasets, faults, vio

STARTS, SEQS = [0, 160, 320, 480, 640, 800], ("V2_01_easy", "V2_02_medium")
MSTAR = {"time_offset": 0.005, "intrinsics": None, "bias_step": 0.4, "dynamic": 80, "texture": 0.3, "dropped": 0.3, "false_loop": 0.1}   # validate.py's m*
D = vio.Window.__init__.__defaults__                                     # its last entry is fej


def job(a):
    cfg, new = a
    vio.Window.__init__.__defaults__ = D if new else D[:-1] + (False,)
    return faults.run(cfg, cache=new)                                     # the cache knows only the default


def loops(o, sig):
    gt = datasets.euroc_groundtruth(o["cfg"]["seq"])[:2]
    T = np.tile(np.eye(4), (len(o["t"]), 1, 1)); T[:, :3, :3] = o["R"]; T[:, :3, 3] = o["p"]
    return faults.loop_stage(o["t"], T, gt, o["cfg"], sig)


def drift(runs, gap):
    """RMS error of the relative position over `gap` keyframes, mm per axis, the first two seconds left out."""
    e = []
    for o in runs:
        gt = datasets.euroc_groundtruth(o["cfg"]["seq"])[:2]
        G = np.array([faults._gt_at(gt, t) for t in o["t"]])
        for k in range(20, len(G) - gap):
            e.append(o["R"][k].T @ (o["p"][k + gap] - o["p"][k]) - G[k, :3, :3].T @ (G[k + gap, :3, 3] - G[k, :3, 3]))
    return 1e3 * np.sqrt(np.mean(np.square(e)))


if __name__ == "__main__":
    clean = [faults.segment(s, k, 300) for s in SEQS for k in STARTS]
    rng, blind = np.random.default_rng(34), []                            # the draw of validate.py, stage B
    for s, k0 in enumerate(STARTS):
        c = faults.segment(SEQS[1], k0, 300)
        blind.append(c)
        for f in [f for f in faults.FAULTS if f != "clean"]:
            m, u = MSTAR[f] or (0.04 if s % 2 == 0 else 0.02), rng.uniform()
            blind.append(faults.inject(c, f, round(m * (1 + u) if f != "texture" else m / (1 + u), 4), 100 + s))
    jobs = [(c, False) for c in clean] + [(c, True) for c in clean + blind]
    with mp.get_context("fork").Pool(min(12, mp.cpu_count()), maxtasksperchild=1) as p:
        out = p.map(job, jobs, chunksize=1)
    runs = {(s, n): out[12 * n + 6 * i:][:6] for n in (0, 1) for i, s in enumerate(SEQS)}
    sig = [faults.odo_sigma(runs[SEQS[0], n]) for n in (0, 1)]
    v = {}
    for i, s in enumerate(SEQS):
        for n in (0, 1):
            print(f"{s} trajectories {'now' if n else 'before'}: over 1 keyframe {drift(runs[s, n], 1):.2f} mm, over 75 {drift(runs[s, n], 75):.1f} mm")
            v[f"gc_{('v201', 'v202')[i]}_{('old', 'new')[n]}_75_mm"] = f"{drift(runs[s, n], 75):.0f}"
            for m in (0, 1):
                over = [int(np.sum(faults.loop_test([x["chi2"] for x in loops(o, sig[m])]))) for o in runs[s, n]]
                print(f"    noise model {'now' if m else 'before'} ({1e3 * sig[m][0]:.2f} mrad, {1e3 * sig[m][1]:.2f} mm): {sum(over)} true loops over the bound, in {sum(x > 0 for x in over)} of 6 runs")
                k = f"gc_{('v201', 'v202')[i]}_{('old', 'new')[n]}traj_{('old', 'new')[m]}noise"
                v[k + "_loops"], v[k + "_runs"] = sum(over), sum(x > 0 for x in over)
    for m in (0, 1):
        model = faults.fit_thresholds([faults.signature({**o, "loops": loops(o, sig[m])}) for o in runs[SEQS[0], 1]])
        right = [faults.diagnose(faults.signature({**o, "loops": loops(o, sig[m])}), model) == o["cfg"]["fault"] for o in out[24:]]
        print(f"blind runs, noise model {'now' if m else 'before'}: {sum(right)} of {len(right)} right")
        v[f"gc_b1_{('old', 'new')[m]}noise"] = sum(right)
    for n in (0, 1):
        for i, s in enumerate(SEQS):
            v[f"gc_{('v201', 'v202')[i]}_{('old', 'new')[n]}_mrad"] = f"{1e3 * faults.odo_sigma(runs[s, n])[0]:.2f}"
    diagnostic(__file__, v)
