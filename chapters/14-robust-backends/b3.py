"""Experiment B3 (docs/plan/proposals/14-B3.md, registered 2026-12-23): is "rejects every true closure on KITTI 00" a
property of switchable constraints and DCS, or of Phi = 1? And does intel's weak loop information explain PCM there?

Runs. SC and DCS with Phi = 10 (exercise 1's value, not tuned) beside Phi = 1, the same code and draws:
- the clean graph of KITTI 00, intel and M3500 (1500 poses), from dead reckoning and from X*
- the KITTI 00 sweep: 1 to 70 %, both policies, seeds 0 to 2, from dead reckoning
That is the proposal's count of 54 graphs (6 clean, 48 of the sweep). PCM on intel at 10 % random, seeds 0 to 2, with the
loop information (true and false closures alike) as stored and multiplied by 100.

Criterion, per method, KITTI 00 clean from dead reckoning, count of true closures rejected:
  at most LS_MARGIN = 4 more than least squares (2 + 4 = 6): the parameter was the cause
  at least half of the 82 (41): the start is
  between: both
Intel: PCM accepts no false closure after the rescaling and some before, summed over the three draws: the weak
information explains it. Anything else drops that sentence from the text.

Smoke (--smoke), the known answers:
  S1 the chi2 of the lab's own loop residual at the ground-truth poses, 400 noise draws (seeds 5000 to 5399): 12.5 % above
     10 and 98.6 % above 1 (chi-square, 6 dof), each within 4 standard errors
  S2 Phi = 1 through this code gives the stored counts on KITTI 00: 82 and 82 from dead reckoning, 25 (DCS) and 49 (SC)
     from X*, and the stored distances at 10 %, seed 0
  S3 a limit with a known answer: with Phi = 1e12 in the place of 10, both methods are least squares, so its count, its
     poses within 1e-3 m and the verdict "parameter"; Phi = 1 in the place of 10 must give "start". No Phi = 10
     result is looked at before the full run
  S4 PCM on intel as stored: the stored median distance; rescaled: the mean chi2 at X* is 100 times the stored one
  no warning
Run: python chapters/14-robust-backends/b3.py [--smoke]
"""
import json
import sys

import numpy as np
from scipy.stats import chi2

import bench
from bench import HERE, NAMES, OK_DEV, POLICIES, RATIOS, SMOKE

NEW, LS_MARGIN, M2 = 10.0, 4, ["SC", "DCS"]


def jobs(new, graphs, ratios, seeds):
    clean = [((g, "random", 0.0, 0, st, m), p) for g in graphs for st in ("dr", "opt") for m in M2 for p in (1.0, new)]
    clean += [((g, "random", 0.0, 0, "dr", "L2"), 1.0) for g in graphs]
    pcm = [((g, "random", r, s, "dr", "PCM"), 1.0) for g in ("intel", "intel100") for r, s in [(0.0, 0)] +
           [(0.1, s) for s in (0, 1, 2)]]
    return clean + pcm + [(("kitti", pol, r, s, "dr", m), p) for pol in POLICIES for r in ratios for s in seeds for m in M2
                          for p in (1.0, new)]


def verdict(rejected, least_squares, n):
    return "parameter" if rejected <= least_squares + LS_MARGIN else "start" if rejected >= n / 2 else "both"


def values(rows=None, new=NEW, ratios=RATIOS, seeds=(0, 1, 2), n=82):
    rows = bench.read_raw("b3", smoke=False) if rows is None else rows
    T = {(*r["key"], r["phi"]): r for r in rows}
    V = {}
    ls = T["kitti", "random", 0.0, 0, "dr", "L2", 1.0]["true_rej"]
    for m in M2:
        k = m.lower()
        for g in NAMES:
            for st in ("dr", "opt"):
                r = T.get((g, "random", 0.0, 0, st, m, new))
                if r:
                    V[f"b3_trej_{g[:5]}_{st}_{k}"], V[f"b3_dev_{g[:5]}_{st}_{k}"] = r["true_rej"], f"{r['dev']:.2g}"
        V[f"b3_verdict_{k}"] = verdict(V[f"b3_trej_kitti_dr_{k}"], ls, n)
        for pol in POLICIES:
            S = {r: [T["kitti", pol, r, s, "dr", m, new] for s in seeds] for r in ratios}
            first = lambda bad: next((f"{round(100 * r)} %" for r in ratios if any(bad(x) for x in S[r])), "holds")
            every = [x for r in ratios for x in S[r]]
            q = f"{pol}_{k}"
            V[f"b3_brk_{q}"], V[f"b3_brk0_{q}"] = first(lambda x: x["dev"] > OK_DEV), first(lambda x: x["dev0"] > OK_DEV)
            V[f"b3_acc_{q}"] = first(lambda x: x["false_acc"] > 0)
            V[f"b3_nacc_{q}"], V[f"b3_n_{q}"] = sum(x["false_acc"] > 0 for x in every), len(every)
            V[f"b3_trmin_{q}"], V[f"b3_trmax_{q}"] = min(x["true_rej"] for x in every), max(x["true_rej"] for x in every)
            if pol == "group":
                V[f"b3_tr_{k}"] = "{} to {}".format(V[f"b3_trmin_{q}"], V[f"b3_trmax_{q}"])
                o = [T["kitti", pol, r, s, "dr", m, 1.0]["true_rej"] for r in ratios for s in seeds]
                V[f"b3_old_tr_{k}"] = f"{min(o)} to {max(o)}"
            V[f"b3_dmax_{q}"] = f"{max(x['dev0'] for x in every):.2g}"
    for g in ("intel", "intel100"):
        P = [T[g, "random", 0.1, s, "dr", "PCM", 1.0] for s in (0, 1, 2)]
        V[f"b3_pcm_{g}_acc"], V[f"b3_pcm_{g}_trej"] = [", ".join(str(x[f]) for x in P) for f in ("false_acc", "true_rej")]
        V[f"b3_pcm_{g}_sum"], V[f"b3_pcm_{g}_nfalse"] = sum(x["false_acc"] for x in P), P[0]["n_false"]
        V[f"b3_pcm_{g}_trej0"] = T[g, "random", 0.0, 0, "dr", "PCM", 1.0]["true_rej"]
    V["b3_pcm_explained"] = "yes" if V["b3_pcm_intel_sum"] > 0 and V["b3_pcm_intel100_sum"] == 0 else "no"
    V["b3_unconverged"] = sum(not r["conv"] and r["it"] >= 1000 for r in rows)
    return V


if __name__ == "__main__":
    D = {g: bench.load(g, smoke=False) for g in (["kitti", "intel"] if SMOKE else NAMES)}
    D["intel100"] = dict(D["intel"], loops=[(i, j, Z, 10 * L) for i, j, Z, L in D["intel"]["loops"]])
    if not SMOKE:
        rows = bench.sweep("b3", D, sorted(jobs(NEW, NAMES, RATIOS, (0, 1, 2)), key=lambda j: j[0][0] != "manhattan"))
        V = values(rows)
        bench.publish(V)
        print(json.dumps(V, indent=1))
        print("warnings:", [r["warn"] for r in rows if r["warn"]])
        sys.exit()

    from slamkit import datasets, graph, lie, opt, robust
    ok = {}
    BOOK = json.loads((HERE / "results.json").read_text())["values"]
    Tk, c = datasets.kitti_poses("00"), []
    for s in range(5000, 5400):
        GK = opt.kitti_pose_graph(Tk, stride=10, spacing=1, seed=s)
        lo = [q for q in GK["factors"] if q[1] != q[0] + 1]
        c.append(robust.chi2(graph.PoseGraph(lie.SE3, len(GK["X"]), lo, fixed=[0]), GK["X"]))
    c = np.concatenate(c)
    for x in (10, 1):
        p, q = chi2.sf(x, 6), np.mean(c > x)
        ok[f"S1 above {x}: {100 * q:.2f} % against {100 * p:.2f} %, {c.size} closures"] = abs(q - p) <= 4 * np.sqrt(p * (1 - p) / c.size)
    bench.raw("b3").unlink(missing_ok=True)                 # this script's own smoke output
    BIG = 1e12
    rows = bench.sweep("b3", D, jobs(BIG, ["kitti"], [0.1], [0]))
    V, V1 = values(rows, BIG, [0.1], [0]), values(rows, 1.0, [0.1], [0])
    got = {f"{o}_{m}": V1[f"b3_trej_kitti_{st}_{m}"] for o, st in (("z_trej_kitti", "dr"), ("zo_trej_kitti", "opt"))
           for m in ("sc", "dcs")}
    ok[f"S2 counts {got}"] = all(BOOK[k] == v for k, v in got.items())
    old = json.loads((HERE / "data" / "robust.json").read_text())["traj"]
    T = {(*r["key"], r["phi"]): r for r in rows}
    d = {(p, m): (round(T["kitti", p, 0.1, 0, "dr", m, 1.0]["dev"], 3), old[f"{p}|2"]["m"][m]["dev"]) for p in POLICIES for m in M2}
    ok[f"S2 distances {d}"] = all(a == b for a, b in d.values())
    far = max(T["kitti", "random", 0.0, 0, st, m, BIG]["dev"] for st in ("dr", "opt") for m in M2)
    cnt = [V[f"b3_trej_kitti_{st}_{m}"] for st in ("dr", "opt") for m in ("sc", "dcs")]
    ok[f"S3 Phi = 1e12: counts {cnt} against {BOOK['z_trej_kitti_l2']}, {far:.1e} m from least squares, verdicts "
       f"{V['b3_verdict_sc']}, {V['b3_verdict_dcs']}; Phi = 1: {V1['b3_verdict_sc']}, {V1['b3_verdict_dcs']}"] = (
        set(cnt) == {BOOK["z_trej_kitti_l2"]} and far <= 1e-3 and V["b3_verdict_sc"] == V["b3_verdict_dcs"] == "parameter"
        and V1["b3_verdict_sc"] == V1["b3_verdict_dcs"] == "start")
    med = np.median([T["intel", "random", 0.1, s, "dr", "PCM", 1.0]["dev"] for s in (0, 1, 2)])
    dh = D["intel100"]
    m100 = robust.chi2(graph.PoseGraph(dh["G"], dh["n"], dh["loops"], fixed=[0]), dh["Xs"]).mean() / dh["chi2_loop"].mean()
    ok[f"S4 PCM on intel: median {med:.2g} against {BOOK['d10_intel_random_pcm']}; chi2 ratio {m100:.6f}"] = (
        f"{med:.2g}" == BOOK["d10_intel_random_pcm"] and abs(m100 - 100) < 1e-6)
    ok["no warning"] = not any(r["warn"] for r in rows)
    print("\n".join(f"{'PASS' if v else 'FAIL'}  {k}" for k, v in ok.items()))
    print("SMOKE", "PASS" if all(ok.values()) else "FAIL")
    sys.exit(not all(ok.values()))
