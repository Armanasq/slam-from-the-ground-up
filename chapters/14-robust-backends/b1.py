"""Experiment B1 (docs/plan/proposals/14-B1.md, registered 2026-12-23): at a given share of false closures, does back end A
fail less often than back end B on the same draws?

Runs. The lab's three graphs, false closures at 10, 30 and 50 %, random and grouped, seeds 10 to 39 (new; the lab used 0
to 5), the nine methods of the lab with its settings (Phi = 1), from dead reckoning: 540 graphs, 4860 solves. Every method
solves the same graphs. A seed draws the false closures; the KITTI 00 graph keeps the lab's noise draw, because a failure
is counted against the method's answer on that one clean graph. First the clean graphs from dead reckoning and from X*.

Failure (the function `fails`, written before the first solve): at least one false closure accepted, or more true closures
rejected than on the clean graph from dead reckoning plus the floor. The floor is the difference between the clean counts
from the two starts, per method and graph. Beside it the distance from the method's own clean answer, median and range,
described and never tested.

Comparisons, fixed (PAIRS): random 30 %, DCS against GNC-TLS on intel and PCM against GNC-TLS on KITTI 00; grouped 30 %,
PCM against GNC-TLS on KITTI 00 and DCS against PCM on intel. Each is an exact two-sided sign test on the discordant
draws, Holm over the four at 5 %. The answer is "A fails less", "B fails less" or "not separated", and "not separated" is
not "equal". The discordant counts are reported for all four. Everything else in the tables is descriptive.

Detectable. The proposal says that Holm's first step needs seven discordant draws in one direction. It needs eight: 7 of
7 has p = 0.0156, above 0.05 / 4 = 0.0125; 8 of 8 has 0.0078. If A never fails, 30 draws then have 80 % power when B
fails in 33 % of draws (26 % at the uncorrected six). Zero failures in 30 draws leave rates up to 9.5 % possible.

Smoke (--smoke), the known answers:
  S1 the rule on made-up tables with a known outcome: 8 discordant of 8 separates, 7 of 7 does not as the smallest of the
     four and does after an 8 of 8; 6 against 6 does not; the direction is right; `fails` on hand cases
  S2 seed 10 on KITTI 00 cut to 2500 frames, all cells and methods to the final table: GNC-TLS and PCM reject every random
     false closure at 10 %
  S3 the full graphs at 10 %, seeds 0 to 2 (the lab's): the stored median distances of the lab for all nine methods, three
     graphs and two policies. Its solve times give the full run's cost; above 4 h the full run is not started
  no warning
Run: python chapters/14-robust-backends/b1.py [--smoke]
"""
import json
import sys

import numpy as np
from scipy.stats import binomtest

import bench
from bench import HERE, METHODS, NAMES, POLICIES, SMOKE

RATIOS_B1, SEEDS_B1, ALPHA, PROCS = (0.1, 0.3, 0.5), range(10, 40), 0.05, 12
PAIRS = [("intel", "random", 0.3, "DCS", "GNC-TLS"), ("kitti", "random", 0.3, "PCM", "GNC-TLS"),
         ("kitti", "group", 0.3, "PCM", "GNC-TLS"), ("intel", "group", 0.3, "DCS", "PCM")]
SLOW = ["SC", "GNC-GM", "GNC-TLS"]
mkey = lambda m: m.lower().replace("-", "")


def fails(false_acc, true_rej, clean_dr, clean_opt):
    """The failure rule: a false closure accepted, or more true ones rejected than on the clean graph plus the floor."""
    return false_acc >= 1 or true_rej > clean_dr + abs(clean_dr - clean_opt)


def compare(tables):
    """tables: per comparison (A fails alone, B fails alone). Returns per comparison (p, verdict): sign tests under Holm."""
    p = [binomtest(a, a + b).pvalue if a + b else 1.0 for a, b in tables]
    out, open_ = [None] * len(p), True
    for rank, k in enumerate(np.argsort(p, kind="stable")):
        open_ = open_ and p[k] <= ALPHA / (len(p) - rank)
        a, b = tables[k]
        out[k] = (p[k], "not separated" if not open_ else "A fails less" if a < b else "B fails less")
    return out


def jobs(graphs, ratios, seeds):
    clean = [((g, "random", 0.0, 0, st, m), 1.0) for g in graphs for st in ("dr", "opt") for m in METHODS]
    runs = [((g, pol, r, s, "dr", m), 1.0) for g in graphs for pol in POLICIES for r in ratios for s in seeds for m in METHODS]
    return sorted(clean + runs, key=lambda j: (-NAMES.index(j[0][0]), j[0][5] not in SLOW, -j[0][2]))   # slowest first


def values(rows=None, graphs=NAMES, seeds=SEEDS_B1):
    rows = bench.read_raw("b1", smoke=False) if rows is None else rows
    T, V = {tuple(r["key"]): r for r in rows}, {}
    F = {}
    for g in graphs:
        for m in METHODS:
            c = [T[g, "random", 0.0, 0, st, m]["true_rej"] for st in ("dr", "opt")]
            V[f"b1_clean_{g[:5]}_{mkey(m)}"], V[f"b1_floor_{g[:5]}_{mkey(m)}"] = c[0], abs(c[0] - c[1])
            for pol in POLICIES:
                q, nf, na = f"{g[:5]}_{pol}_{mkey(m)}", [], []
                for r in RATIOS_B1:
                    S = [T[g, pol, r, s, "dr", m] for s in seeds]
                    F[g, pol, r, m] = np.array([fails(x["false_acc"], x["true_rej"], *c) for x in S])
                    nf.append(int(F[g, pol, r, m].sum()))
                    na.append(sum(x["false_acc"] > 0 for x in S))
                    if r == 0.3:
                        d = [x["dev0"] for x in S]
                        V[f"b1_d_{q}"] = f"{np.median(d):.2g} ({min(d):.2g} to {max(d):.2g})"
                V[f"b1_f_{q}"], V[f"b1_a_{q}"] = " / ".join(map(str, nf)), " / ".join(map(str, na))
    P = [x for x in PAIRS if x[0] in graphs]
    tab = [(int((F[g, pol, r, A] & ~F[g, pol, r, B]).sum()), int((F[g, pol, r, B] & ~F[g, pol, r, A]).sum())) for g, pol, r, A, B in P]
    for k, ((g, pol, r, A, B), (a, b), (p, v)) in enumerate(zip(P, tab, compare(tab)), 1):
        V[f"b1_c{k}_name"], V[f"b1_c{k}_a"], V[f"b1_c{k}_b"] = f"{A} against {B}, {g}, {pol}", a, b
        V[f"b1_c{k}_both"], V[f"b1_c{k}_p"] = int((F[g, pol, r, A] & F[g, pol, r, B]).sum()), f"{p:.2g}"
        V[f"b1_c{k}_fa"], V[f"b1_c{k}_fb"] = int(F[g, pol, r, A].sum()), int(F[g, pol, r, B].sum())
        V[f"b1_c{k}_v"] = v if v == "not separated" else f"{A if v[0] == 'A' else B} fails less"
    V["b1_n"], V["b1_solves"] = len(seeds), sum(r["key"][2] > 0 for r in rows)
    V["b1_unconverged"] = sum(not r["conv"] and r["it"] >= 1000 for r in rows)
    return V


if __name__ == "__main__":
    if not SMOKE:
        rows = bench.sweep("b1", {g: bench.load(g, smoke=False) for g in NAMES}, jobs(NAMES, RATIOS_B1, SEEDS_B1), PROCS)
        V = values(rows)
        bench.publish(V)
        print(json.dumps(V, indent=1))
        print("warnings:", {w for r in rows for w in r["warn"]})
        sys.exit()

    ok = {}
    v = lambda t: [x[1] for x in compare(t)]
    ok["S1 the rule on made-up tables"] = (
        v([(0, 8), (0, 0), (6, 6), (1, 1)]) == ["A fails less"] + ["not separated"] * 3
        and v([(7, 0), (0, 0), (6, 6), (1, 1)]) == ["not separated"] * 4
        and v([(7, 0), (0, 8), (6, 6), (0, 0)]) == ["B fails less", "A fails less", "not separated", "not separated"]
        and [fails(*x) for x in ((1, 0, 3, 3), (0, 3, 3, 3), (0, 4, 3, 3), (0, 6, 3, 6), (0, 7, 3, 6), (0, 7, 6, 3), (0, 9, 6, 3),
                                 (0, 10, 6, 3))] == [True, False, True, False, True, False, False, True])
    bench.raw("b1").unlink(missing_ok=True)                 # this script's own smoke output
    rows = bench.sweep("b1", {"kitti": bench.load("kitti", smoke=True)}, jobs(["kitti"], RATIOS_B1, [10]), PROCS)
    print(json.dumps(values(rows, ["kitti"], [10]), indent=1))
    T = {tuple(r["key"]): r for r in rows}
    acc = {m: T["kitti", "random", 0.1, 10, "dr", m]["false_acc"] for m in ("GNC-TLS", "PCM")}
    ok[f"S2 random 10 %, seed 10, false closures accepted: {acc}, of {T['kitti', 'random', 0.1, 10, 'dr', 'PCM']['n_false']}"] = not any(acc.values())
    warn = [r["warn"] for r in rows if r["warn"]]

    bench.raw("b1_rate").unlink(missing_ok=True)
    rows = bench.sweep("b1_rate", {g: bench.load(g, smoke=False) for g in NAMES}, jobs(NAMES, [0.1], [0, 1, 2]), PROCS)
    book, T = json.loads((HERE / "results.json").read_text())["values"], {tuple(r["key"]): r for r in rows}
    bad = []
    for g in NAMES:
        for pol in POLICIES:
            for m in METHODS:
                med = f"{np.median([T[g, pol, 0.1, s, 'dr', m]['dev'] for s in (0, 1, 2)]):.2g}"
                if med != book[f"d10_{g[:5]}_{pol}_{mkey(m)}"]:
                    bad.append((g, pol, m, med, book[f"d10_{g[:5]}_{pol}_{mkey(m)}"]))
    ok[f"S3 stored medians at 10 %: {54 - len(bad)} of 54 equal, {bad}"] = not bad
    t = {g: sum(r["t"] for r in rows if r["key"][0] == g and r["key"][2] > 0) for g in NAMES}
    print(f"solve time at 10 % (s): {t}; the full run has 30 times these solves, {30 * sum(t.values()) / PROCS / 3600:.2f} h on {PROCS} "
          "processes if 30 and 50 % took as long as 10 %")
    ok["no warning"] = not warn and not any(r["warn"] for r in rows)
    print("\n".join(f"{'PASS' if v else 'FAIL'}  {k}" for k, v in ok.items()))
    print("SMOKE", "PASS" if all(ok.values()) else "FAIL")
    sys.exit(not all(ok.values()))
