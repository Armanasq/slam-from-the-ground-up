"""repro.compare, a verdict with a known error rate and a third answer, "cannot tell" (chapter 35). Values and figures/three-answers.png.
The rule of the chapter and its verdicts are not touched: compare was written after them and changes none.

Written before running. The paper's median and our runs are drawn from one distribution, ours multiplied by q. For seven distributions, with 10 runs of the paper and 10 or 5 of ours:
  T1 q = 1: "worse" at most 8 % of the time (5 % by design; 5000 draws give it to 0.3 points)
  T2 q = 1.5: "reproduced" at most 8 % of the time
  T3 by hand: runs 20, 25, 30 mm against 25 mm: s = 0.2027 (logarithms 2.9957, 3.2189, 3.4012), v(3) = 0.4487 and v(10) = 0.1383 (order statistics), t(0.95, 2) = 2.920, so q = 1 with a factor
     exp(2.920 x 0.2027 x sqrt(0.5870)) = 1.574 either way: 0.635 to 1.574, "cannot tell"
  Outcome: T3 PASS; T1 and T2 pass on the five smooth distributions (at most 5.3 %) and **FAIL** on the V2_03 runs, 15.3 and 16.3 % with ten serial runs. Those come in two groups, 20 to 24 and 34 to 55 mm,
  and a median that can jump the gap scatters more than the Gaussian formula says.
Second version, written before running: the scatter of the two medians comes from drawing both from our own runs again, with replacement (2000 times, centred), widened by t(n - 1) over the normal quantile and
  sqrt(n / (n - 1)) for the small sample; the bounds are the wider of this and the Gaussian ones.
  T1b, T2b the same limits on the same seven, and on two that were not tried before: two groups a factor 2 apart with even odds, and the ten V2_02 runs
  Outcome: T1b PASS everywhere (at most 7.7 %). **T2b FAIL** on two of 18: 8.2 % (serial V2_03 runs, ten of ours) and 8.3 % (two groups, five of ours), limit 8. Smooth distributions stay below 3.4 %. Not tuned further.
  T3 belongs to the first version; the second takes the wider bounds, so it only has to contain that interval.
Usage: python chapters/35-reproducing-a-paper/three_answers.py   (about a minute)"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, diagnostic, plt
from slamfoundry import repro

HERE = Path(__file__).resolve().parent
BOOK = json.loads((HERE / "results.json").read_text())["values"]
runs = lambda k: np.array([float(x) for x in BOOK[k].split(",")])
SERIAL = runs("si_v203r_runs_mm")
POOL25 = np.concatenate([runs(k) for k in ("si_v203_runs_mm", "si_v203r_runs_mm", "d1_runs_mm")])
DISTS = {"log-normal, 10 %": lambda g, n: np.exp(0.1 * g.normal(size=n)), "log-normal, 30 %": lambda g, n: np.exp(0.3 * g.normal(size=n)), "log-normal, 60 %": lambda g, n: np.exp(0.6 * g.normal(size=n)),
         "gamma, shape 4": lambda g, n: g.gamma(4, 1, n), "one run in ten 3 times worse": lambda g, n: np.exp(0.2 * g.normal(size=n)) * np.where(g.random(n) < 0.1, 3, 1),
         "V2_03, ten serial runs": lambda g, n: g.choice(SERIAL, n), "V2_03, all 25 runs": lambda g, n: g.choice(POOL25, n),
         "two groups, factor 2": lambda g, n: np.exp(0.1 * g.normal(size=n)) * np.where(g.random(n) < 0.5, 2, 1), "V2_02, ten runs": lambda g, n: g.choice(runs("si_v202_runs_mm"), n)}


def job(q_):
    name, n, q, draws = q_
    g, a = np.random.default_rng(1), {"reproduced": 0, "worse": 0, "cannot tell": 0}
    for _ in range(draws):
        a[repro.compare(np.median(DISTS[name](g, 10)), q * DISTS[name](g, n))["answer"]] += 1
    return {k: v / draws for k, v in a.items()}


if __name__ == "__main__":
    h = repro.compare(25, [20, 25, 30])
    print("T3", "PASS" if h["answer"] == "cannot tell" and h["low"] <= 0.637 and h["high"] >= 1.570 else "FAIL", h)
    repro.median_variance(5), repro.median_variance(10), repro.median_variance(30)
    Q = (1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4)
    J = [(d, n, q, 5000) for d in DISTS for n in (10, 5) for q in (1, 1.5)]
    J2 = [(d, 10, q, 3000) for d in ("log-normal, 10 %", "V2_03, ten serial runs") for q in Q]
    with get_context("fork").Pool(12) as P:
        A = P.map(job, J + J2, chunksize=1)
    r = dict(zip([j[:3] for j in J], A))
    for d in DISTS:
        for n in (10, 5):
            a, b = r[d, n, 1]["worse"], r[d, n, 1.5]["reproduced"]
            print(f"T1 {'PASS' if a <= 0.08 else 'FAIL'} {100 * a:4.1f} %   T2 {'PASS' if b <= 0.08 else 'FAIL'} {100 * b:4.1f} %   {d}, {n} runs; cannot tell at q = 1: {100 * r[d, n, 1]['cannot tell']:.0f} %")
    curves = dict(zip([j[:3] for j in J2], A[len(J):]))
    smooth = [d for d in list(DISTS)[:5]]
    pct = lambda x: f"{100 * x:.0f}"
    worst = lambda ds, q, a: max(r[d, n, q][a] for d in ds for n in (10, 5))
    v = {"ta_smooth_pct": pct(max(worst(smooth, 1, "worse"), worst(smooth, 1.5, "reproduced"))), "ta_all_pct": f"{100 * max(worst(DISTS, 1, 'worse'), worst(DISTS, 1.5, 'reproduced')):.1f}",
         "ta_tell_v203_pct": pct(r["V2_03, ten serial runs", 10, 1]["cannot tell"]), "ta_tell_30_pct": pct(r["log-normal, 30 %", 10, 1]["cannot tell"]), "ta_tell_10_pct": pct(r["log-normal, 10 %", 10, 1]["cannot tell"])}
    for k in ("v201", "v202", "v203", "v203r"):
        c = repro.compare(float(BOOK[f"si_{k[:4]}_paper_mm"]), runs(f"si_{k}_runs_mm"))
        v |= {f"ta_{k}_q": f"{c['q']:.2f}", f"ta_{k}_low": f"{c['low']:.2f}", f"ta_{k}_high": f"{c['high']:.2f}", f"ta_{k}": c["answer"]}
    diagnostic(__file__, v); print(v)
    f, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for a, (d, t) in zip(ax, (("log-normal, 10 %", "runs that scatter by 10 %"), ("V2_03, ten serial runs", "runs that scatter like those on V2_03"))):
        y = np.cumsum([[curves[d, 10, q][k] for q in Q] for k in ("reproduced", "cannot tell", "worse")], 0)
        for lo, hi, c, l in ((0 * y[0], y[0], C[2], "reproduced"), (y[0], y[1], "#c9c9c9", "cannot tell"), (y[1], y[2], C[1], "worse")):
            a.fill_between(Q, lo, hi, color=c, lw=0, alpha=0.85, label=l)
        a.set_axisbelow(True); a.axvline(1.5, color=REF, lw=1, ls=":"); a.set_xlim(1, 4); a.set_ylim(0, 1); a.set_xlabel("our method is q times worse"); a.set_title(t, loc="left")
    ax[0].set_ylabel("share of the answers"); ax[1].legend(loc="lower right", frameon=True, facecolor="white", framealpha=1)
    f.tight_layout(); f.savefig(HERE / "figures" / "three-answers.png")
