"""Experiment B2 (docs/plan/proposals/14-B2.md, registered 2026-12-23): how much of PCM's result on KITTI 00 depends on
being given the odometry covariance that generated the noise?

Runs. KITTI 00, seeds 10 to 29. A seed draws the graph's own noise (opt.kitti_pose_graph) and its false closures (make), so
the 20 graphs of a cell are 20 noise draws; with the lab's single noise draw the true closures would be the same in all
20 and a sign test over them would count one graph 20 times. Cells: no false closure, and 30 and 50 %, random and
grouped (100 graphs). PCM's gate gets k times the true odometry covariance, k = 0.25 (understated four times), 1, 4
(overstated four times). The least-squares solve on the accepted set keeps the true weights. The same graphs for all k.
Values per graph and k: true closures rejected, false ones accepted, distance from the answer at k = 1, and the
fraction of pairs of true closures above the gate. Before them, per pair of true closures, the odometry's share of
Sigma_ab, tr(Sigma^-1 Sigma_odometry) / 6 (linear algebra; graph of seed 10).

Criterion, for each k of 0.25 and 4, on the 20 graphs at 30 % grouped: PCM's advantage survives if it accepts no false
closure in at least 17 graphs, and rejects at most 8 more true closures than at k = 1 in at least 15. Otherwise it
rests on the exact covariance. Beside it a two-sided sign test on the paired change of the count of rejected true
closures (15 of 20 in one direction is p = 0.041).
Expected, if all of Sigma is odometry: the fraction of true pairs above the gate is P(chi2_6 > 16.81 k) =
65 % at k = 0.25, 1 % at 1 and about 0 at 4; if none is, 1 % at every k.

Smoke (--smoke), the known answers:
  S1 an independent one: two closures without noise of their own (sigma 1e-7) on a synthetic SE(3) chain, so that Sigma is
     all odometry, 10,000 noise draws: k = 0.25 puts 65 % of them above the gate, k = 1 puts 1 %, each within 4
     standard errors, and the share is 1 within 1e-6
  S2 seed 0 at 30 % grouped, k = 1: the lab's stored PCM answer exactly (accepted set, positions to 0.1 m and distance
     from X* to 1 mm, as data/robust.json keeps them)
  S3 every share lies in [0, 1], and seeds 0 to 3, all cells and k, run to the end; the spread of the paired
     change on them is printed (the proposal asks for it), and nothing is decided from it
  no warning
Run: python chapters/14-robust-backends/b2.py [--smoke]
"""
import json
import sys
import warnings

import numpy as np
from scipy.stats import binomtest, chi2

import bench
from bench import HERE, SMOKE
from slamkit import graph, lie, robust

KS, SEEDS_B2 = (0.25, 1.0, 4.0), range(10, 30)
CELLS = [("random", 0.0), ("random", 0.3), ("group", 0.3), ("random", 0.5), ("group", 0.5)]
CLEAN_NEED, MORE, MORE_NEED = 17, 8, 15                   # of 20 graphs
GATE = chi2.ppf(0.99, 6)


def one_seed(s):
    """Rows of every cell and k on the graph of noise draw s."""
    rows = []
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        d = bench.load("kitti", smoke=False, seed=s)
        nt = len(d["loops"])
        for pol, r in CELLS:
            allf, is_out = bench.make(d, pol, r, s)
            P = {}
            for k in KS:
                X, rej, ex = bench.solve_method(dict(d, Codo=k * d["Codo"], S=k * d["S"]), "PCM", allf, d["X0"])
                P[k] = X[:, :3, 3]
                rows.append(dict(seed=s, policy=pol, ratio=r, k=k, true_rej=int((rej & ~is_out).sum()),
                                 false_acc=int((~rej & is_out).sum()), n_false=int(is_out.sum()), dev=bench.dev(d, X),
                                 pairs=float(np.mean(ex["Q"][:nt, :nt][np.triu_indices(nt, 1)] > GATE)), conv=bool(ex["conv"])))
            for o, k in zip(rows[-len(KS):], KS):
                o["d1"] = float(np.sqrt(np.mean(np.sum((P[k] - P[1.0]) ** 2, 1))))
    for o in rows:
        o["warn"] = [f"{w.category.__name__}: {w.message}" for w in wl]
    return rows


def odometry_share(d):
    own = [(i, j, Z, np.linalg.inv(L.T @ L)) for i, j, Z, L in d["loops"]]
    return robust.pcm_consistency(d["G"], d["X0"], d["S"], own, share=True)[1][np.triu_indices(len(own), 1)]


def wrong_by(d, s):
    """Metres between each grouped false closure at 30 % and the true relative position (post hoc, a property of the input)."""
    allf, is_out = bench.make(d, "group", 0.3, s)
    return [float(np.linalg.norm((lie.SE3.inv(Z) @ lie.SE3.inv(d["Xgt"][i]) @ d["Xgt"][j])[:3, 3]))
            for (i, j, Z, _), o in zip(allf[len(d["odo"]):], is_out) if o]


def verdict(clean, within):
    return "survives" if clean >= CLEAN_NEED and within >= MORE_NEED else "rests on the exact covariance"


def values(rows=None):
    rows = bench.read_raw("b2", smoke=False) if rows is None else rows
    V = {f"b2_share_{q}": f"{100 * v:.0f}" for q, v in rows[0]["share"].items()}
    w = rows[0]["wrong_by"]
    V["b2_near_n"], V["b2_near_m"] = sum(min(x) < 5 for x in w), f"{min(map(min, w)):.1f}"
    V["b2_wrong_med"] = f"{np.median(sum(w, [])):.0f}"
    rows = rows[1:]
    tag = {0.25: "lo", 1.0: "one", 4.0: "hi"}
    for pol, r in CELLS:
        c = f"{pol}{round(100 * r)}" if r else "clean"
        S = {k: sorted((o for o in rows if (o["policy"], o["ratio"], o["k"]) == (pol, r, k)), key=lambda o: o["seed"]) for k in KS}
        for k in KS:
            t = f"{tag[k]}_{c}"
            tr, fa = [o["true_rej"] for o in S[k]], [o["false_acc"] for o in S[k]]
            V[f"b2_tr_{t}"], V[f"b2_trlo_{t}"], V[f"b2_trhi_{t}"] = f"{np.median(tr):g}", min(tr), max(tr)
            V[f"b2_nacc_{t}"], V[f"b2_facc_{t}"] = sum(f > 0 for f in fa), max(fa)
            V[f"b2_nfalse_{c}"], V[f"b2_n"] = S[k][0]["n_false"], len(tr)
            V[f"b2_d1_{t}"], V[f"b2_d1max_{t}"] = (f"{f([o['d1'] for o in S[k]]):.2g}" for f in (np.median, np.max))
            V[f"b2_dev_{t}"] = f"{np.median([o['dev'] for o in S[k]]):.2g}"
            if c == "clean":
                p = 100 * np.array([o["pairs"] for o in S[k]])
                V[f"b2_pairs_{tag[k]}"], V[f"b2_pairs_sd_{tag[k]}"] = f"{p.mean():.2g}", f"{p.std(ddof=1):.2g}"
            if k != 1:
                diff = np.array(tr) - [o["true_rej"] for o in S[1.0]]
                up, dn = int((diff > 0).sum()), int((diff < 0).sum())
                V[f"b2_within_{t}"], V[f"b2_up_{t}"], V[f"b2_down_{t}"] = int((diff <= MORE).sum()), up, dn
                V[f"b2_diff_{t}"], V[f"b2_diffsd_{t}"] = f"{np.median(diff):+g}", f"{diff.std(ddof=1):.1f}"
                V[f"b2_p_{t}"] = f"{binomtest(up, up + dn).pvalue:.2g}" if up + dn else "1"
                if c == "group30":
                    V[f"b2_verdict_{tag[k]}"] = verdict(sum(f == 0 for f in fa), V[f"b2_within_{t}"])
    V["b2_unconverged"] = sum(not o["conv"] for o in rows)
    return V


def run(seeds, share_seed):
    d = bench.load("kitti", smoke=False, seed=share_seed)
    w = odometry_share(d)
    head = dict(share=dict(min=w.min(), q10=np.quantile(w, 0.1), med=np.median(w), q90=np.quantile(w, 0.9), max=w.max()), pairs=len(w),
                wrong_by=[wrong_by(d, s) for s in seeds])     # inject places them from the ground truth: any noise draw will do
    rows = [head] + sorted((o for x in bench.pmap(one_seed, list(seeds)) for o in x), key=lambda o: (o["seed"], o["policy"], o["ratio"], o["k"]))
    bench.write_raw("b2", rows)
    return bench.read_raw("b2")


if __name__ == "__main__":
    if not SMOKE:
        rows = run(SEEDS_B2, 10)
        V = values(rows)
        bench.publish(V)
        print(json.dumps(V, indent=1))
        print("warnings:", {w for r in rows[1:] for w in r["warn"]})
        sys.exit()

    ok, G, rng = {}, lie.SE3, np.random.default_rng(14)
    n, N, so = 40, 10_000, np.r_[[0.05] * 3, [0.002] * 3]
    step = G.exp(np.r_[1.0, 0.0, 0.05, 0.01, -0.02, 0.06])
    Xt = np.array([np.linalg.matrix_power(step, k) for k in range(n)])
    L = np.eye(6) * 1e7
    pair = [(i, j, G.inv(Xt[i]) @ Xt[j], L) for i, j in ((2, 30), (8, 37))]
    own, q = [(i, j, Z, np.linalg.inv(L.T @ L)) for i, j, Z, L in pair], []
    for _ in range(N):
        X0 = [Xt[0]]
        for E in G.exp(rng.standard_normal((n - 1, 6)) * so):
            X0.append(X0[-1] @ step @ E)
        X0 = np.array(X0)
        S = robust.odometry_prefix(G, X0, np.broadcast_to(np.diag(so ** 2), (n - 1, 6, 6)))
        q.append([robust.pcm_consistency(G, X0, k * S, own)[0, 1] for k in KS])
    share = robust.pcm_consistency(G, X0, S, own, share=True)[1][0, 1]
    for k, f in zip(KS, np.mean(np.array(q) > GATE, axis=0)):
        p = chi2.sf(GATE * k, 6)
        ok[f"S1 k = {k:g}: {100 * f:.2f} % above the gate against {100 * p:.2f} %"] = abs(f - p) <= 4 * np.sqrt(p * (1 - p) / N)
    ok[f"S1 share of the odometry {share:.9f}"] = abs(share - 1) < 1e-6

    d = bench.load("kitti", smoke=False)
    X, rej, _ = bench.solve_method(d, "PCM", bench.make(d, "group", 0.3, 0)[0], d["X0"])
    old = json.loads((HERE / "data" / "robust.json").read_text())["traj"]["group|4"]["m"]["PCM"]
    ok[f"S2 stored answer, seed 0: {int(rej.sum())} rejected, {bench.dev(d, X):.3f} m"] = (
        rej.astype(int).tolist() == old["rej"] and round(bench.dev(d, X), 3) == old["dev"]
        and np.round(X[:, [0, 2], 3] * 10).astype(int).ravel().tolist() == old["xy"])
    rows = run(range(4), 0)
    V = values(rows)
    print(json.dumps(V, indent=1))
    s = rows[0]["share"]
    ok[f"S3 share of the odometry over {rows[0]['pairs']} pairs {s}"] = s["min"] >= 0 and s["max"] <= 1
    ok[f"S3 {len(rows) - 1} rows of 60"] = len(rows) == 61
    k1 = [r["true_rej"] for r in rows[1:] if (r["seed"], r["policy"], r["ratio"], r["k"]) == (0, "group", 0.3, 1.0)]
    ok[f"S3 the same graph through the experiment's own path: {k1[0]} true closures rejected"] = k1[0] == sum(old["rej"][:82])
    ok["no warning"] = not any(r["warn"] for r in rows[1:])
    print("\n".join(f"{'PASS' if v else 'FAIL'}  {k}" for k, v in ok.items()))
    print("SMOKE", "PASS" if all(ok.values()) else "FAIL")
    sys.exit(not all(ok.values()))
