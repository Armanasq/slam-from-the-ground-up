"""The three graphs, the nine back ends and the scoring of the chapter 14 lab, moved out of validate.py on 2026-12-23
so that the experiments b1.py, b2.py and b3.py run the same code. The design is documented in validate.py; this file
holds no check."""
import hashlib
import json
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.stats import chi2

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import SMOKE, _plain
from slamfoundry import datasets, graph, lie, opt, robust

HERE = Path(__file__).resolve().parent
G2O = Path(os.environ["SLAM_EXTRA"]) / "g2o"
SHA = {"intel": "3e0724c048e0ba524be9dd268a8b78e19a2497043143584cbb61310638b15c4b",
       "manhattan": "6ae8d30971720c1af24a00c4b2dd5c5ddafbbbe488bfc771145c47decbffb248"}
NAMES = ["kitti", "intel", "manhattan"]
CUT = {"kitti": 2500, "intel": 600, "manhattan": 1000}
FULL_CUT = {"manhattan": 1500}                            # declared subset of the full run (runtime), see the docstring
RATIOS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]
SEEDS = [0] if SMOKE else [0, 1, 2]
P1R_SEEDS = [3] if SMOKE else [3, 4, 5]                   # held-out draws for P1r (docstring)
POLICIES = ["random", "group"]
METHODS = ["L2", "Huber", "Cauchy", "GM", "DCS", "SC", "GNC-GM", "GNC-TLS", "PCM"]
RESTART = "GNC-TLS restart"                               # GTSAM's form, in the initialisation study only
PHI, OK_DEV = 1.0, 0.1


def load(name, smoke=SMOKE, seed=0):
    """One lab graph with its dead reckoning and X*. seed: the noise draw of the KITTI 00 graph (the lab's is 0)."""
    if name == "kitti":
        T = datasets.kitti_poses("00")
        T = T[:CUT[name]] if smoke else T
        GK = opt.kitti_pose_graph(T, stride=10, spacing=1, seed=seed)
        G, n, fac, X0, start = lie.SE3, len(GK["X"]), GK["factors"], GK["X0"], GK["X0"]
        Xgt = GK["X"]
    else:
        f = G2O / f"{name}.g2o"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == SHA[name], f"{f}: sha256 differs from SOURCE.yaml"
        g = graph.read_g2o(f)
        G, n, fac = g["G"], g["n"], g["factors"]
        if smoke or name in FULL_CUT:
            n = CUT[name] if smoke else FULL_CUT[name]
            fac = [q for q in fac if q[1] < n and q[0] < n]
        X0 = graph.odometry_chain(G, n, fac)
        start = g["X0"][:n] if g["X0"] is not None else X0
        Xgt = None
    odo = sorted((q for q in fac if q[1] == q[0] + 1), key=lambda q: q[0])
    loops = [q for q in fac if q[1] != q[0] + 1]
    assert [q[0] for q in odo] == list(range(n - 1)), f"{name}: odometry is not one chain"
    Codo = np.array([np.linalg.inv(q[3].T @ q[3]) for q in odo])
    pg = graph.PoseGraph(G, n, odo + loops, fixed=[0])
    Xs, h = opt.solve(pg, start, max_iter=300)
    c = robust.chi2(pg, Xs)
    return dict(name=name, G=G, n=n, odo=odo, loops=loops, X0=X0, Xs=Xs, Xfile=start if name == "intel" else None,
                Xgt=Xgt, Codo=Codo, S=robust.odometry_prefix(G, X0, Codo), c2=chi2.ppf(0.99, G.dim),
                k95=np.sqrt(chi2.ppf(0.95, G.dim)), Xref=Xgt if Xgt is not None else Xs, xs_it=len(h["cost"]) - 1,
                xs_conv=h["converged"], chi2_loop=c[len(odo):], chi2_odo=c[:len(odo)])


def n_out(nin, r):
    return 0 if r == 0 else max(1, int(round(nin * r / (1 - r))))


def make(d, policy, ratio, seed):
    rng = np.random.default_rng([seed, NAMES.index(d["name"]), POLICIES.index(policy), int(round(ratio * 1000))])
    bad = robust.inject(d["G"], d["Xref"], n_out(len(d["loops"]), ratio), policy, rng, [q[3] for q in d["loops"]])
    allf = d["odo"] + d["loops"] + bad
    return allf, np.r_[np.zeros(len(d["loops"]), bool), np.ones(len(bad), bool)]


def dev(d, X):
    k = d["G"].dim // 3 + 1
    return float(np.sqrt(np.mean(np.sum((X[:, :k, k] - d["Xs"][:, :k, k]) ** 2, 1))))


def solve_method(d, m, allf, start, exact=True, phi=PHI):
    """One back end on graph allf from start; phi: Phi of GM, DCS and SC. Returns X, the rejected mask
    over the loop closures, extras."""
    G, n, no = d["G"], d["n"], len(d["odo"])
    pg = graph.PoseGraph(G, n, allf, fixed=[0], exact=exact)
    loop = np.r_[np.zeros(no, bool), np.ones(len(allf) - no, bool)]
    kw, extra = dict(max_iter=1000, dx_tol=1e-6), {}
    kern = {"Huber": opt.huber(d["k95"]), "Cauchy": opt.cauchy(d["k95"]), "GM": opt.geman_mcclure(np.sqrt(phi)),
            "DCS": robust.dcs(phi)}
    if m == "L2":
        X, h = opt.solve(pg, start, **kw)
    elif m in kern:
        X, h = opt.solve(pg, start, kernel=robust.on_loops(kern[m], loop), **kw)
    elif m == "SC":
        (X, s), h = opt.solve(robust.Switchable(pg, loop, phi), (start, np.ones(loop.sum())), **kw)
        extra["s"] = s
    elif m.startswith("GNC"):
        X, w, h = robust.gnc(pg, start, loop, d["c2"], loss="gm" if m == "GNC-GM" else "tls", warm=m != RESTART,
                             dx_tol=1e-6)
        extra["outer"] = len(h["mu"])
        h = dict(converged=True, cost=[0] * (len(h["mu"]) + 1))
    elif m == "PCM":
        acc, Q = robust.pcm(G, d["X0"], d["Codo"], allf[no:], S=d["S"])
        keep = d["odo"] + [q for q, a in zip(allf[no:], acc) if a]
        X, h = opt.solve(graph.PoseGraph(G, n, keep, fixed=[0]), start, **kw)
        extra["Q"] = Q
        return X, ~acc, dict(extra, it=len(h["cost"]) - 1, conv=h["converged"])
    rej = robust.chi2(pg, X)[no:] > d["c2"]
    return X, rej, dict(extra, it=len(h["cost"]) - 1, conv=h["converged"])


def score(d, X, rej, is_out):
    p, r = robust.precision_recall(rej, is_out)
    out = dict(dev=dev(d, X), prec=p, rec=r, true_rej=int(np.sum(rej & ~is_out)), false_acc=int(np.sum(~rej & is_out)))
    if d["Xgt"] is not None:
        out["ate"] = float(np.sqrt(np.mean(np.sum((X[:, :3, 3] - d["Xgt"][:, :3, 3]) ** 2, 1))))
    return out


def solve_row(d, key, phi=PHI):
    """key = (graph, policy, ratio, seed, start, method): one solve, its scores as a JSON row, and the final positions."""
    name, policy, ratio, seed, start, m = key
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        allf, is_out = make(d, policy, ratio, seed)
        t0 = time.perf_counter()
        X, rej, ex = solve_method(d, m, allf, {"dr": d["X0"], "opt": d["Xs"]}[start], phi=phi)
        t = time.perf_counter() - t0
    k = d["G"].dim // 3 + 1
    return dict(key=list(key), phi=phi, n_false=int(is_out.sum()), true_rej=int(np.sum(rej & ~is_out)),
                false_acc=int(np.sum(~rej & is_out)), dev=dev(d, X), it=ex["it"], conv=bool(ex["conv"]), t=round(t, 2),
                warn=[f"{w.category.__name__}: {w.message}" for w in wl]), X[:, :k, k]


def pmap(f, jobs, procs=12):
    """f over jobs in at most `procs` processes, in the order they finish, with a progress line."""
    t0 = time.time()
    with Pool(procs) as pool:
        for k, o in enumerate(pool.imap_unordered(f, jobs)):
            yield o
            if (k + 1) % max(1, len(jobs) // 20) == 0 or k + 1 == len(jobs):
                print(f"  {k + 1}/{len(jobs)}, {time.time() - t0:.0f} s, load {os.getloadavg()[0]:.0f}", flush=True)


def raw(name, smoke=SMOKE):
    """The raw rows of an experiment, data/<name>.jsonl (smoke runs: smoke/data/)."""
    p = HERE / ("smoke" if smoke else ".") / "data" / f"{name}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def read_raw(name, smoke=SMOKE):
    return [json.loads(l) for l in raw(name, smoke).read_text().splitlines()]


def write_raw(name, rows):
    raw(name).write_text("".join(json.dumps(r, default=_plain) + "\n" for r in rows))


def _solve(job):
    return job, *solve_row(D[job[0][0]], *job)


def sweep(name, graphs, jobs, procs=12):
    """Every job (key, phi) of solve_row on graphs[key[0]], each row appended to raw(name) as it finishes, with dev0, the
    distance from the same method's answer on the clean graph (ratio 0) from the same start. The clean jobs run first. A
    run that was interrupted continues: finished jobs are skipped, the clean ones solved again for their positions."""
    global D
    D = graphs                                            # the workers fork after this
    ref = lambda j: (j[0][0], *j[0][4:], j[1])
    done = {(tuple(r["key"]), r["phi"]) for r in read_raw(name)} if raw(name).exists() else set()
    clean, P0 = [j for j in jobs if j[0][2] == 0], {}
    with open(raw(name), "a") as f:
        for stage in (clean, [j for j in jobs if j[0][2] > 0 and j not in done]):
            for j, row, P in pmap(_solve, stage, procs):
                if j[0][2] == 0:
                    P0[ref(j)] = P
                row["dev0"] = float(np.sqrt(np.mean(np.sum((P - P0[ref(j)]) ** 2, 1))))
                if j not in done:
                    f.write(json.dumps(row, default=_plain) + "\n")
                    f.flush()
    return read_raw(name)


def publish(values):
    """Values of a finished experiment into results.json; validate.py recomputes them from the same raw rows."""
    f = HERE / "results.json"
    r = json.loads(f.read_text())
    r["values"].update(values)
    f.write_text(json.dumps(r, indent=1, default=_plain) + "\n")
