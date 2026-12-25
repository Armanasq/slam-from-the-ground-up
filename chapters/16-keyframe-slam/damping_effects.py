"""What did the start damping of the loop solve do to this chapter's own results? Two runs with everything else equal, one from opt.solve's
1e-3, one from system.pose_graph's 1e-12. Usage: python chapters/16-keyframe-slam/damping_effects.py   (25 min on 11 processes; --smoke: 1 min)

1. F1's gap (frames 3545 to 3559 dropped) from five start frames. F1 passed in the run of 23 December and failed in the one of 25 December, and the
   damping had changed in between. Known answers, those two runs: start 0 gives 0.15 m and 0.63 deg from 1e-3, 0.41 m and 1.51 deg from 1e-12.
   Criterion, written before the run: the damping is the cause if all five errors from 1e-12 exceed all five from 1e-3, in metres or in
   degrees (chance 1 in 252). If the two groups overlap, F1 measures the spread between runs.
2. The closure with the largest correction, solved again with the rotations weighted 100 times less. Known answer: with identity weights the solve from
   1e-12 gives the poses that the run itself used, to 1e-9 m. Question: does the unfinished solve from 1e-3 explain the 0.7 m that this
   weighting seemed to cost until 25 December? It does if twenty iterations from 1e-3 cost over 0.5 m and 500 iterations from the same start under 0.2 m."""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
SMOKE = "--smoke" in sys.argv
g = {"__file__": str(HERE / "validate.py"), "__name__": "setup"}
exec(compile((HERE / "validate.py").read_text().split("\nS = system.Settings\n")[0], "validate.py", "exec"), g)       # data and calibration of the lab
from _common import diagnostic                                   # noqa: E402
from slamfoundry import eval as ev, graph, lie, opt, system          # noqa: E402
from slamfoundry.pose import inv_T, rotation_angle                   # noqa: E402

TG, OLD, NEW = g["TG"], 1e-3, 1e-12
GAP = range(3545, 3560)
STARTS, END = (range(2), 120) if SMOKE else (range(5), 3700)


def pose_graph(tau, w_rot=1.0, n_loops=0, cap=None):
    """system.pose_graph with another start damping, weight of the rotations and iteration cap."""
    def f(X0, edges, fixed, iters=20, depth=1.0):
        L = np.diag(np.sqrt([1, 1, 1, w_rot, w_rot, w_rot]))
        return opt.solve(graph.PoseGraph(lie.SE3, len(X0), [(i, j, Z, L) for i, j, Z in edges], fixed=fixed), X0, max_iter=cap or iters, tau=tau)
    return f


def track(ix):
    return system.run(g["kitti_frames"](ix), g["K"], g["B_M"], g["vocabulary"]("euroc"), system.Settings(), None)


def gap(job):
    s0, tau = job
    system.pose_graph = pose_graph(tau)
    ix = [i for i in range(s0, END) if i not in GAP]
    T, st = track(ix)
    a, b = (ix.index(3544), ix.index(3560)) if not SMOKE else (50, 60)
    E = inv_T(inv_T(TG[ix[a]]) @ TG[ix[b]]) @ (inv_T(T[a]) @ T[b])
    return dict(start=s0, tau=tau, m=float(np.linalg.norm(E[:3, 3])), deg=float(np.degrees(rotation_angle(E[:3, :3]))), reloc=bool(st["reloc"][b]))


def closure(_):
    """The full run up to its largest closure, then that closure solved with other weights and dampings. Returns the keyframe ATEs."""
    _, st = track(range(len(TG)))
    c = max(st["closures"], key=lambda e: e["jump"])
    act, q = c["active"], c["inputs"]
    Gs = TG[np.array(st["kf_frame"])[:len(act)]][act]

    def ate(P):
        T = np.tile(np.eye(4), (act.sum(), 1, 1))
        T[:, :3, 3] = P[act]
        return float(ev.ate(Gs, ev.align(Gs, T, "se3")[0])[1])

    def again(**kw):
        system.pose_graph = pose_graph(**kw)
        X, h = system.correct_loop(q["Twc"], q["Twc"], q["edges"], q["loops"], c["l"], q["nb"], q["T_k_new"], c["k"])
        return X[:, :3, 3], bool(h["converged"])
    P, _ = again(tau=NEW)
    assert np.abs(P - c["after"]).max() < 1e-9, "the closure is not reproduced"
    out = {"identity": (ate(P), True)}
    for name, kw in (("new", dict(tau=NEW)), ("old", dict(tau=OLD)), ("old_500", dict(tau=OLD, cap=500))):
        P, ok = again(w_rot=0.01, **kw)
        out[name] = (ate(P), ok)
    return out


if __name__ == "__main__":
    g["vocabulary"]("euroc")
    with mp.get_context("fork").Pool(11, maxtasksperchild=1) as pool:
        cl = None if SMOKE else pool.apply_async(closure, (0,))
        rows = pool.map(gap, [(s, t) for s in STARTS for t in (OLD, NEW)], chunksize=1)
        cl = cl and cl.get()
    for r in rows:
        print(r)
    if SMOKE:                                                    # no loop closes in 120 frames: both dampings must agree
        assert all(a["m"] == b["m"] for a, b in zip(rows[::2], rows[1::2]))
        sys.exit(print("SMOKE PASS"))
    old, new = ([r for r in rows if r["tau"] == t] for t in (OLD, NEW))
    for r, want in ((old[0], (0.15, 0.63)), (new[0], (0.41, 1.51))):
        assert (round(r["m"], 2), round(r["deg"], 2)) == want, (r, want)
    print("closure", cl)
    v = {"de_n": len(old)}
    for tag, rs in (("old", old), ("new", new)):
        v |= {f"de_{tag}_fail": sum(not (r["reloc"] and r["m"] <= 0.5 and r["deg"] <= 1.0) for r in rs),
              f"de_{tag}_m": f"{min(r['m'] for r in rs):.2f} to {max(r['m'] for r in rs):.2f}",
              f"de_{tag}_deg": f"{min(r['deg'] for r in rs):.2f} to {max(r['deg'] for r in rs):.2f}"}
    v["de_separate"] = any(min(r[k] for r in new) > max(r[k] for r in old) for k in ("m", "deg"))
    v |= {f"de_rot001_{k}": f"{x:.2f}" for k, (x, _) in cl.items()} | {f"de_rot001_{k}_done": ok for k, (_, ok) in cl.items()}
    print(v)
    diagnostic(__file__, v)
