"""Since 28 December 2026 KeyframeSLAM gives up a lost frame's pose, and after five of them starts a new piece of map that knows nothing of the old one.
Is that better than going on from the prediction, or does it only leave frames out? The drop patterns of data/spread.json on three stretches, both versions,
scored on the same frames. No check.

Written before the run. If the old version's median ATE over the frames that the new one gives out is within 1.25 times the new one's, the gain in ATE is only the
choice of frames. Beside it the motion over 10 tracked frames: every pair in the old version, every pair within one piece in the new one.
Known answers: nothing dropped gives the same ATE in both; the old version gives the ATEs stored in data/velocity.json (with SLAMFOUNDRY_NATIVE=0, with which they
were made; the compiled kernels change the last digits, and four of 51 runs, all with losses, then differ by up to 0.63 m).

    git worktree add ../old 798fa59
    PYTHONPATH=../old python chapters/17-real-time/diag_pieces.py track old.npz [--smoke]
    PYTHONPATH=.      python chapters/17-real-time/diag_pieces.py track new.npz [--smoke]
    python chapters/17-real-time/diag_pieces.py compare old.npz new.npz        then --values"""
import json
import os
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
STARTS = 0, 600, 1200


def track(a):
    """One pattern: frame numbers, poses in the world of their piece, the number of the piece (-1: lost), and whether trajectory() gives the frame."""
    sys.path[:0] = [str(Path(os.environ["PYTHONPATH"]).resolve())]
    from slamfoundry import system                                 # before diag_spread, which puts this tree first
    assert Path(system.__file__).is_relative_to(Path(os.environ["PYTHONPATH"]).resolve()), system.__file__
    import cv2
    sys.path.insert(1, str(HERE))
    import diag_spread
    name, seq, f0 = a
    KD, _, K, B, V = diag_spread.setup()
    s, ix = system.KeyframeSLAM(K, B, V), np.array(seq) + f0
    for k, q in zip(ix, seq):
        s.step(*[cv2.imread(str(KD / d / f"{k:06d}.png"), 0) for d in ("image_0", "image_1")], int(q))
    if not hasattr(s, "pieces"):
        return name, ix, s.trajectory(), np.zeros(len(ix), int), np.ones(len(ix), bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                            # that the map is in pieces is the point
        p, given, T = s.pieces(), np.isfinite(s.trajectory()).all((1, 2)), np.full((len(ix), 4, 4), np.nan)
        for q in np.unique(p[p >= 0]):
            T[p == q] = s.trajectory(int(q))[p == q]
    return name, ix, T, p, given & (p >= 0)


def compare(old, new):
    from slamfoundry import datasets, eval as ev
    from slamfoundry.pose import inv_T
    G, rows = datasets.kitti_poses("00"), []

    def ate(ix, T, q):
        return ev.ate(G[ix[q]], ev.align(G[ix[q]], T[q], "se3")[0])[1]

    def motion(ix, T, p, L=10):
        ok = np.flatnonzero((p[:-L] == p[L:]) & (p[:-L] >= 0))
        E = inv_T(inv_T(G[ix[ok]]) @ G[ix[ok + L]]) @ (inv_T(T[ok]) @ T[ok + L])
        return np.linalg.norm(E[:, :3, 3], axis=1)
    O, N = np.load(old), np.load(new)
    for name in sorted({n.split("/")[0] for n in N.files}):
        ix, To, po, _ = (O[f"{name}/{q}"] for q in ("ix", "T", "p", "given"))
        Tn, pn, g = (N[f"{name}/{q}"] for q in ("T", "p", "given"))
        a, b = motion(ix, To, po), motion(ix, Tn, pn)
        rows.append(dict(f0=int(name.split("_")[0]), factor=float(name.split("_")[1]), old_all=ate(ix, To, po >= 0), old_same=ate(ix, To, g), new=ate(ix, Tn, g),
                         given=float(g.mean()), placed=float((pn >= 0).mean()), pieces=len(np.unique(pn[pn >= 0])), old_jumps=float((a > 1).mean()), new_jumps=float((b > 1).mean())))
    return rows


def values():
    from _common import diagnostic
    rows = [r for r in json.loads((HERE / "data" / "pieces.json").read_text()) if r["factor"] > 0]
    v = {}
    for f0 in STARTS:
        m = {k: float(np.median([r[k] for r in rows if r["f0"] == f0])) for k in rows[0]}
        v |= {f"pc_all_{f0}": f"{m['old_all']:.2f}", f"pc_old_{f0}": f"{m['old_same']:.2f}", f"pc_new_{f0}": f"{m['new']:.2f}", f"pc_given_{f0}": f"{100 * m['given']:.0f}",
              f"pc_oldjump_{f0}": f"{100 * m['old_jumps']:.1f}", f"pc_newjump_{f0}": f"{100 * m['new_jumps']:.1f}"}
    v |= {"pc_runs": len(rows), "pc_better": sum(r["new"] < r["old_same"] for r in rows), "pc_placed": f"{100 * np.median([r['placed'] for r in rows]):.0f}",
          "pc_whole": sum(r["pieces"] == 1 for r in rows), "pc_max": max(r["pieces"] for r in rows)}
    diagnostic(__file__, v)
    print(v)


if __name__ == "__main__":
    if sys.argv[1] == "track":
        pat = [(o["factor"], o["seq"]) for o in json.loads((HERE / "data" / "spread.json").read_text())]
        jobs = [(f"{f0}_{f}", q, f0) for f0 in STARTS for f, q in pat]
        with Pool(int(os.environ.get("SLAM_PROCS", 6))) as pool:
            out = pool.map(track, [jobs[0], jobs[8]] if "--smoke" in sys.argv else jobs, chunksize=1)
        np.savez(sys.argv[2], **{f"{o[0]}/{n}": x for o in out for n, x in zip(("ix", "T", "p", "given"), o[1:])})
        sys.exit()
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]
    if sys.argv[1] == "compare":
        rows = compare(*sys.argv[2:4])
        for r in rows:
            print("  ".join(f"{k} {x:.3g}" for k, x in r.items()))
        if len(rows) == 51:
            (HERE / "data" / "pieces.json").write_text(json.dumps(rows) + "\n")
    else:
        values()
