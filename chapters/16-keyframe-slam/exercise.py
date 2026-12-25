"""Chapter 16, your lab: the keyframe culling decision and the loop-correction propagation.

Fill in the two functions below, then run
    python chapters/16-keyframe-slam/exercise.py              (your functions)
    python chapters/16-keyframe-slam/exercise.py --reference  (slamfoundry's, must print "all agree")
It checks your culling rule on four cases worked in the text, then corrects the four-keyframe loop of the text and the
last loop the lab closed on KITTI 00 (data/ex_loop.json, written by validate.py), with your propagation as the start of
slamfoundry's pose graph, and prints your numbers beside the book's. It runs in a few seconds.
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, system
from slamfoundry import eval as ev
from slamfoundry.pose import make_T

REF = "--reference" in sys.argv


def redundant_keyframe(levels_kf, close, levels_others, cull_ratio=0.9, cull_obs=3):
    """eq-sys-cull: True when more than cull_ratio of the keyframe's close points are each seen by more than cull_obs
    other keyframes at a pyramid level <= the point's level in this keyframe + 1. levels_kf (m,), close (m,) bool,
    levels_others: list of m arrays."""
    if REF:
        return system.redundant_keyframe(levels_kf, close, levels_others, cull_ratio, cull_obs)
    raise NotImplementedError("eq-sys-cull: count the close points; for each, count others with level <= l + 1")


def propagate(Twc, neighbours, k, T_k_new):
    """eq-sys-propagate: the start of the pose graph. Keyframe k moves to T_k_new; every keyframe in `neighbours` moves
    with it rigidly (its pose relative to k unchanged); all others stay. Twc (n, 4, 4) camera-in-world."""
    if REF:
        X0 = Twc.copy()
        D = T_k_new @ np.linalg.inv(Twc[k])
        for i in list(neighbours) + [k]:
            X0[i] = D @ Twc[i]
        return X0
    raise NotImplementedError("eq-sys-propagate: D = T_k_new Twc[k]^-1, applied on the left")


def solve(Twc, edges, loops, l, X0, iters=20, depth=1.0):
    """slamfoundry's essential-graph solve from your start X0 (the same as system.correct_loop after its first lines)."""
    meas = [(i, j, np.linalg.inv(Twc[i]) @ Twc[j]) for i, j in edges]
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    n = len(Twc)
    pr = np.array([(i, j) for i, j in edges] + [(i, j) for i, j, _ in loops])
    _, lab = connected_components(sp.csr_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)), directed=False)
    fixed = [l] + [int(np.flatnonzero(lab == c)[0]) for c in np.unique(lab) if c != lab[l]]
    return system.pose_graph(X0, meas + list(loops), fixed, iters, depth)[0]


# culling: the four cases of the text
lev = np.zeros(10, int)
cases = [[np.zeros(4, int)] * 9 + [np.full(4, 2)], [np.zeros(4, int)] * 10, [np.zeros(3, int)] * 10,
         [np.ones(4, int)] * 10]
n_red = sum(redundant_keyframe(lev, np.ones(10, bool), c) for c in cases)
book_red = 2                                                  # cases 2 and 4 (level 1 <= 0 + 1)

# the four keyframes of the text
Twc4 = np.array([make_T(np.eye(3), [x, 0, 0]) for x in (0.0, 10.0, 20.0, 30.0)])
T3 = make_T(np.eye(3), [28.0, 0, 0])
X4 = solve(Twc4, [(0, 1), (1, 2), (2, 3)], [(0, 3, T3)], 0, propagate(Twc4, [2], 3, T3))
p31 = (X4[3] @ np.linalg.inv(Twc4[3]) @ [31.0, 0, 0, 1])[0]

# propagate on its own: the solver above reaches the same end from a wrong start, so a side error hides there.
# Keyframe 1 at (10, 0, 0) turns 90 degrees left and moves to (10, 1, 0). Keyframe 2, 2 m ahead of it, must stay 2 m
# ahead, now along +y: (10, 3, 0), turned with it. Keyframe 0 is no neighbour and stays
Rz = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
Tp = propagate(np.array([make_T(np.eye(3), [x, 0, 0]) for x in (0.0, 10.0, 12.0)]), [2], 1, make_T(Rz, [10.0, 1, 0]))
want = np.array([make_T(np.eye(3), [0.0, 0, 0]), make_T(Rz, [10.0, 1, 0]), make_T(Rz, [10.0, 3, 0])])
ok_prop = bool(np.allclose(Tp, want, atol=1e-12))
print(f"propagate: keyframe 2 at {np.round(Tp[2, :3, 3], 3).tolist()}, by hand [10, 3, 0]: {'agree' if ok_prop else 'NO'}")
if not ok_prop:
    sys.exit(1)

# the last loop of the KITTI run
d = json.loads((Path(__file__).resolve().parent / "data" / "ex_loop.json").read_text())
Twc = np.array(d["Twc"])
loops = [(i, j, np.array(Z)) for i, j, Z in d["loops"]]
X = solve(Twc, [tuple(e) for e in d["edges"]], loops, d["l"], propagate(Twc, d["nb"], d["k"], np.array(d["T_k_new"])),
          depth=d["depth"])
act = np.array(d["active"], bool)
G = datasets.kitti_poses("00")[np.array(d["kf_frames"])][act]
Xa = X[act]
ate = ev.ate(G, ev.align(G, Xa, "se3")[0])[1]

ok = compare([("ex_hand_p1", f"{X4[1, 0, 3]:.4f}", 0, 1e-4), ("ex_hand_p3", f"{X4[3, 0, 3]:.4f}", 0, 1e-4),
              ("ex_hand_point", f"{p31:.4f}", 0, 1e-4), ("ex_loop_ate", f"{ate:.3f}", 0, 2e-3)], __file__)
print(f"culling: {n_red} of 4 cases redundant, the book's answer {book_red}: {'agree' if n_red == book_red else 'NO'}")
sys.exit(0 if ok and n_red == book_red else 1)
