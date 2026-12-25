"""Why did the run without culling from frame 5 end at 7 m? data/bent_loop.npz is the pose graph of the closure at which its error doubles
(frame 2481 to 410), as the system gave it to correct_loop. This script solves it again with more iterations, and with less information on
that one loop. If the solver is at fault, more iterations lower the ATE. If the equal weights are, less information does.
Known answer: 20 iterations with equal weights must return the keyframe positions that the run itself went on with.
Run: python chapters/16-keyframe-slam/loop_weight.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
from _common import diagnostic
from slamfoundry import datasets, eval as ev, graph, lie, opt, system

g = np.load(HERE / "data" / "bent_loop.npz")
truth, active = datasets.kitti_poses("00")[g["frames"]], g["active"]
edges, loops = [tuple(e) for e in g["edges"]], [(i, j, Z) for (i, j), Z in zip(g["loop_pairs"], g["loop_Z"])]


def ate(X):
    return float(ev.ate(truth[active], ev.align(truth[active], X[active], "se3")[0])[1])


def solve(information, iters):
    """correct_loop with `information` times the identity on the last loop, the one in question."""
    def weighted(X0, E, fixed, iters, depth):
        root = [np.eye(6)] * (len(E) - 1) + [np.sqrt(information) * np.eye(6)]
        pg = graph.PoseGraph(lie.SE3, len(X0), [(*e, L) for e, L in zip(E, root)], fixed=fixed)
        return opt.solve(pg, X0, max_iter=iters, tau=1e-12)
    plain, system.pose_graph = system.pose_graph, weighted
    try:
        X, h = system.correct_loop(g["Twc"], g["Twc"], edges, loops, int(g["l"]), g["nb"].tolist(), g["T_k_new"], int(g["k"]), iters)
    finally:
        system.pose_graph = plain
    return X, len(h["cost"]) - 1, h["converged"]


i, j, Z = loops[-1]
G = np.linalg.inv(truth[i]) @ truth[j]                                        # the loop as the reference has it
E = np.linalg.inv(G) @ Z
v = {"lw_before": f"{ate(g['Twc']):.2f}", "lw_apart": f"{np.linalg.norm(G[:3, 3]):.1f}", "lw_err": f"{np.linalg.norm(E[:3, 3]):.1f}",
     "lw_err_deg": f"{np.degrees(np.linalg.norm(lie.SO3.log(E[:3, :3]))):.1f}"}
for name, information, iters in (("run", 1, 20), ("long", 1, 500), ("tenth", 0.1, 500), ("hundredth", 0.01, 500), ("cm", 1e-4, 500)):
    X, n, ok = solve(information, iters)
    if name == "run":
        assert np.abs(X[:, :3, 3] - g["after"]).max() < 1e-6, "not the graph that the run solved"
    v |= {f"lw_{name}_ate": f"{ate(X):.2f}", f"lw_{name}_iters": n}
    print(f"information {information:<7g} iterations {n:3d} converged {ok}  ATE {ate(X):.3f} m")
print("ATE before the closure", v["lw_before"], "m")
diagnostic(__file__, v)
