"""Chapter 13, the reader's lab. Fill in between_se2 and min_degree_order below, then run

    set -a; source .env.local; set +a
    python chapters/13-factor-graphs/exercise.py               # your functions
    python chapters/13-factor-graphs/exercise.py --reference   # the book's; must print "all agree"

Your relative-pose factor solves the intel pose graph (1728 poses, 2512 factors, pose 0 held) with ten Gauss-Newton
steps from the file's vertices; your ordering is scored by the fill-in it causes on intel and on the chapter's KITTI 00
graph. The cost and the two fill counts are printed beside the book's.
"""
import os
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, graph, opt

REF_RUN = "--reference" in sys.argv


def between_se2(Ti, Tj, Z):
    """Relative-pose factor on SE(2). Ti, Tj, Z: 3x3 poses [[R, t], [0, 1]].
    Returns r = Log(Z^-1 Ti^-1 Tj) as (rho_x, rho_y, theta), and its 3x3 Jacobians Ji, Jj with respect to right
    perturbations Ti Exp(d), Tj Exp(d)."""
    raise NotImplementedError(
        "eq-graph-between: E = Z^-1 Ti^-1 Tj; theta = atan2(E[1,0], E[0,0]); rho = V(theta)^-1 t with "
        "V = [[a, -b], [b, a]], a = sin(theta)/theta, b = (1 - cos theta)/theta (a = 1, b = 0 at theta = 0). "
        "Jj = Jr(r)^-1 with Jr from eq-graph-jrse2 (graph.jr_se2 is the book's, write your own); "
        "Ji = -Jj Ad(Tj^-1 Ti), Ad(T) = [[R, (t_y, -t_x)^T], [0, 0, 1]]")


def min_degree_order(adj):
    """adj: list of sets, adj[k] = the poses that share a factor with pose k. Returns an elimination order (a list of
    every pose once) by greedy minimum degree: repeatedly eliminate the remaining pose with the fewest remaining
    neighbours (ties: the lowest index), and join its remaining neighbours to each other. Do not change adj."""
    raise NotImplementedError("eq-graph-mindeg: copy the sets; each step pick min over remaining v of (len(nb[v]), v); "
                              "for u in nb[v]: nb[u] |= nb[v] - {u}; nb[u].discard(v); then remove v")


if REF_RUN:
    def between_se2(Ti, Tj, Z):
        return graph.between(graph.SE2, Ti, Tj, Z)

    def min_degree_order(adj):
        bits = [sum(1 << u for u in a) for a in adj]
        return graph.min_degree_order(bits)

# 1. ten Gauss-Newton steps on intel with your factor
g = graph.read_g2o(Path(os.environ["SLAM_EXTRA"]) / "g2o" / "intel.g2o")
n, fac = g["n"], g["factors"]


def residual_jacobian(X):
    r, rows, cols, vals = [], [], [], []
    a, c = np.repeat(np.arange(3), 3), np.tile(np.arange(3), 3)
    for b, (i, j, Z, L) in enumerate(fac):
        e, Ji, Jj = between_se2(X[i], X[j], Z)
        r.append(L @ e)
        for p, M in ((i, Ji), (j, Jj)):
            if p:                                                  # pose 0 is held
                rows.append(3 * b + a); cols.append(3 * (p - 1) + c); vals.append((L @ M).ravel())
    J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * len(fac), 3 * (n - 1)))
    return np.concatenate(r), J


X = g["X0"].copy()
for _ in range(10):
    r, J = residual_jacobian(X)
    dx = spsolve((J.T @ J).tocsc(), -(J.T @ r))
    X[1:] = X[1:] @ graph.exp_se2(dx.reshape(-1, 3))
gn_cost = 0.5 * float(np.sum(residual_jacobian(X)[0] ** 2))


# 2. your ordering's fill-in, counted by the book's symbolic elimination, over the free poses 1..n-1
def fill(nposes, factors):
    sets = [set() for _ in range(nposes - 1)]
    for i, j, *_ in factors:
        if i and j and i != j:
            sets[i - 1].add(j - 1); sets[j - 1].add(i - 1)
    order = min_degree_order([set(s) for s in sets])
    assert sorted(order) == list(range(nposes - 1)), "the order must hold every free pose once"
    return graph.eliminate(graph.adjacency(nposes - 1, [(a, b) for a, s in enumerate(sets) for b in s]), order)[0]


GA = opt.kitti_pose_graph(datasets.kitti_poses("00"), seed=0)
ok = compare([
    ("ex_gn_cost", f"{gn_cost:.6f}", 1e-6, 0),
    ("o_intel_mindegree_fill", fill(n, fac), 0, 0),
    ("o_kitti_mindegree_fill", fill(len(GA["X"]), GA["factors"]), 0, 0),
], __file__)
sys.exit(0 if ok else 1)
