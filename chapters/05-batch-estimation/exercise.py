"""Chapter 05, the reader's lab. Fill in gn_step and huber_weight below, then run

    set -a; source .env.local; set +a
    python chapters/05-batch-estimation/exercise.py               # your functions
    python chapters/05-batch-estimation/exercise.py --reference   # the book's; must print "all agree"

Your functions solve the chapter's KITTI 00 pose graph (455 keyframes, 6 loop closures, keyframe 0 held at the truth)
with ten Gauss-Newton steps from dead reckoning, and then the same graph with one false loop closure, where each step
is reweighted with your Huber weight (IRLS). The final cost and the position errors against the ground truth are
printed beside the book's. The graph, its noise and the false closure are built exactly as in validate.py.
"""
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, lie, opt

REF_RUN = "--reference" in sys.argv


def gn_step(X, graph, w=None):
    """One Gauss-Newton step on the manifold.
    X: (N, 4, 4) poses. graph.residual(X) -> (nb, 6) whitened residual blocks; graph.jacobian(X) -> sparse (6 nb, 6 n)
    Jacobian with respect to the right-perturbation tangent of the free poses, graph.free (their indices, in order).
    w: one weight per residual block, or None for plain least squares. Returns the new poses."""
    raise NotImplementedError("eq-gn-step: scale the rows of block i of r and J by sqrt(w_i); H = J^T J, g = J^T r; "
                              "solve H dx = -g (scipy.sparse.linalg.spsolve on H.tocsc()); then eq-plus: for the "
                              "k-th free pose, X[free[k]] @ lie.exp_se3(dx[6k:6k+6]). Do not change X in place")


def huber_weight(u, k):
    """IRLS weight of the Huber kernel for Mahalanobis norms u (array) and threshold k."""
    raise NotImplementedError("eq-huber: w(u) = rho'(u) / u; rho = u^2/2 for u <= k and k (u - k/2) beyond")


if REF_RUN:
    def gn_step(X, graph, w=None):
        r = graph.residual(X)
        sw = np.repeat(np.ones(len(r)) if w is None else np.sqrt(w), 6)
        J = sp.diags(sw) @ graph.jacobian(X)
        dx = spsolve((J.T @ J).tocsc(), -(J.T @ (sw * r.ravel())))
        return graph.retract(X, dx)

    def huber_weight(u, k):
        return opt.huber(k).weight(u)


T = datasets.kitti_poses("00")
G = opt.kitti_pose_graph(T, seed=0)
Xt, X0, fac = G["X"], G["X0"], G["factors"]
N = len(Xt)


def ate(X):
    return float(np.sqrt(np.mean(np.sum((X[:, :3, 3] - Xt[:, :3, 3]) ** 2, 1))))


def cost(graph, X):
    return 0.5 * float(np.sum(graph.residual(X) ** 2))


# 1. plain Gauss-Newton, ten steps
g = opt.PoseGraph(N, fac, fixed=[0])
X = X0.copy()
for _ in range(10):
    X = gn_step(X, g)
gn_cost, gn_ate = cost(g, X), ate(X)

# 2. one false loop closure (Z = identity between the first keyframe from N/2 on with an earlier partner about 50 m
#    away, and that partner), Huber IRLS, ten steps; the same selection as validate.py since 2026-12-20
jf = next(j for j in range(N // 2, N)
          if np.abs(np.linalg.norm(Xt[: j - 49, :3, 3] - Xt[j, :3, 3], axis=1) - 50.0).min() <= 1.0)
d = np.linalg.norm(Xt[:, :3, 3] - Xt[jf, :3, 3], axis=1)
i_f = int(np.argmin(np.abs(d[: jf - 49] - 50.0)))
go = opt.PoseGraph(N, fac + [(i_f, jf, np.eye(4), fac[-1][3])], fixed=[0])
k = float(np.sqrt(chi2.ppf(0.95, 6)))
X = X0.copy()
for _ in range(10):
    X = gn_step(X, go, huber_weight(np.linalg.norm(go.residual(X), axis=1), k))
hub_ate = ate(X)

ok = compare([
    ("ex_gn_cost", f"{gn_cost:.6f}", 1e-6, 0),
    ("ex_gn_ate_m", f"{gn_ate:.6f}", 1e-5, 0),
    ("ex_huber_ate_m", f"{hub_ate:.6f}", 1e-5, 0),
], __file__)
sys.exit(0 if ok else 1)
