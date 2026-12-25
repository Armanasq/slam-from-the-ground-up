"""Chapter 14, the reader's lab. Fill in dcs_scale and gnc_weights below, then run

    set -a; source .env.local; set +a
    python chapters/14-robust-backends/exercise.py               # your functions
    python chapters/14-robust-backends/exercise.py --reference   # the book's; must print "all agree"

The measurement is the lab's: intel with 20 % false loop closures in consistent groups of 20 (seed 0), solved from dead
reckoning by dynamic covariance scaling (your scale) and by GNC with truncated least squares (your weight update). For
each, the rejection precision and recall against the injected labels and the deviation from the outlier-free optimum
are printed beside the book's.
"""
import os
import sys
from pathlib import Path
import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import graph, opt, robust

REF_RUN = "--reference" in sys.argv
PHI = 1.0


def dcs_scale(chi2_l, phi):
    """Dynamic covariance scaling. chi2_l: array of squared Mahalanobis norms of the loop-closure residuals.
    Returns s, the factor that multiplies each residual (its information is multiplied by s^2)."""
    raise NotImplementedError("eq-robust-dcs: the switch that minimises s^2 chi2 + Phi (1 - s)^2 is Phi / (Phi + chi2); "
                              "Agarwal et al. take the edge of the interval they derive instead, 2 Phi / (Phi + chi2), "
                              "and never let it exceed 1")


def gnc_weights(r2, mu, c2, loss):
    """GNC weight update for loss 'gm' or 'tls'. r2: array of squared residuals, mu: control parameter, c2: inlier
    threshold, all in chi2 units. Returns the weights in [0, 1] that minimise w r2 + Phi_mu(w) for each residual."""
    raise NotImplementedError("eq-robust-gnc-gm: (mu c2 / (r2 + mu c2))^2.  eq-robust-gnc-tls: 1 when r2 <= mu/(mu+1) c2, "
                              "0 when r2 >= (mu+1)/mu c2, else sqrt(c2 mu (mu + 1) / r2) - mu")


if REF_RUN:
    dcs_scale, gnc_weights = robust.dcs_scale, robust.gnc_weights
robust.gnc_weights = gnc_weights                       # robust.gnc calls the update through the module

# the lab's graph: intel, its outlier-free optimum X*, 20 % grouped false loop closures (validate.py's make, seed 0)
g = graph.read_g2o(Path(os.environ["SLAM_EXTRA"]) / "g2o" / "intel.g2o")
G, n = g["G"], g["n"]
odo = sorted((q for q in g["factors"] if q[1] == q[0] + 1), key=lambda q: q[0])
loops = [q for q in g["factors"] if q[1] != q[0] + 1]
Xs = opt.solve(graph.PoseGraph(G, n, odo + loops, fixed=[0]), g["X0"], max_iter=300)[0]
X0 = graph.odometry_chain(G, n, g["factors"])
rng = np.random.default_rng([0, 1, 1, 200])
bad = robust.inject(G, Xs, int(round(len(loops) * 0.2 / 0.8)), "group", rng, [q[3] for q in loops])
allf = odo + loops + bad
is_out = np.r_[np.zeros(len(loops), bool), np.ones(len(bad), bool)]
loop = np.r_[np.zeros(len(odo), bool), np.ones(len(loops) + len(bad), bool)]
pg = graph.PoseGraph(G, n, allf, fixed=[0])
c2 = chi2.ppf(0.99, 3)


def report(X):
    rej = robust.chi2(pg, X)[len(odo):] > c2
    p, r = robust.precision_recall(rej, is_out)
    return f"{p:.4f}", f"{r:.4f}", f"{np.sqrt(np.mean(np.sum((X[:, :2, 2] - Xs[:, :2, 2]) ** 2, 1))):.4f}"


dcs = opt.Kernel("DCS", robust.dcs(PHI).rho, lambda u: dcs_scale(u * u, PHI) ** 2)
X_dcs = opt.solve(pg, X0, kernel=robust.on_loops(dcs, loop), max_iter=1000, dx_tol=1e-6)[0]
X_gnc = robust.gnc(pg, X0, loop, c2, loss="tls", dx_tol=1e-6)[0]
rows = []
for name, X in (("dcs", X_dcs), ("gnctls", X_gnc)):
    p, r, d = report(X)
    rows += [(f"ex_{name}_prec", p, 0, 1e-4), (f"ex_{name}_rec", r, 0, 1e-4), (f"ex_{name}_dev", d, 1e-3, 1e-4)]
sys.exit(0 if compare(rows, __file__) else 1)
