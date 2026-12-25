"""Chapter 33, the reader's lab. Fill in chordal_rotations and multipliers below, then run

    set -a; source .env.local; set +a
    python chapters/33-certificates/exercise.py               # your functions
    python chapters/33-certificates/exercise.py --reference   # the book's; must print "all agree"

On intel (1728 poses, SE-Sync's objective and weights) your chordal relaxation gives a start; the book's Newton
refines it; your multipliers build the certificate at the start and at the optimum. Printed beside the book's: the
cost of your chordal start, the certificate's smallest eigenvalue there, the final cost, and the first non-zero
eigenvalue of the certificate at the optimum (the margin by which the optimum is certified).
"""
import os
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import graph, certify as cf

REF_RUN = "--reference" in sys.argv


def chordal_rotations(e):
    """e: dict with I, J (m,), R (m, d, d) measured relative rotations R~_ij, kappa (m,), d, n.
    Returns (n, d, d) rotations: minimise sum kappa ||R_j - R_i R~_ij||_F^2 over unconstrained d x d matrices with
    R_0 = I, then project every block onto SO(d)."""
    raise NotImplementedError(
        "eq-certify-chordal: the unknowns are the rows of R_1..R_{n-1}; the normal matrix is the connection Laplacian "
        "L (d n square): L_ii += kappa I, L_jj += kappa I, L_ij -= kappa R~, L_ji -= kappa R~^T for each edge. Solve "
        "L[d:, d:] X = -L[d:, :d] (X: (d (n-1), d), the transposed rotations), stack [I, X^T] into (d, d n), reshape "
        "to blocks, then eq-certify-project: U diag(1, .., det(U V^T)) V^T from the SVD of each block")


def multipliers(M, Y, n, d):
    """M: (n + d n) square data matrix; Y = [t_0..t_{n-1} | R_0..R_{n-1}] of shape (d, n + d n).
    Returns Lambda (n, d, d): Lambda_i = Sym(Y_i^T (Y M)_i), (Y M)_i the d columns of Y M of rotation i."""
    raise NotImplementedError(
        "eq-certify-lambda: G = (M @ Y.T).T, take columns n + d i .. n + d i + d - 1 of G and of Y for each i, "
        "A_i = Y_i^T G_i, Lambda_i = (A_i + A_i^T) / 2")


if REF_RUN:
    chordal_rotations, multipliers = cf.chordal_rotations, cf.multipliers


def lam(M, Y, n, d, k=None):
    Lam = multipliers(M, Y, n, d)
    S = (M - sp.block_diag([sp.csc_matrix((n, n))] + list(Lam), format="csc")).tocsc()      # eq-certify-S
    return cf.min_eigenvalue(S, n, d, k=k)[0]


g = graph.read_g2o(Path(os.environ["SLAM_EXTRA"]) / "g2o" / "intel.g2o")
e = cf.sync_edges(g["factors"], g["info"], 2)
n, d = e["n"], 2
M = cf.data_matrix(e)
R = chordal_rotations(e)
assert R.shape == (n, d, d) and np.allclose(R[0], np.eye(d)), "pose 0 must be the identity"
Yc = cf.from_rotations(M, R, n)
x, _ = cf.newton(e, M, (Yc[:, :n].T.copy(), R), g_abs=1e-10 * float(abs(M).sum(1).max()))
Y = cf.optimal_translations(M, cf.LiftedSync(e, d).to_Y(x), n)
ok = compare([
    ("ex_F_chordal", f"{cf.cost(M, Yc):.8g}", 1e-6, 0),
    ("ex_lam_chordal", f"{lam(M, Yc, n, d)[0]:.6g}", 1e-4, 0),
    ("ex_F", f"{cf.cost(M, Y):.8g}", 1e-7, 0),
    ("ex_lam3", f"{lam(M, Y, n, d)[2]:.6g}", 1e-4, 0),
], __file__)
sys.exit(0 if ok else 1)
