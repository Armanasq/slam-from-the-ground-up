"""Chapter 20, the reader's lab. Fill in the two functions, then run:

    python chapters/20-visual-inertial/exercise.py              # your functions
    python chapters/20-visual-inertial/exercise.py --reference  # slamfoundry's, to check the harness (must print "all agree")

It reads data/exercise.json, written by validate.py: the first 2 s of V2_01 as the stereo-only window saw them (21
keyframes, body rotations, camera positions, the IMU preintegrated between them) and one feature track of the
simulated MSCKF (its Jacobian blocks). Your alignment solves @eq-align for velocities, gravity and scale; your
projection removes the feature from its residual (@eq-nullspace). Your numbers are printed beside the book's
(results.json). Runs in about a second; needs no dataset.
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import vio

HERE = Path(__file__).resolve().parent


def align(R_B, pc, pims, t_BC):
    """@eq-align, the linear solve only (no |g| refinement). R_B (N, 3, 3) body rotations, pc (N, 3) camera positions
    up to scale, pims: N - 1 preintegrated intervals with fields dR, dv, dp, dt; t_BC (3,) camera position in the body.
    Unknowns x = (v_0, ..., v_{N-1}, g, s), all in the first camera's world frame. Return (s, g)."""
    raise NotImplementedError("eq-align: for each interval i -> j = i + 1, with T = dt and Ri = R_B[i], two rows:\n"
                              "  dp + Ri^T (R_j - R_i) t_BC = Ri^T (s (pc_j - pc_i) - v_i T - g T^2 / 2)\n"
                              "  dv = Ri^T (v_j - v_i - g T)\n"
                              "stack them as A x = y and use np.linalg.lstsq (scale the columns of A to unit norm "
                              "first, then unscale x, or the badly scaled columns cost you digits)")


def nullspace_project(Hx, Hf, r):
    """@eq-nullspace. Hx (2M, 6M), Hf (2M, 3), r (2M,) for one feature seen by M clones. Return (Ho, ro): the
    rows of Q2^T Hx and Q2^T r, with Q2 an orthonormal basis of the left null space of Hf (2M - 3 columns)."""
    raise NotImplementedError("eq-nullspace: Q, _ = np.linalg.qr(Hf, mode='complete'); Q2 = Q[:, 3:]")


if "--reference" in sys.argv:
    def align(R_B, pc, pims, t_BC):                                            # noqa: F811
        a = vio.align(R_B, pc, pims, t_BC, refine=False)
        return a["s"], a["g"]

    nullspace_project = vio.nullspace_project                                  # noqa: F811


ex = json.loads((HERE / "data" / "exercise.json").read_text())
d = ex["init"]
s, g = align(np.array(d["R_B"]), np.array(d["pc"]), vio.exercise_pims(d), np.array(d["t_BC"]))
Hx, Hf, r = vio.exercise_feature(ex["msckf"])
Ho, ro = nullspace_project(Hx, Hf, r)
# Q2 is unique only up to a rotation of its columns: compare what does not depend on that choice
rows = [("ex_s_lin", f"{s:.4f}", 0.0, 2e-4),
        ("ex_g_lin_norm", f"{np.linalg.norm(g):.4f}", 0.0, 2e-4),
        ("ex_rows", len(ro), 0.0, 0.0),
        ("ex_ro_norm", f"{np.linalg.norm(ro):.6f}", 0.0, 2e-6),
        ("ex_hro_norm", f"{np.linalg.norm(Ho.T @ ro):.6f}", 0.0, 2e-6)]
sys.exit(0 if compare(rows, __file__) else 1)
