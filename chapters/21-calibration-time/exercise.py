"""Chapter 21, the reader's lab. Fill in project_td, then run:

    python chapters/21-calibration-time/exercise.py              # your function
    python chapters/21-calibration-time/exercise.py --reference  # slamfoundry's, to check the harness (must print "all agree")

project_td is the pixel model with a time offset (@eq-td-pixel) and its derivative in t_d (@eq-td-jac). The harness
uses it three times: on the worked example of the chapter (10 ms at 1 rad/s, a feature at the image centre), against
central differences of your own model, and in a one-parameter Gauss-Newton that estimates t_d from 40 simulated
observations whose true offset is 15 ms (data/exercise.json, written by validate.py). Runs in under a second; needs
no dataset.
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import calib

HERE = Path(__file__).resolve().parent


def project_td(K, R_WC, p_WC, w_C, v_W, X, td):
    """Pixel of the world point X in an image stamped t but taken at t + td. The camera pose at t is (R_WC, p_WC);
    w_C is its angular rate in the camera frame, v_W its velocity in the world frame, both held constant over td.
    Return (z, dz_dtd): the pixel (2,) and its derivative with respect to td (2,)."""
    raise NotImplementedError(
        "eq-td-pixel: R(t + td) = R_WC Exp(w_C td), p(t + td) = p_WC + v_W td,\n"
        "  Xc = R(t + td)^T (X - p(t + td)), z = (fx x/z + cx, fy y/z + cy)\n"
        "eq-td-jac: dXc/dtd = -w_C x Xc - R(t + td)^T v_W, then dz/dtd = J_pi dXc/dtd with\n"
        "  J_pi = [[fx/z, 0, -fx x/z^2], [0, fy/z, -fy y/z^2]]  (use slamfoundry.lie.exp_so3 and np.cross)")


if "--reference" in sys.argv:
    project_td = calib.project_td                                             # noqa: F811

ex = json.loads((HERE / "data" / "exercise.json").read_text())
K = np.array(ex["K"])

# 1. the worked example
z0, J0 = project_td(K, np.eye(3), np.zeros(3), np.array([0.0, 1.0, 0.0]), np.zeros(3), np.array([0.0, 0.0, 3.0]), 0.0)
z1, _ = project_td(K, np.eye(3), np.zeros(3), np.array([0.0, 1.0, 0.0]), np.zeros(3), np.array([0.0, 0.0, 3.0]), 0.010)

# 2. your Jacobian against central differences of your own model
o = ex["obs"][0]
args = [np.array(o[k]) for k in ("R", "p", "w", "v", "X")]
_, Jd = project_td(K, *args, 0.0)
num = (project_td(K, *args, 1e-6)[0] - project_td(K, *args, -1e-6)[0]) / 2e-6
print(f"Jacobian against central differences: relative error {np.linalg.norm(Jd - num) / np.linalg.norm(Jd):.1e}"
      " (should be below 1e-6)")

# 3. Gauss-Newton on t_d alone: the poses, rates and points are known, only the clock is not
td = 0.0
for _ in range(6):
    r, J = [], []
    for o in ex["obs"]:
        z, Jz = project_td(K, *(np.array(o[k]) for k in ("R", "p", "w", "v", "X")), td)
        r.append(z - np.array(o["z"])); J.append(Jz)
    r, J = np.concatenate(r), np.concatenate(J)
    td -= J @ r / (J @ J)
print(f"estimated t_d = {1e3 * td:.3f} ms (true {1e3 * ex['td_true']:.1f} ms, 0.3 px of pixel noise)")

rows = [("h1_hand", f"{abs(J0[0]) * 0.010:.3f}", 0.0, 1e-3),
        ("h1_exact", f"{abs(z1[0] - z0[0]):.4f}", 0.0, 1e-4),
        ("ex_jac0", f"{Jd[0]:.4f}", 0.0, 1e-3),
        ("ex_td_ms", f"{1e3 * td:.3f}", 0.0, 1e-3)]
sys.exit(0 if compare(rows, __file__) else 1)
