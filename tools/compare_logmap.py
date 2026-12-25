"""Row 2.1, cause of the GTSAM disagreement at small angles and near pi: slamfoundry's Jr^-1 and GTSAM 4.2's
Pose3.LogmapDerivative against mpmath at 50 digits, at the same group elements. Whoever is off mpmath is wrong."""
import sys, pathlib
import gtsam
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tests"))
import lie_reference as ref
from slamfoundry import lie
from slamfoundry.core import lie as cl

P = lie.GTSAM_PERM
rng = np.random.default_rng(1)
print("angle       slamfoundry vs mpmath   GTSAM LogmapDerivative vs mpmath   GTSAM Logmap vs exact tangent")
for th in (1e-12, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 0.1, 1.0, 3.0, np.pi - 1e-2, np.pi - 1e-3, np.pi - 1e-4):
    e = np.zeros(3)
    for _ in range(20):
        a = rng.normal(size=3); a /= np.linalg.norm(a)
        xi = np.r_[rng.normal(size=3), th * a]
        J = ref.jacobians("SE(3)", xi)["jr_inv"]
        E = gtsam.Pose3(ref.exp("SE(3)", xi))
        b = np.abs(J).max()
        e = np.maximum(e, [np.abs(cl.jr_inv_se3(xi) - J).max() / b,
                           np.abs(P.T @ gtsam.Pose3.LogmapDerivative(E) @ P - J).max() / b,
                           np.abs(P.T @ gtsam.Pose3.Logmap(E) - xi).max() / np.abs(xi).max()])
    print(f"{th:.6g}".ljust(12), *(f"{x:.1e}".ljust(20) for x in e))
