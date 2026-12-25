"""Chapter 06, the reader's lab. Fill in ekf_update and gate below, then run

    python chapters/06-slam-2d/exercise.py               # your functions
    python chapters/06-slam-2d/exercise.py --reference   # the book's; must print "all agree"

Your update runs EKF-SLAM with known data association on the chapter's loop world, 50 runs at 0.4 deg of heading
noise per step, and the mean NEES of the final robot pose is printed beside the book's. Then your update carries the
twin world (landmarks 0.7 m apart) to the loop-closure pose in 50 runs, and nearest neighbour with your gate pairs the
measurements there; the fraction of scans with a wrong pairing is printed beside the book's. The worlds, seeds and
noise are those of validate.py. About 15 s.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
from pathlib import Path
import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import assoc, filters


def ekf_update(mu, P, z, j, R):
    """One range-bearing measurement z = (range, bearing) of landmark slot j, whose position is mu[3+2j : 5+2j].
    The robot is mu[:3] = (x, y, theta). Return the new mu and P, the innovation and its covariance S."""
    raise NotImplementedError(
        "eq-ekfslam-update: zhat, Hx, Hl = assoc.observe(robot, landmark); H = [Hx Hl] acts on the five columns "
        "c = (0, 1, 2, 3+2j, 4+2j); PHt = P[:, c] @ H.T; S = H PHt[c] + R; K = PHt S^-1; innovation z - zhat with "
        "its bearing wrapped (assoc.wrap); mu += K nu, wrap mu[2]; P - K S K^T, then symmetrise")


def gate(nu, S, alpha=0.99):
    """Squared Mahalanobis distance of the innovation nu and whether it lies inside the gate of probability alpha."""
    raise NotImplementedError("eq-assoc-gate: d2 = nu^T S^-1 nu (solve, do not invert); "
                              "inside if d2 < chi2.ppf(alpha, len(nu))")


if "--reference" in sys.argv:
    ekf_update, gate = assoc.ekf_update, assoc.gate

SIM = dict(n_steps=235, steps_per_loop=188)
L_MAIN, _ = assoc.make_world(n_sites=30, seed=0)

# 1. EKF-SLAM with known association, 50 runs (seeds of validate.py's level 0.4)
nees = []
for r in range(50):
    sim = assoc.simulate(L_MAIN, sig_u=(0.02, 0.01, 0.4), seed=2000 + r, **SIM)
    e = assoc.run_ekf(sim, update=ekf_update)
    err = e["mu"][:3] - sim["x"][-1]
    err[2] = assoc.wrap(err[2])
    nees.append(filters.nees(err, e["P"][:3, :3]))

# 2. nearest neighbour with your gate at the loop closure, twin world d = 0.7 m
L_TW, _ = assoc.make_world(n_sites=30, seed=0, twin=0.7)
wrong = []
for r in range(50):
    sim = assoc.simulate(L_TW, sig_u=(0.02, 0.01, 0.4), seed=50000 + r, **SIM)
    first = {}
    for k, (ids, _) in enumerate(sim["obs"]):
        for i in ids:
            first.setdefault(int(i), k)
    olds = {i for i, k in first.items() if k < 20}
    kc = next(k for k in range(94, len(sim["obs"])) if olds & set(map(int, sim["obs"][k][0])))
    st = assoc.run_ekf(sim, update=ekf_update, stop=kc)
    ids_k, Z = sim["obs"][kc]
    truth = np.array([st["slot"].get(int(i), -1) for i in ids_k])
    h = assoc.nearest_neighbour(st["mu"], st["P"], Z, sim["R"], gate_fn=gate)
    wrong.append(bool(np.any((h >= 0) & (h != truth))))

ok = compare([
    ("ex_nees", f"{np.mean(nees):.6f}", 1e-6, 0),
    ("ex_nn_wrong", f"{np.mean(wrong):.3f}", 0, 1e-9),
], __file__)
sys.exit(0 if ok else 1)
