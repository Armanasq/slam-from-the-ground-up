"""Chapter 23, the reader's lab. Fill in the two functions, then run:

    python chapters/23-wheels-legs-gnss/exercise.py              # your functions
    python chapters/23-wheels-legs-gnss/exercise.py --reference  # slamfoundry's, to check the harness ("all agree")

It simulates the chapter's first three runs of scenario H on KITTI 00 (odometry with translation and heading noise,
GNSS fixes of 1 m every 10 frames, no fixes for frames 800 to 1299), solves your graph with GTSAM, and prints the
RMS position error in the steady state and at the middle of the outage beside the book's (results.json).
Needs SLAM_KITTI (set -a; source .env.local).
"""
import sys
from pathlib import Path
import numpy as np
import gtsam

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, fusion

SIG_T, SIG_R, SIG_G, EVERY, GAP = 0.02, 0.001, 1.0, 10, (800, 1300)


def gnss_factor(key, z, sigma):
    """@eq-gnss-factor: a factor on the translation of pose `key` only, measurement z (3,), isotropic sigma in metres.
    Return a GTSAM factor."""
    raise NotImplementedError("eq-gnss-factor: gtsam.GPSFactor(key, gtsam.Point3(*z), "
                              "gtsam.noiseModel.Isotropic.Sigma(3, sigma))")


def build_graph(odo, fixes, sigmas, sigma_g):
    """The pose graph of the lab: a BetweenFactorPose3(k, k + 1, odo[k], noise) for every odometry step, with
    noise = gtsam.noiseModel.Diagonal.Sigmas(sigmas), and one gnss_factor per entry of the dict fixes (frame -> z).
    No prior: the fixes anchor the graph. Initial values: start at the first fix with the identity rotation and
    chain the odometry. Return (graph, values)."""
    raise NotImplementedError("NonlinearFactorGraph(), Values(); start = gtsam.Pose3(gtsam.Rot3(), "
                              "gtsam.Point3(*fixes[min(fixes)])); insert start, then cur = cur.compose(odo[k])")


if "--reference" in sys.argv:
    gnss_factor = fusion.gnss_factor                                     # noqa: F811

    def build_graph(odo, fixes, sigmas, sigma_g):                        # noqa: F811
        return fusion.build_graph(odo, fixes, sigmas, sigma_g)

T = datasets.kitti_poses("00")
n, p = len(T), T[:, :3, 3]
steady = np.zeros(n, bool)
steady[500:n - 500] = True
steady[GAP[0] - 500:GAP[1] + 500] = False
mid = 790 + (1300 - 790) // 2
e_steady, e_mid = [], []
for r in range(3):
    rng = np.random.default_rng(1000 + r)                               # the book's seeds for scenario H
    odo = fusion.noisy_odometry(T, SIG_T, SIG_R, rng)
    fixes = fusion.gnss_fixes(T, EVERY, SIG_G, rng, gap=GAP)
    g, v = build_graph(odo, fixes, fusion.odo_sigmas(SIG_T, SIG_R), SIG_G)
    est = fusion.solve(g, v)[:, :3, 3]
    e = np.linalg.norm(est - p, axis=1)
    e_steady.append(e[steady])
    e_mid.append(e[mid])
rows = [("ex_steady_m", f"{np.sqrt(np.mean(np.concatenate(e_steady) ** 2)):.4f}", 0.0, 0.002),
        ("ex_gapmid_m", f"{np.sqrt(np.mean(np.square(e_mid))):.4f}", 0.0, 0.005)]
sys.exit(0 if compare(rows, __file__) else 1)
