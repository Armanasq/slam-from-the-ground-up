"""Chapter 34, the reader's lab. Write the two signature tests below, then run

    python chapters/34-failure-atlas/exercise.py               # your functions
    python chapters/34-failure-atlas/exercise.py --reference   # the book's; must print "all agree"

The runs are fixed and stored in data/exercise.json by validate.py: six 30 s segments of EuRoC V2_01 through
chapter 20's window, the first three with the camera stamped 10 ms early and the last three clean, and
the loop factors of four runs, two of which carry one false loop of 0.3 m. For each run your tests give a verdict;
the script prints your offsets and verdicts beside the book's. Under a second.
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import faults

hp = faults.hp          # given: x minus its centred 9-sample moving average


def offset_estimate(rot_a, rot_B, w_cam, skip=20):
    """Time offset (s) that best explains each keyframe's rotational residual by its high-passed camera rate.
    rot_a (K, 3): sum of J^T r over the keyframe's observations; rot_B (K, 3, 3): sum of J^T J, with J the flow of a
    small camera rotation (eq-atlas-rotflow); w_cam (K, 3): the gyro rate in the camera frame. Leave out the first
    `skip` keyframes (the initialisation)."""
    raise NotImplementedError(
        "eq-atlas-offset: w = hp(w_cam)[skip:]; d = sum_k w_k . a_k / sum_k w_k^T B_k w_k, with a, B cut at skip "
        "as well. np.einsum('kj,kj->', w, a) and np.einsum('kj,kjl,kl->', w, B, w) do the two sums")


def loop_test(chi2_values, dof=6, p=0.99):
    """Boolean per loop factor: is its chi^2 against the odometry above the bound with dof degrees of freedom?"""
    raise NotImplementedError(
        "eq-atlas-loopgate: compare each value with scipy.stats.chi2.ppf(p, dof); 16.81 for 6 dof at 99 %")


if "--reference" in sys.argv:
    offset_estimate, loop_test = faults.offset_estimate, faults.loop_test

ex = json.loads((Path(__file__).resolve().parent / "data" / "exercise.json").read_text())
rows = []
for i, r in enumerate(ex["offset"]):
    d = offset_estimate(np.array(r["rot_a"]), np.array(r["rot_B"]), np.array(r["w_cam"])) * 1e3
    verdict = "offset" if abs(d - ex["ref_ms"]) > ex["th_ms"] else "none"
    rows += [(f"ex_to{i}_ms", round(d, 3), 0.0, 0.002), (f"ex_to{i}_verdict", verdict, 0, 0)]
for i, xs in enumerate(ex["loops"]):
    rows.append((f"ex_loop{i}_verdict", "false loop" if np.any(loop_test(xs)) else "none", 0, 0))
print(f"clean reference offset {ex['ref_ms']:.2f} ms, threshold on |d - reference| {ex['th_ms']:.2f} ms, "
      f"chi^2 bound {chi2.ppf(0.99, 6):.2f}")
compare(rows, __file__)
