"""Chapter 22, the reader's lab. Fill in the two functions, then run:

    python chapters/22-continuous-time/exercise.py              # your functions
    python chapters/22-continuous-time/exercise.py --reference  # slamfoundry's, to check the harness (must print "all agree")

It fits a rotation spline (knots 0.1 s apart) to 20 s of the V2_01 Vicon record with slamfoundry, evaluates the angular
velocity with your code at the IMU times shifted by the book's clock offset, fits the gyro bias and the frame rotation,
and prints the residual beside the book's (results.json). Needs SLAM_EUROC (set -a; source .env.local).
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, pose, spline
from slamfoundry import eval as ev
from slamfoundry.lie import exp_so3


def cumulative_basis(u):
    """lambda_0..lambda_3 of the cubic cumulative B-spline at u in [0, 1] (@eq-lambda). u: (n,). Return (n, 4)."""
    raise NotImplementedError("eq-cumulative: write the ordinary cubic basis B_0..B_3 as polynomials in u, then "
                              "lambda_j = B_j + .. + B_3; lambda_0 is 1 for every u")


def angular_velocity(R, t0, dt, t):
    """Body angular velocity (rad/s) of the cubic rotation spline with control points R (N, 3, 3) at times t (n,).
    Segment i = floor((t - t0) / dt) uses R[i] .. R[i+3]; u = (t - t0) / dt - i (@eq-omega-rec)."""
    raise NotImplementedError("eq-omega-rec: d_j = Log(R[i+j-1]^T R[i+j]) (spline.log_so3_batch), A_j = Exp(lambda_j d_j); "
                              "start with w = 0 and for j = 1, 2, 3 set w = A_j^T w + lambda_dot_j d_j; divide by dt. "
                              "lambda_dot: differentiate your cumulative_basis polynomials in u")


if "--reference" in sys.argv:
    def cumulative_basis(u):                                       # noqa: F811
        return spline.lambdas(u)[0]

    def angular_velocity(R, t0, dt, t):                            # noqa: F811
        return spline.so3_eval(R, t0, dt, t)[1]

book = json.loads((Path(__file__).resolve().parent / "results.json").read_text())["values"]
delta, DT = float(book["offset_s"]), 0.1
tv, Tv, T_BS = datasets.euroc_vicon()
ti, gyro, _ = datasets.euroc_imu()
ti, tv = ti - tv[0], tv - tv[0]                          # one time origin, as validate.py
T_RB = Tv @ pose.inv_T(T_BS)
k = (tv >= 20.0) & (tv <= 40.0)
t0, Rc, _ = spline.fit_so3(tv[k], T_RB[k, :3, :3], DT)
m = (ti - delta >= 21.0) & (ti - delta <= 39.0)
w = angular_velocity(Rc, t0, DT, ti[m] - delta)
_, Q, b = ev.umeyama(w, gyro[m], with_scale=False)
r = gyro[m] - (w @ Q.T + b)
rows = [(f"ex_lam{j}", f"{x:.6f}", 0.0, 1e-6) for j, x in enumerate(cumulative_basis(np.array([0.3]))[0])]
rows += [(f"ex_w1000_{a}", f"{x:.5f}", 0.0, 2e-5) for a, x in zip("xyz", w[1000])]
rows += [(f"ex_rms_{a}", f"{1e3 * x:.2f}", 0.0, 0.02) for a, x in zip("xyz", np.sqrt((r ** 2).mean(0)))]
sys.exit(0 if compare(rows, __file__) else 1)
