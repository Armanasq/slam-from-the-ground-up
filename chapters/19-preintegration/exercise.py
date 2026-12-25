"""Chapter 19, the reader's lab. Fill in the two functions, then run:

    python chapters/19-preintegration/exercise.py              # your functions
    python chapters/19-preintegration/exercise.py --reference  # slamfoundry's, to check the harness (must print "all agree")

It preintegrates the chapter's first 0.5 s keyframe interval of V2_01 at the ground-truth biases with your step,
then moves the gyro bias estimate from the ground truth to zero with your first-order correction, and compares the
correction with integrating anew at zero bias. Your numbers are printed beside the book's (results.json).
Needs SLAM_EUROC (set -a; source .env.local).
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, imu, lie, preint

DT, T = 0.005, 0.5


def preint_step(dR, dv, dp, w, a, dt):
    """One step of @eq-preint. dR (3x3), dv, dp (3,) are the preintegrated values up to sample k; w and a are the
    bias-corrected gyro (rad/s) and accelerometer (m/s^2) samples k. Return the values up to sample k + 1."""
    raise NotImplementedError("eq-preint: dp gets dv dt + dR a dt^2 / 2 and dv gets dR a dt, both with the dR and dv "
                              "from before this sample; then dR becomes dR @ lie.exp_so3(w * dt)")


def bias_correct(dR, dv, dp, J, dbg, dba):
    """First-order bias correction, @eq-bias-update. J is a dict of the five 3x3 Jacobians named dR_dbg, dv_dbg,
    dv_dba, dp_dbg, dp_dba; dbg and dba are the bias changes. Return the corrected (dR, dv, dp)."""
    raise NotImplementedError("eq-bias-update: dR times Exp(dR_dbg dbg); dv and dp change by their two Jacobians "
                              "times the two bias changes")


if "--reference" in sys.argv:
    def preint_step(dR, dv, dp, w, a, dt):                                     # noqa: F811
        return imu.strapdown_step(dR, dv, dp, w, a, dt, 0.0)               # eq-strapdown with g = 0 is eq-preint

    def bias_correct(dR, dv, dp, J, dbg, dba):                                 # noqa: F811
        z = np.zeros(3)
        return preint.correct(preint.Preint(dR, dv, dp, 0.0, z, z, J["dR_dbg"], J["dv_dbg"], J["dv_dba"],
                                            J["dp_dbg"], J["dp_dba"], None), dbg, dba)


def run(w, a, bg, ba):
    """The samples at both keyframe stamps included, each held over the interval centred on its stamp: per interval,
    sample k for dt/2, then a turn by sample k+1 over dt/2 and its specific force from there (slamfoundry.preint)."""
    dR, dv, dp = np.eye(3), np.zeros(3), np.zeros(3)
    for k in range(len(w) - 1):
        dR, dv, dp = preint_step(dR, dv, dp, w[k] - bg, a[k] - ba, DT / 2)
        dR, dv, dp = preint_step(dR @ lie.exp_so3((w[k + 1] - bg) * DT / 2), dv, dp, np.zeros(3), a[k + 1] - ba, DT / 2)
    return dR, dv, dp


# ---- the chapter's first 0.5 s interval: 1 s after take-off, ground truth within 0.1 ms of both ends ----
ti, gyro, acc = datasets.euroc_imu("V2_01_easy")
tg, Tg, raw = datasets.euroc_groundtruth("V2_01_easy")
moving = np.nonzero(np.linalg.norm(raw[:, 8:11], axis=1) > 0.1)[0]
n, t0 = int(round(T / DT)), tg[moving[0]] + 1.0
while True:
    k0 = int(np.searchsorted(ti, t0))
    j0, j1 = (int(np.argmin(np.abs(tg - ti[k]))) for k in (k0, k0 + n))
    if abs(tg[j0] - ti[k0]) < 1e-4 and abs(tg[j1] - ti[k0 + n]) < 1e-4:
        break
    t0 += 1.0
w, a, bg, ba = gyro[k0:k0 + n + 1], acc[k0:k0 + n + 1], raw[j0, 11:14], raw[j0, 14:17]

dR, dv, dp = run(w, a, bg, ba)
rows = []
for name, x in [("phi", lie.log_so3(dR)), ("dv", dv), ("dp", dp)]:
    rows += [(f"ex_{name}_{ax}", f"{v:.6f}", 0.0, 2e-6) for ax, v in zip("xyz", x)]

J = preint.preintegrate(w, a, DT, bg, ba)._asdict()                    # the book's Jacobians
cR, cv, cp = bias_correct(dR, dv, dp, J, -bg, np.zeros(3))             # the gyro bias estimate moves to zero
_, zv, zp = run(w, a, np.zeros(3), ba)                                 # integrate anew at zero gyro bias
rows.append(("ex_corr_err_v_mms", f"{1e3 * np.linalg.norm(cv - zv):.3f}", 0.0, 0.002))
rows.append(("ex_corr_err_p_mm", f"{1e3 * np.linalg.norm(cp - zp):.3f}", 0.0, 0.002))
sys.exit(0 if compare(rows, __file__) else 1)
