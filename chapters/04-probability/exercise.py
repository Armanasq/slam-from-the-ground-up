"""Chapter 04, the reader's lab. Fill in the three functions below, then run

    python chapters/04-probability/exercise.py              # your functions
    python chapters/04-probability/exercise.py --reference  # slamfoundry's, which must print "all agree"

It runs the chapter's linear chain and the error-state EKF on EuRoC V2_01 (tuning B) with your functions and prints
your numbers beside the book's (chapters/04-probability/results.json)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, pose
from slamfoundry import eval as ev
from slamfoundry import filters as fl


def kf_predict(x, P, F, Q):
    raise NotImplementedError("eq-kf-predict: push the mean through F and the covariance through F ... F^T, add Q")


def kf_update(x, P, z, H, R):
    raise NotImplementedError("eq-kf-gain and eq-joseph: K = P H^T S^-1 with S = H P H^T + R; "
                              "update x with the innovation z - H x; use the Joseph form for P")


def att_update(R, bg, ba, P, f_meas, sigma_f, g=9.81):
    raise NotImplementedError(
        "eq-gravity-meas and eq-esekf-H: predicted f = R^T (0, 0, g) + ba; H = [[R^T g]x, 0, I] (3 x 9); "
        "Kalman update of the 9-vector error dx = (dtheta, dbg, dba) with Joseph form; inject: R <- R Exp(dtheta), "
        "bg += dbg, ba += dba. Return R, bg, ba, P and the NIS r^T S^-1 r as a float")


if "--reference" in sys.argv:
    kf_predict = fl.kf_predict
    kf_update = fl.kf_update
    att_update = fl.att_update

# ---- the linear chain of the lab (L1) ----
ch = fl.linear_chain(100, seed=0)
x, P = ch["x0"], ch["P0"]
for k, z in enumerate(ch["zs"]):
    if k > 0:
        x, P = kf_predict(x, P, ch["F"], ch["Q"])
    x, P = kf_update(x, P, z, ch["H"], ch["R"])
A, b = fl.batch_chain(ch)
xb = np.linalg.lstsq(A, b, rcond=None)[0]
print(f"your filter against batch least squares: {np.abs(x - xb[-2:]).max():.1e} (round-off is below 1e-12)")

# ---- the attitude filter on EuRoC V2_01, tuning B ----
tg, Tg, _ = datasets.euroc_groundtruth()
ti, gyro, acc = datasets.euroc_imu()
fs = 1.0 / np.median(np.diff(ti))
span = (ti >= tg[0]) & (ti <= tg[-1])
t, wm, am = ti[span], gyro[span], acc[span]
bg0 = wm[t < t[0] + 2.0].mean(0)
ig, ie = ev.associate(tg, t, max_dt=0.0025)
R0 = Tg[np.argmin(np.abs(tg - t[0])), :3, :3]
sg, sf, _ = fl.flight_noise(wm, am, fs)
P0 = np.diag([np.radians(2.0) ** 2] * 3 + [0.005**2] * 3 + [0.2**2] * 3)
Rs, Ps, nis = fl.run_attitude(t, wm, am, R0, bg0, P0, (sg, 1.9393e-5, 3.0e-3), sf, update=att_update)
e = fl.attitude_error(Rs[ie], Tg[ig, :3, :3])
ne = fl.nees(e, Ps[ie])
ez = np.array([0.0, 0.0, 1.0])
u, v = np.einsum("nji,j->ni", Rs[ie], ez), np.einsum("nji,j->ni", Tg[ig, :3, :3], ez)
tilt = np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1)))
band = (ne > 0.216) & (ne < 9.348)

ok = compare([
    ("ex_kf_last_pos_m", f"{x[0]:.6f}", 0, 2e-6),
    ("ex_kf_last_sig_m", f"{np.sqrt(P[0, 0]):.6f}", 0, 2e-6),
    ("eB_tilt_rms_deg", f"{np.sqrt(np.mean(tilt ** 2)):.2f}", 0, 0.011),
    ("eB_nees_mean", f"{ne.mean():.2f}", 0, 0.011),
    ("eB_in_band_pct", f"{100 * band.mean():.0f}", 0, 1.1),
    ("eB_nis_mean", f"{nis.mean():.2f}", 0, 0.011),
], __file__)
sys.exit(0 if ok else 1)
