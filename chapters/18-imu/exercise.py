"""Chapter 18, the reader's lab. Fill in the two functions, then run:

    python chapters/18-imu/exercise.py              # your functions
    python chapters/18-imu/exercise.py --reference  # slamfoundry's, to check the harness (must print "all agree")

It computes the Allan deviation of the V2_01 x gyroscope on the ground and in flight, integrates the first 1 s
window of the chapter from the ground-truth state, and flips the sign of gravity, then prints your numbers beside
the book's (results.json). Needs SLAM_EUROC (set -a; source .env.local).
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, imu

FS, DT, G = 200.0, 0.005, 9.81


def allan_deviation(x, fs, m):
    """Overlapping Allan deviation of the 1-D rate signal x for a cluster size of m samples (@eq-avar).
    Return the Allan deviation, a float."""
    raise NotImplementedError("eq-avar: average every run of m consecutive samples (np.cumsum helps), take the "
                              "differences of averages m samples apart, return sqrt(mean(d**2) / 2)")


def strapdown_step(R, v, p, w, a, dt, g):
    """One step of @eq-strapdown. R is R_WB (3x3), v and p are world-frame, w (rad/s) and a (m/s^2) are body-frame
    measurements with the biases already removed, g is the size of gravity (the world z axis points up).
    Return (R_new, v_new, p_new)."""
    raise NotImplementedError("eq-strapdown: acceleration in the world = R a + (0, 0, -g); update p with v dt + "
                              "acc dt^2 / 2, v with acc dt, and R with R @ imu.so3_exp(w * dt)")


if "--reference" in sys.argv:
    def allan_deviation(x, fs, m):                             # noqa: F811
        return float(imu.allan_deviation(x, fs, m=[m])[1][0])

    def strapdown_step(R, v, p, w, a, dt, g):                  # noqa: F811
        return imu.strapdown_step(R, v, p, w, a, dt, g)

# ---- the same windows as validate.py ----
ti, gyro, acc = datasets.euroc_imu("V2_01_easy")
tg, Tg, raw = datasets.euroc_groundtruth("V2_01_easy")
moving = np.nonzero(np.linalg.norm(raw[:, 8:11], axis=1) > 0.1)[0]
ground = (ti >= tg[0]) & (ti <= tg[moving[0]] - 0.5)          # standing before take-off
flight = (ti >= tg[moving[0]]) & (ti <= tg[moving[-1]])
rows = []
for m in (1, 5, 20):
    rows.append((f"ex_ad_m{m}", f"{allan_deviation(gyro[ground, 0], FS, m):.4e}", 0.01, 0.0))
rows.append(("ex_ad_m200", f"{allan_deviation(gyro[flight, 0], FS, 200):.4e}", 0.01, 0.0))

k0 = int(np.searchsorted(ti, tg[moving[0]] + 1.0))             # first strapdown window of the chapter
j = int(np.argmin(np.abs(tg - ti[k0])))
R, v, p = Tg[j, :3, :3], raw[j, 8:11], raw[j, 1:4]
bg, ba = raw[j, 11:14], raw[j, 14:17]
Rf, vf, pf = R, v, p
for k in range(k0, k0 + int(FS)):              # sample k for dt/2, then sample k+1 for dt/2 from its stamp (centred hold)
    w0, w1, a0, a1 = gyro[k] - bg, gyro[k + 1] - bg, acc[k] - ba, acc[k + 1] - ba
    turn = imu.so3_exp(w1 * DT / 2)
    R, v, p = strapdown_step(R, v, p, w0, a0, DT / 2, G)
    R, v, p = strapdown_step(R @ turn, v, p, 0 * w1, a1, DT / 2, G)
    Rf, vf, pf = strapdown_step(Rf, vf, pf, w0, a0, DT / 2, -G)                 # gravity sign flipped
    Rf, vf, pf = strapdown_step(Rf @ turn, vf, pf, 0 * w1, a1, DT / 2, -G)
for name, x in zip("xyz", p):
    rows.append((f"ex_p1s_{name}", f"{x:.4f}", 0.0, 1e-3))
rows.append(("s2_flip_1s_m", f"{np.linalg.norm(pf - p):.2f}", 0.0, 0.006))
sys.exit(0 if compare(rows, __file__) else 1)
