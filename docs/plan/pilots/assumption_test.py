"""Pilot: can a test name the wrong assumption, on real data?

Data: EuRoC V1_01, gyroscope against the raw Vicon rotations. The two share no
sensor. Suspects: extrinsic rotation (3), clock offset (1), gyro scale (1). The
gyro bias (3) is always estimated. A suspect is tested by how much chi-square
falls when it alone is freed (chi-square with its number of parameters).

Written before the first run
  smoke  Holding each gyro sample for its 5 ms period delays the signal by half
         a period, so the estimated offset must move by -2.5 ms (+-0.3 ms).
  P1     Faults of twice the minimum detectable size: the right suspect is
         named in at least 90 % of the draws.
  P2     Untouched blocks: any suspect is named in at most 5 % of the draws.
  kill   P1 below 70 %: the test does not work on the easiest problem there is.
The minimum detectable size is for 80 % power at the test level used, with all
other suspects free. The first half of the flight sets the healthy values and
the noise, the second half is used for the draws.
"""
import os
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.stats import chi2, norm

ROOT = os.path.join(os.environ["SLAM_EUROC"], "V1_01_easy", "mav0")
R_BV = np.array([[0.33638, -0.01749, 0.94156], [-0.02078, -0.99972, -0.01114],
                 [0.94150, -0.01582, -0.33665]])
WIN, ALPHA = 0.2, 0.01 / 3
GROUPS = {"extrinsic": [3, 4, 5], "clock": [6], "scale": [7]}


def load(name):
    d = np.loadtxt(os.path.join(ROOT, name, "data.csv"), delimiter=",")
    s = np.loadtxt(os.path.join(ROOT, name, "data.csv"), delimiter=",",
                   usecols=0, dtype=np.int64)
    return s, d


si, imu = load("imu0")
sv, vic = load("vicon0")
t0 = si[0]
ti, tv = (si - t0) * 1e-9, (sv - t0) * 1e-9
gyro = imu[:, 1:4]
RV = Rot.from_quat(vic[:, [5, 6, 7, 4]])
SV = Slerp(tv, RV)


def integrate(bias=0.0, scale=0.0, hold=False):
    w = gyro if hold else np.vstack([(gyro[1:] + gyro[:-1]) / 2, gyro[-1:]])
    w = (w[:-1] - bias) * (1 + scale)
    q = Rot.from_rotvec(w * np.diff(ti)[:, None]).as_quat()
    out = np.empty((len(ti), 4))
    x, y, z, s = out[0] = 0.0, 0.0, 0.0, 1.0
    for k, (a, b, c, d) in enumerate(q.tolist()):
        x, y, z, s = (s*a + x*d + y*c - z*b, s*b - x*c + y*d + z*a,
                      s*c + x*b - y*a + z*d, s*d - x*a - y*b - z*c)
        out[k + 1] = x, y, z, s
    return Slerp(ti, Rot.from_quat(out))


# every other window, so that no two windows share a Vicon sample
a = np.arange(max(ti[0], tv[0]) + 0.1, min(ti[-1], tv[-1]) - 0.4, 2 * WIN)
gap = np.array([np.diff(tv[(tv > s - .05) & (tv < s + WIN + .05)],
                        prepend=s - .05, append=s + WIN + .05).max() for s in a])
print(f"windows {len(a)}, dropped for Vicon gaps {np.sum(gap > 0.025)}")
a = a[gap <= 0.025]


def residual(S, phi=np.zeros(3), tau=0.0, SV=SV):
    dg = S(a).inv() * S(a + WIN)
    X = Rot.from_matrix(R_BV) * Rot.from_rotvec(phi)
    dv = X * SV(a + tau).inv() * SV(a + WIN + tau) * X.inv()
    return (dg.inv() * dv).as_rotvec()


S0 = integrate()
r0 = residual(S0)
# Derivatives come from a noise-free Vicon predicted by the gyro. Shifting the
# measured Vicon instead makes the clock column mostly noise, which pulls the
# estimated offset to zero (first run: smoke test -0.11 ms instead of -2.50).
SM = Slerp(ti, S0(ti) * Rot.from_matrix(R_BV))
rm = residual(S0, SV=SM)
J = np.empty((len(a), 3, 8))
for k in range(3):
    e = np.eye(3)[k]
    J[:, :, k] = (residual(integrate(bias=1e-3 * e), SV=SM) - rm) / 1e-3
    J[:, :, 3 + k] = (residual(S0, phi=1e-3 * e, SV=SM) - rm) / 1e-3
J[:, :, 6] = (residual(S0, tau=1e-3, SV=SM) - residual(S0, tau=-1e-3, SV=SM)) / 2e-3
J[:, :, 7] = (residual(integrate(scale=1e-3), SV=SM) - rm) / 1e-3


def fit(r, cols, idx, W):
    A = J[idx][:, :, cols]
    H = np.einsum("nia,ij,njb->ab", A, W, A)
    g = np.einsum("nia,ij,nj->a", A, W, r[idx])
    x = -np.linalg.solve(H, g)
    e = r[idx] + A @ x
    return x, np.einsum("ni,ij,nj", e, W, e), H


half = len(a) // 2
first, second = np.arange(half), np.arange(half, len(a))
ALL = list(range(8))
W = np.eye(3)
for _ in range(5):
    x, _, _ = fit(r0, ALL, first, W)
    e = r0[first] + J[first] @ x
    W = np.linalg.inv(e.T @ e / (len(first) - 8 / 3))
sd = np.sqrt(np.diag(np.linalg.inv(W)))
_, _, H = fit(r0, ALL, first, W)
print("noise per window, deg:", np.degrees(sd).round(3))
print("lag-1 correlation:", [round(float(np.corrcoef(e[:-1, i], e[1:, i])[0, 1]), 2) for i in range(3)])
sx = np.sqrt(np.diag(np.linalg.inv(H)))
print("dataset's own values against the data (first half), estimate +- 1 sigma")
print("  extrinsic deg", np.degrees(x[3:6]).round(3), "+-", np.degrees(sx[3:6]).round(3))
print(f"  clock ms {1e3*x[6]:.2f} +- {1e3*sx[6]:.2f}   scale % {100*x[7]:.3f} +- {100*sx[7]:.3f}")

xh, _, _ = fit(residual(integrate(hold=True)), ALL, first, W)
shift = 1e3 * (xh[6] - x[6])
print(f"SMOKE {'PASS' if abs(shift + 2.5) < 0.3 else 'FAIL'}: held samples move the clock by {shift:.2f} ms, expected -2.50")

BLOCK = 90
healthy = r0 + J @ x


def name(r, idx):
    _, c0, _ = fit(r, [0, 1, 2], idx, W)
    p = {g: chi2.sf(c0 - fit(r, [0, 1, 2] + c, idx, W)[1], len(c)) for g, c in GROUPS.items()}
    # the usual practice as a baseline: free everything, see what moved
    v, _, H = fit(r, ALL, idx, W)
    C = np.linalg.inv(H)
    q = {g: chi2.sf(v[c] @ np.linalg.solve(C[np.ix_(c, c)], v[c]), len(c)) for g, c in GROUPS.items()}
    said = [min(t, key=t.get) if min(t.values()) < ALPHA else None for t in (p, q)]
    return said[0], chi2.sf(c0, 3 * len(idx) - 3) < 0.01, said[1]


def inject(g, v):
    """Put the fault in the data, not in the test's own linear model."""
    if g == "extrinsic":
        return healthy + residual(S0, phi=v) - r0
    if g == "clock":
        return healthy + residual(Slerp(ti - v[0], S0(ti))) - r0
    return healthy + J[:, :, 7] * v[0]


rng = np.random.default_rng(0)
draw = lambda: second[(s := rng.integers(0, len(second) - BLOCK)):s + BLOCK]
z = norm.isf(ALPHA / 2) + norm.isf(0.2)
D = 200
fa = [name(healthy, draw()) for _ in range(D)]
print(f"untouched blocks: named {np.mean([f[0] is not None for f in fa]):.1%}, all free {np.mean([f[2] is not None for f in fa]):.1%}, plain residual alarm {np.mean([f[1] for f in fa]):.1%}")
for g, c in GROUPS.items():
    for m in (0.5, 1, 2, 4):
        ok = wrong = alarm = joint = 0
        size = []
        for _ in range(D):
            idx = draw()
            u = rng.normal(size=len(c)); u /= np.linalg.norm(u)
            C = np.linalg.inv(fit(r0, ALL, idx, W)[2])[np.ix_(c, c)]
            mde = z / np.sqrt(u @ np.linalg.inv(C) @ u)
            size.append(mde)
            n, al, jn = name(inject(g, m * mde * u), idx)
            ok += n == g; wrong += n not in (g, None); alarm += al; joint += jn == g
        unit = {"extrinsic": (57.2958, "deg"), "clock": (1e3, "ms"), "scale": (100, "%")}[g]
        print(f"{g:10s} {m:3} x MDE ({m*np.median(size)*unit[0]:.3f} {unit[1]:3s}) right {ok/D:5.1%} wrong {wrong/D:5.1%} silent {1-(ok+wrong)/D:5.1%} | all free, right {joint/D:5.1%} | residual alarm {alarm/D:5.1%}")
