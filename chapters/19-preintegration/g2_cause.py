# Run: set -a; source .env.local; set +a; python chapters/19-preintegration/g2_cause.py   (about 1 min)
"""Cause of the ch19 G2/G3 smoke FAIL after the centred hold: is the gap the end-cell noise model (discrete sample
variance s^2/dt held over dt/2, versus GTSAM's continuous s^2/h per half step)? Recompute the course covariance with
the continuous model (s^2/H per cell) and compare both with GTSAM on the smoke's worst intervals; also the N1 Monte
Carlo mean NEES at T = 0.1 s under both models."""
import sys, inspect, textwrap
import numpy as np

from slamfoundry import preint, imu, datasets, lie
src = inspect.getsource(preint.preintegrate).replace("noise[0] ** 2 / dt", "noise[0] ** 2 / H").replace("noise[1] ** 2 / dt", "noise[1] ** 2 / H").replace("def preintegrate", "def preint_cont")
ns = dict(vars(preint)); exec(src, ns); preint_cont = ns["preint_cont"]
import gtsam
from scipy.linalg import eigh
DT, G = 0.005, imu.GRAVITY
SG, SA = 1.6968e-4, 2.0e-3
I3 = np.eye(3)
p = gtsam.PreintegrationParams.MakeSharedU(G); p.setGyroscopeCovariance(SG**2*I3); p.setAccelerometerCovariance(SA**2*I3); p.setIntegrationCovariance(np.zeros((3,3)))
def steps(w, a, bg, ba):
    out = []
    for k in range(len(w) - 1):
        a1 = imu.so3_exp((w[k + 1] - bg) * DT / 2) @ (a[k + 1] - ba) + ba
        out += [(a[k], w[k], DT / 2), (a1, w[k + 1], DT / 2)]
    return out
def to_course(S_g, theta):
    S = preint.GTSAM_PERM9.T @ S_g @ preint.GTSAM_PERM9; L = np.eye(9); L[:3, :3] = lie.jr_so3(theta); return L @ S @ L.T
md = lambda A, B: np.abs(eigh(B, A, eigvals_only=True) - 1).max()
ti, gyro, acc = datasets.euroc_imu("V2_01_easy"); tg, Tg, raw = datasets.euroc_groundtruth("V2_01_easy")
mv = np.nonzero(np.linalg.norm(raw[:, 8:11], axis=1) > 0.1)[0]
rng = np.random.default_rng(19)
for T in (0.1, 0.5):
    n = int(round(T / DT)); gaps = []
    for t0 in np.arange(tg[mv[0]] + 1, tg[mv[0]] + 11, 1.0):
        k0 = int(np.searchsorted(ti, t0)); j0 = int(np.argmin(np.abs(tg - ti[k0])))
        w, a, bg, ba = gyro[k0:k0 + n + 1], acc[k0:k0 + n + 1], raw[j0, 11:14], raw[j0, 14:17]
        pg = gtsam.PreintegratedImuMeasurements(p, gtsam.imuBias.ConstantBias(ba, bg))
        for x, y, h in steps(w, a, bg, ba): pg.integrateMeasurement(x, y, h)
        Sg = to_course(pg.preintMeasCov(), gtsam.Rot3.Logmap(pg.deltaRij()))
        wmax = np.linalg.norm(w - bg, axis=1).max()
        gaps.append((md(preint.preintegrate(w, a, DT, bg, ba, noise=(SG, SA)).cov, Sg),
                     md(preint_cont(w, a, DT, bg, ba, noise=(SG, SA)).cov, Sg), 10 * wmax * DT))
    g = np.array(gaps)
    print(f"T {T}: discrete-sample model gap max {g[:,0].max():.2e}, continuous model gap max {g[:,1].max():.2e}, bound min {g[:,2].min():.2e}, worst gap/bound discrete {(g[:,0]/g[:,2]).max():.2f} continuous {(g[:,1]/g[:,2]).max():.2f}")
    # N1 at the start 10 s after take-off, N = 2000
    k0 = int(np.searchsorted(ti, tg[mv[0]] + 10.0)); j0 = int(np.argmin(np.abs(tg - ti[k0])))
    wt, at = gyro[k0:k0 + n + 1] - raw[j0, 11:14], acc[k0:k0 + n + 1] - raw[j0, 14:17]
    z = np.zeros(3)
    wn = wt + rng.normal(0, SG / np.sqrt(DT), (2000,) + wt.shape); an = at + rng.normal(0, SA / np.sqrt(DT), (2000,) + at.shape)
    p0, pc, pn = preint.preintegrate(wt, at, DT, z, z, noise=(SG, SA)), preint_cont(wt, at, DT, z, z, noise=(SG, SA)), preint.preintegrate(wn, an, DT, z, z)
    e = np.concatenate([np.array([lie.log_so3(x) for x in p0.dR.T @ pn.dR]), pn.dv - p0.dv, pn.dp - p0.dp], -1)
    print(f"   N1 mean NEES discrete {np.einsum('ni,ij,nj->n', e, np.linalg.inv(p0.cov), e).mean():.2f}, continuous {np.einsum('ni,ij,nj->n', e, np.linalg.inv(pc.cov), e).mean():.2f} (9 +- 0.28)")
