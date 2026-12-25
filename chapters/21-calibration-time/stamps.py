"""Chapter 21, image stamps that fall between IMU samples: what is lost if only the samples between two stamps are integrated.
The stereo-inertial window on V2_01 with the image stamps moved by d, twice: with vio.imu_between, and with the version that slamfoundry had until
2026-12-23 (samples_only below). EuRoC's images fall on IMU samples, 5 ms apart, so d = 0, 5 and 10 ms are on the grid and the rest are not.
Diagnostic, no pass mark. Known answers: the two versions agree on the grid, and there both give validate.py's ATE at the true times (td5_true_mm, td10_true_mm).
    python chapters/21-calibration-time/stamps.py [--smoke]          writes stamps.json and results.json's values"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from slamfoundry import calib, datasets, faults, preint, repro, vio
SEQ, HERE = "V2_01_easy", Path(__file__).parent
SMOKE = "--smoke" in sys.argv
D = [0, 1e-6, 0.005] if SMOKE else [0, 1e-6, 0.001, 0.0025, 0.004, 0.005, 0.006, 0.0075, 0.009, 0.010]


def samples_only(t_imu, gyro, acc, t0, t1, bg, ba, noise, dt=None):
    i0, i1 = np.searchsorted(t_imu, [t0 - 1e-6, t1 + 1e-6])                      # nothing between a stamp and its nearest sample
    return preint.preintegrate(gyro[i0:i1], acc[i0:i1], float(np.median(np.diff(t_imu[:50]))), bg, ba, noise=(noise.g, noise.a))


def job(a):
    d, old = a
    if old:
        vio.imu_between = samples_only
    fe, imu = faults.frontend(SEQ), datasets.euroc_imu(SEQ)
    tr = calib.shift_tracks(fe["tracks"][:200] if SMOKE else fe["tracks"], d)
    ts, xs = calib.run_vio(tr, fe["K"], fe["b"], fe["T_BC"], imu, faults.SIG_EU)
    tg, Tg, _ = datasets.euroc_groundtruth(SEQ)
    T = np.tile(np.eye(4), (len(ts), 1, 1)); T[:, :3, :3] = [x.R for x in xs]; T[:, :3, 3] = [x.p for x in xs]
    return 1e3 * float(repro.score(tg, Tg, np.asarray(ts) + d, T, "se3", 0.01)["ate"])


if __name__ == "__main__":
    with Pool(8, maxtasksperchild=1) as p:
        a = p.map(job, [(d, o) for o in (False, True) for d in D], chunksize=1)
    out = {"d_ms": [1e3 * d for d in D], "ate_mm": a[:len(D)], "ate_samples_only_mm": a[len(D):]}
    for r in zip(*out.values()):
        print("%.3f ms   %.1f mm   samples only %.1f mm" % r)
    on = [k for k, d in enumerate(D) if d in (0, 0.005, 0.010)]
    ok = all(out["ate_mm"][k] == out["ate_samples_only_mm"][k] for k in on)
    print("equal on the grid:", ok)
    if not SMOKE:
        v = json.loads((HERE / "results.json").read_text())["values"]
        at = dict(zip(D, zip(out["ate_mm"], out["ate_samples_only_mm"])))
        known = [(f"{at[0.005][0]:.1f}", v["td5_true_mm"]), (f"{at[0.010][0]:.1f}", v["td10_true_mm"])]
        print("against validate.py:", known); ok &= all(x == y for x, y in known)
        if ok:
            off = [k for k in range(len(D)) if k not in on]
            sys.path.insert(0, str(HERE.parent))
            from _common import diagnostic
            diagnostic(__file__, {"st_zero": f"{at[0][0]:.1f}", "st_us": f"{at[1e-6][0]:.1f}", "st_us_old": f"{at[1e-6][1]:.0f}",
                                  "st_5": f"{at[0.005][0]:.1f}", "st_6": f"{at[0.006][0]:.1f}", "st_6_old": f"{at[0.006][1]:.0f}",
                                  "st_25": f"{at[0.0025][0]:.1f}", "st_25_old": f"{at[0.0025][1]:.0f}", "st_10": f"{at[0.010][0]:.1f}",
                                  "st_old_min": f"{min(a[len(D):][k] for k in off):.0f}", "st_old_max": f"{max(a[len(D):][k] for k in off):.0f}"})
    sys.exit(not ok)
