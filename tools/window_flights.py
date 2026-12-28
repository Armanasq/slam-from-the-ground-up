"""What do first estimates (vio.Window(fej=True), vio.run_msckf(fej=True)) change on real flights?
Usage: python tools/window_flights.py sim | smoke | track | fly | stereo | v202

Written before the first run (2026-12-28). EuRoC V1_01, V2_01, MH_01, MH_03, chapter 20's front end, start and prior. Old and new run on the
same tracks, so the comparison is paired. One tracking run per flight says little (docs/msckf-diagnosis.md, step 13: noise of one grey
level moves the ATE on MH_01 by 13.5 %, standard deviation), so each flight is tracked 6 times: seed 0 as the images are, seeds 1 to 5 with such noise.
What can be seen, before the run: unpaired, with 6 and 6 runs at 13.5 %, a change of the ATE by 27 % (80 % power, 5 %). Paired it is
1.43 standard deviations of the difference over the 6 runs, which only the run can tell; it is printed beside every difference. A
difference inside its 95 % t-interval counts as not seen.
  sim    what to expect: 8 simulated flights of 60 s from the same prior: position, yaw drift, claimed yaw deviation, old and new. If the
         expected change is below what can be seen, a zero on the flights is the likely answer and no argument against the fix
         Result: window ATE 28.85 -> 28.90 mm (difference +0.05 +- 0.26), MSCKF 31.19 -> 31.19; yaw drift 3.6 -> 3.5 mrad (+- 1.5); velocity
         NEES the same to 0.01; claimed yaw deviation 12.16 -> 12.26 mrad (window) and 11.94 -> 12.16 (MSCKF). The start's own 10 mrad of yaw covers
         what the old ones gain. So a change of the ATE or the yaw that can be seen is not expected
  smoke  known answers on V2_01, seed 0: the window and the filter, both with first estimates, give the ATE that chapter 20 publishes
         (results.json, to 0.1 mm)
  stereo the window without an IMU, ATE only, V2_02 too. Written before its run: seed 0 has to give the 158.0 and 206.1 mm that chapter 20 publishes for the old one. The question
         is V2_02, where seed 0 alone gets worse, 206 -> 233 mm. That is the tracker's noise if the interval over the 6 runs holds zero, and a loss if it lies above
Measures: ATE of the positions (SE(3), as the chapter) of the states that left the window; yaw error (yaw of R_true R^T): its drift from the
first to the last 5 s, and its RMS about its mean; velocity NEES (3 dof) and claimed yaw deviation of the newest state, samples 5 s apart from 2 s
after the start. The NEES of both is far above 3 with the densities of the data sheet; that is known and not the question here.

Result (means of 6 tracking runs, old -> new; the intervals are over the tracker's noise, not over flights, of which there are four):
  window  ATE mm         V1_01 51.1 -> 48.4, V2_01 43.9 -> 43.1, MH_01 115.0 -> 113.9, all seen; MH_03 169.2 -> 172.0, not seen
          yaw RMS mrad   10.0 -> 6.7, 11.2 -> 7.7, 41.4 -> 27.5, 20.4 -> 14.6. Lower on all four. The simulation had not predicted this. The drift from the first to the
                         last 5 s is lower on MH_01 (116 -> 65) and MH_03 (56 -> 45), higher on V2_01 (13 -> 26) and not seen to change on V1_01
          velocity NEES  69.8 -> 67.9, 76.1 -> 74.5, 62.1 -> 63.1, 112.1 -> 108.7: far too high with either
          claimed yaw deviation at the end, mrad: 8.8 to 10.7 -> 11.5 to 12.4. The start is known to 10 and nothing measures yaw, so the old ones below 10 are wrong
  MSCKF   ATE mm         45.1 -> 44.8, 133.4 -> 129.8, 115.3 -> 111.4, 164.9 -> 166.0; only MH_01 is seen
          yaw RMS mrad   7.7 -> 6.8, 7.8 -> 6.7, 24.9 -> 26.9, 14.6 -> 13.8; only MH_01 is seen, and it is worse
          claimed yaw deviation 7.2 to 8.2 -> 11.5 to 12.3
  stereo  ATE mm         V1_01 828 -> 612 and MH_03 295 -> 126, seen; V2_01 99.7 -> 88.8, MH_01 97.4 -> 97.8, V2_02 365 -> 259, not seen: seed 0 of V2_02 was noise
          The first run of this had MH_03 at 1034: seed 4 broke, 5544 mm. After the 22nd marginalisation the prior had an eigenvalue of -0.9: the keyframe that left was tied to the others by
          a single landmark, three of its six directions were rounding, and marginalize divided by them. Refuted before that: that optimize refuses steps, and that the
          window turns away from its first estimates as a whole. vio._ginv leaves such directions out; seed 4 has 98 mm since. With an IMU the smallest eigenvalue was -4e-8
  v202    the window with an IMU on V2_02, for chapter 31: ATE mm 50.6 42.9 48.1 49.1 45.7 50.8 -> 43.9 37.2 46.9 44.1 43.1 49.1, difference -3.8 +- 2.4, seen"""
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import t as student

from slamfoundry import calib, consistency as cs, datasets, eval as ev, features, repro, vio, vo

FLIGHTS, SEEDS = ["V1_01_easy", "V2_01_easy", "MH_01_easy", "MH_03_medium"], range(6)
CACHE = Path(os.environ["SLAM_EXTRA"]) / "window_flights"
SIG = np.array(vio.START_SIG)
ARMS = [("window", False), ("window", True), ("msckf", False), ("msckf", True)]
ROOT = Path(__file__).resolve().parents[1]


def track(job):
    seq, seed = job
    f = CACHE / f"{seq}_{seed}.pkl"
    if f.exists():
        return
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    maps, K, b, T = vo.euroc_rectify(seq)
    t_c, files, _, _ = features.euroc_camera_poses(seq)

    def frames(noise=True):
        for t, p in zip(t_c, map(str, files)):
            q = p.replace("cam0", "cam1")
            if os.path.exists(q):
                L, R = (cv2.remap(cv2.imread(x, 0), *m, cv2.INTER_LINEAR) for x, m in zip((p, q), maps))
                if seed and noise:
                    L, R = (np.clip(np.round(i + rng.normal(0, 1, i.shape)), 0, 255).astype(np.uint8) for i in (L, R))
                yield t, L, R
    _, L, R = next(frames(False))
    out = dict(tracks=vio.klt_tracks(frames(), vo.stereo_row_offset(L, R)), K=K, b=b, T_BC=T)
    CACHE.mkdir(exist_ok=True)
    f.write_bytes(pickle.dumps(out))


def yaw(R):
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def estimate(kind, fej, tracks, cam, x0, imu):
    """Times, output states, and at every keyframe the newest state with its covariance where it will be looked at (None elsewhere)."""
    t0, look = tracks[0][0], 2.0
    if kind == "msckf":
        ts, xs, Ps = cs.run_msckf_cov(tracks, cam, x0, np.diag(SIG**2), imu, vio.Noise(), fej=fej)
        new = [(t, x, P) for t, x, P in zip(ts, xs, Ps)]
        out = list(zip(ts, xs))
    else:
        w, new = vio.Window(cam, fej=fej), []
        for kf in tracks:
            vio._keyframe(w, kf, imu, x0, SIG)
            P = None
            if kf[0] >= t0 + look:
                look, J = look + 5.0, np.eye(15)
                J[:3, :3] = w.X[-1].R                              # phi on the right to theta on the left, as the filter has it
                P = J @ w.covariance() @ J.T
            new.append((kf[0], w.X[-1], P))
        return w.flush(), [n for n in new if n[2] is not None]
    keep = []
    for n in new:
        if n[0] >= t0 + look:
            look += 5.0
            keep.append(n)
    return out, keep


def measures(ref, out, new, tol):
    tg, Tg, vg = ref
    ts, X = np.array([o[0] for o in out]), [o[1] for o in out]
    T = np.tile(np.eye(4), (len(X), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = [x.R for x in X], [x.p for x in X]
    i, j = ev.associate(tg, ts, tol)
    e = np.unwrap(yaw(Tg[i, :3, :3] @ np.swapaxes(T[j, :3, :3], 1, 2)))
    U, _, Vt = np.linalg.svd((Tg[i, :3, 3] - Tg[i, :3, 3].mean(0)).T @ (T[j, :3, 3] - T[j, :3, 3].mean(0)))
    R0 = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt                  # of the alignment: estimate's world to the reference's
    k = [int(np.argmin(np.abs(tg - n[0]))) for n in new]
    ts = ts[j]
    return dict(ate=1e3 * repro.score(tg, Tg, np.array([o[0] for o in out]), T, "se3", tol)["ate"],
                drift=1e3 * abs(e[ts > ts[-1] - 5].mean() - e[ts < ts[0] + 5].mean()), yaw=1e3 * e.std(),
                nees=float(np.mean([cs.nees(vg[a] @ R0 - x.v, P[6:9, 6:9]) for a, (_, x, P) in zip(k, new)])),
                yaw_sd=1e3 * float(np.sqrt(new[-1][2][2, 2])))


def fly(job):
    seq, seed, kind, fej = job
    fe, imu = pickle.loads((CACHE / f"{seq}_{seed}.pkl").read_bytes()), datasets.euroc_imu(seq)
    cam = vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0)
    tg, Tg, raw = datasets.euroc_groundtruth(seq)
    x0 = calib.init_from_vision(fe["tracks"], fe["K"], fe["b"], fe["T_BC"], imu)
    return measures((tg, Tg, raw[:, 8:11]), *estimate(kind, fej, fe["tracks"], cam, x0, imu), 0.01)


def fly_stereo(job):
    seq, seed, fej = job
    fe = pickle.loads((CACHE / f"{seq}_{seed}.pkl").read_bytes())
    tg, Tg, _ = datasets.euroc_groundtruth(seq)
    Q = np.linalg.inv(fe["T_BC"])
    ts, xs = vio.run_window(fe["tracks"], vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0), vio.State(Q[:3, :3], Q[:3, 3], *np.zeros((3, 3))), fej=fej)
    T = np.tile(np.eye(4), (len(xs), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = [x.R for x in xs], [x.p for x in xs]
    return dict(ate=1e3 * repro.score(tg, Tg, ts, T, "se3", 0.01)["ate"])


def fly_sim(job):
    seed, kind, fej = job
    sim = vio.simulate(60.0, seed=seed)
    xt, e = vio.sim_state(sim, 0), np.random.default_rng(seed).normal(0, SIG)
    x0 = vio.State(xt.R @ vio.exp_so3(-e[:3]), xt.p - e[3:6], xt.v - e[6:9], xt.bg - e[9:12], xt.ba - e[12:15])
    T = np.tile(np.eye(4), (len(sim.t), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = sim.R, sim.p
    tr = [(sim.t[k], i, z) for k, i, z in sim.frames]
    return measures((sim.t, T, sim.v), *estimate(kind, fej, tr, sim.cam, x0, (sim.t, sim.gyro, sim.acc)), 1e-4)


UNIT = dict(ate="mm", drift="mrad", yaw="mrad", nees="", yaw_sd="mrad")


def table(name, kind, old, new):
    """Old and new means, and their paired difference with its 95 % interval and the size that 80 % power would see."""
    n = len(old)
    for m, u in ((m, UNIT[m]) for m in old[0]):
        a, b = (np.array([r[m] for r in x]) for x in (old, new))
        d = b - a
        s = d.std(ddof=1) / np.sqrt(n)
        h, seen = student.ppf(0.975, n - 1) * s, (student.ppf(0.975, n - 1) + student.ppf(0.8, n - 1)) * s
        print(f"{name:13s} {kind:7s} {m:7s} old {a.mean():9.3f} (sd {a.std(ddof=1):7.3f})  new {b.mean():9.3f} {u:5s} difference {d.mean():+8.3f} +- {h:6.3f}, "
              f"detectable {seen:6.3f}, seed 0 {a[0]:8.2f} -> {b[0]:8.2f}  {'seen' if abs(d.mean()) > h else 'not seen'}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    with mp.get_context("fork").Pool(int(os.environ.get("SLAM_PROCS", 5))) as pool:
        if mode == "sim":
            jobs = [(s, *a) for a in ARMS for s in range(300, 308)]
            r = dict(zip(jobs, pool.map(fly_sim, jobs, chunksize=1)))
            for kind in ("window", "msckf"):
                table("simulated", kind, *([r[s, kind, f] for s in range(300, 308)] for f in (False, True)))
        if mode in ("smoke", "track"):
            pool.map(track, [(s, k) for k in (SEEDS if mode == "track" else [0]) for s in (FLIGHTS if mode == "track" else ["V2_01_easy"])], chunksize=1)
        if mode == "smoke":
            want = json.loads((ROOT / "chapters/20-visual-inertial/results.json").read_text())["values"]
            a, b = pool.map(fly, [("V2_01_easy", 0, "window", True), ("V2_01_easy", 0, "msckf", True)], chunksize=1)
            print("window", a, "\nmsckf ", b)
            ok = f"{a['ate']:.1f}" == str(want["v201_tight_mm"]) and f"{b['ate']:.1f}" == str(want["v201_msckf_mm"])
            print(f"smoke {'PASS' if ok else 'FAIL'}: {a['ate']:.1f} and {b['ate']:.1f} mm, published {want['v201_tight_mm']} and {want['v201_msckf_mm']}")
            sys.exit(not ok)
        if mode == "v202":
            pool.map(track, [("V2_02_medium", k) for k in SEEDS], chunksize=1)
            jobs = [("V2_02_medium", k, "window", f) for f in (False, True) for k in SEEDS]
            r = dict(zip(jobs, pool.map(fly, jobs, chunksize=1)))
            print("ATE in mm, seeds 0 to 5, old then new:", *(f"{v['ate']:.1f}" for v in r.values()))
            table("V2_02_medium", "window", *([r["V2_02_medium", k, "window", f] for k in SEEDS] for f in (False, True)))
        if mode == "stereo":
            pool.map(track, [("V2_02_medium", k) for k in SEEDS], chunksize=1)
            jobs = [(s, k, f) for s in FLIGHTS + ["V2_02_medium"] for k in SEEDS for f in (False, True)]
            r = dict(zip(jobs, pool.map(fly_stereo, jobs, chunksize=1)))
            print("seed 0, old:", *(f"{r[s, 0, False]['ate']:.1f}" for s in ("V2_01_easy", "V2_02_medium")), "mm, published 158.0 and 206.1")
            for s in FLIGHTS + ["V2_02_medium"]:
                table(s, "stereo", *([r[s, k, f] for k in SEEDS] for f in (False, True)))
        if mode == "fly":
            jobs = [(s, k, *a) for s in FLIGHTS for k in SEEDS for a in ARMS]
            r = dict(zip(jobs, pool.map(fly, jobs, chunksize=1)))
            Path(__file__).with_suffix(".json").write_text(json.dumps([[*j, v] for j, v in r.items()]))
            for s in FLIGHTS:
                for kind in ("window", "msckf"):
                    table(s, kind, *([r[s, k, kind, f] for k in SEEDS] for f in (False, True)))
