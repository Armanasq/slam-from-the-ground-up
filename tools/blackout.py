"""vio.StereoInertial with the lenses covered: does it say so, and does it start again?
Usage: python tools/blackout.py [--smoke]

Written before the first run (2026-12-28). EuRoC V1_01, raw images and every IMU sample, both images black from 30 s after the first pair for 2, 5, 10 and 20 s.
Before LiveState the estimator said nothing, was 0.10, 0.54, 1.57 and 5.20 m off at the end of the dark (aligned on the first 30 s), and after 20 s of it
stayed 4 m off while its covariance fell back to 0.5 m.
  K1  known answer: the errors at the end of the dark of 2 and 5 s are still 0.10 and 0.54 m (to 0.01), because before 5 s only a mark was added.
      FAILED at 5 s with 0.524 m. The check looked at the last dark image, the numbers above are of the first lit one: the code from before gives 0.0921 and 0.5242 m
      at the last dark image, 0.096 and 0.535 at the next. Since then the check asks for the former two, to 0.1 mm
  B1  the first state marked lost is less than 1 s after the start of the dark, and none is marked before it, nor in a run without dark
  B2  2 s of dark: the marks end and the piece stays 0. 10 and 20 s: None after the piece is given up, then piece 1. 5 s is the limit, and may go either way
  B3  inside piece 1 the ATE (SE(3), its own alignment) is that of a new StereoInertial that gets the recording from the end of the dark on: at most 1.27 times
      it, the smallest change that 6 runs of the tracker can see (tools/window_flights.py)
  B4  the first keyframe of piece 1 is within 0.2 s of the new estimator's
Result: B1 to B4 pass. The first mark comes after 0.50 s in all four; inside piece 1 the ATE is 53.8, 56.5 and 58.8 mm after 5, 10 and 20 s of dark, of a new estimator 53.7, 56.8 and 58.9.
Smoke: 2 s and 10 s of dark, the recording cut 10 s after the light returns."""
import multiprocessing as mp
import os
import sys
import warnings

import cv2
import numpy as np

from slamfoundry import camera, datasets, eval as ev, features, repro, vio

SEQ, DARK_AT, SMOKE = "V1_01_easy", 30.0, "--smoke" in sys.argv


def fly(job):
    """dark: seconds; late: the recording from the end of the dark on, which is all that a new estimator gets."""
    dark, late = job
    cv2.setNumThreads(1)
    t, files, _, _ = features.euroc_camera_poses(SEQ)
    ti, w, a = datasets.euroc_imu(SEQ)
    on, off = t[0] + DARK_AT, t[0] + DARK_AT + dark
    if late:
        t, files, (ti, w, a) = t[t >= off], np.array(files)[t >= off], (x[ti >= off - 0.1] for x in (ti, w, a))
    est, k, got = vio.StereoInertial(camera.euroc_cameras(SEQ)), 0, []
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        for s, f in zip(t, map(str, files)):
            if s < ti[0] or (SMOKE and s > off + 10):
                continue
            while k < len(ti) and (k == 0 or ti[k - 1] < s):
                est.imu(ti[k], w[k], a[k])
                k += 1
            pair = [cv2.imread(x, 0) for x in (f, f.replace("cam0", "cam1"))]
            if not late and on <= s < off:
                pair = [0 * x for x in pair]
            got.append((s, est.images(s, *pair)))
    P = est.window.covariance()
    return dict(dark=dark, late=late, got=got, pieces=est.pieces, out=est.window.flush(), said=[str(x.message) for x in said], sd=float(np.sqrt(np.trace(P[3:6, 3:6]))))


def ate(states, ref):
    T = np.tile(np.eye(4), (len(states), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = [x.R for _, x in states], [x.p for _, x in states]
    return repro.score(*ref, np.array([s for s, _ in states]), T, "se3", 0.01)["ate"]


def error_at(states, ref, on, off):
    """The position error of the last state before off, after the SE(3) alignment of those before on."""
    t, p = np.array([s for s, _ in states]), np.array([x.p for _, x in states])
    i, j = ev.associate(ref[0], t, 0.01)
    q, p, t = ref[1][i, :3, 3], p[j], t[j]
    m = t < on
    a, b = p[m].mean(0), q[m].mean(0)
    U, _, Vt = np.linalg.svd((q[m] - b).T @ (p[m] - a))
    e = np.linalg.norm((p - a) @ (U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt).T + b - q, axis=1)
    return e[t < off][-1]


if __name__ == "__main__":
    fails = []

    def check(name, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
        if not ok:
            fails.append(name)
    darks = (2, 10) if SMOKE else (0, 2, 5, 10, 20)
    jobs = [(d, late) for d in darks for late in (False, True) if not late or d >= 5]
    with mp.get_context("fork").Pool(int(os.environ.get("SLAM_PROCS", 5))) as pool:
        r = dict(zip(jobs, pool.map(fly, jobs, chunksize=1)))
    ref = datasets.euroc_groundtruth(SEQ)[:2]
    for d in darks:
        o = r[d, False]
        t = np.array([s for s, _ in o["got"]])
        on, off = (features.euroc_camera_poses(SEQ)[0][0] + DARK_AT + x for x in (0, d))
        X = [x for _, x in o["got"]]
        lost = np.array([x is not None and x.lost for x in X])
        piece = np.array([-1 if x is None else x.piece for x in X])
        states = [(s, x) for s, x in o["got"] if x is not None and x.piece == 0]
        print(f"dark {d} s: pieces start at {np.round(np.array(o['pieces']) - on, 2)} s from its start, last position deviation {o['sd']:.3f} m; {len(o['said'])} warnings: {[w[:60] for w in o['said']]}")
        if d == 0:
            check("B1 no dark", not lost.any() and set(piece[t > on]) == {0}, f"{lost.sum()} states marked, pieces {sorted(set(piece))}")
            continue
        if d in (2, 5):
            e, want = error_at(states, ref, on, off), {2: 0.0921, 5: 0.5242}[d]
            check(f"K1 {d} s", abs(e - want) <= 1e-4, f"{e:.4f} m, before {want} m")
        check(f"B1 {d} s", lost.any() and 0 <= t[lost][0] - on < 1, f"first mark {t[lost][0] - on:.2f} s after the start of the dark, last {t[lost][-1] - on:.2f}")
        if d == 2:
            check("B2 2 s", set(piece[t > on]) == {0} and not lost[t > off + 0.5].any(), f"pieces {sorted(set(piece[t > on]))}")
        if d >= 10:
            check(f"B2 {d} s", o["pieces"].__len__() == 2 and (piece[(t > on + 6) & (t < off)] == -1).all() and piece[-1] == 1, f"pieces {sorted(set(piece[t > on]))}")
        if 1 in piece:
            n = r[d, True]
            a, b = ate([(s, x) for s, x in o["out"] if s >= o["pieces"][1]], ref), ate(n["out"], ref)
            check(f"B3 {d} s", a <= 1.27 * b, f"ATE inside piece 1 {1e3 * a:.1f} mm, of a new estimator {1e3 * b:.1f} mm, over {len(n['out'])} keyframes")
            check(f"B4 {d} s", abs(o["pieces"][1] - n["pieces"][0]) <= 0.2, f"{o['pieces'][1] - on:.2f} and {n['pieces'][0] - on:.2f} s")
    print("open:", fails or "none")
    sys.exit(bool(fails))
