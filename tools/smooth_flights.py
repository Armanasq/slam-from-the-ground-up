"""What does vio.smooth gain over the window it starts from, on the recorded EuRoC flights?
usage: python tools/smooth_flights.py smoke | all | one SEQUENCE SEED

The tracks are those of tools/window_flights.py ($SLAM_EXTRA/window_flights; make them with `window_flights.py track`), the states those of
vio.run_window on them from chapter 20's start and prior, the images the rectified left ones of the recording. ATE in mm over all keyframes, SE(3).
The known answers, written before the first run (2026-12-30), come from a separate implementation of the same method (its own Jacobians by rows of
Window, its own Schur complement and solver):
  smoke  V2_02 seed 0, end to end: the window gives the 43.9 mm that tools/window_flights.py records, smooth without images 38.8 +- 1 mm, with them
         14.4 +- 1 mm, and both reports say converged. The adjustment with search was also to take at most 60 s on 4 free cores; a time depends on the
         machine, so it is printed and is no part of PASS
  all    21 runs: in every run the ATE is at most 1.05 of the window's, per flight the median is within 10 % of the other implementation's, and every
         report says converged"""
import os
import pickle
import resource
import sys
import time
import warnings
from multiprocessing import get_context

import numpy as np

import window_flights as wf
from slamfoundry import calib, datasets, features, repro, vio, vo
from slamfoundry.estimation import _vio_smooth

# the other implementation's ATE with images, mm, by (flight, seed)
OTHER = {"V1_01_easy": (38.9, 38.9, 37.3), "V2_01_easy": (30.8, 32.2, 30.4, 28.3, 32.1, 31.4), "V2_02_medium": (14.4, 14.7, 13.8, 13.9, 14.1, 13.0),
         "MH_01_easy": (37.5, 40.2, 38.1), "MH_03_medium": (34.3, 38.8, 35.8)}


def images(seq, stamps):
    """k -> the rectified left image of keyframe k."""
    import cv2
    maps = vo.euroc_rectify(seq)[0]
    t, files, _, _ = features.euroc_camera_poses(seq)
    i = np.abs(np.asarray(t)[None] - np.asarray(stamps)[:, None]).argmin(1)
    assert np.abs(np.asarray(t)[i] - stamps).max() < 1e-3, f"{seq}: a keyframe without its image"
    return lambda k: cv2.remap(cv2.imread(str(files[i[k]]), 0), *maps[0], cv2.INTER_LINEAR)


def ate(seq, t, X):
    tg, Tg, _ = datasets.euroc_groundtruth(seq)
    T = np.tile(np.eye(4), (len(X), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = [x.R for x in X], [x.p for x in X]
    return 1e3 * repro.score(tg, Tg, np.asarray(t), T, "se3", 0.01)["ate"]


def timed(name, spent):
    f = getattr(_vio_smooth, name)

    def g(*a, **k):
        t = time.perf_counter()
        r = f(*a, **k)
        spent[name] = spent.get(name, 0) + time.perf_counter() - t
        return r
    setattr(_vio_smooth, name, g)


def run(job):
    """One flight: the window, then smooth without images if both, and with them."""
    import cv2
    seq, seed, both, threads = job
    cv2.setNumThreads(threads)
    fe, imu = pickle.loads((wf.CACHE / f"{seq}_{seed}.pkl").read_bytes()), datasets.euroc_imu(seq)
    cam, tracks = vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0), fe["tracks"]
    x0 = calib.init_from_vision(tracks, fe["K"], fe["b"], fe["T_BC"], imu)
    out = dict(seq=seq, seed=seed)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        t, X = vio.run_window(tracks, cam, x0, imu, prior_sig=wf.SIG)
        out["window"] = ate(seq, t, X)
        if both:
            t2, X2, _, r = vio.smooth(tracks, cam, X, imu, prior_sig=wf.SIG)
            out["plain"], out["plain_converged"] = ate(seq, t2, X2), r.converged
        spent = {}
        timed("_find", spent)
        timed("solve", spent)
        im = images(seq, t)
        start = time.perf_counter()
        t2, X2, points, r = vio.smooth(tracks, cam, X, imu, prior_sig=wf.SIG, images=im)
        out.update(seconds=time.perf_counter() - start, search_s=spent["_find"], solve_s=spent["solve"], smooth=ate(seq, t2, X2), converged=r.converged,
                   status=r.status, dropped=r["dropped"], settled=r["settled"], found=r["found"], points=len(points), keyframes=len(t))
    out["peak_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
    out["warnings"] = sorted({f"{w.category.__name__}: {w.message}" for w in said})
    return out


def show(o):
    plain = f"without images {o['plain']:.1f} (converged {o['plain_converged']}), " if "plain" in o else ""
    print(f"{o['seq']} {o['seed']}: window {o['window']:.1f}, {plain}smooth {o['smooth']:.1f} mm (other {OTHER[o['seq']][o['seed']]}), "
          f"converged {o['converged']} ({o['status']}), dropped {o['dropped']} settled {o['settled']}, found {o['found']}, {o['points']} points, "
          f"{o['keyframes']} keyframes, smooth {o['seconds']:.0f} s of which search {o['search_s']:.0f} and solver {o['solve_s']:.0f}, peak of the process {o['peak_mb']:.0f} MB", flush=True)
    for w in o["warnings"]:
        print("  warning", w)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("smoke", "one"):
        seq, seed = ("V2_02_medium", 0) if mode == "smoke" else (sys.argv[2], int(sys.argv[3]))
        o = run((seq, seed, mode == "smoke", len(os.sched_getaffinity(0))))
        show(o)
        if mode == "smoke":
            ok = (abs(o["window"] - 43.9) <= 0.1 and abs(o["plain"] - 38.8) <= 1 and abs(o["smooth"] - 14.4) <= 1
                  and o["plain_converged"] and o["converged"])
            print("smoke test:", "PASS" if ok else "FAIL")
            sys.exit(not ok)
    if mode == "all":
        jobs = [(s, k, False, 1) for s, v in OTHER.items() for k in range(len(v))]
        with get_context("spawn").Pool(int(os.environ.get("SLAM_PROCS", 6))) as pool:
            R = []
            for o in pool.imap_unordered(run, jobs):
                show(o)
                R.append(o)
        bad = [f"{o['seq']} {o['seed']}" for o in R if o["smooth"] > 1.05 * o["window"]]
        print("at most 1.05 of the window's in every run:", "PASS" if not bad else f"FAIL {bad}")
        for s, v in OTHER.items():
            a = np.median([o["smooth"] for o in R if o["seq"] == s])
            print(f"{s}: median {a:.1f} mm, other {np.median(v):.1f}", "PASS" if abs(a / np.median(v) - 1) <= 0.1 else "FAIL")
        bad = [f"{o['seq']} {o['seed']}" for o in R if not o["converged"]]
        print("every run converged:", "PASS" if not bad else f"FAIL {bad}")
