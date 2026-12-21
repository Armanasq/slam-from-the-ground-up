"""Phase 0 baseline of the slamkit 2 design (C.5): per-frame time of M2 (system.KeyframeSLAM, the chapter 16/17
system) on KITTI 00 frames 0-299, for Phase 5 to compare against.

It also gives the seed-to-seed spread that design rows 4.1 and 5.3 need before any "parity" verdict (C.6,
answerability): M2's only randomness is OpenCV's RNG inside solvePnPRansac (slamkit's own RANSACs take a fixed
default_rng), so run r sets cv2.setRNGSeed(r), and the spread of the ATE over the seeds is the floor.

Method (AUTHORING 'Before writing a check', rule 9): images are read before timing; slam.step is timed alone with
perf_counter; one BLAS/OpenMP thread (cv2 already runs one, slamkit.vo); each run's mean, median and 99th percentile
are reported with the load average before and after it, because the machine is shared (the design asks for load < 8;
the caller waits for it). The best run is the least-loaded time estimate. Pass criterion of the smoke (written before
running): N poses come out of every run, the ATE against KITTI's ground truth is finite, and two runs with the same
seed give bit-identical trajectories (determinism; run REPS + 1 repeats seed 0). Uses chapter 16's cached vocabulary
(voc_euroc), as chapter 17 does.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/m2_baseline.py [n_frames=300] [seeds=5]"""
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slamkit import datasets, system, place, eval as ev, camera as cam, vo   # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
KD = datasets.kitti_dir("00")
CAL = datasets.kitti_calib("00")
K = CAL["P0"][:, :3]
_, B = cam.stereo_from_P(CAL["P0"], CAL["P1"])
z = np.load(Path(os.environ["SLAM_EXTRA"]) / "ch16_cache" / "voc_euroc.npz", allow_pickle=True)
VOC = place.Vocabulary.__new__(place.Vocabulary)
VOC.k, VOC.L, VOC.centres, VOC.word, VOC.idf = 10, 4, z["centres"], z["word"], z["idf"]
VOC.children = [np.array(c[1:], int) for c in z["children"]]
VOC.W = len(VOC.idf)
cv2 = vo.cv2
imgs = [(cv2.imread(str(KD / "image_0" / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE),
         cv2.imread(str(KD / "image_1" / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE)) for k in range(N)]
GT = datasets.kitti_poses("00")[:N]
runs, trajs = [], []
for r in list(range(REPS)) + [0]:              # the last run repeats seed 0: the determinism check
    cv2.setRNGSeed(r)
    load0 = os.getloadavg()
    slam = system.KeyframeSLAM(K, B, VOC)
    dt = []
    for imL, imR in imgs:
        t0 = time.perf_counter()
        slam.step(imL, imR)
        dt.append(time.perf_counter() - t0)
    dt = np.array(dt) * 1e3
    T = slam.trajectory()
    trajs.append(T)
    ate = ev.ate(GT, T)[1]                       # RMSE, both trajectories start at the identity (no alignment)
    runs.append({"seed": r, "mean_ms": round(float(dt.mean()), 1), "median_ms": round(float(np.median(dt)), 1),
                 "p99_ms": round(float(np.percentile(dt, 99)), 1), "load_before": [round(x, 1) for x in load0],
                 "load_after": [round(x, 1) for x in os.getloadavg()], "ate_m": round(ate, 4)})
    print(runs[-1], flush=True)
same = np.array_equal(trajs[0], trajs[-1])
ok = all(len(t) == N for t in trajs) and same and all(np.isfinite(r["ate_m"]) for r in runs)
best = min(runs, key=lambda r: r["mean_ms"])
ates = np.array([r["ate_m"] for r in runs[:REPS]])
differ = sum(not np.array_equal(trajs[0], t) for t in trajs[1:REPS])
print(json.dumps({"frames": f"KITTI 00, 0-{N - 1}", "seeds": REPS, "smoke": "PASS" if ok else "FAIL",
                  "same_seed_identical": same, "seeds_with_a_different_trajectory": differ,
                  "best_mean_ms": best["mean_ms"], "ate_mean_m": round(float(ates.mean()), 4),
                  "ate_seed_std_m": round(float(ates.std(ddof=1)), 4), "runs": runs}, default=str))
