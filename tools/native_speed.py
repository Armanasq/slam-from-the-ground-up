"""Speed of each compiled kernel against its NumPy twin on real input, and of the job a user runs around it.

Run on an idle core: OPENBLAS_NUM_THREADS=1 taskset -c 2 python tools/native_speed.py [features ...]
The two are timed in turn (best of 7), so that a change of load hits both. Bars, set before any kernel was timed: kernel
at least 5 times faster, job at least 1.5 times. A kernel under either bar is deleted. The outputs are compared here
too, on the same real input."""
import sys
import time

import numpy as np

from slamkit import _native, datasets, features


def race(f, n=7):
    """Best time (s) of f with the kernels and without, interleaved, and the two results."""
    t_nat, t_np = [], []
    for _ in range(n):
        t = time.perf_counter(); a = f(); t_nat.append(time.perf_counter() - t)
        with _native.off():
            t = time.perf_counter(); b = f(); t_np.append(time.perf_counter() - t)
    return min(t_nat), min(t_np), a, b


def row(name, what, bar, t_nat, t_np, equal):
    ok = t_np / t_nat >= bar and equal
    print(f"{name:9s} {what:46s} {1e3 * t_np:9.2f} -> {1e3 * t_nat:8.2f} ms  {t_np / t_nat:5.1f} x (bar {bar})  "
          f"{'equal' if equal else 'DIFFERENT'}  {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def run_features():
    import cv2
    ims = [cv2.imread(str(datasets.kitti_dir("00") / "image_0" / f"{k:06d}.png"), 0) for k in (0, 1)]
    d1, d2 = (cv2.ORB_create(2000).detectAndCompute(im, None)[1] for im in ims)
    a, b, x, y = race(lambda: features.hamming(d1, d2))
    ref = np.array([[m.distance for m in r] for r in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=1)])[:, 0]
    assert np.array_equal(x.min(1), ref), "the nearest distances differ from OpenCV's"
    ok = row("features", f"hamming, {len(d1)} x {len(d2)} ORB, KITTI 00", 5, a, b, np.array_equal(x, y))

    def job():
        D = features.hamming(d1, d2)
        i12, dist = features.knn(D)
        i21, _ = features.knn(D.T, 1)
        return i12[features.ratio_test(dist) & features.mutual(i12[:, 0], i21[:, 0]), 0]
    a, b, x, y = race(job)
    return row("features", "job: match two images (ratio, mutual)", 1.5, a, b, np.array_equal(x, y)) and ok


RUNS = {"features": run_features}

if __name__ == "__main__":
    names = sys.argv[1:] or list(RUNS)
    missing = [n for n in names if _native.load(n) is None]
    if missing:
        sys.exit(f"not built or switched off: {missing}; run python setup.py build_ext --inplace")
    sys.exit(0 if all([RUNS[n]() for n in names]) else 1)
