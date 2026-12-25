"""The Jacobians of bundle adjustment (slamfoundry.ba.bal_blocks) and Hamming distances in C, C++, Rust and Go, called through
ctypes on the same real arrays.

Run on an idle core: taskset -c 6 python tools/language_trial/compare.py [repeats]
Checks first, timing after: every version against NumPy (1e-12), the Jacobians against GTSAM's own factor (1e-9), the
Hamming distances against NumPy (exactly) and their smallest per row against OpenCV's matcher."""
import ctypes
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import gtsam
import numpy as np

from slamfoundry import _native, ba, datasets, features

HERE = Path(__file__).resolve().parent
BUILD = {
    "C": "gcc -std=gnu11 -O3 -ffp-contract=off -fPIC -shared trial.c -o {}",
    "C++": "g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared trial.cpp -o {}",
    "Rust": "rustc --edition 2021 -C opt-level=3 -C codegen-units=1 -C panic=abort --crate-type cdylib trial.rs -o {}",
    "Go": "go build -buildmode=c-shared -gccgoflags '-O3 -ffp-contract=off -mpopcnt' -o {} trial.go"}


def build(folder):
    libs, env = {}, {**os.environ, "GOCACHE": f"{folder}/cache", "GO111MODULE": "off"}
    for k, (name, command) in enumerate(BUILD.items()):
        so = f"{folder}/trial{k}.so"
        subprocess.run(command.format(so), shell=True, check=True, cwd=HERE, env=env)
        libs[name] = ctypes.CDLL(so)
        for f in ["nothing", "bal_blocks"] + ["bal_blocks_plain"] * (name == "C++"):
            f = getattr(libs[name], f)
            f.argtypes, f.restype = [ctypes.c_int64] + 7 * [ctypes.c_void_p], None
        libs[name].hamming.argtypes = 2 * [ctypes.c_int64] + 3 * [ctypes.c_void_p]
        libs[name].hamming.restype = None
    return libs


def apart(out, ref, X):
    """Largest difference of (r, Jc, Jp), each entry relative to the size its terms have. Pose and point: the norm of the
    row of Jp, for a rotation times |X|, because that row is a cross product with X. Intrinsics: the norm of the column,
    which is a multiple of the image point p; one coordinate of p can be 1e-6 by cancellation, and there NumPy is itself
    1e-11 of the coordinate from the exact answer. Residual: 1 px plus its own size."""
    row = np.linalg.norm(ref[2], axis=2)[:, :, None]
    turn = row * np.linalg.norm(X, axis=1)[:, None, None]
    column = np.linalg.norm(ref[1][:, :, 6:], axis=1)[:, None, :].repeat(2, 1)
    scales = (np.abs(ref[0]) + 1, np.concatenate([row.repeat(3, 2), turn.repeat(3, 2), column], 2), row)
    return max(float((np.abs(a - b) / s).max()) for a, b, s in zip(out, ref, scales))


def gtsam_blocks(T, X, c, z):
    """r, Jc, Jp of one observation from GTSAM. Its camera looks along +z, so its pose is (F T_CW)^-1 with
    F = diag(1, -1, -1, 1) and its y has the other sign; a step d = (rho, theta) of T_CW moves that pose by -Ad(T_CW) d."""
    F, y = np.diag([1.0, -1, -1, 1]), np.array([1.0, -1.0])
    v = gtsam.Values()
    pose = gtsam.Pose3(F @ T)
    v.insert(0, gtsam.PinholeCameraCal3Bundler(pose.inverse(), gtsam.Cal3Bundler(*c, 0, 0)))
    v.insert(1, X)
    f = gtsam.GeneralSFMFactorCal3Bundler(z * y, gtsam.noiseModel.Unit.Create(2), 0, 1)
    J, b = f.linearize(v).jacobian()
    Jc = np.c_[-J[:, :6] @ pose.AdjointMap()[:, [3, 4, 5, 0, 1, 2]], J[:, 6:9]]
    return -b * y, Jc * y[:, None], J[:, 9:] * y[:, None]


def timed(calls, n):
    """Seconds of each call, (n, versions). The order turns by one at every repeat."""
    names, t = list(calls), {k: [] for k in calls}
    for i in range(n + 1):
        for name in names[i % len(names):] + names[:i % len(names)]:
            s = time.perf_counter()
            calls[name]()
            t[name].append(time.perf_counter() - s)
    return {k: np.array(x[1:]) for k, x in t.items()}                              # the first round warms the caches


def show(what, t):
    ref = t["C++"].min()
    for name, x in t.items():
        q = np.percentile(x, [50, 90]) * 1e3
        print(f"{what:19s} {name:9s} best {1e3 * x.min():8.3f} ms  median {q[0]:8.3f}  90 % {q[1]:8.3f}  "
              f"time / C++ {x.min() / ref:6.2f} (medians {np.median(x) / np.median(t['C++']):6.2f})", flush=True)


def main(n=31):
    with tempfile.TemporaryDirectory() as folder:
        libs = build(folder)
    for problem in ("problem-21-11315", "problem-16-22106"):
        p, s = ba.read_bal(os.path.join(os.environ["SLAM_EXTRA"], f"bal/{problem}-pre.txt.bz2"))
        args = [np.ascontiguousarray(a) for a in (s.T[p.ci], s.X[p.pj], s.c[p.ci], p.z)]
        m = len(p.ci)
        with _native.off():
            ref = ba.bal_blocks(*args)
        out = [np.zeros((m, 2)), np.zeros((m, 2, 9)), np.zeros((m, 2, 3))]
        ptr = [a.ctypes.data for a in args + out]
        depth = np.einsum("ni,ni->n", args[0][:, 2, :3], args[1]) + args[0][:, 2, 3]
        some = np.flatnonzero(depth < 0)[::m // 500]                          # GTSAM skips a point behind its camera
        known = [np.array(x) for x in zip(*(gtsam_blocks(*(a[k] for a in args)) for k in some))]
        print(f"{problem}, {m} observations; NumPy is {apart([a[some] for a in ref], known, args[1][some]):.1e} from "
              f"GTSAM on {len(some)} of them")
        for name, lib in libs.items():
            for a in out:
                a[:] = np.nan
            lib.bal_blocks(m, *ptr)
            e = apart(out, ref, args[1])
            g = apart([a[some] for a in out], known, args[1][some])
            print(f"  {name:5s} {e:.1e} from NumPy (bar 1e-12), {g:.1e} from GTSAM (bar 1e-9)")
            assert e <= 1e-12 and g <= 1e-9
        calls = {name: (lambda lib=lib: lib.bal_blocks(m, *ptr)) for name, lib in libs.items()}
        calls["C++ plain"] = lambda: libs["C++"].bal_blocks_plain(m, *ptr)
        show("bal_blocks " + problem[8:], timed(calls, n))

    ims = [cv2.imread(str(datasets.kitti_dir("00") / "image_0" / f"{k:06d}.png"), 0) for k in (0, 1)]
    d1, d2 = (cv2.ORB_create(2000).detectAndCompute(im, None)[1] for im in ims)
    with _native.off():
        ref = features.hamming(d1, d2)
    near = [row[0].distance for row in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=1)]
    assert np.array_equal(ref.min(1), near)
    H = np.zeros(ref.shape, np.int32)
    for name, lib in libs.items():
        H[:] = -1
        lib.hamming(*ref.shape, d1.ctypes.data, d2.ctypes.data, H.ctypes.data)
        assert np.array_equal(H, ref), name
    print(f"Hamming {ref.shape}: every version equals NumPy, and OpenCV in the nearest distance")
    show("hamming 2000 x 2000", timed({name: (lambda lib=lib: lib.hamming(*ref.shape, d1.ctypes.data, d2.ctypes.data,
                                                                         H.ctypes.data)) for name, lib in libs.items()}, n))

    def empty(lib, times=10000):
        for _ in range(times):
            lib.nothing(m, *ptr)
    show("10000 empty calls", timed({name: (lambda lib=lib: empty(lib)) for name, lib in libs.items()}, n))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
