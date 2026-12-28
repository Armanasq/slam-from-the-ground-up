"""The nearest neighbours of a registration (slamfoundry/_native/tree.cpp) in C++ by GCC and by Clang, Rust and Go, called through ctypes on the same clouds.

Run on an idle core: taskset -c 9 python tools/language_trial/compare_tree.py [repeats]
CLANGXX and GO name a Clang (`zig c++ -target x86_64-linux-gnu -mcpu=baseline` is one) and a Go from 1.17 on; what is not there is left out. Every version
first has to give SciPy's distances bit for bit. Times are processor times: tree and all searches, best of the repeats, in turns."""
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from slamfoundry import datasets, registration as rg

HERE = Path(__file__).resolve().parent
FLAGS = "-std=c++17 -O3 -ffp-contract=off -fPIC -shared tree.cpp -o {}"
BUILD = {"C++, GCC": "g++ " + FLAGS, "C++, Clang": os.environ.get("CLANGXX", "clang++") + " " + FLAGS,
         "Rust": "rustc --edition 2021 -C opt-level=3 -C panic=abort --crate-type cdylib tree.rs -o {}",
         "Go": os.environ.get("GO", "go") + " build -buildmode=c-shared -o {} tree.go"}


def build(folder):
    libs = {}
    for k, (name, command) in enumerate(BUILD.items()):
        so = f"{folder}/tree{k}.so"
        if not shutil.which(command.split()[0]) or subprocess.run(command.format(so), shell=True, cwd=HERE, env={**os.environ, "GOCACHE": f"{folder}/cache", "GO111MODULE": "off"},
                                                                  stderr=subprocess.DEVNULL).returncode:
            print(f"{name}: left out, no compiler that takes it")
            continue
        lib = libs[name] = ctypes.CDLL(so)
        p, i = ctypes.c_void_p, ctypes.c_int64
        lib.tree_make.argtypes, lib.tree_make.restype = [p, i], p
        lib.tree_query.argtypes, lib.tree_query.restype = [p, p, i, ctypes.c_int, ctypes.c_double, p, p], None
        lib.tree_free.argtypes, lib.tree_free.restype = [p], None
    return libs


def search(lib, X, Q, k, ub):
    if lib is None:
        t = cKDTree(X)
        return [t.query(q, [*range(1, k + 1)], distance_upper_bound=ub) for q in Q]
    t, out = lib.tree_make(X.ctypes.data, len(X)), []
    for q in Q:
        d, j = np.empty((len(q), k)), np.empty((len(q), k), np.int64)
        lib.tree_query(t, q.ctypes.data, len(q), k, ub, d.ctypes.data, j.ctypes.data)
        out.append((d, j))
    lib.tree_free(t)
    return out


def jobs():
    for first in (100, 0):
        A, B = (rg.voxel_downsample(datasets.kitti_velodyne(first + i)[:, :3].astype(float), 0.5) for i in (0, 1 if first else 2))
        src, tgt, ndt = rg.Cloud(B), rg.Cloud(A), rg.NDTMap(A)
        for method, X, k in (("gicp", A, 1), ("ndt", ndt.mu, 3)):
            past = []
            rg.register(src, ndt if method == "ndt" else tgt, method=method, history=past)
            yield f"KITTI 00, scan {first}, {method}, {len(past) - 1} searches", X, [rg.transform(T, B) for T in past[:-1]], k, 2.0
        yield f"KITTI 00, scan {first}, 20 nearest of every point", A, [A], 20, np.inf


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        libs = {"SciPy": None, **build(folder)}
        for what, *job in jobs():
            best = dict.fromkeys(libs, np.inf)
            for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 9):
                for name, lib in libs.items():
                    t = time.process_time()
                    out = search(lib, *job)
                    best[name] = min(best[name], time.process_time() - t)
                    ref = out if lib is None else ref
                    assert all(np.array_equal(a[0], b[0]) for a, b in zip(out, ref)), f"{name}: the distances differ from SciPy's"
            print(f"{what}: " + ", ".join(f"{n} {1e3 * t:.2f} ms ({t / best['C++, GCC']:.2f})" for n, t in best.items()), flush=True)
