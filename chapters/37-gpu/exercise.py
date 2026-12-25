"""Chapter 37, the reader's lab. Write the two kernels in exercise.cu, then run

    set -a; source .env.local; set +a
    python chapters/37-gpu/exercise.py               # your kernels
    python chapters/37-gpu/exercise.py --reference   # the book's (scratch.cu); must print "all agree"

It needs an NVIDIA card and nvcc. Your kernels find the nearest descriptor in KITTI 00 frame 1 for every descriptor of frame 0,
and add the squared residuals of the bundle adjustment problem of the chapter's lab. Everything compared is an integer or an
exact sum, so your numbers equal the book's in every digit, on any card.
"""
import ctypes
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import compare
import cv2
from slamfoundry import ba, datasets, vo

source = HERE / ("scratch.cu" if "--reference" in sys.argv else "exercise.cu")
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "kernels.so"
    done = subprocess.run(["nvcc", "-shared", "-O3", "-fmad=false", "-arch=native", "-Xcompiler=-fPIC", str(source), "-o", str(out)])
    if done.returncode:
        sys.exit(f"{source.name} does not compile: see the messages above")
    lib = ctypes.CDLL(str(out))


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def orb(k):
    im = cv2.imread(str(datasets.kitti_dir("00") / "image_0" / f"{k:06d}.png"), 0)
    return np.ascontiguousarray(vo.orb_features(im, 2000)[1])


a, b = orb(0), orb(1)
found, ms = np.zeros((len(a), 2), np.int32), np.zeros(4)
lib.nearest(ptr(a), ptr(b), len(a), len(b), ptr(found), ptr(ms))
print(f"{len(a)} against {len(b)} descriptors: {ms[2]:.2f} ms on the card, {ms[1]:.3f} ms until the launch returned")

prob, s0 = ba.read_bal(Path(os.environ["SLAM_EXTRA"]) / "bal/problem-21-11315-pre.txt.bz2")
x = np.square(prob.residual(s0)).astype(np.float32).ravel()
shift = max(0, math.ceil(math.log2(float(x.max()) * len(x))) - 30)      # so that the sum fits 63 bits, as in validate.py
y, total = np.ldexp(x, -shift).astype(np.float32), np.zeros(1, np.int64)
lib.sum_fixed(ptr(y), len(y), ptr(total))

ok = compare([("ex_index_sum", int(found[:, 0].sum()), 0, 0), ("ex_distance_sum", int(found[:, 1].sum()), 0, 0),
              ("ex_units", f" {total[0]}", 0, 0)], __file__)
sys.exit(0 if ok else 1)
