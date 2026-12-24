"""Chapter 37 from scratch: a CUDA kernel, how to time it, and a sum
that comes out the same twice. Needs an NVIDIA card and nvcc.
Run it: python scratch.py, or python scratch.py time"""

import ctypes
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def build():
    """Compile scratch.cu for the card in this machine and load it."""
    out = HERE / "scratch.so"
    subprocess.run(["nvcc", "-shared", "-O3", "-fmad=false",
                    "-arch=native", "-Xcompiler=-fPIC",
                    str(HERE / "scratch.cu"), "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    lib.spin_float.restype = lib.spin_double.restype = ctypes.c_double
    return lib


def ptr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data_as(ctypes.c_void_p)


def who(n, per_block):
    out = np.zeros(n, np.int32)
    lib.who(n, per_block, ptr(out))
    return out


def test_who_by_hand():
    got = who(10, 4)
    assert got.tolist() == [0, 1, 2, 3, 100, 101, 102, 103, 200, 201]


def nearest(a, b):
    """For each row of a (n, 32) uint8 the nearest row of b (m, 32).
    Returns its index (n,), its distance (n,) and four times in ms."""
    for d in (a, b):
        assert d.dtype == np.uint8 and d.shape[1] == 32 and len(d)
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    out, ms = np.zeros((len(a), 2), np.int32), np.zeros(4)
    lib.nearest(ptr(a), ptr(b), len(a), len(b), ptr(out), ptr(ms))
    return out[:, 0], out[:, 1], ms


def test_nearest_by_hand():
    a, b = np.zeros((1, 32), np.uint8), np.zeros((3, 32), np.uint8)
    b[0, 0], b[1, 31], b[2, 5] = 0b0111, 0b0001, 0b1000
    i, d, _ = nearest(a, b)
    assert (i[0], d[0]) == (1, 1)


def test_nearest_against_opencv():
    rng = np.random.default_rng(0)
    a, b = (rng.integers(0, 256, (n, 32), np.uint8) for n in (900, 700))
    i, d, _ = nearest(a, b)
    ref = cv2.BFMatcher(cv2.NORM_HAMMING).match(a, b)
    assert d.tolist() == [m.distance for m in ref]
    bits = np.unpackbits(a ^ b[i], axis=1).sum(1)
    assert np.array_equal(bits, d)


def timing():
    """The best of 15 runs of everything, in ms."""
    rng = np.random.default_rng(0)
    print("    n      m    launch  finished")
    for n, m in ((1, 2000), (2000, 2000), (16000, 2000),
                 (20000, 2000), (2000, 20000)):
        a, b = (rng.integers(0, 256, (k, 32), np.uint8) for k in (n, m))
        t = np.min([nearest(a, b)[2] for _ in range(15)], axis=0)
        print(f"{n:6d} {m:6d}  {t[1]:8.3f}  {t[2]:8.3f}")
    for n in (1000, 1000000):
        f, d = (min(g(n, 5000) for _ in range(5))
                for g in (lib.spin_float, lib.spin_double))
        print(f"{n} threads: double takes {d / f:.0f} x float")


def sum_float(x):
    out = np.zeros(1, np.float32)
    lib.sum_float(ptr(x), len(x), ptr(out))
    return float(out[0])


def sum_fixed(x):
    """The sum of x in units of 2^-32, exact but for the rounding of
    each term. Refuses a sum that might not fit in 63 bits."""
    if not np.abs(x).max() * len(x) < 2.0 ** 31:
        raise OverflowError("scale the terms down first")
    out = np.zeros(1, np.int64)
    lib.sum_fixed(ptr(x), len(x), ptr(out))
    return int(out[0]) / 2.0 ** 32


def terms(n=1000000):
    return np.random.default_rng(0).chisquare(1, n).astype(np.float32)


def test_fixed_sum():
    x = terms()
    s = {sum_fixed(x) for _ in range(20)}
    assert len(s) == 1
    assert abs(s.pop() - math.fsum(x.tolist())) <= len(x) * 2.0 ** -33


def test_fixed_sum_refuses_overflow():
    try:
        sum_fixed(np.full(1000, 1e8, np.float32))
    except OverflowError:
        return
    raise AssertionError("1e11 does not fit and was accepted")


def main():
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
    print("10 threads in blocks of 4:", *who(10, 4))
    x = terms()
    exact = math.fsum(x.tolist())
    runs = [sum_float(x) for _ in range(20)]
    print("float: 20 sums, all equal:", len(set(runs)) == 1)
    worst = max(abs(s - exact) for s in runs)
    print("float: worst error above 100:", worst > 100)
    print("fixed: 20 sums, all equal:",
          len({sum_fixed(x) for _ in range(20)}) == 1)
    print(f"fixed: error {abs(sum_fixed(x) - exact):.0e}")


if __name__ == "__main__":
    lib = build()
    timing() if "time" in sys.argv else main()
