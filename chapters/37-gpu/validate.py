"""Chapter 37 lab: a CUDA kernel on real descriptors, what its time depends on, and sums that repeat.

Needs an NVIDIA card, nvcc and compute-sanitizer. The kernels are those of scratch.cu and slamkit/_native/features_cuda.cu.
Unlike the other chapters this one runs slamkit's compiled code: it is the subject, and the CPU side of a comparison has to
be the fastest there is.

Criteria, written before the first run of this file (2026-12-24). The kernels had been tried on random descriptors before,
which gave the spread used in G2; no run on the data below had been made with scratch.cu.
  G1 the two nearest descriptors for every ORB descriptor of 20 pairs of consecutive KITTI 00 images (frames 0, 10, ...,
     190 and the next one): the distances equal those of OpenCV's brute-force matcher and the indices those of slamkit's
     CPU code (a stable sort, so the lower index wins a tie). All integers, so no tolerance
  G2 one thread compares its descriptor with all m others, one after the other, so with n = 2000 fixed the time above that
     of a kernel with m = 1 grows with m: from m = 2000 to 20000 by a factor of 10. Tolerance 20 %: on random descriptors two
     series of best-of-15 differed by 12 %, and the check divides two such numbers (sqrt(2) x 12 % = 17 %)
  G3 the sum of the squared residuals of BAL 21-11315 at its start state, added in fixed point by one thread per term: the
     same 64 bits in 100 runs, and within n u / 2 of Python's exactly rounded math.fsum, u the unit of the fixed point
     (each term is rounded once, by at most u / 2, and integers add exactly)
  G4 the kernel who() without its bounds check, 10 numbers in blocks of 4: 12 threads run, so by hand threads 2 and 3 of
     block 2 write past the end, at bytes 40 and 44. compute-sanitizer reports exactly those two, and none for the kernel
     with the check
Measured, not checked: times, the number of descriptors from which the card wins, double against float, and how many
different results the floating-point sum gives.
Run: python chapters/37-gpu/validate.py [--smoke]
"""
import importlib.util
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["SLAMKIT_NATIVE"], os.environ["SLAMKIT_CUDA"] = "1", "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import C, REF, SMOKE, Results, plt
import cv2
import numpy as np
from slamkit import _native, ba, datasets, features, vo

assert _native.cuda("features") and _native.load("features"), "build the kernels: python setup.py build_ext --inplace"
R = Results(__file__)

# the reader's own files, built in a folder of their own
tmp = tempfile.TemporaryDirectory()
for f in ("scratch.py", "scratch.cu"):
    (Path(tmp.name) / f).write_text((HERE / f).read_text())
spec = importlib.util.spec_from_file_location("scratch37", Path(tmp.name) / "scratch.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
S.lib = S.build()

smi = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True)
R["card"] = smi.stdout.strip().replace("NVIDIA GeForce ", "")
R["cpu"] = re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())[1].replace("13th Gen Intel(R) Core(TM) ", "Intel Core ")
print(R.values, platform.platform(), "load", os.getloadavg())

# ---------------- G1: the matches of 20 image pairs ----------------
FRAMES = range(0, 20 if SMOKE else 200, 10)


def orb(k):
    im = cv2.imread(str(datasets.kitti_dir("00") / "image_0" / f"{k:06d}.png"), 0)
    assert im is not None, k
    return vo.orb_features(im, 2000)[1]


D = {k: orb(k) for f in FRAMES for k in (f, f + 1)}
bad_d = bad_i = total = 0
for f in FRAMES:
    a, b = D[f], D[f + 1]
    idx, dist = features.nearest(a, b)
    cv = np.array([[m.distance for m in r] for r in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a, b, 2)], int)
    bad_d += int((dist != cv).sum())
    bad_i += int((idx != features.knn(features.hamming(a, b))[0]).sum())
    total += dist.size
R.check("G1 the matches equal OpenCV's and the CPU code's", bad_d == bad_i == 0 and total > 0,
        f"{total} neighbours in {len(FRAMES)} image pairs: {bad_d} distances and {bad_i} indices differ")
R["g1_n"], R["g1_pairs"] = total, len(FRAMES)

# ---------------- times ----------------
REPS = 5 if SMOKE else 30


def best(f, reps=REPS):
    t = []
    for _ in range(reps + 1):
        t0 = time.perf_counter()
        f()
        t.append(time.perf_counter() - t0)
    return 1e3 * min(t[1:])              # the first call warms up


every = np.concatenate(list(D.values()))
every = np.resize(every, (40000, 32))     # the full run has 80000 descriptors, the smoke run repeats its few


def kernel_ms(n, m):
    return np.min([S.nearest(every[:n], every[-m:])[2] for _ in range(REPS + 1)][1:], axis=0)


ns = [1, 10, 100, 1000, 2000, 4000, 8000, 16000, 20000, 40000]
by_n = np.array([kernel_ms(n, 2000) for n in ns])
t1, t2, t20 = kernel_ms(2000, 1), kernel_ms(2000, 2000), kernel_ms(2000, 20000)
ratio = (t20[2] - t1[2]) / (t2[2] - t1[2])
R.check("G2 the time grows with what one thread has to do", 8 <= ratio <= 12,
        f"m = 1, 2000, 20000: {t1[2]:.3f}, {t2[2]:.3f}, {t20[2]:.3f} ms; ratio {ratio:.2f}, by hand 10")
at = dict(zip(ns, by_n))
R["ms_1"], R["ms_2000"], R["ms_16000"], R["ms_40000"] = (f"{at[n][2]:.2f}" for n in (1, 2000, 16000, 40000))
R["ms_wide"], R["ms_long"], R["wide_gain"] = f"{at[20000][2]:.2f}", f"{t20[2]:.2f}", f"{t20[2] / at[20000][2]:.0f}"
R["ms_launch"], R["launch_factor"] = f"{at[2000][1]:.3f}", f"{at[2000][2] / at[2000][1]:.0f}"
R["ms_in"], R["ms_out"] = f"{at[2000][0]:.3f}", f"{at[2000][3]:.3f}"
R["g2_ratio"] = f"{ratio:.1f}"

# the library's call, transfers and Python included, against its CPU code
sizes = [5, 10, 20, 50, 100, 200, 500, 1000, 2000]
gpu = [best(lambda: features.nearest(every[:n], every[-n:])) for n in sizes]
cpu = [best(lambda: features.knn(features.hamming(every[:n], every[-n:])), 5) for n in sizes]
R["break_even"] = next((n for n, g, c in zip(sizes, gpu, cpu) if g < c), "none")
R["lib_gpu_ms"], R["lib_cpu_ms"], R["lib_gain"] = f"{gpu[-1]:.2f}", f"{cpu[-1]:.0f}", f"{cpu[-1] / gpu[-1]:.0f}"
R["ham_cpu_ms"] = f"{best(lambda: features.hamming(every[:2000], every[-2000:]), 5):.1f}"

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].plot(ns, by_n[:, 2], "o-", c=C[0])
ax[0].plot([2000, 20000], [t2[2], t20[2]], "s--", c=C[1])
ax[0].annotate("more threads:\nn descriptors against 2000", (300, at[1000][2]), (1.2, 0.5), color=C[0])
ax[0].annotate("longer threads:\n2000 against m", (20000, t20[2]), (150, t20[2] * 0.75), color=C[1])
ax[0].set(xscale="log", yscale="log", xlabel="n or m", ylabel="time of the kernel (ms)", ylim=(0.1, 6))
ax[1].plot(sizes, cpu, "s--", c=REF)
ax[1].plot(sizes, gpu, "o-", c=C[0])
ax[1].annotate("CPU, compiled", (200, cpu[5]), (25, cpu[5] * 4), color=REF)
ax[1].annotate("CUDA, with the copies", (500, gpu[6]), (60, gpu[6] / 3), color=C[0])
ax[1].set(xscale="log", yscale="log", xlabel="descriptors in each image", ylabel="two nearest for each (ms)")
fig.tight_layout()
R.fig(fig, "fig-gpu-size")

# double against float
for n, key in ((1000, "few"), (1000000, "many")):
    f, d = (min(g(n, 5000) for _ in range(REPS)) for g in (S.lib.spin_float, S.lib.spin_double))
    R[f"double_{key}"] = f"{d / f:.0f}"

# ---------------- G3: a sum that repeats ----------------
prob, s0 = ba.read_bal(Path(os.environ["SLAM_EXTRA"]) / "bal/problem-21-11315-pre.txt.bz2")
x = np.square(prob.residual(s0)).astype(np.float32).ravel()
shift = max(0, math.ceil(math.log2(float(x.max()) * len(x))) - 30)      # a power of two, so scaling rounds nothing
y = np.ldexp(x, -shift).astype(np.float32)
assert np.array_equal(np.ldexp(y, shift), x)
exact = math.fsum(x.tolist())
runs = 20 if SMOKE else 100
fixed = [S.sum_fixed(y) * 2.0 ** shift for _ in range(runs)]
flt = np.array([S.sum_float(x) for _ in range(runs)])
bound = len(x) * 2.0 ** (shift - 33)
R.check("G3 the fixed-point sum repeats and is exact to its unit", len(set(fixed)) == 1 and abs(fixed[0] - exact) <= bound,
        f"{len(x)} terms, sum {exact:.6g}: {len(set(fixed))} result(s) in {runs} runs, error {abs(fixed[0] - exact):.1e}, "
        f"at most {bound:.1e}; in float {len(set(flt))} results, worst error {np.abs(flt - exact).max():.1e}")
R["g3_terms"], R["g3_runs"], R["g3_sum"] = len(x), runs, f"{exact:.0f}"
R["g3_float_results"], R["g3_float_worst"] = len(set(flt)), f"{np.abs(flt - exact).max():.1f}"
R["g3_float_rel"], R["g3_fixed_err"] = f"{np.abs(flt - exact).max() / exact:.0e}", f"{abs(fixed[0] - exact):.0e}"

fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.plot(np.arange(runs), flt - exact, "o", ms=3, c=C[1])
ax.plot(np.arange(runs), np.array(fixed) - exact, "-", c=C[0])
ax.annotate("fixed point", (runs * 0.02, 0), (0, 6), textcoords="offset points", color=C[0])
ax.annotate("float, one addition per thread", (runs * 0.02, np.median(flt - exact)), (0, 14), textcoords="offset points", color=C[1])
ax.set(xlabel="run", ylabel="error of the sum (px²)")
R.fig(fig, "fig-gpu-sum")

# ---------------- G4: the write that nobody reports ----------------
src = (HERE / "scratch.cu").read_text()
guard = "if (i < n) out[i] = 100"
assert src.count(guard) == 1
# a distribution's own copy can lack its injection library, so take the first that starts
tools = [t for t in ["compute-sanitizer", *sorted(map(str, Path("/usr/local").glob("cuda*/bin/compute-sanitizer")))]
         if shutil.which(t) and "ERROR SUMMARY" in subprocess.run([t, "true"], capture_output=True, text=True).stdout]
assert tools, "no working compute-sanitizer"
found, silent = {}, None
for name, text in (("with", src), ("without", src.replace(guard, "out[i] = 100"))):
    d = Path(tmp.name) / name
    d.mkdir()
    (d / "k.cu").write_text(text)
    (d / "call.py").write_text("import ctypes, numpy as np\nL = ctypes.CDLL('./k.so')\no = np.zeros(10, np.int32)\n"
                               "L.who(10, 4, o.ctypes.data_as(ctypes.c_void_p))\nprint(*o)\n")
    subprocess.run(["nvcc", "-shared", "-O3", "-arch=native", "-Xcompiler=-fPIC", "k.cu", "-o", "k.so"], cwd=d, check=True)
    plain = subprocess.run([sys.executable, "call.py"], cwd=d, capture_output=True, text=True)
    silent = plain.returncode == 0 and not plain.stderr and plain.stdout.split() == "0 1 2 3 100 101 102 103 200 201".split()
    out = subprocess.run([tools[0], "--tool", "memcheck", sys.executable, "call.py"], cwd=d, capture_output=True, text=True)
    out = out.stdout + out.stderr
    assert "ERROR SUMMARY" in out, out[-800:]
    found[name] = re.findall(r"Invalid __global__ write of size 4 bytes.*?by thread \((\d+),0,0\) in block \((\d+),0,0\)", out, re.S)
R.check("G4 the memory checker names the two threads that write past the end",
        found["with"] == [] and sorted(found["without"]) == [("2", "2"), ("3", "2")],
        f"(thread, block) reported: with the bounds check {found['with']}, without {sorted(found['without'])}")
R["g4_silent"] = "yes" if silent else "no"
R.write()
