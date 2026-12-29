"""Chapter 37 lab: a CUDA kernel on real descriptors, what its time depends on, and sums that repeat.

Needs an NVIDIA card, nvcc and compute-sanitizer. The kernels are those of scratch.cu and slamfoundry/_native/features_cuda.cu.
Unlike the other chapters this one runs slamfoundry's compiled code: it is the subject, and the CPU side of a comparison has to
be the fastest there is.

Criteria, written before the first run of this file (2026-12-24). The kernels had been tried on random descriptors before,
which gave the spread used in G2; no run on the data below had been made with scratch.cu.
  G1 the two nearest descriptors for every ORB descriptor of 20 pairs of consecutive KITTI 00 images (frames 0, 10, ...,
     190 and the next one): the distances equal those of OpenCV's brute-force matcher and the indices those of slamfoundry's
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
  G5 ten pairs of consecutive KITTI 00 scans (3000, 3015, ..., 3135 and the next one; no scan of this range was used while
     the kernel was written) matched by grid.match, on the CPU and on the card: the same pose, covariance and score, bit
     for bit. The scores are integers on the card and exact sums on the CPU, so there is nothing to round
  G6 (added on 2026-12-24 with the kernels for maps and bundle adjustment, before its first run here; both had passed the
     same comparison on other scans and on this BAL problem) maps.build on scans 3000 to 3009 of KITTI 00 with voxels of
     0.2 and 0.8 m: the same keys and log-odds bit for bit. ba.solve, 10 iterations on BAL 21-11315: every cost within 1e-9
     of the CPU's, relative, the limit in tests/test_native_ba.py, and the same bits in two runs on the card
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

os.environ["SLAMFOUNDRY_NATIVE"], os.environ["SLAMFOUNDRY_CUDA"] = "1", "1"
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"        # the CPU side is one core throughout
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import C, REF, SMOKE, Results, plt
import cv2
import numpy as np
from slamfoundry import _native, ba, datasets, features, grid, maps, vo

assert all(_native.cuda(k) and _native.load(k) for k in ("features", "grid", "maps", "ba")), "build the kernels: python setup.py build_ext --inplace"
features._CUDA_MIN = 0, 0          # this chapter measures the card at every size; by default the library leaves small matching to the processor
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
(Path(tmp.name) / "card.cpp").write_text("""#include <cuda_runtime.h>
#include <cstdio>
int main() {
    int sm, ratio;
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
    cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, 0);
    printf("%d %d", sm, ratio);
}""")
subprocess.run(["nvcc", "card.cpp", "-o", "card"], cwd=tmp.name, check=True)
sm, perf = map(int, subprocess.run(["./card"], cwd=tmp.name, capture_output=True, text=True, check=True).stdout.split())
R["sm"], R["resident"], R["spec_ratio"] = sm, sm * 2048, perf        # 2048 threads per SM: programming guide, table 36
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
for _ in range(20 * REPS):      # an idle card runs at a low clock, which made the first size measured look slow
    features.nearest(every[:2000], every[-2000:])
gpu = [best(lambda: features.nearest(every[:n], every[-n:])) for n in sizes]
cpu = [best(lambda: features.knn(features.hamming(every[:n], every[-n:])), 5) for n in sizes]
R["break_even"] = next((n for i, n in enumerate(sizes) if all(g < c for g, c in zip(gpu[i:], cpu[i:]))), "none")      # and at every larger size
R["lib_gpu_ms"], R["lib_cpu_ms"], R["lib_gain"] = f"{gpu[-1]:.2f}", f"{cpu[-1]:.0f}", f"{cpu[-1] / gpu[-1]:.0f}"
R["ham_cpu_ms"] = f"{best(lambda: features.hamming(every[:2000], every[-2000:]), 5):.1f}"

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].plot(ns, by_n[:, 2], "o-", c=C[0])
longer = [1, 2000, 20000], [t1[2], t2[2], t20[2]]
ax[0].plot(*longer, "s", c=C[1])
ax[0].plot(np.geomspace(1, 20000), np.interp(np.geomspace(1, 20000), *longer), "--", c=C[1])      # straight between the measured points, on plain axes
ax[0].annotate("more threads:\nn descriptors against 2000", (300, at[1000][2]), (1.2, 0.5), color=C[0])
ax[0].annotate("longer threads:\n2000 against m", (20000, t20[2]), (60, t20[2] * 0.75), color=C[1])
ax[0].set(xscale="log", yscale="log", xlabel="n or m", ylabel="time of the kernel (ms)", ylim=(min(t1[2], by_n[0, 2]) / 2, 6))
ax[1].plot(sizes, cpu, "s--", c=REF)
ax[1].plot(sizes, gpu, "o-", c=C[0])
ax[1].annotate("CPU, compiled", (200, cpu[5]), (25, cpu[5] * 4), color=REF)
ax[1].annotate("CUDA, with the copies", (500, gpu[6]), (130, 0.011), color=C[0])
ax[1].set(xscale="log", yscale="log", xlabel="descriptors in each image", ylabel="two nearest for each (ms)")
fig.tight_layout()
R.fig(fig, "fig-gpu-size")

# by hand in the text: what one comparison costs one thread, and one core
R["ns_thread"] = f"{1e6 * (at[1][2] - t1[2]) / 2000:.0f}"
R["ns_core"] = f"{1e6 * float(R.values['ham_cpu_ms']) / 4e6:.1f}"

R["ns_step"] = f"{1e6 * min(S.lib.spin_float(1, 50000) for _ in range(REPS)) / 50000:.0f}"      # a multiplication and an addition
R["lib_gain_least"] = f"{float(R.values['ham_cpu_ms']) / gpu[-1]:.0f}"     # against a CPU loop that only computes the distances

# the first call of a process, which starts CUDA and loads the kernel
first = subprocess.run([sys.executable, "-c", "import time, numpy as np\nfrom slamfoundry import features\nd = np.zeros((2, 32), np.uint8)\n"
                        "t = time.perf_counter(); features.nearest(d, d); print(time.perf_counter() - t)"],
                       capture_output=True, text=True, check=True, cwd=HERE.parents[1])
R["first_s"] = f"{float(first.stdout):.1f}"

# double against float
for n, key in ((1000, "few"), (1000000, "many")):
    f, d = (min(g(n, 5000) for _ in range(REPS)) for g in (S.lib.spin_float, S.lib.spin_double))
    R[f"double_{key}"] = f"{d / f:.0f}"
R["card_flops"] = f"{2e-6 * n * 5000 / d:.0f}"                          # 1e9 double operations a second, two per step of the loop
# the same for NumPy's matrix product on one core: with the code its OpenBLAS chooses here, and with the code for AVX2
for key, kind in (("as_is", None), ("best", "Haswell")):
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_CORETYPE"} | ({"OPENBLAS_CORETYPE": kind} if kind else {})
    t = subprocess.run([sys.executable, "-c", "import timeit, numpy as np; A = np.random.default_rng(0).normal(size=(500, 500))\n"
                        "print(min(timeit.repeat(lambda: A @ A, number=1, repeat=30)))"], env=env, capture_output=True, text=True, check=True)
    R[f"core_{key}"] = f"{2e-9 * 500 ** 3 / float(t.stdout):.0f}"

# ---------------- G5: a whole job ----------------
scans = [(grid.thin(grid.scan_2d(datasets.kitti_velodyne(i))[0], 0.1), grid.thin(grid.scan_2d(datasets.kitti_velodyne(i + 1))[0], 0.25))
         for i in range(3000, 3030 if SMOKE else 3150, 15)]


def matches():
    return [grid.match(ref, Q, np.zeros(3)) for ref, Q in scans]


card, card_ms = matches(), best(matches, 5) / len(scans)
_native._cuda = False
spent, two = [0.0], grid._two_level


def clocked(*a):
    t0 = time.perf_counter()
    out = two(*a)
    spent[0] += time.perf_counter() - t0
    return out


grid._two_level = clocked
shares = []
for _ in range(6):
    spent[0], t0 = 0.0, time.perf_counter()
    host = matches()
    shares.append((1e3 * (time.perf_counter() - t0) / len(scans), 1e3 * spent[0] / len(scans)))
grid._two_level, _native._cuda = two, True
cpu_ms, search_ms = min(shares[1:])
same = [np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2]["score"] == b[2]["score"] for a, b in zip(card, host)]
R.check("G5 a whole scan match on the card equals the CPU's bit for bit", all(same) and len(same) == len(scans),
        f"{sum(same)} of {len(same)} matches equal; {cpu_ms:.1f} ms on the CPU ({search_ms:.1f} of it the search), {card_ms:.2f} ms on the card")
R["job_cpu_ms"], R["job_search_ms"], R["job_gpu_ms"] = f"{cpu_ms:.1f}", f"{search_ms:.1f}", f"{card_ms:.1f}"
R["job_share"], R["job_ceiling"] = f"{100 * search_ms / cpu_ms:.0f}", f"{cpu_ms / (cpu_ms - search_ms):.1f}"
R["job_gain"] = f"{cpu_ms / card_ms:.0f}"

prob, s0 = ba.read_bal(Path(os.environ["SLAM_EXTRA"]) / "bal/problem-21-11315-pre.txt.bz2")

# ---------------- G6: two more whole jobs ----------------
T = datasets.kitti_poses("00")[3000:3010] @ datasets.kitti_calib("00")["T_cam0_velo"]
clouds = [datasets.kitti_velodyne(i)[:, :3].astype(float) for i in range(3000, 3010)]


def both(f, reps=5):
    """Results and best times in ms on the card and on the CPU, after one call to warm up."""
    out = []
    for _native._cuda in (True, False):
        out += [f(), best(f, reps)]
    _native._cuda = True
    return out


ok, says = True, []
for v, key in ((0.2, "fine"), (0.8, "coarse")):
    a, ta, b, tb = both(lambda: maps.build(T, clouds, v, 3.0, 50.0))
    ok &= a.keys.tobytes() == b.keys.tobytes() and a.l.tobytes() == b.l.tobytes()
    says.append(f"map of {len(a.keys)} voxels {tb:.0f} to {ta:.0f} ms")
    R[f"map_{key}_n"], R[f"map_{key}_cpu"], R[f"map_{key}_gpu"], R[f"map_{key}_gain"] = len(a.keys), f"{tb:.0f}", f"{ta:.0f}", f"{tb / ta:.1f}"
(sa, a), ta, (_, b), tb = both(lambda: ba.solve(prob, s0, max_iter=10))
sc, c = ba.solve(prob, s0, max_iter=10)
off = max(abs(i / j - 1) for i, j in zip(a["cost"], b["cost"], strict=True))
ok &= off <= 1e-9 and a == c and all(np.array_equal(i, j) for i, j in zip(sa, sc))
R["ba_cpu"], R["ba_gpu"], R["ba_gain"], R["ba_off"] = f"{tb:.0f}", f"{ta:.0f}", f"{tb / ta:.1f}", f"{off:.0e}"
R.check("G6 a map and a bundle adjustment on the card equal the CPU's", ok,
        f"{'; '.join(says)}, equal: {ok}; bundle adjustment {tb:.0f} to {ta:.0f} ms, costs within {off:.1e}")

# ---------------- G3: a sum that repeats ----------------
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
units = np.zeros(1, np.int64)
S.lib.sum_fixed(S.ptr(y), len(y), S.ptr(units))
i01, d01, _ = S.nearest(D[0], D[1])
R["ex_index_sum"], R["ex_distance_sum"], R["ex_units"] = int(i01.sum()), int(d01.sum()), f" {units[0]}"
R["g3_terms"], R["g3_runs"], R["g3_sum"] = len(x), runs, f"{exact:.0f}"
R["g3_float_results"], R["g3_float_worst"] = len(set(flt)), f"{np.abs(flt - exact).max():.1f}"
R["g3_small"] = f"{100 * np.mean(x < 0.5):.0f}"
R["g3_float_rel"], R["g3_fixed_err"] = f"{np.abs(flt - exact).max() / exact:.0e}", f"{abs(fixed[0] - exact):.0e}"

fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.plot(np.arange(runs), flt - exact, "o", ms=3, c=C[1])
ax.plot(np.arange(runs), np.array(fixed) - exact, "-", c=C[0])
ax.annotate("fixed point", (runs * 0.02, 0), (0, -16), textcoords="offset points", color=C[0])
ax.annotate("float, one addition per thread", (runs * 0.02, np.max(flt - exact)), (0, 8), textcoords="offset points", color=C[1])
ax.set(xlabel="run", ylabel="error of the sum (px²)")
R.fig(fig, "fig-gpu-sum")

# ---------------- G4: the write that nobody reports ----------------
src = (HERE / "scratch.cu").read_text()
guard = "if (i < n) out[i] = 100"
assert src.count(guard) == 1
# a distribution's own copy can lack its injection library, so take the first that starts
tools = [t for t in ["compute-sanitizer", *sorted(map(str, Path("/usr/local").glob("cuda*/bin/compute-sanitizer")))]
         if shutil.which(t) and "Unable to find" not in str(subprocess.run([t, "true"], capture_output=True))]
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
