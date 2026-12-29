"""Undefined behaviour and data races in the C++ kernels: AddressSanitizer with UndefinedBehaviorSanitizer, and ThreadSanitizer.

    python tools/sanitize.py [test files]          # Linux and GCC; taskset to choose the cores

The library and its tests are copied to a scratch folder for each of the two builds, and every kernel is compiled into that copy, never into
slamfoundry/_native of this tree. The tests that call kernels run in the copy, for ThreadSanitizer with SLAMFOUNDRY_THREADS=4. Before a clean
line counts, each sanitizer has to report a planted fault from its log files: four in a copy of registration.cpp, called in a test and in a
child process of a test, and for races one shared counter in a copy of threads.h, which every kernel with threads has to report, so that two
threads are known to have met inside it. No report is suppressed; one test of another project is not run under ThreadSanitizer (TSAN_LEFT_OUT).
What is not covered: docs/native-kernels.md, "Sanitizers".
The exit status is 0 when the planted faults were all reported, the kernels gave no report and no test failed."""
import concurrent.futures
import glob
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

import pybind11

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "slamfoundry/_native"
SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")
KERNELS = sorted(p.stem for p in NATIVE.glob("*.cpp"))
COPIED = "slamfoundry", "tests", "tools", "ros2", "docs", "examples", "pyproject.toml", "setup.py", "README.md"       # what the tests read
# bounds-strict is left out: it also checks arrays of length 1 at the end of a struct, and CPython's tuple is one, `PyObject *ob_item[1]` with
# room "for 'ob_size' elements" (cpython/tupleobject.h), so pybind11 filling a tuple of two was reported
FLAGS = {"asan": ["-fsanitize=address,undefined,float-cast-overflow", "-fsanitize-recover=all", "-D_GLIBCXX_ASSERTIONS"],
         # ThreadSanitizer of GCC 11 instruments the resolver of a function with clones, which runs before the library is relocated: the load
         # of tree, features and chol then ends in a segmentation fault. It gets the plain version of each, without AVX2 or POPCNT
         "tsan": ["-fsanitize=thread", "-Dtarget_clones(...)=__unused__"]}
PRELOAD = {"asan": ("libasan.so", "libubsan.so", "libstdc++.so.6"), "tsan": ("libtsan.so",)}
# an error, a warning, or a line with which a sanitizer itself gives up
REPORT = re.compile(r"^(?:==\d+==(?:ERROR: )?\w+Sanitizer|FATAL: \w+Sanitizer|\w+Sanitizer:DEADLYSIGNAL|\w+Sanitizer: CHECK failed"
                    r"|WARNING: ThreadSanitizer|.+?:\d+:\d+: runtime error)\b.*$", re.M)

# Tests that call a kernel, beyond tests/test_native*.py. Left out: the CUDA tests; test_cpp_example, which builds its own C++ with CMake;
# and for time covariance, first_estimates, lidar_slam, solve, stereo_inertial, system, system_history and ros_live_nodes, whose kernels
# other files call.
OTHERS = """answers_estimation answers_geometry answers_vision ba certify direct factors features grid lio maps odometry place preint
properties registration ros_node solve_report stress two_at_once""".split()
LONGEST = "two_at_once", "native_bad_input", "native_threads"                                 # started first, so that the others fill the cores
SPLIT = {"tests/test_two_at_once.py": ("lio", "registrations and not lio", "not lio and not registrations")}       # -k: each test once
# Not run under ThreadSanitizer: KISS-ICP is another project's binary with no kernel of ours in it. It gets a report from its own threads with
# only NumPy loaded beside it; ThreadSanitizer cannot see how the TBB inside it orders them, so the report is neither confirmed nor refuted
TSAN_LEFT_OUT = "tests/test_stress.py::test_kiss_icp_on_the_walk",
# Not run under either: the sanitizers of GCC 11 do not guard their own locks over a fork, so a child of a process that has had a thread can block
# for good, about 1 fork in 200 in plain Python with no kernel loaded
FORK_LEFT_OUT = "tests/test_lidar_slam.py::test_a_fork_with_searches_waiting",

# pytest shows the standard error of failed tests only, so every report has to go to a file. With AddressSanitizer loaded too, UBSan's own file
# can be set from inside the process only. Its log_path in UBSAN_OPTIONS is applied to AddressSanitizer's file at UBSan's first report, so it
# names that file: without it, every report of AddressSanitizer after a report of UBSan in the same process went to standard error
UBSAN_LOG = """import ctypes
ctypes.CDLL("libubsan.so.1").__sanitizer_set_report_path({path!r})
"""

# Faults added to a copy of registration.cpp, each a function of the module "planted", and the words of the report it must give.
FAULTS = """static int planted_overflow(int x) { return x + 1; }
static double planted_misaligned(const Reals &a) { return *reinterpret_cast<const double *>(reinterpret_cast<const char *>(a.data()) + 1); }
static double planted_read_past(const Reals &a) { return a.data()[a.size()]; }
static long long planted_cast(double x) { return static_cast<long long>(x); }
"""
BINDINGS = """
    mod.def("overflow", &planted_overflow);
    mod.def("misaligned", &planted_misaligned);
    mod.def("read_past", &planted_read_past);
    mod.def("cast", &planted_cast);
"""
PLANTED = {"overflow(2**31 - 1)": "signed integer overflow", "misaligned(np.zeros(8))": "misaligned address",
           "read_past(np.zeros(1000))": "heap-buffer-overflow", "cast(1e300)": "outside the range of representable values"}
# The faults called as tests call kernels: in the test's process, and in a child started as test_native_bad_input starts its own
PLANT_TEST = """import os, subprocess, sys
from pathlib import Path

import slamfoundry

CODE = "import numpy as np; from slamfoundry._native import planted; " + {calls!r}


def test_planted():
    if os.environ["PLANTED_IN"] == "test":
        exec(CODE, {{}})
    else:
        env = {{**os.environ, "PYTHONPATH": str(Path(slamfoundry.__file__).parents[1])}}
        subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True)
"""


def edited(path, old, new):
    """The text of `path` with `old` replaced; a plant whose place has gone is a failure, not a clean run."""
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"{path.name}: the place for a planted fault, {old!r}, is not there once; tools/sanitize.py needs to follow")
    return text.replace(old, new)


def copy_tree(scratch, name):
    out = scratch / name
    (out / "log").mkdir(parents=True)
    for x in COPIED:
        if (ROOT / x).is_dir():
            shutil.copytree(ROOT / x, out / x, ignore=shutil.ignore_patterns("*.so", "*.pyd", "__pycache__"))
        elif (ROOT / x).exists():
            shutil.copy(ROOT / x, out / x)
    return out


def compile_one(kind, source, out):
    """source, a .cpp in the _native of copy `out`, into the module next to it."""
    # flatten asks to inline every call: with a sanitizer's checks in each, one function of tsdf.cpp took over 5 minutes to compile, not 12 s
    cmd = ["g++", "-shared", "-fPIC", "-std=c++17", "-O1", "-g1", "-Dflatten=__unused__", "-fno-omit-frame-pointer", "-ffp-contract=off",
           "-fvisibility=hidden", "-pthread", *FLAGS[kind], f"-I{pybind11.get_include()}", f"-I{sysconfig.get_path('include')}",
           str(source), "-o", str(source.parent / (source.stem + SUFFIX))]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or r.stderr:                                      # a warning is a finding as well
        raise SystemExit(f"{' '.join(cmd)}\n{r.stderr}")


def build(kind, out, kernels, pool):
    for f in [pool.submit(compile_one, kind, out / "slamfoundry/_native" / f"{k}.cpp", out) for k in kernels]:
        f.result()


def environment(kind, out):
    env = {k: v for k, v in os.environ.items() if k not in ("SLAMFOUNDRY_NATIVE", "SLAMFOUNDRY_CUDA", "SLAMFOUNDRY_THREADS")}
    libraries = [subprocess.run(["g++", f"-print-file-name={x}"], capture_output=True, text=True, check=True).stdout.strip() for x in PRELOAD[kind]]
    env.update(PYTHONPATH=str(out), LD_PRELOAD=" ".join(libraries), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
               # leaks: CPython keeps memory to its end. The 8 GB: what tests/test_native_bad_input.py sets as a limit of the process, which it
               # cannot under AddressSanitizer, so that a wild size is a MemoryError and not 100 GB being filled
               ASAN_OPTIONS=f"detect_leaks=0:halt_on_error=0:allocator_may_return_null=1:max_allocation_size_mb=8192:"
                            f"detect_stack_use_after_return=1:log_path={out}/log/asan",
               UBSAN_OPTIONS=f"print_stacktrace=1:log_path={out}/log/asan",
               # ThreadSanitizer of GCC 11 ends a child that starts threads after a fork, which tests/test_native_threads.py does on purpose
               TSAN_OPTIONS=f"halt_on_error=0:die_after_fork=0:second_deadlock_stack=1:log_path={out}/log/tsan")
    if kind == "tsan":
        env["SLAMFOUNDRY_THREADS"] = "4"
    return env


def run(kind, out, args, timeout=1500, **more):
    """A Python process in copy `out` under the sanitizer. ThreadSanitizer of GCC 11 cannot place its memory where addresses are random, so
    setarch fixes them; the sanitizer is preloaded after it, or it would be loaded into setarch itself and end there."""
    env = {**environment(kind, out), **more}
    fixed = ["setarch", platform.machine(), "-R"] if kind == "tsan" else []
    fixed += ["env", f"LD_PRELOAD={env.pop('LD_PRELOAD')}"]
    try:
        return subprocess.run([*fixed, sys.executable, *args], cwd=out, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(e.cmd, -9, "", f"no end after {timeout} s")


def reports(out, stderr=""):
    """{(kernel, first line without addresses): report} from the log files of copy `out`, and from stderr."""
    found = {}
    for text in [Path(p).read_text(errors="replace") for p in sorted(glob.glob(f"{out}/log/*"))] + [stderr]:
        starts = [m.start() for m in REPORT.finditer(text)] + [len(text)]
        for a, b in zip(starts, starts[1:]):
            body = text[a:b]
            names = re.findall(r"/(\w+)\.cpython-[\w-]+\.so|/(\w+)\.cpp:\d+", body)
            names = [x or y for x, y in names if (x or y) in [*KERNELS, "planted"]]
            where = re.search(r"/\w+\.(?:cpp|h):\d+", body)
            key = re.sub(r"0x[0-9a-f]+|==\d+==|pid=\d+", "", body.splitlines()[0]) + (where.group() if where else "")
            found.setdefault((names[0] if names else "elsewhere", key), body)          # one line of threads.h serves every kernel
    return found


def clear_logs(out):
    shutil.rmtree(out / "log")
    (out / "log").mkdir()


def plant_memory(out):
    native = out / "slamfoundry/_native"
    (native / "planted.cpp").write_text(edited(native / "registration.cpp", "PYBIND11_MODULE(registration, mod) {",
                                               FAULTS + "PYBIND11_MODULE(planted, mod) {" + BINDINGS))
    compile_one("asan", native / "planted.cpp", out)
    (out / "tests/test_planted_fault.py").write_text(PLANT_TEST.format(calls="; ".join(f"planted.{c}" for c in PLANTED)))
    missing = []
    for where in ("test", "child"):
        clear_logs(out)
        r = run("asan", out, ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_planted_fault.py"], PLANTED_IN=where)
        bodies = [body for (kernel, _), body in reports(out).items() if kernel == "planted"]
        missing += [f"{call} in a {where}: no report of '{words}' in the logs\n{r.stdout[-1500:]}{r.stderr[-1500:]}"
                    for call, words in PLANTED.items() if not any(words in body for body in bodies)]
    clear_logs(out)
    print(f"planted  asan+ubsan: {2 * len(PLANTED) - len(missing)} of {2 * len(PLANTED)} reported (signed overflow, misaligned read, read past the "
          "end, cast out of range; each in a test and in a child of a test)", flush=True)
    return missing


def includes(name, seen=None):
    """The headers of _native that file `name` includes, directly or through another."""
    seen = set() if seen is None else seen
    for h in re.findall(r'^#include "([^"]+)"', (NATIVE / name).read_text(), re.M):
        h = os.path.normpath(os.path.join(os.path.dirname(name), h))
        if not (NATIVE / h).exists():
            h = os.path.basename(h)
        if h not in seen:
            seen.add(h)
            includes(h, seen)
    return seen


def plant_race(out, pool):
    """A counter that every chunk of threads.h writes: each kernel with threads has to report it, or two threads never met in it."""
    threads = out / "slamfoundry/_native/threads.h"
    threads.write_text(edited(threads, "const auto part = [&](int64_t c) {", "static int64_t planted; const auto part = [&](int64_t c) { planted += c;"))
    threaded = [k for k in KERNELS if "threads::Team" in "".join((NATIVE / f).read_text() for f in [f"{k}.cpp", *includes(f"{k}.cpp")])]
    build("tsan", out, threaded, pool)
    code = ("import sys; sys.path.insert(0, 'tests'); import test_native_threads as t\n"
            "for _ in range(3): t.answers(), t.tsdf_answers(), t.maps_answers(), t.ba_answers()")
    r = run("tsan", out, ["-c", code])
    seen = {kernel for (kernel, _), body in reports(out).items() if "data race" in body} & set(threaded)
    print(f"planted  tsan: two threads seen racing in {', '.join(sorted(seen))}: {len(seen)} of {len(threaded)} kernels with threads", flush=True)
    return [f"planted race not reported in {k}\n{r.stderr[-1500:]}" for k in threaded if k not in seen]


def timed(kind, out, args):
    start = time.time()
    return run(kind, out, args), time.time() - start


def main(files):
    start = time.time()
    scratch = Path(tempfile.mkdtemp(prefix="sanitize-"))
    cores = len(os.sched_getaffinity(0))
    if not files:
        files = [*sorted(f"tests/{p.name}" for p in (ROOT / "tests").glob("test_native*.py")), *(f"tests/test_{n}.py" for n in OTHERS)]
        files.sort(key=lambda f: LONGEST.index(Path(f).stem[5:]) if Path(f).stem[5:] in LONGEST else len(LONGEST))
    builds, pool = concurrent.futures.ThreadPoolExecutor(min(cores, 4)), concurrent.futures.ThreadPoolExecutor(cores)

    trees = {kind: copy_tree(scratch, kind) for kind in FLAGS}
    for kind, out in trees.items():
        build(kind, out, KERNELS, builds)
    (trees["asan"] / "sitecustomize.py").write_text(UBSAN_LOG.format(path=str(trees["asan"] / "log/ubsan").encode()))
    for kind, out in trees.items():
        r = run(kind, out, ["-c", f"from slamfoundry import _native\nfor k in {KERNELS}: print(_native.load(k).__file__)"])
        if r.stdout.split() != [str(out / "slamfoundry/_native" / (k + SUFFIX)) for k in KERNELS]:
            print(f"FAIL: the kernels did not load from {out}\n{r.stdout}{r.stderr[-3000:]}")
            return 1
    failed = plant_memory(trees["asan"]) + plant_race(copy_tree(scratch, "tsan-planted"), builds)
    if failed:
        print("\n".join(failed), f"\nFAIL: a planted fault was not reported, so no clean line would mean anything. Kept: {scratch}")
        return 1

    mine = {"asan": files, "tsan": [f for f in files if not f.endswith("test_native_bad_input.py")]}    # one call at a time, and its limit
    jobs = {}                                                                                            # on memory leaves no room for tsan
    for f in files:                                                          # both builds from one queue, so that no core waits for the other
        for kind, out in trees.items():
            left_out = [x for name in FORK_LEFT_OUT + (TSAN_LEFT_OUT if kind == "tsan" else ()) for x in ("--deselect", name)]
            for only in SPLIT.get(f, (None,)) if f in mine[kind] else ():
                args = ["-m", "pytest", "-q", "-p", "no:cacheprovider", f, *left_out, *(["-k", only] if only else [])]
                jobs[pool.submit(timed, kind, out, args)] = kind, f, only
    counts = {kind: {"passed": 0, "skipped": 0, "failed": 0} for kind in trees}
    stderr = dict.fromkeys(trees, "")
    for job in concurrent.futures.as_completed(jobs):
        (r, seconds), (kind, f, only) = job.result(), jobs[job]
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        here = {what: int(n) for n, what in re.findall(r"(\d+) (passed|skipped|failed|error)", tail)}
        bad = here.get("failed", 0) + here.get("error", 0) or int(r.returncode != 0)           # a process that ended without a word: one
        counts[kind] = {"passed": counts[kind]["passed"] + here.get("passed", 0), "skipped": counts[kind]["skipped"] + here.get("skipped", 0),
                        "failed": counts[kind]["failed"] + bad}
        stderr[kind] += r.stderr
        print(f"  {kind} {seconds:4.0f} s  {f}{f' -k {only!r}' if only else ''}: {tail}", file=sys.stderr, flush=True)
        if r.returncode:
            kept = scratch / f"{kind}-{Path(f).stem}{'-' + only.replace(' ', '_') if only else ''}.txt"
            kept.write_text(r.stdout + r.stderr)
            print(f"{kind}: {f} ended with {r.returncode}: {tail}   (output in {kept})", flush=True)
    found = {kind: reports(out, stderr[kind]) for kind, out in trees.items()}
    ran = {kind: (len(mine[kind]), counts[kind]) for kind in trees}

    print(f"\n{'kernel':14s}{'asan+ubsan':>12s}{'tsan':>8s}   (distinct reports)")
    for k in [*KERNELS, "elsewhere"]:
        n = [sum(kernel == k for kernel, _ in found[kind]) for kind in FLAGS]
        print(f"{k:14s}{n[0]:12d}{n[1]:8d}")
    for kind, (n, c) in ran.items():
        print(f"tests  {kind}: {c['passed']} passed, {c['skipped']} skipped, {c['failed']} failed, {n} files")
    for kind in FLAGS:
        for (_, key), body in list(found[kind].items())[:20]:
            print(f"\n---------- {kind}: {key}\n{body[:2500]}")
    clean = not any(found.values()) and not any(c["failed"] for _, c in ran.values())
    print(f"\n{'PASS' if clean else 'FAIL'} in {time.time() - start:.0f} s" + ("" if clean else f"; kept: {scratch}"))
    if clean:
        shutil.rmtree(scratch)
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
