"""Where the time of the two SLAM systems goes as the map grows: the share of the back end (loop search, pose graph, bundle adjustment).
A faster back end, such as an incremental solver or a sparse factorisation on a graphics card, can speed a run up by at most
1 / (1 - share) of what it replaces.

usage: python tools/where_time_goes.py [--smoke | --frames N] [--no-record]      one core, nothing else running
       python tools/where_time_goes.py --per-frame DIR [--only PIPELINE:SEQUENCE ...] [--frames N] [--cuda] [--smoke]
       python tools/where_time_goes.py --answers DIR

LidarSLAM on KITTI 00, KeyframeSLAM on EuRoC MH_01, each in one process and one thread. LidarSLAM solves its graph only when poses are
asked for, so the run asks after every new loop, as a user who wants corrected poses on the way would; the searches that asking makes
early are not counted. Times count only at a load of at most 4: above it the script refuses to start, unless --smoke, and records nothing.

The smoke test, --smoke (600 frames), fixed before the first run: the times of KeyframeSLAM's mapping and loop closing equal those that
the library measures itself (KeyframeSLAM.timing) within 5 %; bundle adjustment is called as often as ba_stats has rows; the parts sum
to the time of all steps within 2 %.

--per-frame: every frame of a run on its own, for lio.Odometry, LidarSLAM, KeyframeSLAM and StereoInertial (the runs of
tools/benchmark.py), each in a process of its own: per stage the thread's CPU time, the time on the clock and the bytes asked from the
heap (a counter preloaded before malloc; Python's small objects, in arenas of its own, are not seen), the peak memory of the run, the
iterations of the solvers and the run's ATE and RPE. The CPU time holds on a machine with other work on it, up to the speed that the core runs at then; the time on
the clock does not. --cuda runs with SLAMFOUNDRY_CUDA=1 under nsys and takes from its trace the bytes to and from the card, the time of
the copies and kernels, and the time the host spends in calls that wait. --answers reads DIR and says what an ideal incremental solver
(the solver's stages cost nothing), an ideal second thread (the back end costs the tracking nothing) and an ideal GPU-resident pipeline
(every stage that works on arrays costs nothing, and no copy) would leave, against the period of the sensor. All three are bounds.

The smoke test of --per-frame, --smoke, fixed before the first run:
  1. a planted stage that sleeps 50 ms shows 50 +- 2 ms on the clock and under 2 ms of CPU; one that computes for 20 ms of CPU shows
     20 +- 1 ms; one that makes an array of 100 000 000 bytes shows 100.0 +- 0.1 MB, the others under 0.1 MB, and the peak grows by
     100 +- 5 MB
  2. 100 frames of each pipeline: the poses are those of a run without meters, bit for bit; the stages hold at least 90 % of the CPU time
     of the frames; that time is within 2 % of what getrusage says of the thread
  3. with --cuda: of features_cuda.nearest on 1000 and 5000 descriptors the trace shows 192 000 bytes to the card and 16 000 from it,
     32 bytes a descriptor there and two 8-byte answers for each of the first back"""
import argparse
import ctypes
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "SLAMFOUNDRY_THREADS")})
os.environ["SLAMFOUNDRY_CUDA"] = "1" if "--cuda" in sys.argv else "0"

import numpy as np                                                       # noqa: E402

import benchmark as b                                                    # noqa: E402
import compare_others as others                                          # noqa: E402

BINS = 5


# The counter of --per-frame: every call that asks the heap for memory adds what it asks for, and is passed on to glibc.
ALLOC_C = r"""
#include <errno.h>
#include <stdatomic.h>
#include <stddef.h>
extern void *__libc_malloc(size_t), *__libc_calloc(size_t, size_t), *__libc_realloc(void *, size_t), *__libc_memalign(size_t, size_t);
static atomic_ullong asked;
unsigned long long alloc_bytes(void) { return atomic_load_explicit(&asked, memory_order_relaxed); }
static void add(size_t n) { atomic_fetch_add_explicit(&asked, n, memory_order_relaxed); }
void *malloc(size_t n) { add(n); return __libc_malloc(n); }
void *calloc(size_t n, size_t m) { add(n * m); return __libc_calloc(n, m); }
void *realloc(void *p, size_t n) { add(n); return __libc_realloc(p, n); }
void *memalign(size_t a, size_t n) { add(n); return __libc_memalign(a, n); }
void *aligned_alloc(size_t a, size_t n) { add(n); return __libc_memalign(a, n); }
int posix_memalign(void **p, size_t a, size_t n) {
    if (a % sizeof(void *) || !a || (a & (a - 1))) return EINVAL;
    add(n);
    void *q = __libc_memalign(a, n);
    if (!q && n) return ENOMEM;
    *p = q;
    return 0;
}
"""


def alloc_counter():
    """The function that says how many bytes the process has asked for, None without the preloaded counter."""
    f = getattr(ctypes.CDLL(None), "alloc_bytes", None)
    if f:
        f.restype = ctypes.c_ulonglong
    return f


class Clock:
    """Time of each named part without the named parts it calls; with `meter`, also what that reads (CPU seconds and bytes), the same way."""

    def __init__(self, meter=None):
        self.part, self.calls, self.stack, self.asking = defaultdict(float), Counter(), [], False
        self.meter, self.more, self.opaque, self.closed = meter or (lambda: 0.0), defaultdict(float), set(), 0

    def wrap(self, owner, name, part):
        f = getattr(owner, name)

        def timed(*args, **kw):
            if self.closed:                                              # inside a part that is not split
                return f(*args, **kw)
            label = "asked early" if self.asking and part == "loop search" else part
            shut = label == "asked early" or label in self.opaque
            self.closed += shut
            self.stack.append([0.0, 0.0])
            m, t = self.meter(), time.perf_counter()
            try:
                return f(*args, **kw)
            finally:
                took, grew = time.perf_counter() - t, self.meter() - m
                below, under = self.stack.pop()
                self.closed -= shut
                self.part[label] += took - below
                self.more[label] = self.more[label] + grew - under           # a new array: snapshots keep the old one
                self.calls[label] += 1
                if self.stack:
                    self.stack[-1][0] += took
                    self.stack[-1][1] += grew
        setattr(owner, name, timed)


def system_of(s):
    """The system inside benchmark.build's step: the one name its lambda closes over."""
    return dict(zip(s["step"].__code__.co_freevars, (c.cell_contents for c in s["step"].__closure__)))["slam"]


def lidar(n):
    from slamfoundry import lidar_slam
    clock, s = Clock(), b.build("lidar_slam", "kitti_00", n)
    slam = system_of(s)
    clock.wrap(slam.odometry, "step", "odometry")
    clock.wrap(slam, "_search", "loop search")
    clock.wrap(slam, "step", "keyframes")
    clock.wrap(slam, "solve", "pose graph")
    after, total, loops = [], 0.0, 0
    for k in range(len(s["stamps"])):
        P = s["load"](k)
        t = time.perf_counter()
        slam.step(P)
        total += time.perf_counter() - t
        found = slam._ahead[2] if slam._ahead else len(slam.loops)      # without the loops of an early search
        if found > loops:
            clock.asking, before = True, clock.part["pose graph"]
            slam.solve()
            clock.asking = False
            total += clock.part["pose graph"] - before
            loops = found
        after.append(dict(clock.part))
    return clock, after, total, ["odometry", "keyframes", "loop search", "pose graph"], f"{loops} loops, {len(slam.key)} keyframes"


def stereo(n):
    from slamfoundry import ba, system
    clock, s = Clock(), b.build("keyframe_slam", "MH_01_easy", n)
    slam = system_of(s)
    clock.wrap(slam, "step", "tracking")
    clock.wrap(slam, "_new_keyframe", "rest of mapping")
    clock.wrap(slam, "_loop", "loop detection")
    clock.wrap(slam, "close", "loop correction")
    clock.wrap(system, "correct_loop", "pose graph")
    clock.wrap(ba, "local_ba", "local bundle adjustment")
    after, total = [], 0.0
    for k in range(len(s["stamps"])):
        images = s["load"](k)
        t = time.perf_counter()
        slam.step(*images)
        total += time.perf_counter() - t
        after.append(dict(clock.part))
    mapping = sum(clock.part[x] for x in ("rest of mapping", "local bundle adjustment"))
    loop = sum(clock.part[x] for x in ("loop detection", "loop correction", "pose graph"))
    clock.against = mapping / slam.timing["mapping"], loop / slam.timing["loop"], clock.calls["local bundle adjustment"], len(slam.ba_stats)
    parts = ["tracking", "rest of mapping", "local bundle adjustment", "loop detection", "loop correction", "pose graph"]
    return clock, after, total, parts, f"{len(slam.loops)} loops, {len(slam.kfT)} keyframes"


# ---------- every frame on its own ----------

RUNS = "lio:kitti_00", "lidar_slam:kitti_00", "keyframe_slam:kitti_00", "keyframe_slam:MH_01_easy", "stereo_inertial:V1_01_easy", "stereo_inertial:MH_01_easy"
SHORT = "lio:kitti_00", "lidar_slam:kitti_00", "keyframe_slam:kitti_00", "stereo_inertial:V1_01_easy"
# the stages that an ideal incremental solver, an ideal second thread and an ideal GPU-resident pipeline would take out of the frame
SOLVER = {"pose graph", "window solve"}
BACK = {"lio": {"map update"},
        "lidar_slam": {"keyframes", "scan context", "loop search", "loop clouds", "loop registration", "pose graph"},
        "keyframe_slam": {"descriptors", "covisibility", "bow", "culling", "local BA", "loop detection", "loop correction", "pose graph"},
        "stereo_inertial": {"window, rest", "window solve", "marginalise"}}
ARRAYS = {"thin", "register", "weak directions", "map update", "scan context", "loop search", "loop clouds", "loop registration", "features",
          "track", "relocalise", "stereo", "descriptors", "bow", "local BA", "loop detection", "rectify", "tracker", "row offset", "window solve",
          "marginalise"}
SEARCHED = "asked early"                                                 # not a part of the frame


def meters(pipeline, clock):
    """Wrap the stages of a pipeline and note the iterations of its solvers. Returns {solver: [iterations of each call]}."""
    from slamfoundry import lidar_slam, system
    from slamfoundry.estimation import _vio_live, _vio_tracker, _vio_window, ba, lio
    from slamfoundry.frontend import place, registration, vo
    from slamfoundry.optim import opt, robust
    iterations = defaultdict(list)

    def note(owner, name, label, of):
        f = getattr(owner, name)

        def noted(*args, **kw):
            out = f(*args, **kw)
            iterations[label].append(int(of(args, out)))
            return out
        setattr(owner, name, noted)
    steps = lambda h: len(h["cost"]) - 1
    note(opt, "solve", "pose graph (opt.solve)", lambda a, out: steps(out[1]))
    note(robust, "gnc", "pose graph (robust.gnc), reweightings", lambda a, out: len(out[2]["cost"]))   # 0: every loop was kept at once
    note(lio, "scan_to_map", "scan to map", lambda a, out: out[1]["iterations"])
    note(registration, "register", "registration of local maps", lambda a, out: out[1]["iterations"])
    note(ba, "local_ba", "local bundle adjustment", lambda a, out: out[3])
    note(_vio_window.Window, "optimize", "window", lambda a, out: a[0].iters)

    scan = [(lio, "keep_first_per_voxel", "thin"), (lio, "keep_central_per_voxel", "thin"), (lio, "scan_to_map", "register"),
            (lio, "weak_directions", "weak directions"), (lio.LocalMap, "add", "map update")]
    wraps = {"lio": scan,
             "lidar_slam": scan + [(place, "scan_context", "scan context"), (lidar_slam.LidarSLAM, "_search", "loop search"),
                                   (lidar_slam.LidarSLAM, "_cloud", "loop clouds"), (lidar_slam.LidarSLAM, "_register", "loop registration"),
                                   (lidar_slam.LidarSLAM, "solve", "pose graph"), (lidar_slam.LidarSLAM, "step", "keyframes"),
                                   (lio.Odometry, "step", "odometry, rest")],
             "keyframe_slam": [(vo, "orb_features", "features"), (vo, "track", "track"), (vo, "project_world", "track"),
                               (system.KeyframeSLAM, "relocalise", "relocalise"), (system.KeyframeSLAM, "_stereo", "stereo"),
                               (system.KeyframeSLAM, "_new_keyframe", "keyframe, rest"), (system.KeyframeSLAM, "_update_descriptors", "descriptors"),
                               (system.KeyframeSLAM, "_weights", "covisibility"), (system.KeyframeSLAM, "_bow", "bow"),
                               (system.KeyframeSLAM, "_cull_points", "culling"), (system.KeyframeSLAM, "_cull_keyframes", "culling"),
                               (ba, "local_ba", "local BA"), (system.KeyframeSLAM, "_loop", "loop detection"),
                               (system.KeyframeSLAM, "close", "loop correction"), (system, "correct_loop", "pose graph")],
             "stereo_inertial": [(__import__("cv2"), "remap", "rectify"), (_vio_tracker.StereoTracker, "step", "tracker"),
                                 (_vio_live, "imu_between", "preintegrate"), (_vio_window, "imu_between", "preintegrate"),
                                 (_vio_window.Window, "optimize", "window solve"), (_vio_window.Window, "marginalize", "marginalise"),
                                 (_vio_live.StereoInertial, "_start", "start"), (_vio_window.Window, "add", "window, rest"),
                                 (_vio_live.StereoInertial, "_check_extrinsic", "extrinsic check"), (vo, "stereo_row_offset", "row offset")]}[pipeline]
    clock.opaque = {"loop clouds", "loop registration"}
    for owner, name, part in wraps:
        clock.wrap(owner, name, part)
    return iterations


def frames_of(pipeline, sequence, n, metered=True):
    """One run, frame by frame. Returns (stages, wall, cpu, bytes: each (frames, stages + 1), the last column the whole frame, facts, poses).
    LidarSLAM is asked for its poses after every new loop, as above; what that searches early is left out of the frame."""
    import cv2
    cv2.setNumThreads(1)
    from slamfoundry import _native
    counter = alloc_counter()
    meter = lambda: np.array([time.thread_time(), counter() if counter else np.nan])
    clock = Clock(meter)
    iterations = meters(pipeline, clock) if metered else {}
    s = b.build(pipeline, sequence, n)
    slam = system_of(s) if pipeline == "lidar_slam" else None
    base = b.map_memory.resident()
    b.peak_mb(reset=True)
    rows, loops, load, usage, searched = [], 0, [os.getloadavg()[0]], 0.0, 0.0
    used = lambda: (lambda u: u.ru_utime + u.ru_stime)(resource.getrusage(resource.RUSAGE_THREAD))
    for k in range(len(s["stamps"])):
        data = s["load"](k)
        part, more = dict(clock.part), dict(clock.more)
        time.thread_time()                                              # brings the scheduler's account up to now, which getrusage reads as it is
        u0, m0, t0 = used(), meter(), time.perf_counter()
        s["step"](k, data)
        if slam is not None:
            found = slam._ahead[2] if slam._ahead else len(slam.loops)
            if found > loops:
                clock.asking = True
                slam.solve()
                clock.asking = False
                loops = found
        wall, grew = time.perf_counter() - t0, meter() - m0
        usage += used() - u0
        d = {p: (v - part.get(p, 0.0), clock.more[p] - more.get(p, 0.0)) for p, v in clock.part.items()}
        early = d.pop(SEARCHED, (0.0, np.zeros(2)))
        searched += float(np.asarray(early[1]).flat[0])
        rows.append((d, wall - early[0], grew - early[1]))
        if k % 100 == 99:
            load.append(os.getloadavg()[0])
    stamps, T, lost, extra = s["done"]()
    peak = b.peak_mb()
    stages = sorted({p for d, _, _ in rows for p in d}) + ["rest"]
    wall, cpu, size = (np.zeros((len(rows), len(stages) + 1)) for _ in range(3))
    for k, (d, w, grew) in enumerate(rows):
        for c, p in enumerate(stages[:-1]):
            if p in d:
                wall[k, c], (cpu[k, c], size[k, c]) = d[p][0], d[p][1] + np.zeros(2)
        for x, whole in ((wall, w), (cpu, grew[0]), (size, grew[1])):
            x[k, -2], x[k, -1] = whole - x[k, :-2].sum(), whole
    score = {}
    extra.pop("keyframe_trajectory", None)
    b.score_into(score, s["ref"], s["stamps"], stamps, T, lost, s["child"], None, None)
    facts = {"pipeline": pipeline, "sequence": sequence, "frames": len(rows), "period_s": float(np.median(np.diff(s["stamps"]))) / 1e9,
             "cuda": bool(_native._cuda), "base_mb": base, "peak_mb": peak, "ate_m": score["ate_m"], "rpe_m": score["rpe_m"], "rpe_deg": score["rpe_deg"],
             "lost": int(lost.sum()), **extra,
             "load": [min(load), max(load), os.getloadavg()[0]], "getrusage_s": usage - searched, "asked_early_cpu_s": searched, "cpus": sorted(os.sched_getaffinity(0)),
             "solver_iterations": {k: {"calls": len(v), "mean": float(np.mean(v)), "max": max(v)} for k, v in iterations.items()}}
    return stages, wall, cpu, size, facts, T


def planted():
    """The three planted stages of the smoke test, each a stage of its own, and whether they show what they are."""
    class Plant:
        kept = None

        def sleep(self):
            time.sleep(0.05)

        def compute(self):
            end = time.thread_time() + 0.02
            while time.thread_time() < end:
                pass

        def array(self):
            self.kept = np.ones(100_000_000 // 8)
    counter = alloc_counter()
    clock, plant = Clock(lambda: np.array([time.thread_time(), counter()])), Plant()
    for name in ("sleep", "compute", "array"):
        clock.wrap(plant, name, name)
    b.peak_mb(reset=True)
    base = b.peak_mb()
    for name in ("sleep", "compute", "array"):
        getattr(plant, name)()
    grown = b.peak_mb() - base
    cpu, mb = {k: v[0] for k, v in clock.more.items()}, {k: v[1] / 1e6 for k, v in clock.more.items()}
    w = clock.part
    failed = []

    def check(passed, what):
        failed.extend([] if passed else [what])
        print(("PASS  " if passed else "FAIL  ") + what, flush=True)
    check(abs(w["sleep"] - 0.05) <= 0.002 and cpu["sleep"] < 0.002, f"a sleep of 50 ms: {1e3 * w['sleep']:.2f} ms on the clock, {1e3 * cpu['sleep']:.3f} ms of CPU")
    check(abs(cpu["compute"] - 0.02) <= 0.001, f"20 ms of computing: {1e3 * cpu['compute']:.3f} ms of CPU, {1e3 * w['compute']:.2f} ms on the clock")
    check(abs(mb["array"] - 100) <= 0.1 and mb["sleep"] < 0.1 and mb["compute"] < 0.1 and abs(grown - 100) <= 5,
                 f"an array of 100 MB: {mb['array']:.4f} MB asked for (sleep {mb['sleep']:.4f}, compute {mb['compute']:.4f}), peak up {grown:.2f} MB")
    if failed:
        raise SystemExit(1)


def trace_of(database):
    """What crossed between the host and the card in an nsys trace exported to SQLite."""
    import sqlite3
    q = sqlite3.connect(database)
    have = {r[0] for r in q.execute("select name from sqlite_master where type = 'table'")}
    one = lambda sql: q.execute(sql).fetchall()
    out = {"to_card_bytes": 0, "from_card_bytes": 0, "copies": 0, "copy_s": 0.0, "kernel_s": 0.0, "kernels": {}, "waiting_s": 0.0}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in have:
        for kind, n, size, took in one("select copyKind, count(*), sum(bytes), sum(end - start) from CUPTI_ACTIVITY_KIND_MEMCPY group by copyKind"):
            if kind in (1, 2):                                                        # to the card, from it
                out["to_card_bytes" if kind == 1 else "from_card_bytes"] += size
                out["copies"] += n
                out["copy_s"] += took / 1e9
    if "CUPTI_ACTIVITY_KIND_KERNEL" in have:
        for name, n, took in one("select value, count(*), sum(end - start) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds on StringIds.id = k.shortName group by value"):
            out["kernels"][name] = [n, took / 1e9]
            out["kernel_s"] += took / 1e9
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in have:
        for name, took in one("select value, sum(end - start) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds on StringIds.id = r.nameId group by value"):
            if ("Memcpy" in name and "Async" not in name) or "Synchronize" in name:       # calls that return when the card is done
                out["waiting_s"] += took / 1e9
    return out


def child(args, tmp, cuda):
    """This file again with `args`, in a process of its own with the counter preloaded; with cuda, under nsys. Returns the trace or None."""
    compiler = shutil.which("gcc") or shutil.which("cc")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    if compiler:
        (tmp / "alloc.c").write_text(ALLOC_C)
        subprocess.run([compiler, "-O2", "-Wall", "-shared", "-fPIC", "-o", tmp / "alloc.so", tmp / "alloc.c"], check=True)
        env["LD_PRELOAD"] = str(tmp / "alloc.so")
    else:
        print("no C compiler: the bytes asked for are not counted", file=sys.stderr)
    cmd = [sys.executable, str(Path(__file__).resolve()), *args, *(["--cuda"] if cuda else [])]
    if not cuda:
        subprocess.run(cmd, env=env, check=True)
        return None
    if not shutil.which("nsys"):
        raise SystemExit("--cuda takes the copies and waits from a trace of nsys, which is not on the PATH")
    subprocess.run(["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none", "--force-overwrite=true", "-o", str(tmp / "trace.nsys-rep"), *cmd],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["nsys", "export", "--type=sqlite", "--force-overwrite=true", "-o", str(tmp / "trace.sqlite"), str(tmp / "trace.nsys-rep")], check=True, stdout=subprocess.DEVNULL)
    return trace_of(tmp / "trace.sqlite")


def one(what, n, out):
    """In the child. what: PIPELINE:SEQUENCE, "planted", or "card" (the copies of the smoke test)."""
    if what == "planted":
        return planted()
    if what == "card":
        from slamfoundry import _native
        rng = np.random.default_rng(0)
        d1, d2 = rng.integers(0, 256, (1000, 32), np.uint8), rng.integers(0, 256, (5000, 32), np.uint8)
        _native.cuda("features").nearest(d1, d2)
        return
    stages, wall, cpu, size, facts, T = frames_of(*what.split(":"), n)
    np.savez_compressed(out, stages=stages, wall=wall, cpu=cpu, size=size, T=T, facts=json.dumps(facts))


def per_frame(folder, runs, n, cuda, smoke):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    failed = []                                                          # every check is made and shown, then the verdict

    def check(passed, what):
        failed.extend([] if passed else [what])
        print(("PASS  " if passed else "FAIL  ") + what, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if smoke and not cuda:
            try:
                child(["--one", "planted", "0", "-"], tmp, False)
            except subprocess.CalledProcessError:
                failed.append("the planted stages")
        if smoke and cuda:
            t = child(["--one", "card", "0", "-"], tmp, True)
            check(t["to_card_bytes"] == 192_000 and t["from_card_bytes"] == 16_000,
                         f"features_cuda.nearest, 1000 x 5000: {t['to_card_bytes']} bytes to the card, {t['from_card_bytes']} from it, "
                         f"{t['kernels']}, waiting {1e3 * t['waiting_s']:.2f} ms")
        for what in runs:
            out = folder / f"{what.replace(':', '_')}{'_cuda' if cuda else ''}.npz"
            trace = child(["--one", what, str(n), str(out)], tmp, cuda)
            z = dict(np.load(out))
            facts = json.loads(str(z["facts"]))
            if trace:
                facts["card"] = trace
                np.savez_compressed(out, **{**z, "facts": json.dumps(facts)})
            print(f"{what}: {facts['frames']} frames, ATE {facts['ate_m']:.4g} m, peak {facts['peak_mb']:.0f} MB, load {facts['load'][0]:.0f} to {facts['load'][1]:.0f}", flush=True)
            if smoke:
                plain = tmp / "plain.npy"
                child(["--one", f"plain:{what}", str(n), str(plain)], tmp, cuda)
                same = np.array_equal(z["T"], np.load(plain))
                held = 1 - z["cpu"][:, -2].sum() / z["cpu"][:, -1].sum()
                against = z["cpu"][:, -1].sum() / facts["getrusage_s"]
                check(same and held >= 0.9 and abs(against - 1) <= 0.02,
                             f"{what}: poses with and without meters {'equal bit for bit' if same else 'DIFFERENT'}, the stages hold "
                             f"{100 * held:.1f} % of the CPU time, which is {against:.3f} of getrusage's")
                if cuda:
                    print(f"  card: {trace}")
    if smoke:
        print(f"smoke test: {'FAIL' if failed else 'PASS'}")
        raise SystemExit(bool(failed))


def spread(x):
    return [float(np.percentile(x, q)) for q in (50, 95, 99)] + [float(x.max())]


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def answers(folder):
    """The tables of every run in the folder and what the three ideals would leave of the frame."""
    from slamfoundry.profile import simulate_queue
    out = []
    for path in sorted(Path(folder).glob("*.npz")):
        z = np.load(path)
        f, stages = json.loads(str(z["facts"])), [str(x) for x in z["stages"]]
        wall, cpu, size = z["wall"], z["cpu"], z["size"]
        name, period, n = f"{f['pipeline']} {f['sequence']}{' (CUDA)' if f['cuda'] else ''}", f["period_s"], len(cpu)
        total = cpu[:, -1]
        ms = lambda x: " / ".join(f"{1e3 * v:.1f}" for v in spread(x))
        out += ["", f"## {name}: {n} frames, period {1e3 * period:.0f} ms, ATE {f['ate_m']:.4g} m, "
                + (f"RPE {f['rpe_m']:.3g} m {f['rpe_deg']:.3g} deg, " if f.get("rpe_m") is not None else "") + f"lost {f['lost']}, peak {f['peak_mb']:.0f} MB "
                f"(before the run {f['base_mb']:.0f}), load {f['load'][0]:.0f} to {f['load'][1]:.0f}, cores {f['cpus']}"
                + "".join(f", {k} {f[k]}" for k in ("loops", "keyframes", "pieces") if k in f), ""]
        rows = []
        for c, p in enumerate(stages + ["whole frame"]):
            ran = cpu[:, c] > 0
            rows.append([p, int(ran.sum()), f"{100 * cpu[:, c].sum() / total.sum():.1f}", ms(cpu[:, c]), ms(cpu[ran, c]) if ran.any() else "-",
                         ms(wall[:, c]), f"{size[:, c].mean() / 1e6:.1f} / {size[:, c].max() / 1e6:.0f}"])
        out += [table(["stage", "frames it runs in", "share, %", "CPU ms: p50 / p95 / p99 / worst", "CPU ms where it runs", "clock ms",
                       "MB asked a frame: mean / most"], rows), ""]
        out.append("Solver iterations: " + "; ".join(f"{k} {v['calls']} calls, mean {v['mean']:.1f}, most {v['max']}" for k, v in f["solver_iterations"].items()))
        if "card" in f:
            g = f["card"]
            out.append(f"Card, whole run: {g['to_card_bytes'] / 1e6:.1f} MB there, {g['from_card_bytes'] / 1e6:.1f} MB back, {g['copies']} copies, "
                       f"copies {g['copy_s']:.2f} s, kernels {g['kernel_s']:.2f} s, host in calls that wait {g['waiting_s']:.2f} s, of "
                       f"{wall[:, -1].sum():.1f} s of frames on the clock; a frame: {g['to_card_bytes'] / n / 1e6:.2f} MB there, "
                       f"{g['from_card_bytes'] / n / 1e6:.2f} MB back, waiting {1e3 * g['waiting_s'] / n:.1f} ms")
            out.append("Kernels on the card (calls, s): " + ", ".join(f"{k} {v[0]}, {v[1]:.2f}" for k, v in sorted(g["kernels"].items(), key=lambda x: -x[1][1])))
        cut = lambda names: total - cpu[:, [c for c, p in enumerate(stages) if p in names]].sum(1)
        back = BACK[f["pipeline"]]
        kept = [("one thread, today", total, None)]
        card = path.with_name(f"{path.stem}_cuda.npz")
        if card.exists():
            kept.append(("today with SLAMFOUNDRY_CUDA=1", np.load(card)["cpu"][:, -1], None))
        if not f["cuda"]:
            kept.append(("ideal incremental solver", cut(SOLVER), None))
            if f["pipeline"] == "keyframe_slam":
                kept.append(("ideal solver for pose graph and local BA", cut(SOLVER | {"local BA"}), None))
            kept += [("ideal second thread (tracking's part)", cut(back), total - cut(back)), ("ideal GPU-resident pipeline", cut(ARRAYS), None),
                     ("second thread and solver", cut(SOLVER | back), cut(SOLVER) - cut(SOLVER | back))]
        rows, behinds = [], []
        arrive = period * np.arange(n)
        for label, x, behind in kept:
            n_x = len(x)
            _, done, _ = simulate_queue(arrive[:n_x], x)                 # response: from the frame's arrival to the end of its work
            late = done - arrive[:n_x]
            rows.append([label, ms(x), f"{1e3 * x[1:].max():.1f}", int((x > period).sum()), f"{x.sum() / (n_x * period):.2f}",
                         f"{1e3 * np.percentile(late, 99):.0f} / {1e3 * late.max():.0f}"])
            if behind is not None and (behind > 0).any():
                _, gone, _ = simulate_queue(done, behind)
                lag = (gone - done)[behind > 0]
                behinds.append(f"{label}: the back end takes {behind.sum() / (n * period):.2f} of a core at the sensor's rate; its work of a frame is done "
                               f"{1e3 * np.percentile(lag, 99):.0f} ms (p99), {1e3 * lag.max():.0f} ms (worst) after the tracking's, waiting included")
        out += ["", table(["what is left", "CPU ms a frame: p50 / p95 / p99 / worst", "worst but the first frame", "frames over the period",
                           "of one core at the sensor's rate", "response ms with the queue: p99 / worst"], rows), "", *behinds]
        for p in sorted(SOLVER & set(stages)):
            c = stages.index(p)
            ran = cpu[:, c] > 0
            if ran.any():
                out.append(f"Frames with {p}: {int(ran.sum())}; the whole frame there {ms(total[ran])} ms, the {p} itself {ms(cpu[ran, c])} ms; "
                           f"over the period {int((total[ran] > period).sum())}, without the {p} {int((total[ran] - cpu[ran, c] > period).sum())}")
        worst = np.argsort(total)[::-1][:5]
        out.append("Worst frames (frame: ms, largest stages): " + "; ".join(
            f"{k}: {1e3 * total[k]:.0f} (" + ", ".join(f"{stages[c]} {1e3 * cpu[k, c]:.0f}" for c in np.argsort(cpu[k, :-1])[::-1][:3]) + ")" for k in worst))
        over = total > period
        if over.any():
            out.append(f"The {int(over.sum())} frames over the period, ms by stage (sum over them): " + ", ".join(
                f"{stages[c]} {1e3 * cpu[over, c].sum():.0f}" for c in np.argsort(cpu[over, :-1].sum(0))[::-1][:6]))
    return "\n".join(out)


def shares(after, parts):
    """One row per fifth of the run and one for all: ms per frame and the share of each part, %."""
    n, rows = len(after), []
    for lo, hi in [(n * k // BINS, n * (k + 1) // BINS) for k in range(BINS)] + [(0, n)]:
        t = np.array([after[hi - 1].get(p, 0.0) - (after[lo - 1].get(p, 0.0) if lo else 0.0) for p in parts])
        rows.append([f"{lo} to {hi - 1}", f"{1e3 * t.sum() / (hi - lo):.1f}", *(f"{100 * x / t.sum():.1f}" for x in t)])
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--frames", type=int)
    p.add_argument("--no-record", action="store_true")
    p.add_argument("--per-frame", metavar="DIR", help="every frame on its own, one file a run in DIR")
    p.add_argument("--only", nargs="+", metavar="PIPELINE:SEQUENCE", choices=RUNS, help="with --per-frame: these runs")
    p.add_argument("--cuda", action="store_true", help="with --per-frame: SLAMFOUNDRY_CUDA=1, under nsys")
    p.add_argument("--answers", metavar="DIR", help="print the tables and the bounds of the runs in DIR")
    p.add_argument("--one", nargs=3, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.one:
        what, n, out = a.one
        if what.startswith("plain:"):
            np.save(out, frames_of(*what.split(":")[1:], int(n), metered=False)[-1])
        else:
            one(what, int(n), out)
        return
    if a.answers:
        print(answers(a.answers))
        return
    if a.per_frame:
        per_frame(a.per_frame, a.only or (SHORT if a.smoke else RUNS), a.frames or (100 if a.smoke else 0), a.cuda, a.smoke)
        return
    start = os.getloadavg()[0]
    if start > b.BUSY and not a.smoke:
        raise SystemExit(f"load {start:.1f}: above {b.BUSY:g} a time says nothing. Run it on a quiet machine (--smoke checks the script at any load).")
    import cv2
    cv2.setNumThreads(1)
    n = a.frames or (600 if a.smoke else 0)
    loads, tables, text = [start], [], []
    for title, run, core in (("LidarSLAM, KITTI 00", lidar, ("loop search", "pose graph")),
                             ("KeyframeSLAM, MH_01", stereo, ("local bundle adjustment", "loop detection", "loop correction", "pose graph"))):
        clock, after, total, parts, map_ = run(n)
        loads.append(os.getloadavg()[0])
        rows = shares(after, parts)
        summed = sum(after[-1].get(x, 0.0) for x in parts)
        others.check(abs(summed / total - 1) <= 0.02, f"{title}: the parts sum to {100 * summed / total:.1f} % of the time of all steps")
        if run is stereo:
            m, l, calls, rows_ba = clock.against
            others.check(abs(m - 1) <= 0.05 and abs(l - 1) <= 0.05 and calls == rows_ba,
                         f"{title}: mapping {m:.3f} and loop closing {l:.3f} of the library's own times, {calls} calls of bundle adjustment for {rows_ba} rows")
        tables.append({"header": [f"{title}: frames", "ms per frame", *(f"{x}, %" for x in parts)], "rows": rows})
        share = {x: after[-1].get(x, 0.0) / summed for x in parts}
        back = sum(share.get(x, 0.0) for x in core)
        solver = share.get("pose graph", 0.0)
        adjust = solver + share.get("local bundle adjustment", 0.0)
        text.append(f"- {title}, {map_}: the back end takes {100 * back:.1f} %. An incremental solver (the pose graph, {100 * solver:.1f} %) can speed the run "
                    f"up at most {1 / (1 - solver):.3f} times" + (f", a sparse solver on a graphics card (pose graph and bundle adjustment, {100 * adjust:.1f} %) "
                                                                  f"at most {1 / (1 - adjust):.3f} times" if run is stereo else ""))
    usable = max(loads) <= b.BUSY
    for t in tables:
        print(" | ".join(t["header"]))
        for r in t["rows"]:
            print(" | ".join(r))
    print("\n".join(text))
    print(f"load {min(loads):.1f} to {max(loads):.1f}: {'times usable' if usable else 'TIMES NOT USABLE, nothing recorded'}")
    if usable and not (a.smoke or a.no_record or a.frames):
        head = [f"Time of each part without the parts it calls, one thread, load at most {max(loads):.1f}, in fifths of the run as the map grows.",
                "The factorisation is a part of the pose graph and of the bundle adjustment, so these bounds are generous.", ""]
        others.record_section("5_time_goes", {"title": "Where the time goes", "text": head + text + [""], "tables": tables}, True)


if __name__ == "__main__":
    main()
