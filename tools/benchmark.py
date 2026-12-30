"""One record of what the pipelines do on the recordings on disk: a fresh process per run, one JSON file, and the page made from it.

usage: python tools/benchmark.py [--out docs/benchmarks.json] [--frames N] [--only PIPELINE[:SEQUENCE] ...] [--draws N] [--jobs J] [--keep DIR]
       python tools/benchmark.py --smoke [--jobs J] [--frames N, 200 by default] [--keep DIR]

Pipelines: lio (lio.Odometry), lidar_slam, keyframe_slam, stereo_inertial (vio.StereoInertial). Data from SLAM_KITTI, SLAM_EUROC
and SLAM_EXTRA. A run that is in the file already, of the same pipeline, sequence, length and draw, made by the same commit of the
library and the same text of this file, is not made again; a failed one is. --keep DIR holds the trajectories and, beside those of a
run, {stem}.stamp.json: the commit, the text of this file, the kernels, the run asked for and the data's files. tools/compare_others.py
uses a stored trajectory only where all of that is as asked and the library had no changes. The errors are score.score's, the losses score.losses', on the poses that the pipeline does not
call lost. Which sequence was used for what is in docs/registry.csv, see docs/benchmarks.md, which tools/benchmark_page.py writes from the record.

Draws. One run of a sequence is one draw from a spread, so each entry has several (5 for the camera pipelines, 1 for the LiDAR
ones; --draws N sets all). Draw 0 is the recording as it is. Draw d of a camera pipeline adds -1, 0 or +1 grey level to every pixel of the
images it is fed, seeded by d and the frame; draw d of a LiDAR pipeline starts at scan d. The record holds every run and, per entry,
the median and the range.

Two trajectories. KeyframeSLAM and LidarSLAM correct the past: ate_m is of trajectory() after the last frame, causal_ate_m of the poses as
they were given out, one at each frame, which is what a robot would have had. lio.Odometry and StereoInertial give only the latter;
StereoInertial is run with keep=True, and its corrected one is vio.smooth of the keyframes of its newest piece (smoothed_ate_m), made after the
last frame and timed in finish_s; keyframe_ate_m is that of the keyframes as they left its window. What it keeps for smooth is in peak_mb, what smooth
needs in finish_peak_mb.

The smoke test, --smoke, passes if all of this holds, fixed before the first run:
  1. memory: a run that keeps an array of 100 MB peaks 100 +- 5 MB above one that does not (1 MB is 1e6 bytes, the array is
     12 500 000 doubles; page tables add 0.2 MB, two processes differ by about 1 MB)
  2. time: a step that sleeps 50 ms has a median of 50 +- 2 ms (the sleep is the value, the rest the wake-up of a busy machine)
  3. a run that raises is in the record as failed, with the reason, and a warning of a run is in its record
  4. every pipeline runs 200 frames of each of its recordings, every run is scored without an error, and every ATE, of both trajectories where there
     are two, equals the one evo computes from the two trajectories written as TUM files, to 1e-6 m (evo matches the stamps and aligns by its own code)
  5. draws: draw 1 of an image differs from the image by at most 1 grey level, in 62 to 71 % of its pixels (two of three values move a pixel,
     less at 0 and 255), and is the same when asked for twice; draw 0 is the image"""
import argparse
import contextlib
import datetime
import hashlib
import inspect
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import map_memory                                                        # noqa: E402  resident(), the meter of memory
from slamfoundry import compare, datasets, score                         # noqa: E402
from slamfoundry.core.pose import inv_T                                  # noqa: E402
from slamfoundry.core.types import Trajectory                            # noqa: E402
from slamfoundry.io import euroc, kitti                                  # noqa: E402

EUROC = "V1_01_easy", "V2_01_easy", "V2_02_medium", "MH_01_easy", "MH_03_medium"
KITTI = "kitti_00", "kitti_09", "kitti_10"
RUNS = {"lio": KITTI, "lidar_slam": KITTI, "keyframe_slam": (*KITTI, *EUROC),
        "stereo_inertial": (*EUROC, "V2_03_difficult")}
DRAWS = {"keyframe_slam": 5, "stereo_inertial": 5}                       # runs per entry; 1 for what is not named here
FORMAT = 2                                                               # of the record
KITTI_FRAMES = 1000                                                      # of KITTI 00 in the record; an EuRoC flight is run whole
PLANTS = "null", "memory", "sleep", "crash", "warn"                              # made-up systems with known answers
GAP, MAX_DIFF, ALIGN = 1.0, 0.01, "se3"                                  # s without a trusted pose that is a loss; s; alignment
BUSY = 4.0                                                               # load above which a time says nothing
ALL = 10**6                                                              # frames asked for: more than any recording has, as 0
PARTS = "_ref.txt", "_est.txt", "_keyframes.txt", "_smoothed.txt", "_causal_ref.txt", "_causal_est.txt", ".stamp.json"    # the files of a stored run
ONE_THREAD = {v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "SLAMFOUNDRY_THREADS")}


def use_of(sequence, registry=ROOT / "docs" / "registry.csv"):
    """'held-out' only where the registry has rows and none says development."""
    uses = [r["use"] for r in compare.read_registry(registry) if r["sequence"] == sequence]
    return "held-out" if uses and "development" not in uses else "development"


# ---------- the pipelines: each returns ref (a Trajectory), stamps of the frames fed, load(k), step(k, data), done() ----------
# given(), where a pipeline has it, is called after each step: (T, lost) of the frame as it stands at that moment

def noisy(images, draw, k):
    """Draw `draw` of frame k's images: -1, 0 or +1 grey level on every pixel, nothing a sensor would call a change."""
    if not draw:
        return images
    rng = np.random.default_rng((draw, k))
    return [np.clip(x.astype(np.int16) + rng.integers(-1, 2, x.shape), 0, 255).astype(np.uint8) for x in images]

def _defaults(f):
    return {k: p.default for k, p in inspect.signature(f).parameters.items() if p.default is not p.empty}


def _lidar(pipeline, seq, n, draw):
    """The two LiDAR systems, from scan `draw` on. The reference is the path of the Velodyne: cam0's poses times Tr."""
    from slamfoundry import lidar_slam, lio
    number = seq.split("_")[1]
    gt = kitti.poses(number)
    ref = Trajectory(gt.stamps, gt.T @ datasets.kitti_calib(number)["T_cam0_velo"], "world", "velo")
    settings = {"odometry": _defaults(lio.Odometry)}
    if pipeline == "lio":
        slam = o = lio.Odometry()
        settings["output"] = "the pose that step returned for each scan"
    else:
        slam = lidar_slam.LidarSLAM()
        o = slam.odometry
        settings.update(slam=slam.cfg._asdict(), output="trajectory() after the last scan, loops included")
    stamps = ref.stamps[:n or None][draw:]

    def done():
        T = np.array(o.poses) if pipeline == "lio" else slam.trajectory()
        extra = {"pieces": slam.health().piece + 1}
        if pipeline == "lidar_slam":
            extra["loops"] = len(slam.loops)
        return stamps, T, np.array(o.lost, bool), extra

    return dict(ref=ref, stamps=stamps, load=lambda k: datasets.kitti_velodyne(k + draw, number)[:, :3].astype(float),
                step=lambda k, P: slam.step(P), done=done, settings=settings, child="velo",
                given=None if pipeline == "lio" else lambda: (o.poses[-1], o.lost[-1]))


def _vocabulary(name):
    """Chapter 16's vocabularies: 'euroc' (from V2_01 to V2_03) is for KITTI, 'kitti' (from KITTI 00) for EuRoC."""
    from slamfoundry import place
    z = np.load(os.path.join(os.environ["SLAM_EXTRA"], "ch16_cache", f"voc_{name}.npz"), allow_pickle=True)
    v = place.Vocabulary.__new__(place.Vocabulary)
    v.k, v.L, v.centres, v.word, v.idf = 10, 4, z["centres"], z["word"], z["idf"]
    v.children, v.W = [np.array(c[1:], int) for c in z["children"]], len(z["idf"])
    return v


def _keyframe_slam(seq, n, draw):
    import cv2
    from slamfoundry import camera, vo
    from slamfoundry.system import KeyframeSLAM
    if seq.startswith("kitti"):
        number = seq.split("_")[1]
        calib, folder, ref = datasets.kitti_calib(number), datasets.kitti_dir(number), kitti.poses(number)
        K, b, voc, T_BC = calib["P0"][:, :3], camera.stereo_from_P(calib["P0"], calib["P1"])[1], "euroc", np.eye(4)
        stamps = ref.stamps[:n or None]

        def load(k):
            return noisy([cv2.imread(str(folder / f"image_{c}" / f"{k:06d}.png"), 0) for c in (0, 1)], draw, k)
    else:
        maps, K, b, T_BC = vo.euroc_rectify(seq)
        ref, voc = euroc.groundtruth(seq), "kitti"
        right = {m.stamp: m.data for m in euroc.camera(seq, "cam1")}
        pairs = [(m.stamp, m.data, right[m.stamp]) for m in euroc.camera(seq, "cam0") if m.stamp in right][:n or None]
        stamps = np.array([p[0] for p in pairs])

        def load(k):
            return noisy([cv2.remap(cv2.imread(str(f), 0), *m, cv2.INTER_LINEAR) for f, m in zip(pairs[k][1:], maps)], draw, k)
    slam = KeyframeSLAM(K, b, _vocabulary(voc))

    def done():
        piece = slam.pieces()
        T = np.tile(np.eye(4), (len(piece), 1, 1))                   # a lost frame keeps the identity and is left out by its flag
        for p in np.unique(piece[piece >= 0]):                       # every piece is a world of its own
            T[piece == p] = slam.trajectory(p)[piece == p] @ inv_T(T_BC)
        return stamps, T, piece < 0, {"pieces": len(np.unique(piece[piece >= 0])), "loops": len(slam.loops), "keyframes": len(slam.kfT)}

    settings = {"slam": slam.cfg._asdict(), "vocabulary": f"voc_{voc}", "max_depth_m": float(slam.max_depth),
                "output": "trajectory() after the last frame, of every piece; reading and rectifying the images are not timed"}
    return dict(ref=ref, stamps=stamps, load=load, step=lambda k, x: slam.step(*x), done=done, settings=settings,
                child="cam0" if seq.startswith("kitti") else "body",
                given=lambda: (inv_T(slam.T_cw) @ inv_T(T_BC), slam.st["lost"][-1] and not slam.st["keyframe"][-1]))   # as pieces() calls it


def _stereo_inertial(seq, n, draw):
    import cv2
    from slamfoundry import camera, vio
    from slamfoundry.pipeline.odometry import _longest
    imu = euroc.imu(seq)
    t0, end = imu[0].stamp, imu[-1].stamp
    right = {m.stamp: m.data for m in euroc.camera(seq, "cam1")}
    pairs = [(m.stamp, m.data, right[m.stamp]) for m in euroc.camera(seq, "cam0") if m.stamp in right and t0 <= m.stamp <= end][:n or None]
    est = vio.StereoInertial(camera.euroc_cameras(seq), keep=True)
    states, fed = [], 0

    def step(k, images):
        nonlocal fed
        t = (pairs[k][0] - t0) / 1e9
        while fed < len(imu) and (not fed or (imu[fed - 1].stamp - t0) / 1e9 < t):
            est.imu((imu[fed].stamp - t0) / 1e9, imu[fed].data[:3], imu[fed].data[3:])
            fed += 1
        states.append(est.images(t, *images))

    def poses(X):
        T = np.tile(np.eye(4), (len(X), 1, 1))
        T[:, :3, :3], T[:, :3, 3] = [x.R for x in X], [x.p for x in X]
        return T

    def keyframes(t, X):
        return Trajectory(t0 + np.rint(np.array(t) * 1e9).astype(np.int64), poses(X), "world", "body")

    def done():
        have = [(pairs[k][0], x) for k, x in enumerate(states) if x is not None]
        stamps = np.array([s for s, _ in have], np.int64)
        lost = np.array([x.lost for _, x in have], bool)
        T = poses([x for _, x in have]) if have else np.zeros((0, 4, 4))
        extra = {"pieces": len(est.pieces), "imu_faults": len(est.imu_faults)}
        est.window.flush()
        if est.window.out:                                           # what `slamfoundry odometry` writes: keyframes of the longest piece
            out, _ = _longest(est.window.out, est.pieces, est.ends)
            extra["keyframe_trajectory"] = keyframes(*zip(*out))
        smoothed = est.smooth()
        if smoothed:
            extra["smoothed_trajectory"] = keyframes(*smoothed[:2])
            extra["smoothed_converged"] = bool(smoothed[3].converged)
        return stamps, T, lost, extra

    settings = {"constructor": {**{k: v for k, v in _defaults(vio.StereoInertial).items() if k not in ("noise", "x0")}, "keep": True},
                "noise": vio.Noise()._asdict(), "output": "the state images() returned for each pair, rectification and IMU samples timed with it"}
    return dict(ref=euroc.groundtruth(seq), stamps=np.array([p[0] for p in pairs]),
                load=lambda k: noisy([cv2.imread(str(f), 0) for f in pairs[k][1:]], draw, k), step=step, done=done, settings=settings,
                child="body")


def _plant(kind, n):
    """A system with a known answer: the reference is an arc, the estimate the arc with a ripple of 1 cm."""
    stamps = np.arange(n, dtype=np.int64) * 100_000_000
    a = 0.05 * np.arange(n)
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 3], T[:, 1, 3] = 10 * np.cos(a), 10 * np.sin(a)
    kept = []

    def step(k, _):
        if kind == "memory" and not k:
            kept.append(np.ones(100_000_000 // 8))
        if kind == "sleep":
            time.sleep(0.05)
        if kind == "crash" and k == 3:
            raise RuntimeError("planted crash")
        if kind == "warn" and not k:
            warnings.warn("planted warning", RuntimeWarning)

    def done():
        E = T.copy()
        E[:, 2, 3] = 0.01 * np.sin(7 * a)
        return stamps, E, np.zeros(n, bool), {}

    return dict(ref=Trajectory(stamps, T), stamps=stamps, load=lambda k: None, step=step, done=done, settings={}, child="body")


def build(pipeline, sequence, n, draw=0):
    if pipeline == "plant":
        return _plant(sequence, n)
    if sequence not in RUNS.get(pipeline, ()):                           # closed data cannot be asked for
        raise ValueError(f"no run {pipeline}:{sequence}; the runs are {RUNS}")
    if pipeline in ("lio", "lidar_slam"):
        return _lidar(pipeline, sequence, n, draw)
    return (_keyframe_slam if pipeline == "keyframe_slam" else _stereo_inertial)(sequence, n, draw)


# ---------- one run ----------

def peak_mb(reset=False):
    """The high-water mark of this process's resident memory, MB (VmHWM; ru_maxrss would carry the parent's over an exec)."""
    if reset:
        Path("/proc/self/clear_refs").write_text("5")
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) * 1024 / 1e6 for line in f if line.startswith("VmHWM"))


def machine():
    import scipy
    from slamfoundry.__main__ import blas
    info = dict(line.split(":", 1) for line in Path("/proc/cpuinfo").read_text().splitlines() if ":" in line)
    memory = int(Path("/proc/meminfo").read_text().split()[1]) * 1024 / 1e9
    out = {"cpu": next(v.strip() for k, v in info.items() if k.startswith("model name")), "logical_cpus": os.cpu_count(),
           "cpus_of_the_run": len(os.sched_getaffinity(0)), "memory_gb": round(memory, 1), "system": platform.system() + " " + platform.release(),
           "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "blas": blas()[0]}
    if "cv2" in sys.modules:
        out["opencv"] = sys.modules["cv2"].__version__
    return out


def measure(pipeline, sequence, n, keep=None, draw=0):
    """The record of one run, in this process."""
    from slamfoundry import _native
    said = {}

    def note(message, category, *a, **k):
        text = f"{category.__name__}: {message}"
        said.setdefault(re.sub(r"[\d.]+", "#", text), [text, 0])[1] += 1

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = note
        if "cv2" in sys.modules or pipeline in ("keyframe_slam", "stereo_inertial"):
            import cv2
            cv2.setNumThreads(1)
        s = build(pipeline, sequence, n, draw)
        ms, loads, given = [], [os.getloadavg()[0]], []
        base = map_memory.resident()
        peak_mb(reset=True)
        for k in range(len(s["stamps"])):
            data = s["load"](k)
            t = time.perf_counter()
            s["step"](k, data)
            ms.append(1e3 * (time.perf_counter() - t))
            if s.get("given"):                                           # outside the time of the step
                T_k, lost_k = s["given"]()
                given.append((np.array(T_k), bool(lost_k)))
            if k % 50 == 49:
                loads.append(os.getloadavg()[0])
        live = peak_mb()                                                 # before what is done after the last frame, which may take far more
        t = time.perf_counter()
        stamps, T, lost, extra = s["done"]()
        finish = time.perf_counter() - t
        loads.append(os.getloadavg()[0])
        r = {"frames": len(ms), "poses": int((~lost).sum()), "frames_lost": int(lost.sum()), "frames_without_pose": len(ms) - len(stamps),
             "ms_per_frame_median": float(np.median(ms)), "ms_per_frame_p95": float(np.percentile(ms, 95)), "finish_s": finish,
             "load_max": max(loads), "times_usable": max(loads) <= BUSY, "base_mb": base, "peak_mb": live, "finish_peak_mb": peak_mb(),
             "settings": {**s["settings"], "align": ALIGN, "max_diff_s": MAX_DIFF, "loss_gap_s": GAP, "rpe_delta": "1 frame", "threads": 1,
                          "native_kernels": _native._on, "cuda": bool(_native._cuda)}}
        keyframes, smoothed = extra.pop("keyframe_trajectory", None), extra.pop("smoothed_trajectory", None)
        r.update(extra)
        stem = keep and Path(keep) / stem_name(pipeline, sequence, draw)
        score_into(r, s["ref"], s["stamps"], stamps, T, lost, s["child"], keyframes, stem, smoothed)
        if given:
            c = {}
            score_into(c, s["ref"], s["stamps"], s["stamps"], np.array([T_k for T_k, _ in given]),
                       np.array([lost_k for _, lost_k in given]), s["child"], None, stem and Path(f"{stem}_causal"))
            r.update({f"causal_{k}": c[k] for k in ("ate_m", "rpe_m", "kitti_percent", "score_error")})
    r["machine"] = machine()
    r["warnings"] = [{"first": first, "times": times} for first, times in said.values()]
    return r


def score_into(r, ref, fed, stamps, T, lost, child, keyframes, keep, smoothed=None):
    """Coverage, losses and errors against the part of the reference that the frames fed span."""
    ref = ref[np.flatnonzero((ref.stamps >= fed[0] - MAX_DIFF * 1e9) & (ref.stamps <= fed[-1] + MAX_DIFF * 1e9))]
    r.update(coverage_percent=0.0, losses=None, ate_m=None, ate_deg=None, rpe_m=None, rpe_deg=None, kitti_percent=None,
             kitti_deg_per_100m=None, reference_check=None, score_error=None)
    if not len(stamps):
        r["score_error"] = "no pose at all"
        return
    est = Trajectory(stamps, T, "world", child)
    out = score.losses(ref, est, lost, GAP, ALIGN, MAX_DIFF)
    r["losses"] = {k: out[k] for k in ("count", "losses", "recover_median_s", "recover_max_s", "start_s", "lost_share", "longest_gap_s", "pieces_ate_m")}
    if lost.all():
        r["score_error"] = "every pose is called lost"
        return
    good = est[np.flatnonzero(~lost)]
    if keep:
        from slamfoundry.io import tum
        tum.write_trajectory(f"{keep}_ref.txt", ref)
        tum.write_trajectory(f"{keep}_est.txt", good)
    try:
        q = score.score(ref, good, ALIGN, max_diff=MAX_DIFF)
    except ValueError as e:
        r["score_error"] = str(e)
        return
    r.update(coverage_percent=q.cover, ate_m=q.errors["ate_m"]["rmse"], ate_deg=q.errors["ate_deg"]["rmse"], reference_check=q.reference)
    if "rpe_m" in q.errors:
        r.update(rpe_m=q.errors["rpe_m"]["rmse"], rpe_deg=q.errors["rpe_deg"]["rmse"])
    if q.kitti:
        r.update(kitti_percent=q.kitti[0], kitti_deg_per_100m=q.kitti[1])
    for part, key, traj in ("keyframes", "keyframe_ate_m", keyframes), ("smoothed", "smoothed_ate_m", smoothed):
        if traj is None:
            continue
        if keep:
            tum.write_trajectory(f"{keep}_{part}.txt", traj)
        try:
            r[key] = score.score(ref, traj, ALIGN, max_diff=MAX_DIFF).errors["ate_m"]["rmse"]
        except ValueError as e:
            r[key] = None
            r["score_error"] = f"{part}: {e}"


# ---------- all runs ----------

def version():
    def git(*a):
        return subprocess.run(["git", *a, "--", "slamfoundry"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": git("log", "-1", "--format=%h") or "unknown", "uncommitted": bool(git("status", "--porcelain"))}


def stem_name(pipeline, sequence, draw=0):
    return f"{pipeline}_{sequence}" + (f"_d{draw}" if draw else "")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def data(pipeline, sequence):
    """A digest of the names, sizes and times of the files a run reads: the recording's folder, and the vocabulary of keyframe_slam."""
    if pipeline == "plant":
        return None
    kitti_ = sequence.startswith("kitti")
    folder = datasets.kitti_dir(sequence.split("_")[1]) if kitti_ else datasets.euroc_dir(sequence)
    files = [Path(top) / name for top, _, names in os.walk(folder, followlinks=True) for name in names]
    if pipeline == "keyframe_slam":
        files.append(Path(os.environ["SLAM_EXTRA"]) / "ch16_cache" / f"voc_{'euroc' if kitti_ else 'kitti'}.npz")
    h = hashlib.sha256()
    for f in sorted(files):
        s = f.stat()
        h.update(f"{os.path.relpath(f, folder)} {s.st_size} {s.st_mtime_ns}\n".encode())
    return h.hexdigest()[:12]


def stamp(pipeline, sequence, n, draw=0, **more):
    """What the stored trajectory of a run is made of: the library's commit, this file, the two switches of the kernels and every
    compiled module, the run asked for (n: frames, 0 and ALL mean all) and the data. more: what else the caller's run depends on."""
    built = sorted(f for f in (ROOT / "slamfoundry" / "_native").iterdir() if f.suffix in (".so", ".pyd"))
    return {"library": version(), "tool": digest(__file__), "run": [pipeline, sequence, n if 0 < n < ALL else 0, draw],
            "kernels": {**{v: os.environ.get(v) for v in ("SLAMFOUNDRY_NATIVE", "SLAMFOUNDRY_CUDA")},
                        **{f.name.split(".")[0]: digest(f) for f in built}},
            "data": data(pipeline, sequence), **more}


def made(stem, asked, file="_est.txt"):
    """Whether the trajectory {stem}{file} is there and was made of what the stamp `asked` says. A library with changes is never
    the same, its commit does not name them."""
    beside = Path(f"{stem}.stamp.json")
    return (not asked["library"]["uncommitted"] and Path(f"{stem}{file}").exists() and beside.exists()
            and json.loads(beside.read_text()) == asked)


def _clean(text):
    """No folder of this machine goes into the record."""
    folders = {str(ROOT): ".", **{os.environ[v]: f"${v}" for v in ("SLAM_KITTI", "SLAM_EUROC", "SLAM_EXTRA") if os.environ.get(v)},
               str(Path.home()): "~"}
    for path in sorted(folders, key=len, reverse=True):
        text = text.replace(path, folders[path])
    return text


def spawn(pipeline, sequence, n, keep=None, draw=0):
    """measure() in a fresh process. A process that does not end with a record is a failed run, and is recorded as one. keep: the folder
    the trajectories go to; the files of this run that are there are removed first, and a run without an error gets its stamp."""
    stem, of = keep and Path(keep) / stem_name(pipeline, sequence, draw), None
    if stem:
        for part in PARTS:
            Path(f"{stem}{part}").unlink(missing_ok=True)
        with contextlib.suppress(RuntimeError, KeyError, OSError):       # data that is not there: the run says so
            of = stamp(pipeline, sequence, n, draw)
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "r.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--one", pipeline, sequence, str(n), str(result), str(draw)]
        cmd += ["--keep", str(keep)] if keep else []
        env = {**os.environ, **ONE_THREAD, "PYTHONPATH": str(ROOT), "SLAMFOUNDRY_CUDA": "0"}
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if p.returncode or not result.exists():
            last = (p.stderr.strip().splitlines() or ["no message"])[-1]
            return {"status": "failed", "error": _clean(f"exit {p.returncode}: {last}")}
        r = {"status": "ok", **json.loads(result.read_text())}
        if of and not r["score_error"]:
            Path(f"{stem}.stamp.json").write_text(json.dumps(of))
        if p.stderr.strip():                                             # what C code says does not come through the warnings module
            r["stderr_tail"] = _clean("\n".join(p.stderr.strip().splitlines()[-5:]))
        return json.loads(_clean(json.dumps(r)))


def spread(values):
    """[median, least, most] of the runs that have the number, or None."""
    x = [v for v in values if v is not None]
    return [float(np.median(x)), float(min(x)), float(max(x))] if x else None


def summary(runs):
    """One row per entry (pipeline, sequence, length) from its draws. causal_ate_m: of the poses as given out, one at each frame.
    corrected_ate_m: of what the system says of the past after the last frame; for StereoInertial of its keyframes only, smoothed (those
    that left the window, in a record made before smooth); None where there is no correction. A time counts only from runs whose load
    allows it, a failed run only in `draws` against `ok`."""
    rows = []
    for key in dict.fromkeys((r["pipeline"], r["sequence"], r["frames_asked"]) for r in runs):
        all_ = [r for r in runs if (r["pipeline"], r["sequence"], r["frames_asked"]) == key]
        ok = [r for r in all_ if r["status"] == "ok"]
        get = lambda name: spread(r.get(name) for r in ok)
        corrects = key[0] in ("keyframe_slam", "lidar_slam")
        row = {"pipeline": key[0], "sequence": key[1], "frames_asked": key[2], "draws": len(all_), "ok": len(ok),
               "use": all_[0]["use"], "causal_ate_m": get("causal_ate_m" if corrects else "ate_m"),
               "corrected_ate_m": get("ate_m") if corrects else get("smoothed_ate_m") or get("keyframe_ate_m"),
               "causal_rpe_m": get("causal_rpe_m" if corrects else "rpe_m"), "corrected_rpe_m": get("rpe_m") if corrects else None,
               "causal_kitti_percent": get("causal_kitti_percent" if corrects else "kitti_percent"),
               "corrected_kitti_percent": get("kitti_percent") if corrects else None,
               "frames": get("frames"), "frames_lost": get("frames_lost"), "peak_mb": get("peak_mb"),
               "ms_per_frame_median": spread(r["ms_per_frame_median"] for r in ok if r["times_usable"])}
        rows.append(row)
    return rows


def run(todo, out, n=None, jobs=1, keep=None, draws=None):
    """todo: (pipeline, sequence) pairs, each run `draws` times (DRAWS by pipeline when None). Writes out after every run, so that a stopped
    call goes on where it stood; what else the file holds (the comparisons of tools/compare_others.py) is kept."""
    out = Path(out)
    record = json.loads(out.read_text()) if out.exists() else {}
    if record.get("format") != FORMAT:
        record = {"format": FORMAT, "entries": [], "runs": []}
    now = version()
    tool = digest(__file__)

    def key(r):
        return r["pipeline"], r["sequence"], r["frames_asked"], r["draw"]

    have = {key(r): r for r in record["runs"]}
    want = []
    for pipeline, sequence in todo:
        frames = n or (20 if pipeline == "plant" else KITTI_FRAMES if sequence.startswith("kitti") else 0)     # 0: all of it
        for draw in range(draws or DRAWS.get(pipeline, 1)):
            old = have.get((pipeline, sequence, frames, draw))
            if old and old["status"] == "ok" and old["version"] == now and old["tool"] == tool and not now["uncommitted"]:
                print(f"{pipeline}:{sequence} draw {draw} is there")
                continue
            want.append((pipeline, sequence, frames, draw))
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)

    def write():
        for r in have.values():                                          # the registry may have learnt more since a run
            r["use"] = "planted" if r["pipeline"] == "plant" else use_of(r["sequence"])
        record["runs"] = [have[k] for k in sorted(have)]
        record["entries"] = summary(record["runs"])
        score.to_json(record, f"{out}.part")
        os.replace(f"{out}.part", out)

    with ThreadPoolExecutor(jobs) as pool:
        running = {pool.submit(spawn, p, s, frames, keep, draw): (p, s, frames, draw) for p, s, frames, draw in want}
        for f in as_completed(running):
            pipeline, sequence, frames, draw = running[f]
            r = {"pipeline": pipeline, "sequence": sequence, "frames_asked": frames, "draw": draw, "version": now, "tool": tool,
                 "date": str(datetime.date.today()), **f.result()}
            have[key(r)] = r
            write()
            print(line(r), flush=True)
    write()
    return [have[k] for k in sorted(have)]


def line(r):
    head = f"{r['pipeline']:16s}{r['sequence']:14s}d{r['draw']} "
    if r["status"] != "ok":
        return f"{head}FAILED {r['error']}"
    number = lambda x, f: "-" if x is None else format(x, f)
    lost = r["losses"] or {}
    return (f"{head}{r['frames']:5d} frames  cover {r['coverage_percent']:5.1f} %  losses {lost.get('count', '-')}  "
            f"ATE {number(r['ate_m'], '.4g')} m  causal {number(r.get('causal_ate_m'), '.4g')} m  RPE {number(r['rpe_m'], '.3g')} m  {r['ms_per_frame_median']:.0f} ms"
            f"{'' if r['times_usable'] else ' (not usable)'}  peak {r['peak_mb']:.0f} MB")


def evo_ate(ref_file, est_file):
    from evo.core import metrics, sync
    from evo.tools import file_interface
    ref, est = (file_interface.read_tum_trajectory_file(str(f)) for f in (ref_file, est_file))
    ref, est = sync.associate_trajectories(ref, est, max_diff=MAX_DIFF)
    est.align(ref, correct_scale=False)
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((ref, est))
    return ape.get_statistic(metrics.StatisticsType.rmse)


def smoke(n, jobs, keep=None):
    """The four checks of the module's docstring. Returns True if all hold. keep: a folder that the records stay in."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(keep or tmp)
        for old in ("plants.json", "runs.json"):                         # a smoke test runs everything, it resumes nothing
            (tmp / old).unlink(missing_ok=True)
        tmp.mkdir(parents=True, exist_ok=True)
        plants = {r["sequence"]: r for r in run([("plant", k) for k in PLANTS], tmp / "plants.json")}
        real = run([(p, s) for p, seqs in RUNS.items() for s in seqs], tmp / "runs.json", n, jobs, tmp / "traj", draws=1)
        ok = []

        def check(passed, what):
            ok.append(bool(passed))
            print(("PASS  " if passed else "FAIL  ") + what)

        grown = plants["memory"]["peak_mb"] - plants["null"]["peak_mb"]
        check(abs(grown - 100) <= 5, f"memory: 100 MB kept shows as {grown:.2f} MB")
        ms = plants["sleep"]["ms_per_frame_median"]
        check(abs(ms - 50) <= 2, f"time: a sleep of 50 ms shows as {ms:.2f} ms")
        c = plants["crash"]
        check(c["status"] == "failed" and "planted crash" in c["error"], f"crash: recorded as {c['status']}: {c.get('error')}")
        image = np.random.default_rng(1).integers(0, 256, (480, 752)).astype(np.uint8)
        one, again = noisy([image], 1, 7)[0], noisy([image], 1, 7)[0]
        d = one.astype(int) - image
        moved = float((d != 0).mean())
        check(noisy([image], 0, 7)[0] is image and np.array_equal(one, again) and np.abs(d).max() == 1 and 0.62 <= moved <= 0.71,
              f"draws: draw 1 moves {100 * moved:.1f} % of the pixels by at most {np.abs(d).max()}, the same when asked for twice")
        said = [w["first"] for w in plants["warn"].get("warnings", [])]
        check(said == ["RuntimeWarning: planted warning"], f"warning: recorded as {said}")
        for r in real:
            name = f"{r['pipeline']}:{r['sequence']}"
            if r["status"] != "ok" or r["ate_m"] is None:
                check(False, f"{name}: no ATE to compare: {r.get('error') or r['score_error']}")
                continue
            stem = tmp / "traj" / f"{r['pipeline']}_{r['sequence']}"
            for what, part, key in (("ATE", "", "ate_m"), ("causal ATE", "_causal", "causal_ate_m")):
                if key not in r:
                    continue
                other = evo_ate(f"{stem}{part}_ref.txt", f"{stem}{part}_est.txt")
                error = r[part[1:] + "_score_error" if part else "score_error"]
                check(abs(other - r[key]) <= 1e-6 and not error, f"{name}: {what} {r[key]:.9f} m, evo {other:.9f} m, apart {abs(other - r[key]):.1e} m {error or ''}")
        for r in real:
            for w in r.get("warnings", []):
                print(f"warning  {r['pipeline']}:{r['sequence']}  {w['times']} x {w['first']}")
            if r.get("stderr_tail"):
                print(f"stderr   {r['pipeline']}:{r['sequence']}  {r['stderr_tail']}")
        print(f"smoke test: {'PASS' if all(ok) else 'FAIL'}, {sum(ok)} of {len(ok)} checks")
        return all(ok)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=str(ROOT / "docs" / "benchmarks.json"))
    p.add_argument("--frames", type=int)
    p.add_argument("--only", nargs="+", metavar="PIPELINE[:SEQUENCE]")
    p.add_argument("--draws", type=int, help="runs of each entry, instead of 5 for the camera pipelines and 1 for the others")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--keep", help="a folder for the trajectories, as TUM files")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--one", nargs=5, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.one:
        pipeline, sequence, n, result, draw = a.one
        score.to_json(measure(pipeline, sequence, int(n), a.keep, int(draw)), result)
        return
    if a.smoke:
        raise SystemExit(0 if smoke(a.frames or 200, a.jobs, a.keep) else 1)
    every = [(pipe, s) for pipe, seqs in RUNS.items() for s in seqs]
    todo = every if not a.only else [(pipe, s) for pipe, s in every if pipe in a.only or f"{pipe}:{s}" in a.only]
    unknown = [x for x in a.only or () if not any(x in (pipe, f"{pipe}:{s}") for pipe, s in every)]
    if unknown:
        p.error(f"no run {', '.join(unknown)}; there are {', '.join(f'{x}:{y}' for x, y in every)}")
    run(todo, a.out, a.frames, a.jobs, a.keep, a.draws)
    if Path(a.out).resolve() == ROOT / "docs" / "benchmarks.json":
        import benchmark_page
        benchmark_page.write()


if __name__ == "__main__":
    main()
