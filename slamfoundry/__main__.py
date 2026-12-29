"""python -m slamfoundry: what this installation can do, and what would make it slow or silent.
python -m slamfoundry score ref est: how good is one estimate, and does the reference hold? (slamfoundry.score)
python -m slamfoundry compare runs/ --ref ref/: is one system better than the other? (slamfoundry.compare)
python -m slamfoundry stress module:function: what does a system make of black images, missing frames, blocked scans? (slamfoundry.stress)
python -m slamfoundry odometry BAG -o out.txt: from a ROS bag to a trajectory, with a LiDAR or with two cameras and an IMU (slamfoundry.odometry)

The first ends with exit code 1 if something that was asked for does not work: a compiled kernel that is there and does not load, or
SLAMFOUNDRY_CUDA=1 without the CUDA kernels. What is only missing is listed and is no error. With SLAMFOUNDRY_CUDA=auto it says
whether the card or the processor is used."""
import argparse
import importlib.metadata as meta
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

from . import _native

EXTRAS = {"cv2": "labs: images, chapters 07 onward", "open3d": "labs: checks of the point-cloud chapters",
          "gtsam": "check: the second solver", "evo": "check: the second evaluator", "numba": "fast: lio (chapter 26)",
          "torch": "learned: chapter 31", "rosbags": "bags: ROS bags"}
DATA = "SLAM_KITTI", "SLAM_EUROC", "SLAM_EXTRA", "KITTI_DEVKIT"
AVX2 = {"Haswell", "Zen", "SkylakeX", "Cooperlake", "Sapphirerapids"}        # OpenBLAS's names for its code with AVX2 or more


def version(name):
    try:
        return meta.version(name)
    except meta.PackageNotFoundError:
        return "not installed"


def blas(cpu=Path("/proc/cpuinfo")):
    """The BLAS copies in this process, and a warning for each that runs old code on a processor with AVX2."""
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        return ["unknown (pip install threadpoolctl to see it)"], []
    import scipy.linalg                                                      # loads SciPy's own copy
    info = [i for i in threadpool_info() if i["user_api"] == "blas"]
    avx2 = cpu.exists() and " avx2" in cpu.read_text()
    slow = [i for i in info if avx2 and i["internal_api"] == "openblas" and i.get("architecture") not in AVX2]
    return ([f"{i['internal_api']} {i['version']}, code for {i.get('architecture', '?')}, {i['num_threads']} threads" for i in info],
            [f"OpenBLAS {i['version']} does not know this processor and runs code for {i['architecture']}. Matrix products can be "
             "several times slower. OPENBLAS_CORETYPE=Haswell, set before Python starts, corrects it and changes last digits"
             for i in slow])


def kernels():
    """Lines about the kernels, and the errors of those that are there and do not load."""
    lines, bad = [], []
    for kind, names in (("C++", _native.CPU), ("CUDA", tuple(f"{n}_cuda" for n in _native.CUDA))):
        built, missing = [], []
        for name in names:
            if importlib.util.find_spec(f"slamfoundry._native.{name}") is None:
                missing.append(name)
                continue
            try:
                importlib.import_module(f"slamfoundry._native.{name}")
                built.append(name)
            except ImportError as e:
                bad.append(f"kernel {name} is built and does not load: {e}")
        on, auto = _native._on and (kind == "C++" or bool(_native._cuda)), ""
        if kind == "CUDA" and on and _native._cuda == "auto":
            on = _native.card()
            auto = "; SLAMFOUNDRY_CUDA=auto: " + ("the card" if on else "the processor (no card answers, or no CUDA kernel is built)")
        lines.append(f"{kind:5s} {'on ' if on else 'off'} built: {' '.join(built) or 'none'}" + (f"; not built: {' '.join(missing)}" if missing else "") + auto)
        if kind == "CUDA" and _native._cuda is True and missing:
            bad.append("SLAMFOUNDRY_CUDA=1, but these kernels are not built: " + " ".join(missing) + ". " + _native.HOW)
    return lines, bad


def first_line(*cmd, last=False):
    if not shutil.which(cmd[0]):
        return f"{cmd[0]} not found"
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    out = (r.stdout or r.stderr).strip().splitlines() or ["no answer"]
    return out[-1 if last else 0]


def read(path):
    """A trajectory file: TUM lines, the same with stamps in nanoseconds as ORB-SLAM3 writes them, or a ground truth csv of EuRoC."""
    from .core.types import Trajectory
    from .io import euroc, tum
    lines = [l for l in path.read_text().splitlines() if l.strip() and l[0] != "#"]
    if not lines:
        return None
    if "," in lines[0]:
        t, d = euroc._table(path, len(lines[0].split(",")))
        return Trajectory(t, euroc._poses(d[:, :3], d[:, 3:7]))
    try:
        t = np.array([float(l.split()[0]) for l in lines])
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    steps = np.diff(t)[np.diff(t) > 0]                         # KITTI's nanoseconds begin at 0; a day between two poses is no trajectory
    out = tum.read_trajectory(path, ns=np.median(steps) > 1e5 if len(steps) else t[0] > 1e15)
    return out if out is not None and len(out) else None


def compare_files(argv):
    p = argparse.ArgumentParser(prog="python -m slamfoundry compare", description="Is one system better than the other, or can these runs not tell?",
                                epilog="Exit code: 0 with a verdict, 3 if the runs cannot tell, 2 for a mistake in the call or the files.")
    p.add_argument("runs", type=Path, help="folder <system>/<sequence>/<run>, each run a trajectory file (TUM format; stamps in s or ns) or a folder that holds one named --file")
    p.add_argument("--ref", type=Path, required=True, help="folder with <sequence>.txt (TUM) or <sequence>.csv (EuRoC) for each sequence")
    p.add_argument("--systems", nargs=2, metavar=("A", "B"), help="which two, if runs/ holds more")
    p.add_argument("--file", default="f_traj.txt", help="name of the trajectory in a run's folder (default %(default)s, ORB-SLAM3's)")
    p.add_argument("--align", default="se3", choices=("se3", "sim3", "yaw", "none"), help="sim3 for one camera without scale, yaw where gravity is known (default %(default)s)")
    p.add_argument("--error", default="ate_m", choices=("ate_m", "ate_deg", "rpe_m", "rpe_deg", "kitti_percent", "kitti_deg"),
                   help="the one error the verdict is about: positions (ate_m, the default), attitudes (ate_deg), the motion over one frame (rpe_m, rpe_deg) "
                        "or KITTI's drift (kitti_percent, kitti_deg)")
    p.add_argument("--max-dt", type=float, default=0.01, help="poses this close in time are a pair, s (default %(default)s)")
    p.add_argument("--cover", type=float, default=0.9, help="a run that covers less of the reference counts as failed (default %(default)s)")
    p.add_argument("--ref-clock", type=float, default=0.0, help="how far the reference's clock may be off, s: a verdict has to survive it")
    p.add_argument("--registry", type=Path, metavar="CSV", help="what each sequence was used for (sequence, use, by, date, note): says whether the verdict rests on development data")
    p.add_argument("--json", type=Path, metavar="FILE", help="the verdict and, per run, its losses (score.losses with a gap of 1 s), as JSON")
    a = p.parse_args(argv)
    if a.json and not a.json.resolve().parent.is_dir():
        p.error(f"{a.json.resolve().parent} is no folder")
    from .evaluation import compare
    folders = lambda d: sorted(x.name for x in d.iterdir() if x.is_dir()) if d.is_dir() else p.error(f"{d} is no folder")
    names = a.systems or folders(a.runs)
    if len(names) != 2:
        p.error(f"{a.runs} holds {len(names)} systems ({', '.join(names)}); choose two with --systems. Of many pairs, one in twenty wins by chance")
    notes, X = [], ({}, {})
    for name, out in zip(names, X):
        for seq in folders(a.runs / name):
            files = [f / a.file if f.is_dir() else f for f in sorted((a.runs / name / seq).iterdir()) if f.name[0] != "."]
            out[seq] = []
            for f in files:
                try:
                    with warnings.catch_warnings(record=True) as said:
                        warnings.simplefilter("always")
                        out[seq].append(read(f))
                    notes += [f"{name}, {seq}: {w.message}" for w in said]
                except (OSError, ValueError, OverflowError) as e:
                    out[seq].append(None)
                    notes.append(f"{name}, {seq}: {f.name if f.exists() else f} cannot be read: {e}")
    refs = {}
    for seq in {**X[0], **X[1]}:
        f = next((f for f in (a.ref / f"{seq}.txt", a.ref / f"{seq}.csv") if f.exists()), None)
        if f is None:
            p.error(f"no {seq}.txt or {seq}.csv in {a.ref}")
        refs[seq] = read(f)
    try:
        r = compare.compare(*X, refs, tuple(names), a.align, a.max_dt, a.cover, a.ref_clock, a.registry, a.error)
    except (ValueError, OSError) as e:
        p.error(str(e))
    r.notes = notes + r.notes
    print(r)
    if a.json:
        write_json(a.json, r, X, refs, names, a.align, a.max_dt)
    return 3 if r.answer == "cannot tell" else 0


def write_json(path, verdict, X, refs, names, align, max_dt):
    """The verdict's fields and, for every run that was read, its losses."""
    from dataclasses import asdict
    from .evaluation import score
    runs = []
    for name, of in zip(names, X):
        for seq, trajectories in of.items():
            for k, t in enumerate(trajectories):
                row = {"system": name, "sequence": seq, "run": k + 1, "losses": None}
                try:
                    if t is not None:
                        row["losses"] = score.losses(refs[seq], t, align=align, max_diff=max_dt)
                except (ValueError, np.linalg.LinAlgError) as e:
                    row["why_not"] = str(e)
                runs.append(row)
    score.to_json({**asdict(verdict), "runs": runs}, path)


def delta_of(text):
    """"10f" or "0.5m" as (number, is it metres)."""
    try:
        value = float(text[:-1])
        if text[-1] not in "fm" or not 0 < value < np.inf or text[-1] == "f" and value != int(value):
            raise ValueError
    except (ValueError, IndexError):
        raise argparse.ArgumentTypeError(f"{text!r}: a whole number of frames such as 1f, or metres such as 10m") from None
    return value, text[-1] == "m"


def score_files(argv):
    p = argparse.ArgumentParser(prog="python -m slamfoundry score", description="How good is an estimate against a reference, and does the reference hold?",
                                epilog="Files: TUM (stamps in s or ns), a ground truth csv of EuRoC, or KITTI poses. Exit code: 0, 1 if an estimate "
                                       "could not be read or matched, 2 for a mistake in the call or the reference.")
    p.add_argument("ref", type=Path, help="the reference")
    p.add_argument("est", type=Path, nargs="+", help="one or more estimates of it")
    p.add_argument("--align", default="se3", choices=("se3", "sim3", "yaw", "none"), help="sim3 for one camera without scale, yaw where gravity is known (default %(default)s)")
    p.add_argument("--delta", type=delta_of, default=(1, False), metavar="1f|10m", help="distance of the two poses of the relative error, frames or metres of path (default 1f)")
    p.add_argument("--max-diff", type=float, default=0.01, help="poses this close in time are a pair, s (default %(default)s)")
    p.add_argument("--plot", type=Path, metavar="FILE", help="path and error over time, .pdf or .png (needs Matplotlib)")
    p.add_argument("--table", type=Path, metavar="FILE", help="one row per estimate, .csv, .md or .tex")
    p.add_argument("--losses", type=float, nargs="?", const=1.0, metavar="S", help="count the stretches of more than S seconds without a pose (default 1) and score the pieces between")
    p.add_argument("--offset", action="store_true", help="the ATE over time offsets of -50 to +50 ms, and a warning if the best is not 0")
    p.add_argument("--json", type=Path, metavar="FILE", help="everything, --losses and --offset included, as JSON")
    a = p.parse_args(argv)
    if a.losses is not None and not a.losses > 0:
        p.error("--losses is a time in seconds, above 0")
    if not 0 <= a.max_diff < np.inf:
        p.error("--max-diff is a time in seconds, not negative")
    if a.table and a.table.suffix not in (".csv", ".md", ".tex"):
        p.error(f"{a.table}: a table is .csv, .md or .tex")
    for out in (a.plot, a.table, a.json):
        if out and not out.resolve().parent.is_dir():
            p.error(f"{out.resolve().parent} is no folder")
    if a.plot and importlib.util.find_spec("matplotlib") is None:
        p.error("--plot needs Matplotlib (the extra `labs`)")
    from .evaluation import score

    def load(path):
        poses = score.kitti_file(path)
        out = read(path) if poses is None else poses
        if out is None:
            raise ValueError(f"{path}: no poses")
        return out
    try:
        ref = load(a.ref)
    except (OSError, ValueError, OverflowError) as e:
        p.error(f"the reference cannot be read: {e}")
    results, rows, failed, more = [], [], 0, []

    def beyond(est, e):
        """--losses and --offset of one estimate: print what was asked for, keep for --json what can be had."""
        for key, asked, take, text in (("losses", a.losses is not None, lambda: score.losses(ref, est, None, a.losses or 1.0, a.align, a.max_diff), score.losses_text),
                                       ("offset", a.offset, lambda: score.offsets(ref, est, a.align), score.offsets_text)):
            if not (asked or a.json):
                continue
            try:
                if not (hasattr(ref, "stamps") and hasattr(est, "stamps")):
                    raise ValueError("needs stamps")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")                           # the text says it
                    e[key] = take()
                if asked:
                    print(text(e[key]))
            except (ValueError, np.linalg.LinAlgError) as err:
                e[key] = {"why_not": str(err)}
                if asked:
                    print(f"  {key}: {err}")

    for path in a.est:
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            try:
                est, extra = load(path), {}
                r = score.score(ref, est, a.align, *a.delta, a.max_diff)
                r.name = str(path)
                results.append(r)
                print(r)
                beyond(est, extra)
                more.append(extra)
            except (OSError, ValueError, OverflowError, np.linalg.LinAlgError) as e:
                r, failed = (str(path), str(e)), 1
                print(f"{path}: FAILED: {e}")
                more.append({})
        rows.append(r)
        for w in said:
            print(f"  note    {w.message}")
    if a.table:
        score.table(rows, a.table)
    if a.json:
        score.to_json([{**row, **extra} for row, extra in zip(score.rows(rows), more)], a.json)
    if a.plot and results:
        try:
            score.plot(results, a.plot)
        except ValueError as e:                                             # an ending Matplotlib cannot write
            p.error(f"{a.plot}: {e}")
    return failed


def stress_of(argv):
    p = argparse.ArgumentParser(prog="python -m slamfoundry stress", description="What does a system make of a bad recording? (slamfoundry.stress)",
                                epilog="The function takes nothing and returns (system, recording, ref). It is your code and is run as it is. "
                                       "Exit code: 0, 1 if a case raised or could not be scored, 2 for a mistake in the call.")
    p.add_argument("case", metavar="MODULE:FUNCTION", help="in a module that Python can import")
    p.add_argument("--fault", action="append", metavar="NAME[=S]", help="black, dropped, blocked, imu_gap or time_offset, with its length in s; "
                   "may be repeated (default: all that the recording's streams allow)")
    p.add_argument("--seed", type=int, default=0, help="places the faults (default %(default)s)")
    p.add_argument("--gap", type=float, default=1.0, help="a loss is this long without a pose, s (default %(default)s)")
    p.add_argument("--align", default="se3", choices=("se3", "sim3", "yaw", "none"))
    p.add_argument("--json", type=Path, metavar="FILE", help="the table as JSON")
    a = p.parse_args(argv)
    if a.json and not a.json.resolve().parent.is_dir():
        p.error(f"{a.json.resolve().parent} is no folder")
    from .evaluation import stress
    faults = None
    try:
        if a.fault:
            faults = [(n, float(v)) if eq else n for n, eq, v in (f.partition("=") for f in a.fault)]
        module, _, name = a.case.partition(":")
        system, recording, ref = getattr(importlib.import_module(module), name)()
        r = stress.stress(system, recording, ref, faults, a.seed, a.align, a.gap)
    except (ImportError, AttributeError, TypeError, ValueError, OSError) as e:
        p.error(f"{a.case}: {e}")
    print(r)
    if a.json:
        r.json(a.json)
    return int(any(x["error"] for x in r.rows))


def odometry_of(argv):
    p = argparse.ArgumentParser(prog="python -m slamfoundry odometry", description="A trajectory from a ROS bag: from a LiDAR, or from two cameras and an IMU if --cameras is given.",
                                epilog="Exit code: 0 with a trajectory, 2 for a mistake in the call or a bag that cannot be used. Needs the extra `bags`.")
    p.add_argument("bag", type=Path, help="a .bag file, the folder of a ROS 2 recording, or its .mcap or .db3 file")
    p.add_argument("-o", "--out", type=Path, required=True, help="the trajectory, TUM format")
    p.add_argument("--lidar", metavar="TOPIC", help="the point clouds, if the bag holds more than one topic of them")
    p.add_argument("--voxel", type=float, help="LiDAR: one point per so many metres is matched (default: chosen by the number of points it leaves)")
    p.add_argument("--no-deskew", action="store_true", help="LiDAR: the scans are corrected for the motion during a sweep already, though their points carry times")
    p.add_argument("--cameras", type=Path, metavar="YAML", help="Kalibr's camchain-imucam.yaml; cam0 is the left camera")
    p.add_argument("--imu-noise", type=Path, metavar="YAML", help="Kalibr's imu.yaml")
    p.add_argument("--images", nargs=2, metavar=("LEFT", "RIGHT"), help="topics of the cameras (default: those in the camchain)")
    p.add_argument("--imu", metavar="TOPIC", help="topic of the IMU (default: that in imu.yaml, or the only one)")
    p.add_argument("--limit", type=int, metavar="N", help="stop after N scans or image pairs, for a quick look")
    a = p.parse_args(argv)
    if (a.cameras is None) != (a.imu_noise is None) or a.cameras is None and (a.images or a.imu) or a.cameras and (a.lidar or a.voxel or a.no_deskew):
        p.error("either a LiDAR (--lidar, --voxel, --no-deskew) or cameras with an IMU (--cameras and --imu-noise, --images, --imu)")
    if a.voxel is not None and not a.voxel > 0 or a.limit is not None and a.limit < 1:
        p.error("--voxel and --limit are positive")
    if not a.out.resolve().parent.is_dir():
        p.error(f"{a.out.resolve().parent} is no folder")
    from .io import tum
    from .pipeline import odometry
    try:
        traj, notes = odometry.stereo_inertial(a.bag, a.cameras, a.imu_noise, *(a.images or (None, None)), a.imu, a.limit) if a.cameras else \
            odometry.lidar(a.bag, a.lidar, a.voxel, limit=a.limit, deskew=not a.no_deskew)
    except (ValueError, ImportError, OSError) as e:
        p.error(str(e))
    tum.write_trajectory(a.out, traj)
    steps = np.linalg.norm(np.diff(traj.T[:, :3, 3], axis=0), axis=1)
    print(f"{len(traj)} poses of {traj.child} over {(int(traj.stamps[-1]) - int(traj.stamps[0])) / 1e9:.1f} s, {steps.sum():.2f} m of path, written to {a.out}")
    for n in notes:
        print("note:", n)
    return 0


def main(argv=()):
    if argv and argv[0] == "score":
        return score_files(argv[1:])
    if argv and argv[0] == "compare":
        return compare_files(argv[1:])
    if argv and argv[0] == "stress":
        return stress_of(argv[1:])
    if argv and argv[0] == "odometry":
        return odometry_of(argv[1:])
    if argv:
        print(__doc__)
        return 2
    print(f"slamfoundry {version('slamfoundry')} in {Path(__file__).parent}")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {version('scipy')}, {platform.platform()}")
    copies, warnings = blas()
    for line in copies:
        print("BLAS  ", line)
    lines, bad = kernels()
    for line in lines:
        print("kernels", line)
    if shutil.which("nvcc") or shutil.which("nvidia-smi"):
        print("CUDA   ", first_line("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"))
        print("CUDA   ", shutil.which("nvcc"), "|", first_line("nvcc", "--version", last=True))
    dists = meta.packages_distributions()
    for name, use in EXTRAS.items():
        dist = dists.get(name, [name])[0]                                    # cv2 comes in four packages
        found = importlib.util.find_spec(name) is not None
        print(f"{'found  ' if found else 'missing'} {name:7s}{version(dist) if found else '':14s} {use}")
    for name in DATA:
        path = os.environ.get(name)
        print(f"data    {name:13s}", "not set" if not path else path if Path(path).is_dir() else f"{path}: NO SUCH FOLDER")
        if path and not Path(path).is_dir():
            bad.append(f"{name} names a folder that is not there")
    for line in warnings:
        print("WARNING", line)
    for line in bad:
        print("ERROR  ", line)
    return 1 if bad else 0


def command():
    """The program slamfoundry that pip installs."""
    sys.exit(main(sys.argv[1:]))


if __name__ == "__main__":
    command()
