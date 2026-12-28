"""python -m slamfoundry: what this installation can do, and what would make it slow or silent.

Ends with exit code 1 if something that was asked for does not work: a compiled kernel that is there and does not load, or
SLAMFOUNDRY_CUDA=1 without the CUDA kernels. What is only missing is listed and is no error."""
import importlib.metadata as meta
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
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
        on = _native._on and (kind == "C++" or _native._cuda)
        lines.append(f"{kind:5s} {'on ' if on else 'off'} built: {' '.join(built) or 'none'}" + (f"; not built: {' '.join(missing)}" if missing else ""))
        if kind == "CUDA" and _native._cuda and missing:
            bad.append("SLAMFOUNDRY_CUDA=1, but these kernels are not built: " + " ".join(missing) + ". " + _native.HOW)
    return lines, bad


def first_line(*cmd, last=False):
    if not shutil.which(cmd[0]):
        return f"{cmd[0]} not found"
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    out = (r.stdout or r.stderr).strip().splitlines() or ["no answer"]
    return out[-1 if last else 0]


def main():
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


if __name__ == "__main__":
    sys.exit(main())
