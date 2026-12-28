"""Compiled kernels (C++17, pybind11), each the twin of a NumPy function that stays the reference and the fallback.

A kernel is used when it has been built and is switched on. Off: SLAMFOUNDRY_NATIVE=0 in the environment, or `with off():`.
Rules for adding one (docs/native-kernels.md): the same inputs give the same outputs as the NumPy twin
(exactly, or to 1e-12 for sums of floats), it is at least 5 times faster on real input, and tests/test_native.py checks
the first of these. A kernel checks shapes and index ranges before it touches memory, and raises ValueError.

Some jobs also have a CUDA kernel (<name>_cuda.cu, built where nvcc is found). It runs only with SLAMFOUNDRY_CUDA=1: starting
CUDA costs each process time and memory. Do not fork a process that has used it; start new ones (spawn)."""
import contextlib
import importlib
import os

CPU = "ba", "chol", "direct", "features", "graph", "grid", "lidar", "maps", "msckf", "place", "preint", "registration", "tree", "tsdf", "window"   # <name>.cpp
CUDA = "ba", "features", "grid", "klt", "maps", "orb", "registration", "tsdf"                                         # <name>_cuda.cu
HOW = ("Build them with `python setup.py build_ext --inplace` in the repository and read what nvcc says: the nvcc on the PATH "
       "has to know this card. `python -m slamfoundry` shows what is there")

_on = os.environ.get("SLAMFOUNDRY_NATIVE", "1") != "0"
_cuda = os.environ.get("SLAMFOUNDRY_CUDA", "0") == "1"
_loaded = {}


def load(name):
    """The compiled module `name`, or None when it is switched off or was not built. Call it where the kernel is used,
    not at import, so that `off` works."""
    if not _on:
        return None
    if name not in _loaded:
        try:
            _loaded[name] = importlib.import_module(f"{__name__}.{name}")
        except ModuleNotFoundError:
            _loaded[name] = None
    return _loaded[name]


def cuda(name):
    """The CUDA module of kernel `name`, or None when it was not asked for. Asked for and not built is an error: the
    processor would do the work, and nobody would notice."""
    if not (_cuda and _on):
        return None
    kernel = load(f"{name}_cuda")
    if kernel is None:
        raise ImportError(f"SLAMFOUNDRY_CUDA=1, but slamfoundry._native.{name}_cuda is not built. {HOW}")
    return kernel


@contextlib.contextmanager
def off():
    """Run the NumPy code inside this block."""
    global _on
    was, _on = _on, False
    try:
        yield
    finally:
        _on = was
