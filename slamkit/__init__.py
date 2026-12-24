"""slamkit: the library the reader builds, one chapter at a time.

The modules live in layers (docs/architecture.md). Each also has a flat name, which is the public one: slamkit.vio is the
module slamkit.estimation.vio, one object under two names. A module is loaded when it is first asked for."""
import os
import sys

# One BLAS thread per process unless the caller chose a number. numpy and scipy each load their own OpenBLAS with a
# thread per core (63 threads in one process here); the chapters run many processes and pool workers at once, and
# slamkit's matrices are small, so those threads only contend. Measured on chapter 07's calibration under load: 1 thread
# 0.2-1.2 s, 4 threads 1.0-4.3 s, default 3.6-5.1 s, identical bits. Chapters that import numpy first still get the
# cap through threadpoolctl. ponytail: OPENBLAS/MKL only; OpenMP (torch, chapters 30-31) is left to the caller.
if "OPENBLAS_NUM_THREADS" not in os.environ and "MKL_NUM_THREADS" not in os.environ:
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1, user_api="blas")
    except ImportError:          # threadpoolctl comes with scikit-learn; without it only later imports are capped
        pass

# The layers, lowest first, with the flat names of their modules. A layer imports from the ones before it, never from a later one
# (tests/test_layers.py).
_LAYERS = {
    "core": "_lazy lie pose spline types",           # and core.lie, core.time, core.frames, which have no flat name
    "io": "datasets",
    "sensors": "camera exotic imu preint",
    "optim": "certify factors graph opt robust solve",
    "frontend": "direct features learned place registration twoview vo",
    "estimation": "assoc ba calib filters fusion lio vio",
    "mapping": "dynamic grid maps semantic",
    "pipeline": "profile system",
    "evaluation": "eval exam repro",
    "diagnostics": "consistency faults",
}
_HOME = {f"slamkit.{n}": f"slamkit.{layer}.{n}" for layer, names in _LAYERS.items() for n in names.split()}
_HOME["slamkit.lie"] = "slamkit.core.lie_single"     # slamkit.core.lie is the batched one


class _FlatNames:
    """Finds slamkit.<name> by importing its home and putting that module under the flat name as well."""
    @classmethod
    def find_spec(cls, name, path=None, target=None):
        return type(__spec__)(name, cls) if name in _HOME else None         # ModuleSpec, without importing importlib

    @staticmethod
    def create_module(spec):
        return None

    @staticmethod
    def exec_module(module):
        home = _HOME[module.__name__]
        __import__(home)
        sys.modules[module.__name__] = sys.modules[home]                # the import system takes what stands here


sys.meta_path.insert(0, _FlatNames)                  # first: the finder of an editable install would look for slamkit/vio.py itself


def __getattr__(name):
    if f"slamkit.{name}" in _HOME:
        __import__(f"slamkit.{name}")
        return sys.modules[f"slamkit.{name}"]
    raise AttributeError(f"module 'slamkit' has no attribute {name!r}")
