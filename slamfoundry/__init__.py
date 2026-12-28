"""SLAMFoundry: the library the reader builds, one chapter at a time.

The modules live in layers (docs/architecture.md). Each also has a flat name, which is the public one: slamfoundry.vio is the
module slamfoundry.estimation.vio, one object under two names. A module is loaded when it is first asked for."""
import os
import sys

# One BLAS thread per process unless the caller chose a number. numpy and scipy each load their own OpenBLAS with a
# thread per core (63 threads in one process here); the chapters run many processes and pool workers at once, and
# slamfoundry's matrices are small, so those threads only contend. Measured on chapter 07's calibration under load: 1 thread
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
    "sensors": "camera exotic gnss imu preint",
    "optim": "certify factors graph learned opt robust solve",
    "frontend": "direct features minimal place registration twoview vo",
    "estimation": "assoc ba calib filters fusion lio vio",
    "mapping": "dynamic grid maps semantic tsdf",
    "pipeline": "lidar_slam odometry profile system",
    "evaluation": "compare eval exam reference repro score stress",
    "diagnostics": "consistency faults",
}
_HOME = {f"slamfoundry.{n}": f"slamfoundry.{layer}.{n}" for layer, names in _LAYERS.items() for n in names.split()}
_HOME["slamfoundry.lie"] = "slamfoundry.core.lie_single"     # slamfoundry.core.lie is the batched one


class _FlatNames:
    """Finds slamfoundry.<name> by importing its home and handing that very module to the import system, so that no half-filled module ever
    stands under the flat name. Another thread that imports at the same moment would take names from it."""
    @classmethod
    def find_spec(cls, name, path=None, target=None):
        return type(__spec__)(name, cls) if name in _HOME else None         # ModuleSpec, without importing importlib

    @staticmethod
    def create_module(spec):
        __import__(_HOME[spec.name])
        module = sys.modules[_HOME[spec.name]]
        spec.loader_state = module.__spec__                             # the import system writes `spec` over it; exec_module puts it back
        return module

    @staticmethod
    def exec_module(module):
        module.__spec__ = module.__spec__.loader_state

    @staticmethod
    def get_code(name):                                                 # asked for by python -m slamfoundry.vio
        raise ImportError(f"{name} is a library module, not a program. python -m slamfoundry shows what is installed")


sys.meta_path.insert(0, _FlatNames)                  # first: the finder of an editable install would look for slamfoundry/vio.py itself


def __getattr__(name):
    if f"slamfoundry.{name}" in _HOME:
        __import__(f"slamfoundry.{name}")
        return sys.modules[f"slamfoundry.{name}"]
    raise AttributeError(f"module 'slamfoundry' has no attribute {name!r}")


def __dir__():
    return sorted({n for n in globals() if n.startswith("__")} | {n.split(".")[1] for n in _HOME if "._" not in n} | set(_LAYERS))


__doc__ += "\n\nFrom the lowest layer to the highest:\n" + "\n".join(f"  {k:12}{v.replace('_lazy ', '')}" for k, v in _LAYERS.items())
