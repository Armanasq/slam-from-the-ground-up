"""Compiled kernels (C++17, pybind11), each the twin of a NumPy function that stays the reference and the fallback.

A kernel is used when it has been built and is switched on. Off: SLAMKIT_NATIVE=0 in the environment, or `with off():`.
Rules for adding one (docs/plan/2026-12-24-native-kernels.md): the same inputs give the same outputs as the NumPy twin
(exactly, or to 1e-12 for sums of floats), it is at least 5 times faster on real input, and tests/test_native.py checks
the first of these. A kernel checks shapes and index ranges before it touches memory, and raises ValueError."""
import contextlib
import importlib
import os

_on = os.environ.get("SLAMKIT_NATIVE", "1") != "0"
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


@contextlib.contextmanager
def off():
    """Run the NumPy code inside this block."""
    global _on
    was, _on = _on, False
    try:
        yield
    finally:
        _on = was
