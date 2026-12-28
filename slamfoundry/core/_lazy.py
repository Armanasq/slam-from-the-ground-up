"""Deferred imports of the optional heavy dependencies (cv2, torch, numba), so that `import slamfoundry.<module>` works
without them and a missing one fails only when a function that needs it runs.

- module(name, on_load=None): the standard library's importlib.util.LazyLoader. The module object exists at once; its
  code runs at the first attribute access. on_load(m) runs right after that, so a process-wide setting such as
  cv2.setNumThreads(1) still takes effect before any use, whichever slamfoundry module touches cv2 first. A module that is
  not installed gives a stand-in that raises ImportError on first use.
- njit(**options): numba.njit(**options), applied at the first call. Every function in a module decorated with it is
  compiled at that moment, because a compiled function can only call another compiled function: numba resolves the
  name at compile time and must find a dispatcher there, not this wrapper. Where numba cannot be imported the functions
  run as they are written, with one warning.
- numba(): the numba module, or None, for a caller that has a faster way than the plain loop."""
import functools
import importlib.util
import sys
import warnings

_ON_LOAD = {}                       # module name -> callbacks still to run when its code executes


class _Then:
    """A loader that runs the original loader, then the registered callbacks."""
    def __init__(self, loader, name):
        self.loader, self.name = loader, name

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, m):
        self.loader.exec_module(m)
        for fn in _ON_LOAD.pop(self.name, []):
            fn(m)


def module(name, on_load=None):
    m = sys.modules.get(name)
    if m is not None:
        if on_load is not None:
            if type(m).__name__ == "_LazyModule":       # created lazily by an earlier call and not yet executed
                _ON_LOAD.setdefault(name, []).append(on_load)
            else:
                on_load(m)
        return m
    spec = importlib.util.find_spec(name)
    if spec is None:
        return _Missing(name)
    if on_load is not None:
        _ON_LOAD.setdefault(name, []).append(on_load)
    spec.loader = importlib.util.LazyLoader(_Then(spec.loader, name))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


class _Missing:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        raise ImportError(f"{self._name} is not installed; it is an optional dependency of slamfoundry (pyproject extras)")


_PENDING = {}                       # id(module globals) -> [(name, options)] to compile at the first call


@functools.lru_cache(maxsize=None)
def numba():
    """The numba module, or None where it cannot be imported: not installed, or installed and broken."""
    try:
        import numba
    except ImportError:
        return None
    return numba


def njit(**options):
    def deco(f):
        g = f.__globals__
        _PENDING.setdefault(id(g), []).append((f.__name__, options))

        @functools.wraps(f)
        def first_call(*args):
            nb = numba()
            if nb is None and id(g) in _PENDING:
                warnings.warn(f"Numba cannot be imported: the loops of {f.__module__} written for it run as plain Python. A LiDAR "
                              "registration without its compiled kernel then takes about 1 s per scan in place of 0.06 s (KITTI 00). "
                              "Install the extra `fast` or build the kernels", RuntimeWarning, stacklevel=2)
            for name, opts in _PENDING.pop(id(g), []):
                plain = g[name].__wrapped__
                g[name] = nb.njit(**opts)(plain) if nb else plain
            return g[f.__name__](*args)
        return first_call
    return deco
