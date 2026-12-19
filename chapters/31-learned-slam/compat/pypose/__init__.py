"""ch31 placeholder: DPVO imports pypose at module level for its loop closure, which ch31 does not run.
Any use of an attribute fails loudly."""


class _Unavailable:
    def __init__(self, *a, **k):
        raise RuntimeError("pypose is not installed; ch31 runs DPVO without loop closure")


def __getattr__(name):
    return _Unavailable
