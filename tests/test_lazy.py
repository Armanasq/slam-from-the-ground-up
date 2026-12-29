"""core/_lazy.py with two threads at the first use: the module's code, or the compiler, runs once and the other thread waits. A slow module
and a slow compiler stand in for cv2 and Numba, so that the two threads always meet."""
import subprocess
import sys
import threading
import time
import types

from slamfoundry.core import _lazy


def both(f):
    """f() in two threads, the second 0.1 s after the first; what each gave or raised."""
    got = [None, None]

    def run(k):
        time.sleep(0.1 * k)
        try:
            got[k] = f()
        except BaseException as e:
            got[k] = e
    threads = [threading.Thread(target=run, args=(k,)) for k in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    return got


def test_a_second_thread_waits_for_the_module(tmp_path, monkeypatch):
    (tmp_path / "slow_one.py").write_text("import time\nRUNS = globals().get('RUNS', 0) + 1\ntime.sleep(0.5)\nVALUE = 7\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "slow_one", raising=False)
    said = []
    m = _lazy.module("slow_one", on_load=lambda m: said.append(m.VALUE))
    assert both(lambda: (m.VALUE, m.RUNS)) == [(7, 1), (7, 1)]
    assert said == [7] and type(m) is types.ModuleType
    del sys.modules["slow_one"]


def test_a_second_thread_waits_for_the_compiler(monkeypatch):
    compiled = []

    def slow(**options):
        def deco(f):
            compiled.append(f.__name__)
            time.sleep(0.5)
            return lambda *a: f(*a)
        return deco
    monkeypatch.setattr(_lazy, "numba", lambda: types.SimpleNamespace(njit=slow))
    g = {"__name__": "made"}
    exec("from slamfoundry.core._lazy import njit\n@njit()\ndef double(x):\n    return 2 * x\n@njit()\ndef more(x):\n    return x + 1", g)
    first = g["double"]
    assert both(lambda: first(4)) == [8, 8] and sorted(compiled) == ["double", "more"]


def test_cv2_used_first_by_two_threads_at_once():
    """The case that failed: a fresh process, both threads at the first attribute of cv2."""
    code = """if 1:
        import threading
        from slamfoundry import vo
        gate, got = threading.Barrier(2), []
        def run():
            gate.wait()
            got.append(vo.cv2.getNumThreads())
        threads = [threading.Thread(target=run) for _ in range(2)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert got == [1, 1], got"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and not r.stderr, r.stderr
