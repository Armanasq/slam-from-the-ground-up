"""Threads inside the kernels (_native/threads.h): any number of them gives the bits of one, again and again, also when two callers come at once and
after a fork. The answers themselves are checked in test_native_tree.py and test_native.py, with one thread."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from slamfoundry import _native, registration as rg

pytestmark = pytest.mark.skipif(_native.load("tree") is None or _native.load("registration") is None, reason="the kernels are not built or switched off")
rng = np.random.default_rng(0)
P = np.r_[rng.uniform(-20, 20, (4000, 3)) * [1, 1, 0.01], rng.uniform(-20, 20, (3000, 3)) * [1, 0.01, 0.2]] + rng.normal(0, 0.02, (7000, 3))
Q = P[rng.permutation(7000)[:5000]] + rng.normal(0, 0.05, (5000, 3))
Q[::50] += 40.0                                                  # these find no neighbour


def answers():
    """Everything that runs on threads, as bytes: a search asked again and again, covariances, pairs, the sums of NDT and GICP."""
    tree, out = _native.load("tree").Tree(P), []
    out.append(tree.covariances(20))
    N = P / np.linalg.norm(P, axis=1)[:, None]
    for step in (0, 0.01, 0.3):
        out += tree.query(Q + step, 3, 2.0)
        normal, diff, jac, n = tree.pairs(Q, np.full(3, step), N, 2.0)
        assert 4000 < n < 5000
        out += normal[:n], diff[:n], jac[:n]
    src, tgt = rg.Cloud(Q[1:50]), rg.Cloud(P)
    i, j = np.repeat(np.arange(49), 100), np.arange(4900)
    out += _native.load("registration").gicp(src.P, src.C, np.eye(3), tgt.P, tgt.C, i, j)
    out += _native.load("registration").ndt(src.P, tgt.P, tgt.C, i, j)
    return b"".join(x.tobytes() for x in out)


@pytest.fixture(scope="module")
def alone():
    before = os.environ.pop("SLAMFOUNDRY_THREADS", None)
    yield answers()
    if before is not None:
        os.environ["SLAMFOUNDRY_THREADS"] = before


@pytest.mark.parametrize("n", ["1", "2", "3", "4", "9", "0", "-3", "", "many"])
def test_any_number_of_threads_gives_the_same_bits(alone, monkeypatch, n):
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", n)
    assert answers() == alone


def test_a_hundred_repeats_give_the_same_bits(alone, monkeypatch):
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "4")
    assert all(answers() == alone for _ in range(100))


def test_eigenvectors_are_those_of_numpy(monkeypatch):
    S = rng.normal(size=(3000, 3, 3))                            # not symmetric: NumPy reads the lower triangle, and so must this
    S[:1000] = np.einsum("nij,nkj->nik", S[:1000], S[:1000])
    S[5], S[6], S[7:50] = 0, np.eye(3), np.round(S[7:50])
    eigh, linalg = _native.load("tree").eigh, np.linalg._umath_linalg.__file__
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "1")
    assert eigh(S, linalg) is None
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "3")
    assert eigh(S, "/no/such/library.so") is None and eigh(S, _native.load("tree").__file__) is None
    got = eigh(S, linalg)
    if got is None:
        pytest.skip("this NumPy has another LAPACK, and does the work itself")
    assert all(np.array_equal(a, b) for a, b in zip(got, np.linalg.eigh(S)))


def test_two_callers_at_once(alone, monkeypatch):
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "3")
    with ThreadPoolExecutor(4) as pool:
        assert all(a == alone for a in pool.map(lambda _: answers(), range(24)))


def test_sums_equal_one_loop_by_hand():
    """GICP between equal covariances of I: H and g are sums that NumPy can do as well."""
    n = 5000
    p, q, eye = rng.normal(size=(n, 3)), rng.normal(size=(n, 3)), np.tile(np.eye(3), (n, 1, 1))
    H, g = _native.load("registration").gicp(p, eye, np.eye(3), q, eye, np.arange(n), np.arange(n))
    assert np.allclose(H[:3, :3], np.eye(3) * n / 2, rtol=1e-13) and np.allclose(g[:3], (p - q).sum(0) / 2, rtol=1e-10)
    assert np.allclose(g[3:], np.cross(p, p - q).sum(0) / 2, rtol=1e-10)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
def test_a_fork_starts_its_own_threads():
    code = """if 1:
        import os, sys
        os.environ["SLAMFOUNDRY_THREADS"] = "3"
        sys.path.insert(0, sys.argv[1])
        import test_native_threads as t
        first = t.answers()
        pid = os.fork()
        if pid == 0:
            os._exit(0 if t.answers() == first else 1)
        sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(rg.__file__)))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.dirname(root), os.environ.get("PYTHONPATH", "")])}
    assert subprocess.run([sys.executable, "-c", code, os.path.dirname(os.path.abspath(__file__))], env=env, timeout=120).returncode == 0
