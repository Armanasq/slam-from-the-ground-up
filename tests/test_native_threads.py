"""Threads inside the kernels (_native/threads.h): any number of them gives the bits of one, again and again, also when two callers come at once and
after a fork. The answers themselves are checked in test_native_tree.py, test_native.py and the tests of each kernel, with one thread."""
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from slamfoundry import _native, ba, registration as rg
from test_native_bad_input import said, seeds

needs_registration = pytest.mark.skipif(_native.load("tree") is None or _native.load("registration") is None,
                                        reason="the kernels are not built or switched off")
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


@needs_registration
@pytest.mark.parametrize("n", ["1", "2", "3", "4", "9", "0", "-3", "", "many"])
def test_any_number_of_threads_gives_the_same_bits(alone, monkeypatch, n):
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", n)
    assert answers() == alone


@needs_registration
def test_a_hundred_repeats_give_the_same_bits(alone, monkeypatch):
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "4")
    assert all(answers() == alone for _ in range(100))


@needs_registration
def test_eigenvectors_are_the_same_bits_with_any_number_of_threads(monkeypatch):
    S = rng.normal(size=(3001, 3, 3))                            # one more than the lanes of the kernel divide
    eigh = _native.load("tree").eigh
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "1")
    alone = [a.tobytes() for a in eigh(S)]
    for threads in ("2", "3", "7"):
        monkeypatch.setenv("SLAMFOUNDRY_THREADS", threads)
        assert [a.tobytes() for a in eigh(S)] == alone


@needs_registration
def test_two_callers_at_once(alone, monkeypatch):
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "3")
    with ThreadPoolExecutor(4) as pool:
        assert all(a == alone for a in pool.map(lambda _: answers(), range(24)))


@needs_registration
def test_sums_equal_one_loop_by_hand():
    """GICP between equal covariances of I: H and g are sums that NumPy can do as well."""
    n = 5000
    p, q, eye = rng.normal(size=(n, 3)), rng.normal(size=(n, 3)), np.tile(np.eye(3), (n, 1, 1))
    H, g = _native.load("registration").gicp(p, eye, np.eye(3), q, eye, np.arange(n), np.arange(n))
    assert np.allclose(H[:3, :3], np.eye(3) * n / 2, rtol=1e-13) and np.allclose(g[:3], (p - q).sum(0) / 2, rtol=1e-10)
    assert np.allclose(g[3:], np.cross(p, p - q).sum(0) / 2, rtol=1e-10)


@needs_registration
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


# ---------- the kernels of the maps and of bundle adjustment ----------

def tsdf_answers():
    """Normals, blocks, voxels of an image and the beams of a scan; every array is large enough for several chunks."""
    k, rng = _native.load("tsdf"), np.random.default_rng(1)
    v, u = np.mgrid[0:200, 0:180]
    depth = 2.0 + 0.3 * np.sin(u / 17) + 0.2 * np.cos(v / 11) + rng.normal(0, 0.005, u.shape)
    depth[rng.random(u.shape) < 0.05] = 0
    K, T = (150.0, 150.0, 90.0, 100.0), np.eye(4)
    normal, cos = k.tangent_planes(depth, *K, 3)
    blocks = k.touched(depth, depth > 0, T, *K, 0.04, 0.08)
    assert len(blocks) > 200                                                 # several chunks of blocks
    ijk = np.stack([((blocks >> s) & (2 * 2 ** 20 - 1)) - 2 ** 20 for s in (42, 21, 0)], 1)
    D, G = np.zeros((2, len(blocks), 8, 8, 8), np.float32)
    k.fuse(D, G, np.arange(len(blocks)), ijk, 0.01, 0.04, T, *K, depth, normal, depth, cos)
    D2, G2 = np.zeros((2, 1, 8, 8, 8), np.float32)                           # every block in one place: added one after the other
    k.fuse(D2, G2, np.zeros(len(blocks), int), ijk, 0.01, 0.04, T, *K, depth, normal, depth, cos)
    beam = rng.normal(size=(20000, 3)) * [1, 1, 0.2]
    beam /= np.linalg.norm(beam, axis=1)[:, None]
    reach = rng.uniform(3, 12, (20000, 1))
    out = k.beams(beam * (reach - 0.5), beam * (reach + 0.5), beam * reach, beam, beam, rng.uniform(0.5, 1, 20000), 0.2, 0.5)
    assert len(out[0]) > 40000
    return b"".join(x.tobytes() for x in (normal, cos, blocks, D, G, D2, G2, *out))


def maps_answers():
    """Three scans into one map, and the evidence of one on its own."""
    k, rng = _native.load("maps"), np.random.default_rng(2)
    m, out = k.Tiles(0.2, 0.85, -0.4, -2.0, 3.5), []
    for step in range(3):
        o = np.array([step * 1.3, 0.1, 0.0])
        P = o + rng.normal(size=(5000, 3)) * [9, 7, 0.8]
        assert m.add(o, P)
        out += k.scan_update(o, P, 0.2)
    out += m.arrays()
    return b"".join(x.tobytes() for x in out)


def ba_answers():
    """Residuals, normal equations and Schur complement of a made-up problem in which some cameras see a point twice."""
    k, rng = _native.load("ba"), np.random.default_rng(3)
    C, P, m = 7, 1500, 9000
    ci, pj = rng.integers(0, C, m), rng.integers(0, P, m)
    T = np.tile(np.eye(4), (C, 1, 1))
    T[:, :3, 3] = rng.normal(0, 0.1, (C, 3))
    X, c = rng.normal(size=(P, 3)) - [0, 0, 6], np.tile([500.0, 0.01, 0.001], (C, 1))
    z, s = rng.normal(0, 50, (m, 2)), rng.uniform(0.5, 2, m)
    out = [k.bal_residual(T, X, c, z, s, ci, pj)]
    U, V, W, gc, gp = k.bal_normal(T, X, c, z, 1 / s, ci, pj)
    for cdim in (9, 6, 4):
        U2, W2, g2 = U[:, :cdim, :cdim] + 1e3 * np.eye(cdim), W[:, :cdim], gc[:, :cdim]
        Vi = k.inverse(V + 1e3 * np.eye(3))
        out += k.schur(U2, Vi, W2, ci, pj, g2, gp)
        out += k.schur_blocks(U2, Vi, W2, ci, pj, g2, gp, *ba.schur_pattern(ci, pj, C, P))
        form = k.Unformed(ci, pj, C, P, cdim)
        for scale in (2.0, 1.0):                                      # the second time in the memory of the first
            number = form.factor(scale * U2, Vi, W2, np.arange(C * cdim) % 11 != 3)
            assert number
            b = form.rhs(g2, gp, number)
            x, *end = form.solve(b, 1e-6, 50, number)
            assert end[0] > 3 and not end[3]
            out += b, x, np.array(end[1:3])
    Kp = np.array([[500.0, 0.1, 320.0], [0, 510.0, 240.0], [0, 0, 1]])
    zs = rng.normal(300, 50, (m, 3))
    zs[::7, 2] = np.nan
    for z3, base in ((zs, 0.5), (zs[:, :2], None)):
        out.append(k.pinhole_residual(T, -X, Kp, z3, base, s, ci, pj))
        out += k.pinhole_normal(T, -X, Kp, z3, base, s, rng.uniform(0.1, 1, m) if base else np.ones(m), ci, pj)
    return b"".join(x.tobytes() for x in (*out, U, V, W, gc, gp))


def lidar_answers():
    """A local map made and then grown, and on both the neighbours and the normal equations of queries that move as in a registration: searched
    afresh, from the kept candidates, and with planes that are there already. 3000 queries are many chunks."""
    k, rng, O = _native.load("lidar"), np.random.default_rng(6), np.zeros(3)
    A = rng.uniform(-8, 8, (20000, 3)) * [1, 1, 0.02]
    Q = A[::6][:3000] + rng.normal(0, 0.05, (3000, 3))
    first, grid = k.update(A[:15000], A[:0], 0.5, 8, O, 50.0)
    second, grown = k.update(first, A[15000:], 0.5, 8, O, 50.0, grid)
    out = [first, second]
    for g in (grid, grown):
        for step in (0, 1e-3, 1e-3, 0.3):
            out += g.query(Q + step, 5, 1.0)
            full, H, b, used = g.normal_equations(Q + step, 5, 1.0, 0.3, O, 0.1, 0.05)
            assert full >= used > 500
            out += [np.array([full, used]), H, b]
    return b"".join(x.tobytes() for x in out)


KERNELS = {"tsdf": tsdf_answers, "maps": maps_answers, "ba": ba_answers, "lidar": lidar_answers}


@pytest.mark.parametrize("name", KERNELS)
def test_maps_bundle_adjustment_and_lidar_give_the_same_bits(name, monkeypatch):
    if _native.load(name) is None:
        pytest.skip(f"the kernel {name} is not built")
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "1")
    one = KERNELS[name]()
    for n in ["2", "3", "4", "7", "9"] + ["4"] * 10:
        monkeypatch.setenv("SLAMFOUNDRY_THREADS", n)
        assert KERNELS[name]() == one, n


@pytest.mark.parametrize("name", KERNELS)
def test_two_callers_of_maps_bundle_adjustment_and_lidar(name, monkeypatch):
    if _native.load(name) is None:
        pytest.skip(f"the kernel {name} is not built")
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "1")
    one = KERNELS[name]()
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "3")
    with ThreadPoolExecutor(4) as pool:
        assert all(a == one for a in pool.map(lambda _: KERNELS[name](), range(8)))


@pytest.mark.parametrize("n", ["1", "4"])
def test_the_chunks_hand_a_refusal_on(n, monkeypatch):
    """A point that is not finite is found inside a chunk, on whichever thread has it."""
    k = _native.load("tsdf")
    if k is None:
        pytest.skip("the kernel tsdf is not built")
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", n)
    depth = np.full((200, 180), 2.0)
    depth[150, 7] = np.inf
    with pytest.raises(ValueError, match="not finite"):
        k.touched(depth, np.ones(depth.shape, bool), np.eye(4), 150.0, 150.0, 90.0, 100.0, 0.04, 0.08)
    P = np.random.default_rng(4).uniform(3, 6, (20000, 3))
    end = P + 0.3
    end[15000, 1] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        k.beams(P - 0.3, end, P, P, P, np.ones(len(P)), 0.2, 0.5)


# ---------- every function of every kernel, from two Python threads ----------

def own(args):
    return [a.copy() if isinstance(a, np.ndarray) else a for a in args]


def at_once(f, times=50):
    """f() `times` times in each of two threads that start together."""
    gate = threading.Barrier(2)

    def run(_):
        gate.wait()
        return [f() for _ in range(times)]
    with ThreadPoolExecutor(2) as pool:
        return [x for r in pool.map(run, range(2)) for x in r]


@pytest.mark.parametrize("name", _native.CPU)
def test_every_function_from_two_threads_at_once(name):
    """Each thread on its own object and arrays gets the bits of one caller, also what the call wrote into an argument. Then both on one
    object: an answer, or the refusal of an object in use. The inputs are small, so the bits seldom show a buffer that two callers share: it is
    tools/sanitize.py, where this is the test in which ThreadSanitizer meets every kernel, that reports one."""
    if _native.load(name) is None:
        pytest.skip(f"the kernel {name} is not built")
    for function, make, args in seeds(name):
        def fresh():
            mine = own(args)
            return said((make()(*mine), mine))
        alone = fresh()
        assert all(x == alone for x in at_once(fresh)), function
        shared = make()

        def on_one_object():
            try:
                shared(*own(args))
            except RuntimeError as e:
                assert "in use" in str(e), (function, e)
        at_once(on_one_object)
