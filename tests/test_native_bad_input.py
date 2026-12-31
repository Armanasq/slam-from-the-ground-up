"""Every function of every C++ and CUDA kernel, given wrong shapes and types, NaN, empty, strided, unaligned and
read-only arrays and wild numbers. It may refuse with a Python exception and it may answer, but it may not end the process or hang. One process
per kernel, so that a crash is a failed test that names its input. The criterion is the one of docs/native-kernels.md, rule 5: shapes and index ranges are checked before memory is touched.
A build with -fsanitize=address,undefined sees reads that do not crash: tools/sanitize.py makes one and runs this file against it,
and with --cuda runs the CUDA kernels of this file under compute-sanitizer.
One kernel as a script: `python tests/test_native_bad_input.py <kernel> [first case]`."""
import inspect
import itertools
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import slamfoundry
from slamfoundry import _native
from slamfoundry.mapping import tsdf
from test_cuda import usable

OFF = 1 << 20


def seeds(name):
    """(function, make, arguments) for every function of kernel `name`: make() gives a fresh callable, arguments are ones it takes."""
    k = _native.load(name)
    rng = np.random.default_rng(0)
    r = rng.normal
    O, I3, I4 = np.zeros(3), np.eye(3), np.eye(4)
    K = np.array([[20.0, 0, 8], [0, 21.0, 6], [0, 0, 1]])
    out = []

    def add(function, args, make=None):
        out.append((function, make or (lambda f=getattr(k, function.split("@")[0], None): f), list(args)))

    def method(function, new, args):
        add(function, args, lambda: getattr(new(), function.split(".")[1].split("@")[0]))

    def poses(n):
        T = np.tile(I4, (n, 1, 1))
        T[:, :3, 3] = r(size=(n, 3)) * 0.1
        return T

    ci, pj = np.array([0, 1, 0, 1, 1]), np.array([0, 0, 1, 2, 2])
    spd = np.tile(np.eye(3) * 2, (3, 1, 1))

    def unformed():
        whole, seen, free = np.tile(9 * np.eye(6), (2, 1, 1)), r(size=(5, 6, 3)) * 0.1, np.ones(12, bool)
        def factored():
            form = k.Unformed(ci, pj, 2, 3, 6)
            form.factor(whole, spd, seen, free)
            return form

        def whole_cycle(*a):
            form = k.Unformed(*a)
            return form.solve(np.ones(12), 0.1, 20, form.factor(whole, spd, seen, free))
        add("Unformed.__init__", [ci, pj, 2, 3, 6], lambda: whole_cycle)
        method("Unformed.factor", lambda: k.Unformed(ci, pj, 2, 3, 6), [whole, spd, seen, free])
        method("Unformed.rhs", factored, [r(size=(2, 6)), r(size=(3, 3)), 1])
        method("Unformed.solve", factored, [np.ones(12), 0.1, 20, 1])

    if name == "ba":
        T, X, c = poses(2), r(size=(3, 3)) + [0, 0, 5], np.tile([100.0, 0.1, 0.01], (2, 1))
        add("bal_blocks", [np.tile(I4, (3, 1, 1)), X, np.tile(c[0], (3, 1)), r(size=(3, 2)), True])
        add("pinhole_blocks", [np.tile(I4, (3, 1, 1)), X, K, r(size=(3, 3)), 0.5, True])
        add("pinhole_blocks@mono", [np.tile(I4, (3, 1, 1)), X, K, r(size=(3, 2)), None, True])
        for cdim in (6, 4):
            add(f"normal_blocks@{cdim}", [r(size=(5, 2)), r(size=(5, 2, cdim)), r(size=(5, 2, 3)), np.ones(5), ci, pj, 2, 3])
        add("bal_residual", [T, X, c, r(size=(5, 2)), np.ones(5), ci, pj])
        add("bal_normal", [T, X, c, r(size=(5, 2)), np.ones(5), ci, pj])
        for at, z, b in (("", r(size=(5, 3)), 0.5), ("@mono", r(size=(5, 2)), None)):
            add(f"pinhole_residual{at}", [T, X, K, z, b, np.ones(5), ci, pj])
            add(f"pinhole_normal{at}", [T, X, K, z, b, np.ones(5), np.ones(5), ci, pj])
        add("inverse", [spd])
        add("schur", [np.tile(np.eye(6), (2, 1, 1)), spd, r(size=(5, 6, 3)), ci, pj, r(size=(2, 6)), r(size=(3, 3))])
        add("schur_blocks", [np.tile(np.eye(6), (2, 1, 1)), spd, r(size=(5, 6, 3)), ci, pj, r(size=(2, 6)), r(size=(3, 3)),
                             np.array([0, 2, 3]), np.array([0, 1, 1])])
        unformed()
        add("back_substitute", [spd, r(size=(5, 6, 3)), ci, pj, r(size=(3, 3)), r(size=12)])
    elif name == "chol":
        indptr, indices = np.array([0, 2, 4, 5], np.int32), np.array([0, 1, 1, 2, 2], np.int32)
        data, b = np.array([4.0, 1, 4, 1, 4]), np.ones(3)
        add("Cholesky.__init__", [indptr, indices], lambda: lambda p, i: (lambda s: s.solve(np.full(len(i), 1.0), np.ones(len(p) - 1)))(k.Cholesky(p, i)))
        method("Cholesky.solve", lambda: k.Cholesky(indptr, indices), [data, b])
        method("Cholesky.factor", lambda: k.Cholesky(indptr, indices), [data])

        def solved():
            c = k.Cholesky(indptr, indices)
            c.solve(data, b)
            return c
        add("Cholesky.again", [b], lambda: (lambda c: lambda rhs: c.again(rhs, c.factorisations))(solved()))
    elif name == "direct":
        image, U, X = rng.uniform(0, 255, (12, 16)), rng.uniform(2, 9, (5, 2)), r(size=(5, 3)) * 0.2 + [0, 0, 3]
        add("reference", [image, U, X, K])
        add("step", [image, rng.uniform(0, 255, 5), r(size=(5, 6)), X, K, I4, 0.0, 0.0, 9.0])
    elif name == "features":
        add("hamming", [rng.integers(0, 256, (4, 32), np.uint8), rng.integers(0, 256, (3, 32), np.uint8)])
        add("hamming@9", [rng.integers(0, 256, (4, 9), np.uint8), rng.integers(0, 256, (3, 9), np.uint8)])
        add("nearest", [rng.integers(0, 256, (4, 32), np.uint8), rng.integers(0, 256, (3, 32), np.uint8)])
        add("nearest@9", [rng.integers(0, 256, (4, 9), np.uint8), rng.integers(0, 256, (3, 9), np.uint8)])
    elif name == "graph":
        add("between", [poses(3), poses(3), poses(3), True, True])
        add("between@2d", [np.tile(I3, (3, 1, 1)), np.tile(I3, (3, 1, 1)), np.tile(I3, (3, 1, 1)), True, True])
    elif name == "grid":
        add("search", [-rng.uniform(0, 1, (10, 9)).astype(np.float32), rng.integers(0, 9, (3, 20, 2)), 3, 2])
    elif name == "klt_cuda":
        im, all_ = (np.kron(rng.integers(0, 256, (9, 12), np.uint8), np.ones((5, 5), np.uint8)) for _ in range(2))
        y, x = np.indices((40, 50), np.float32)
        a, b = k.Image(im), k.Image(im[:, ::-1].copy())
        add("Maps.__init__", [x, y], lambda: lambda *m: k.flow(k.Image(im, k.Maps(*m)), k.Image(im, k.Maps(*m)), x[:3, :2].copy()))
        add("Image.__init__", [im, k.Maps(x, y)], lambda: lambda *i: k.Image(*i).numpy())
        method("Image.numpy", lambda: a, [])
        add("flow", [a, b, rng.uniform(-30, 70, (20, 2)).astype(np.float32)])
        add("corners", [a, 10, 0.01, 5.0, all_])
    elif name == "features_cuda":
        add("nearest", [rng.integers(0, 256, (4, 32), np.uint8), rng.integers(0, 256, (3, 32), np.uint8)])
    elif name == "orb_cuda":
        add("orb", [rng.integers(0, 256, (80, 90), np.uint8), 50])
    elif name == "ba_cuda":
        T, X, c = poses(2), r(size=(3, 3)) + [0, 0, 5], np.tile([100.0, 0.1, 0.01], (2, 1))
        data = [T, X, c, r(size=(5, 2)), np.ones(5), ci, pj]

        def reduced():
            b = k.Bal(*data)
            b.linearise()
            b.reduce(1e-3, True)
            return b
        add("Bal.__init__", data, lambda: lambda *a: (lambda b: (b.cost(), b.linearise()))(k.Bal(*a)))
        for m in ("cost", "linearise", "accept", "points"):
            method(f"Bal.{m}", reduced, [])
        method("Bal.reduce", reduced, [1e-3, True])
        method("Bal.step", reduced, [r(size=18) * 1e-3, T, c, 1e-3, True])
        unformed()
    elif name == "grid_cuda":
        ref, values = rng.uniform(1, 3, (30, 2)), -rng.uniform(0, 1, (3, 3)).astype(np.float32)
        add("match", [ref, ref[:20] - 2, np.array([0.0, 0.1]), np.array([2.0, 2.0, 0.0]), np.zeros(2), (60, 60), 0.1, 0.01, values, -2.0, 4, 2, 4])
    elif name == "maps_cuda":
        P = rng.uniform(-1, 1, (20, 3))

        def tiles():
            t = k.Tiles(0.1, 0.8, -0.4, -2.0, 3.5)
            t.add(O, P)
            return t
        add("Tiles.__init__", [0.1, 0.8, -0.4, -2.0, 3.5], lambda: lambda *a: (lambda t: (t.add(O, P), t.arrays()))(k.Tiles(*a)))
        method("Tiles.add", tiles, [O, P])
        method("Tiles.arrays", tiles, [])
    elif name == "registration_cuda":
        P, Q, I = r(size=(5, 3)), r(size=(4, 3)), np.tile(I3, (4, 1, 1))
        tree = _native.load("tree").Tree(Q)
        for how, C, A in (("gicp", np.tile(I3, (5, 1, 1)), I), ("point_to_plane", None, r(size=(4, 3)))):
            add(f"Match.__init__@{how}", [how, P, C, tree, A, 9.0], lambda: lambda *a: k.Match(*a).sums(I4))
        method("Match.sums", lambda: k.Match("ndt", P, None, tree, I, 9.0), [I4])
    elif name == "tsdf_cuda":
        depth, T = rng.uniform(1.0, 2.0, (6, 8)), I4
        D, G = rng.uniform(-1, 1, (2, 8, 8, 8)).astype(np.float32), np.ones((2, 8, 8, 8), np.float32)
        end = r(size=(5, 3))
        beam = end / np.linalg.norm(end, axis=1)[:, None]

        def volume(*steps):
            v = k.Volume(0.25, 0.8)
            v.room(64)
            for f in steps:
                f(v)
            return v
        image = [depth, np.ones((6, 8)), 20.0, 21.0, 4.0, 3.0, 2, 0.1]
        scan = [end, beam, -beam, np.ones(5), np.ones(5), np.zeros(3)]
        seen = (lambda v: v.image(*image), lambda v: v.image_blocks(T))
        scanned = (lambda v: v.scan(*scan), lambda v: v.scan_blocks())
        add("Volume.__init__", [0.25, 0.8], lambda: lambda *a: (lambda v: (v.room(2), v.get(2)))(k.Volume(*a)))
        method("Volume.room", volume, [4])
        add("Volume.put", [D, G, 2], lambda: lambda *a: (lambda v: (v.put(*a), v.get(2)))(volume()))
        method("Volume.get", lambda: volume(lambda v: v.put(D, G, 2)), [2])
        method("Volume.image", volume, image)
        method("Volume.image_blocks", lambda: volume(seen[0]), [T])
        add("Volume.add_image", [np.arange(64)], lambda: lambda i: (lambda v: (v.add_image(i[:len(v.image_blocks(T))]), v.get(64)))(volume(*seen)))
        method("Volume.scan", volume, scan)
        method("Volume.scan_blocks", lambda: volume(scanned[0]), [])
        add("Volume.add_scan", [np.arange(64)], lambda: lambda i: (lambda v: (v.add_scan(i[:len(v.scan_blocks())]), v.get(64)))(volume(*scanned)))
    elif name == "lidar":
        P = rng.uniform(-2, 2, (60, 3))
        add("keep_first", [P, 0.5])
        add("keep_central", [P, 0.5])
        add("voxel_means", [P, 0.5])
        add("update", [P[:40], P[40:], 0.5, 4.0, O, 9.0])
        grid = lambda: k.update(P, np.zeros((0, 3)), 0.5, 4.0, O, 9.0)[1]
        first, before = k.update(P[:40], P[:0], 0.5, 4.0, O, 9.0)
        add("update@grown", [first, P[40:], 0.5, 4.0, O, 9.0], lambda: lambda *a: k.update(*a, before))
        method("Grid.query", grid, [P[:7] + 0.01, 5, 1.0])
        method("Grid.normal_equations", grid, [P[:7] + 0.01, 5, 2.0, 0.3, O, 0.1, 0.05])
    elif name == "maps":
        P, keys = rng.uniform(-1, 1, (20, 3)), np.array([(OFF + i) << 42 | OFF << 21 | OFF for i in range(4)])
        add("scan_update", [O, P, 0.1])

        def tiles():
            t = k.Tiles(0.1, 0.8, -0.4, -2.0, 3.5)
            t.add(O, P)
            return t
        add("Tiles.__init__", [0.1, 0.8, -0.4, -2.0, 3.5], lambda: lambda *a: (lambda t: (t.add(O, P), t.arrays()))(k.Tiles(*a)))
        method("Tiles.add", tiles, [O, P])
        method("Tiles.integrate", tiles, [keys[:2], keys[2:]])
        method("Tiles.put", tiles, [keys, np.ones(4, np.float32)])
        method("Tiles.arrays", tiles, [])
    elif name == "msckf":
        T, R, p = I4.copy(), np.tile(I3, (4, 1, 1)), r(size=(4, 3)) * 0.1
        z = np.column_stack([rng.uniform(0, 16, (4, 2)), rng.uniform(0, 16, 4)])
        z[1, 2] = np.nan
        add("triangulate", [K, 0.5, T, R, p, z, np.array([0.1, 0.2, 3.0]), 5])
        add("rows", [K, 0.5, T, R, p, R, p, z, np.array([0.1, 0.2, 3.0]), 1.0, np.array([0, 6, 12, 0]), 18])
        add("propagate", [I3, *(r(size=3) for _ in range(7)), np.ones(15) * 1e-4, np.eye(21), 0.005, True, True])
    elif name == "place":
        add("similarity", [rng.uniform(0, 1, (5, 8)).astype(np.float32)])
    elif name == "preint":
        add("preintegrate", [r(size=(6, 3)), r(size=(6, 3)), 0.005, O, O, np.array([1e-3, 1e-2, 1e-5, 1e-4])])
    elif name == "registration":
        P, Mu, info = r(size=(5, 3)), r(size=(4, 3)), np.tile(I3, (4, 1, 1))
        i, j = np.array([0, 1, 2, 3, 4]), np.array([0, 1, 2, 3, 0])
        add("ndt", [P, Mu, info, i, j])
        add("gicp", [P, np.tile(I3, (5, 1, 1)), I3, Mu, info, i, j])
    elif name == "tree":
        P = r(size=(60, 3))

        add("eigh", [np.tile(np.eye(3), (70, 1, 1)) + 0.1])
        add("Tree.__init__", [P], lambda: lambda A: (lambda t: (t.query(P[:3], 4, 9.0), t.covariances(min(3, max(len(A), 1)))))(k.Tree(A)))
        method("Tree.query", lambda: k.Tree(P), [P[:7] + 0.01, 4, 1.0])

        def asked_twice():                                    # the second call takes the path with kept candidates
            t = k.Tree(P)
            t.query(P[:7], 4, 1.0)
            return t
        method("Tree.query@again", asked_twice, [P[:7] + 0.01, 4, 1.0])
        method("Tree.pairs", lambda: k.Tree(P), [P[:7] + 0.01, np.zeros(3), r(size=(60, 3)), 1.0])

        def paired_twice():
            t = k.Tree(P)
            t.pairs(P[:7], np.zeros(3), P, 1.0)
            return t
        method("Tree.pairs@again", paired_twice, [P[:7] + 0.01, np.zeros(3), r(size=(60, 3)), 1.0])
        method("Tree.covariances", lambda: k.Tree(P), [5])
        method("Tree.view", lambda: k.Tree(P), [])
    elif name == "tsdf":
        depth, T = rng.uniform(1.0, 2.0, (6, 8)), I4
        add("tangent_planes", [depth, 20.0, 21.0, 4.0, 3.0, 2])
        add("touched", [depth, depth > 1.2, T, 20.0, 21.0, 4.0, 3.0, 0.2, 0.8])
        start, end = np.zeros((5, 3)), r(size=(5, 3))
        add("beams", [start, end, end, end / np.linalg.norm(end, axis=1)[:, None], -end / np.linalg.norm(end, axis=1)[:, None], np.ones(5), 0.25, 0.5])
        D, G = np.zeros((2, 8, 8, 8), np.float32), np.ones((2, 8, 8, 8), np.float32)
        add("fuse", [D, G, np.array([0, 1]), np.array([[0, 0, 1], [0, 0, 2]]), 0.1, 0.4, T, 20.0, 21.0, 4.0, 3.0, depth,
                     np.tile([0.0, 0, -1], (6, 8, 1)), np.full((6, 8), -1.5), np.ones((6, 8))])
        D = (np.arange(8, dtype=np.float32) - 3.5)[None, :, None, None] * np.ones((2, 8, 8, 8), np.float32)
        first = OFF << 42 | OFF << 21 | OFF
        add("surface", [D, G, np.array([0, 1]), np.array([first, first + (1 << 42)]), 0.1, 0.0, *tsdf._triangles()])
    elif name == "window":
        x, l = r(size=(3, 21)) * 0.1, r(size=(4, 3)) + [0, 0, 5]
        z = rng.uniform(0, 16, (6, 3))
        z[2, 2] = np.nan
        a = [x, l, np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 2, 2, 3]), z, np.array([0, 1]), rng.uniform(0.1, 1, (2, 148)), np.ones(6) * 0.01,
             K, I4, 0.5, 1.0, 1.0]
        add("cost", a)
        add("reduce", [*a, 1e-4])
    return out


def functions(name):
    """The public functions, constructors and methods that the kernel has."""
    out = set()
    for a, x in vars(_native.load(name)).items():
        if a.startswith("_"):
            continue
        if inspect.isclass(x):
            out |= {f"{a}.{b}" for b, y in vars(x).items() if callable(y) and not b.startswith("_")}
            if (x.__init__.__doc__ or "").startswith("__init__("):           # a class that Python can build
                out.add(f"{a}.__init__")
        elif callable(x):
            out.add(a)
    return out


def packed(a):
    """a as a field of a packed record: the same numbers in C order, one byte off the alignment of its type."""
    record = np.zeros((), np.dtype([("flag", np.uint8), ("field", a.dtype, a.shape)]))
    record["field"] = a
    return record["field"]


def arrays(a):
    """(what, array) after one change of the array a."""
    last = a.shape[-1] if a.ndim else 0
    if len(a):
        yield "one row short", a[:-1].copy()
        yield "one row more", np.concatenate([a, a[:1]])
        yield "one row", a[:1].copy()
        yield "no rows", a[:0].copy()
        yield "first axis gone", np.asarray(a[0]).copy()
    if a.ndim >= 2 and last:
        yield "one column short", a[..., :-1].copy()
        yield "one column more", np.concatenate([a, a[..., :1]], -1)
        yield "no columns", a[..., :0].copy()
        yield "flat", a.ravel()
    yield "one axis more", a[None].copy()
    yield "no axes", np.zeros((), a.dtype)
    yield "all axes empty", np.zeros((0,) * a.ndim, a.dtype)

    def with_value(where, v):
        b = a.copy()
        if where == "all":
            b[...] = v
        elif b.size:
            b.flat[0 if where == "first" else -1] = v
        return b
    if a.dtype.kind == "f":
        for where, v in itertools.product(("first", "last", "all"), (np.nan, np.inf, -np.inf, 1e30, -1e30, 0.0, -1.0)):
            yield f"{where} {v}", with_value(where, v)
        if a.dtype == np.float64:
            for v in (1e300, -1e300, 1e-320):
                yield f"all {v}", with_value("all", v)
    elif a.dtype.kind in "iu":
        top = np.iinfo(a.dtype)
        for where, v in itertools.product(("first", "last", "all"), (-1, 0, 2, 3, 100, 1 << 20, (1 << 31) - 1, 1 << 42, top.min, top.max)):
            if top.min <= v <= top.max:
                yield f"{where} {v}", with_value(where, v)
    else:
        for v in (False, True):
            yield f"all {v}", with_value("all", v)
    for t in (np.float32, np.float64, np.int32, np.int64, np.uint8, np.uint64, bool, complex, object, str):
        if t != a.dtype:
            with np.errstate(all="ignore"):
                yield f"dtype {np.dtype(t).name}", np.where(np.isfinite(a), a, 0).astype(t) if a.dtype.kind == "f" else a.astype(t)
    yield "big endian", a.astype(a.dtype.newbyteorder(">"))
    yield "a list", a.tolist()
    yield "Fortran order", np.asfortranarray(a)
    if a.ndim and len(a):
        yield "every second row", np.repeat(a, 2, axis=0)[::2]
        yield "rows from the back", np.ascontiguousarray(a[::-1])[::-1]
    yield "unaligned", packed(a)
    frozen = a.copy()
    frozen.flags.writeable = False
    yield "read only", frozen
    for v in (None, "a", 1.5, {}):
        yield f"replaced by {v!r}", v


def scalars(x):
    for v in (0, 1, -1, 2, 3, 99, 100, 1 << 20, (1 << 31) - 1, -(1 << 31), 1 << 40, (1 << 63) - 1, 1 << 64, 0.5, 1e-320, 1e300, -1e300,
              np.nan, np.inf, -np.inf, None, "a"):
        yield f"= {v!r}", v
    if isinstance(x, bool):
        yield "= not", not x


def cases(args):
    """(what was done, the arguments): each argument changed alone, then all arrays at once."""
    yield "as it is", args
    for i, a in enumerate(args):
        changes = arrays(a) if isinstance(a, np.ndarray) else scalars(a)
        for what, b in changes:
            yield f"argument {i} {what}", [*args[:i], b, *args[i + 1:]]
    at = [i for i, a in enumerate(args) if isinstance(a, np.ndarray) and a.ndim and len(a)]
    for what, f in (("no rows", lambda a: a[:0].copy()), ("one row", lambda a: a[:1].copy()),
                    ("NaN", lambda a: np.full_like(a, np.nan) if a.dtype.kind == "f" else a), ("zeros", np.zeros_like)):
        yield f"every array {what}", [f(a) if i in at else a for i, a in enumerate(args)]
    for i, j in itertools.combinations(at, 2):
        yield f"arguments {i} and {j} no rows", [a[:0].copy() if n in (i, j) else a for n, a in enumerate(args)]


def child(name, first):
    """Run the cases from number `first` on, each announced before it runs, so that the last line names what ended the process."""
    if "libasan" not in os.environ.get("LD_PRELOAD", "") and os.name == "posix" and not name.endswith("_cuda"):       # CUDA reserves far more than that
        import resource                                        # a wild size becomes MemoryError in place of a machine out of memory
        resource.setrlimit(resource.RLIMIT_AS, (8 << 30, resource.getrlimit(resource.RLIMIT_AS)[1]))
    every = ((function, make, args, what, bad) for function, make, args in seeds(name) for what, bad in cases(args))
    for n, (function, make, args, what, bad) in enumerate(every):
        if n < first:
            continue
        print(f"case {n} {name}.{function}: {what}", flush=True)
        if hasattr(signal, "setitimer"):                       # its default action ends the process: a loop without end is a finding too.
            signal.setitimer(signal.ITIMER_PROF, 600 if "libasan" in os.environ.get("LD_PRELOAD", "") else 60)   # processor time, for a busy machine;
                                                       # under AddressSanitizer the slowest calls, 7 s without it, take 90 s
        call = make()
        try:
            call(*bad)
            answered = True
        except Exception as e:
            answered = False
            if what == "as it is":
                raise AssertionError(f"the seed of {name}.{function} is refused: {e}")
        print("answered" if answered else "refused", flush=True)
        if not answered:
            call(*args)                                        # the object has to work after a refusal


@pytest.mark.parametrize("name", [*_native.CPU, *(f"{n}_cuda" for n in _native.CUDA)])
def test_bad_input_is_refused_or_answered(name):
    if _native.load(name) is None or name.endswith("_cuda") and not usable(name[:-5]):
        pytest.skip(f"the kernel {name} is not built")
    assert {f.split("@")[0] for f, _, _ in seeds(name)} == functions(name), "a function without a seed"
    env = {**os.environ, "PYTHONPATH": str(Path(slamfoundry.__file__).parents[1]), "OPENBLAS_NUM_THREADS": "1"}
    ended, first = [], 0
    while len(ended) < 20:
        r = subprocess.run([sys.executable, __file__, name, str(first)], env=env, capture_output=True, text=True, timeout=900)
        if r.returncode == 0:
            break
        assert r.returncode != 1, r.stderr                 # an error of this file or of a seed, not an end of the process
        said = [line for line in r.stdout.splitlines() if line.startswith("case ")]
        assert said, r.stderr
        first = int(said[-1].split()[1]) + 1
        ended.append(f"{said[-1]} -> exit {r.returncode}\n{r.stderr[-600:]}")
    assert not ended, "\n".join(ended)


def said(x):
    """What a kernel gave back, as something that == compares bit for bit."""
    if isinstance(x, np.ndarray):
        return x.dtype.str, x.shape, x.tobytes()
    if isinstance(x, (tuple, list)):
        return tuple(map(said, x))
    if x is None or isinstance(x, (bool, int, float)):
        return x
    if hasattr(x, "query"):                                   # a tree or a grid: what it finds
        return said(x.query(np.zeros((1, 3)), 3, 1e9))
    return type(x).__name__                                   # a capsule: its pointer differs from run to run


@pytest.mark.parametrize("name", [*_native.CPU, *(f"{n}_cuda" for n in _native.CUDA)])
def test_unaligned_arrays_give_the_bits_of_aligned_ones(name):
    """Every function of every kernel, its arrays held as fields of packed records. The two arrays that a kernel changes in place cannot
    be copied for it, so there it has to refuse them and leave them as they were."""
    if _native.load(name) is None or name.endswith("_cuda") and not usable(name[:-5]):
        pytest.skip(f"the kernel {name} is not built")
    known = seeds(name)
    assert {f.split("@")[0] for f, _, _ in known} == functions(name), "a function without a seed"
    skewed = 0
    for function, make, args in known:
        for a in args:
            if isinstance(a, np.ndarray) and a.itemsize > 1:
                assert packed(a).flags.c_contiguous and not packed(a).flags.aligned          # the test's own premise, by NumPy
                skewed += 1
        in_place = 2 if function == "fuse" else 0                                            # D and G

        def run(change):
            given = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
            given = [change(a) if i >= in_place and isinstance(a, np.ndarray) else a for i, a in enumerate(given)]
            before = said(given)
            call = make()
            got = said(call(*given))
            state = getattr(getattr(call, "__self__", None), "arrays", None)              # a map that keeps what it was given
            assert said(given[in_place:]) == before[in_place:], f"{function} changed an argument"
            return got, said(given[:in_place]), said(state()) if state else None

        assert run(packed) == run(lambda a: a), function
        for i in range(in_place):
            given = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
            given[i] = packed(given[i])
            before = said(given)
            with pytest.raises(ValueError, match="aligned"):
                make()(*given)
            assert said(given) == before
    assert skewed or name.startswith(("features", "klt", "orb")), "nothing was skewed"       # bytes have no alignment


def test_a_search_whose_scores_cannot_be_counted_is_refused():
    """8078254 angles x (2 x 755563 + 1) x (2 x 755563 + 2) scores are 2^64 + 2015408: in 64 bits, a buffer for 2015408 (found by fuzzing sizes)."""
    if _native.load("grid") is None:
        pytest.skip("the kernel grid is not built")
    angles, w = 8078254, 755563
    assert angles * (2 * w + 1) * (2 * w + 2) - 2**64 == 2015408
    code = ("import numpy as np\nfrom slamfoundry import _native\ntry:\n    _native.load('grid').search(np.zeros((2, 2), np.float32), "
            f"np.zeros(({angles}, 1, 2), np.int64), {w}, 1)\nexcept ValueError as e:\n    print(e)\n")
    env = {**os.environ, "PYTHONPATH": str(Path(slamfoundry.__file__).parents[1])}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "too large" in r.stdout, (r.returncode, r.stdout, r.stderr)


def test_triangulation_with_a_huge_number_of_iterations_still_iterates():
    """5 * 429496730 is negative in 32 bits: the loop did not run and the start came back as the answer."""
    k = _native.load("msckf")
    if k is None:
        pytest.skip("the kernel msckf is not built")
    K, X = np.array([[400.0, 0, 320], [0, 400, 240], [0, 0, 1]]), np.array([0.3, -0.2, 4.0])
    p = np.array([[0.0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]])          # identity rotations, camera = body
    z = np.array([[400 * x / d + 320, 400 * y / d + 240, 400 * (x - 0.1) / d + 320] for x, y, d in X - p])      # pinhole by hand
    got = k.triangulate(K, 0.1, np.eye(4), np.tile(np.eye(3), (4, 1, 1)), p, z, [0.0, 0.0, 3.0], 429496730)
    assert np.abs(got - X).max() < 1e-9, got


if __name__ == "__main__":
    child(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
