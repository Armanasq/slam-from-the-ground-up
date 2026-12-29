"""Speed of each compiled kernel against its NumPy twin on real input, and of the job a user runs around it.

Run on an idle core: OPENBLAS_NUM_THREADS=1 taskset -c 2 python tools/native_speed.py [features ...]
The two are timed in turn (best of 7), so that a change of load hits both. Bars, set before any kernel was timed: kernel
at least 5 times faster, job at least 1.5 times. A kernel under either bar is deleted. The outputs are compared here
too, on the same real input.

usage: python tools/native_speed.py --check [--store] [--only CASE ...] [--repeats N] [--plant FACTOR] [--file PATH]

The check: has a kernel become slower? A fixed set of made-up inputs, no data needed, under a minute (storing: under three). Of every case the ratio of the
kernel's CPU time to its NumPy twin's, on this machine, the two timed in turns, is compared with the ratio stored in
tools/speed_ratios.json (--store writes it). Ratios and no milliseconds, so that the stored numbers mean something elsewhere; they still
hang on the processor and on NumPy's build, so on another machine store them first, from a commit that is trusted. --plant 1.3 makes every
call into a kernel 1.3 times as long, to see that the check notices.

The rule: a case is over when its ratio is more than sqrt(1.3) = 1.14 times the stored one, the middle between no change and the
slowdown to be found. A case that is over is measured again after the other cases, and if still over a third time, each at least 10 s after
its reading before; it is reported as slower only if all three are over. A ratio moves between moments on a machine with other work, so the
three are not taken in one. A ratio is the least of 9 kernel times over the least of 9 NumPy times, the kernel called as often as fills
5 ms. A stored ratio is the middle one of 5, taken in five rounds over all cases. A case has to spend most of its time inside the kernel
(three quarters or more), or a slower kernel cannot be seen.

The check passes its own test if a planted slowdown of 1.3 is found in every case and 20 repeats without one report nothing, which takes
about a quarter of an hour: python tools/native_speed.py --check --repeats 20"""
import argparse
import contextlib
import copy
import ctypes
import json
import os
import platform
import sys
import time
import timeit
from unittest import mock

if "--check" in sys.argv:                                               # one thread on both sides: a ratio of CPU times of this thread
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "SLAMFOUNDRY_THREADS")})
    os.environ["SLAMFOUNDRY_CUDA"] = "0"

import numpy as np

from slamfoundry import _native, ba, datasets, features, lie, lio, vio


def race(f, n=7):
    """Best processor time (s) of f with the kernels and without, interleaved, and the two results. Processor time, because other
    programs on the core lengthen the wall time of whichever side they meet."""
    t_nat, t_np = [], []
    for _ in range(n):
        t = time.process_time(); a = f(); t_nat.append(time.process_time() - t)
        with _native.off():
            t = time.process_time(); b = f(); t_np.append(time.process_time() - t)
    return min(t_nat), min(t_np), a, b


def row(name, what, bar, t_nat, t_np, equal):
    ok = t_np / t_nat >= (bar or 0) and equal
    print(f"{name:9s} {what:46s} {1e3 * t_np:9.2f} -> {1e3 * t_nat:8.2f} ms  {t_np / t_nat:5.1f} x (bar {bar or 'none'})  "
          f"{'equal' if equal else 'DIFFERENT'}  {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def run_features():
    """hamming and nearest against NumPy, and nearest against the code it replaces (the matrix from the kernel, a partial sort in NumPy).
    The job matches two images both ways: that code needed one matrix, nearest goes through all pairs twice."""
    import cv2
    ims = [cv2.imread(str(datasets.kitti_dir("00") / "image_0" / f"{k:06d}.png"), 0) for k in (0, 1)]
    d1, d2 = (cv2.ORB_create(2000).detectAndCompute(im, None)[1] for im in ims)
    a, b, x, y = race(lambda: features.hamming(d1, d2))
    ref = np.array([[m.distance for m in r] for r in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=1)])[:, 0]
    assert np.array_equal(x.min(1), ref), "the nearest distances differ from OpenCV's"
    ok = row("features", f"hamming, {len(d1)} x {len(d2)} ORB, KITTI 00", 5, a, b, np.array_equal(x, y))
    a, b, x, y = race(lambda: features.nearest(d1, d2))
    ok &= row("features", "nearest, the two of every row", 5, a, b, all(map(np.array_equal, x, y)))

    def against(new, old):                              # both compiled, in turns, best processor time of 7
        t, out = np.zeros((7, 2)), [None, None]
        for r in range(7):
            for k, f in enumerate((new, old)):
                t0 = time.process_time(); out[k] = f(); t[r, k] = time.process_time() - t0
        return *t.min(0), *out

    a, b, x, y = against(lambda: features.nearest(d1, d2), lambda: features.knn(features.hamming(d1, d2)))
    ok &= row("features", "nearest against hamming kernel and knn", 1.5, a, b, all(map(np.array_equal, x, y)))

    def job():
        (i12, dist), (i21, _) = features.nearest(d1, d2), features.nearest(d2, d1, 1)
        return i12[features.ratio_test(dist) & features.mutual(i12[:, 0], i21[:, 0]), 0]

    def matrix_job():
        D = features.hamming(d1, d2)
        (i12, dist), (i21, _) = features.knn(D), features.knn(D.T, 1)
        return i12[features.ratio_test(dist) & features.mutual(i12[:, 0], i21[:, 0]), 0]
    a, b, x, y = against(job, matrix_job)
    return row("features", "job: match two images (ratio, mutual)", 1.5, a, b, np.array_equal(x, y)) and ok


def race_cuda(f, n=7):
    """race, with the CUDA kernels against the fastest CPU code: best times, transfer included, after a call to warm up."""
    times = ([], [])
    for k in range(n + 1):
        for side in (1, 0):
            _native._cuda = bool(side)
            t = time.perf_counter(); out = f(); times[1 - side].append(time.perf_counter() - t)
            a, b = (out, None) if side else (a, out)
    return min(times[0][1:]), min(times[1][1:]), a, b


def run_features_cuda():
    """Two images, matched both ways: the card against the CPU kernel of features.nearest."""
    import cv2
    ims = [cv2.imread(str(datasets.kitti_dir("00") / "image_0" / f"{k:06d}.png"), 0) for k in (0, 1)]
    d1, d2 = (cv2.ORB_create(2000).detectAndCompute(im, None)[1] for im in ims)

    def job():
        (i12, dist), (i21, _) = features.nearest(d1, d2), features.nearest(d2, d1, 1)
        return i12, dist, i12[features.ratio_test(dist) & features.mutual(i12[:, 0], i21[:, 0]), 0]
    a, b, x, y = race_cuda(job)
    ref = np.array([[m.distance for m in r] for r in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)])
    assert np.array_equal(x[1], ref), "the two nearest distances differ from OpenCV's"
    return row("cuda", "job: match two images (ratio, mutual)", 1.5, a, b, all(np.array_equal(p, q) for p, q in zip(x, y)))


def run_orb_cuda(first=1000, n=20):
    """vo.orb_features on both images of n frames, one image at a time. The twin is OpenCV on one core."""
    import cv2
    from slamfoundry import vo
    ims = [cv2.imread(str(datasets.kitti_dir("00") / side / f"{k:06d}.png"), 0) for k in range(first, first + n) for side in ("image_0", "image_1")]
    a, b, x, y = race_cuda(lambda: [vo.orb_features(im) for im in ims])
    return row("orb_cuda", f"job: vo.orb_features, {len(ims)} images of KITTI 00", 5, a, b, all(p.tobytes() == q.tobytes() for u, v in zip(x, y) for p, q in zip(u, v)))


def run_klt_cuda(seq="V2_01_easy", n=100):
    """vio.StereoTracker on n rectified image pairs of a flight, the images sent to the card included. The twin is OpenCV on one core."""
    import cv2
    from slamfoundry import vo
    maps, *_ = vo.euroc_rectify(seq)
    t, files, *_ = features.euroc_camera_poses(seq)
    ims = [[cv2.remap(cv2.imread(q, 0), *m, cv2.INTER_LINEAR) for q, m in zip((str(f), str(f).replace("cam0", "cam1")), maps)] for f in files[:n]]
    off = vo.stereo_row_offset(*ims[0])

    def job():
        return vio.klt_tracks(((x, *im) for x, im in zip(t, ims)), off)
    a, b, x, y = race_cuda(job)
    same = len(x) == len(y) > 0 and all(np.asarray(u).tobytes() == np.asarray(v).tobytes() for p, q in zip(x, y) for u, v in zip(p, q))
    return row("klt_cuda", f"job: vio.klt_tracks, {n} pairs of {seq}", 1.5, a, b, same)


def _gtsam_normal_equations(p, s):
    """H, g and the cost of a BAL problem from GTSAM's own factor, in the coordinates of slamfoundry.ba (cameras first).
    GTSAM's camera looks along +z, so its pose is the inverse of F T_CW with F = diag(1, -1, -1, 1), and the measured y
    changes sign. A step d = (rho, theta) of T_CW moves that inverse by -Ad(F T_CW) d, rotation first in GTSAM."""
    import gtsam
    F, C, P = np.diag([1.0, -1, -1, 1]), len(s.T), len(s.X)
    g, v, order = gtsam.NonlinearFactorGraph(), gtsam.Values(), gtsam.Ordering()
    A = np.zeros((9 * C + 3 * P,) * 2)
    A[9 * C:, 9 * C:] = np.eye(3 * P)
    for i, (T, c) in enumerate(zip(F @ s.T, s.c)):
        v.insert(i, gtsam.PinholeCameraCal3Bundler(gtsam.Pose3(np.linalg.inv(T)), gtsam.Cal3Bundler(*c, 0, 0)))
        order.push_back(i)
        swap = np.eye(6)[[3, 4, 5, 0, 1, 2]]
        A[9 * i:9 * i + 6, 9 * i:9 * i + 6] = -gtsam.Pose3(T).AdjointMap() @ swap
        A[9 * i + 6:9 * i + 9, 9 * i + 6:9 * i + 9] = np.eye(3)
    for j, X in enumerate(s.X):
        v.insert(C + j, X)
        order.push_back(C + j)
    unit = gtsam.noiseModel.Unit.Create(2)
    for i, j, z in zip(p.ci, p.pj, p.z):
        g.add(gtsam.GeneralSFMFactorCal3Bundler(np.array([z[0], -z[1]]), unit, int(i), C + int(j)))
    H, b = g.linearize(v).hessian(order)
    return A.T @ H @ A, -A.T @ b, g.error(v)


def _damped_step(p, s, mu=1e-3):
    """The first Levenberg-Marquardt step of ba.solve with camera 0 held, and the damped blocks it solves."""
    U, V, W, gc, gp = ba.normal_blocks(p, s)
    U, V = (B + mu * np.einsum("nii->ni", B)[:, :, None] * np.eye(B.shape[1]) for B in (U, V))
    free = ba.free_mask(len(U), U.shape[1], [0])
    return np.concatenate(ba.schur_solve(U, V, W, p.ci, p.pj, gc, gp, free)), (U, V, W, gc, gp), free


def _apart(x, y, D):
    """Relative difference of two steps, in units where the diagonal D of H is 1."""
    q = np.sqrt(D)
    return np.linalg.norm(q * (x - y)) / np.linalg.norm(q * y)


def _jacobians_apart(got, ref, X):
    size = np.linalg.norm(ref[2], axis=2)[:, :, None]
    turn = size * np.linalg.norm(X, axis=1)[:, None, None]
    column = np.linalg.norm(ref[1][:, :, 6:], axis=1)[:, None]
    d = [np.abs(a - b) for a, b in zip(got, ref)]
    mono = size == 0                                                          # the zero row of a missing right pixel
    parts = [d[0] / (1 + np.abs(ref[0])), d[2] / (size + mono), d[1][:, :, :3] / (size + mono),
             d[1][:, :, 3:6] / (turn + mono), d[1][:, :, 6:] / column]
    return max(float(x.max(initial=0.0)) for x in parts)


def _damped_step_cuda(p, s, mu=1e-3):
    """_damped_step on the GPU. The blocks, which the caller builds its own answer from, are the CPU's."""
    _, H, free = _damped_step(p, s, mu)
    at = ba._LinearCuda(_native.load("ba_cuda"), p, s, free, "marquardt")
    at.linearise()
    at.step(mu)
    return np.r_[at.dc, at.card.points()[3].ravel()], H, free


def _bal(name):
    return ba.read_bal(os.path.join(os.environ["SLAM_EXTRA"], f"bal/{name}-pre.txt.bz2"))


def _known_steps(label, name, p, s, step, n_small=300):
    """Whether step(p, s), the first damped step, is that of two other solvers. Bars set before the first run."""
    diag = lambda U, V: np.r_[np.einsum("nii->ni", U).ravel(), np.einsum("nii->ni", V).ravel()]

    # Known answer on a small part of the data: the step from GTSAM's normal equations, solved dense, to 1e-8. GTSAM
    # gives an observation behind its camera zero error, so those points are out.
    depth = np.einsum("nj,nj->n", s.T[p.ci, 2, :3], s.X[p.pj]) + s.T[p.ci, 2, 3]
    points = np.setdiff1d(np.arange(len(s.X)), p.pj[depth >= 0])
    points = points[::len(points) // n_small]                                # spread out, so that every camera sees some
    k = np.flatnonzero(np.isin(p.pj, points))
    small, s_small = ba.BA(p.ci[k], np.searchsorted(points, p.pj[k]), p.z[k]), ba.State(s.T, s.X[points], s.c)
    x, (U, V, *_), free = step(small, s_small)
    H, g, F = _gtsam_normal_equations(small, s_small)
    D = np.diag(H).copy()
    f = np.r_[free, np.ones(3 * len(points), bool)]
    y, q = np.zeros(len(D)), 1 / np.sqrt(D[f])
    y[f] = q * np.linalg.solve((H + 1e-3 * np.diag(D))[np.ix_(f, f)] * q[:, None] * q, -q * g[f])
    e, e_cost = _apart(x, y, diag(U, V)), abs(ba.solve(small, s_small, max_iter=0)[1]["cost"][0] / F - 1)
    print(f"{label:9s} {name}, {len(points)} points: the step is {e:.1e} from GTSAM's (bar 1e-8), the cost {e_cost:.1e} "
          "(bar 1e-12)")
    ok = e <= 1e-8 and e_cost <= 1e-12

    # The same on all the data against SciPy's sparse solve of the whole system, no elimination
    from scipy.sparse.linalg import spsolve
    x, (U, V, W, gc, gp), free = step(p, s)
    f = np.r_[free, np.ones(gp.size, bool)]
    D, H = diag(U, V), ba.full_hessian(U, V, W, p.ci, p.pj)[f][:, f]
    q, y = 1 / np.sqrt(D[f]), np.zeros(len(D))
    y[f] = q * spsolve(H.multiply(q[:, None]).multiply(q).tocsc(), -q * np.r_[gc.ravel(), gp.ravel()][f])
    e = _apart(x, y, D)
    print(f"{label:9s} {name}, all points: the step is {e:.1e} from the full sparse solve's (bar 1e-8)")
    return ok and e <= 1e-8


def run_ba(name="problem-21-11315"):
    p, s = _bal(name)
    ok = _known_steps("ba", name, p, s, _damped_step)
    x, (U, V, W, gc, gp), free = _damped_step(p, s)
    D = np.r_[np.einsum("nii->ni", U).ravel(), np.einsum("nii->ni", V).ravel()]

    # Jacobians and residuals. Scale of an entry: the norm of its row of d r / d X, for a rotation times |X|, for an
    # intrinsic the norm of its column (tests/test_native_ba.py)
    a, b, x, y = race(lambda: ba.bal_blocks(s.T[p.ci], s.X[p.pj], s.c[p.ci], p.z))
    e = _jacobians_apart(x, y, s.X[p.pj])
    print(f"ba        largest difference in the Jacobians {e:.1e}; residuals "
          f"{'equal bit for bit' if np.array_equal(x[0], y[0]) else 'differ in the last bits'}")
    ok &= row("ba", f"Jacobians of {len(p.ci)} BAL observations", 5, a, b, e <= 1e-12)
    a, b, x, y = race(lambda: ba.bal_blocks(s.T[p.ci], s.X[p.pj], s.c[p.ci], p.z, jac=False))
    print(f"ba        residuals alone {1e3 * b:.2f} -> {1e3 * a:.2f} ms, {b / a:.1f} x")
    st = ba.synthetic_scene(n_cams=80, n_pts=1000, stereo=True)
    q, s1 = st["prob"], st["init"]
    a, b, x, y = race(lambda: ba.pinhole_blocks(s1.T[q.ci], s1.X[q.pj], q.K, q.z, q.b))
    ok &= row("ba", f"Jacobians of {len(q.ci)} stereo observations", 5, a, b, _jacobians_apart(x, y, s1.X[q.pj]) <= 1e-12)

    given = copy.copy(p)                                                     # the sum alone, on the same Jacobians
    out = p.blocks(s)
    given.blocks = lambda s: out
    a, b, x, y = race(lambda: ba.normal_blocks(given, s))
    dU, dV = np.sqrt(np.einsum("nii->ni", y[0])), np.sqrt(np.einsum("nii->ni", y[1]))
    r = np.linalg.norm(out[0])
    scales = (dU[:, :, None] * dU[:, None], dV[:, :, None] * dV[:, None], dU[p.ci][:, :, None] * dV[p.pj][:, None],
              dU * r, dV * r)
    e = max(float((np.abs(i - j) / k).max()) for i, j, k in zip(x, y, scales))
    print(f"ba        largest difference in the normal equations: {e:.1e} of sqrt(H_ii H_jj) or sqrt(H_ii) |r|")
    ok &= row("ba", f"sum of {len(p.ci)} observations", 5, a, b, e <= 1e-12)

    at = ba._Linear(p, s, ba.L2, ba.free_mask(len(s.T), 9), "marquardt")
    a, b, x, y = race(lambda: (at.linearise(), at.H)[1])
    e = max(float((np.abs(i - j) / k).max()) for i, j, k in zip(x, y, scales))
    print(f"ba        the same in one loop with the Jacobians: {e:.1e}")
    ok &= row("ba", f"normal equations of {len(p.ci)} observations", 5, a, b, e <= 1e-12)
    a, b, x, y = race(lambda: p.residual(s))
    ok &= row("ba", "whitened residuals", 5, a, b, float((np.abs(x - y) / (1 + np.abs(p.z))).max()) <= 1e-12)

    k = _native.load("ba")
    a, b, x, y = race(lambda: (_native.load("ba").inverse if _native.load("ba") else np.linalg.inv)(V))
    print("ba        the inverse is judged by the reduced matrix below, which it goes into")
    ok &= row("ba", f"inverse of {len(V)} point blocks", 5, a, b, True)

    S0 = ba.reduced_camera_matrix(U, V, W, p.ci, p.pj)[0]
    S, _ = k.schur(U, k.inverse(V), W, p.ci, p.pj, gc, gp)
    q = 1 / np.sqrt(np.diag(S0))
    e = float((np.abs(S - S0) * q[:, None] * q).max())
    a, b, x, y = race(lambda: np.concatenate(ba.schur_solve(U, V, W, p.ci, p.pj, gc, gp, free)))
    print(f"ba        largest difference in the reduced matrix: {e:.1e} of sqrt(S_ii S_jj), in the step "
          f"{_apart(x, y, D):.1e}")
    ok &= row("ba", f"schur_solve, {len(U)} cameras, {len(V)} points", 5, a, b, e <= 1e-12)

    a, b, (sx, x), (sy, y) = race(lambda: ba.solve(p, s, max_iter=10), 3)
    e = max(abs(i / j - 1) for i, j in zip(x["cost"], y["cost"]))
    print(f"ba        largest relative difference of a cost in 10 iterations {e:.1e}, final reprojection error "
          f"{np.sqrt(2 * x['cost'][-1] / len(p.ci)):.9f} and {np.sqrt(2 * y['cost'][-1] / len(p.ci)):.9f} px")
    return row("ba", "job: ba.solve, 10 iterations", 1.5, a, b, e <= 1e-9 and len(x["cost"]) == len(y["cost"])) and ok


def _bal_sim(C, P, seen, seed=0):
    """A BAL problem of C cameras 1 m apart in a row and P points, each seen by `seen` neighbouring cameras, and a start
    some centimetres away."""
    rng = np.random.default_rng(seed)
    first = rng.integers(0, C - seen + 1, P)
    ci, pj = (first[:, None] + np.arange(seen)).ravel(), np.repeat(np.arange(P), seen)
    T = lie.exp_se3(np.c_[-np.arange(C), rng.normal(0, 0.3, (C, 2)), rng.normal(0, 0.03, (C, 3))])
    X = np.c_[first + seen / 2 + rng.uniform(-4, 4, P), rng.uniform(-4, 4, P), rng.uniform(-30, -10, P)]
    c = np.tile([800.0, -0.05, 0.01], (C, 1))
    z = ba.bal_blocks(T[ci], X[pj], c[ci], 0.0, jac=False) + rng.normal(0, 0.5, (len(ci), 2))
    return ba.BA(ci, pj, z), ba.State(T @ lie.exp_se3(rng.normal(0, 0.003, (C, 6))), X + rng.normal(0, 0.05, X.shape), c)


def run_ba_cuda(name="problem-21-11315"):
    """The whole of ba.solve on a BAL problem, against the C++ kernels; the sums and the costs against NumPy."""
    p, s = _bal(name)
    C, P, m, card = len(s.T), len(s.X), len(p.ci), _native.load("ba_cuda")
    _native._cuda = True
    ok = _known_steps("ba_cuda", name, p, s, _damped_step_cuda)

    def sums(mu=1e-3):
        b = card.Bal(s.T, s.X, s.c, p.z, p.s, p.ci, p.pj)
        U, gc, g_max, h_max = b.linearise()
        return U, gc, b.points()[1], b.points()[2], np.array([g_max, h_max]), *b.reduce(mu, True)
    got = sums()
    with _native.off():
        U, V, W, gc, gp = ba.normal_blocks(p, s)
        hU, hV = np.einsum("nii->ni", U), np.einsum("nii->ni", V)
        S, Y, *_ = ba.reduced_camera_matrix(*(B + 1e-3 * h[:, :, None] * np.eye(B.shape[1]) for B, h in ((U, hU), (V, hV))),
                                            W, p.ci, p.pj)
        ref = U, gc, gp, hV, np.array([np.abs(gp).max(), hV.max()]), S, Y @ gp.ravel() - gc.ravel()
        size = np.sqrt(2 * ba.cost(p, s))
    dU, dV, dS = np.sqrt(hU), np.sqrt(hV), np.sqrt(np.diag(S))
    scales = dU[:, :, None] * dU[:, None], dU * size, dV * size, hV, ref[4], dS[:, None] * dS, dU.ravel() * size
    e = [float((np.abs(x - y) / k).max()) for x, y, k in zip(got, ref, scales)]
    same = all(np.array_equal(x, y) for x, y in zip(got, sums()))
    print(f"ba_cuda   largest difference from NumPy (bar 1e-12): U {e[0]:.1e}, gradient {max(e[1:3]):.1e}, reduced matrix "
          f"{e[5]:.1e}, its right-hand side {e[6]:.1e}; two runs {'equal in bits' if same else 'DIFFERENT'}")
    ok &= max(e) <= 1e-12 and same

    a, b, (sx, x), (sy, y) = race_cuda(lambda: ba.solve(p, s, max_iter=10))
    _native._cuda = True
    again = ba.solve(p, s, max_iter=10)
    same = x == again[1] and all(np.array_equal(i, j) for i, j in zip(sx, again[0]))
    with _native.off():
        sz, z = ba.solve(p, s, max_iter=10)
    e = max(abs(i / j - 1) for i, j in zip(x["cost"], z["cost"]))
    rms = [np.sqrt(2 * h["cost"][-1] / m) for h in (x, y, z)]
    print(f"ba_cuda   largest relative difference of a cost from NumPy in 10 iterations {e:.1e} (bar 1e-9), final "
          f"reprojection error {rms[0]:.9f}, C++ {rms[1]:.9f}, NumPy {rms[2]:.9f} px; two runs "
          f"{'equal in bits' if same else 'DIFFERENT'}; load {os.getloadavg()[0]:.0f}")
    good = e <= 1e-9 and len(x["cost"]) == len(z["cost"]) and same
    ok &= row("ba_cuda", f"job: ba.solve, 10 iterations, {C} x {P}, {m}", 1.5, a, b, good)

    smallest, ba._CUDA_MIN = ba._CUDA_MIN, 0
    for size in ((6, 100, 5), (8, 200, 5), (20, 400, 5), (20, 600, 5), (20, 1000, 5), (50, 20000, 10)):
        q, s1 = _bal_sim(*size)
        a, b, (_, x), (_, y) = race_cuda(lambda: ba.solve(q, s1, max_iter=10), 5)
        e = max(abs(i / j - 1) for i, j in zip(x["cost"], y["cost"]))
        print(f"ba_cuda   simulated, {size[0]} x {size[1]}, {len(q.ci)} observations: {1e3 * b:.1f} -> {1e3 * a:.1f} ms, "
              f"{b / a:.1f} x, costs {e:.0e} from C++")
        ok &= e <= 1e-9
    ba._CUDA_MIN, _native._cuda = smallest, False
    return ok


def landmarks_over(calls, got, ref):
    """Rule 2 for landmarks. got, ref: the kernel's and NumPy's answers to triangulate(*args, **kw) for each of calls.
    Returns the relative differences, a mask of those over 1e-12, and for each of these the ratio of the difference to
    the most that a last-bit change of the start X0 moves NumPy's own answer (20 random directions). Allowed: 10."""
    d = np.array([np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(got, ref)])
    rng, ratio = np.random.default_rng(0), []
    with _native.off():
        for i in np.flatnonzero(~(d <= 1e-12)):
            (cam, Rs, ps, z, X0), kw = calls[i]
            moved = max(np.linalg.norm(vio.triangulate(cam, Rs, ps, z, np.nextafter(X0, X0 + rng.choice([-1, 1], 3)), **kw)
                                       - ref[i]) for _ in range(20)) / np.linalg.norm(ref[i])
            ratio.append(d[i] / moved if moved > 1e-12 else np.inf)       # NumPy's answer is stable: no allowance
    return d, ~(d <= 1e-12), np.array(ratio)


def run_msckf():
    """The three kernels on every input they get in 100 keyframes of V2_01, and the filter around them.

    What each comparison asks: Phi and P 1e-12 relative; the landmarks what landmarks_over says; the positions of the job
    1e-6 m. A track of wrong matches can run off to 1e4 m and more, where the answer is not defined to 1e-12."""
    import slamfoundry_pipelines as sp
    tr, cam, x0, imu, ref = sp._euroc(200)
    calls, tri, rows, prop = {"tri": [], "rows": [], "prop": []}, vio.triangulate, vio.Filter._feature_rows, vio.Filter.propagate

    def frozen(f):
        g = vio.Filter(f.state(), f.P, f.noise, f.cam, f.n_clones, f.fej)
        g.p_fe, g.v_fe, g.clones = f.p_fe, f.v_fe, [list(c) for c in f.clones]
        return g

    def keep(name, f, first=lambda x: x):
        def g(*a, **k):
            calls[name].append(((first(a[0]), *a[1:]), k))
            return f(*a, **k)
        return g

    def filt():
        return np.array([x.p for x in vio.run_msckf(tr, cam, x0, np.diag(sp.X0_SD ** 2), imu, fej=True)[1]])
    vio.triangulate = keep("tri", tri)
    vio.Filter._feature_rows, vio.Filter.propagate = keep("rows", rows, frozen), keep("prop", prop, frozen)
    try:
        with _native.off():
            filt()
    finally:
        vio.triangulate, vio.Filter._feature_rows, vio.Filter.propagate = tri, rows, prop

    def rel(x, y):
        return np.abs(x - y).max() / np.abs(y).max()
    T, W, F = calls["tri"], calls["rows"], calls["prop"]
    a, b, x, y = race(lambda: [tri(*c, **k) for c, k in T], 3)
    d, over, ratio = landmarks_over(T, x, y)
    print(f"msckf     landmarks: {len(T)}, over 1e-12 {over.sum()}, largest {d.max():.1e}, "
          f"largest ratio to a last-bit change {ratio.max(initial=0):.1f} (allowed 10)")
    ok = row("msckf", f"triangulate, {len(T)} tracks, V2_01", 5, a, b, bool(np.all(ratio <= 10)))

    a, b, _, _ = race(lambda: [rows(*c, **k) for c, k in W], 3)
    qr = vio.nullspace_project
    vio.nullspace_project = lambda Hx, Hf, r: (np.c_[Hx, Hf], r)         # compared before the QR, which is SciPy's in both
    try:
        _, _, x, y = race(lambda: [o for o in (rows(*c, **k) for c, k in W) if o is not None], 1)
    finally:
        vio.nullspace_project = qr
    same = all(rel(p[0], q[0]) <= 1e-12 and np.abs(p[1] - q[1]).max() <= 1e-12 * cam.K[0, 2] * 2      # r: of the image width
               for p, q, o in zip(x, y, over) if not o)
    ok &= row("msckf", "_feature_rows (with triangulate and SciPy's QR)", 5, a, b, same and len(x) == len(T))

    def steps():
        out = []
        for (f, *c), k in F:
            g = copy.copy(f)                                     # a step changes its filter: each run starts from the same one
            g.P = f.P.copy()
            out.append((prop(g, *c, **k), g.P))
        return out
    a, b, x, y = race(steps, 3)
    ok &= row("msckf", f"propagate, {len(F)} half steps", 5, a, b,
              max(rel(p, q) for u, v in zip(x, y) for p, q in zip(u, v)) <= 1e-12)
    a, b, x, y = race(filt, 3)
    print(f"msckf     positions: largest change {np.abs(x - y).max():.1e} m, ATE against the ground truth {sp.ate(x, ref):.6f} "
          f"and {sp.ate(y, ref):.6f} m")
    return row("msckf", f"job: run_msckf, {len(tr)} keyframes", 1.5, a, b, np.abs(x - y).max() <= 1e-6) and ok


def run_lidar(first=0, n=60, every=6):
    """Odometry over n scans of KITTI 00. The map updates and registrations of every sixth scan are taken from the run
    and repeated alone; both of these rows contain the search structure over the map (grid or k-d tree)."""
    from scipy.spatial import cKDTree
    from slamfoundry import eval as ev
    scans = [datasets.kitti_velodyne(i, "00")[:, :3].astype(float) for i in range(first, first + n)]
    adds, regs, queries = [], [], []

    class Map(lio.LocalMap):
        def add(self, Pw, origin):
            adds.append((self.P, Pw, origin))
            super().add(Pw, origin)

    step = lio.scan_to_map
    try:
        lio.scan_to_map = lambda src, lmap, *a: regs.append((src, lmap.P, *a)) or step(src, lmap, *a)
        od = lio.Odometry(lmap=Map())
        for P in scans:
            od.step(P)
    finally:
        lio.scan_to_map = step
    adds, regs = adds[every::every], regs[every - 1::every]

    def on_map(P, f):
        m = lio.LocalMap()
        m.P, m._index = P, {}
        return f(m)

    # Known answer that is not ours: SciPy's neighbours, at the first and the last pose of each registration
    different = ties = 0
    for src, P, T0, md in regs:
        T = on_map(P, lambda m: lio.scan_to_map(src, m, T0, md))[0]
        tree = cKDTree(P)
        grid = on_map(P, lambda m: m._grid())
        for X in (T0, T):
            Q = src @ X[:3, :3].T + X[:3, 3]
            (d, j), (d2, j2) = grid.query(Q, 5, md), tree.query(Q, 5, distance_upper_bound=md)
            queries.append(len(Q))
            different += int((d != d2).any(1).sum())
            ties += int(((j != j2).any(1) & (d == d2).all(1)).sum())
    print(f"lidar     5 nearest neighbours against SciPy: {sum(queries)} queries, {different} with other distances, "
          f"{ties} with other points at equal distances", flush=True)

    def update():
        return [on_map(P, lambda m: (m.add(Pw, o), m._grid() or m.tree) and m.P) for P, Pw, o in adds]

    def register():
        return [on_map(P, lambda m: lio.scan_to_map(src, m, T0, md)) for src, P, T0, md in regs]

    def job():
        od = lio.Odometry()
        for P in scans:
            od.step(P)
        return np.array(od.poses)
    a, b, x, y = race(update)
    ok = row("lidar", f"map update and index, {len(adds)} scans", 5, a, b, all(map(np.array_equal, x, y)))
    a, b, x, y = race(register, 5)
    same = all(np.abs(T - U).max() < 1e-12 * np.abs(U).max() and i["iterations"] == k["iterations"]
               and np.abs(i["H"] - k["H"]).max() < 1e-12 * np.abs(k["H"]).max() for (T, i), (U, k) in zip(x, y))
    ok &= row("lidar", f"index and registration, {len(regs)} scans", 5, a, b, same)
    a, b, x, y = race(job, 3)
    ref = datasets.kitti_poses("00")[first:first + n] @ datasets.kitti_calib("00")["T_cam0_velo"]
    e, e_np = (ev.ate(ref, ev.align(ref, z, "se3")[0])[1] for z in (x, y))
    print(f"lidar     ATE {e:.4f} m, NumPy {e_np:.4f} m, "
          f"largest change of a pose {np.abs(x - y).max():.1e} (at most 1e-6)", flush=True)
    return row("lidar", f"job: odometry, {n} scans", 1.5, a, b, np.abs(x - y).max() <= 1e-6) and ok and not different


def run_window():
    """One full window of EuRoC V2_01 before its solve, and the run over the first 200 keyframes. The NumPy side of the
    first two rows has the closed-form IMU Jacobian (what the kernel computes, and the faster one); the job has the
    central difference, as published. The bar on the job's result is 1 % of its error (plan, rule 4). This kernel is
    experimental and off unless asked for (docs/native-kernels.md), so the job asks for it."""
    from slamfoundry import vio
    from slamfoundry_pipelines import X0_SD, _euroc, ate
    tr, cam, x0, imu, ref = _euroc(400)
    w = vio.Window(cam)
    for k, (t, ids, z) in enumerate(tr[:11]):
        w.iters = 4 if k < 10 else 0                                # the last keyframe goes in without a solve
        w.n_win = 11                                                # and nothing is marginalised
        w.add(t, ids, z, vio.imu_between(*imu, tr[k - 1][0], t, w.X[-1].bg, w.X[-1].ba, w.noise) if k else None,
              None if k else x0)
        if k == 0:
            w.set_prior(X0_SD)
    flat, cd = vio._Flat(w, _native.load("window")), vio._imu_jac
    vio._imu_jac = vio._imu_jac_exact
    try:
        def one(f, flat_f):
            return lambda: f() if _native.load("window") is None else flat_f()
        a, b, x, y = race(one(w._reduced, lambda: vio._Flat(w, _native.load("window"))._reduced()))
        same = all(np.abs(p - q).max() <= 1e-12 * np.abs(q).max() for p, q in zip(x[:2], y[:2])) and abs(x[2] - y[2]) <= 1e-12 * y[2]
        ok = row("window", f"linearise, eliminate {len(w.L)} landmarks, V2_01", 5, a, b, same)
        a, b, x, y = race(one(w._cost, flat._cost))
        ok &= row("window", f"cost, {len(flat.fixed[0])} observations, 10 IMU factors", 5, a, b, abs(x - y) <= 1e-12 * y)
    finally:
        vio._imu_jac = cd
    ref = ref[:len(tr)]
    with mock.patch.dict(os.environ, SLAMFOUNDRY_WINDOW_KERNEL="1"):
        a, b, x, y = race(lambda: np.array([s.p for s in vio.run_window(tr, cam, x0, imu=imu, prior_sig=X0_SD)[1]]), 3)
    e, move = ate(y, ref), np.linalg.norm(x - y, axis=1).max()
    print(f"          error {1e3 * ate(x, ref):.4f} mm with the kernel, {1e3 * e:.4f} mm without; largest move {1e3 * move:.1e} mm")
    return row("window", f"job: run_window, {len(tr)} keyframes", 1.5, a, b, move < 0.01 * e) and ok


def _preint_by_definition(w, a, dt, bg, ba, sig, h=1e-5):
    """(dR, dv, dp, cov) of slamfoundry.preint from the definition, with SciPy's rotations and without a recursion for the
    covariance: hold each sample over its cell, add up, and differentiate the result by every noise (h: central
    differences). sig = (sigma_g, sigma_a, sigma_bg, sigma_ba); a step of the walk at the end of a cell moves all later
    samples. It holds for a body at rest too, where chapter 19's bound for GTSAM, 10 |w| dt, is zero: GTSAM has no
    rotation noise in the half cell before a stamp, 2e-3 of the covariance over 0.1 s."""
    from scipy.spatial.transform import Rotation
    n = len(w)
    m, H = 12 * n, np.r_[0.5, np.ones(n - 2), 0.5] * dt
    D = np.concatenate([np.zeros((1, m)), h * np.eye(m), -h * np.eye(m)]).reshape(-1, n, 12)
    drift = np.cumsum(D[..., 6:], 1)
    e = D[..., :6] + drift - D[..., 6:]
    W, F = w - bg + e[..., :3], a - ba + e[..., 3:]
    R, v, p = Rotation.identity(len(D)), np.zeros((len(D), 3)), np.zeros((len(D), 3))
    for k in range(n):
        f = (R * Rotation.from_rotvec(W[:, k] * (0.5 * dt if k else 0.0))).apply(F[:, k])
        p, v, R = p + v * H[k] + 0.5 * f * H[k] ** 2, v + f * H[k], R * Rotation.from_rotvec(W[:, k] * H[k])
    x = np.concatenate([(R[0].inv() * R).as_rotvec(), v, p, drift[:, -1]], 1)
    G = (x[1:m + 1] - x[m + 1:]).T / (2 * h)
    q = np.concatenate([np.repeat(np.square(sig), 3) * np.r_[np.full(6, 1 / dt), np.full(6, c)] for c in H])
    return R[0].as_matrix(), v[0], p[0], G * q @ G.T


def run_preint(n=400, seq="V2_01_easy"):
    """Every interval that the sliding window preintegrates in the first n frames of a EuRoC sequence, and that run. In
    the NumPy side of the job only this kernel is off, so that the window's own kernel does not count for this one.
    The bar is on the run as it is by default, with the window in NumPy; the line after it asks for the window kernel."""
    from slamfoundry import preint
    from slamfoundry_pipelines import X0_SD, _euroc, ate
    tr, cam, x0, imu, ref = _euroc(n, seq)
    calls, twin, walk = [], preint.preintegrate, (vio.Noise().bg, vio.Noise().ba)

    def keep(*a, **k):
        calls.append((a, k))
        return twin(*a, **k)

    def job():
        return np.array([s.p for s in vio.run_window(tr, cam, x0, imu=imu, prior_sig=X0_SD)[1]])
    preint.preintegrate = keep
    try:
        job()
    finally:
        preint.preintegrate = twin

    def apart(p, q):
        """Largest relative difference of the deltas, the bias Jacobians and the covariance (of sqrt(S_ii S_jj))."""
        d = np.sqrt(np.diag(q[-1]))
        return max([np.abs(x - y).max() / np.abs(y).max() for x, y in zip(p[:-1], q)]
                   + [(np.abs(p[-1] - q[-1]) / np.outer(d, d)).max()])

    # Known answer that is not ours: the definition, integrated with SciPy, to 1e-6
    e = 0.0
    for (w, a, dt, bg, ba), k in calls[::max(1, len(calls) // 20)]:
        p = twin(w, a, dt, bg, ba, **k, walk=walk)
        e = max(e, apart((p.dR, p.dv, p.dp, p.cov), _preint_by_definition(w, a, dt, bg, ba, (*k["noise"], *walk))))
    ok = e <= 1e-6
    print(f"preint    {seq}, {len(calls)} intervals; from the definition, by SciPy's rotations and central differences "
          f"{e:.1e} (at most 1e-6)  {'PASS' if ok else 'FAIL'}")
    fields = [i for i, f in enumerate(preint.Preint._fields) if f not in ("dt", "bg", "ba")]
    for what, more in (("", {}), (", bias walk", {"walk": walk})):
        a, b, x, y = race(lambda: [twin(*c, **k, **more) for c, k in calls], 5)
        e = max(apart([p[i] for i in fields], [q[i] for i in fields]) for p, q in zip(x, y))
        print(f"preint    largest relative difference{what}: {e:.1e}")
        ok &= row("preint", f"{len(calls)} intervals{what}", 5, a, b, e <= 1e-12)

    kernel = _native.load("preint")

    def timed():
        """Best of 3 of the run with and without this kernel, alternating, and the two trajectories."""
        t_nat, t_np = [], []
        for _ in range(3):
            t = time.perf_counter(); x = job(); t_nat.append(time.perf_counter() - t)
            _native._loaded["preint"] = None
            try:
                t = time.perf_counter(); y = job(); t_np.append(time.perf_counter() - t)
            finally:
                _native._loaded["preint"] = kernel
        return min(t_nat), min(t_np), x, y

    t_nat, t_np, x, y = timed()
    move = np.linalg.norm(x - y, axis=1).max()
    print(f"preint    error {1e3 * ate(x, ref):.4f} mm with the kernel, {1e3 * ate(y, ref):.4f} mm without; largest move "
          f"{move:.1e} m (at most 1e-6)")
    ok = row("preint", f"job: run_window, {len(tr)} keyframes", 1.5, t_nat, t_np, move <= 1e-6) and ok
    with mock.patch.dict(os.environ, SLAMFOUNDRY_WINDOW_KERNEL="1"):
        t_nat, t_np, x, y = timed()
    print(f"preint    with the window kernel asked for: {t_nat:.2f} s against {t_np:.2f} s, {t_np / t_nat:.2f} times; "
          f"largest move {np.linalg.norm(x - y, axis=1).max():.1e} m")
    return ok


def _kitti_map(first, n):
    """n scans of KITTI 00, every fifth from `first`, in the frame of the first, with the pose and points of chapter 28."""
    import slamfoundry_pipelines as sp
    k = np.arange(first, first + 5 * n, 5)
    T, scans = sp._velo_poses(k), [datasets.kitti_velodyne(i)[:, :3].astype(float) for i in k]
    return T, scans


def run_maps(first=2300, n=10):
    """Chapter 28's map at its smallest voxel size. The answer that is not ours: every place on a beam, sampled without a
    ray traversal, must lie in a voxel that the map knows (slamfoundry_pipelines._unknown)."""
    from slamfoundry import maps
    import slamfoundry_pipelines as sp
    T, scans = _kitti_map(first, n)
    W = []
    for S, X in zip(T, scans):
        r = np.linalg.norm(X, axis=1)
        W.append(X[(r > 3) & (r < 50)] @ S[:3, :3].T + S[:3, 3])
    same = lambda x, y: all(np.array_equal(a, b) for p, q in zip(x, y) for a, b in zip(p, q))
    ok = True
    for v, bar in ((0.2, 5), (0.4, None), (0.8, None)):
        a, b, x, y = race(lambda: [maps.scan_update(S[:3, 3], P, v) for S, P in zip(T, W)], 5)
        if bar:
            ok &= row("maps", f"scan_update, {n} scans, voxels of {v} m", bar, a, b, same(x, y))
        else:
            ok &= same(x, y)
            print(f"maps      the same with voxels of {v} m: {b / a:.1f} x, {'equal' if same(x, y) else 'DIFFERENT'}")
    a, b, x, y = race(lambda: maps.build(T, scans, 0.2, 3.0, 50.0), 3)
    miss = sp._unknown(T[:, :3, 3], W, 0.2, lambda c: x.state(maps.pack(c)) != 0)
    print(f"maps      places on a beam that the map does not know: {miss:.1e} (at most 1e-4)")
    return row("maps", f"job: build, {n} scans", 1.5, a, b, same([(x.keys, x.l)], [(y.keys, y.l)])) and ok and miss <= 1e-4


def run_tsdf(seq="sitting_static", first=0, scan=2300, n=4):
    """Depth images of TUM fr3 at voxels of 1 cm and trunc 4 cm. The kernel is all that is compiled of an image: the normals, the blocks it
    touches, and their voxels. The answer that is not ours is in tools/check_tsdf.py: Open3D's voxels, value by value."""
    from slamfoundry import dynamic, tsdf
    S = dynamic.tum_sequence(seq)
    k = np.arange(first, len(S["t"]), len(S["t"]) // n)[:n]
    z = [np.where(d <= 4, d, 0).astype(float) for d in (dynamic.tum_frame(S, i)[2] for i in k)]
    T = S["T_gt"][np.abs(S["t_gt"][:, None] - S["t_depth"][k]).argmin(0)]
    K, ok = dynamic.K_FR3, True
    a, b, x, y = race(lambda: [tsdf.tangent_planes(d, K) for d in z])
    planes = x
    ok &= row("tsdf", f"tangent_planes, {n} depth images", None, a, b, all(np.array_equal(*p) for q in zip(x, y) for p in zip(*q)))
    args = [(d, d > 0, P, tsdf._pinhole(K), 0.04, 0.08) for d, P in zip(z, T)]
    a1, b1, blocks, y = race(lambda: [tsdf._touched(*c) for c in args])
    ok &= row("tsdf", f"blocks touched, {sum(map(len, y))}", None, a1, b1, all(map(np.array_equal, blocks, y)))

    def fuse():
        out = []
        for d, P, c, (m, cos) in zip(z, T, blocks, planes):
            D, G = np.zeros((2, len(c), 8, 8, 8), np.float32)
            tsdf._fuse(D, G, np.arange(len(c)), c, 0.01, 0.04, P, tsdf._pinhole(K), d, m, d, cos)
            out.append((D, G))
        return out
    a2, b2, x, y = race(fuse)
    ok &= row("tsdf", "their voxels", None, a2, b2, all(np.array_equal(*p) for q in zip(x, y) for p in zip(*q)))
    ok &= row("tsdf", "the three together", 5, a + a1 + a2, b + b1 + b2, ok)
    for along in ("normal", "z"):
        def job():
            m = tsdf.TSDF(0.01, 0.04)
            for d, P in zip(z, T):
                m.integrate_depth(P, K, d, along)
            return m.voxels()
        a, b, x, y = race(job, 5)
        ok &= row("tsdf", f'job: integrate_depth along "{along}", {n} images', 1.5, a, b, all(map(np.array_equal, x, y)))
    m = tsdf.TSDF(0.01, 0.04)
    for d, P in zip(z, T):
        m.integrate_depth(P, K, d)
    a, b, x, y = race(m.mesh, 5)
    ok &= row("tsdf", f"job: mesh, {len(y[1])} triangles", 5, a, b, all(map(np.array_equal, x, y)))
    T, scans = _kitti_map(scan, 4)
    scans = [X[(r > 3) & (r < 40)] for X in scans for r in [np.linalg.norm(X, axis=1)]]
    calls, beams = [], tsdf._beams

    def scan_job():
        m = tsdf.TSDF(0.2, 0.6)
        for P, X in zip(T, scans):
            m.integrate_scan(P, X)
        return m.voxels()
    try:
        tsdf._beams = lambda *a: calls.append(a) or beams(*a)
        scan_job()
    finally:
        tsdf._beams = beams
    a, b, x, y = race(lambda: [beams(*c) for c in calls], 5)
    ok &= row("tsdf", "beams of 4 scans, KITTI 00, 0.2 m", 5, a, b, all(np.array_equal(*p) for q in zip(x, y) for p in zip(*q)))
    a, b, x, y = race(scan_job, 5)
    return row("tsdf", "job: integrate_scan, 4 scans", 1.5, a, b, all(map(np.array_equal, x, y))) and ok


def run_direct(seq="00", first=1000, n=20):
    """Stereo images of KITTI. The answers that are not ours are in tests/test_native_direct.py (OpenCV's Scharr, SciPy's interpolation,
    differences) and the ground truth here: a drift of at most 2 % of the way."""
    import cv2
    from slamfoundry import camera, direct
    d, cal = datasets.kitti_dir(seq), datasets.kitti_calib(seq)
    K, b = cal["P0"][:, :3], camera.stereo_from_P(cal["P0"], cal["P1"])[1]
    im = [[cv2.imread(str(d / f"image_{c}" / f"{k:06d}.png"), 0) for c in (0, 1)] for k in range(first, first + n)]
    I1, I2, z = im[0][0].astype(float), im[1][0].astype(float), direct.stereo_depth(*im[0], K[0, 0], b)
    u = direct.select_points(I1, z)
    u, z = (u[0][:, None] + direct.PATTERN).reshape(-1, 2), np.repeat(u[1], 8)
    X, T = direct.backproject(u, z, K), np.linalg.inv(datasets.kitti_poses(seq)[first + 1]) @ datasets.kitti_poses(seq)[first]
    kernel = _native.load("direct")
    a, b_, (ref, J), y = race(lambda: (kernel.reference if _native.load("direct") else direct._reference)(I1, u, X, K), 15)
    good = row("direct", f"reference, {len(X)} pixels", 5, a, b_, np.abs(ref - y[0]).max() < 1e-12 * 255 and (np.abs(J - y[1]) <= 1e-12 * np.abs(y[1]).max(0)).all())
    a, b_, x, y = race(lambda: (kernel.step if _native.load("direct") else direct._step)(I2, ref, J, X, K, T, 0.01, 0.3, 10.0), 40)
    s = np.sqrt(np.r_[np.diag(y[3]), y[2]])
    same = x[0] == y[0] and abs(x[1] / y[1] - 1) < 1e-12 and (np.abs(x[3] - y[3]) <= 1e-12 * np.outer(s[:8], s[:8])).all() and (np.abs(x[4] - y[4]) <= 1e-12 * s[:8] * s[8]).all()
    good &= row("direct", "one Gauss-Newton step of them", 5, a, b_, same)
    P = [direct.pyramid(l, 4) for l, _ in im[:2]]
    pts = direct.select_points(I1, direct.stereo_depth(*im[0], K[0, 0], b))
    a, b_, x, y = race(lambda: direct.align_se3(None, None, *pts, K, pyr1=P[0], pyr2=P[1])[0])
    good &= row("direct", "job: align_se3, points and pyramids given", 1.5, a, b_, np.abs(x - y).max() < 1e-6)
    a, b_, x, y = race(lambda: direct.direct_vo(im, K, b)[0], 3)
    good &= row("direct", f"job: direct_vo, {n} frames", 1.5, a / n, b_ / n, np.abs(x - y).max() < 1e-6)
    G = datasets.kitti_poses(seq)[first:first + n]
    G, way = np.linalg.inv(G[0]) @ G, np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1).sum()
    drift = np.linalg.norm(x[-1, :3, 3] - G[-1, :3, 3]) / way
    print(f"direct    poses differ by {np.abs(x - y).max():.0e}; drift {100 * drift:.2f} % of {way:.1f} m  {'PASS' if drift < 0.02 else 'FAIL'}")
    return good and drift < 0.02


def run_place(seq="00", n=1000):
    """The scores of all pairs of images, as chapter 15 makes them. The kernel is the whole job. Ten scores against DBoW2's formula."""
    import cv2
    from slamfoundry import place
    orb = cv2.ORB_create(1000)
    D = [orb.detectAndCompute(cv2.imread(str(datasets.kitti_dir(seq) / "image_0" / f"{k:06d}.png"), 0), None)[1] for k in range(n)]
    voc = place.Vocabulary(np.concatenate(D[::20]), 10, 4)
    V = np.array([place.bow(voc.transform(d), voc.idf) for d in D], np.float32)
    a, b, x, y = race(lambda: place.similarity_matrix(V), 3)
    ij = np.random.default_rng(0).integers(0, n, (10, 2))
    assert max(abs(x[i, j] - place.l1_score(*V[[i, j]].astype(float))) for i, j in ij) < 1e-5
    return row("place", f"similarity_matrix, {n} images, {voc.W} words", 5, a, b, x.tobytes() == y.tobytes())


def _same_matches(x, y):
    return all(np.array_equal(p[0], q[0]) and np.array_equal(p[1], q[1]) and p[2].keys() == q[2].keys()
               and all(np.array_equal(p[2][k], q[2][k]) for k in q[2]) for p, q in zip(x, y, strict=True))


def run_maps_cuda(first=2300, n=10):
    """Chapter 28's map with the whole map on the device, against the C++ code. The answer that is not ours: as in run_maps."""
    from slamfoundry import maps
    import slamfoundry_pipelines as sp
    T, scans = _kitti_map(first, n)
    ok = True
    for v, bar in ((0.8, None), (0.4, None), (0.2, 1.5)):
        a, b, x, y = race_cuda(lambda: maps.build(T, scans, v, 3.0, 50.0), 5)
        same = x.keys.tobytes() == y.keys.tobytes() and x.l.tobytes() == y.l.tobytes()
        what = f"job: build, {n} scans, {v} m, {len(x.keys)} voxels"
        ok &= row("maps_cuda", what, bar, a, b, same) if bar else same
        if not bar:
            print(f"maps_cuda {what}: {1e3 * b:.1f} -> {1e3 * a:.1f} ms, {b / a:.1f} x, {'equal' if same else 'DIFFERENT'}")
    W = [maps._in_map(S, X, 3.0, 50.0) for S, X in zip(T, scans)]
    miss = sp._unknown(T[:, :3, 3], W, v, lambda c: x.state(maps.pack(c)) != 0)
    print(f"maps_cuda places on a beam that the map does not know: {miss:.1e} (at most 1e-4)")
    return ok and miss <= 1e-4


def run_tsdf_cuda(seq="sitting_static", scan=2300, n=50):
    """Every tenth depth image of a sequence, and n scans, into a map on the device, which is read once at the end. Against the C++ code. The answer
    that is not ours: SLAMFOUNDRY_CUDA=1 python tools/check_tsdf.py."""
    from slamfoundry import dynamic, tsdf
    S, ok = dynamic.tum_sequence(seq), True
    k = np.arange(0, len(S["t"]), 10)
    z = [np.where(d <= 4, d, 0) for d in (dynamic.tum_frame(S, i)[2] for i in k)]
    T = S["T_gt"][np.abs(S["t_gt"][:, None] - S["t_depth"][k]).argmin(0)]
    Ts, scans = _kitti_map(scan, n)
    scans = [X[(r > 3) & (r < 40)] for X in scans for r in [np.linalg.norm(X, axis=1)]]

    def images(along, end=tsdf.TSDF.voxels):
        m = tsdf.TSDF(0.01, 0.04)
        for d, P in zip(z, T):
            m.integrate_depth(P, dynamic.K_FR3, d, along)
        return m.blocks, m.at, *end(m)

    def lidar():
        m = tsdf.TSDF(0.2, 0.6)
        for P, X in zip(Ts, scans):
            m.integrate_scan(P, X)
        return m.blocks, m.at, *m.voxels()
    print(f"load {os.getloadavg()[0]:.1f}")
    for what, job in ((f'{len(z)} images along "normal"', lambda: images("normal")), (f'{len(z)} images along "z"', lambda: images("z")),
                      (f"{len(z)} images, then the mesh", lambda: images("normal", tsdf.TSDF.mesh)), (f"{n} scans", lidar)):
        a, b, x, y = race_cuda(job, 5)
        ok &= row("tsdf_cuda", f"job: {what}", 1.5, a, b, all(p.dtype == q.dtype and p.tobytes() == q.tobytes() for p, q in zip(x, y)))
    return ok


def run_grid(first=100, n=10):
    """Scan matching as chapter 25 does it: consecutive scans from n places, and its loop closures. The answer that is not
    ours: the ground truth, median error at most 0.05 m for consecutive scans."""
    from slamfoundry import grid
    import slamfoundry_pipelines as sp
    ok, two = True, grid._two_level
    for what, n, (run, *_) in (("pairs", n, sp.match(first, n, 15)), ("loops", 6, sp.loop())):
        calls = []
        try:
            grid._two_level = lambda *a: calls.append(a) or two(*a)
            err = run()
        finally:
            grid._two_level = two
        a, b, x, y = race(lambda: [two(*c) for c in calls], 5)
        ok &= row("grid", f"search, {n} {what}", 5, a, b, x == y)
        a, b, x, y = race(lambda: (run(), run.out)[1], 5)
        ok &= row("grid", f"job: match, {n} {what}", 1.5, a, b, _same_matches(x, y))
        print(f"grid      median error against the ground truth {err:.3f} m")
        ok &= what == "loops" or err <= 0.05
    return ok


def run_grid_cuda(first=100, n=10):
    """The whole match on the GPU, for the scans of run_grid and for scans four frames apart with a window of 8 m and no motion
    guess. The C++ search alone is less than any CPU code around it has to do. Answer: as in run_grid."""
    from slamfoundry import grid
    import slamfoundry_pipelines as sp
    ok, gpu, two = True, _native.load("grid_cuda"), grid._two_level
    far = sp._matches([(i, i + 4) for i in range(first, first + 150, 50)], lambda gt: np.zeros(3), win_xy=8.0)
    for what, (run, m, _) in (("pairs", sp.match(first, n, 15)), ("loops", sp.loop()), ("pairs, 4 frames, 8 m", far)):
        a, b, x, y = race_cuda(lambda: (run(), run.out)[1], 5 if m > 3 else 3)
        ok &= row("cuda", f"job: match, {m} {what}", 1.5, a, b, _same_matches(x, y))
        calls, left = [], []
        spy = type("Spy", (), {"match": staticmethod(lambda *c: left.append(gpu.match(*c)) or left[-1])})
        try:
            _native._cuda, _native._loaded["grid_cuda"] = True, spy
            err = run()
            _native._cuda, grid._two_level = False, lambda *c: calls.append(c) or two(*c)
            run()
        finally:
            _native._loaded["grid_cuda"], grid._two_level = gpu, two
        t = min(timeit.repeat(lambda: [two(*c) for c in calls], number=1, repeat=3))
        print(f"cuda      C++ search alone {1e3 * t:.1f} ms ({t / a:.1f} x); left to the CPU {left.count(None)} of {len(left)}; "
              f"median error against the ground truth {err:.3f} m")
        ok &= None not in left and (what != "pairs" or err <= 0.05)
    return ok


def run_registration(first=100):
    """Consecutive scans of KITTI 00, thinned to one point per 0.5 m: the sums of one step on the pairs at the start, and the whole
    `register`. The answer that is not ours: the motion of the ground truth, to 0.1 m."""
    from slamfoundry import registration as rg
    k, ok = _native.load("registration"), True
    src, tgt = (rg.Cloud(rg.voxel_downsample(datasets.kitti_velodyne(i)[:, :3].astype(float), 0.5)) for i in (first + 1, first))
    truth = rg.kitti_velo_relative(datasets.kitti_poses(), datasets.kitti_calib()["T_cam0_velo"], first, first + 1)
    for method, to in (("ndt", rg.NDTMap(tgt.P)), ("gicp", tgt)):
        if method == "ndt":
            d, j = to.tree.query(src.P, 3, distance_upper_bound=to.cell)
            i, c = np.nonzero(np.isfinite(d))
            j = j[i, c]
        else:
            i, j = rg.associate(src.P, to.tree, 2.0)

        def step():
            if _native.load("registration"):
                H, g = k.ndt(src.P, to.mu, to.info, i, j) if method == "ndt" else k.gicp(src.P, src.C, np.eye(3), to.P, to.C, i, j)
                return -np.linalg.solve(H, g)
            if method == "gicp":
                return rg.information_step(src.P[i], to.P[j], np.linalg.inv(to.C[j] + src.C[i]))[0]
            q = src.P[i] - to.mu[j]
            m = np.einsum("ni,nij,nj->n", q, to.info[j], q)
            return rg.information_step(src.P[i], to.mu[j], to.info[j], np.exp(-m / 2))[0]
        a, b, x, y = race(step)
        ok &= row("register", f"{method}, {len(i)} pairs of scan {first}, {k.language}", 5, a, b, np.abs(x - y).max() < 1e-12)
        a, b, x, y = race(lambda: rg.register(src, to, method=method), 3)
        ok &= row("register", f"job: register, {method}", 1.5, a, b, np.abs(x[0] - y[0]).max() < 1e-6 and x[1]["iterations"] == y[1]["iterations"])
        err = np.linalg.norm(x[0][:3, 3] - truth[:3, 3])
        print(f"register  {err:.3f} m from the ground truth, poses differ by {np.abs(x[0] - y[0]).max():.0e}, {x[1]['iterations']} steps")
        ok &= err <= 0.1
    return ok


def _two_scans(first=100):
    """Two scans of KITTI 00 in a row, thinned to one point per 0.5 m, and the motion between them by the ground truth"""
    from slamfoundry import registration as rg
    A, B = (rg.voxel_downsample(datasets.kitti_velodyne(i)[:, :3].astype(float), 0.5) for i in (first, first + 1))
    return A, B, rg.kitti_velo_relative(datasets.kitti_poses(), datasets.kitti_calib()["T_cam0_velo"], first, first + 1)


def run_registration_cuda(A=None, B=None, truth=None, reach=2.0):
    """`register` with its clouds ready, on the GPU against the C++ and Rust code; clouds and motion as in run_tree"""
    from slamfoundry import registration as rg
    A, B, truth = _two_scans() if A is None else (A, B, truth)
    src, tgt, ndt, ok = rg.Cloud(B), rg.Cloud(A), rg.NDTMap(A, cell=reach), True
    print(f"load {os.getloadavg()[0]:.1f}, {len(A)} and {len(B)} points")
    for method in ("point_to_plane", "gicp", "ndt"):
        def job():
            return rg.register(src, ndt if method == "ndt" else tgt, method=method, max_dist=reach)
        a, b, x, y = race_cuda(job)
        apart, sums = np.abs(x[0] - y[0]).max(), np.abs(x[1]["H"] - y[1]["H"]).max() / np.abs(y[1]["H"]).max()
        _native._cuda = True
        same = np.array_equal(job()[0], x[0])
        ok &= row("reg_cuda", f"job: register, {method}, {x[1]['iterations']} steps", 1.5, a, b,
                  apart <= 1e-6 and sums <= 1e-12 and same and all(x[1][k] == y[1][k] for k in ("iterations", "inliers", "stopped")))
        print(f"reg_cuda  poses differ by {apart:.0e}, H by {sums:.0e}, two runs {'equal' if same else 'DIFFERENT'}, "
              f"{np.linalg.norm(x[0][:3, 3] - truth[:3, 3]):.3f} m from the ground truth")
    _native._cuda = False
    return ok


def run_tree(A=None, B=None, truth=None, reach=2.0):
    """The nearest neighbours of a registration, against SciPy's k-d tree: every search of the four methods with the trees they need, then the jobs
    `register` (its clouds ready), `Cloud` and `chamfer`. SciPy is compiled, so the bar is 1.5 throughout, and on its side only this kernel is off.
    A, B: clouds of two scans, truth: the motion T_A_B, reach: max_dist and the cells of NDT; without them scans 100 and 101 of KITTI 00, thinned to
    one point per 0.5 m. The answers that are not ours: SciPy's distances, all distances one by one, and the motion of the ground truth."""
    from scipy.spatial import cKDTree
    from slamfoundry import maps, registration as rg
    A, B, truth = _two_scans() if A is None else (A, B, truth)
    kernel = _native.load("tree")

    def race_tree(f, n=7):
        times = ([], [])
        for _ in range(n):
            for side in (0, 1):
                _native._loaded["tree"] = None if side else kernel
                try:
                    t = time.process_time(); out = f(); times[side].append(time.process_time() - t)
                finally:
                    _native._loaded["tree"] = kernel
                a, b = (a, out) if side else (out, None)
        return min(times[0]), min(times[1]), a, b
    some = B[::max(1, len(B) // 200)]
    D = (some[:, None, 0] - A[:, 0]) ** 2 + (some[:, None, 1] - A[:, 1]) ** 2 + (some[:, None, 2] - A[:, 2]) ** 2
    order = np.lexsort((np.broadcast_to(np.arange(len(A)), D.shape), D), axis=1)[:, :20]
    d, j = kernel.Tree(A).query(some, 20, np.inf)
    ok = np.array_equal(j, order) and np.array_equal(d, np.sqrt(np.take_along_axis(D, order, 1)))
    print(f"tree      {len(A)} and {len(B)} points; 20 nearest of {len(some)} against all distances one by one: {'equal' if ok else 'DIFFERENT'}")
    src, tgt, ndt = rg.Cloud(B), rg.Cloud(A), rg.NDTMap(A, cell=reach)
    for method in rg.METHODS:
        to, past = ndt if method == "ndt" else tgt, []
        rg.register(src, to, method=method, max_dist=reach, history=past)
        Q, X, k = [rg.transform(T, B) for T in past[:-1]], ndt.mu if method == "ndt" else A, 3 if method == "ndt" else 1

        def search():
            t = kernel.Tree(X) if _native.load("tree") else cKDTree(X)
            return [t.query(q, k, distance_upper_bound=reach) for q in Q]
        a, b, x, y = race_tree(search)
        far = sum(int((p[0] != q[0]).sum()) for p, q in zip(x, y))
        ties = sum(int(((p[1] != q[1]) & (p[0] == q[0])).sum()) for p, q in zip(x, y))
        ok &= row("tree", f"{method}: tree and {len(Q)} searches ({ties} ties)", 1.5, a, b, far == 0)
        a, b, x, y = race_tree(lambda: rg.register(src, to, method=method, max_dist=reach))
        apart, err = np.abs(x[0] - y[0]).max(), np.linalg.norm(x[0][:3, 3] - truth[:3, 3])
        ok &= row("tree", f"job: register, {method}", 1.5, a, b, apart <= 1e-6 and x[1]["iterations"] == y[1]["iterations"])
        print(f"tree      poses differ by {apart:.0e}, {err:.3f} m from the ground truth")
    a, b, x, y = race_tree(lambda: rg.local_covariances(A))
    size = np.abs(y).max((1, 2))
    tied = (np.sort(kernel.Tree(A).query(A, 20, np.inf)[1], 1) != np.sort(cKDTree(A).query(A, 20)[1], 1)).any(1)
    ok &= row("tree", f"covariances ({tied.sum()} points with ties)", 1.5, a, b, (np.abs(x - y).max((1, 2)) <= 1e-12 * size)[~tied].all())
    a, b, x, y = race_tree(lambda: rg.Cloud(A))
    ok &= row("tree", "job: Cloud", 1.5, a, b, True)
    print(f"tree      normals that turn by more than 1e-6 rad: {(np.linalg.norm(np.cross(x.N, y.N), axis=1) > 1e-6).sum()} of {len(A)}")
    a, b, x, y = race_tree(lambda: maps.chamfer(A, B))
    return row("tree", "job: chamfer", 1.5, a, b, x == y) and ok


def _gtsam_graph(d, X):
    """The graph d of read_g2o with GTSAM's own classes, pose 0 held by a tight prior: (graph, values of X, cost of poses X). In the
    plane GTSAM's BetweenFactorPose2 takes (t, theta) of the error pose as its residual, not Log, so its cost is another one; there
    the cost is summed here from GTSAM's Pose2.Logmap."""
    import gtsam
    d3 = X.shape[-1] == 4
    pose = gtsam.Pose3 if d3 else lambda T: gtsam.Pose2(T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0]))
    swap = [3, 4, 5, 0, 1, 2] if d3 else [0, 1, 2]                         # GTSAM's tangents in 3D: rotation first
    g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
    between, prior = (gtsam.BetweenFactorPose3, gtsam.PriorFactorPose3) if d3 else (gtsam.BetweenFactorPose2, gtsam.PriorFactorPose2)
    for i, j, Z, L in d["factors"]:
        g.add(between(i, j, pose(Z), gtsam.noiseModel.Gaussian.Information((L.T @ L)[np.ix_(swap, swap)])))
    for k, T in enumerate(X):
        v.insert(k, pose(T))

    def cost(X):
        x = [pose(T) for T in X]
        r = ((gtsam.Pose3 if d3 else gtsam.Pose2).Logmap(pose(Z).between(x[i].between(x[j])))[swap] for i, j, Z, _ in d["factors"])
        return sum(0.5 * np.sum((f[3] @ e) ** 2) for f, e in zip(d["factors"], r))
    g.add(prior(0, pose(X[0]), gtsam.noiseModel.Isotropic.Sigma(len(swap), 1e-6)))
    return g, v, cost


def run_graph(path=None, max_iter=100):
    """A pose graph in g2o format, from the poses of its file or its odometry: the parts of a step and the whole `solve`. The bar of
    the factorisation is 1.5, because its twin, SuperLU in SciPy, is compiled too. The answer that is not ours: the cost by GTSAM's
    classes and, in 3D, where its optimiser ends."""
    from slamfoundry import graph, solve
    path = path or os.path.join(os.environ["SLAM_EXTRA"], "g2o", "sphere2500.g2o")
    d = graph.read_g2o(path)
    X = d["X0"] if d["X0"] is not None else graph.odometry_chain(d["G"], d["n"], d["factors"])
    P = solve.from_pose_graph(graph.PoseGraph(d["G"], d["n"], d["factors"], fixed=[0]))
    V, f, name = {"x": X}, P.factors[0], os.path.basename(path).split(".")[0]
    st, x, k = P.structure(V), f.gather(V), X.shape[-1] - 1
    print(f"graph     {name}: {d['n']} poses, {len(d['factors'])} measurements")
    a, b, (r, J), (r0, J0) = race(lambda: f.error(*x))
    apart = max((np.abs(r - r0).max(1) / np.maximum(1, np.abs(r0).max(1))).max(),
                *((np.abs(p - q).max((1, 2)) / np.abs(q).max((1, 2))).max() for p, q in zip(J, J0)))
    ok = row("graph", f"residuals and Jacobians ({apart:.0e})", 5, a, b, apart <= 1e-12)

    H0 = st.assemble(P, V)
    D = st.gradient_and_scale(H0)[1]
    a, b, dx, dx0 = race(lambda: st.step(H0, 1e-3, D), 5)
    last = H0[0] * (1 + np.random.default_rng(0).choice([-1, 1], len(H0[0])) * 2.0**-53)
    with _native.off():
        moved = np.abs(st.step((last, *H0[1:]), 1e-3, D) - dx0).max()
    apart = np.abs(dx - dx0).max()
    ok &= row("graph", f"factor and solve ({apart:.0e}, last bit {moved:.0e})", 1.5, a, b, apart <= max(1e-12 * np.abs(dx0).max(), 10 * moved))

    a, b, (v, rep), (v0, rep0) = race(lambda: solve.solve(P, V, rank=False, max_iter=max_iter), 1)
    apart = np.abs(v["x"][:, :k, k] - v0["x"][:, :k, k]).max()
    ok &= row("graph", f"job: solve, {rep.accepted} steps", 1.5, a, b, apart <= 1e-6 and abs(rep.cost[-1] / rep0.cost[-1] - 1) <= 1e-9 and rep.stop == rep0.stop)
    import gtsam
    g, start, cost = _gtsam_graph(d, X)
    theirs = cost(v["x"])
    same = abs(rep.cost[-1] / theirs - 1) <= 1e-9
    print(f"graph     cost {rep.cost[-1]:.10g}, by GTSAM's Logmap {theirs:.10g}  {'PASS' if same else 'FAIL'}; stop {rep.stop!r}, converged {rep.converged}, "
          f"positions differ by {apart:.0e} m")
    if k == 3:                                      # GTSAM 4.2 leaves out Jr^-1 in its Jacobian and ends beside the minimum; so does exact=False
        p = gtsam.LevenbergMarquardtParams()
        p.setRelativeErrorTol(1e-12), p.setAbsoluteErrorTol(1e-12)
        t = time.process_time()
        end = g.error(gtsam.LevenbergMarquardtOptimizer(g, start, p).optimize())
        t = time.process_time() - t
        f.exact = False
        same_way = solve.solve(P, V, rank=False, max_iter=max_iter)[1].cost[-1]
        same &= abs(same_way / end - 1) <= 1e-6
        print(f"graph     GTSAM ends at {end:.10g} after {1e3 * t:.0f} ms, solve with GTSAM's Jacobian at {same_way:.10g}  {'PASS' if abs(same_way / end - 1) <= 1e-6 else 'FAIL'}")
    return ok and same


# ---------- the check against stored ratios ----------

LIMIT, PAIRS, FILLS, APART = 1.3 ** 0.5, 9, 5e-3, 10.0
STORED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "speed_ratios.json")


def cases():
    """{name: (kernel module, f)}: f() does the work with the kernel where one is loaded and in NumPy inside _native.off(). Inputs are
    made here from fixed seeds, sized so that most of a call is inside the kernel."""
    from types import SimpleNamespace

    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from slamfoundry import direct, factors, grid, maps, place, preint, registration, tsdf
    from slamfoundry.core import lie as groups
    from slamfoundry.core.pose import rotvec_to_R
    rng = np.random.default_rng(0)
    out = {}

    st = ba.synthetic_scene(n_cams=30, n_pts=500, stereo=True)
    q, s = st["prob"], st["init"]
    T, Xs, seen = s.T[q.ci][:3000], s.X[q.pj][:3000], q.z[:3000]         # arrays that fit the cache: larger ones move the ratio by where they lie
    out["ba jacobians"] = "ba", lambda: ba.pinhole_blocks(T, Xs, q.K, seen, q.b)
    made = q.blocks(s)                                                   # residuals and Jacobians once, so that the sums are timed
    held = SimpleNamespace(blocks=lambda s: made, cdim=q.cdim, ci=q.ci, pj=q.pj)
    out["ba normal equations"] = "ba", lambda: ba.normal_blocks(held, s)
    blocks = ba.normal_blocks(q, s)
    U, V = (B + 1e-3 * np.einsum("nii->ni", B)[:, :, None] * np.eye(B.shape[1]) for B in blocks[:2])
    free = ba.free_mask(len(U), U.shape[1], [0])
    out["ba schur"] = "ba", lambda: ba.schur_solve(U, V, blocks[2], q.ci, q.pj, blocks[3], blocks[4], free)

    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    n = 3000
    band = sp.diags([rng.uniform(-1, 1, n - k) for k in (1, 2, 40)], [-1, -2, -40], (n, n))
    A = (band + band.T + 8 * sp.identity(n)).tocsc()
    b = rng.normal(size=n)

    def factorise():                                                     # the two branches of optim.solve
        kernel = _native.load("chol")
        if kernel:
            return kernel.Cholesky(A.indptr, A.indices).solve(A.data, b)
        lu = splu(A, permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        return lu.solve(b)
    out["chol"] = "chol", factorise

    I1 = gaussian_filter(rng.uniform(0, 255, (240, 320)), 2.0)
    I2 = np.roll(I1, 1, 1)
    K = np.array([[200.0, 0, 160], [0, 200.0, 120], [0, 0, 1]])
    u = rng.uniform(8, [312, 232], (20000, 2))
    X = direct.backproject(u, rng.uniform(3, 9, len(u)), K)
    out["direct reference"] = "direct", lambda: (_native.load("direct").reference if _native.load("direct") else direct._reference)(I1, u, X, K)
    ref, J = direct._reference(I1, u, X, K)
    out["direct step"] = "direct", lambda: (_native.load("direct").step if _native.load("direct") else direct._step)(
        I2, ref, J, X, K, np.eye(4), 0.0, 0.0, 10.0)

    d1, d2 = rng.integers(0, 256, (2, 800, 32), np.uint8)
    out["features hamming"] = "features", lambda: features.hamming(d1, d2)

    m = 20000
    Xi, Xj, Z = (lie.exp_se3(rng.normal(0, 0.5, (m, 6))) for _ in range(3))
    factor = factors.Between(groups.SE3, "x", np.arange(m), np.arange(m), Z, factors.Noise.sigmas(np.ones(6)))
    out["graph between"] = "graph", lambda: factor.error(Xi, Xj)

    hit = np.ones((200, 200), bool)
    hit[rng.integers(8, 192, 300), rng.integers(8, 192, 300)] = False
    L = np.maximum(-(distance_transform_edt(hit) * 0.1) ** 2 / 0.08, -4.5).astype(np.float32)
    cells = rng.integers(10, 190, (15, 300, 2))
    out["grid search"] = "grid", lambda: grid._two_level(L, cells, 12, 4)

    world = rng.uniform(-15, 15, (30000, 3))
    for a, (axis, at) in enumerate(((0, 9.0), (1, -8.0), (2, -1.7))):
        world[a * 8000:(a + 1) * 8000, axis] = at
    scan = world[::6] + rng.normal(0, 0.02, (5000, 3))

    def update():
        m = lio.LocalMap()
        m.add(world, np.zeros(3))
        return m._grid() or m.tree
    out["lidar map update"] = "lidar", update
    there = lio.LocalMap()
    with _native.off():
        there.add(world, np.zeros(3))
    start = np.eye(4)
    start[:3, 3] = 0.2, -0.1, 0.05

    def scan_to_map():
        m = lio.LocalMap()                                               # a new one each time: the grid keeps what it found
        m.P, m._index = there.P, {}
        return lio.scan_to_map(scan, m, start, max_iter=5)
    out["lidar scan to map"] = "lidar", scan_to_map

    ends = rng.normal(0, 8, (20000, 3))
    out["maps beams"] = "maps", lambda: maps.scan_update(np.zeros(3), ends, 0.4)

    cam = vio.default_cam()
    R, t = lie.exp_so3(rng.normal(0, 0.05, (400, 3))), rng.normal(0, 0.4, (400, 3))
    point = np.array([6.0, 0.5, -0.4])
    z = np.array([vio.project(cam, Ri, ti, point[None])[0][0] for Ri, ti in zip(R, t)]) + rng.normal(0, 1, (400, 3))
    out["msckf triangulate"] = "msckf", lambda: vio.triangulate(cam, R, t, z, point + 0.3)

    V_ = (rng.random((600, 3000)) ** 3 * (rng.random((600, 3000)) < 0.05)).astype(np.float32)
    V_ /= V_.sum(1, keepdims=True)
    out["place similarity"] = "place", lambda: place.similarity_matrix(V_)

    gyro, acc = rng.normal(0, 0.5, (401, 3)), rng.normal([0, 0, 9.8], 1.0, (401, 3))
    out["preint"] = "preint", lambda: preint.preintegrate(gyro, acc, 0.005, np.zeros(3), np.zeros(3), noise=(1.7e-4, 2.0e-3))

    P = rng.uniform(-10, 10, (20000, 3))
    mu, _, j = rng.uniform(-10, 10, (400, 3)), rng.integers(0, len(P), 30000), rng.integers(0, 400, 30000)
    B = rng.normal(size=(400, 3, 3))
    info = B @ B.transpose(0, 2, 1) + 0.1 * np.eye(3)
    near = mu[j] + rng.normal(size=(30000, 3))

    def ndt():                                                           # the two branches of registration.ndt_step
        kernel = _native.load("registration")
        if kernel:
            return kernel.ndt(near, mu, info, np.arange(30000), j)
        d = near - mu[j]
        w = np.exp(-np.einsum("ni,nij,nj->n", d, info[j], d) / 2)
        return registration.information_step(near, mu[j], info[j], w)
    out["registration ndt"] = "registration", ndt

    tree = registration.Tree(P)
    queries = P[::2] + rng.normal(0, 0.1, (10000, 3))
    def searched(f):                                                     # the tree keeps candidates of the last call of the same size:
        def anew():                                                      # a call of one point before, so that this one searches the tree
            tree.query(P[:1], 1)
            return f()
        return anew
    near5 = lambda: tree.query(queries, 5, distance_upper_bound=2.0)
    out["tree query"] = "tree", searched(near5)
    out["tree query again"] = "tree", near5                              # the same points once more, answered from the candidates
    out["tree covariances"] = "tree", searched(lambda: registration.local_covariances(P, 20, tree))

    depth = 2.0 + 0.3 * np.sin(np.arange(640) / 40) + rng.normal(0, 0.005, (480, 640))
    pinhole = np.array([[525.0, 0, 320], [0, 525.0, 240], [0, 0, 1]])
    out["tsdf planes"] = "tsdf", lambda: tsdf.tangent_planes(depth[::2, ::2], np.diag([0.5, 0.5, 1.0]) @ pinhole)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotvec_to_R([0.1, -0.2, 0.05]), (0.3, 0, 0)

    half = depth[::4, ::4]                                               # the two loops of TSDF.integrate_depth
    four = 131.25, 131.25, 80.0, 60.0
    size, used = tsdf.N * 0.04, half > 0
    out["tsdf touched"] = "tsdf", lambda: tsdf._touched(half, used, pose, four, 0.12, size)
    voxels = tsdf.TSDF(0.04, 0.12)
    blocks_ = tsdf._touched(half, used, pose, four, 0.12, size)
    at = voxels._places(blocks_)
    normals, q_, weight = np.tile([0.0, 0.0, 1.0], (*half.shape, 1)), half.copy(), np.ones(half.shape)
    out["tsdf fuse"] = "tsdf", lambda: tsdf._fuse(voxels.d, voxels.w, at, blocks_, voxels.v, voxels.trunc, pose, four, half, normals, q_, weight)

    sim = vio.simulate(2.4, seed=3)
    w = vio.Window(sim.cam, vio.Noise(), n_win=100, iters=0)
    for i_, (k, ids, obs) in enumerate(sim.frames[:8]):
        x = vio.sim_state(sim, k)
        pim = vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[i_ - 1][0]], sim.t[k], x.bg, x.ba, vio.Noise()) if i_ else None
        w.add(sim.t[k], ids, obs, pim, x)
        if not i_:
            w.set_prior([1e-3] * 6 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3)
    exact, plain = vio._imu_jac_exact, vio._imu_jac

    flat = vio._Flat(w, _native.load("window")) if _native.load("window") else None   # as optimize(): once, then reduced again and again

    def reduce():
        if _native.load("window"):
            return flat._reduced()
        vio._imu_jac = exact                                             # the closed form, which the kernel computes
        try:
            return w._reduced()
        finally:
            vio._imu_jac = plain
    out["window reduce"] = "window", reduce
    return out


class Planted:
    """A kernel module, or an object that one made, in which every call takes `factor` times as long."""

    def __init__(self, target, factor):
        self._target, self._factor = target, factor

    def __getattr__(self, name):
        x = getattr(self._target, name)
        if not callable(x):
            return x

        def slow(*args, **kw):
            args = [a._target if isinstance(a, Planted) else a for a in args]
            kw = {k: a._target if isinstance(a, Planted) else a for k, a in kw.items()}
            t = time.thread_time()
            out = x(*args, **kw)
            now = time.thread_time()
            end = now + (self._factor - 1) * (now - t)
            while time.thread_time() < end:
                pass
            return self._wrap(out)
        return slow

    def _wrap(self, out):
        if isinstance(out, tuple):
            return tuple(map(self._wrap, out))
        return Planted(out, self._factor) if type(out).__module__.startswith("slamfoundry._native") else out


def calls_to_fill(f):
    """How often f has to be called to take FILLS of CPU time."""
    n = 1
    while True:
        t = time.thread_time()
        for _ in range(n):
            f()
        took = time.thread_time() - t
        if took >= FILLS:
            return n
        n = max(n + 1, int(n * 1.2 * FILLS / max(took, FILLS / 100)))


def ratio(f, calls):
    """Least CPU time of the kernel over that of its twin, PAIRS of them in turns. calls: (of f with the kernel, without) in each timing."""
    best = [np.inf, np.inf]
    for _ in range(PAIRS):
        for side, n in enumerate(calls):
            with _native.off() if side else contextlib.nullcontext():
                t = time.thread_time()
                for _ in range(n):
                    f()
                best[side] = min(best[side], (time.thread_time() - t) / n)
    return best[0] / best[1]


def judge(names, read, sleep=time.sleep, now=time.monotonic):
    """({name: its readings}, the names that are slower). read(name) measures one case once: its ratio over the stored one. All are read,
    those over the limit again, those still over a third time, each at least APART seconds after the reading before of that case."""
    got, at, due = {n: [] for n in names}, {}, list(names)
    for _ in range(3):
        for n in due:
            if n in at:
                sleep(max(0.0, at[n] + APART - now()))
            got[n].append(read(n))
            at[n] = now()
        due = [n for n in due if got[n][-1] > LIMIT]
    return got, due


def check(argv):
    """See the module's docstring. Returns the process's exit code."""
    p = argparse.ArgumentParser(prog="native_speed.py --check")
    p.add_argument("--check", action="store_true")
    p.add_argument("--store", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--plant", type=float)
    p.add_argument("--file", default=STORED)
    a = p.parse_args(argv)
    libc = ctypes.CDLL(None)                                             # glibc gives big arrays back and faults them in anew, or not, by
    if hasattr(libc, "mallopt"):                                         # what ran before: fixed here, so that a ratio does not hang on it
        libc.mallopt(-3, 32 << 20), libc.mallopt(-1, 1 << 30)            # M_MMAP_THRESHOLD, M_TRIM_THRESHOLD
    if a.plant:                                                          # before the cases are made: what they hold comes from it, and
        for m in _native.CPU:                                            # their arrays lie as in a run without
            if _native.load(m):
                _native._loaded[m] = Planted(_native.load(m), a.plant)
    every = cases()
    unknown = set(a.only or ()) - set(every)
    if unknown:
        p.error(f"no case {sorted(unknown)}; there are {sorted(every)}")
    chosen = {k: v for k, v in every.items() if not a.only or k in a.only}
    missing = sorted({m for m, _ in chosen.values() if _native.load(m) is None})
    if missing:
        sys.exit(f"not built or switched off: {missing}; run python setup.py build_ext --inplace")
    with open("/proc/cpuinfo") if os.path.exists("/proc/cpuinfo") else contextlib.nullcontext([]) as info:
        cpu = next((line.split(":", 1)[1].strip() for line in info if line.startswith("model name")), platform.processor())
    made = {"cpu": cpu, "numpy": np.__version__}
    calls = {}
    for name, (_, f) in chosen.items():
        f()
        with _native.off():
            f()
            slow = calls_to_fill(f)
        calls[name] = calls_to_fill(f), slow
    if a.store:
        stored = json.loads(open(a.file).read()) if a.only and os.path.exists(a.file) else {"cases": {}}
        got = {name: [] for name in chosen}
        for _ in range(5):                               # in rounds, so that the five of a case lie apart in time, not in one bad spell
            for name, (_, f) in chosen.items():
                got[name].append(ratio(f, calls[name]))
        for name in chosen:
            stored["cases"][name] = float(np.median(got[name]))
            print(f"{name:22s} kernel/NumPy {stored['cases'][name]:.5f}  (of five {min(got[name]):.5f} to {max(got[name]):.5f})", flush=True)
        with open(a.file, "w") as f_:
            json.dump({**made, "cases": dict(sorted(stored["cases"].items()))}, f_, indent=1)
            f_.write("\n")
        return 0
    with open(a.file) as f_:
        stored = json.load(f_)
    if (stored["cpu"], stored["numpy"]) != (made["cpu"], made["numpy"]):
        print(f"the stored ratios are of {stored['cpu']}, NumPy {stored['numpy']}; this is {made['cpu']}, NumPy {made['numpy']}: "
              "a difference may be the machine's. Store them here first, from a trusted commit")
    slower = []
    for turn in range(a.repeats):
        got, over = judge(chosen, lambda name: ratio(chosen[name][1], calls[name]) / stored["cases"][name])
        slower += over
        for name, readings in got.items():
            print(f"{name:22s} {min(readings):5.2f} of the stored ratio  {'SLOWER' if name in over else 'ok'}"
                  + (f"  (readings {', '.join(f'{x:.2f}' for x in readings)})" if len(readings) > 1 else "")
                  + (f"  repeat {turn + 1}" if a.repeats > 1 else ""), flush=True)
    print(f"{len(slower)} of {len(chosen) * a.repeats} measurements slower than {LIMIT:.2f} times the stored ratio"
          + (f": {sorted(set(slower))}" if slower else ""))
    return 1 if slower else 0


RUNS = {"features": run_features, "ba": run_ba, "msckf": run_msckf, "lidar": run_lidar, "window": run_window,
        "preint": run_preint, "maps": run_maps, "grid": run_grid, "registration": run_registration, "graph": run_graph,
        "tsdf": run_tsdf, "tree": run_tree, "direct": run_direct, "place": run_place}
CUDA = {"features_cuda": run_features_cuda, "grid_cuda": run_grid_cuda, "maps_cuda": run_maps_cuda,
        "ba_cuda": run_ba_cuda, "registration_cuda": run_registration_cuda, "tsdf_cuda": run_tsdf_cuda, "orb_cuda": run_orb_cuda,
        "klt_cuda": run_klt_cuda}

if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check(sys.argv[1:]))
    names = sys.argv[1:] or list(RUNS)          # the CUDA ones only by name
    missing = [n for n in (*names, *(["chol"] if "graph" in names else [])) if _native.load(n) is None]
    if missing:
        sys.exit(f"not built or switched off: {missing}; run python setup.py build_ext --inplace")
    sys.exit(0 if all([{**RUNS, **CUDA}[n]() for n in names]) else 1)
