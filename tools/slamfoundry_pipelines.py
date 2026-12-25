"""Where the time goes in slamfoundry's pipelines on real data: the measurement that decides which kernels go native.

Run: python tools/slamfoundry_pipelines.py [slam lidar window msckf ba map3d map2d match loop place direct klt]
(OPENBLAS_NUM_THREADS=1, one process at a time)

Each pipeline runs twice: once bare for the wall time, once under cProfile for the shares (cProfile slows Python calls
but not compiled code, so shares of small Python functions read high). Reading images and the KLT front end are outside
the timed part. Known answer, set before the first run: each pipeline must land on its dataset's ground truth (rigid
fit, ATE below the bound in PIPES), or its times are of a broken run and are not printed as valid. Where there is no
such truth the answer comes from another program or from plain geometry; each builder says which.
"""
import cProfile
import io as _io
import os
import pstats
import sys
import time

import cv2
import numpy as np

from slamfoundry import ba, camera, datasets, direct, features, grid, lio, maps, place, system, vio, vo
from slamfoundry import eval as ev

cv2.setNumThreads(1)
X0_SD = np.array([0.01] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3)


def ate(p_est, p_ref):
    p_est, p_ref = np.asarray(p_est), np.asarray(p_ref)
    s, R, t = ev.umeyama(p_est, p_ref, with_scale=False)
    return float(np.sqrt(np.mean(np.sum((p_est @ R.T + t - p_ref) ** 2, 1))))


def slam(n=300):
    cal, d = datasets.kitti_calib("00"), datasets.kitti_dir("00")
    K, b = cal["P0"][:, :3], camera.stereo_from_P(cal["P0"], cal["P1"])[1]
    z = np.load(os.path.join(os.environ["SLAM_EXTRA"], "ch16_cache/voc_euroc.npz"), allow_pickle=True)
    v = place.Vocabulary.__new__(place.Vocabulary)
    v.k, v.L, v.centres, v.word, v.idf = 10, 4, z["centres"], z["word"], z["idf"]
    v.children, v.W = [np.array(c[1:], int) for c in z["children"]], len(z["idf"])
    im = [[cv2.imread(str(d / f"image_{c}" / f"{k:06d}.png"), 0) for c in (0, 1)] for k in range(n)]
    ref = datasets.kitti_poses("00")[:n, :3, 3]

    def run():
        s = system.KeyframeSLAM(K, b, v)
        for L, Rt in im:
            s.step(L, Rt)
        return ate(np.asarray(s.trajectory())[:, :3, 3], ref)
    return run, n, "frame"


def lidar(n=150):
    scans = [datasets.kitti_velodyne(i, "00")[:, :3].astype(float) for i in range(n)]
    Tr = datasets.kitti_calib("00")["T_cam0_velo"]
    ref = (datasets.kitti_poses("00")[:n] @ Tr)[:, :3, 3]

    def run():
        o = lio.Odometry()
        for P in scans:
            o.step(P)
        return ate(np.array(o.poses)[:, :3, 3], ref)
    return run, n, "scan"


def _euroc(n=1200, seq="V2_01_easy"):
    maps, K, b, T_BC = vo.euroc_rectify(seq)
    t, files, _, ok = features.euroc_camera_poses(seq)
    first = int(np.argmax(ok))                                   # the images start before the ground truth does
    t, files = t[first:first + n], files[first:first + n]

    def frames():
        for ti, f in zip(t, files):
            yield (ti, cv2.remap(cv2.imread(str(f), 0), *maps[0], cv2.INTER_LINEAR),
                   cv2.remap(cv2.imread(str(f).replace("cam0", "cam1"), 0), *maps[1], cv2.INTER_LINEAR))
    _, L, Rt = next(frames())
    tracks = vio.klt_tracks(frames(), vo.stereo_row_offset(L, Rt))
    tg, Tg, raw = datasets.euroc_groundtruth(seq)
    i = [int(np.argmin(np.abs(tg - f[0]))) for f in tracks]
    k = i[0]
    x0 = vio.State(Tg[k][:3, :3], Tg[k][:3, 3], raw[k, 8:11], raw[k, 11:14], raw[k, 14:17])     # started at the truth
    return tracks, vio.Cam(K, b, T_BC, 1.0), x0, datasets.euroc_imu(seq), np.array([Tg[j][:3, 3] for j in i])


def window():
    tr, cam, x0, imu, ref = _euroc()
    return lambda: ate([x.p for x in vio.run_window(tr, cam, x0, imu=imu, prior_sig=X0_SD)[1]], ref), len(tr), "keyframe"


def msckf():
    tr, cam, x0, imu, ref = _euroc()
    return lambda: ate([x.p for x in vio.run_msckf(tr, cam, x0, np.diag(X0_SD ** 2), imu, fej=True)[1]], ref), len(tr), "keyframe"


def ba_bal():
    prob, s0 = ba.read_bal(os.path.join(os.environ["SLAM_EXTRA"], "bal/problem-21-11315-pre.txt.bz2"))

    def run():
        s = ba.solve(prob, s0, max_iter=10)[0]
        return float(np.sqrt(2 * ba.cost(prob, s) / len(prob.ci)))      # px, not metres: no ground truth in BAL
    return run, 10, "iteration"


def _velo_poses(frames):
    """Ground-truth Velodyne poses of these frames of KITTI 00, in the frame of the first one."""
    return maps.sensor_poses(datasets.kitti_poses("00")[frames], datasets.kitti_calib("00")["T_cam0_velo"])


def _unknown(origins, points, v, known, n=20):
    """Share of the cells that points and beams must have touched and that a map does not know. No ray traversal: the
    end points, and n random places on the beam to the first point of every end cell (the one that is cast). known takes
    (N, d) cell indices. Expected 0; at most a few places so near a cell face that rounding decides."""
    rng, miss, tot = np.random.default_rng(0), 0, 0
    for o, P in zip(origins, points):
        P = P[np.unique(np.floor(P / v), axis=0, return_index=True)[1]]
        s = rng.uniform(0, 1, (len(P), n, 1))
        X = np.concatenate([P, (o + s * (P[:, None] - o)).reshape(-1, P.shape[1])])
        k = known(np.floor(X / v).astype(np.int64))
        miss, tot = miss + int((~k).sum()), tot + len(k)
    return miss / tot


def map3d(first=2300, n=30, v=0.2):
    """Chapter 28's occupancy map: every fifth scan at its true pose, returns from 3 to 50 m. Answer: _unknown, and
    Open3D's VoxelGrid of the same points: no voxel of it may be missing."""
    import open3d as o3d
    k = np.arange(first, first + 5 * n, 5)
    T, scans = _velo_poses(k), [datasets.kitti_velodyne(i)[:, :3].astype(float) for i in k]
    W = []
    for S, X in zip(T, scans):
        r = np.linalg.norm(X, axis=1)
        W.append(X[(r > 3) & (r < 50)] @ S[:3, :3].T + S[:3, 3])
    P = np.concatenate(W)
    lo = np.floor(P.min(0) / v)
    vg = o3d.geometry.VoxelGrid.create_from_point_cloud_within_bounds(
        o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)), v, lo * v, P.max(0) + v)
    ref = maps.pack(np.array([x.grid_index for x in vg.get_voxels()]) + lo.astype(np.int64))

    def run():
        m = maps.build(T, scans, v, 3.0, 50.0)
        run.out = m.keys, m.l
        return max(_unknown(T[::10, :3, 3], W[::10], v, lambda c: m.state(maps.pack(c)) != 0), (m.state(ref) == 0).mean())
    return run, n, "scan"


def _scans2d(frames):
    return [grid.scan_2d(datasets.kitti_velodyne(i))[0] for i in frames]


def map2d(first=100, n=100, v=0.2):
    """Chapter 25's occupancy grid: every fifth scan at its true pose. Answer: _unknown."""
    k = np.arange(first, first + 5 * n, 5)
    x, scans = grid.to_2d(_velo_poses(k)), _scans2d(k)
    box = np.r_[x[:, :2].min(0) - 90, x[:, :2].max(0) + 90]

    def run():
        g = grid.build(x, scans, box, v)
        run.out = g.l
        return _unknown(x[::10, :2], [grid.transform(a, P) for a, P in zip(x[::10], scans[::10])], v,
                        lambda c: g.l[tuple((c - g.k0).T)] != 0)
    return run, n, "scan"


def _matches(pairs, guess, **kw):
    """Chapter 25's matcher over pairs of scans of KITTI 00. Answer: the median distance to the true relative position."""
    k, inv = np.unique(np.array(pairs), return_inverse=True)
    x, scans = grid.to_2d(_velo_poses(k)), _scans2d(k)
    jobs = [(grid.thin(scans[i], 0.1), grid.thin(scans[j], 0.25), grid.between(x[i], x[j])) for i, j in inv.reshape(-1, 2)]

    def run():
        run.out = [grid.match(ref, Q, guess(gt), **kw) for ref, Q, gt in jobs]
        return float(np.median([np.hypot(*(o[0] - gt)[:2]) for o, (*_, gt) in zip(run.out, jobs)]))
    return run, len(jobs), "match"


def match(first=100, n=12, step=25):
    """Consecutive scans, no motion prior, window 2 m and 6 deg."""
    return _matches([(i, i + 1) for i in range(first, first + n * step, step)], lambda gt: np.zeros(3))


def loop(n=6):
    """The loop closures of chapter 25: a revisit, a guess 3 m and 3 deg off, window 8 m and 8 deg. The ground truth of the
    two passes disagrees by up to 2 m there (chapter 25, ledger), hence the wide bound."""
    p = datasets.kitti_poses("00")[:, :3, 3]
    pairs = [(100 + int(np.argmin(np.linalg.norm(p[100:300] - p[j], axis=1))), j) for j in range(1565, 1565 + 10 * n, 10)]
    return _matches(pairs, lambda gt: gt + [2.0, 2.0, np.radians(3)], win_xy=8.0, win_th=np.radians(8.0), coarse=16)


def scan_place():
    """Scan Context of 110 scans and of 110 more on the same street 1450 frames later, then one search per scan. Answer:
    the share of the scans that come within 4 m of an old one whose match is more than 4 m away by the ground truth."""
    k = np.r_[100:210, 1540:1650]
    scans, p = [datasets.kitti_velodyne(i)[:, :3] for i in k], datasets.kitti_poses("00")[k, :3, 3]
    has = np.flatnonzero(place.revisit_labels(p, 4.0, 100)[0])

    def run():
        SC = np.array([place.scan_context(P, z_offset=1.73) for P in scans])
        keys = np.array([place.ring_key(s) for s in SC])
        run.out = [place.sc_query(SC, keys, i, 100) for i in range(len(k))]
        return float(np.mean([np.linalg.norm(p[i] - p[run.out[i][0]]) > 4.0 for i in has]))
    return run, len(k), "scan"


def direct_vo(first=1000, n=60):
    cal, d = datasets.kitti_calib("00"), datasets.kitti_dir("00")
    K, b = cal["P0"][:, :3], camera.stereo_from_P(cal["P0"], cal["P1"])[1]
    im = [[cv2.imread(str(d / f"image_{c}" / f"{k:06d}.png"), 0) for c in (0, 1)] for k in range(first, first + n)]
    ref = datasets.kitti_poses("00")[first:first + n, :3, 3]
    return lambda: ate(direct.direct_vo(im, K, b)[0][:, :3, 3], ref), n, "frame"


def klt(first=1000, n=20, step=10):
    """Up to 500 corners per pair, as in chapter 8. Answer: the median distance to OpenCV's tracker, in pixels."""
    d = datasets.kitti_dir("00") / "image_0"
    crit, jobs = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01), []
    for k in range(first, first + n * step, step):
        a, b = (cv2.imread(str(d / f"{i:06d}.png"), 0) for i in (k, k + 1))
        p = features.shi_tomasi(a, 500, 0.01, 7)[0]
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p.astype(np.float32)[:, None], None, winSize=(21, 21), maxLevel=3,
                                            criteria=crit)
        jobs.append((a, b, p, q[:, 0], ok.ravel() == 1))

    def run():
        run.out = [features.klt(a, b, p) for a, b, p, *_ in jobs]
        return float(np.median(np.concatenate([np.linalg.norm((o[0] - q)[ok], axis=1) for o, (*_, q, ok) in zip(run.out, jobs)])))
    return run, n, "pair"


# name: (builder, bound on the known answer). Bounds: about three times what the chapters publish for the same system, or
# the bound of the chapter's own check; for the two maps one cell in ten thousand.
PIPES = {"slam": (slam, 3.0), "lidar": (lidar, 1.5), "window": (window, 0.3), "msckf": (msckf, 0.3), "ba": (ba_bal, 2.0),
         "map3d": (map3d, 1e-4), "map2d": (map2d, 1e-4), "match": (match, 0.05), "loop": (loop, 2.5),
         "place": (scan_place, 0.1), "direct": (direct_vo, 1.5), "klt": (klt, 0.05)}

if __name__ == "__main__":
    for name in sys.argv[1:] or PIPES:
        build, bound = PIPES[name]
        run, n, unit = build()
        t = time.perf_counter(); err = run(); wall = time.perf_counter() - t
        print(f"\n== {name}: {1000 * wall / n:.1f} ms per {unit} ({n}), known answer {err:.3g} "
              f"(bound {bound}) {'PASS' if err < bound else 'FAIL'}, load {os.getloadavg()[0]:.1f}", flush=True)
        pr = cProfile.Profile(); pr.runcall(run)
        st = pstats.Stats(pr, stream=_io.StringIO())
        tot = st.total_tt
        rows = sorted(st.stats.items(), key=lambda kv: -kv[1][2])[:14]
        for (f, line, fn), (_, nc, tt, ct, _) in rows:
            print(f"  {100 * tt / tot:5.1f} % self {100 * ct / tot:5.1f} % cum {nc:8d} calls  {os.path.basename(f)}:{line} {fn}"[:130])
