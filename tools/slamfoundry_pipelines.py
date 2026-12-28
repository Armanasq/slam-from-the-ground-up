"""Where the time goes in slamfoundry's pipelines on real data: the measurement that decides which kernels go native.

Run: python tools/slamfoundry_pipelines.py [slam lidar ...], the names in PIPES
(OPENBLAS_NUM_THREADS=1, one process at a time)

Each pipeline runs twice: once bare for the wall time, once under cProfile for the shares (cProfile slows Python calls
but not compiled code, so shares of small Python functions read high). Reading images and the KLT front end are outside
the timed part. Known answer, set before the first run: each pipeline must land on its dataset's ground truth (rigid
fit, ATE below the bound in PIPES), or its times are of a broken run and are not printed as valid. Where there is no
such truth the answer comes from another program or from plain geometry; each builder says which.

The last line of a job says where its time goes. NumPy and Python work is charged to the function of slamfoundry that asked for it; OpenCV,
SciPy, LAPACK, GTSAM, zlib and the compiled kernels are counted apart, because a new kernel would not replace them. The highest possible gain is what
remains if everything of the first kind took no time.
"""
import cProfile
import io as _io
import os
import pstats
import sys
import tempfile
import time

import cv2
import numpy as np

from slamfoundry import (assoc, ba, calib, camera, certify, compare, datasets, direct, dynamic, features, fusion, gnss, graph, grid, lio, maps, place, pose,
                         semantic, spline, system, vio, vo)
from slamfoundry import eval as ev

cv2.setNumThreads(1)
X0_SD = np.array([0.01] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3)


def ate(p_est, p_ref):
    p_est, p_ref = np.asarray(p_est), np.asarray(p_ref)
    s, R, t = ev.umeyama(p_est, p_ref, with_scale=False)
    return float(np.sqrt(np.mean(np.sum((p_est @ R.T + t - p_ref) ** 2, 1))))


def _voc():
    z = np.load(os.path.join(os.environ["SLAM_EXTRA"], "ch16_cache/voc_euroc.npz"), allow_pickle=True)
    v = place.Vocabulary.__new__(place.Vocabulary)
    v.k, v.L, v.centres, v.word, v.idf = 10, 4, z["centres"], z["word"], z["idf"]
    v.children, v.W = [np.array(c[1:], int) for c in z["children"]], len(z["idf"])
    return v


def _kitti(frames, seq="00", cams=(0, 1)):
    cal, d = datasets.kitti_calib(seq), datasets.kitti_dir(seq)
    im = [[cv2.imread(str(d / f"image_{c}" / f"{k:06d}.png"), 0) for c in cams] for k in frames]
    return cal["P0"][:, :3], camera.stereo_from_P(cal["P0"], cal["P1"])[1], im, datasets.kitti_poses(seq)[list(frames), :3, 3]


def slam(n=300):
    (K, b, im, ref), v = _kitti(range(n)), _voc()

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


def _map(n=300):
    (K, b, im, ref), s = _kitti(range(n)), None
    s = system.KeyframeSLAM(K, b, _voc())
    for L, R in im:
        s.step(L, R)
    return s, im, ref


def _npz():
    return os.path.join(tempfile.mkdtemp(), "map.npz")


def save():
    """The map of `slam`. Answer: the trajectory of the map read back, equal bit for bit (0)."""
    (s, *_), path = _map(), _npz()

    def run():
        s.save(path)
    run.answer = lambda: float(not np.array_equal(system.KeyframeSLAM.load(path).trajectory(), s.trajectory()))
    return run, 1, "map"


def load():
    """The same file. Answer: as for save."""
    (s, *_), path = _map(), _npz()
    s.save(path)

    def run():
        run.out = system.KeyframeSLAM.load(path)
        return float(not np.array_equal(run.out.kfT, s.kfT))
    return run, 1, "map"


def localise(n=300, step=10):
    """Left images of the frames between keyframes, asked of the finished map. Answer: the largest distance to the pose the
    map has for that frame, which slam's answer ties to the ground truth; inf if fewer than three in four are found."""
    s, im, _ = _map(n)
    T, k = s.trajectory(), [i for i in range(5, n, step) if i not in s.kf_frame]

    def run():
        P = [s.localise(im[i][0])[0] for i in k]
        d = [np.linalg.norm(p[:3, 3] - T[i, :3, 3]) for p, i in zip(P, k) if p is not None]
        return max(d) if len(d) >= 0.75 * len(k) else np.inf
    return run, len(k), "image"


def _orb(frames, n=1000):
    d = datasets.kitti_dir("00") / "image_0"
    return [cv2.ORB_create(n).detectAndCompute(cv2.imread(str(d / f"{k:06d}.png"), 0), None)[1] for k in frames]


def vocabulary(n=100, step=45):
    """k-medians, 10 branches, 4 levels, on 1000 descriptors of each image. Answer: the share of descriptors whose word is not
    the one that OpenCV's matcher finds on the way down the tree (it takes the first of equal distances too)."""
    D = np.concatenate(_orb(range(0, n * step, step)))

    def run():
        run.v = place.Vocabulary(D, 10, 4)
    run.answer = lambda: _words_differ(run.v, D[::50])
    return run, len(D) / 1000, "1000 descriptors"


def _words_differ(v, D):
    bf, bad = cv2.BFMatcher(cv2.NORM_HAMMING), 0
    for d in D:
        i = 0
        while len(c := v.children[i]):
            i = c[bf.match(d[None], v.centres[c])[0].trainIdx]
        bad += v.word[i] != v.transform(d[None])[0]
    return bad / len(D)


def words(n=60):
    """transform and bow of images with 2000 descriptors in the vocabulary of chapter 16. Answer: as for vocabulary."""
    v, D = _voc(), _orb(range(0, 5 * n, 5), 2000)
    bad = _words_differ(v, D[0][:200])

    def run():
        run.out = [place.bow(v.transform(d), v.idf) for d in D]
        return bad
    return run, n, "image"


def similarity(n=1000):
    """All pairs of n images. Answer: the largest difference to 1 - |a - b| / 2 on 200 pairs, summed by SciPy."""
    from scipy.spatial.distance import cityblock
    v = _voc()
    V, rng = np.array([place.bow(v.transform(d), v.idf) for d in _orb(range(n))], np.float32), np.random.default_rng(0)

    def run():
        run.out = place.similarity_matrix(V)
    run.answer = lambda: max(abs(1 - cityblock(V[a].astype(float), V[b].astype(float)) / 2 - run.out[a, b]) for a, b in rng.integers(0, n, (200, 2)))
    return run, n, "image"


def euroc_live(n=1200, seq="V2_01_easy"):
    """vio.StereoInertial as a robot would call it: raw images, IMU samples one by one, its own start."""
    t, files, _, _ = features.euroc_camera_poses(seq)
    t, files = t[:n], [str(f) for f in files[:n]]
    im = [(cv2.imread(f, 0), cv2.imread(f.replace("cam0", "cam1"), 0)) for f in files]
    ti, w, a = datasets.euroc_imu(seq)
    tg, Tg, _ = datasets.euroc_groundtruth(seq)

    def run():
        e, k = vio.StereoInertial(camera.euroc_cameras(seq)), 0
        for ts, (L, R) in zip(t, im):
            while k < len(ti) and (k == 0 or ti[k - 1] < ts):
                e.imu(ti[k], w[k], a[k])
                k += 1
            if ts >= ti[0]:
                e.images(ts, L, R)
        e.window.flush()
        ts, X = zip(*e.window.out)
        i, j = ev.associate(tg, np.array(ts), 0.003)
        return ate(np.array([x.p for x in X])[j], Tg[i, :3, 3])
    return run, n, "image"


def tracker(n=1200, seq="V2_01_easy"):
    """vio.StereoTracker alone, on rectified images. Answer: the median error in pixels of the tracks between keyframes under
    the poses of the ground truth."""
    M, K, b, T_BC = vo.euroc_rectify(seq)
    t, files, _, ok = features.euroc_camera_poses(seq)
    i = np.flatnonzero(ok)[:n]
    im = [[cv2.remap(cv2.imread(str(files[k]).replace("cam0", c), 0), *m, cv2.INTER_LINEAR) for c, m in zip(("cam0", "cam1"), M)] for k in i]
    off = vo.stereo_row_offset(*im[0])
    tg, Tg, _ = datasets.euroc_groundtruth(seq)
    g = [int(np.argmin(np.abs(tg - x))) for x in t[i]]

    def run():
        tr = vio.StereoTracker(off)
        out = [k for k in (tr.step(ts, L, R) for ts, (L, R) in zip(t[i], im)) if k]
        return float(np.median(calib.transfer_residual(out, K, b, T_BC, t[i], Tg[g, :3, :3], Tg[g, :3, 3])[1]))
    return run, len(i), "image"


def align(first=1000, n=10):
    """direct.align_se3 between KITTI frames, points and pyramids given, started from no motion. Answer: median distance (m) to the
    ground truth's motion."""
    K, b, im, _ = _kitti(range(first, first + n + 1))
    T = datasets.kitti_poses("00")[first:first + n + 1]
    jobs = [(im[i][0], im[i + 1][0], *direct.select_points(im[i][0], direct.stereo_depth(*im[i], K[0, 0], b))) for i in range(n)]

    def run():
        run.out = [direct.align_se3(I, J, u, z, K)[0] for I, J, u, z in jobs]
        return float(np.median([np.linalg.norm(o[:3, 3] - (pose.inv_T(T[i + 1]) @ T[i])[:3, 3]) for i, o in enumerate(run.out)]))
    return run, n, "pair"


def affine(n=10, size=100):
    """direct.align_affine on templates of a KITTI image warped by OpenCV. Answer: the largest corner error in pixels."""
    I = cv2.GaussianBlur(_kitti([1000])[2][0][0], (0, 0), 1.0)
    p, c = np.array([0.03, -0.02, 0.02, -0.03, 2.0, -1.5]), [np.array([200.0 + 80 * k, 200.0]) for k in range(n)]
    A = [direct.affine_matrix(p) for _ in c]
    jobs = [(I, cv2.warpAffine(I, np.c_[a[:2, :2], x + a[:2, 2] - a[:2, :2] @ x], I.shape[::-1], flags=cv2.INTER_CUBIC), x) for a, x in zip(A, c)]

    def run():
        return max(direct.corner_rms(direct.align_affine(I, J, x, size, np.zeros(6), levels=2)[0], p, size) for I, J, x in jobs)
    return run, n, "template"


def camera_calibration(n=15):
    """camera.calibrate on 15 views of a board of 9 x 6 corners seen by EuRoC's camera, noise 0.2 px. Answer: the largest difference
    of fx, fy, cx, cy to cv2.calibrateCamera, in pixels."""
    K, D, size, _ = camera.euroc_camera()
    rng, P = np.random.default_rng(0), np.array([(0.05 * x, 0.05 * y, 0) for y in range(6) for x in range(9)])
    P = P - P.mean(0)
    uv = [camera.project(P @ pose.rotvec_to_R(rng.uniform(-0.6, 0.6, 3)).T + np.r_[rng.uniform(-0.05, 0.05, 2), rng.uniform(0.5, 0.8)], K, D)
          + rng.normal(0, 0.2, (len(P), 2)) for _ in range(n)]
    C = cv2.calibrateCamera([P.astype(np.float32)] * n, [u.astype(np.float32)[:, None] for u in uv], size, None, None, flags=cv2.CALIB_FIX_K3,
                            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-15))[1]
    return lambda: float(np.abs(camera.calibrate(P, np.array(uv))["K"] - C).max()), 1, "calibration"


def camera_imu(seq="V2_01_easy", every=2):
    """calib.calibrate_rotation on a whole flight. The camera's rotations are the ground truth's. Answer: degrees between
    the rotation found and sensor.yaml's, from a start 3 degrees off."""
    t, _, T, ok = features.euroc_camera_poses(seq)
    t, R, imu = t[ok][::every], T[ok][::every, :3, :3], datasets.euroc_imu(seq)
    T_BC = datasets.yaml_T(datasets.euroc_dir(seq) / "cam0" / "sensor.yaml")[:3, :3]
    R0 = pose.rotvec_to_R(np.radians([2.0, 2.0, 0])) @ T_BC

    def run():
        o = run.out = calib.calibrate_rotation(t, R, imu, R0)
        return float(np.degrees(pose.rotation_angle(o["R_BC"].T @ T_BC))) + (0 if abs(o["td"]) < 0.01 else np.inf)
    return run, 1, "calibration"


def spline_fit(dt=0.1):
    """Chapter 22's spline through a whole flight of Vicon poses. Answer: median distance (mm) of the spline to the poses at the
    samples."""
    t, T, _ = datasets.euroc_vicon()
    t = t - t[0]

    def run():
        s = run.out = spline.fit(t, T, dt)
        return float(1e3 * np.median(np.linalg.norm(spline.r3_eval(s.P, s.t0, s.dt, t)[0] - T[:, :3, 3], axis=1)))
    return run, len(t) / 1000, "1000 poses"


def _g2o(name):
    g = graph.read_g2o(os.path.join(os.environ["SLAM_EXTRA"], "g2o", f"{name}.g2o"))
    d = g["G"].dim // 3 + 1
    return g, certify.sync_edges(g["factors"], g["info"], d), d


def chordal(name="sphere2500"):
    """certify.chordal_start. Answer: its cost over the best one, less 1. The best cost is SE-Sync's, table 1 of Rosen et al. 2019."""
    g, e, d = _g2o(name)
    M = certify.data_matrix(e)

    def run():
        X = run.out = certify.chordal_start(g["factors"])
        return certify.cost(M, certify.stack(X)) / 1687.0 - 1
    return run, 1, "graph"


def certificate(name="sphere2500"):
    """certify.newton from the chordal start, then certify.certify. Answer: relative distance of the cost to SE-Sync's; inf if the
    certificate does not hold."""
    g, e, d = _g2o(name)
    M, n = certify.data_matrix(e), e["n"]
    Y = certify.stack(certify.chordal_start(g["factors"]))
    x, _ = certify.newton(e, M, certify.lift_state(Y, n, d, d))
    Y = certify.optimal_translations(M, certify.LiftedSync(e, d).to_Y(x), n)
    eta = 1e-9 * abs(certify.eigsh(M, k=1, which="LA", return_eigenvectors=False)[0])

    def run():
        c = run.out = certify.certify(M, Y, n, d, eta)
        return abs(c["F"] / 1687.0 - 1) if c["ok"] else np.inf
    return run, 1, "certificate"


def newton(name="sphere2500"):
    """certify.newton alone, from the chordal start. Answer: as above."""
    g, e, d = _g2o(name)
    M, n = certify.data_matrix(e), e["n"]
    x0 = certify.lift_state(certify.stack(certify.chordal_start(g["factors"])), n, d, d)

    def run():
        x, h = certify.newton(e, M, x0)
        return abs(h["cost"][-1] / 1687.0 - 1)
    return run, 1, "solve"


def gnss_graph(n=1000, every=10):
    """fusion.build_graph and solve: odometry of KITTI 00 with noise, a fix every 10 frames. Answer: how far the error of the fixed
    frames is from the closed form of fusion.rw_fix, as a share."""
    T = datasets.kitti_poses("00")[:n]
    rng = np.random.default_rng(0)
    odo, fixes = fusion.noisy_odometry(T, 0.05, 0.0, rng), fusion.gnss_fixes(T, every, 1.0, rng)
    want = np.sqrt(3 * fusion.rw_fix(0.05 ** 2, 1.0, every)["mean"])

    def run():
        X = fusion.solve(*fusion.build_graph(odo, fixes, fusion.odo_sigmas(0.05, 0.0), 1.0, T0=None))
        return abs(np.sqrt(np.mean(np.sum((X[:, :3, 3] - T[:, :3, 3]) ** 2, 1))) / want - 1)
    return run, n, "pose"


def ekf_slam():
    """assoc.run_ekf over chapter 06's world. Answer: metres from the true end."""
    s = assoc.simulate(assoc.make_world()[0])
    return lambda: float(np.linalg.norm(assoc.run_ekf(s)["mu"][:2] - s["x"][-1, :2])), len(s["obs"]), "pose"


def joint_association(n=10):
    """assoc.jcbb at the loop closure of chapter 06's world. Answer: the share of measurements given to a wrong landmark."""
    jobs = []
    for seed in range(n):
        s = assoc.simulate(assoc.make_world()[0], seed=seed)
        st = assoc.run_ekf(s, stop=190)
        ids, Z = s["obs"][190]
        jobs.append((st["mu"], st["P"], Z, s["R"], np.array([st["slot"].get(i, -1) for i in ids])))

    def run():
        got = [assoc.jcbb(*j[:4])[0] for j in jobs]
        return float(np.mean(np.concatenate([g != j[4] for g, j in zip(got, jobs)])))
    return run, n, "image"


def fastslam():
    """assoc.run_fastslam with 100 particles in the same world. Answer: metres from the true end, best particle."""
    s = assoc.simulate(assoc.make_world()[0])

    def run():
        o = assoc.run_fastslam(s)
        return float(np.linalg.norm(o["poses"][-1, np.argmax(o["w"]), :2] - s["x"][-1, :2]))
    return run, len(s["obs"]), "pose"


def rgbd(n=200, seq="sitting_static", reject="mc"):
    """dynamic.rgbd_vo with the test for moving points."""
    S = dynamic.tum_sequence(seq)
    fr = [(g, d, None) for g, _, d in (dynamic.tum_frame(S, k) for k in range(n))]
    i, j = ev.associate(S["t_gt"], S["t"][:n], 0.02)

    def run():
        T = run.out = dynamic.rgbd_vo(fr, dynamic.K_FR3, reject=reject)[0]
        return ate(T[j, :3, 3], S["T_gt"][i, :3, 3])
    return run, n, "frame"


def change(n=60, v=0.05):
    """dynamic.session_map of two halves of a recording of a room, and their difference. Answer: the share of voxels occupied in both maps
    that `difference` does not call persistent, counted with Python sets."""
    S = dynamic.tum_sequence("sitting_static")
    i, j = ev.associate(S["t_gt"], S["t"], 0.02)
    j, i = j[::8][:n], i[::8][:n]
    C, T = [dynamic.depth_cloud(dynamic.tum_frame(S, k)[2], dynamic.K_FR3) for k in j], S["T_gt"][i]

    def run():
        A, B = (dynamic.session_map(C[s], T[s], v) for s in (slice(0, n // 2), slice(n // 2, n)))
        run.out = A, B, dynamic.difference(A, B)

    def answer():
        A, B, D = run.out
        both = set(A.occupied().tolist()) & set(B.occupied().tolist())
        return 1 - len(both & set(D["persistent"].tolist())) / len(both)
    run.answer = answer
    return run, n, "image"


def semantic_map(first=600, n=100, v=0.2):
    """Chapter 30 without the network: SemanticKITTI's labels carried into voxels through the camera, counted, clustered. Answer: the share of
    car voxels where the clusters differ from scipy.ndimage.label's."""
    from scipy import ndimage
    cal, k = datasets.kitti_calib("00"), range(first, first + n)
    T, scans = _velo_poses(k), [datasets.kitti_velodyne(i)[:, :3] for i in k]
    lab = [semantic.SK_TO_COURSE[semantic.read_labels(os.path.join(os.environ["SLAM_EXTRA"], f"semantickitti/sequences/00/labels/{i:06d}.label"), len(X))[0]]
           for i, X in zip(k, scans)]

    def run():
        key, cls = [], []
        for S, X, c in zip(T, scans, lab):
            _, i = semantic.project(cal["P2"], cal["T_cam0_velo"], X, 1241, 376)
            key.append(maps.voxel_keys(pose.transform(S, X[i]), v))
            cls.append(np.maximum(c[i], 0))
        keys, vox = np.unique(np.concatenate(key), return_inverse=True)
        cls = np.concatenate(cls)
        logp = np.log(np.where(cls[:, None] == np.arange(semantic.K), 0.8, 0.05))
        semantic.fuse_counts(vox, cls, len(keys))
        car = keys[semantic.fuse_logprob(vox, logp, len(keys)).argmax(1) == 1]
        run.out = car, semantic.scene_graph(car, v, T[:, :3, 3])["voxel_label"]

    def answer():
        car, mine = run.out
        c = maps.unpack(car)
        g = np.zeros(np.ptp(c, 0) + 1, bool)
        g[tuple((c - c.min(0)).T)] = True
        ref = ndimage.label(g, np.ones((3, 3, 3)))[0][tuple((c - c.min(0)).T)]
        pairs = np.unique(np.c_[mine, ref], axis=0)
        return len(pairs) / len(np.unique(ref)) - 1 + len(pairs) / len(np.unique(mine)) - 1
    run.answer = answer
    return run, n, "scan"


def octree(v=0.2):
    """maps.octree_nodes of the map of `map3d`. Answer: leaves at full depth without pruning, less the voxels."""
    r, *_ = map3d(v=v)
    r()
    keys, l = r.out

    def run():
        maps.octree_nodes(keys, l)
    run.answer = lambda: abs(maps.octree_nodes(keys, np.arange(len(keys)))[1] - len(keys))      # nothing to prune: every value is different
    return run, len(keys) / 1e6, "million voxels"


def verdict(seqs=("V2_01_easy", "V2_02_medium", "V2_03_difficult")):
    """compare.compare on 2 x 3 x 5 runs of ORB-SLAM3. Answer: the largest difference of an error to ev.umeyama and a hand sum."""
    from pathlib import Path
    from slamfoundry.__main__ import read

    def tried(f):
        try:
            return read(f)
        except ValueError:                                                 # as `slamfoundry compare` counts it: a failed run
            return None
    root = Path(os.environ["SLAM_EXTRA"]) / "orbslam3_runs"
    X = [{s: [tried(f) for f in sorted((root / m / s).glob("run_*/f_traj.txt"))[:5]] for s in seqs} for m in ("st", "si")]
    refs = {s: read(datasets.euroc_dir(s) / "state_groundtruth_estimate0" / "data.csv") for s in seqs}

    def run():
        run.out = compare.compare(*X, refs, ("stereo", "stereo-inertial"))

    def answer():
        d = 0
        for Y, e in zip(X, run.out.errors):
            for s in seqs:
                for t, x in ((t, x) for t, x in zip(Y[s], e[s]) if np.isfinite(x)):
                    i, j = ev.associate(refs[s], t, 0.01)
                    d = max(d, abs(ate(t.T[j, :3, 3], refs[s].T[i, :3, 3]) - x))
        return d
    run.answer = answer
    return run, 1, "comparison"


def fixes(n=1_000_000):
    """gnss.Local there and back for a day of fixes at 10 Hz along KITTI 00. Answer: the largest distance in metres."""
    p, L = datasets.kitti_poses("00")[:, [0, 2, 1], 3], gnss.Local(48.98, 8.39, 116.0)
    x = np.stack([np.interp(np.linspace(0, len(p) - 1, n), np.arange(len(p)), p[:, k]) for k in range(3)], 1)
    return lambda: float(np.abs(L.to_enu(L.from_enu(x)) - x).max()), n / 1e6, "million fixes"


# name: (builder, bound on the known answer). Bounds: about three times what the chapters publish for the same system, or
# the bound of the chapter's own check; for the two maps one cell in ten thousand.
PIPES = {"slam": (slam, 3.0), "lidar": (lidar, 1.5), "window": (window, 0.3), "msckf": (msckf, 0.3), "ba": (ba_bal, 2.0),
         "map3d": (map3d, 1e-4), "map2d": (map2d, 1e-4), "match": (match, 0.05), "loop": (loop, 2.5),
         "place": (scan_place, 0.1), "direct": (direct_vo, 1.5), "klt": (klt, 0.05), "save": (save, 0.5), "load": (load, 0.5),
         "localise": (localise, 0.3), "vocabulary": (vocabulary, 1e-9), "words": (words, 1e-9), "similarity": (similarity, 1e-6),
         "live": (euroc_live, 0.3), "tracker": (tracker, 1.0), "align": (align, 0.1), "affine": (affine, 0.1), "camera": (camera_calibration, 0.01),
         "camera_imu": (camera_imu, 1.0), "spline": (spline_fit, 1.0), "chordal": (chordal, 0.3), "newton": (newton, 5e-4),
         "certify": (certificate, 5e-4), "fusion": (gnss_graph, 0.3), "ekf": (ekf_slam, 1.0), "jcbb": (joint_association, 0.2),
         "fastslam": (fastslam, 1.0), "rgbd": (rgbd, 0.03), "change": (change, 1e-9), "semantic": (semantic_map, 1e-9), "octree": (octree, 0.5),
         "compare": (verdict, 1e-9), "gnss": (fixes, 1e-6)}


def shares(st):
    """{who: share of the time}: 'opencv', 'scipy', 'lapack', 'gtsam', 'zlib', 'kernel', and for the rest the function of slamfoundry that called it."""
    def kind(k):
        text = k[0] + k[2]
        if k[0] == "~" and hasattr(cv2, k[2].strip("<>")):
            return "opencv"
        if k[2] == "norm":                                                 # plain NumPy, although it lives in numpy.linalg
            return None
        for name, marks in (("kernel", ("slamfoundry._native",)), ("opencv", ("cv2",)), ("gtsam", ("gtsam",)), ("zlib", ("zlib",)), ("lapack", ("numpy/linalg", "umath_linalg")),
                            ("scipy", ("scipy", "superlu", "arpack", "sparsetools", "pocketfft"))):
            if any(m in text for m in marks) and "slamfoundry/" not in k[0]:
                return name
        return f"{os.path.basename(k[0])[:-3]}.{k[2]}" if "slamfoundry/" in k[0] else None
    out, left = {}, {k: v[2] for k, v in st.stats.items()}
    for _ in range(40):                                                    # upwards from callee to caller until a named one takes it
        up = {}
        for k, x in left.items():
            who, by = kind(k), st.stats[k][4]
            tot = sum(c[2] for c in by.values())
            if who or not by:
                out[who or "python"] = out.get(who or "python", 0) + x
            else:
                for c, w in by.items():
                    up[c] = up.get(c, 0) + x * (w[2] / tot if tot else 1 / len(by))
        left = up
    return {k: x / st.total_tt for k, x in sorted(out.items(), key=lambda q: -q[1])}

if __name__ == "__main__":
    for name in sys.argv[1:] or PIPES:
        build, bound = PIPES[name]
        run, n, unit = build()
        t = time.perf_counter(); err = run(); wall = time.perf_counter() - t
        err = run.answer() if hasattr(run, "answer") else err              # an answer that would cost time of its own
        print(f"\n== {name}: {1000 * wall / n:.1f} ms per {unit} ({n}), known answer {err:.3g} "
              f"(bound {bound}) {'PASS' if err < bound else 'FAIL'}, load {os.getloadavg()[0]:.1f}", flush=True)
        pr = cProfile.Profile(); pr.runcall(run)
        st = pstats.Stats(pr, stream=_io.StringIO())
        tot = st.total_tt
        rows = sorted(st.stats.items(), key=lambda kv: -kv[1][2])[:14]
        for (f, line, fn), (_, nc, tt, ct, _) in rows:
            print(f"  {100 * tt / tot:5.1f} % self {100 * ct / tot:5.1f} % cum {nc:8d} calls  {os.path.basename(f)}:{line} {fn}"[:130])
        by = shares(st)
        other = sum(by.get(k, 0) for k in ("opencv", "scipy", "lapack", "gtsam", "zlib", "kernel"))
        print("  = " + ", ".join(f"{k} {100 * x:.0f} %" for k, x in by.items() if x > 0.03) + "; highest possible gain " + (f"{1 / other:.1f}" if other > 0.01 else "over 100"))
