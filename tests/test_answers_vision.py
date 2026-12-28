"""Known answers for branches of the vision modules that easy inputs do not reach: a camera that has turned, a local map
that has lost its first keyframe, a scan too large for the box, errors that are not white. The expected values come from
hand calculations, SciPy and simulations with a known truth, never from slamfoundry itself."""
from decimal import Decimal

import numpy as np
import pytest
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from slamfoundry import direct, dynamic, features, maps, place, repro, system, twoview, vo
from slamfoundry.io import tum
from slamfoundry.types import Trajectory


def rigid(rv, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_rotvec(rv).as_matrix(), t
    return T


def pixels(X, K):
    p = X @ K.T
    return p[:, :2] / p[:, 2:]


# ---------------------------------------------------------------- features and two views

def test_klt_starts_from_the_guess():
    """A shift of (30, -20) px is outside the reach of the tracker without a guess. The image is shifted in the Fourier
    domain, so the answer is exact up to the bilinear samples (the test without a guess in test_features.py allows 0.02 px)."""
    rng = np.random.default_rng(0)
    tex = ndimage.gaussian_filter(rng.normal(size=(240, 320)), 2.0)
    I1 = 128 + 40 * tex / tex.std()
    shift = np.array([30.0, -20.0])
    I2 = np.real(np.fft.ifft2(ndimage.fourier_shift(np.fft.fft2(I1), shift[::-1])))
    p = np.c_[rng.uniform(80, 200, 40), rng.uniform(90, 170, 40)]
    q, _, _ = features.klt(I1, I2, p, guess=p + shift + rng.uniform(-2, 2, (40, 2)))
    assert np.abs(q - p - shift).max() < 0.02


def test_translation_direction_spread_matches_the_scatter():
    """tdir_sigma against the scatter of 200 estimates (SciPy on the Sampson residual written out here) at a pixel noise of
    0.25 px. A standard deviation from 200 draws has a relative error of 1 / sqrt(400) = 5 %; taking the larger axis of a
    2 x 2 covariance adds a few percent. The bound is 20 %. With a standard deviation where the variance belongs the
    ratio would be 1 / sqrt(0.25) = 2."""
    K = np.array([[700.0, 0, 600], [0, 700.0, 180], [0, 0, 1]])
    Ki, R = np.linalg.inv(K), Rotation.from_rotvec([0.01, -0.05, 0.02])
    t = np.array([0.8, -0.1, 0.5]) / np.linalg.norm([0.8, -0.1, 0.5])
    rng = np.random.default_rng(1)
    X2 = rng.uniform([-8, -3, 6], [8, 3, 40], (80, 3))
    v1, v2 = pixels(R.apply(X2) + t, K), pixels(X2, K)
    B = np.linalg.svd(t[None])[2][1:].T

    def E(p):
        d = t + B @ p[3:]
        d = d / np.linalg.norm(d)
        return np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]]) @ (R * Rotation.from_rotvec(p[:3])).as_matrix()

    def sampson(p, h1, h2):
        F = Ki.T @ E(p) @ Ki
        l1, l2 = h2 @ F.T, h1 @ F
        return (h1 * l1).sum(1) / np.sqrt(l1[:, 0] ** 2 + l1[:, 1] ** 2 + l2[:, 0] ** 2 + l2[:, 1] ** 2)

    off, said = [], []
    for i in range(200):
        u1, u2 = v1 + 0.25 * rng.normal(size=v1.shape), v2 + 0.25 * rng.normal(size=v2.shape)
        p = least_squares(sampson, np.zeros(5), args=(np.c_[u1, np.ones(80)], np.c_[u2, np.ones(80)]), method="lm").x
        off.append(p[3:])
        if i < 20:
            said.append(twoview.tdir_sigma(E(p), (u1 - K[:2, 2]) / 700, (u2 - K[:2, 2]) / 700, K))
    scatter = np.degrees(np.sqrt(np.linalg.eigvalsh(np.cov(np.array(off).T))[-1]))
    assert np.mean(said) == pytest.approx(scatter, rel=0.2)


@pytest.mark.parametrize("what", ["triangulate_pair", "two_view_init"])
def test_two_views_of_a_camera_with_unequal_focal_lengths(what):
    """Exact pixels of 400 points in a camera with fx = 517.3, fy = 516.5 (TUM's Freiburg 1) and in one 5 % apart. The
    answer is then exact up to rounding for the triangulation and up to the tolerance of OpenCV's five-point solver
    for the pose, 1e-3 degrees."""
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(-3, 3, (400, 2)), rng.uniform(4, 12, 400)]
    T = rigid([0.02, 0.08, -0.01], [0.6, 0.1, 0.05])
    for fx, fy in ((517.3, 516.5), (500.0, 525.0)):
        K = np.array([[fx, 0, 320.0], [0, fy, 240.0], [0, 0, 1]])
        u1, u2 = pixels(X, K), pixels((X - T[:3, 3]) @ T[:3, :3], K)
        if what == "triangulate_pair":
            P, ok = vo.triangulate_pair(np.eye(4), T, u1, u2, K)
            assert ok.all() and np.abs(P - X).max() < 1e-8
        else:
            T12, _, _, model = vo.two_view_init(u1, u2, K)
            assert model == "E"
            assert np.degrees(Rotation.from_matrix(T12[:3, :3].T @ T[:3, :3]).magnitude()) < 1e-3
            assert np.degrees(np.arccos(min(1.0, T12[:3, 3] @ T[:3, 3] / np.linalg.norm(T[:3, 3])))) < 1e-3


# ---------------------------------------------------------------- direct alignment

@pytest.mark.parametrize("method", ["ic", "fc"])
def test_direct_alignment_of_a_camera_that_has_rolled(method):
    """Two views of a textured plane at 8 m, the second camera rolled by 90 degrees, rendered exactly by ray casting. The
    increment acts on the right of T21, so the Jacobian contains R; near the identity its absence does not show. Start
    7 cm and 0.4 degrees off. The end is within 5 mm and 0.05 degrees: 2400 pixels, an interpolation error below one grey
    level on a texture of 6 grey levels per pixel, that is below 0.17 / sqrt(2400) = 0.003 px on average if it were random; 5 mm at
    8 m is 0.19 px."""
    K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    T21 = rigid([0.0, 0.0, np.pi / 2], [0.05, -0.03, 0.1])

    def view(T12):
        y, x = np.mgrid[0:240, 0:320].astype(float)
        d = np.stack([(x - 160) / 300, (y - 120) / 300, np.ones_like(x)], -1) @ T12[:3, :3].T
        X = T12[:3, 3] + ((8.0 - T12[2, 3]) / d[..., 2])[..., None] * d
        a, b = 40 * X[..., 0], 40 * X[..., 1]
        return 128 + 40 * np.sin(0.21 * a + 0.13 * b) + 30 * np.cos(0.17 * a - 0.29 * b) + 20 * np.sin(0.045 * a + 0.4)

    rng = np.random.default_rng(2)
    u = np.c_[rng.uniform(80, 240, 300), rng.uniform(40, 200, 300)]
    T0 = T21 @ rigid([0.005, -0.004, 0.003], [0.05, -0.04, 0.03])
    T, _, _ = direct.align_se3(view(np.eye(4)), view(np.linalg.inv(T21)), u, np.full(300, 8.0), K, T0, levels=2, method=method)
    assert np.linalg.norm(T[:3, 3] - T21[:3, 3]) < 5e-3
    assert np.degrees(Rotation.from_matrix(T[:3, :3].T @ T21[:3, :3]).magnitude()) < 0.05


# ---------------------------------------------------------------- odometry with a scripted front end

def test_stereo_vo_predicts_after_a_turn_and_updates_the_right_map_points(monkeypatch):
    """The tracker is replaced by the truth, and what stereo_vo hands to it is checked. The first motion is a quarter turn A,
    every later one is D, so T_CW(k) = D^(k-1) A. The motion acts on the left, in the camera frame, and the prediction for
    frame k is exactly D^(k-1) A from frame 3 on. A and D do not commute, so a motion put on the wrong side shows. Every frame is a
    keyframe with 40 new points and the local map holds the last two keyframes. Frame k sees the 40 points of keyframe
    k - 1 and leaves its own descriptors on them. So at frame k the local map holds the points of k - 2, with the
    descriptors of frame k - 1, and those of k - 1, with their first descriptors, also of frame k - 1."""
    A, D = rigid([0.0, np.pi / 2, 0.0], [0.2, 0.0, -0.5]), rigid([0.0, 0.05, 0.02], [0.1, 0.0, -1.0])
    truth = [np.eye(4)] + [np.linalg.matrix_power(D, k) @ A for k in range(7)]
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    n, now, seen = 8, [-1], []

    def orb(img, *a):
        now[0] = int(img[0, 0])
        return np.random.default_rng(now[0]).uniform(50, 400, (80, 2)), np.full((80, 32), now[0], np.uint8), np.zeros(80, int)

    def track(Xw, Dw, pts, desc, oc, K, shape, T_pred, **kw):
        k, m = now[0], len(Xw)
        seen.append((k, T_pred.copy(), Dw[:, 0].copy()))
        return truth[k], np.arange(m - 40, m), np.arange(40), m

    monkeypatch.setattr(vo, "orb_features", orb)
    monkeypatch.setattr(vo, "track", track)
    monkeypatch.setattr(vo, "stereo", lambda *a, **k: (np.arange(40, 80), np.full(40, 5.0), np.full(40, 50.0)))
    img = [np.full((480, 640), k, np.uint8) for k in range(n)]
    T, _ = vo.stereo_vo([(i, i) for i in img], K, 0.5, rule="every", n_local=2, row_offset=0.0)
    assert np.allclose(T, np.linalg.inv(truth), atol=1e-12)
    for k, T_pred, d in seen:
        if k >= 3:
            assert np.allclose(T_pred, truth[k], atol=1e-12), k
        if k >= 2:
            assert len(d) == 80 and (d == k - 1).all(), (k, d)


def test_a_flagged_keypoint_never_enters_the_map(monkeypatch):
    """RGB-D odometry over 12 frames: 150 fixed points and 40 on an object that slides 8 cm per frame at 2 m. The camera moves 2 cm
    per frame. Keypoints and depths are exact, each point has its own descriptor, every frame is a keyframe. The object
    moves 535 x 0.08 / 2 = 21 px per frame against a gate of sqrt(9.21 x 2) = 4.3 px, so all its keypoints are flagged from frame 1
    on. It also leaves the 15 px in which the tracker searches, so no map point claims them. The only map points on the object
    are therefore those made by frame 0, before there was a test."""
    K = dynamic.K_FR3
    rng = np.random.default_rng(3)
    X = np.c_[rng.uniform(-0.8, 0.8, 190), rng.uniform(-0.8, 0.8, 190), rng.uniform(1.8, 3.0, 190)]
    X[150:] = np.c_[rng.uniform(-0.9, -0.5, 40), rng.uniform(-0.4, 0.4, 40), np.full(40, 2.0)]
    desc = rng.integers(0, 256, (190, 32), dtype=np.uint8)
    frames, px = [], []
    for k in range(12):
        Y = X - [0.02 * k, 0, 0]
        Y[150:] += [0.08 * k, 0, 0]
        u = pixels(Y, K)
        depth = np.zeros((480, 640), np.float32)
        order = np.argsort(-Y[:, 2])                                  # the nearest point last: it hides the others
        v = np.rint(u[order]).astype(int)
        depth[v[:, 1], v[:, 0]] = Y[order, 2]
        hidden = np.abs(depth[np.rint(u[:, 1]).astype(int), np.rint(u[:, 0]).astype(int)] - Y[:, 2]) > 1e-6
        frames.append((np.full((480, 640), k, np.uint8), depth, None))
        px.append((u[~hidden], np.flatnonzero(~hidden)))
    monkeypatch.setattr(vo, "orb_features", lambda img, *a: (px[img[0, 0]][0], desc[px[img[0, 0]][1]],
                                                            np.zeros(len(px[img[0, 0]][0]), int)))
    T, st = dynamic.rgbd_vo(frames, K, rule="every", reject="mc")
    assert np.abs(T[:, :3, 3] - np.c_[0.02 * np.arange(12), np.zeros((12, 2))]).max() < 1e-3
    who = np.concatenate([px[f][1][np.linalg.norm(px[f][0] - p, axis=1) < 1e-9] for f, p in zip(st["map_frame"], st["map_px"])])
    assert len(who) == len(st["map_X"]) and (who >= 150).sum() >= 35
    assert (who[st["map_frame"] > 0] >= 150).sum() == 0


# ---------------------------------------------------------------- moving points

def test_the_gate_holds_when_the_depth_error_dominates():
    """The share of static points flagged is alpha also when the depth error is the largest part of the residual. Half a metre
    of sideways motion moves the prediction by f t / z^2 pixels per metre of depth, and with sigma_z = 0.0028 z^2 that is
    535 x 0.5 x 0.0028 = 0.75 px at every depth, against 0.2 px of keypoint noise. 5000 points; the bound is four binomial
    standard deviations plus 0.003 for the linearised depth (sigma_z / z is at most 1 %)."""
    K, rng, n = dynamic.K_FR3, np.random.default_rng(4), 5000
    X = np.c_[rng.uniform(-1, 1, n), rng.uniform(-0.8, 0.8, n), rng.uniform(1.5, 3.5, n)]
    T10 = rigid([0.01, -0.02, 0.015], [0.5, 0.05, 0.02])
    s = np.full(n, 0.2)
    z = X[:, 2] + rng.normal(size=n) * 0.0028 * X[:, 2] ** 2
    u0 = pixels(X, K) + 0.2 * rng.normal(size=(n, 2))
    u1 = pixels(X @ T10[:3, :3].T + T10[:3, 3], K) + 0.2 * rng.normal(size=(n, 2))
    for alpha in (0.05, 0.2):
        _, ok = dynamic.mc_test(u0, z, s, u1, s, T10, K, alpha)
        assert abs(1 - ok.mean() - alpha) < 4 * np.sqrt(alpha * (1 - alpha) / n) + 0.003, alpha


# ---------------------------------------------------------------- places

def test_a_query_without_a_match_starts_the_count_again():
    """Queries 6 to 10 match database frames 1 to 5 with score 0.8 (eta = 0.8, the scores of neighbours are 1), k = 3: the first
    query with three consistent ones before it is 9. When query 8 matches nothing, 9 and 10 have none and one before
    them, so nothing is accepted."""
    S = np.zeros((11, 11))
    S[np.arange(1, 11), np.arange(10)] = 1.0
    S[np.arange(6, 11), np.arange(1, 6)] = 0.8
    acc, _ = place.temporal_detector(S, gap=5, alpha=0.5, k=3)
    assert acc[9] == 4 and acc[10] == 5 and (acc[:9] == -1).all()
    S[8, 3] = 0.0
    acc, cand = place.temporal_detector(S, gap=5, alpha=0.5, k=3)
    assert cand[[6, 7, 8, 9, 10]].tolist() == [1, 2, -1, 4, 5] and (acc == -1).all()


def test_scan_context_keeps_ground_below_the_sensor():
    """Two rings of 10 m, four sectors, heights read off by hand: the road is 1.7 m below the sensor."""
    P = np.array([[5, 1, -1.7], [6, 1, -1.5], [-5, 1, -1.7], [-5, 2, 0.4], [1, -15, -1.8]])
    assert np.array_equal(place.scan_context(P, nr=2, ns=4, lmax=20.0), [[-1.5, 0.4, 0, 0], [0, 0, 0, -1.8]])


# ---------------------------------------------------------------- maps

def test_a_hit_is_not_free_in_a_scan_of_any_size():
    """Two beams, one ending in voxel 2 and one passing through it to voxel 5. A third beam to voxel (800, 800, 500) makes the
    box of the scan larger than what is marked in one array. It crosses 800 + 800 + 500 = 2100 voxels, the first of
    which it shares with the others."""
    near = np.array([[2.5, 0.5, 0.5], [5.5, 0.5, 0.5]])
    for far in ([], [[800.6, 800.3, 500.7]]):
        P = np.r_[near, far] if far else near
        hit, free = maps.scan_update([0.5, 0.5, 0.5], P, 1.0)
        want = {(2, 0, 0), (5, 0, 0)} | {tuple(int(np.floor(c)) for c in f) for f in far}
        assert set(map(tuple, maps.unpack(hit).tolist())) == want
        got = set(map(tuple, maps.unpack(free).tolist()))
        assert not got & want and {(0, 0, 0), (1, 0, 0), (3, 0, 0), (4, 0, 0)} <= got
        if far:
            assert 2100 <= len(got) <= 2104


# ---------------------------------------------------------------- the keyframe system

def test_loop_closure_moves_the_points_of_a_culled_keyframe():
    """Keyframes at 0, 10, 15, 20 and 30 m; the one at 15 m is culled and rides on the one at 10 m. The odometry says
    10 m per step, the loop says that the last keyframe is 28 m from the first. The 2 m spread evenly over the four edges of the
    graph (three steps and the loop), so the keyframes end at 0, 9.5, 19 and 28.5 m, and the culled one with its points moves with
    its parent, by -0.5 m."""
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    s = system.KeyframeSLAM(K, 0.5, None)
    for k, x in enumerate([0.0, 10.0, 15.0, 20.0, 30.0]):
        s.kfT.append(rigid([0, 0, 0], [-x, 0, 0]))
        s.M.add(np.array([[x + 1.0, 0, 4.0]]), np.zeros((1, 32), np.uint8), k + 1)
        s.ob.add(k, np.array([k]), np.array([[445.0, 240.0, 382.5]]), np.ones(1))
        s.n_kf = k + 1
    s.parent, s.culled, s.kf_frame = [-1, 0, 1, 1, 3], [False, False, True, False, False], list(range(5))
    s.T_pc[2] = (1, rigid([0, 0, 0], [5.0, 0, 0]))
    s.ob.good[2] = False
    s.alive = np.ones(5, bool)
    s.close(4, 0, rigid([0, 0, 0], [-28.0, 0, 0]), 100)
    assert np.allclose([s.kf_pose_wc(k)[0, 3] for k in range(5)], [0, 9.5, 14.5, 19, 28.5], atol=1e-6)
    assert np.allclose(s.M.X[:, 0], [1, 10.5, 15.5, 20, 29.5], atol=1e-6) and np.allclose(s.M.X[:, 2], 4.0, atol=1e-6)


def test_a_keyframe_and_its_frame_have_one_pose(monkeypatch):
    """Eight stereo frames of 300 points, 0.5 px of noise, every frame a keyframe, so every pose is adjusted right after it is
    tracked. The trajectory is put together from the keyframes: at the frame that made a keyframe it must give the pose of
    that keyframe, up to rounding. Tracking alone and the adjustment differ here by about 0.5 x 10 m / 500 / sqrt(300) = 0.6 mm."""
    K, b, rng = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]), 0.5, np.random.default_rng(7)
    X = np.c_[rng.uniform(-4, 4, 300), rng.uniform(-3, 3, 300), rng.uniform(8, 20, 300)]
    D = rng.integers(0, 256, (300, 32), dtype=np.uint8)
    now = []

    def orb(img, *a):
        Y = X - [0.0, 0.0, 0.2 * img[0, 0]]
        u = pixels(Y, K) + 0.5 * rng.normal(size=(300, 2))
        ok = np.flatnonzero((u > 0).all(1) & (u < [640, 480]).all(1))
        now[:] = [Y[ok, 2]]
        return u[ok], D[ok], np.zeros(len(ok), int)

    def stereo(pts, *a, **k):
        d = K[0, 0] * b / now[0] + 0.5 * rng.normal(size=len(pts))
        return np.arange(len(pts)), K[0, 0] * b / d, d

    monkeypatch.setattr(vo, "orb_features", orb)
    monkeypatch.setattr(vo, "stereo", stereo)
    s = system.KeyframeSLAM(K, b, None, system.Settings(rule="every", loops=False, cull=False), row_offset=0.0)
    for k in range(8):
        s.step(*[np.full((480, 640), k, np.uint8)] * 2)                    # the right image is not looked at: stereo is replaced
    T, st = s.trajectory(), s.stats()
    assert st["kf_frame"].tolist() == list(range(8)) and not st["lost"].any()
    assert np.abs(T[:, 2, 3] - 0.2 * np.arange(8)).max() < 0.05
    assert np.abs(T - st["kf_Twc"]).max() < 1e-9


def test_sim3_graph_jacobian_with_an_information_matrix():
    """Central differences of the residual with a full 7 x 7 square-root information per edge. The step 1e-6 leaves an error of
    1e-12 times the third derivative and 1e-16 / 1e-6 of rounding, both times the size of L (about 10): below 1e-6."""
    rng = np.random.default_rng(5)

    def sim3(xi):
        S = rigid(xi[3:6], xi[:3])
        S[:3, :3] *= np.exp(xi[6])
        return S
    X = np.array([sim3(rng.normal(0, 0.5, 7)) for _ in range(3)])
    g = system.Sim3Graph(3, [(i, j, sim3(rng.normal(0, 0.3, 7)), np.triu(rng.normal(0, 3, (7, 7))) + 5 * np.eye(7))
                             for i, j in ((0, 1), (1, 2), (0, 2))], fixed=[0])
    h = 1e-6
    num = np.stack([(g.residual(g.retract(X, h * e)) - g.residual(g.retract(X, -h * e))).ravel() / (2 * h) for e in np.eye(14)], 1)
    assert np.abs(g.jacobian(X).toarray() - num).max() < 1e-6


# ---------------------------------------------------------------- scoring

def test_tum_file_keeps_the_zeros_after_the_point(tmp_path):
    """1.05 s, 2.000000007 s and 3 s, written and compared with the text and with the decimal numbers."""
    f = tmp_path / "t.txt"
    tum.write_trajectory(f, Trajectory(np.array([1_050_000_000, 2_000_000_007, 3_000_000_000]), np.tile(np.eye(4), (3, 1, 1))))
    stamps = [line.split()[0] for line in f.read_text().splitlines() if line[0] != "#"]
    assert [Decimal(x) for x in stamps] == [Decimal("1.05"), Decimal("2.000000007"), Decimal("3")]


def test_score_uses_the_clock_offset():
    """A camera on a circle of 3 m at 0.5 rad/s, its clock 50 ms behind the reference: with the offset given the error is
    zero. Without it the pairs are 3 x 0.5 x 0.05 = 75 mm apart, though most of that is hidden by the alignment, and at 1 s it is
    the pairing itself that differs. The scored pairs are therefore checked too: estimate i is reference 20 + 10 i."""
    t = 0.005 * np.arange(4000)
    T = np.tile(np.eye(4), (4000, 1, 1))
    T[:, :3, 3] = np.c_[3 * np.cos(0.5 * t), 3 * np.sin(0.5 * t), 0.3 * np.sin(2 * t)]
    i = np.arange(20, 3980, 10)
    r = repro.score(t, T, t[i] - 0.05, T[i], offset=0.05)
    assert np.array_equal(r["i_gt"], i) and r["ate"] < 1e-9
