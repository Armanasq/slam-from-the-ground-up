"""slamfoundry.vo against independent answers: the pose and points that generated synthetic data, slamfoundry.twoview's
loop Jacobian, a closed-form truncated normal, and hand-written keyframe decisions."""
import numpy as np
from scipy.stats import truncnorm

from slamfoundry import lie, pose, twoview as tv, vo

K = np.array([[718.856, 0, 607.193], [0, 718.856, 185.216], [0, 0, 1.0]])     # KITTI 00 P0


def world(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = np.c_[rng.uniform(-10, 10, n), rng.uniform(-3, 3, n), rng.uniform(5, 40, n)]
    T = pose.make_T(lie.exp_so3(np.array([0.03, -0.08, 0.02])), np.array([0.4, -0.1, 0.9]))   # T_CW
    Xc = X @ T[:3, :3].T + T[:3, 3]
    return rng, X, T, Xc[:, :2] / Xc[:, 2:] * np.diag(K)[:2] + K[:2, 2]


def test_vectorised_jacobian_equals_the_loop():
    _, X, T, u = world(50)
    s = np.full(len(X), 1.7)
    assert np.abs(vo.PnP(X, u, K, s).jacobian(T) - tv.PnPProblem(X, u, K, 1.7).jacobian(T)).max() < 1e-9


def test_refine_pose_recovers_the_pose_with_outliers():
    rng, X, T, u = world()
    u = u + rng.normal(0, 0.5, u.shape)
    bad = rng.random(len(u)) < 0.2
    u[bad] += rng.uniform(-80, 80, (bad.sum(), 2))                     # 20 % outliers
    T0 = T @ lie.exp_se3(np.array([0.05, -0.03, 0.08, 0.01, -0.01, 0.005]))
    Th, e = vo.refine_pose(T0, X, u, K, sigma=np.ones(len(X)), iters=20)
    assert np.linalg.norm(Th[:3, 3] - T[:3, 3]) < 0.01
    assert np.degrees(pose.rotation_angle(Th[:3, :3].T @ T[:3, :3])) < 0.02
    assert (e[~bad] < 3).mean() > 0.97 and (e[bad] > 3).mean() > 0.9


def test_pnp_ransac_finds_the_pose():
    rng, X, T, u = world()
    u[:60] = rng.uniform(0, 1200, (60, 2))
    Th, inl = vo.pnp_ransac(X, u, K)
    assert np.linalg.norm(Th[:3, 3] - T[:3, 3]) < 1e-3 and inl[60:].all() and inl[:60].mean() < 0.1


def rematch_case():
    """A made-up frame of exact pixels, tracked from a prediction 0.6 m to the side: the search window of 15 px then holds only the
    points beyond 29 m. (translation error in m, rotation error in deg, share of the points in view that are inliers), without and
    with rematch; with rematch also the count of the one matching, as a share of the points in view."""
    rng, X, T, u = world()
    D = rng.integers(0, 256, (len(X), 32), dtype=np.uint8)
    shape = (370, 1226)
    seen = (u[:, 0] >= 0) & (u[:, 0] < shape[1]) & (u[:, 1] >= 0) & (u[:, 1] < shape[0])
    T_pred = pose.make_T(np.eye(3), np.array([0.6, 0, 0])) @ T
    out = []
    for rematch in (False, True):
        Th, im, _, _, *one = vo.track(X, D, u[seen], D[seen], np.zeros(seen.sum(), int), K, shape, T_pred, rematch=rematch)
        out.append((np.linalg.norm(Th[:3, 3] - T[:3, 3]), np.degrees(pose.rotation_angle(Th[:3, :3].T @ T[:3, :3])), len(im) / seen.sum(),
                    *(n / seen.sum() for n in one)))
    return out


def test_rematch_finds_the_points_the_prediction_missed():
    without, with_ = rematch_case()
    assert without[2] < 0.75                                             # the case: most near points are outside the window
    assert with_[2] > 0.99 and with_[0] < 0.002 and with_[1] < 0.02
    assert with_[3] == without[2]                                        # the fifth value: what one matching found, for the keyframe rule


def test_rematch_keeps_the_better_of_the_two_poses():
    """Two points of three have a twin keypoint 10 px to the left, with the same descriptor. From a prediction that shows the points
    8 px to the right the twins are outside the window and tracking works; a matching from the true pose sees both and, by the ratio
    test, neither, and keeps only the third without a twin. Matching again must then not cost the inliers that were there."""
    rng, X, T, u = world()
    D = rng.integers(0, 256, (len(X), 32), dtype=np.uint8)
    shape = (370, 1226)
    seen = (u[:, 0] >= 20) & (u[:, 0] < shape[1] - 20) & (u[:, 1] >= 0) & (u[:, 1] < shape[0])
    two = np.arange(seen.sum()) % 3 > 0
    pts, desc = np.r_[u[seen], u[seen][two] - [10, 0]], np.r_[D[seen], D[seen][two]]
    T_pred = pose.make_T(lie.exp_so3(np.array([0, 8 / K[0, 0], 0])), np.zeros(3)) @ T
    got = [vo.track(X, D, pts, desc, np.zeros(len(pts), int), K, shape, T_pred, rematch=m) for m in (False, True)]
    plain, again = (len(g[1]) for g in got)
    assert plain > 0.9 * seen.sum() and again >= plain, (plain, again, int(seen.sum()))
    assert np.abs(got[1][0] - T).max() < 1e-6


def test_need_keyframe_rules():
    assert vo.need_keyframe("every", 500, 500, 1)
    assert not vo.need_keyframe(("ratio", 0.7), 351, 500, 5) and vo.need_keyframe(("ratio", 0.7), 349, 500, 5)
    assert not vo.need_keyframe(("every_n", 5), 500, 500, 4) and vo.need_keyframe(("every_n", 5), 500, 500, 5)
    assert vo.need_keyframe(("ratio", 0.1), 49, 500, 1)                   # under 50 inliers: always
    assert not vo.need_keyframe("every", 10, 500, 1, b_over_z=0.01)       # parallax first (monocular)


def test_two_view_init_picks_e_for_a_scene_and_h_for_a_plane():
    rng = np.random.default_rng(1)
    T12 = pose.make_T(lie.exp_so3(np.array([0.01, -0.03, 0.005])), np.array([0.2, -0.05, -1.0]))
    for planar, model in ((False, "E"), (True, "H")):
        X1 = np.c_[rng.uniform(-8, 8, 400), rng.uniform(-2, 2, 400), rng.uniform(6, 30, 400)]
        if planar:
            X1[:, 1] = 1.6                                                 # the road, 1.6 m below the camera
        X2 = (X1 - T12[:3, 3]) @ T12[:3, :3]
        u1 = X1[:, :2] / X1[:, 2:] * np.diag(K)[:2] + K[:2, 2] + rng.normal(0, 0.3, (400, 2))
        u2 = X2[:, :2] / X2[:, 2:] * np.diag(K)[:2] + K[:2, 2] + rng.normal(0, 0.3, (400, 2))
        T, inl, rh, m = vo.two_view_init(u1, u2, K)
        assert m == model, (planar, rh)
        if planar:          # both decompositions explain every point (twofold ambiguity): no initialisation
            assert T is None
            continue
        assert np.degrees(pose.rotation_angle(T[:3, :3].T @ T12[:3, :3])) < 0.1
        c = T[:3, 3] @ T12[:3, 3] / np.linalg.norm(T12[:3, 3])
        assert c > np.cos(np.radians(2.0)) and abs(np.linalg.norm(T[:3, 3]) - 1) < 1e-9


def test_match_is_one_to_one():
    rng = np.random.default_rng(2)
    d1 = rng.integers(0, 256, (200, 32), dtype=np.uint8)
    d2 = np.r_[d1[:100], d1[:100]]                                          # every descriptor twice
    a, b = vo.match(d1, d2, max_dist=64, ratio=1.0)
    assert len(set(a)) == len(a) and len(set(b)) == len(b)


def test_parallax_gate_bias_matches_the_truncated_normal():
    rng = np.random.default_rng(3)
    th, sig_px, n = 1.0, 1.0, 20000
    sig = np.degrees(np.sqrt(2) * sig_px / K[0, 0])
    pred = th / truncnorm.median((1.0 - th) / sig, np.inf, loc=th, scale=sig)
    z = 20.0
    X = np.c_[rng.uniform(-0.2, 0.2, n), rng.uniform(-0.2, 0.2, n), np.full(n, z)]
    T2 = pose.make_T(np.eye(3), np.array([z * np.tan(np.radians(th)), 0, 0]))
    u1 = X[:, :2] / X[:, 2:] * K[0, 0] + K[:2, 2] + rng.normal(0, sig_px, (n, 2))
    X2 = X - T2[:3, 3]
    u2 = X2[:, :2] / X2[:, 2:] * K[0, 0] + K[:2, 2] + rng.normal(0, sig_px, (n, 2))
    Xw, kept = vo.triangulate_pair(np.eye(4), T2, u1, u2, K, 1.0, max_err=10.0)
    assert 0.3 < kept.mean() < 0.7 and abs(np.median(Xw[:, 2] / X[kept, 2]) - pred) < 0.01


def test_two_views_from_a_camera_whose_pixels_are_not_square():
    """TUM fr3's focal lengths, 535.4 and 539.2 px. Exact pixels must give the exact pose and the exact points."""
    from slamfoundry.pose import inv_T, make_T, rotvec_to_R
    K = np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1]])
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(-3, 3, 400), rng.uniform(-2, 2, 400), rng.uniform(4, 12, 400)]
    t = np.array([0.8, 0.1, 0.59]) / np.linalg.norm([0.8, 0.1, 0.59])
    T = make_T(rotvec_to_R(np.array([0.02, -0.05, 0.03])), t)

    def pix(T_wc):
        P = (np.c_[X, np.ones(400)] @ inv_T(T_wc).T)[:, :3] @ K.T
        return P[:, :2] / P[:, 2:]
    u1, u2 = pix(np.eye(4)), pix(T)
    T12, _, _, model = vo.two_view_init(u1, u2, K)
    assert model == "E" and np.degrees(np.arccos(min(1.0, T12[:3, 3] @ t))) < 0.05
    Xw, ok = vo.triangulate_pair(np.eye(4), T, u1, u2, K)
    assert ok.mean() > 0.9 and np.abs(Xw - X[ok]).max() < 1e-6
