"""slamfoundry.minimal against answers that are not its own: the poses that made the data, the two constraints of an essential matrix, OpenCV's
solvers on the same samples, the closed form for a plane (twoview.decompose_homography) and counts worked out by hand."""
import cv2
import numpy as np
import pytest

from slamfoundry import _native, minimal, opt, twoview as tv
from slamfoundry.core import lie
from slamfoundry.core.pose import hat, make_T


@pytest.fixture(params=["NumPy", "compiled"], autouse=True)
def code(request):
    """Every test runs on both versions of the five-point solver."""
    if request.param == "compiled":
        if _native.load("minimal") is None:
            pytest.skip("slamfoundry._native.minimal is not built or is switched off")
        yield
    else:
        with _native.off():
            yield


K = np.array([[718.856, 0, 607.193], [0, 718.856, 185.216], [0, 0, 1.0]])
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
px = lambda x: x @ K[:2, :2].T + K[:2, 2]


def angle(A, B):
    """Radians between two rotations, exact near zero."""
    return 2 * np.arcsin(np.minimum(np.linalg.norm(A - B, axis=(-2, -1)) / np.sqrt(8), 1))


def views(n, rng, planar=False, turn=0.2, t=(0.4, -0.2, 0.6), T=None):
    """T_12, the points in camera 1 and their coordinates in both images; every point is in front of both."""
    T = make_T(lie.exp_so3(unit(rng.normal(size=3)) * turn), np.array(t, float)) if T is None else T
    X = np.zeros((0, 3))
    while len(X) < n:
        r = np.c_[rng.uniform(-0.7, 0.7, (4 * n, 2)), np.ones(4 * n)]
        z = 5 / (r @ [0.3, 0.5, 1.0]) if planar else rng.uniform(3, 20, 4 * n)
        Y = r * z[:, None]
        X = np.r_[X, Y[(z > 1) & (((Y - T[:3, 3]) @ T[:3, 2]) > 1)]]
    X = X[:n]
    X2 = (X - T[:3, 3]) @ T[:3, :3]
    return T, X, X[:, :2] / X[:, 2:], X2[:, :2] / X2[:, 2:]


def nearest(E, T):
    """Angle between T's rotation and the nearest rotation of any E."""
    return min(angle(R, T[:3, :3]) for e in E for R, _ in tv.decompose_essential(e))


# ---------------------------------------------------------------- the solvers

@pytest.mark.parametrize("planar", [False, True])
def test_five_point_holds_the_truth_and_only_essential_matrices(planar):
    rng = np.random.default_rng(1)
    P = [views(5, rng, planar, turn=rng.uniform(0, 0.8), t=rng.normal(size=3)) for _ in range(300)]
    x1, x2 = np.array([p[2] for p in P]), np.array([p[3] for p in P])
    E, s = minimal.five_point(x1, x2)
    assert max(nearest(E[s == k], P[k][0]) for k in range(300)) < 1e-6
    assert np.allclose(np.linalg.norm(E, axis=(1, 2)), 1)
    EEt = E @ E.swapaxes(1, 2)
    assert np.abs(np.linalg.det(E)).max() < 1e-14
    assert np.abs(2 * EEt @ E - np.trace(EEt, axis1=1, axis2=2)[:, None, None] * E).max() < 1e-14
    h1, h2 = np.dstack([x1, np.ones((300, 5))]), np.dstack([x2, np.ones((300, 5))])
    assert np.abs(np.einsum("mni,mij,mnj->mn", h1[s], E, h2[s])).max() < 1e-13
    assert np.bincount(s).max() <= 10


def test_five_point_finds_what_opencv_finds():
    """Every solution OpenCV's five-point solver gives for the same five matches is among ours. Its own can miss the constraints by
    1e-6, and near a double root that moves them by 1e-5 (one of these 498)."""
    rng, n = np.random.default_rng(2), 0
    for _ in range(100):
        x1, x2 = views(5, rng, t=rng.normal(size=3))[2:]
        E = minimal.five_point(x1, x2)[0]
        F = cv2.findEssentialMat(x2, x1, np.eye(3), cv2.RANSAC, 0.999, 1e-9)[0]
        for f in F.reshape(-1, 3, 3) / np.linalg.norm(F.reshape(-1, 9), axis=1)[:, None, None]:
            n += 1
            assert min(min(np.abs(e - f).max(), np.abs(e + f).max()) for e in E) < 1e-4
    assert n > 300


def test_a_batch_is_the_samples_one_by_one():
    rng = np.random.default_rng(3)
    _, X, x1, x2 = views(200, rng)
    i = rng.permuted(np.tile(np.arange(200), (40, 1)), axis=1)[:, :5]
    E, s = minimal.five_point(x1[i], x2[i])
    T, r = minimal.p3p(x1[i[:, :3]], X[i[:, :3]])
    for k in range(40):
        one = minimal.five_point(x1[i[k]], x2[i[k]])[0]
        assert np.allclose(np.sort(np.abs(one), 0), np.sort(np.abs(E[s == k]), 0), atol=1e-9)
        assert np.allclose(np.sort(minimal.p3p(x1[i[k, :3]], X[i[k, :3]])[0], 0), np.sort(T[r == k], 0), atol=1e-9)


def test_p3p_holds_the_truth_and_equals_opencv():
    rng = np.random.default_rng(4)
    P = [views(3, rng) for _ in range(300)]
    W = [make_T(lie.exp_so3(rng.normal(size=3) * 2), rng.normal(size=3) * 5) for _ in P]                     # T_CW, any world
    x, X = np.array([p[2] for p in P]), np.array([(p[1] - w[:3, 3]) @ w[:3, :3] for p, w in zip(P, W)])
    T, s = minimal.p3p(x, X)
    assert np.bincount(s).max() <= 4 and np.abs(T[:, :3, :3] @ T[:, :3, :3].swapaxes(1, 2) - np.eye(3)).max() < 1e-14
    Y = X[s] @ T[:, :3, :3].swapaxes(1, 2) + T[:, None, :3, 3]
    assert (Y[..., 2] > 0).all() and np.abs(Y[..., :2] / Y[..., 2:] - x[s]).max() < 1e-9
    for k in range(300):
        assert np.abs(T[s == k] - W[k]).max((1, 2)).min() < 1e-6
    n = 0
    for k in range(300):                                                       # AP3P also returns poses with points behind the camera; without those the two sets are one
        _, rv, tv_ = cv2.solveP3P(X[k], x[k], np.eye(3), None, cv2.SOLVEPNP_AP3P)
        for r, t in zip(rv, tv_):
            Q = make_T(cv2.Rodrigues(r)[0], t.ravel())
            if ((X[k] @ Q[2, :3] + Q[2, 3]) > 0).all():
                n += 1
                assert np.abs(T[s == k] - Q).max((1, 2)).min() < 1e-5
    assert n == len(T) > 400


def test_samples_that_hold_no_pose_give_none():
    rng = np.random.default_rng(5)
    _, X, x1, x2 = views(6, rng)
    line = X[0] + np.array([[0.0], [1], [2.5]]) * np.array([1, 0.2, 0.1])                       # on a line the turn about it is free
    assert len(minimal.p3p(line[:, :2] / line[:, 2:], line)[0]) == 0
    assert len(minimal.p3p(x1[[0, 0, 1]], X[[0, 0, 1]])[0]) == 0                                  # a point twice
    assert len(minimal.p3p(x1[[0, 0, 0]], X[:3])[0]) == 0                                        # three points on one ray
    E, s = minimal.five_point(np.stack([x1[:5], x1[[0] * 5]]), np.stack([x2[:5], x2[[0] * 5]]))    # the bad sample does not spoil the good one
    assert (s == 0).any() and np.isfinite(E).all()
    assert len(minimal.five_point(np.zeros((0, 5, 2)), np.zeros((0, 5, 2)))[0]) == 0 == len(minimal.p3p(np.zeros((0, 3, 2)), np.zeros((0, 3, 3)))[0])


# ---------------------------------------------------------------- the drivers

def spoil(x2, m, rng, w=0.6):
    """The last m matches are given a random partner."""
    x2 = x2.copy()
    x2[-m:] = rng.uniform(-w, w, (m, 2))
    return x2


@pytest.mark.parametrize("planar", [False, True])
def test_five_point_driver_with_half_the_matches_wrong(planar):
    rng = np.random.default_rng(6)
    T, _, x1, x2 = views(200, rng, planar, t=(0.4, 0.1, 0.02) if planar else (0.4, -0.2, 0.6))
    E, inl, k = minimal.ransac_five_point(x1, spoil(x2, 100, rng), K, rng=np.random.default_rng(0))
    assert inl[:100].all() and inl[100:].sum() < 10 and 0 < k <= 2000
    # exact matches among wrong ones: a wrong match that lies by chance within 3 px of its line still pulls a little (Cauchy)
    P = tv.relative_pose(E, x1[inl], x2[inl])[0]
    assert angle(P[:3, :3], T[:3, :3]) < 1e-3 and angle(P[:3, 3] @ unit(T[:3, 3]) * np.eye(3), np.eye(3)) < 1e-3


def test_p3p_driver_with_half_the_points_wrong():
    rng = np.random.default_rng(7)
    T, X, x1, _ = views(200, rng)
    u = px(spoil(x1, 100, rng))
    P, inl, _ = minimal.ransac_p3p((X - T[:3, 3]) @ T[:3, :3], u, K, rng=np.random.default_rng(0))
    assert inl[:100].all() and inl[100:].sum() < 5 and np.abs(P - T).max() < 1e-3


def test_points_a_little_off_pull_a_little():
    """60 exact points and 40 shifted by 5 px, inside the 6 px that the last least squares looks at. Plain least squares would move the picture by 2 px on
    average; with weights 1 and 1 / (1 + 2.5^2) it is 0.4 x 0.14 x 5 / 0.655 = 0.42 px at first order."""
    rng = np.random.default_rng(19)
    _, X, x1, _ = views(100, rng)
    u = px(x1)
    u[60:, 0] += 5
    T, inl, _ = minimal.ransac_p3p(X, u, K)
    Y = X @ T[:3, :3].T + T[:3, 3]
    assert np.abs((px(Y[:60, :2] / Y[:60, 2:]) - u[:60]).mean(0)).max() < 1


def test_the_pose_does_not_depend_on_the_samples():
    rng = np.random.default_rng(8)
    T, X, x1, x2 = views(300, rng)
    a, b = x1 + rng.normal(0, 0.4 / 719, x1.shape), spoil(x2 + rng.normal(0, 0.4 / 719, x2.shape), 90, rng)
    R = [tv.decompose_essential(minimal.ransac_five_point(a, b, K, rng=np.random.default_rng(s))[0]) for s in range(5)]
    assert max(min(angle(r[0], R[0][0][0]) for r in q) for q in R) < 1e-5
    P = [minimal.ransac_p3p(X, px(a), K, rng=np.random.default_rng(s))[0] for s in range(5)]
    assert max(np.abs(p - P[0]).max() for p in P) < 1e-5


def test_points_behind_the_cameras_are_no_inliers():
    """E cannot tell a point from its mirror image through the centre: all 90 satisfy it, 60 can have been seen."""
    rng = np.random.default_rng(9)
    T, X, x1, x2 = views(60, rng)
    Y = -views(400, rng)[1]
    Y2 = (Y - T[:3, 3]) @ T[:3, :3]
    ok = np.flatnonzero((Y2[:, 2] < -1))[:30]
    x1, x2 = np.r_[x1, Y[ok, :2] / Y[ok, 2:]], np.r_[x2, Y2[ok, :2] / Y2[ok, 2:]]
    E, inl, _ = minimal.ransac_five_point(x1, x2, K)
    assert inl[:60].all() and inl[60:].sum() <= 2                            # a match with a parallax under 1 px counts as at infinity


def test_of_the_two_poses_of_a_plane_the_one_with_every_point_in_front_wins():
    """Two poses explain a plane equally well. Where the other one puts 2 to 20 of the 100 points behind a camera, samples of five often do not see it, and
    noise at the threshold hides it in the inlier count. The right one has to win in all scenes but those a point or two decide."""
    rng, right, n = np.random.default_rng(10), 0, 0
    while n < 30:
        T, X, x1, x2 = views(100, rng, True, turn=rng.uniform(0, 0.6), t=unit(rng.normal(size=3)) * rng.uniform(0.4, 2))
        nd = np.linalg.solve(((X - T[:3, 3]) @ T[:3, :3])[:3], np.ones(3))
        four = tv.decompose_homography(T[:3, :3] + np.outer(T[:3, 3], nd))
        h2 = np.c_[x2, np.ones(100)]
        other = max(four, key=lambda q: angle(q[0], T[:3, :3]))
        front = max(((h2 @ other[2]) * g > 0).sum() for g in (1, -1))
        if not 80 <= front <= 98 or angle(other[0], T[:3, :3]) < 0.02:
            continue
        n += 1
        E, inl, _ = minimal.ransac_five_point(*(x + rng.normal(0, 0.5 / 719, x.shape) for x in (x1, x2)), K, rng=np.random.default_rng(n))
        P = tv.relative_pose(E, x1[inl], x2[inl])[0]
        right += angle(P[:3, :3], T[:3, :3]) < angle(P[:3, :3], other[0])
    assert right >= 29


def test_a_pure_rotation_keeps_its_rotation():
    rng = np.random.default_rng(11)
    R = lie.exp_so3(np.array([0.02, -0.05, 0.01]))
    x2 = np.c_[rng.uniform(-0.8, 0.8, 300), rng.uniform(-0.25, 0.25, 300)]
    y = np.c_[x2, np.ones(300)] @ R.T
    for noise in (0, 0.2 / 719):
        a, b = (x + rng.normal(0, 1, x.shape) * noise for x in (y[:, :2] / y[:, 2:], x2))
        E, inl, _ = minimal.ransac_five_point(a, b, K)
        with np.errstate(divide="ignore", invalid="ignore"):                    # without noise the points are at infinity to the last bit
            P = tv.relative_pose(E, a[inl], b[inl])[0]
        assert inl.mean() > 0.95 and angle(P[:3, :3], R) < np.radians(0.1)
        assert np.median(tv.derotated_parallax(P[:3, :3], a, b, K)) < 1


# ---------------------------------------------------------------- when not to answer

def test_unrelated_matches_get_no_pose():
    rng = np.random.default_rng(12)
    for n in (6, 12, 40, 150):
        with pytest.raises(ValueError):
            minimal.ransac_five_point(*rng.uniform(-0.6, 0.6, (2, n, 2)), K, max_iter=300)
        with pytest.raises(ValueError):
            minimal.ransac_p3p(rng.uniform(-9, 9, (n, 3)), px(rng.uniform(-0.6, 0.6, (n, 2))), K, max_iter=300)


def test_a_corner_detected_five_times_is_one_match():
    """Seven true corners with five copies each are 35 inliers and seven measurements. Fifteen measurements are enough."""
    rng = np.random.default_rng(13)
    _, _, x1, x2 = views(60, rng)
    for n in (7, 15):
        i = np.r_[np.repeat(np.arange(n), 5), np.arange(20, 60)]
        a, b = x1[i], spoil(x2[i], 40, rng)
        if n == 7:
            with pytest.raises(ValueError, match="7 different keypoints"):
                minimal.ransac_five_point(a, b, K)
        else:
            assert minimal.ransac_five_point(a, b, K)[1][:75].all()


def test_too_few_matches():
    with pytest.raises(ValueError, match="5 matches"):
        minimal.ransac_five_point(np.zeros((5, 2)), np.zeros((5, 2)), K)
    with pytest.raises(ValueError, match="3 points"):
        minimal.ransac_p3p(np.zeros((3, 3)), np.zeros((3, 2)), K)
    with pytest.raises(ValueError, match="no pose"):                       # all on one ray: no sample has a pose
        minimal.ransac_p3p(np.ones((9, 3)), np.ones((9, 2)), K)


def test_false_alarms_by_hand():
    """Ten matches, all inliers, five to a sample, ten models, one unrelated match in a hundred an inlier: 10 x 1 x 252 x 1e-10. And by trial:
    with k = 2, n = 6, one point to a sample and one model through it, the bound C(6, 2) C(2, 1) alpha is not below the number counted."""
    assert np.isclose(minimal.false_alarms(10, 10, 5, 10, 0.01), np.log10(2520e-10))
    assert minimal.false_alarms(5, 9, 5, 10, 0.01) == np.inf
    x = np.random.default_rng(14).uniform(size=(4000, 6))
    near = np.abs(x[:, :, None] - x[:, None]) < 0.005                        # another value within 0.005: probability alpha = 0.01 at most
    assert (near.sum(2) >= 2).sum(1).mean() <= 10 ** minimal.false_alarms(2, 6, 1, 1, 0.01) * 1.1


def test_jacobian_against_differences():
    rng = np.random.default_rng(15)
    T, _, x1, x2 = views(20, rng)
    T[:3, 3] = unit(T[:3, 3])
    P, h = minimal.RelativeProblem(x1 + rng.normal(0, 1e-3, x1.shape), x2, K), 1e-6
    J = np.stack([(P.residual(P.retract(T, h * e)) - P.residual(P.retract(T, -h * e)))[:, 0] / (2 * h) for e in np.eye(5)], 1)
    assert np.abs(J - P.jacobian(T)).max() < 1e-7 * np.abs(J).max()
    F = np.linalg.inv(K).T @ hat(T[:3, 3]) @ T[:3, :3] @ np.linalg.inv(K)
    assert np.allclose(P.residual(T)[:, 0], tv.sampson(F, px(x1 + 0) * 0 + P.h1[:, :2], px(x2)), atol=1e-9)
    out, hist = opt.solve(P, T)
    assert hist["converged"] and hist["cost"][-1] < hist["cost"][0]


# ---------------------------------------------------------------- the compiled solver against its twin

def test_kernel_equals_numpy(code, request):
    """The same solutions to 1e-12, or, where a last-bit change of the matches moves NumPy's own by more than that, to ten times that movement."""
    if "compiled" not in request.node.name:
        pytest.skip("compares the two")
    rng = np.random.default_rng(16)
    P = [views(5, rng, k % 2 == 0, turn=rng.uniform(0, 0.8), t=rng.normal(size=3)) for k in range(400)]
    x1, x2 = (np.array([p[c] for p in P]) + rng.normal(0, 1e-3, (400, 5, 2)) * (np.arange(400) % 4 < 2)[:, None, None] for c in (2, 3))
    x1[7, 1], x2[7, 1] = x1[7, 0], x2[7, 0]                                   # four different matches: no solution
    E, s = minimal.five_point(x1, x2)
    apart = lambda e, f: max(d.max() for q in [np.minimum(*(np.abs(e[:, None] + g * f[None]).max((2, 3)) for g in (1, -1)))] for d in (q.min(0), q.min(1)))
    with _native.off():
        F, r = minimal.five_point(x1, x2)
        assert 7 not in s and 7 not in r and set(s) == set(r) == set(range(400)) - {7}
        d = np.array([0 if k == 7 else apart(E[s == k], F[r == k]) for k in range(400)])
        for k in np.flatnonzero(d > 1e-12):
            near = [minimal.five_point(*(np.nextafter(x[k], x[k] + rng.choice([-1, 1], (5, 2))) for x in (x1, x2)))[0] for _ in range(20)]
            assert d[k] < 10 * max(apart(e, F[r == k]) for e in near), k
    assert np.median(d) < 1e-14


def test_kernel_checks_its_input():
    k = _native.load("minimal")
    if k is None:
        pytest.skip("not built")
    a = np.random.default_rng(17).normal(size=(4, 5, 2))
    for bad in ((a[:, :4], a[:, :4]), (a[0], a[0]), (a, a[:3]), (a[..., :1], a), (np.zeros((4, 5, 3)), a)):
        with pytest.raises(ValueError):
            k.five_point(*bad)
    E, s = k.five_point(np.full((2, 5, 2), np.nan), np.full((2, 5, 2), np.inf))
    assert E.shape == (0, 3, 3) and s.shape == (0,) == k.five_point(a[:0], a[:0])[1].shape
    b = np.random.default_rng(18).normal(size=(8, 5, 4))                       # strided views and another order of the axes
    want = k.five_point(b[::2, :, ::2].copy(), b[::2, :, 1::2].copy())
    got = k.five_point(b[::2, :, ::2], np.asfortranarray(b[::2, :, 1::2]))
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
