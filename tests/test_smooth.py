"""vio.smooth and StereoInertial(keep=True) against truth that owes nothing to them: the simulator's states and landmarks, the textured wall of
test_stereo_inertial, whose every pixel is known, the IMU terms of vio.Window, and central differences."""
import warnings
import weakref

import numpy as np
import pytest
from slamfoundry import vio
from slamfoundry.core import lie
from slamfoundry.estimation import _vio_smooth as sm
from slamfoundry.optim import factors as fa

cv2 = pytest.importorskip("cv2")
rng = np.random.default_rng(0)


def scene(seconds=4.0, noise=None, sigma_px=0.0):
    """(frames, sim, the true State of every keyframe, imu)."""
    sim = vio.simulate(seconds, seed=1, noise=noise, sigma_px=sigma_px)
    return [(sim.t[k], np.asarray(i), z) for k, i, z in sim.frames], sim, [vio.sim_state(sim, k) for k, _, _ in sim.frames], (sim.t, sim.gyro, sim.acc)


def off(states, size=0.002):
    """The states of all keyframes but the first moved by about size rad, m, m/s: 1 px, as a window's states are off; far more drops every point."""
    e = rng.normal(0, size, (len(states), 9))
    return states[:1] + [vio.State(x.R @ vio.exp_so3(d[:3]), x.p + d[3:6], x.v + d[6:], x.bg, x.ba) for x, d in zip(states[1:], e[1:])]


def apart(states, truth):
    return max(np.abs(a.p - b.p).max() for a, b in zip(states, truth))


def test_exact_measurements_give_the_exact_flight_and_points():
    frames, sim, truth, imu = scene()
    frames[0][2][::5, 2] = np.nan                                  # mono rows among the stereo ones
    t, states, points, report = vio.smooth(frames, sim.cam, off(truth), imu)
    assert report.converged and report["settled"] and report["found"] == 0
    assert np.array_equal(t, [f[0] for f in frames])
    assert apart(states, truth) < 1e-5 and len(points) > 100       # no noise at all: the truth has cost 0
    assert max(np.abs(p - sim.L[i]).max() for i, p in points.items()) < 1e-4


def test_jacobians_agree_with_central_differences_and_the_imu_factor_with_the_window():
    frames, sim, truth, imu = scene(2.0, vio.Noise(), 1.0)
    K = len(frames)
    moved = off(truth, 0.05)
    T = np.tile(np.eye(4), (K, 1, 1))
    T[:, :3, :3], T[:, :3, 3] = [x.R for x in moved], [x.p for x in moved]
    values = dict(x=T, s=np.array([np.r_[x.v, x.bg + 0.01, x.ba - 0.02] for x in moved]))
    kf = np.repeat(np.arange(K), [len(f[1]) for f in frames])
    ids, pt = np.unique(np.concatenate([f[1] for f in frames]), return_inverse=True)
    z = np.concatenate([f[2] for f in frames])
    z[::7, 2] = np.nan
    values["l"] = sim.L[ids] + rng.normal(0, 0.02, (len(ids), 3))
    manifolds = dict(sm._STATE, l=3)
    pims = [vio.imu_between(*imu, frames[k - 1][0], frames[k][0], truth[k - 1].bg, truth[k - 1].ba, vio.Noise()) for k in range(1, K)]
    imu_factor = sm._Imu(pims, [vio.Noise()] * (K - 1))
    pixels = sm._Pixels(sim.cam, kf, pt, z)
    for factor in imu_factor, pixels, sm._Start(truth[0], np.array(vio.START_SIG)):
        assert fa.check_factor(factor, values, manifolds) < 1e-6   # the floor of central differences is about 1e-8
    values["l"][pt[0]] = T[kf[0], :3, 3]                           # in the body, behind the camera: charged, and pulls on nothing
    r, J = pixels.linearize(values)
    assert abs(r[0, 0] - sm.BEHIND) < 1e-9 and not J[0][0].any() and not J[1][0].any()

    w = vio.Window(sim.cam, n_win=10**9)                           # the same residual, row by row, written before this factor
    w.X = [vio.State(T[k, :3, :3], T[k, :3, 3], *np.split(values["s"][k], 3)) for k in range(K)]
    w.pims = [None] + pims
    r = imu_factor.residual(values)
    for i in range(K - 1):
        assert np.allclose(r[i], w._imu_terms(i)[0], rtol=0, atol=1e-9 * np.abs(r[i]).max())


def test_a_track_that_slides_over_the_scene_is_dropped():
    frames, sim, truth, imu = scene()
    slid = []                                                      # a point that moves 0.3 m/s: its pixels are not those of any fixed point
    for n, ((k, _, _), (t, ids, z)) in enumerate(zip(sim.frames, frames)):
        zs, Xc, _ = vio.project(sim.cam, sim.R[k], sim.p[k], sim.L[ids[:1]] + [0.0, 0.3 * t, 0.2 * t])
        slid.append((t, np.r_[ids, 100000], np.vstack([z, zs])) if n < 15 else (t, ids, z))
    _, states, points, report = vio.smooth(slid, sim.cam, off(truth), imu)
    assert 100000 not in points and sum(report["dropped"]) >= 1
    assert apart(states, truth) < 1e-5


def test_a_solve_is_let_go_before_the_next(monkeypatch):
    """A report holds its solve: the matrix, its factor, the structure. Known answer: none is alive when the next begins,
    over five steps, two rounds that each drop a point (one is made to), and the solve after the last drop."""
    frames, sim, truth, imu = scene()
    reports, solve, misfits, one = [], sm.solve, sm._misfits, iter(range(100))

    def watched(*a, **k):
        assert not any(r() is not None for r in reports), len(reports)
        values, report = solve(*a, **k)
        reports.append(weakref.ref(report))
        return values, report

    def one_more(*a):
        bad = misfits(*a)
        bad[next(one)] = True
        return bad
    monkeypatch.setattr(sm, "solve", watched)
    monkeypatch.setattr(sm, "_misfits", one_more)
    monkeypatch.setattr(sm, "ROUNDS", 2)
    vio.smooth(frames, sim.cam, off(truth), imu)
    assert len(reports) == 4


@pytest.mark.parametrize("states, imu_, frames_, says", [
    (slice(1, None), True, slice(None), "states"),
    (slice(1), True, slice(1), "two keyframes"),
    (slice(None), False, slice(None), "imu"),
])
def test_what_cannot_be_adjusted_is_refused(states, imu_, frames_, says):
    frames, sim, truth, imu = scene(1.0)
    with pytest.raises(ValueError, match=says):
        vio.smooth(frames[frames_], sim.cam, truth[states], imu if imu_ else None)


def test_no_stereo_match_and_a_state_that_is_not_a_number_are_refused():
    frames, sim, truth, imu = scene(1.0)
    with pytest.raises(ValueError, match="stereo"):
        vio.smooth([(t, i, np.c_[z[:, :2], np.full(len(z), np.nan)]) for t, i, z in frames], sim.cam, truth, imu)
    with pytest.raises(ValueError, match="NaN"):
        vio.smooth(frames, sim.cam, truth[:-1] + [truth[-1]._replace(v=np.full(3, np.nan))], imu)


# ---------------------------------------------------------------- the search, on rendered images

@pytest.fixture(scope="module")
def wall():
    """Keyframes every 0.25 s for 5 s before the wall of test_stereo_inertial: true poses, 200 corners of the first image at their true places on the
    wall, tracked for the first second only."""
    from test_stereo_inertial import BASE, K, T_BC, fly, motion
    cam = vio.Cam(K, BASE, T_BC, 1.0)
    images = fly(1.3, 5.0)[1][::5]
    t = np.array([s for s, _, _ in images])
    T = np.tile(np.eye(4), (len(t), 1, 1))
    for k, s in enumerate(t):
        T[k, :3, :3], T[k, :3, 3] = motion(s, 1.3)
    C = T @ T_BC
    u = cv2.goodFeaturesToTrack(images[0][1], 200, 0.01, 8)[:, 0].astype(float)
    ray = np.c_[(u - K[:2, 2]) / K[0, 0], np.ones(len(u))] @ C[0, :3, :3].T
    X = C[0, :3, 3] + ray * ((3.0 - C[0, 0, 3]) / ray[:, 0])[:, None]          # the wall is x = 3
    early = np.flatnonzero(t <= 1.0)
    kf = np.repeat(early, len(X))
    pt = np.tile(np.arange(len(X)), len(early))
    z = np.concatenate([vio.project(cam, T[k, :3, :3], T[k, :3, 3], X)[0] for k in early])
    return cam, t, T, X, kf, pt, z, [left for _, left, _ in images]


def search(wall, images):
    cam, t, T, X, kf, pt, z, _ = wall
    k, i, q = sm._find(cam, t, dict(x=T), X, np.ones(len(X), bool), kf, pt, z, images)
    true = np.array([vio.project(cam, T[a, :3, :3], T[a, :3, 3], X[b:b + 1])[0][0, :2] for a, b in zip(k, i)])
    return t, k, i, np.linalg.norm(q - true, axis=1)


def test_points_lost_long_ago_are_found_where_they_are(wall):
    images = wall[-1]
    t, k, i, error = search(wall, images.__getitem__)
    assert len(k) > 500 and len(set(zip(k, i))) == len(k)
    assert t[k].min() > 3.0 and not (k % 2).any()                   # more than 2 s after the last track at 1 s
    assert error.max() < 2.5 and np.median(error) < 0.5           # RANSAC admits 2 px from its pose, which is off by a fraction of a px


def test_a_wrong_match_does_not_get_in(wall):
    """A patch of every late image moved by 9 px: Lucas-Kanade follows it, there and back, but the pose from all the points does not."""
    images = wall[-1]

    def shifted(k):
        im = images[k].copy()
        if wall[1][k] > 3.0:
            im[40:200, 60:240] = images[k][40:200, 51:231]
        return im
    _, k, _, error = search(wall, shifted)
    assert len(k) > 300 and error.max() < 2.5


def test_keep_changes_no_state_smooth_follows_the_motion_and_blank_images_add_nothing():
    from test_stereo_inertial import CAMS, feed, fly, motion
    imu, images = fly(1.3)
    plain, keeping = vio.StereoInertial(CAMS), vio.StereoInertial(CAMS, keep=True)
    assert keeping.smooth() is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        a, b = feed(plain, imu, images), feed(keeping, imu, images)
        t, states, points, report = keeping.smooth()
    assert all(x is y is None or all(np.array_equal(p, q) for p, q in zip(x, y)) for x, y in zip(a, b))
    assert report.converged and len(points) > 100
    assert [i is None for _, i, _ in keeping._kept] == [bool(n % 2) for n in range(len(keeping._kept))]
    assert t[0] >= keeping.pieces[-1] and t[-1] > 3.8
    true = np.array([motion(s, 1.3)[1] for s in t])                  # the sway, up to the start's own frame
    got = np.array([x.p for x in states])
    U, _, Vt = np.linalg.svd((true - true.mean(0)).T @ (got - got.mean(0)))
    fit = (got - got.mean(0)) @ (U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt).T + true.mean(0)
    assert np.sqrt(((fit - true) ** 2).sum(1).mean()) < 0.01
    n = len(keeping._kept_imu[0])
    keeping.smooth()
    assert len(keeping._kept_imu[0]) == n and len(keeping.window.X) == len(plain.window.X)     # asking changes nothing
    with pytest.raises(ValueError, match="keep=True"):
        plain.smooth()

    frames, asked = [f for f, _, _ in keeping._kept], []          # images in which nothing is found: bit for bit as without images

    def blank(k):
        asked.append(k)
        return np.zeros((320, 480), np.uint8)
    p, q = (vio.smooth(frames, keeping.cam, states, imu, images=i) for i in (None, blank))
    assert asked and not any(k % 2 for k in asked) and q[3]["found"] == 0
    assert all(np.array_equal(m, n) for x, y in zip(p[1], q[1]) for m, n in zip(x, y))
    assert p[2].keys() == q[2].keys() and all(np.array_equal(p[2][i], q[2][i]) for i in p[2])


def test_after_a_piece_was_given_up_smooth_is_of_the_new_one_alone():
    """Dark from 3 to 9 s, as in test_stereo_inertial: the estimator starts again, and what was kept of the first piece is gone."""
    from test_stereo_inertial import CAMS, feed, fly
    imu, images = fly(-5.0, 14.0)
    est = vio.StereoInertial(CAMS, keep=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        feed(est, imu, [(s, 0 * L, 0 * R) if 3 <= s < 9 else (s, L, R) for s, L, R in images])
        t, states, points, report = est.smooth()
    assert len(est.pieces) == 2 and t[0] == est.pieces[1] and t[-1] > 13.5 and report.converged and len(points) > 100
    assert est._kept_imu[0][0] <= t[0] + 1e-6 and est._kept_imu[0][0] > 8        # from the sample before the new start on
