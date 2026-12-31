"""StereoInertial on rendered images of a wall, where the motion is known exactly, and init_at_rest on numbers made by hand.

The scene: a textured wall 3 m in front of a stereo pair, seen through cv2.warpPerspective. The body stands still for 1.3 s and then sways and turns; its
IMU readings are the derivatives of that motion, plus constant biases. So position, attitude and biases are known without slamfoundry."""
import warnings

import numpy as np
import pytest
from slamfoundry import calib, camera as cam, vio, vo
from slamfoundry.io.kalibr import Camera
from slamfoundry.pose import rotvec_to_R

cv2 = pytest.importorskip("cv2")
K = np.array([[300.0, 0, 240], [0, 300.0, 160], [0, 0, 1]])
SIZE, BASE = (480, 320), 0.12
R_BC = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]]) @ rotvec_to_R([0.1, 0.05, -0.1])         # the camera looks along body x, not quite straight
T_BC = np.block([[R_BC, np.array([[0.05], [0.03], [0.02]])], [np.zeros((1, 3)), 1]])
T_CC0 = np.eye(4); T_CC0[0, 3] = -BASE                                                          # camera 1 is BASE to the right
BG, UP = np.array([0.02, -0.03, 0.05]), np.array([0, 0, 9.81])
CAMS = {"cam0": Camera(K, np.zeros(4), "radtan", SIZE, T_BC, np.eye(4), 0.0, None),
        "cam1": Camera(K, np.zeros(4), "radtan", SIZE, T_BC @ np.linalg.inv(T_CC0), T_CC0, None, None)}


def motion(t, rest):
    """Pose at t: still until `rest`, then swaying by 0.25 m and turning by 0.15 rad, without a jump in velocity or acceleration."""
    s = max(t - rest, 0.0)
    g = s**3 / (0.2 + s**3)
    p = 0.25 * g * np.array([np.sin(1.5 * s), np.sin(2 * s), np.cos(2.5 * s)])
    return rotvec_to_R(0.15 * g * np.array([np.sin(3 * s), np.sin(2.2 * s + 1), np.cos(2.6 * s)])) @ rotvec_to_R([0.03, -0.05, 0]), p


def fly(rest, seconds=4.0, imu_hz=200):
    t = np.arange(int(seconds * imu_hz) + 1) / imu_hz
    h = 1e-3
    gyro, acc = [], []
    for s in t:
        (R0, p0), (R, p), (R1, p1) = (motion(s + d, rest) for d in (-h, 0, h))
        W = R.T @ (R1 - R0) / (2 * h)
        gyro.append([W[2, 1], W[0, 2], W[1, 0]])
        acc.append(R.T @ ((p1 - 2 * p + p0) / h**2 + UP))
    rng = np.random.default_rng(5)
    px = 0.004                                                                                  # m per pixel of the wall
    wall = cv2.normalize(cv2.GaussianBlur(rng.uniform(0, 255, (2000, 2800)).astype(np.float32), (0, 0), 3), None, 0, 255, cv2.NORM_MINMAX)
    images = []
    for s in t[::imu_hz // 20]:
        R, p = motion(s, rest)
        R_WC, pair = R @ R_BC, []
        for x in 0.0, BASE:
            c = p + R @ T_BC[:3, 3] + R_WC @ [x, 0, 0]
            # the wall is x_W = 3; its pixel (i, j) is at y_W = (1400 - i) px, z_W = (1000 - j) px
            to_wall = np.array([[0, 0, 3.0], [-px, 0, 1400 * px], [0, -px, 1000 * px]]) - np.outer(c, [0, 0, 1])
            pair.append(cv2.warpPerspective(wall, K @ R_WC.T @ to_wall, SIZE, flags=cv2.INTER_LINEAR).astype(np.uint8))
        images.append((s, *pair))
    last = 1e-9 * rng.standard_normal((2, len(t), 3))          # a sensor's last digit is never still; an exact repeat is a stuck axis
    return (t, np.array(gyro) + BG + last[0], np.array(acc) + last[1]), images


@pytest.fixture(scope="module")
def stood():
    return fly(1.3)


@pytest.fixture(scope="module")
def moving():
    return fly(-5.0)


def feed(est, imu, images):
    k, out = 0, []
    for s, L, R in images:
        while k < len(imu[0]) and (k == 0 or imu[0][k - 1] < s - 1e-9):
            est.imu(imu[0][k], imu[1][k], imu[2][k])
            k += 1
        out.append(est.images(s, L, R))
    return out


def functions(imu, images, start):
    """The same flight through the functions, joined by hand."""
    maps, Kr, b, T = vo.stereo_rectify(CAMS["cam0"], CAMS["cam1"])
    frames = [(s, *(cv2.remap(I, *m, cv2.INTER_LINEAR) for I, m in zip((L, R), maps))) for s, L, R in images]
    tracks = vio.klt_tracks(frames, vo.stereo_row_offset(*frames[0][1:]))
    x0 = vio.init_at_rest(tracks[:11], Kr, imu) if start == "rest" else vio.init_from_vision(tracks, Kr, b, T, imu)
    return x0, vio.run_window(tracks, vio.Cam(Kr, b, T), x0, imu, prior_sig=vio.START_SIG)


def equal(out, ts, xs):
    return [t for t, _ in out] == list(ts) and all(np.array_equal(u, v) for (_, a), b in zip(out, xs) for u, v in zip(a, b))


def test_it_follows_a_known_motion_from_rest(stood):
    """The world of the estimate has its origin at the body and a free yaw, so the truth is turned by the yaw at the start. At every image after
    the start: position within 2 cm (the body moves by up to 0.4 m, and by 2.5 cm between a keyframe and the next image), tilt and turn within 0.3 deg."""
    imu, images = stood
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = feed(vio.StereoInertial(CAMS), imu, images)
    first = next(i for i, a in enumerate(x) if a is not None)
    assert first == 20                                                   # 1 s
    R0, p0 = motion(0, 1.3)
    Q = x[first].R @ R0.T                                                # no motion yet: the yaw between the two worlds, and the tilt error
    yaw = rotvec_to_R([0, 0, np.arctan2(Q[1, 0] - Q[0, 1], Q[0, 0] + Q[1, 1])])
    truth = [motion(s, 1.3) for s, _, _ in images]
    dp = [np.linalg.norm(a.p - yaw @ (p - p0)) for a, (R, p) in zip(x[first:], truth[first:])]
    dR = [np.degrees(np.arccos(np.clip((np.trace(a.R.T @ yaw @ R) - 1) / 2, -1, 1))) for a, (R, p) in zip(x[first:], truth[first:])]
    assert max(np.linalg.norm(p - p0) for _, p in truth) > 0.3
    assert max(dp) < 0.02 and max(dR) < 0.3
    assert np.abs(x[-1].bg - BG).max() < 0.002


def test_a_poor_first_pair_does_not_fix_the_row_offset(stood):
    """The right camera sits 3 rows low. In the first pair it sees only a patch, and that one 4 rows higher than the rest will be: few matches that
    say -1. The offset has to come to 3, and the run to what it is when the first pair is whole."""
    imu, images = stood
    low = [(s, L, np.vstack([np.zeros((3, SIZE[0]), np.uint8), R[:-3]])) for s, L, R in images]
    patch = np.zeros_like(low[0][2])
    patch[100:160, 150:250] = low[0][2][104:164, 150:250]                        # 20 to 40 matches
    est, whole = vio.StereoInertial(CAMS), vio.StereoInertial(CAMS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, y = feed(est, imu, [(low[0][0], low[0][1], patch), *low[1:]]), feed(whole, imu, low)
    assert abs(whole.tracker.row_offset - 3) < 0.1 and abs(est.tracker.row_offset - 3) < 0.1
    assert [a is None for a in x] == [a is None for a in y]
    assert max(np.linalg.norm(a.p - b.p) for a, b in zip(x, y) if a is not None) < 0.005


def test_odometry_has_the_twist_of_the_motion_and_a_covariance_that_gathers(stood):
    """The twist is the velocity and the turn rate of the body in its own frame, within what the path's own derivative gives; the covariance of the pose
    grows along the path, between keyframes too, and is never zero. Asking for it changes no state."""
    (t, gyro, acc), images = stood
    est, plain, k, out = vio.StereoInertial(CAMS, covariance=True), vio.StereoInertial(CAMS), 0, []
    for s, L, R in images:
        while k < len(t) and (k == 0 or t[k - 1] < s - 1e-9):
            est.imu(t[k], gyro[k], acc[k])
            plain.imu(t[k], gyro[k], acc[k])
            k += 1
        x, y = est.images(s, L, R), plain.images(s, L, R)
        assert plain.odometry() is None
        if x is None:
            assert est.odometry() is None
            continue
        assert all(np.array_equal(a, b) for a, b in zip(x, y))
        out.append((s, *est.odometry()))
    for s, pose, twist, twist_cov in out:
        (R0, p0), (R1, p1), (R2, p2) = (motion(s + d, 1.3) for d in (-1e-3, 0, 1e-3))
        W = R1.T @ (R2 - R0) / 2e-3
        assert np.abs(twist[:3] - R1.T @ (p2 - p0) / 2e-3).max() < 0.05 and np.abs(twist[3:] - [W[2, 1], W[0, 2], W[1, 0]]).max() < 0.02
        for cov in (pose, twist_cov):
            assert np.allclose(cov, cov.T) and np.linalg.eigvalsh(cov).min() > 0
    joint, want = est.window.joint_covariance(), np.linalg.inv(est.window._information())[-30:, -30:]          # the kernel's and NumPy's
    assert np.abs((joint - want) / np.sqrt(np.outer(np.diag(want), np.diag(want)))).max() < 1e-3
    trace = np.array([np.trace(pose[:3, :3]) for _, pose, *_ in out])
    assert trace[-1] > 3 * trace[0] and (np.diff(trace) > -0.1 * trace[1:]).all()


@pytest.mark.parametrize("late", [0, 0.002])
def test_from_rest_it_is_the_functions_bit_for_bit(stood, late):
    """late: the IMU has no sample at the stamps of the images, and is interpolated there. The class holds only the end of the log, the functions all of it."""
    (t, gyro, acc), images = stood
    imu = t - late, gyro, acc
    est = vio.StereoInertial(CAMS)
    feed(est, imu, images[:-1])
    assert equal(est.window.flush(), *functions(imu, images[:-1], "rest")[1])


def test_from_motion_it_is_the_functions_bit_for_bit(moving):
    est = vio.StereoInertial(CAMS)
    x = feed(est, *moving)
    x0, want = functions(*moving, "motion")
    assert next(i for i, a in enumerate(x) if a is not None) == 40       # 21 keyframes
    assert equal(est.window.flush(), *want)
    est = vio.StereoInertial(CAMS, x0=x0)
    x = feed(est, *moving)
    assert next(i for i, a in enumerate(x) if a is not None) == 6        # 50 IMU samples are there at 0.25 s, the next keyframe is at 0.3
    assert equal(est.window.flush(), *want)


def test_the_log_does_not_grow(stood):
    est = vio.StereoInertial(CAMS)
    feed(est, *stood)
    assert len(est._imu[0]) <= 22 and len(est._kfs) == 1


def test_a_time_offset_is_added_to_the_stamps_of_the_images(stood):
    imu, images = stood
    a = feed(vio.StereoInertial(CAMS), imu, images[:40])[-1]
    late = vio.StereoInertial(dict(CAMS, cam0=CAMS["cam0"]._replace(t_d=0.125)))
    k, out = 0, []
    for s, L, R in images[:40]:                                          # the camera's clock runs 0.125 s early
        while k < len(imu[0]) and (k == 0 or imu[0][k - 1] < s):
            late.imu(*(v[k] for v in imu)); k += 1
        out.append(late.images(s - 0.125, L, R))
    assert np.abs(out[-1].p - a.p).max() < 1e-9 and late.window.t[-1] == images[38][0]


@pytest.mark.parametrize("wrong, says", [("early", "before the first IMU sample"), ("ahead", "only reached"), ("imu order", "IMU sample at .* out of order"),
                                         ("nan", "finite"), ("image order", "image at .* out of order"), ("size", "size"), ("colour", "size"), ("float", "float"),
                                         ("none", "object")])
def test_a_wrong_input_is_refused_by_name_and_the_next_good_one_goes_on(stood, wrong, says):
    imu, images = stood
    est, (s, L, R) = vio.StereoInertial(CAMS), images[0]
    sample = lambda k: (imu[0][k], imu[1][k], imu[2][k])
    if wrong != "early":
        est.imu(*sample(0))
        if wrong != "ahead":
            est.images(s, L, R)
            est.imu(*sample(1))
    bad = {"early": lambda: est.images(s, L, R), "ahead": lambda: est.images(images[1][0], L, R), "imu order": lambda: est.imu(*sample(0)),
           "nan": lambda: est.imu(imu[0][2], [0, np.nan, 0], imu[2][2]), "image order": lambda: est.images(s, L, R),
           "size": lambda: est.images(imu[0][1], L[:100], R[:100]), "colour": lambda: est.images(imu[0][1], np.dstack([L] * 3), np.dstack([R] * 3)),
           "none": lambda: est.images(imu[0][1], None, None),           # cv2.imread of a file that is not there
           "float": lambda: est.images(imu[0][1], L.astype(float), R.astype(float))}[wrong]
    with pytest.raises(ValueError, match=says):
        bad()
    good = vio.StereoInertial(CAMS)
    k0, i0 = {"early": (0, 0), "ahead": (1, 0)}.get(wrong, (2, 1))
    for k in range(k0, len(imu[0])):
        est.imu(*sample(k)) if k <= 200 else None
    for i in range(i0, 21):
        x = est.images(*images[i])
    assert np.array_equal(x.R, feed(good, imu, images[:21])[-1].R)


def test_a_short_gap_in_the_imu_is_bridged_aloud_and_a_long_one_refuses_images_until_enough_is_there(stood):
    imu, images = stood
    hole = lambda a, b: tuple(v[(imu[0] < a) | (imu[0] > b)] for v in imu)
    with pytest.warns(RuntimeWarning, match=r"IMU gap of 0.035 s after 2.505"):
        feed(vio.StereoInertial(CAMS), hole(2.508, 2.537), images)
    est, log, k, refused = vio.StereoInertial(CAMS), hole(2.508, 2.68), 0, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s, L, R in images:
            while k < len(log[0]) and (k == 0 or log[0][k - 1] < s - 1e-9):
                est.imu(*(v[k] for v in log)); k += 1
            try:
                x = est.images(s, L, R)
            except ValueError as e:
                refused.append(s)
                assert "IMU gap of 0.18" in str(e)
    # keyframes are at 2.5, then due at 2.6; the gap of 0.18 s is less than half of the time since 2.5 from 2.9 on
    assert np.allclose(refused, [2.6, 2.65, 2.7, 2.75, 2.8, 2.85]) and np.allclose(est.window.t[-1], images[-1][0], atol=0.051)


def test_a_fault_of_the_imu_is_said_with_its_time_and_reason_and_a_jump_is_left_out(stood):
    """By hand: 16 g is 157 m/s^2; a step of 55 m/s^2 at sample 400, 2 s, where an image is taken too; the gyro's y held from sample 500, 2.5 s;
    full scale at sample 600, 3 s. The states must be those of a log without samples 400 and 600, to the bit."""
    (t, gyro, acc), images = stood
    gyro, acc = gyro.copy(), acc.copy()
    acc[400, 0] += 55
    gyro[500:520, 1] = gyro[500, 1]
    acc[600, 2] = -16 * 9.81
    est = vio.StereoInertial(CAMS, imu_range=(np.radians(2000), 16 * 9.81))
    with pytest.warns(RuntimeWarning) as said:
        x = feed(est, (t, gyro, acc), images[:65])
    assert [(f.kind, f.sensor, f.axis, f.t) for f in est.imu_faults] == [("jump", "acc", "x", 2.0), ("stuck", "gyro", "y", 2.5), ("range", "acc", "z", 3.0)]
    assert [str(w.message).split(",")[0][:16] for w in said if "IMU" in str(w.message)] == ["IMU: acc x jumps", "IMU: gyro y is s", "IMU: acc z reads"]
    keep = np.r_[0:400, 401:600, 601:len(t)]
    other, k, y = vio.StereoInertial(CAMS), 0, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                # the stuck axis is still there
        for s, L, R in images[:65]:                                   # not feed(): it would give the sample after a missing one first
            while k < len(keep) and t[keep[k]] < s + 1e-9:
                other.imu(t[keep[k]], gyro[keep[k]], acc[keep[k]])
                k += 1
            if s in (2.0, 3.0):                                       # as if the sample at this stamp had been given
                other._given = s
            y.append(other.images(s, L, R))
    assert all(np.array_equal(u, v) for a, b in zip(x[20:], y[20:]) for u, v in zip(a, b)) and x[-1] is not None


@pytest.mark.parametrize("sensor", [0, 1])
def test_while_an_axis_is_stuck_the_images_decide(stood, monkeypatch, sensor):
    """The true motion is known here. An axis held for 0.6 s: the pose must come out nearer to it than when the held number is trusted."""
    (t, *log), images = stood
    log = [x.copy() for x in log]
    axis = int(np.ptp(log[sensor][400:520], axis=0).argmax())
    log[sensor][400:520, axis] = log[sensor][400, axis]

    def error():
        est = vio.StereoInertial(CAMS)
        with pytest.warns(RuntimeWarning, match="is stuck"):
            x = feed(est, (t, *log), images[:55])
        R, p = motion(images[54][0], 1.3)
        R0, p0 = motion(images[44][0], 1.3)                             # over 0.5 s, so that the origin and yaw of the start do not matter
        a, b = x[44], x[54]
        return np.linalg.norm(a.R.T @ (b.p - a.p) - R0.T @ (p - p0)), np.arccos((np.trace((a.R.T @ b.R).T @ R0.T @ R) - 1) / 2)
    with_it = error()
    monkeypatch.setattr(vio.StereoInertial, "_noise", lambda self, w, t: w.noise)
    without = error()
    assert with_it[0] < 0.005 and with_it[1] < 0.002 and without[0] > 0.05


def test_health_follows_the_images_and_the_imu(stood):
    """Images every 0.05 s. Black ones from 2.0 to 2.75 s: weak at first, lost once 0.5 s have passed since the last keyframe that saw, then well again.
    The gyro's y held from 3.0 to 3.3 s: weak in that time."""
    (t, gyro, acc), images = stood
    gyro = gyro.copy()
    gyro[600:661, 1] = gyro[600, 1]
    images = [(s, *(np.zeros_like(im) if 2.0 <= s <= 2.75 else im for im in pair)) for s, *pair in images]
    est, k, said = vio.StereoInertial(CAMS), 0, {}
    assert est.health() == ("lost", 0, "not started yet")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for s, L, R in images:
            while k < len(t) and (k == 0 or t[k - 1] < s - 1e-9):
                est.imu(t[k], gyro[k], acc[k])
                k += 1
            est.images(s, L, R)
            said[round(s, 2)] = est.health()
    assert said[1.9] == ("ok", 0, "") and said[2.3].state == "weak" and "tracks since" in said[2.3].why
    assert said[2.7].state == "lost" and "the IMU's alone" in said[2.7].why
    assert said[3.2] == ("weak", 0, "the gyro has a stuck or saturated axis") and said[3.6] == said[3.95] == ("ok", 0, "")


def test_transforms_that_are_turned_round_are_refused(stood):
    with pytest.raises(ValueError, match="baseline"):
        vio.StereoInertial(dict(CAMS, cam1=CAMS["cam1"]._replace(T_CC0=np.linalg.inv(T_CC0))))
    est = vio.StereoInertial(dict(CAMS, cam0=CAMS["cam0"]._replace(T_BC=np.linalg.inv(T_BC))))
    with pytest.raises(ValueError, match="T_BC is turned round"):
        feed(est, *stood)
    est = vio.StereoInertial(CAMS)
    feed(est, *stood)
    assert est._turns is None                                            # the right one was judged as well, not left open


def test_run_vio_refuses_a_t_bc_that_is_turned_round(moving):
    imu, images = moving
    maps, Kr, b, T = vo.stereo_rectify(CAMS["cam0"], CAMS["cam1"])
    frames = [(s, *(cv2.remap(I, *m, cv2.INTER_LINEAR) for I, m in zip((L, R), maps))) for s, L, R in images]
    tracks = vio.klt_tracks(frames, vo.stereo_row_offset(*frames[0][1:]))
    assert len(calib.run_vio(tracks, Kr, b, T, imu, vio.START_SIG)[1]) > 20
    with pytest.raises(ValueError, match="T_BC is turned round"):
        calib.run_vio(tracks, Kr, b, np.linalg.inv(T), imu, vio.START_SIG)


def test_a_calibration_that_cannot_be_used_is_refused():
    with pytest.raises(ValueError, match="T_BC"):
        vio.StereoInertial(dict(CAMS, cam0=CAMS["cam0"]._replace(T_BC=None)))
    with pytest.raises(ValueError, match="equidistant and radtan: both must be"):
        vio.StereoInertial(dict(CAMS, cam0=CAMS["cam0"]._replace(model="equidistant")))


FISH_K = np.array([[120.0, 0, 161], [0, 120.0, 158], [0, 0, 1]])
FISH_D = np.array([0.0035, 0.0007, -0.002, 0.0002])                                              # TUM-VI's size of distortion


def fisheye_pair(K=FISH_K, turn=(0.04, -0.03, 0.02), base=0.1):
    """Two equidistant cameras, 320 x 320, the second `base` to the right of the first and turned by `turn` against it; the body is the first."""
    T = np.eye(4); T[:3, :3] = rotvec_to_R(turn)
    T[:3, 3] = -T[:3, :3] @ [base, 0, 0]
    return (Camera(K, FISH_D, "equidistant", (320, 320), np.eye(4), np.eye(4), 0.0, None),
            Camera(K, FISH_D, "equidistant", (320, 320), np.linalg.inv(T), T, None, None))


def test_a_fisheye_pair_is_rectified_to_the_disparity_of_a_wall_known_by_hand():
    """A textured wall 0.8 m away, square to the rectified view, seen through the equidistant model by every pixel's own ray. In the rectified pair a
    point of it must lie in the same row and f base / 0.8 = 20 px further left in the right image."""
    left, right = fisheye_pair()
    maps, K, b, T = vo.stereo_rectify(left, right)
    assert K[0, 0] == K[1, 1] == 160 and abs(b - 0.1) < 1e-12                        # half the width: 90 deg across; and the baseline
    wall = cv2.GaussianBlur(np.random.default_rng(3).uniform(0, 255, (1600, 1600)).astype(np.float32), (0, 0), 3)
    wall = cv2.normalize(wall, None, 0, 255, cv2.NORM_MINMAX)
    n, Z, px = T[:3, 2], 0.8, 0.005                                                  # the wall: n . X = Z in cam0; m per pixel of it
    pixels = np.stack(np.meshgrid(np.arange(320.0), np.arange(320.0)), -1).reshape(-1, 2)
    rectified = []
    for camera, m in zip((left, right), maps):
        rays = cam.unproject(pixels, camera.K, camera.dist, "equidistant") @ camera.T_CC0[:3, :3]        # in the axes of cam0
        centre = np.linalg.inv(camera.T_CC0)[:3, 3]
        with np.errstate(invalid="ignore"):                                          # NaN: no ray at that pixel
            X = centre + rays * ((Z - n @ centre) / np.where(rays @ n > 0.05, rays @ n, np.nan))[:, None]
        at = np.nan_to_num(X @ T[:3, :2] / px + 800, nan=-1).astype(np.float32).reshape(320, 320, 2)
        rectified.append(cv2.remap(cv2.remap(wall, at, None, cv2.INTER_LINEAR).astype(np.uint8), *m, cv2.INTER_LINEAR))
    L, R = rectified
    p = cv2.goodFeaturesToTrack(L[40:-40, 40:-40], 100, 0.01, 8) + 40
    q, ok, _ = cv2.calcOpticalFlowPyrLK(L, R, p, None, winSize=(21, 21), maxLevel=3)
    d = (p - q)[ok[:, 0] == 1, 0]
    assert len(d) > 60
    assert np.median(np.abs(d[:, 1])) < 0.05 and abs(np.median(d[:, 0]) - 160 * 0.1 / Z) < 0.05
    assert vio.StereoInertial({"cam0": left, "cam1": right}).cam.b == b


def test_no_pixel_of_a_rectified_fisheye_view_comes_from_outside_the_image():
    """A narrow lens that sees 18 deg to each side, the cameras turned 6 deg against each other: at its own focal length the view would take in a
    strip from outside the images, which remap fills with black. The focal length goes up in steps of 5 % until it does not, and no further."""
    left, right = fisheye_pair(np.array([[500.0, 0, 159.5], [0, 500.0, 159.5], [0, 0, 1]]), turn=(0, 0.105, 0))
    maps, K, _, _ = vo.stereo_rectify(left, right)
    steps = np.log(K[0, 0] / 500) / np.log(1.05)
    assert steps >= 1 and abs(steps - round(steps)) < 1e-9
    assert all(cv2.remap(np.full((320, 320), 255, np.uint8), *m, cv2.INTER_LINEAR).min() == 255 for m in maps)
    R1, R2, _ = cam.rectifying_rotations(right.T_CC0[:3, :3], right.T_CC0[:3, 3])
    before = np.array([[K[0, 0] / 1.05, 0, 159.5], [0, K[0, 0] / 1.05, 159.5], [0, 0, 1]])
    narrower = [cam.rectify_map(c.K, c.dist, R, before, c.size, "equidistant") for c, R in ((left, R1), (right, R2))]
    assert min(min(x.min(), y.min(), 319 - x.max(), 319 - y.max()) for x, y in narrower) < 0
    with pytest.raises(ValueError, match="no focal length"):                        # turned by 60 deg, no view lies inside both
        vo.stereo_rectify(*fisheye_pair(left.K, turn=(0, 1.05, 0)))


def test_dark_and_swapped_images_are_said_aloud(stood):
    imu, images = stood
    dark = [(s, 0 * L, 0 * R) for s, L, R in images[:10]]
    est = vio.StereoInertial(CAMS)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert feed(est, imu, dark) == [None] * 10
    assert [str(x.message)[:15] for x in w] == ["no stereo match"]       # once, and no warning of NumPy's
    with pytest.warns(RuntimeWarning, match="stereo match"):
        feed(vio.StereoInertial(CAMS), imu, [(s, R, L) for s, L, R in images[:45]])


def test_an_accelerometer_in_g_is_said_aloud(stood):
    (t, gyro, acc), images = stood
    with pytest.warns(RuntimeWarning, match="the accelerometer's median is 1;"):
        feed(vio.StereoInertial(CAMS), (t, gyro, acc / 9.81), images[:21])


@pytest.mark.parametrize("dark, first", [(range(3, 11), 52), (range(50, 57), 40)])
def test_a_covered_lens_delays_the_start_or_leaves_the_imu_alone(moving, dark, first):
    """Dark before the start: keyframes 4 to 10 see nothing, so the 21 that a start needs are 12 to 52. Dark for 0.35 s after it: the IMU carries the
    state, and the estimate stays within 5 cm of the one that saw everything."""
    imu, images = moving
    x = feed(vio.StereoInertial(CAMS), imu, [(s, 0 * L, 0 * R) if i in dark else (s, L, R) for i, (s, L, R) in enumerate(images)])
    assert next(i for i, a in enumerate(x) if a is not None) == first
    assert not any(a.lost or a.piece for a in x if a is not None)
    if first == 40:
        assert max(np.linalg.norm(a.p - b.p) for a, b in zip(x[40:], feed(vio.StereoInertial(CAMS), imu, images)[40:])) < 0.05


def test_a_lens_that_stays_covered_is_reported_and_starts_a_new_piece():
    """Dark from 3 to 9 s. The states are marked within a second of 3 s; 5 s after the last view the piece ends; the new one starts from the 21 keyframes after
    9 s, in a world of its own. Within that piece the motion is the known one, as after a first start, up to a shift and a yaw."""
    imu, images = fly(-5.0, 14.0)
    est = vio.StereoInertial(CAMS)
    with pytest.warns(RuntimeWarning) as said:
        x = feed(est, imu, [(s, 0 * L, 0 * R) if 3 <= s < 9 else (s, L, R) for s, L, R in images])
    t = np.array([s for s, _, _ in images])
    got = np.array([a is not None for a in x])
    lost, piece = (np.array([getattr(a, k, -1) for a in x]) for k in ("lost", "piece"))
    assert 3 < t[lost == 1].min() < 4 and not lost[(t < 3) & got].any()
    assert (piece[(t >= 2) & (t < 7.8)] == 0).all() and not got[(t > 8.1) & (t < 10.9)].any()
    assert got[t > 11.2].all() and (piece[t > 11.2] == 1).all() and not lost[t > 11.2].any()
    assert len(est.pieces) == 2 and est.pieces[0] == 0 and abs(est.pieces[1] - 9) <= 0.1
    assert [w for w in ("marked lost", "piece 1") if not any(w in str(m.message) for m in said)] == []

    def off(i):
        """Largest error of the positions over the images i, turned and shifted to fit the first of them."""
        true = [motion(s, -5.0) for s in t[i]]
        Q = x[i[0]].R @ true[0][0].T
        yaw = rotvec_to_R([0, 0, np.arctan2(Q[1, 0] - Q[0, 1], Q[0, 0] + Q[1, 1])])
        return max(np.linalg.norm(x[k].p - x[i[0]].p - yaw @ (p - true[0][1])) for k, (_, p) in zip(i, true))
    first, second = np.flatnonzero((t < 3) & got), np.flatnonzero(piece == 1)
    assert off(first) < 0.03 and off(second) < 0.03
    out = est.window.flush()                                             # both pieces are there, in order
    assert np.all(np.diff([s for s, _ in out]) > 0) and out[0][0] == 0 and out[-1][0] == t[-1]


# ---------------------------------------------------------------- the start at rest

def still(move=lambda uv, s: uv, n=100, turn=np.zeros(3), push=np.zeros(3)):
    """Eleven keyframes in 1 s, points spread over the image and moved by move(uv, s), 0.1 px of noise; the IMU of a body tilted by (0.1, -0.2, 0) rad with
    gyro bias BG, whose rate changes by turn and whose acceleration by push in the second half."""
    rng = np.random.default_rng(8)
    uv = rng.uniform([0, 0], SIZE, (n, 2))
    tracks = [(s, np.arange(n), np.c_[move(uv, s) + rng.normal(0, 0.1, (n, 2)), np.full(n, np.nan)]) for s in np.linspace(0, 1, 11)]
    t = np.arange(201) / 200
    late = (t > 0.5)[:, None]
    up = rotvec_to_R([0.1, -0.2, 0]).T @ [0, 0, 10.21]                   # 0.4 m/s^2 longer than gravity
    return tracks, K, (t, BG + late * turn + rng.normal(0, 0.02, (201, 3)), up + late * push + rng.normal(0, 0.3, (201, 3)))


def test_a_body_at_rest_gives_its_tilt_and_biases():
    """The means of 201 samples: 0.02 / sqrt(201) = 0.0014 rad/s and 0.3 / sqrt(201) = 0.021 m/s^2, 0.12 deg; the bounds are four of these."""
    x = vio.init_at_rest(*still())
    R = rotvec_to_R([0.1, -0.2, 0])
    assert np.degrees(np.arccos(x.R[2] @ R[2])) < 0.5 and np.abs(x.bg - BG).max() < 0.0057
    assert x.ba @ x.R[2] == pytest.approx(0.4, abs=0.085) and np.linalg.norm(np.cross(x.ba, x.R[2])) < 1e-12
    assert not x.p.any() and not x.v.any()


@pytest.mark.parametrize("case", [
    dict(move=lambda uv, s: uv + [1.5 * s, 0]),                                                 # 5 mrad/s of turn, or 1.5 cm/s at 3 m
    dict(move=lambda uv, s: uv + [1.5 * np.sin(np.pi * s), 0]),                                 # back where it was at the end
    dict(move=lambda uv, s: uv + 0.004 * s * (uv - uv.mean(0)) @ [[0, 1], [-1, 0]]),            # 4 mrad about the optical axis, as on MH_01 at 20.5 s
    dict(turn=np.array([0.02, 0, 0])), dict(push=np.array([0, 0.6, 0])), dict(n=10)])           # a still view on a moving body; too few points
def test_what_is_not_rest_is_not_taken_for_it(case):
    assert vio.init_at_rest(*still(**case)) is None


def over_a_gap(imu, images, gap, spike=0.0, dark=None):
    """feed() with the IMU's samples in gap = (from, to) missing, the accelerometer's x off by spike m/s^2 in the sample on either side of it, and the
    images black within dark. An image that is refused gives nothing. Returns the estimator and [(t, state or None, health)]."""
    t, gyro, acc = imu[0], imu[1], imu[2].copy()
    if gap:
        acc[[np.flatnonzero(t < gap[0])[-1], np.flatnonzero(t >= gap[1])[0]], 0] += spike
        keep = (t < gap[0]) | (t >= gap[1])
        t, gyro, acc = t[keep], gyro[keep], acc[keep]
    est, k, out = vio.StereoInertial(CAMS), 0, []
    for s, L, R in images:
        while k < len(t) and (k == 0 or t[k - 1] < s - 1e-9):
            est.imu(t[k], gyro[k], acc[k])
            k += 1
        if dark and dark[0] <= s < dark[1]:
            L, R = np.zeros_like(L), np.zeros_like(R)
        try:
            out.append((s, est.images(s, L, R), est.health()))
        except ValueError:
            pass
    return est, out


@pytest.mark.filterwarnings("ignore:IMU")
def test_what_bridges_a_gap_in_the_imu_is_not_trusted(stood):
    """The two samples around a gap of 0.2 s are 10 m/s^2 off, so the bridge between them is wrong by as much, while the images go on."""
    imu, images = stood
    (est, x), (_, y) = over_a_gap(imu, images, (2.4, 2.6), spike=10.0), over_a_gap(imu, images, None)
    whole = {s: a for s, a, _ in y}
    assert max(np.linalg.norm(a.p - whole[s].p) for s, a, _ in x if a is not None) < 0.03 and len(est.pieces) == 1
    assert any("gap" in h.why for _, _, h in x)


@pytest.mark.filterwarnings("ignore:IMU", "ignore:fewer than 15 tracks")
def test_a_gap_in_the_imu_while_nothing_is_tracked_ends_the_piece():
    """Black images around a gap of 0.5 s: nothing says how far the body moved, so what follows is a new piece and no state of the old one."""
    imu, images = fly(1.3, seconds=7.0)
    with pytest.warns(RuntimeWarning, match="had a gap: given up"):
        est, x = over_a_gap(imu, images, (2.4, 2.9), dark=(2.4, 3.0))
    assert len(est.pieces) == 2 and all(a is None or a.piece == 1 for s, a, _ in x if s > 3.6)
    assert x[-1][1] is not None and not x[-1][1].lost
