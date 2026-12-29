"""What the time, pose and scoring primitives accept, and what they refuse aloud. Every expected number is counted by hand, or taken from SciPy."""
import copy
import pickle

import numpy as np
import pytest
from scipy.stats import mannwhitneyu

from slamfoundry import compare
from slamfoundry.core import time as tm
from slamfoundry.core.frames import StaleDataError, TransformBuffer, interpolate_poses
from slamfoundry.core.types import Measurement, Trajectory
from slamfoundry.evaluation import eval as ev
from slamfoundry.sensors import camera

TOP = 2**63 - 1


def line(n=1200, step=0.05, **names):
    """n poses along x at 10 m/s, `step` seconds apart."""
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 3] = 10 * step * np.arange(n)
    T[:, 1, 3] = np.sin(step * np.arange(n))
    return Trajectory(np.rint(np.arange(n) * step * 1e9).astype(np.int64), T, **names)


# ---------- compare ----------

def test_a_sparse_run_is_said_to_be_scored_at_other_moments():
    """60 s at 20 Hz are 1200 samples. One pose per second is 60 of them, and a pose in every second: coverage in time is 100 %."""
    ref = line()
    dense, sparse = ref, ref[::20]
    e, share, why = compare.score(ref, sparse)
    assert len(sparse) == 60 and share == 1 and not why and e < 1e-9
    r = compare.compare({"s": [dense]}, {"s": [sparse]}, {"s": ref})
    assert any("1200" in n and "60" in n and "same moments" in n for n in r.notes), r.notes
    nearly = ref[np.flatnonzero(np.arange(1200) % 20)]                          # one pose in twenty missing
    for other, said in ((dense, False), (nearly, False), (ref[::2], True)):     # as many, nearly as many, half as many
        assert any("same moments" in n for n in compare.compare({"s": [dense]}, {"s": [other]}, {"s": ref}).notes) == said


def test_two_names_for_the_moving_frame_are_said():
    ref, cam, lidar = line(child="cam0"), line(child="cam0"), line(child="velo")
    with pytest.warns(UserWarning, match="cam0.*velo"):
        compare.score(ref, lidar)
    r = compare.compare({"s": [cam]}, {"s": [lidar]}, {"s": ref})
    said = [n for n in r.notes if "frame" in n]
    assert len(said) == 1 and said[0].startswith("B, s") and "velo" in said[0] and "cam0" in said[0]


def test_a_name_that_no_file_gave_is_not_checked():
    """"world" and "body" are what a reader writes when the file names no frame."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compare.score(line(), line(child="velo"))
        compare.score(line(child="cam0"), line(), align="none")


def test_an_error_of_zero_is_an_error():
    a, b = [0.0] * 5, [1.0, 2.0, 3.0, 4.0, 5.0]
    r = compare.judge({"s": a}, {"s": b})
    assert r.answer == "A" and r.p == pytest.approx(mannwhitneyu(a, b, method="exact").pvalue) == pytest.approx(2 / 252)
    assert np.isnan(r.ratio) and "0" in r.why and "nan" not in str(r)
    r = compare.judge({"s": a}, {"s": a})
    assert r.answer == "cannot tell" and r.p == 1 and r.ratio == 1
    r = compare.judge({f"s{k}": [0.0] for k in range(6)}, {f"s{k}": [k + 1.0] for k in range(6)})         # one run each, signed ranks
    assert r.answer == "A" and r.p == pytest.approx(2 / 64)
    r = compare.judge({"zero": [0.0] * 5, "s": [1.0] * 5}, {"zero": [1.0] * 5, "s": [2.0] * 5})
    assert r.ratio == pytest.approx(0.5) and "the difference in per cent is from the others" in r.why      # the one sequence that has a ratio


# ---------- a trajectory and a buffer keep what they checked ----------

def test_a_trajectory_cannot_be_changed_from_outside():
    stamps, T = np.arange(3, dtype=np.int64), np.tile(np.eye(4), (3, 1, 1))
    tr = Trajectory(stamps, T)
    stamps[0], T[0] = 99, np.nan
    assert tr.stamps[0] == 0 and np.array_equal(tr.T[0], np.eye(4))
    for x in (tr.stamps, tr.T, tr[1:].T):
        with pytest.raises(ValueError, match="read-only"):
            x[0] = 0


def test_a_trajectory_cannot_be_made_writeable_again():
    tr = Trajectory(np.arange(3, dtype=np.int64), np.tile(np.eye(4), (3, 1, 1)))
    for t in (tr, tr[1:], copy.deepcopy(tr), pickle.loads(pickle.dumps(tr))):
        for x in (t.stamps, t.T, t.T.base, t.T[0]):
            if isinstance(x, np.ndarray):
                with pytest.raises(ValueError):
                    x.setflags(write=True)
        assert t.T.flags.aligned and np.array_equal(t.T[0], np.eye(4)) and t.child == "body"


def test_a_buffer_cannot_be_changed_from_outside():
    T, S = np.tile(np.eye(4), (2, 1, 1)), np.eye(4)
    tf = TransformBuffer()
    tf.set_dynamic("world", "body", np.array([0, 10]), T)
    tf.set_static("body", "cam", S)
    T[:], S[:] = np.nan, np.nan
    assert np.array_equal(tf.lookup("world", "cam", 0), np.eye(4))


# ---------- integer nanoseconds ----------

@pytest.mark.parametrize("stamps, offset", [([TOP], 1), ([-TOP - 1], -1), ([0, TOP - 5], 6)])
def test_a_shift_that_leaves_int64_is_refused(stamps, offset):
    with pytest.raises(OverflowError):
        tm.shift(np.array(stamps, np.int64), offset)


def test_shift_up_to_the_ends_and_seconds_from_there():
    assert tm.shift(np.array([TOP - 1]), 1)[0] == TOP and tm.shift(-TOP, -1) == -TOP - 1
    with pytest.raises(OverflowError):
        tm.to_sec(np.array([TOP]), -1)


def test_an_offset_that_carries_a_trajectory_out_of_int64_is_refused():
    T = np.tile(np.eye(4), (2, 1, 1))
    end = Trajectory(np.array([TOP - 10**9, TOP - 5 * 10**8]), T)
    with pytest.raises(OverflowError):
        ev.associate(end, end, 0.01, 2.0)


def test_what_is_no_integer_nanosecond_is_refused():
    tf = TransformBuffer()
    tf.add("world", "body", 0, np.eye(4))
    for bad in (1.5e9 + 0.7, np.float64(10), "10"):
        for call in (lambda: tf.add("world", "body", bad, np.eye(4)), lambda: tf.add("world", "other", bad, np.eye(4)),
                     lambda: tm.shift(np.array([0]), bad), lambda: tm.shift(np.array([bad]), 0), lambda: tm.to_sec(np.array([bad])),
                     lambda: tf.lookup_latest("world", "body", bad, 10**9), lambda: Measurement("c", bad, "c", None)):
            with pytest.raises(TypeError):
                call()
    assert tf.latest_stamp("world", "body") == 0 and tf.frames() == {"world", "body"}


@pytest.mark.parametrize("bad", [2**63, -2**63 - 1, np.uint64(2**63 + 5)])
def test_stamps_outside_int64_are_refused(bad):
    tf = TransformBuffer()
    tf.add("world", "body", 0, np.eye(4))
    for call in (lambda: Measurement("c", bad, "c", None), lambda: tf.add("world", "body", bad, np.eye(4))):
        with pytest.raises(OverflowError):
            call()
    if isinstance(bad, np.uint64):                          # as a signed number it is negative, and nothing would say so
        with pytest.raises(OverflowError):
            Trajectory(np.array([bad], np.uint64), np.eye(4)[None])
        with pytest.raises(OverflowError):
            interpolate_poses(np.array([0, 10]), np.tile(np.eye(4), (2, 1, 1)), np.array([bad]), extrapolate="hold")


def test_seconds_as_text_that_int64_does_not_hold():
    assert tm.parse_sec("9223372036.854775807") == TOP
    for text in ("9223372036.854775808", "1403636579000000000", ["0.1", "-1e30"]):            # the second is nanoseconds already
        with pytest.raises(OverflowError):
            tm.parse_sec(text)


def test_stamps_that_fall_by_more_than_int64_holds():
    with pytest.raises(ValueError):
        Trajectory(np.array([9 * 10**18, -9 * 10**18]), np.tile(np.eye(4), (2, 1, 1)))


# ---------- lookups ----------

def test_a_stamp_of_a_sample_needs_no_interval():
    s = np.array([0, 10, 1000], np.int64)
    T = np.tile(np.eye(4), (3, 1, 1))
    T[:, 0, 3] = [1.0, 2.0, 3.0]
    assert np.array_equal(interpolate_poses(s, T, s, max_gap_ns=50), T)
    for q in (11, 999):
        with pytest.raises(StaleDataError):
            interpolate_poses(s, T, np.int64(q), max_gap_ns=50)


def test_latest_stamp_of_two_trees():
    tf = TransformBuffer()
    tf.add("world", "body", 0, np.eye(4))
    tf.add("map", "robot", 0, np.eye(4))
    for call in (lambda: tf.latest_stamp("world", "robot"), lambda: tf.lookup_latest("body", "map", 0, 1)):
        with pytest.raises(LookupError, match="different trees"):
            call()


# ---------- options and short inputs ----------

def test_kitti_score_of_a_path_shorter_than_every_segment():
    T = line(20).T                                                   # 9.5 m along x and a little across
    with pytest.raises(ValueError, match="100 m"):
        ev.kitti_score(T, T)
    assert ev.kitti_segment_errors(T, T).shape == (0, 4)


def test_a_frame_gap_below_one_is_refused():
    T = line(10).T
    for delta in (0, -1):
        with pytest.raises(ValueError, match="delta"):
            ev.rpe(T, T, delta)


def test_unknown_options_are_refused():
    T = line(10).T
    for mode in ("SE3", "sim(3)", "", None):
        with pytest.raises(ValueError, match="se3"):
            ev.align(T, T, mode)
    tf = TransformBuffer()
    tf.set_static("body", "cam", np.eye(4))
    with pytest.raises(ValueError, match="hold"):
        tf.lookup("body", "cam", extrapolate="clamp")


X = np.array([[0.3, -0.2, 2.0], [-0.5, 0.4, 1.5]])
K = np.array([[400.0, 0, 320], [0, 400, 240], [0, 0, 1]])
D = [-0.28, 0.07, 2e-4, 2e-5]


def test_the_names_of_the_lens_model_that_datasets_use():
    """EuRoC's sensor.yaml says radial-tangential and ROS plumb_bob for the model that is radtan here."""
    xn = X[:, :2] / X[:, 2:]
    for name in ("radial-tangential", "plumb_bob"):
        assert np.array_equal(camera.distort(xn, D, name), camera.distort(xn, D))
        assert np.array_equal(camera.project(X, K, D, name), camera.project(X, K, D))
        assert np.array_equal(camera.project_jacobian(X, K, D, name), camera.project_jacobian(X, K, D))


@pytest.mark.parametrize("name", ["pinhole", "rational_polynomial", "Equidistant", "fov"])
def test_an_unknown_lens_model_is_refused(name):
    uv = camera.project(X, K, D)
    for call in (lambda: camera.distort(X[:, :2], D, name), lambda: camera.project(X, K, D, name), lambda: camera.project_jacobian(X, K, D, name),
                 lambda: camera.undistort(X[:, :2], D, name), lambda: camera.unproject(uv, K, D, name)):
        with pytest.raises(ValueError, match="radtan"):
            call()


def test_coefficients_that_radtan_has_no_place_for_are_refused():
    xn = X[:, :2] / X[:, 2:]
    assert np.array_equal(camera.distort(xn, D + [0, 0, 0, 0]), camera.distort(xn, D))
    with pytest.raises(ValueError, match="5"):
        camera.distort(xn, D + [0, 0.1, 0, 0])


def test_times_of_points_need_an_integer_stamp():
    from slamfoundry.io import bag
    p = np.array([(0,), (50_000_000,)], dtype=[("t", np.uint32)])
    assert bag.point_times(p, 1000).tolist() == [1000, 50_001_000]
    with pytest.raises(TypeError):
        bag.point_times(p, 1000.5)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_interpolation_takes_one_pose_per_stamp(n):
    """With more poses than stamps the first ones were used and the rest dropped without a word."""
    with pytest.raises(ValueError, match="poses"):
        interpolate_poses(np.array([0, 10, 20])[:max(1, min(n, 3) - 1)], np.tile(np.eye(4), (n + 1, 1, 1)), np.array([0]))
