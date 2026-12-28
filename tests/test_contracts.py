"""What the time, pose and scoring primitives accept, and what they refuse aloud. Every expected number is counted by hand, or taken from SciPy."""
import numpy as np
import pytest

from slamfoundry.core import time as tm
from slamfoundry.core.frames import StaleDataError, TransformBuffer, interpolate_poses
from slamfoundry.core.types import Measurement, Trajectory

TOP = 2**63 - 1


def line(n=1200, step=0.05, **names):
    """n poses along x at 10 m/s, `step` seconds apart."""
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 3] = 10 * step * np.arange(n)
    T[:, 1, 3] = np.sin(step * np.arange(n))
    return Trajectory(np.rint(np.arange(n) * step * 1e9).astype(np.int64), T, **names)


# ---------- a trajectory and a buffer keep what they checked ----------

def test_a_trajectory_cannot_be_changed_from_outside():
    stamps, T = np.arange(3, dtype=np.int64), np.tile(np.eye(4), (3, 1, 1))
    tr = Trajectory(stamps, T)
    stamps[0], T[0] = 99, np.nan
    assert tr.stamps[0] == 0 and np.array_equal(tr.T[0], np.eye(4))
    for x in (tr.stamps, tr.T, tr[1:].T):
        with pytest.raises(ValueError, match="read-only"):
            x[0] = 0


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


def test_times_of_points_need_an_integer_stamp():
    from slamfoundry.io import bag
    p = np.array([(0,), (50_000_000,)], dtype=[("t", np.uint32)])
    assert bag.point_times(p, 1000).tolist() == [1000, 50_001_000]
    with pytest.raises(TypeError):
        bag.point_times(p, 1000.5)
