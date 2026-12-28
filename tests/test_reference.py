"""slamfoundry.reference on made-up recordings with a known clock, rotation, scale and stretch."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot, Slerp
from slamfoundry import reference

X = Rot.from_rotvec([0.4, -0.7, 1.1])                    # R_sensor_ref
CLOCK = 0.037


@pytest.fixture(scope="module")
def flight():
    """40 s of turning about all axes: stamps and rates of a gyroscope at 200 Hz with a bias, and orientations of a reference at 100 Hz whose stamps are late by CLOCK."""
    rng, t = np.random.default_rng(0), np.arange(0, 40, 0.005)
    rate = lambda t: np.stack([0.8 * np.sin(1.3 * t), 0.6 * np.sin(0.9 * t + 1), 0.7 * np.cos(1.7 * t)], -1)
    R = [Rot.identity()]
    for w in rate(t[:-1] + 0.0025) * 0.005:
        R.append(R[-1] * Rot.from_rotvec(w))
    s = np.arange(0.1, 39.8, 0.01)
    body = Slerp(t, Rot.concatenate(R))(s)
    seen = body * X * Rot.from_rotvec(rng.normal(0, 0.002, (len(s), 3)))
    return s + CLOCK, seen.as_matrix(), t, rate(t) + [0.02, -0.01, 0.03] + rng.normal(0, 0.01, (len(t), 3))


@pytest.fixture(scope="module")
def drive():
    """60 s of a car on a winding, hilly road at 10 Hz: its poses, and those of a sensor 1.2 m ahead whose axes are turned by X."""
    t = np.arange(0, 60, 0.1)
    R = Rot.from_euler("ZYX", np.stack([0.9 * np.sin(0.5 * t), 0.05 * np.sin(0.8 * t), 0.02 * np.sin(1.1 * t)], -1))
    p = np.cumsum(R.apply([0.9, 0, 0]), 0)
    A, B = np.tile(np.eye(4), (2, len(t), 1, 1))
    A[:, :3, :3], A[:, :3, 3] = R.as_matrix(), p
    B[:, :3, :3], B[:, :3, 3] = (R * X.inv()).as_matrix(), p + R.apply([1.2, 0, 0])
    B[:, :3, 3] += np.random.default_rng(1).normal(0, 0.005, (len(t), 3))
    return t, A, B


def test_gyro_finds_clock_and_rotation(flight):
    r = reference.against_gyro(*flight)
    assert abs(r.clock - CLOCK) < 4 * r.clock_sigma < 0.004
    assert r.off_sigma.min() >= reference.UNSEEN
    assert (Rot.from_matrix(r.rotation) * X.inv()).magnitude() < np.radians(0.2)
    assert len(r.faults) == 2 and "late" in r.faults[0] and not r.unknown


def test_what_was_stated_is_no_fault(flight):
    r = reference.against_gyro(*flight, X.as_matrix(), CLOCK)
    assert not r.faults and not r.unknown and "no fault found" in str(r)


def test_an_early_reference_is_called_early(flight):
    t, *rest = flight
    r = reference.against_gyro(t - 0.1, *rest, X.as_matrix())
    assert abs(r.clock - (CLOCK - 0.1)) < 0.002 and "early" in r.faults[0]


def test_a_reference_that_turns_too_far(flight):
    t, R, ti, w = flight
    r = reference.against_gyro(t, R, ti, w / 1.05, X.as_matrix(), CLOCK)
    assert abs(r.ratio - 1.05) < 0.005 and len(r.faults) == 1 and "times as far" in r.faults[0]


def test_what_it_shows_is_never_below_what_it_reports(flight):
    r = reference.against_gyro(*flight)
    assert all(s >= least for s, least in zip(r.shows, reference.LEAST))


def test_poses_agree(drive):
    t, A, B = drive
    r = reference.against_poses(t, A, t, B, X.as_matrix())
    assert not r.faults and abs(r.ratio - 1) < 0.005 and np.linalg.norm(r.off) < np.radians(0.5)


def test_a_stretch_that_is_too_long_is_named(drive):
    t, A, B = drive
    A = A.copy()
    A[1:, :3, 3] = A[0, :3, 3] + np.cumsum(np.diff(A[:, :3, 3], axis=0) * np.where((t[1:] > 20) & (t[1:] < 23), 1.2, 1)[:, None], 0)
    r = reference.against_poses(t, A, t, B, X.as_matrix())
    assert len(r.stretches) == 1
    a, b, ours, theirs = r.stretches[0]
    assert abs(a - 20) < 0.5 and abs(b - 23) < 0.5 and abs(ours / theirs - 1.2) < 0.03


def test_unknown_scale_and_exact_copy(drive):
    t, A, B = drive
    C = B.copy()
    C[:, :3, 3] /= 3
    assert abs(reference.against_poses(t, A, t, C, X.as_matrix()).ratio - 3) < 0.03
    assert not reference.against_poses(t, A, t, A).faults


@pytest.mark.parametrize("case", ["still", "apart", "short", "straight"])
def test_it_says_when_it_cannot_tell(case, flight, drive):
    t, R, ti, w = flight
    if case == "still":
        r = reference.against_gyro(t, np.tile(np.eye(3), (len(t), 1, 1)), ti, 0 * w)
    elif case == "apart":
        r = reference.against_gyro(t + 500, R, ti, w)
    elif case == "short":
        r = reference.against_gyro(t[:200], R[:200], ti, w)
    else:
        T = np.tile(np.eye(4), (600, 1, 1))
        T[:, 0, 3] = np.arange(600)
        r = reference.against_poses(drive[0], T, drive[0], T)
    assert r.unknown and not r.faults and "no fault" not in str(r)


def test_bad_input(flight):
    t, R, ti, w = flight
    for bad in ((t[::-1], R, ti, w), (t[:-1], R, ti, w), (t, R, ti, np.where(w > 0.5, np.nan, w)), (t, R, np.zeros(len(ti)), w)):
        with pytest.raises(ValueError):
            reference.against_gyro(*bad)


def test_two_stretches_with_frames_a_little_apart_are_no_contradiction(flight):
    """What EuRoC shows: the frame moves by 0.1 deg from one stretch to the next, and each stretch alone looks far more certain than that."""
    t, R, ti, w = flight
    late = t > 20
    R = np.where(late[:, None, None], R @ Rot.from_rotvec([0, 0, np.radians(0.2)]).as_matrix(), R)
    a, b = (reference.against_gyro(t[k], R[k], ti, w, X.as_matrix(), CLOCK) for k in (~late, late))
    apart, sigma = np.linalg.norm(a.off - b.off), np.hypot(a.off_sigma, b.off_sigma).max()
    assert np.radians(0.1) < apart < 3 * sigma


def test_a_reference_of_a_part_of_the_recording(flight):
    """Motion capture often covers only a part: the rest of the gyroscope's recording must not stand in the way."""
    t, R, ti, w = flight
    k = t < 8
    long = np.concatenate([w, *[np.roll(w, 997 * i, 0) * 1.5 for i in range(1, 6)]])
    r = reference.against_gyro(t[k], R[k], np.arange(len(long)) * 0.005, long, X.as_matrix(), CLOCK)
    assert not r.unknown and not r.faults and abs(r.clock - CLOCK) < 0.002
