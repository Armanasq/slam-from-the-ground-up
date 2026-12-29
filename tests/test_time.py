"""slamfoundry.core.time: exact stamps, and design row 1.3 (C.6).

Known answers: decimal digits written by hand; the float64 grid (2^-22 s at 1.4e9 s); the injected offset.
"""
import contextlib
import os
import warnings
from pathlib import Path
import numpy as np
import pytest
from slamfoundry.core import time as tm

EXTRA = Path(os.environ.get("SLAM_EXTRA", "/nonexistent")) / "euroc"


def test_parse_sec_is_exact_from_the_digits():
    assert tm.parse_sec("1305031102.175304") == 1305031102175304000           # TUM fr1, 6 decimals
    assert tm.parse_sec("1.036853e-01") == 103685300                          # KITTI times.txt notation
    assert tm.parse_sec("-0.5") == -500_000_000
    assert tm.parse_sec("0.0000000005") == 0 and tm.parse_sec("0.0000000015") == 2   # half to even below 1 ns
    assert tm.parse_sec(["1", "2.000000001"]).tolist() == [10**9, 2 * 10**9 + 1]
    # the same text through float64 seconds is wrong by up to 2^-23 s at this magnitude: why stamps are integers
    assert int(round(float("1305031102.175304") * 1e9)) != 1305031102175304000


def test_to_sec_with_an_epoch_keeps_full_precision_and_shift_is_exact():
    t = np.array([1403715273262142976, 1403715273262143232], np.int64)
    assert tm.to_sec(t, t[0])[1] == 256e-9                                    # exact: 256 ns is a float
    assert np.array_equal(tm.shift(t, -5_000_000), t - 5_000_000)
    assert np.array_equal(tm.shift(tm.shift(t, 5_000_000), -5_000_000), t)


@pytest.mark.skipif(not (EXTRA / "V2_01_easy/mav0/imu0/data.csv").exists(), reason="EuRoC V2_01_easy not fetched")
def test_the_docstring_numbers_on_euroc():
    """time.py states: EuRoC ns stamps are multiples of 256 (float-safe), and stamp * 1e-9 moves them by up to 205 ns
    (measured once on V2_01_easy imu0). Exact arithmetic with fractions is the independent answer."""
    from fractions import Fraction
    from slamfoundry.io import euroc
    t = np.array([m.stamp for m in euroc.imu("V2_01_easy", EXTRA)])
    assert np.all(t % 256 == 0)
    err = max(abs(Fraction(float(x) * 1e-9) - Fraction(int(x), 10**9)) for x in t[::50])
    assert 100e-9 < err <= 238e-9                     # below one float64 step at 1.4e9 s (2^-22 s), and not zero


HELD = EXTRA / "V1_03_difficult" / "mav0"


@pytest.mark.skipif(not (HELD / "cam0/data.csv").exists(), reason="held-out EuRoC V1_03_difficult not fetched yet")
def test_1_3_injected_offset_recovered_within_3_sigma():
    """Design row 1.3, as pre-registered: camera stamps of V1_03 shifted by an injected 5 ms (time.shift; the camera
    clock lags, so stamps are early), camera rotations at the true times from the TransformBuffer (ground truth
    world -> body, static body -> cam0), the ch21 estimator calib.calibrate_rotation; pass if |t_d - 5 ms| <= 3 sigma
    of its own reported sigma. Second method: calib.coarse_offset on a 0.5 ms grid.
    Known before this run (development data V2_01_easy, scratch scripts in the report): the pipeline is unbiased to
    0.05 us in an independent simulation, but the estimator's sigma is ~2.5x overconfident on real data (window scatter
    chi2/dof 6.4), so this check may fail for that reason; its result stands either way."""
    from slamfoundry.io import euroc
    from slamfoundry import calib
    tf = euroc.transforms("V1_03_difficult", EXTRA)
    gt = euroc.groundtruth("V1_03_difficult", EXTRA)
    imu = euroc.imu("V1_03_difficult", EXTRA)
    t_imu = np.array([m.stamp for m in imu])
    d = np.stack([m.data for m in imu])
    t_cam = np.array([m.stamp for m in euroc.camera("V1_03_difficult", "cam0", EXTRA)])
    t_cam = t_cam[(t_cam > gt.stamps[0] + 600_000_000) & (t_cam < gt.stamps[-1] - 600_000_000)]
    R_WC = tf.lookup("world", "cam0", t_cam)[:, :3, :3]
    stamped = tm.shift(t_cam, -5_000_000)
    epoch = t_imu[0]
    imu_s = (tm.to_sec(t_imu, epoch), d[:, :3], d[:, 3:])
    R_BC = euroc.extrinsics("V1_03_difficult", EXTRA)["cam0"][:3, :3]
    g, _ = calib.coarse_offset(tm.to_sec(stamped, epoch), R_WC, imu_s, np.arange(-0.02, 0.02, 0.0005))
    o = calib.calibrate_rotation(tm.to_sec(stamped, epoch), R_WC, imu_s, R_BC, td0=g)
    base = calib.calibrate_rotation(tm.to_sec(t_cam, epoch), R_WC, imu_s, R_BC)
    sd = float(np.sqrt(o["cov"][0, 0]))
    print(f"\n1.3 V1_03: t_d {o['td'] * 1e3:.4f} ms, sd {sd * 1e3:.4f} ms, error {(o['td'] - 0.005) / sd:+.1f} sd; "
          f"grid {g * 1e3:.1f} ms; unshifted {base['td'] * 1e3:.4f} ms; shift recovered as a difference "
          f"{(o['td'] - base['td']) * 1e3:.4f} ms")
    assert abs(o["td"] - 0.005) <= 3 * sd


def test_a_stamp_that_is_already_in_nanoseconds_is_refused():
    assert tm.to_ns(9.2e9) == 9_200_000_000_000_000_000                       # 2261, still an int64
    for bad in (1403636579763555584, [1.0, np.nan], np.inf, -1e10):
        with pytest.raises(ValueError, match="already"):
            tm.to_ns(bad)


@pytest.mark.parametrize("stamps, wrong", [
    (np.arange(5), True),                                              # whole seconds from zero
    (1_700_000_000 + np.arange(5), True),                              # Unix time in s, ms at 200 Hz, us at 200 Hz
    (1_700_000_000_000 + 5 * np.arange(5), True),
    (1_700_000_000_000_000 + 5000 * np.arange(5), True),
    (1_700_000_000_000_000_000 + 1_000_000 * np.arange(5), False),     # ns at 1 kHz, at 32 kHz, and from zero
    (1_700_000_000_000_000_000 + 31_250 * np.arange(5), False),
    (1_000_000 * np.arange(5), False),
    (np.array([1_700_000_000]), False)])                               # a single stamp says nothing
def test_stamps_in_another_unit_are_noticed_when_they_become_seconds(tmp_path, stamps, wrong):
    from slamfoundry import eval as ev
    from slamfoundry.io import tum
    from slamfoundry.types import Trajectory
    a = Trajectory(stamps, np.tile(np.eye(4), (len(stamps), 1, 1)))    # building it and interpolating need no unit
    a.at(stamps)
    for use in (a.seconds, lambda: ev.associate(a, a, 0.01), lambda: tum.write_trajectory(tmp_path / "t.txt", a)):
        with pytest.warns(RuntimeWarning, match="ns apart") if wrong else contextlib.nullcontext():
            use()


def test_how_far_apart_two_stamps_are_over_all_of_int64():
    lo, hi = -2**63, 2**63 - 1
    assert tm.apart(lo, hi) == tm.apart(hi, lo) == 2**64 - 1 and tm.apart(5, 5) == 0
    assert list(tm.apart(np.array([-3, 7, lo]), np.array([4, 2, 0]))) == [7, 5, 2**63]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                         # as an int64 difference the step is -2: "are they in s, ms or us?"
        tm.check_step(np.array([lo + 1, hi]))
