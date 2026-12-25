"""slamfoundry.repro against answers worked out by hand: a quaternion whose matrix is known, a trajectory moved by a
known transform, and the verdict rule on cases small enough to check by eye."""
import numpy as np
import pytest
from slamfoundry import repro, pose


def test_reader_quaternion_order_and_units(tmp_path):
    # 90 deg about z, written scalar-last as ORB-SLAM3 does: (qx, qy, qz, qw) = (0, 0, sin 45, cos 45)
    s = np.sqrt(0.5)
    f = tmp_path / "f.txt"
    f.write_text(f"1413393212255760384.000000 1.0 2.0 3.0 0 0 {s} {s}\n")
    t, T = repro.read_orbslam3_euroc(f)
    assert abs(t[0] - 1413393212.255760384) < 1e-6
    np.testing.assert_allclose(T[0, :3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
    np.testing.assert_allclose(T[0, :3, 3], [1, 2, 3])


def test_score_recovers_a_known_motion():
    n = 2000
    t_gt = 100.0 + 0.005 * np.arange(n)                      # 200 Hz, like EuRoC's ground truth
    T_gt = np.tile(np.eye(4), (n, 1, 1))
    T_gt[:, :3, 3] = np.c_[np.cos(t_gt), np.sin(2 * t_gt), 0.1 * t_gt]
    T_gt[:, :3, :3] = [pose.rotvec_to_R([0, 0, a]) for a in t_gt]
    keep = np.arange(0, n, 10)                                # 20 Hz estimate on the same clock
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = pose.rotvec_to_R([0.2, -0.1, 0.7]), [3.0, -1.0, 0.5]
    T_est = M @ T_gt[keep]
    T_est[:, :3, 3] *= 0.5                                    # and at half scale
    r = repro.score(t_gt, T_gt, t_gt[keep], T_est, mode="sim3")
    assert r["pairs"] == len(keep)
    assert r["ate"] < 1e-9 and abs(r["scale"] - 2.0) < 1e-9
    assert repro.score(t_gt, T_gt, t_gt[keep], T_est, mode="se3")["ate"] > 0.1


def test_verdict_rule():
    v = repro.verdict(0.030, [0.025, 0.028, 0.031, 0.035, 0.040])
    assert v["inside"] and v["close"] and v["reproduced"] and v["median"] == 0.031
    v = repro.verdict(0.014, [0.016, 0.017, 0.018, 0.019, 0.020])       # all above the paper, median within 1.5x
    assert not v["inside"] and v["close"] and not v["reproduced"]
    v = repro.verdict(0.030, [0.02, 0.03, np.inf, np.inf, np.inf])      # most runs failed: median infinite
    assert v["inside"] and not v["close"] and not v["reproduced"]


def test_compare_has_three_answers():
    """Runs without scatter leave no doubt; three scattered runs leave a lot: their interval by hand is 0.635 to 1.574 (chapter 35, three_answers.py)."""
    tight = np.array([0.99, 1.0, 1.01, 0.995, 1.005])
    assert [repro.compare(30, 30 * q * tight)["answer"] for q in (1.0, 1.2, 1.6, 3.0)] == ["reproduced", "reproduced", "worse", "worse"]
    c = repro.compare(25, [20, 25, 30])
    assert c["answer"] == "cannot tell" and c["low"] < 0.637 and c["high"] > 1.570
    assert repro.compare(25, [20, 25, 30, np.inf, 24])["answer"] == "cannot tell" and repro.compare(25, [20, np.inf, np.inf])["answer"] == "worse"
    for bad in ([25, 30], [25, 30, np.nan], [25, 30, 0]):
        with pytest.raises(ValueError):
            repro.compare(25, bad)


def test_the_median_of_ten_normal_draws():
    assert abs(repro.median_variance(10) - 0.1383) < 0.001 and abs(repro.median_variance(3) - 0.4487) < 0.003      # from the order statistics
