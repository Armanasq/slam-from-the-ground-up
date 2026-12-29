"""Chapter 02 checks. Known answers: the worked example in Umeyama (1991, section III), brute-force search,
and evo, a scorer written independently of slamfoundry."""
import copy
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from slamfoundry import eval as ev, pose, score
from slamfoundry.types import Trajectory

rng = np.random.default_rng(4)


def test_umeyama_paper_example():
    # Umeyama 1991, Fig. 1 and eq. (64): X = a, b, c; Y = A, B, C
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    Y = np.array([[0.0, 0.0], [-1.0, 0.0], [0.0, 2.0]])
    c, R, t = ev.umeyama(X, Y)
    assert np.allclose(R, [[0.832, 0.555], [-0.555, 0.832]], atol=1e-3)
    assert np.allclose(t, [-0.800, 0.400], atol=1e-3) and abs(c - 0.721) < 1e-3
    e2 = ((Y - (c * X @ R.T + t)) ** 2).sum(1).mean()
    assert abs(e2 - 0.533) < 1e-3
    assert np.linalg.det(R) > 0          # a reflection fits exactly here; the paper's point is to refuse it


def test_umeyama_recovers_sim3():
    X = rng.normal(size=(100, 3)) * 10
    R0 = Rotation.random(random_state=5).as_matrix()
    c, R, t = ev.umeyama(X, 0.3 * X @ R0.T + [1, 2, 3])
    assert np.isclose(c, 0.3) and np.allclose(R, R0) and np.allclose(t, [1, 2, 3])


def test_yaw_align_matches_brute_force():
    X = rng.normal(size=(200, 3)) * 5
    th0 = 1.1
    Rz = pose.euler_zyx_to_R(th0, 0, 0)
    Y = X @ Rz.T + [3, -1, 0.5] + rng.normal(scale=0.1, size=X.shape)
    _, R, t = ev.yaw_align(X, Y)
    grid = np.linspace(-np.pi, np.pi, 20001)
    cost = [(((Y - Y.mean(0)) - (X - X.mean(0)) @ pose.euler_zyx_to_R(g, 0, 0).T) ** 2).sum() for g in grid]
    assert abs(np.arctan2(R[1, 0], R[0, 0]) - grid[int(np.argmin(cost))]) < 2 * (grid[1] - grid[0])


def test_associate_with_offset():
    t_ref = np.arange(0, 10, 0.01)
    t_est = np.arange(0, 10, 0.05) + 0.2 + 1e-4
    i, j = ev.associate(t_ref, t_est, max_dt=0.003, offset=-0.2)
    assert len(i) == len(t_est) == 200                       # every estimate lands 0.1 ms from a reference sample
    assert np.allclose(t_ref[i], np.arange(0, 10, 0.05), atol=1e-9)
    assert len(ev.associate(t_ref, t_est, max_dt=0.003)[0]) < 200   # without the offset, matches are wrong ones


def _best_by_hand(t_ref, t_est, max_dt, free, lost):
    """(most pairs, least sum of |dt|) over every way of pairing the estimates `lost` with the reference times `free`."""
    def go(k, used):
        if k == len(lost):
            return 0, 0
        out = [go(k + 1, used)]
        for r in free:
            if r not in used and abs(t_ref[r] - t_est[lost[k]]) <= max_dt:
                n, d = go(k + 1, used | {r})
                out.append((n + 1, d - abs(int(t_ref[r] - t_est[lost[k]]))))
        return max(out)
    return go(0, frozenset())


@pytest.mark.filterwarnings("ignore:no pair of times matches")
def test_associate_gives_an_estimate_that_loses_its_nearest_another_time():
    """By hand: the estimates at 4 and 5 both have the reference at 0 nearest, and the one at 5 can have the one at 10, which nobody else wants.
    Then every way of pairing the losers, on small made-up times where many compete."""
    i, j = ev.associate(np.array([0.0, 10.0]), np.array([4.0, 5.0]), 6.0)
    assert i.tolist() == [0, 1] and j.tolist() == [0, 1]
    draw = np.random.default_rng(12)
    gained = 0
    for _ in range(600):
        t_ref = np.unique(draw.integers(0, 40, draw.integers(2, 8)))
        t_est = np.sort(draw.integers(0, 40, draw.integers(1, 8)))
        max_dt = int(draw.integers(0, 25))
        if len(t_ref) < 2:
            continue
        i, j = ev.associate(t_ref, t_est, max_dt)
        assert len(set(i)) == len(i) == len(set(j)) == len(j) and (np.diff(i) > 0).all()
        assert (np.abs(t_ref[i] - t_est[j]) <= max_dt).all()
        near = np.abs(t_ref[None] - t_est[:, None]).argmin(1)                    # of equals the first
        ok = np.flatnonzero(np.abs(t_ref[near] - t_est) <= max_dt)
        first = {}                                                               # the nearest rule, as it was
        for k in sorted(ok, key=lambda k: (abs(t_ref[near[k]] - t_est[k]), k)):
            first.setdefault(int(near[k]), int(k))
        pairs = dict(zip(i.tolist(), j.tolist()))
        assert all(pairs[r] == k for r, k in first.items())
        free = [r for r in range(len(t_ref)) if r not in {int(near[k]) for k in ok}]
        lost = [k for k in ok if k not in first.values()]
        added = {r: k for r, k in pairs.items() if r not in first}
        assert set(added) <= set(free) and set(added.values()) <= set(lost)
        assert (len(added), -sum(abs(int(t_ref[r] - t_est[k])) for r, k in added.items())) == _best_by_hand(t_ref, t_est, max_dt, free, lost)
        gained += bool(added)
    assert gained > 50


def test_associate_does_not_move_a_whole_run_for_one_pose_too_many():
    """The estimate's stamps are 30 ms late and max_dt is above the reference's step of 50 ms: the last two compete for the last reference time.
    One pair more could be had by giving every estimate the time before its nearest."""
    t_ref = 50 * np.arange(100)
    i, j = ev.associate(t_ref, t_ref + 30, 50)
    assert i.tolist() == list(range(1, 100)) and j.tolist() == list(range(99))


def _noisy_traj(n=500):
    T = np.tile(np.eye(4), (n, 1, 1))
    for k in range(1, n):
        step = pose.make_T(pose.rotvec_to_R(rng.normal(scale=0.02, size=3)), [1.0, 0, 0] + rng.normal(scale=0.05, size=3))
        T[k] = T[k - 1] @ step
    E = T.copy()
    for k in range(1, n):
        E[k] = E[k - 1] @ (pose.inv_T(T[k - 1]) @ T[k]) @ pose.make_T(pose.rotvec_to_R(rng.normal(scale=0.003, size=3)),
                                                                       rng.normal(scale=0.02, size=3))
    return T, E


def test_ate_and_rpe_against_evo():
    from evo.core.trajectory import PoseTrajectory3D
    from evo.core import metrics
    T, E = _noisy_traj()
    t = np.arange(len(T), dtype=float)
    ref, est = PoseTrajectory3D(poses_se3=list(T), timestamps=t), PoseTrajectory3D(poses_se3=list(E), timestamps=t)
    est_al = copy.deepcopy(est)
    est_al.align(ref)
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((ref, est_al))
    _, rmse = ev.ate(T, ev.align(T, E, "se3")[0])
    assert np.isclose(rmse, ape.get_statistic(metrics.StatisticsType.rmse), rtol=1e-9)

    et, er = ev.rpe(T, E, delta=5)
    for rel, mine in [(metrics.PoseRelation.translation_part, et), (metrics.PoseRelation.rotation_angle_rad, er)]:
        m = metrics.RPE(rel, delta=5, delta_unit=metrics.Unit.frames, all_pairs=True)
        m.process_data((ref, est))
        assert np.allclose(np.sort(m.error), np.sort(mine), atol=1e-9)


def test_associate_compares_the_integers_of_two_trajectories():
    """Every estimate is exactly 20 ms late and max_dt is 20 ms, so all 200 match. In seconds rounding loses some."""
    t = 1_403_715_523_912_143_104 + 50_000_001 * np.arange(200)
    a, b = (Trajectory(s, np.tile(np.eye(4), (200, 1, 1))) for s in (t, t + 20_000_000))
    assert np.array_equal(ev.associate(a, b, 0.02), [np.arange(200)] * 2)
    assert not len(ev.associate(a, b, 0.0199999)[0])
    assert len(ev.associate(a, b, 0.0, offset=-0.02)[0]) == 200
    with pytest.raises(TypeError, match="two trajectories or two arrays"):
        ev.associate(a, b.seconds(), 0.02)


def test_associate_stamps_at_the_two_ends_of_int64():
    lo, hi, s = -2**63, 2**63 - 1, 10**9
    run = lambda a, b: Trajectory(np.array([a, b]), np.stack([np.eye(4)] * 2))
    i, j = ev.associate(run(lo, hi), run(lo + 5, hi - 5), 1.0)
    assert list(i) == [0, 1] and list(j) == [0, 1]
    with pytest.warns(RuntimeWarning, match="one clock"):          # 2^64 ns apart, as an int64 difference 1 s
        assert not len(ev.associate(run(lo, lo + s), run(hi - s, hi), 10.0)[0])


def test_associate_says_when_the_clocks_or_the_units_differ():
    """Silent where nothing matches for another reason: between two samples, as in a scan over offsets, or whole numbers without tolerance."""
    t = 0.1 * np.arange(50)
    ns = 1_700_000_000_000_000_000 + 100_000_000 * np.arange(50)
    for ref, est, dt, says in ((t, t + 1e9, 0.02, "one clock"), (ns, ns + 1000, 0.01, "nanoseconds and seconds")):
        with pytest.warns(RuntimeWarning, match=says):
            assert not len(ev.associate(ref, est, dt)[0])
    assert not len(ev.associate(t, t + 0.05, 0.02)[0]) and not len(ev.associate(ns, ns + 1000, 0)[0])
    assert len(ev.associate(np.arange(5), np.arange(5), 0.01)[0]) == 5


@pytest.mark.parametrize("n, m", [(5, 1), (1, 5), (5, 4)])
def test_poses_are_paired_one_to_one(n, m):
    """One pose against five was broadcast against all of them: five estimates that stand still would score the same."""
    T = np.tile(np.eye(4), (5, 1, 1))
    T[:, 0, 3] = np.arange(5.0)
    with pytest.raises(ValueError, match="paired one to one"):
        ev.ate(T[:n], T[:m])
    with pytest.raises(ValueError, match="paired one to one"):
        ev.rpe(T[:n], T[:m])


def test_kitti_score_equals_the_devkit_on_orb_slam3(tmp_path):
    """The devkit's own C++, built here, on ORB-SLAM3's stereo trajectory of KITTI 00: the means to the six decimals of its stats.txt."""
    dk, kitti, extra = (os.environ.get(k) for k in ("KITTI_DEVKIT", "SLAM_KITTI", "SLAM_EXTRA"))
    ref = Path(kitti or "") / "00/poses.txt"
    est = Path(extra or "") / "orbslam3_runs/ch16/kitti_stereo_lc/run_01/CameraTrajectory.txt"
    if not (dk and kitti and extra and ref.exists() and est.exists() and shutil.which("g++")):
        pytest.skip("needs KITTI_DEVKIT, SLAM_KITTI, SLAM_EXTRA and g++")
    driver = Path(__file__).parents[1] / "tools/kitti_devkit/driver.cpp"
    subprocess.run(["g++", "-O2", "-w", f"-I{dk}", "-o", str(tmp_path / "eval"), str(driver), f"{dk}/matrix.cpp"], check=True)
    out = subprocess.run([str(tmp_path / "eval"), str(ref), str(est), str(tmp_path / "err.txt")], check=True, capture_output=True, text=True).stdout
    r = score.score(score.kitti_file(ref), score.kitti_file(est))
    assert r.segments == int(out.split()[0])
    assert f"{r.kitti[0] / 100:f}" == f"{float(out.split('mean t_err')[1].split(',')[0]):f}"
    assert f"{np.radians(r.kitti[1]) / 100:f}" == f"{float(out.split('mean r_err')[1]):f}"
