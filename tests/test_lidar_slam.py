"""Tests of slamfoundry.lidar_slam in a made-up town whose path is known: two rounds of a block, the second one with drift."""
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import warnings

import numpy as np
import pytest
from slamfoundry import lidar_slam, lie, lio, maps, registration, solve, tsdf
from slamfoundry.pose import inv_T, make_T, transform
from slamfoundry.types import Health

CFG = lidar_slam.Settings()


class Given:
    """An odometry that says what it is told."""

    def __init__(self, T):
        self.T, self.poses, self.lost = T, [], []

    def step(self, P):
        self.poses.append(self.T[len(self.poses)])
        self.lost.append(False)
        return self.poses[-1]


def pose(x, y, yaw):
    return make_T(lie.exp_so3([0.0, 0.0, yaw]), [x, y, 0.0])


def town(rng, n=40, half=70.0):
    """Points of houses (upright boxes) on both sides of a square street, and of the road 1.7 m under the sensor."""
    P = []
    for _ in range(n):
        c, s, h = rng.uniform(-half, half, 2), rng.uniform(3, 8, 2), rng.uniform(3, 9)
        if abs(max(abs(c)) - 40) < 9:                              # the street
            continue
        for a in (0, 1):
            for side in (-1, 1):
                m = int(12 * s[1 - a] * h)
                q = np.empty((m, 3))
                q[:, a], q[:, 1 - a], q[:, 2] = c[a] + side * s[a], c[1 - a] + rng.uniform(-1, 1, m) * s[1 - a], rng.uniform(-1.7, h, m)
                P.append(q)
    road = np.c_[rng.uniform(-half - 10, half + 10, (60000, 2)), np.full(60000, -1.7)]
    return np.concatenate(P + [road])


def scan(world, T, rng, reach=45.0):
    """A third of the points within reach, others every time, with 1 cm of noise."""
    P = world[np.linalg.norm(world[:, :2] - T[:2, 3], axis=1) < reach]
    P = P[rng.random(len(P)) < 1 / 3]
    return transform(inv_T(T), P) + rng.normal(0, 0.01, P.shape)


def block(step=2.0, a=40.0):
    """Once around the square of side 2a."""
    s = np.arange(-a, a, step)
    return ([pose(x, -a, 0.0) for x in s] + [pose(a, y, np.pi / 2) for y in s] + [pose(-x, a, np.pi) for x in s] + [pose(-a, -y, -np.pi / 2) for y in s])


@pytest.fixture(scope="module")
def rounds():
    rng = np.random.default_rng(3)
    world = town(rng)
    T = np.array(block() + block()[:30])
    D = lie.exp_se3([0.004, 0.002, 0.0, 0.0, 0.0, 0.0006])         # drift per scan: 2 mm to the side and 0.03 deg
    odo = [T[0]]
    for a, b in zip(T, T[1:]):
        odo.append(odo[-1] @ inv_T(a) @ b @ D)
    slam = lidar_slam.LidarSLAM(lidar_slam.Settings(gap=250.0), Given(np.array(odo)))      # no search in the first round, which would take 25 s
    for t in T:
        slam.step(scan(world, t, rng))
    return T, np.array(odo), slam


def off(T, X):
    E = inv_T(T) @ X
    return np.linalg.norm(E[:3, 3]), np.degrees(np.linalg.norm(lie.log_so3(E[:3, :3])))


def test_the_second_round_is_tied_to_the_first(rounds):
    T, odo, slam = rounds
    X, w = slam.solve()
    assert w.sum() >= 5
    for l in slam.loops:
        d, a = off(inv_T(T[slam.key[l.i]]) @ T[slam.key[l.j]], l.T)
        assert d < 0.1 and a < 0.3, (l.i, l.j, d, a)
    before, after = (np.linalg.norm(Y[-30:, :3, 3] - T[-30:, :3, 3], axis=1).max() for Y in (odo, slam.trajectory()))
    assert before > 2.0 and after < 0.3, (before, after)
    assert "loops kept" in str(slam)


def test_trajectory_has_every_scan_and_without_loops_is_the_odometry(rounds):
    T, odo, slam = rounds
    assert slam.trajectory().shape == T.shape
    fresh = lidar_slam.LidarSLAM(odometry=Given(odo))
    assert fresh.trajectory().shape == (0, 4, 4) and "0 loops" in str(fresh)
    rng = np.random.default_rng(0)
    for _ in range(20):
        fresh.step(scan(town(rng, 10), T[0], rng))
    assert not fresh.loops and np.allclose(fresh.trajectory(), odo[:20], atol=1e-9)


@pytest.mark.parametrize("turn", [90, -90, 180])
def test_a_place_seen_again_from_another_side(turn):
    # the sign of the angle from the Scan Context shows only here: at 0 and 180 deg both signs are right
    rng = np.random.default_rng(5)
    world = town(rng)
    out = [pose(x, -40.0, 0.0) for x in np.arange(-20, 21, 2.0)]
    away = [pose(500.0 + x, 0.0, 0.0) for x in np.arange(0, 80, 2.0)]                      # nothing to see
    back = [pose(x, -40.0, np.radians(turn)) for x in np.arange(-19, 20, 2.0)]
    T = np.array(out + away + back)
    slam = lidar_slam.LidarSLAM(odometry=Given(T))
    for t in T:
        P = scan(world, t, rng)
        slam.step(P if len(P) else np.array([[30.0, 0, 0], [0, 30.0, 0], [0, 0, 5.0]]))
    slam.solve()
    assert slam.loops, slam.refused
    for l in slam.loops:
        d, a = off(inv_T(T[slam.key[l.i]]) @ T[slam.key[l.j]], l.T)
        assert d < 0.1 and a < 0.3, (d, a)


@pytest.mark.parametrize("cut", ["all the way", "the second time", "the first time"])
def test_a_sensor_that_sees_half_round_finds_a_place_again(cut):
    """Out along a street, away, and the same way again. The scans hold only what lies in front, all of them or those of one of the two visits.
    Default settings."""
    rng = np.random.default_rng(5)
    world = town(rng)
    out = [pose(x, -40.0, 0.0) for x in np.arange(-20, 21, 2.0)]
    away = [pose(500.0 + x, 0.0, 0.0) for x in np.arange(0, 80, 2.0)]
    back = [pose(x, -40.0, 0.0) for x in np.arange(-19, 20, 2.0)]
    T = np.array(out + away + back)
    slam = lidar_slam.LidarSLAM(odometry=Given(T))
    for k, t in enumerate(T):
        P = scan(world, t, rng)
        P = P if len(P) else np.array([[30.0, 0, 0], [0, 30.0, 0], [0, 0, 5.0]])
        now = cut == "all the way" or (k >= len(out) + len(away) if cut == "the second time" else k < len(out))
        slam.step(P[P[:, 0] >= 0] if now else P)
    slam.solve()
    assert slam.loops, slam.refused
    for l in slam.loops:
        d, a = off(inv_T(T[slam.key[l.i]]) @ T[slam.key[l.j]], l.T)
        assert d < 0.1 and a < 0.3, (d, a)


def test_one_scan_that_lacks_sectors_does_not_make_the_sensor_blind_there():
    slam = lidar_slam.LidarSLAM(odometry=Given(np.array([np.eye(4)])))
    full, half = np.ones((20, 60)), np.ones((20, 60)) * (np.arange(60) < 30)
    slam.key, slam.way, slam.contexts = list(range(30)), list(2.0 * np.arange(30)), [full] * 30
    slam.contexts[3] = half                                       # open ground at one scan
    slam.contexts[15:] = [half] * 15                              # from 30 m on a sensor that sees half round
    full = slam._views().all(1)
    assert full[3] and full[0] and not full[25] and not full[29]


def test_a_change_of_a_scan_is_carried_into_the_frame_of_its_edge():
    """Known answer: the step of the odometry, lio.apply_about, on a scan and on all after it, and the edge it makes, by differences."""
    rng = np.random.default_rng(0)
    for _ in range(10):
        a, s, b = (make_T(lie.exp_so3(rng.normal(0, 1, 3)), rng.normal(0, 20, 3)) for _ in range(3))
        xi = rng.normal(0, 1, 6)
        moved = lio.apply_about(1e-6 * xi, s) @ inv_T(s)
        d = lie.log_se3(inv_T(inv_T(a) @ b) @ (inv_T(a) @ moved @ b)) / 1e-6
        np.testing.assert_allclose(lidar_slam._in_frame(xi[None], s[:3, 3], b)[0], d, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("short", [0.3, 2.0])
def test_what_a_scan_did_not_hold_takes_the_correction_of_a_loop(short):
    """Once around the block. On the first side the odometry comes short in each of 20 steps of 2 m, by 0.3 m or by all of it, and says of these scans that they
    did not hold the way along the street. A true loop at the end: what is missing goes into these steps, and every pose after them is where it was."""
    T = np.array(block() + block()[:4])
    weak, odo = range(11, 31), [T[0]]
    for k in range(1, len(T)):
        odo.append(odo[-1] @ inv_T(T[k - 1]) @ T[k] @ lie.exp_se3([-short if k in weak else 0.0, 0, 0, 0, 0, 0]))

    class Corridor(Given):
        def step(self, P):
            super().step(P)
            k = len(self.poses) - 1
            self.weak.append(np.eye(6)[:1] if k in weak else np.zeros((0, 6)))      # along x of the odometry's frame, the street there
            return self.poses[-1]

    after = []
    for told in (True, False):
        given = Corridor(np.array(odo))
        given.weak = []
        slam = lidar_slam.LidarSLAM(odometry=given)
        slam._search = lambda j: None
        for t in T:
            slam.step(np.zeros((0, 3)))
        if not told:
            del given.weak
        slam.key, slam.scans = list(range(len(T))), [np.zeros((0, 3))] * len(T)
        slam.way, slam.done = list(np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(odo)[:, :3, 3], axis=0), axis=1))]), len(T)
        slam.key = [k for k in range(len(T)) if k == 0 or slam.way[k] - slam.way[k - 1] > 0.1 or k == 30]      # as step() would: none while it stands
        slam.scans = slam.scans[:len(slam.key)]
        last = len(slam.key) - 4
        slam.loops = [lidar_slam.Loop(k, last + k, inv_T(T[k]) @ T[len(T) - 4 + k], 1e-4 * np.eye(6), 1.0, 0.0) for k in range(4)]
        X, w = slam.solve()
        assert not told or w.all() and not slam.rejected, (w, slam.rejected)
        kept = np.array(slam.key)
        after.append(np.linalg.norm(X[kept > 30, :3, 3] - T[kept[kept > 30], :3, 3], axis=1).max())
    assert after[0] < 0.05 < 1.0 < after[1], after


def test_a_road_does_not_make_two_places_one():
    rng = np.random.default_rng(1)
    A, B = (registration.Cloud(scan(town(np.random.default_rng(s)), pose(0, -40, 0), rng)[::3]) for s in (10, 11))
    I = np.eye(4)
    everything = np.isfinite(A.tree.query(B.P, 1, distance_upper_bound=1.0)[0]).mean()
    standing = lidar_slam._cover(B, A, I, 1.0)
    assert standing < 0.3 and everything > standing + 0.2, (standing, everything)
    assert lidar_slam._cover(A, A, I, 0.5) == 1.0


def test_a_map_inside_a_larger_one_is_not_covering_it():
    rng = np.random.default_rng(1)
    P = scan(town(rng), pose(0, -40, 0), rng)[::2]
    whole, part = registration.Cloud(P), registration.Cloud(P[P[:, 0] > 10])
    assert lidar_slam._cover(part, whole, np.eye(4), 0.5) < 0.7
    for src, tgt in ((part, whole), (whole, part)):               # with a least share: the same verdict, and the same share where it passes
        full = lidar_slam._cover(src, tgt, np.eye(4), 0.5)
        for least in (0.1, 0.5, 0.9, 0.999):
            got = lidar_slam._cover(src, tgt, np.eye(4), 0.5, least)
            assert got == full if full >= least else got < least, (full, least, got)


@pytest.mark.parametrize("sectors", [0, 15])
def test_two_walls_make_no_loop_until_something_closes_them_off(sectors):
    """Two walls and a road fit one another at any place along them, and turned by 90 deg too. With a wall across at either end there is one place."""
    rng = np.random.default_rng(2)
    n = 6000
    x, side = rng.uniform(-40, 40, (2, n)), rng.choice([-5.0, 5.0], (2, n))
    walls = [np.c_[x[k], side[k], rng.uniform(-1.7, 4, n)] for k in (0, 1)]
    road = [np.c_[rng.uniform(-40, 40, n), rng.uniform(-5, 5, n), np.full(n, -1.7)] for _ in (0, 1)]
    across = [np.c_[rng.choice([-30.0, 12.0], n // 4), rng.uniform(-5, 5, n // 4), rng.uniform(-1.7, 4, n // 4)] for _ in (0, 1)]
    for closed in (False, True):
        slam = lidar_slam.LidarSLAM(odometry=Given(np.array([np.eye(4)] * 2)))
        scans = [np.concatenate([w, r] + [c] * closed) for w, r, c in zip(walls, road, across)]
        for P in scans:
            slam.step(P)
        slam.key, slam.scans = [0, 1], [scans[0], scans[1] @ lie.exp_so3([0.0, 0.0, np.radians(6 * sectors)])]
        slam.way = [0.0, 100.0]
        l = slam._register(0, 1, registration.Cloud(slam._local(1, 1.0)), sectors, 0.0)
        assert isinstance(l, lidar_slam.Loop) and np.sqrt(np.diag(l.cov)).max() < 0.2 if closed else "every direction" in l, l


def test_a_noisy_corridor_makes_no_loop():
    """Two walls and a road without an end, 2 cm of noise. The noise tilts the normals, so that the Hessian seems to hold the way along the walls to a few cm. Known
    answer: it is not held at all."""
    rng = np.random.default_rng(3)
    n = 6000
    x, side = rng.uniform(-40, 40, (2, n)), rng.choice([-5.0, 5.0], (2, n))
    walls = [np.c_[x[k], side[k], rng.uniform(-1.7, 4, n)] for k in (0, 1)]
    road = [np.c_[rng.uniform(-40, 40, n), rng.uniform(-5, 5, n), np.full(n, -1.7)] for _ in (0, 1)]
    scans = [np.r_[w, r] + rng.normal(0, 0.02, (2 * n, 3)) for w, r in zip(walls, road)]
    slam = lidar_slam.LidarSLAM(odometry=Given(np.array([np.eye(4)] * 2)))
    for P in scans:
        slam.step(P)
    slam.key, slam.scans, slam.way = [0, 1], scans, [0.0, 100.0]
    assert "every direction" in slam._register(0, 1, registration.Cloud(slam._local(1, 1.0)), 0, 0.0)


def test_a_loop_the_others_contradict_is_dropped(rounds):
    T, odo, slam = rounds
    good = list(slam.loops)
    try:
        l = good[len(good) // 2]
        slam.loops = good + [l._replace(i=l.i + 20)]               # the same pose, 40 m further on
        X, w = slam.solve()
        assert w[-1] == 0 and w[:-1].sum() == len(good)
        assert "worse than odo_sigma says" in str(slam)            # it drifts by 0.03 deg every 2 m, always to the same side
    finally:
        slam.loops, slam.solved = good, None


def test_asking_for_poses_during_a_drive_changes_nothing_later():
    rng = np.random.default_rng(3)
    world = town(rng)[::5]                                             # registration is stubbed out: a sparse town will do
    T = np.array(block() + block()[:30])
    scans = [scan(world, t, rng) for t in T]
    tried = []
    for ask in (False, True):
        slam = lidar_slam.LidarSLAM(lidar_slam.Settings(gap=250.0), Given(T))
        slam._register = lambda i, j, src, shift, context: f"not tried, {len(src.P)} points"      # so that refused says what was searched
        for n, P in enumerate(scans):
            slam.step(P)
            if ask and n % 3 == 0:
                slam.solve()
        slam.solve()
        tried.append(slam.refused)
    assert tried[0] and tried[1] == tried[0]


def test_a_kept_cloud_is_that_of_its_keyframe_as_the_drive_stands():
    """Clouds asked for during a drive and after a solve that moved the keyframes: each equals one made anew. The local map of a recent keyframe grows while the
    drive goes on, so a kept one of it must not be given again."""
    rng = np.random.default_rng(3)
    world = town(rng)[::5]
    T = np.array(block()[:30])
    slam = lidar_slam.LidarSLAM(odometry=Given(T))
    seen = 0
    for n, t in enumerate(T):
        slam.step(scan(world, t, rng))
        if n % 3 == 2:
            for k in (0, len(slam.key) // 2, len(slam.key) - 1):
                for voxel in (0.5, 1.0):
                    assert slam._cloud(k, voxel).P.tobytes() == slam._local(k, voxel).tobytes(), (n, k, voxel)
                    seen += 1
    before = slam._cloud(5, 1.0).P.tobytes()
    slam.solved = (), np.array([T[k] @ lie.exp_se3([1.0, 0, 0, 0, 0, 0.1]) for k in slam.key]), np.zeros(0), 0.0, 0      # as if a solve had moved them
    slam.done = len(slam.key)
    assert np.abs(slam.trajectory() - T).max() > 0.5
    assert slam._cloud(5, 1.0).P.tobytes() == before == slam._local(5, 1.0).tobytes() and seen > 40


def test_keyframes_without_a_loop_are_carried_on_as_the_solver_would(rounds):
    T, odo, slam = rounds
    slam.solve()
    keep = [list(x) for x in (slam.key, slam.way, slam.odometry.poses, slam.odometry.lost)]
    try:
        for _ in range(20):                                        # 40 m more, straight on, and nothing seen twice
            slam.odometry.poses.append(slam.odometry.poses[-1] @ lie.exp_se3([2.0, 0, 0, 0, 0, 0.02]))
            slam.odometry.lost.append(False)
            slam.way.append(slam.way[-1] + 2.0)
            slam.key.append(len(slam.odometry.poses) - 1)
        slam.done = len(slam.key)
        Y, v = slam.solve()                                        # carried on
        slam.solved = None
        X, w = slam.solve()                                        # the solver, over every keyframe
        assert len(Y) == len(X) and np.array_equal(v, w) and np.abs(Y - X)[:, :3].max() < 1e-9, np.abs(Y - X).max()
    finally:
        slam.key[:], slam.way[:], slam.odometry.poses[:], slam.odometry.lost[:] = keep
        slam.done, slam.solved = len(slam.key), None


def _against(true, other, v):
    """Overlap of the seen voxels of two TSDF, and the largest difference of the distances where both have seen."""
    (a, d, _), (b, e, _) = true.voxels(), other.voxels()
    _, i, j = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    return maps.iou(a, b), np.abs(d[i] - e[j]).max()


def test_a_map_built_again_from_corrected_poses(rounds):
    T, odo, slam = rounds
    rng = np.random.default_rng(3)
    world = town(rng)
    n = range(0, len(T), 3)
    scans = [scan(world, T[k], rng) for k in n]
    v, trunc = 0.5, 1.5
    true = tsdf.build(T[list(n)], scans, v, trunc, max_range=30.0)
    corrected = tsdf.build(slam.trajectory()[list(n)], scans, v, trunc, max_range=30.0)
    drifted = tsdf.build(odo[list(n)], scans, v, trunc, max_range=30.0)
    good, bad = _against(true, corrected, v)[0], _against(true, drifted, v)[0]
    assert good > bad + 0.2, (good, bad)
    with pytest.raises(ValueError):
        tsdf.build(T[:2], scans[:3], v, trunc)
    with pytest.raises(ValueError):
        maps.build(T[:3], scans[:2], v)


def test_a_drift_that_the_keyframes_undo_gives_the_map_of_the_true_poses():
    # every block of five scans is moved as one body, so a scan keeps its true pose against the first of its block
    rng = np.random.default_rng(4)
    world = town(rng)
    T = np.array(block()[:40])
    D = [lie.exp_se3(np.r_[rng.normal(0, 1.0, 2), 0, 0, 0, rng.normal(0, 0.05)]) for _ in range(8)]
    odo = np.array([D[k // 5] @ t for k, t in enumerate(T)])
    slam = lidar_slam.LidarSLAM(odometry=Given(odo))
    scans = [scan(world, t, rng)[::2] for t in T]
    for P in scans:
        slam.step(P)
    slam.key = list(range(0, 40, 5))
    slam.solved = (), T[slam.key], np.zeros(0), 0.0, 0           # as if the solver had found the keyframes where they are
    slam.done = len(slam.key)
    X = slam.trajectory()
    assert np.abs(X - T).max() < 1e-9
    true, again = (tsdf.build(Y, scans, 0.5, 1.5, max_range=30.0) for Y in (T, X))
    iou, far = _against(true, again, 0.5)
    assert iou >= 0.999 and far <= 1e-6, (iou, far)
    assert _against(true, tsdf.build(odo, scans, 0.5, 1.5, max_range=30.0), 0.5)[0] < 0.7


def test_a_blocked_stretch_is_held_loosely_and_the_loops_close_it():
    # ten scans at a corner see nothing: the odometry says it is lost and goes straight on, 90 deg wrong from there
    rng = np.random.default_rng(3)
    world = town(rng)
    T = np.array(block() + block()[:30])
    blocked = range(36, 46)
    odo, step = [T[0]], np.eye(4)
    for k in range(1, len(T)):
        step = step if k in blocked else inv_T(T[k - 1]) @ T[k]
        odo.append(odo[-1] @ step)

    class Blocked(Given):
        def step(self, P):
            super().step(P)
            self.lost[-1] = len(self.poses) - 1 in blocked
            return self.poses[-1]

    slam = lidar_slam.LidarSLAM(lidar_slam.Settings(gap=300.0), Blocked(np.array(odo)))     # searches in the second round only
    for k, t in enumerate(T):
        slam.step(np.zeros((0, 3)) if k in blocked else scan(world, t, rng)[::2])
    assert not set(slam.key) & set(blocked)                    # nothing to see there
    after = next(n for n, k in enumerate(slam.key) if k >= 46)
    assert slam.key[after] == 46 and slam.key[slam._near(after)[0]] == 46 and slam.key[slam._near(after - 1)[-1]] < 36
    X = slam.trajectory()
    far = [np.linalg.norm(Y[46:, :3, 3] - T[46:, :3, 3], axis=1).max() for Y in (np.array(odo), X)]
    assert far[0] > 20 and far[1] < 1.0, far


def test_an_empty_first_scan_makes_no_keyframe():
    slam = lidar_slam.LidarSLAM(odometry=Given(np.array([np.eye(4)])))
    slam.step(np.zeros((0, 3)))
    assert not slam.key and slam.trajectory().shape == (0, 4, 4)


def test_a_first_scan_without_points_has_no_pose():
    """lio.Odometry starts no map from it: nothing is counted, and the next scan is scan 0."""
    slam = lidar_slam.LidarSLAM()
    assert slam.step(np.zeros((0, 3))) is None and not slam.way and slam.health().state == "lost"
    assert np.array_equal(slam.step(town(np.random.default_rng(0))[::20]), np.eye(4)) and slam.key == [0] and len(slam.trajectory()) == 1


def _same(a, b):
    assert a.way == b.way and a.key == b.key and a.refused == b.refused and a.done == b.done and a.searched == b.searched
    assert [(l.i, l.j, l.T.tobytes(), l.cov.tobytes()) for l in a.loops] == [(l.i, l.j, l.T.tobytes(), l.cov.tobytes()) for l in b.loops]
    assert a.trajectory().tobytes() == b.trajectory().tobytes() and str(a) == str(b)


def test_going_on_after_load_gives_the_same_bits(tmp_path):
    rng = np.random.default_rng(6)
    world = town(rng)
    scans = [scan(world, t, rng)[::2] for t in block(1.0)[:44]]          # 1 m apart: the odometry follows
    cfg = lidar_slam.Settings(gap=20.0, max_context=1.0, spacing=8.0)  # places are tried and refused: something to store
    whole, first = lidar_slam.LidarSLAM(cfg), lidar_slam.LidarSLAM(cfg)
    for P in scans[:32]:
        whole.step(P), first.step(P)
    whole.solve(), first.solve()                                        # asked in mid-drive, so that there is something to forget
    first.save(tmp_path / "half.npz")
    second = lidar_slam.LidarSLAM.load(tmp_path / "half.npz")
    assert second.cfg == cfg and second.odometry.lmap.P.tobytes() == first.odometry.lmap.P.tobytes()
    for P in scans[32:]:
        assert second.step(P).tobytes() == whole.step(P).tobytes()
    _same(whole, second)
    assert second.refused and second.odometry.share == whole.odometry.share


def test_a_map_that_was_set_aside_is_saved(tmp_path):
    """Three scans of a room, four of another: the fourth begins a new map and the first is set aside. Saved there and loaded, the first room is found again as
    in the run that was not saved: its piece, its pose and its map, to the last bit."""
    from test_lio import _elsewhere, room
    whole, first = lidar_slam.LidarSLAM(), lidar_slam.LidarSLAM()
    for P in [room(20000, i) for i in range(3)] + [_elsewhere(10 + i) for i in range(4)]:
        whole.step(P), first.step(P)
    assert first.odometry.piece == 1
    first.save(tmp_path / "aside.npz")
    second = lidar_slam.LidarSLAM.load(tmp_path / "aside.npz")
    for P in room(20000, 5), room(20000, 6):
        assert second.step(P).tobytes() == whole.step(P).tobytes()
    assert second.odometry.piece == whole.odometry.piece == 0 and second.odometry.lmap.P.tobytes() == whole.odometry.lmap.P.tobytes()


def test_the_times_reach_the_odometry_and_are_saved(tmp_path):
    """Four scans 1 m and 0.1 s apart, then one 4 m and 0.4 s later. The times are passed on and saved: saved and loaded, the next step is the same bits."""
    rng = np.random.default_rng(6)
    world = town(rng)
    T = block(1.0)
    slam = lidar_slam.LidarSLAM()
    for k in range(4):
        slam.step(scan(world, T[k], rng), t=k * 10**8)
    assert slam.odometry.last_t == 3 * 10**8 and slam.odometry.span == 10**8
    slam.save(tmp_path / "s.npz")
    again = lidar_slam.LidarSLAM.load(tmp_path / "s.npz")
    P = scan(world, T[7], rng)
    a, b = slam.step(P, t=7 * 10**8), again.step(P, t=7 * 10**8)
    assert a.tobytes() == b.tobytes()
    assert np.linalg.norm((inv_T(T[0]) @ T[7])[:3, 3] - a[:3, 3]) < 0.1


def test_loops_and_the_last_solve_are_saved(rounds, tmp_path):
    T, odo, slam = rounds
    slam.solve()
    slam.save(tmp_path / "rounds.npz")
    other = lidar_slam.LidarSLAM.load(tmp_path / "rounds.npz", Given(odo))
    assert other.loops and other.solved[1].tobytes() == slam.solved[1].tobytes()
    _same(slam, other)
    (tmp_path / "bad").write_bytes((tmp_path / "rounds.npz").read_bytes()[:1000])
    np.savez(tmp_path / "other.npz", x=np.zeros(3))
    for name in ("bad", "other.npz"):
        with pytest.raises(ValueError):
            lidar_slam.LidarSLAM.load(tmp_path / name)
    with pytest.raises(ValueError, match="which Odometry has not"):     # saved with one kind of odometry, read with another
        lidar_slam.LidarSLAM.load(tmp_path / "rounds.npz")
    with pytest.raises(ValueError):
        lidar_slam.LidarSLAM().save(tmp_path / "empty.npz")


def test_the_route_breaks_where_the_odometry_slipped_and_not_where_it_was_only_flagged():
    """Seven keyframes. Scan 2 is flagged and right. Scan 4 slipped: the step into it is not held, nor the one out of it, on which the odometry jumps back to its map."""
    slam = lidar_slam.LidarSLAM(odometry=Given(np.array([np.eye(4)] * 7)))
    slam.key = list(range(7))
    slam.odometry.lost = [k in (2, 4) for k in range(7)]
    slam.odometry.slipped = [k == 4 for k in range(7)]
    assert slam._breaks().tolist() == [0, 0, 0, 0, 1, 2, 2]
    del slam.odometry.slipped                                      # an odometry of one's own without that list
    assert slam._breaks().tolist() == [0, 0, 1, 2, 3, 4, 4]


# ---------------------------------------------------------------- a solve is applied only if it may be

@pytest.fixture
def unsolved(rounds, monkeypatch):
    """The two rounds with their loops, to be solved as if never asked; put back afterwards."""
    slam = rounds[2]
    if not slam.loops:
        slam.solve()                                            # searches the last keyframes
    keep = slam.loops, slam.solved, getattr(slam, "rejected", [])
    slam.solved, slam.rejected = None, []
    monkeypatch.setattr(slam.odometry, "health", lambda: Health("ok"), raising=False)
    yield slam
    slam.loops, slam.solved, slam.rejected = keep


def test_a_lone_wrong_loop_is_not_applied(rounds, unsolved, monkeypatch, tmp_path):
    # exact odometry. GNC keeps a lone loop that is 5 m off, since the odometry can take any correction and leave the loop satisfied
    slam, T, l = unsolved, rounds[0], unsolved.loops[len(unsolved.loops) // 2]
    monkeypatch.setattr(slam.odometry, "poses", list(T))
    slam.loops = [l]
    assert slam.solve()[1].all() and not slam.rejected
    slam.loops, slam.solved = [l._replace(T=l.T @ lie.exp_se3([0, 5.0, 0, 0, 0, 0]))], None
    X, w = slam.solve()
    assert np.array_equal(X, T[slam.key]) and not w.any()
    (j, i, why), = slam.rejected
    assert (j, i) == (l.j, l.i) and "times what its noise allows" in why
    assert why in str(slam) and why in slam.health().why and "0 dropped" in str(slam)
    h = vars(slam.odometry).pop("health")                       # save() stores numbers only
    slam.save(tmp_path / "s.npz")
    slam.odometry.health = h
    assert lidar_slam.LidarSLAM.load(tmp_path / "s.npz", Given(T)).rejected == slam.rejected


@pytest.mark.parametrize("fault", ["raises", "nan", "singular"])
def test_a_failed_solve_leaves_what_was_applied(unsolved, monkeypatch, fault):
    slam, good = unsolved, unsolved.loops
    slam.loops = good[:-1]
    X, w = (a.copy() for a in slam.solve())
    assert w.all() and not slam.rejected
    real = solve.pose_graph

    def broken(prob, x, **kw):
        if fault == "raises":
            raise RuntimeError("injected")
        Y, h = real(prob, x, **kw)
        if fault == "nan":
            Y = Y.copy()
            Y[-1, 0, 3] = np.nan
        else:
            h["stop"], h["converged"] = "singular", False
        return Y, h

    monkeypatch.setattr(solve, "pose_graph", broken)
    slam.loops = good
    if fault == "raises":
        with pytest.warns(RuntimeWarning, match="injected"):
            Y, v = slam.solve()
    else:
        Y, v = slam.solve()
    assert np.array_equal(Y, X) and np.array_equal(v, np.r_[w, 0.0])
    assert [r[:2] for r in slam.rejected] == [(good[-1].j, good[-1].i)]
    assert {"raises": "injected", "nan": "not finite", "singular": "singular"}[fault] in slam.rejected[0][2]
    monkeypatch.undo()
    slam.loops = good[:]                                        # asked again unchanged: nothing is solved, nothing moves
    assert np.array_equal(slam.solve()[0], X) and len(slam.rejected) == 1


# ---------------------------------------------------------------- loops searched by a thread of their own


def _found(slam):
    return [(l.i, l.j, l.T.tobytes(), l.cov.tobytes()) for l in slam.loops], slam.refused


def _slow(slam, seed):
    """Every search of slam starts late by up to 60 ms, at random."""
    rng, search = np.random.default_rng(seed), slam._search

    def late(j):
        time.sleep(float(rng.choice([0.0, 0.005, 0.06])))
        search(j)

    slam._search = late


@pytest.mark.parametrize("seed, ask", [(0, False), (1, True)])
def test_a_background_search_gives_the_same_bits(rounds, seed, ask, monkeypatch, tmp_path):
    """The two rounds again, searched by a thread of its own that is late at random, with a queue of 2 that fills and 4 threads in the kernels; with
    `ask`, poses in mid-drive and a save and load there. Known answer: what one thread gave."""
    T, odo, one = rounds
    rng = np.random.default_rng(3)                                  # the draws of the fixture
    world = town(rng)
    scans = [scan(world, t, rng) for t in T]
    one.solve()
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", "4")
    monkeypatch.setattr(lidar_slam, "QUEUE", 2)
    slam = lidar_slam.LidarSLAM(one.cfg, Given(odo), background=True)
    _slow(slam, seed)
    deepest = 0
    for n, P in enumerate(scans):
        slam.step(P)
        deepest = max(deepest, len(slam._queue))
        if ask and n == len(scans) - 25:                            # in the second round, between two keyframes of the search
            slam.solve()
            slam.save(tmp_path / "s.npz")
            slam = lidar_slam.LidarSLAM.load(tmp_path / "s.npz", slam.odometry, background=True)
            _slow(slam, seed + 1)
    assert slam.trajectory().tobytes() == one.trajectory().tobytes() and _found(slam) == _found(one) and len(slam.loops) >= 5
    assert deepest == 2                                             # the queue filled


def _quick(register, **kw):
    """A drive with something to search, whose registrations are `register`: (the LidarSLAM, its scans)."""
    rng = np.random.default_rng(3)
    world = town(rng)[::5]
    T = np.array(block() + block()[:30])
    slam = lidar_slam.LidarSLAM(lidar_slam.Settings(gap=250.0), Given(T), **kw)
    slam._register = register
    return slam, [scan(world, t, rng) for t in T]


def test_an_error_of_a_background_search_is_raised_once_and_its_warnings_are_seen():
    failed = []

    def register(i, j, src, shift, context):
        warnings.warn("from the search", UserWarning)
        if not failed:
            failed.append(j)
            raise FloatingPointError("injected")
        return "not tried"

    slam, scans = _quick(register, background=True)
    with pytest.warns(UserWarning, match="from the search"):
        with pytest.raises(FloatingPointError, match="injected") as e:
            for P in scans:
                slam.step(P)
            slam.wait()
        steps = len(slam.way)
        slam.wait()                                             # once
        for P in scans[steps:]:
            slam.step(P)
        slam.wait()
    assert "register" in "".join(traceback.format_tb(e.value.__traceback__))        # where it was raised, in the other thread
    assert not slam.loops and slam.refused and failed[0] not in [r[0] for r in slam.refused] and len(slam.way) == len(scans)


def test_without_a_search_of_its_own_no_thread_is_made():
    slam, scans = _quick(lambda *a: "not tried")
    for P in scans:
        slam.step(P)
    slam.wait()
    assert slam.refused and slam._worker is None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
def test_a_fork_with_searches_waiting():
    """The queue is finished before the fork, so both processes have the whole result and go on; a child that waited for a thread it does not have would
    be ended by the alarm."""
    slam, scans = _quick(lambda i, j, src, shift, context: time.sleep(0.05) or "not tried", background=True)
    for P in scans[:-5]:
        slam.step(P)
    assert slam._queue
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)         # newer Pythons warn at any fork of a process with threads
        pid = os.fork()
    if pid == 0:
        ok = False
        try:
            signal.alarm(120)
            for P in scans[-5:]:
                slam.step(P)
            slam.wait()
            ok = bool(slam.refused)
        finally:
            os._exit(0 if ok else 1)
    assert os.waitpid(pid, 0)[1] == 0
    for P in scans[-5:]:
        slam.step(P)
    slam.wait()
    assert slam.refused


def test_the_interpreter_ends_with_searches_waiting():
    """An atexit function then finds every search done, none failed."""
    code = """
import atexit, time, numpy as np, test_lidar_slam as t
slam, scans = t._quick(lambda *a: time.sleep(0.05) or "not tried", background=True)
for P in scans:
    slam.step(P)
assert slam._queue
atexit.register(lambda: (slam.wait(), print("searched", len(slam.refused))))
print("end of the script", flush=True)
"""
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([here, os.path.dirname(here), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and not r.stderr and r.stdout.startswith("end of the script\nsearched ") and int(r.stdout.split()[-1]) > 40, r


def test_a_late_search_sees_the_keyframes_of_the_step_that_asked_for_it(monkeypatch):
    """At every 2 m the sensor turns by 90 deg on the spot, which makes a keyframe with the same way. A search is asked for when the way reaches `reach`
    beyond its keyframe; the turned keyframe that follows is within reach too, and is not of that search. Every search is held back to the end of the drive."""
    world = town(np.random.default_rng(3))[::5]
    T = np.array([pose(x, -40.0, yaw) for x in np.arange(-40.0, 41.0, 2.0) for yaw in (0.0, np.pi / 2)])
    monkeypatch.setattr(lidar_slam, "QUEUE", len(T))
    drives, go = [], threading.Event()
    for background in (False, True):
        slam = lidar_slam.LidarSLAM(lidar_slam.Settings(gap=20.0, spacing=0.0, max_context=1.0), Given(T), background=background)
        slam._register = lambda i, j, src, shift, context: f"not tried, {len(src.P)} points"          # the size of j's local map
        if background:
            search = slam._search
            slam._search = lambda j: go.wait(120) and search(j)
        rng = np.random.default_rng(4)
        for t in T:
            slam.step(scan(world, t, rng))
        go.set()
        slam.wait()
        drives.append(slam.refused)
    assert drives[0] and drives[1] == drives[0]
