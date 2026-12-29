"""slamfoundry.odometry: from the messages of a bag to a trajectory. The bag is made up in memory; tests/test_bag.py reads real files."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from slamfoundry import odometry, vio
from slamfoundry.__main__ import main
from slamfoundry.io import kalibr, tum
from slamfoundry.types import Measurement

CLOUD, IMAGE, IMU = (f"sensor_msgs/msg/{k}" for k in ("PointCloud2", "Image", "Imu"))
V, W = np.array([1.5, 0.4, 0.0]), np.array([0.0, 0.0, 0.6])                # m/s and rad/s of the made-up LiDAR


def bag(monkeypatch, kinds, messages):
    monkeypatch.setattr(odometry.bag, "kinds", lambda path: kinds)
    monkeypatch.setattr(odometry.bag, "read", lambda path, *names: (m for m in messages if m.sensor_id in names))


def scans(n, timed, turning=True):
    """Scans of a room of 12 x 8 x 3 m at 10 Hz, 20 ms of noise-free sweep per fifth of a turn: each point is seen from where the LiDAR is at its own time."""
    rng, out = np.random.default_rng(0), []
    walls = np.concatenate([np.stack([rng.uniform(-6, 6, 4000), rng.choice([-4.0, 4.0], 4000), rng.uniform(0, 3, 4000)], -1),
                            np.stack([rng.choice([-6.0, 6.0], 4000), rng.uniform(-4, 4, 4000), rng.uniform(0, 3, 4000)], -1),
                            np.stack([rng.uniform(-6, 6, 4000), rng.uniform(-4, 4, 4000), rng.choice([0.0, 3.0], 4000)], -1)])
    for k in range(n):
        P = walls[rng.random(len(walls)) < 0.7]
        s = rng.uniform(0, 0.1, len(P)) if turning else np.zeros(len(P))
        x = Rot.from_rotvec((0.1 * k + s)[:, None] * W).inv().apply(P - (0.1 * k + s)[:, None] * V - [0, 0, 1])
        d = np.zeros(len(P), [(c, "f4") for c in "xyz"] + ([("t", "u4")] if timed else []))
        for c, v in zip("xyz", x.T):
            d[c] = v
        if timed:
            d["t"] = np.rint(s * 1e9)
        out.append(Measurement("/points", 10**18 + k * 10**8, "lidar", d))
    return out


def error(traj):
    """The largest distance of a pose from the truth at its stamp, m, both seen from the first."""
    t = (traj.stamps - 10**18) / 1e9
    p, R = t[:, None] * V, Rot.from_rotvec(t[:, None] * W)
    return np.linalg.norm(traj.T[:, :3, 3] - R[0].inv().apply(p - p[0]), axis=1).max()


def test_points_with_a_time_are_put_where_they_were(monkeypatch):
    bag(monkeypatch, {"/points": CLOUD}, scans(12, True))
    traj, notes = odometry.lidar("x")
    assert abs(traj.stamps[0] - 10**18 - 5 * 10**7) < 10**5                # the middle of the sweep, not the stamp of the message
    good = error(traj)
    bag(monkeypatch, {"/points": CLOUD}, scans(12, False))
    traj, notes = odometry.lidar("x")
    assert any("not corrected" in n for n in notes) and traj.stamps[0] == 10**18
    traj = type(traj)(traj.stamps + 5 * 10**7, traj.T)                     # without times, the best stamp one could guess
    assert good < 0.02 and error(traj) > 2 * good


def test_a_first_scan_without_points_has_no_pose(monkeypatch):
    """No map can start from it: the trajectory begins with the second scan, at the identity, and a note says so."""
    messages = scans(4, False, turning=False)
    messages[0] = Measurement("/points", messages[0].stamp, "lidar", messages[0].data[:0])
    bag(monkeypatch, {"/points": CLOUD}, messages)
    traj, notes = odometry.lidar("x")
    assert list(traj.stamps) == [m.stamp for m in messages[1:]] and np.array_equal(traj.T[0], np.eye(4)) and any("no pose" in n for n in notes)


def test_the_odometry_is_told_when_each_scan_was_taken(monkeypatch):
    """The middle of each sweep, in ns: the stamp of the message and half the 20 ms of the made-up sweep, roughly."""
    told, step = [], odometry.lio.Odometry.step
    monkeypatch.setattr(odometry.lio.Odometry, "step", lambda self, P, s=None, src=None, t=None: told.append(t) or step(self, P, s, src, t))
    bag(monkeypatch, {"/points": CLOUD}, scans(3, True))
    traj, _ = odometry.lidar("x")
    assert told == list(traj.stamps)


def test_scans_that_are_corrected_already_can_be_left_as_they_are(monkeypatch, tmp_path):
    """Their times are then not looked at: poses and stamps are those of the same clouds without a time."""
    timed = scans(5, True)
    bare = [type(m)(m.sensor_id, m.stamp, m.frame, m.data[["x", "y", "z"]].copy()) for m in timed]
    bag(monkeypatch, {"/points": CLOUD}, bare)
    want = odometry.lidar("x")[0]
    bag(monkeypatch, {"/points": CLOUD}, timed)
    got = odometry.lidar("x", deskew=False)[0]
    assert np.array_equal(got.T, want.T) and np.array_equal(got.stamps, want.stamps) and not np.array_equal(odometry.lidar("x")[0].T, want.T)
    assert main(["odometry", "x", "-o", str(tmp_path / "t.txt"), "--no-deskew"]) == 0
    assert np.array_equal(tum.read_trajectory(tmp_path / "t.txt").stamps, want.stamps)


def test_the_voxel_follows_the_number_of_points(monkeypatch):
    room = scans(2, False, turning=False)
    bag(monkeypatch, {"/points": CLOUD}, room)
    assert any("voxel size 0.5 m" in n or "voxel size 0.25 m" in n for n in odometry.lidar("x")[1])
    street = [m._replace(data=d) if hasattr(m, "_replace") else type(m)(m.sensor_id, m.stamp, m.frame, d) for m in room for d in [m.data.copy()]]
    for m in street:
        for c in "xyz":
            m.data[c] *= 6
    bag(monkeypatch, {"/points": CLOUD}, street)
    assert any("voxel size 1.5 m" in n for n in odometry.lidar("x")[1])


def test_what_is_refused(monkeypatch, tmp_path, capsys):
    bag(monkeypatch, {"/a": CLOUD, "/b": CLOUD}, [])
    with pytest.raises(ValueError, match="/a, /b"):
        odometry.lidar("x")
    with pytest.raises(ValueError, match="no scan"):
        odometry.lidar("x", "/a")
    with pytest.raises(ValueError, match="/c was asked for"):
        odometry.lidar("x", "/c")
    back = scans(3, False)
    bag(monkeypatch, {"/points": CLOUD}, [back[1], back[0]])
    with pytest.raises(ValueError, match="does not come after"):
        odometry.lidar("x")
    for wrong in (["--cameras", "c.yaml"], ["--imu", "/imu"], ["--limit", "0"], ["--voxel", "-1"]):
        with pytest.raises(SystemExit) as e:
            main(["odometry", "x", "-o", str(tmp_path / "t.txt"), *wrong])
        assert e.value.code == 2
    assert not list(tmp_path.iterdir()) and "Traceback" not in capsys.readouterr().err


def test_the_command_writes_what_the_function_returns(monkeypatch, tmp_path, capsys):
    bag(monkeypatch, {"/points": CLOUD}, scans(4, False))
    assert main(["odometry", "x", "-o", str(tmp_path / "t.txt"), "--limit", "3"]) == 0
    assert "3 poses of /points" in capsys.readouterr().out
    want, got = odometry.lidar("x", limit=3)[0], tum.read_trajectory(tmp_path / "t.txt")
    assert np.array_equal(got.stamps, want.stamps) and np.allclose(got.T, want.T, atol=1e-12)


class Recorder:
    """In place of vio.StereoInertial: it writes down what it is given, and refuses one image as after a hole in the IMU."""
    def __init__(self, *_):
        self.seen, self.window, self.reached = [], self, -1.0
        self.out, self.pieces, self.ends = [], [0.0], []

    def imu(self, t, gyro, acc):
        self.reached = t

    def images(self, t, left, right):
        assert self.reached >= t and left.ndim == 2 and left[0, 0] == right[0, 0]        # the IMU is there, and the two belong together
        if left[0, 0] == 7:
            raise ValueError("IMU gap of 0.5 s: too long to bridge")
        self.out.append((t, vio.State(np.eye(3), np.full(3, float(left[0, 0])), *np.zeros((3, 3)))))
        return self.out[-1][1]

    def flush(self):
        pass


def test_images_wait_for_their_partner_and_for_the_imu(monkeypatch):
    camera = kalibr.Camera(np.eye(3), np.zeros(4), "radtan", (4, 4), np.eye(4), np.eye(4), 0.004, "/l")
    monkeypatch.setattr(odometry.kalibr, "cameras", lambda _: {"cam0": camera, "cam1": camera._replace(topic="/r")})
    monkeypatch.setattr(odometry.kalibr, "imu", lambda _: kalibr.Imu(dict(g=1e-3, a=1e-2, bg=1e-5, ba=1e-4), 200.0, None))
    monkeypatch.setattr(odometry.vio, "StereoInertial", Recorder)
    ms = 10**6
    inertial = [(t * ms, Measurement("/imu", 10**18 + t * ms, "imu", np.zeros(6))) for t in range(20, 520, 5)]
    images = [(t * ms + late, Measurement(side, 10**18 + t * ms, "cam", np.full((4, 4, 3) if t == 100 else (4, 4), t // 50, np.uint8)))
              for t in range(0, 500, 50) for side, late in (("/l", -30 * ms), ("/r", -20 * ms if t == 300 else 2 * ms)) if (t, side) != (200, "/r")]
    bag(monkeypatch, {"/l": IMAGE, "/r": IMAGE, "/imu": IMU}, [m for _, m in sorted(inertial + images, key=lambda x: x[0])])
    # the pair at 300 ms is in the bag 20 ms before the IMU's samples of that time
    traj, notes = odometry.stereo_inertial("x", "c", "i")
    assert traj.T[:, 0, 3].tolist() == [1, 2, 3, 5, 6, 8, 9]               # 0 is older than the IMU, 4 has no partner, 7 follows the hole
    assert traj.stamps[0] == 10**18 + 50 * ms and any("1 images had no partner" in n for n in notes) and any("IMU gap" in n for n in notes)


def test_after_a_blackout_only_one_piece_is_given_out(monkeypatch):
    """Black images from 3 to 9 s of 14, so 3 s are seen before and 5 s after. The two pieces lie in worlds of their own, so the file gets the longer
    one, of 5 s, whose poses fit the known motion after one shift and one yaw. Joined, as they were before, no such fit exists."""
    from test_stereo_inertial import CAMS, fly, motion
    monkeypatch.setattr(odometry.kalibr, "cameras", lambda _: {"cam0": CAMS["cam0"]._replace(topic="/l", t_d=0.0), "cam1": CAMS["cam1"]._replace(topic="/r")})
    monkeypatch.setattr(odometry.kalibr, "imu", lambda _: kalibr.Imu(dict(vio.Noise()._asdict()), 200.0, None))
    (ti, gyro, acc), images = fly(-5.0, 14.0)
    at = lambda t: 10**18 + round(t * 1e9)
    messages = [Measurement("/imu", at(t), "imu", np.r_[w, a]) for t, w, a in zip(ti, gyro, acc)]
    messages += [Measurement(side, at(t), "cam", I * (not 3 <= t < 9)) for t, L, R in images for side, I in (("/l", L), ("/r", R))]
    bag(monkeypatch, {"/l": IMAGE, "/r": IMAGE, "/imu": IMU}, sorted(messages, key=lambda m: m.stamp))
    traj, notes = odometry.stereo_inertial("x", "c", "i")
    t = (traj.stamps - 10**18) / 1e9
    assert abs(t[0] - 9) <= 0.1 and t[-1] == 14
    assert sum("left out: piece 0" in n for n in notes) == 1 and any("0.000 to 2.9" in n for n in notes)
    p = np.array([motion(s, -5.0)[1] for s in t])
    Q = traj.T[0, :3, :3] @ motion(t[0], -5.0)[0].T
    yaw = Rot.from_euler("z", np.arctan2(Q[1, 0] - Q[0, 1], Q[0, 0] + Q[1, 1])).as_matrix()
    assert np.linalg.norm(traj.T[:, :3, 3] - traj.T[0, :3, 3] - (p - p[0]) @ yaw.T, axis=1).max() < 0.03


def test_the_longest_piece_and_what_is_left_out():
    """By hand: keyframes at 0 to 9 s and 20 to 24 s. The first piece saw nothing after 3 s, so it has 4 keyframes, one less than the second."""
    out = [(float(t), None) for t in [*range(10), *range(20, 25)]]
    kept, gone = odometry._longest(out, [0.0, 20.0], [3.0])
    assert [t for t, _ in kept] == [20, 21, 22, 23, 24] and [(a, b) for _, a, b in gone] == [(0, 3)]
    kept, gone = odometry._longest(out[:-2], [0.0, 20.0], [3.0])
    assert [t for t, _ in kept] == [0, 1, 2, 3] and [(a, b) for _, a, b in gone] == [(20, 22), (4, 9)]
