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
        self.out = []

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
