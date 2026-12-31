"""ros2/stereo_inertial_node.py and ros2/lidar_inertial_node.py without ROS, which has a Python of its own: what arrives is given to add, and take and
work are called as the thread of the node calls them.

The stereo node takes one message at a time where odometry.stereo_inertial takes a bag, so the two must give the same poses, bit for bit, on the same
messages: test_stereo_inertial's flight in front of a wall, as Image and Imu messages. The LiDAR-inertial node has no such twin; it is held against a
path that is known here: a room whose walls the points are cut out of, and an IMU that is the path's derivative."""
import importlib.util
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as Msg
from unittest.mock import MagicMock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from slamfoundry import odometry, vio
from slamfoundry.io import tum
from slamfoundry.core.types import Health
from slamfoundry.types import Measurement
from test_odometry import CLOUD, IMAGE, IMU, bag
from test_stereo_inertial import CAMS, fly

ROS2 = Path(__file__).resolve().parents[1] / "ros2"
pytestmark = pytest.mark.skipif(not ROS2.exists(), reason="needs ros2/ of the repository")
T0 = 10**18                                                             # ns


def load(monkeypatch, name, base=object):
    for part in ("rclpy", "rclpy.clock", "rclpy.executors", "rclpy.node", "rclpy.qos", "rclpy.qos_event", "rclpy.utilities", "diagnostic_msgs", "diagnostic_msgs.msg", "geometry_msgs", "geometry_msgs.msg",
                 "nav_msgs", "nav_msgs.msg", "sensor_msgs", "sensor_msgs.msg", "tf2_ros"):
        monkeypatch.setitem(sys.modules, part, MagicMock(Node=base))
    monkeypatch.syspath_prepend(str(ROS2))
    monkeypatch.delitem(sys.modules, "live_node", raising=False)
    spec = importlib.util.spec_from_file_location(name, ROS2 / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def head(ns, frame):
    return Msg(stamp=Msg(sec=ns // 10**9, nanosec=ns % 10**9), frame_id=frame)


def imu_msg(ns, gyro, acc):
    v = lambda x: Msg(x=float(x[0]), y=float(x[1]), z=float(x[2]))
    return Msg(header=head(ns, "imu"), angular_velocity=v(gyro), angular_velocity_covariance=np.zeros(9), linear_acceleration=v(acc),
               linear_acceleration_covariance=np.zeros(9))


def image_msg(ns, im):
    return Msg(header=head(ns, "cam"), height=im.shape[0], width=im.shape[1], encoding="mono8", is_bigendian=0, step=im.shape[1], data=im.tobytes())


def feed(core, messages):
    """What the callbacks and the thread of a node do, with the thread never behind."""
    out = []
    for kind, msg in messages:
        core.add(kind, msg)
        out += work(core)
    return out


def work(core):
    out = []
    while (job := core.take()) is not None:
        out.append(core.work(job))
    return out


# ---------------------------------------------------------------- stereo and IMU

@pytest.fixture(scope="module")
def flight():
    """[(topic, stamp ns, data)] of 4 s from rest, in the order of the stamps, the IMU before the images of its time."""
    (t, gyro, acc), images = fly(1.3)
    ns = lambda s: T0 + int(round(float(s) * 1e9))
    out = [("imu", ns(s), np.r_[w, a]) for s, w, a in zip(t, gyro, acc)]
    out += [(side, ns(s), pair[i]) for s, *pair in images for i, side in enumerate(("left", "right"))]
    return sorted(out, key=lambda m: m[1])


def messages(flight):
    return [(k, imu_msg(t, d[:3], d[3:]) if k == "imu" else image_msg(t, d)) for k, t, d in flight]


def command(monkeypatch, flight):
    """odometry.stereo_inertial on the flight as a bag."""
    monkeypatch.setattr(odometry.kalibr, "cameras", lambda path: {k: v for k, v in CAMS.items()})
    monkeypatch.setattr(odometry.kalibr, "imu", lambda path: odometry.kalibr.Imu(vio.Noise()._asdict(), 200.0, None))
    bag(monkeypatch, {"left": IMAGE, "right": IMAGE, "imu": IMU}, [Measurement(k, t, k, d) for k, t, d in flight])
    return odometry.stereo_inertial("x", "cameras", "imu.yaml", "left", "right", "imu")


def same(core, traj):
    got = core.trajectory()[0]
    return np.array_equal(got.stamps, traj.stamps) and np.array_equal(got.T, traj.T)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_stereo_node_gives_the_poses_of_the_command(monkeypatch, flight):
    node = load(monkeypatch, "stereo_inertial_node")
    traj, _ = command(monkeypatch, flight)
    core = node.Stereo(CAMS)
    out = [r for r in feed(core, messages(flight)) if r]
    assert same(core, traj) and len(traj.T) > 20
    assert not core.trouble() and core.count["received_left"] == 81 and core.count["received_imu"] == 801
    live = [r for r in out if r.T is not None]
    assert live[0].stamp == T0 + 10**9 and live[-1].stamp == T0 + 4 * 10**9 and out[-1].health.state == "ok"
    # what has left the window is in the file as it went out
    for stamp, T, _ in [k for r in out for k in r.keyframes]:
        assert np.array_equal(T, traj.T[list(traj.stamps).index(stamp)])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_order_between_the_topics_does_not_matter(monkeypatch, flight):
    """The camera's messages arrive 0.2 s after the IMU's, and then the IMU's 0.2 s after the camera's: each topic in order, and the same poses."""
    node = load(monkeypatch, "stereo_inertial_node")
    traj, _ = command(monkeypatch, flight)
    for late in ("left", "right"), ("imu",):
        core = node.Stereo(CAMS)
        order = sorted(flight, key=lambda m: m[1] + 2 * 10**8 * (m[0] in late))
        feed(core, messages(order))
        assert same(core, traj) and not core.trouble()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_stereo_node_goes_on_over_what_is_wrong(monkeypatch, flight):
    """An image without its partner, a message out of order, a message without a stamp, an image of another size, and half a second without the IMU."""
    node = load(monkeypatch, "stereo_inertial_node")
    at = lambda s: T0 + int(s * 1e9)
    broken = [m for m in flight if not (m[0] == "right" and m[1] == at(2.0)) and not (m[0] == "imu" and at(2.5) <= m[1] < at(3.0))]
    traj, notes = command(monkeypatch, broken)
    core, out, refused = node.Stereo(CAMS), [], 0
    for k, t, d in broken:
        msg = imu_msg(t, d[:3], d[3:]) if k == "imu" else image_msg(t, d)
        core.add(k, msg)
        if t == at(1.5):
            again = [(k, msg), (k, imu_msg(t - 10**8, d[:3], d[3:]) if k == "imu" else image_msg(t - 10**8, d)),
                     (k, imu_msg(0, d[:3], d[3:]) if k == "imu" else image_msg(0, d))]
            for kind, wrong in again:
                with pytest.raises(ValueError, match="stamp"):
                    core.add(kind, wrong)
                refused += 1
        out += work(core)
    assert same(core, traj)                                             # what was refused changed nothing
    assert refused and sum(v for k, v in core.count.items() if k.startswith("refused_")) == refused
    assert core.count["lonely"] == 1 and any("1 images had no partner" in n for n in notes)
    assert core.count["imu_gaps"] > 0 and core.count["missing_imu"] == 100 and core.count["missing_right"] == 1
    # the IMU's gap hid the motion while too few tracks crossed it: the old piece has ended, and the node goes on to look for a new start
    assert out[-1].stamp == at(4.0) and out[-1].T is None and out[-1].health.why.startswith("given up")
    # an image of another size is refused by the estimator, which the thread of the node catches, and the next one goes on
    core.add("imu", imu_msg(at(4.05), [0, 0, 0], [0, 0, 9.81]))
    for side in "left", "right":
        core.add(side, image_msg(at(4.05), np.zeros((10, 10), np.uint8)))
    with pytest.raises(ValueError, match="calibration"):
        work(core)
    core.add("imu", imu_msg(at(4.1), flight[-3][2][:3] if flight[-3][0] == "imu" else [0, 0, 0], [0, 0, 9.81]))
    for k, _, d in [m for m in flight if m[1] == at(4.0) and m[0] != "imu"]:
        core.add(k, image_msg(at(4.1), d))
    assert work(core)[0].stamp == at(4.1)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_stereo_node_that_is_too_slow_says_what_it_left_out(monkeypatch, flight):
    """Every message is there before the first pair is worked on: keep pairs stay, the others are counted, and the two add up to what came."""
    node = load(monkeypatch, "stereo_inertial_node")
    core = node.Stereo(CAMS, keep=5)
    for kind, msg in messages(flight):
        core.add(kind, msg)
    assert core.waiting() == 5 and core.count["dropped_pairs"] == 76 and core.trouble() == {"dropped_pairs": 76}
    out = work(core)
    assert len(out) == 5 and core.count["pairs"] + core.count["dropped_pairs"] == core.count["received_left"] == 81 and not core.waiting()
    # one side alone does not pile up either
    for s in range(1, 106):
        core.add("left", image_msg(T0 + 5 * 10**9 + s * 10**7, np.zeros((320, 480), np.uint8)))
    assert core.count["lonely"] == 5
    # a callback takes many messages of one topic at once: what one side is ahead by waits for its partner, however few pairs are kept
    core = node.Stereo(CAMS, keep=5)
    for kind, msg in sorted(messages(flight), key=lambda m: ("imu", "left", "right").index(m[0])):
        core.add(kind, msg)
    assert core.count["lonely"] == 0 and core.count["dropped_pairs"] == 76 and core.waiting() == 5


def test_stamps_that_step_over_messages_are_counted(monkeypatch):
    """By hand: steps of 10, but 30 once among the first five and 50 once later, are 2 + 4 messages that never came."""
    node = load(monkeypatch, "stereo_inertial_node")
    core = node.Stereo(CAMS)
    for t in (100, 110, 140, 150, 160, 170, 180, 230, 240):
        core.add("imu", imu_msg(t, [0, 0, 0], [0, 0, 9.81]))
    assert core.count["missing_imu"] == 6 and core.count["received_imu"] == 9
    # more than half of the first steps have lost a message: the short steps still say how long one is
    core = node.Stereo(CAMS)
    for t in (100, 120, 140, 160, 170, 180):
        core.add("imu", imu_msg(t, [0, 0, 0], [0, 0, 9.81]))
    assert core.count["missing_imu"] == 3
    # four of the first five have lost two messages each: counted when the short steps that follow show how long one is
    core, said = node.Stereo(CAMS), []
    for t in (100, 130, 160, 190, 220, 230, 240, 250, 260):
        core.add("imu", imu_msg(t, [0, 0, 0], [0, 0, 9.81]))
        said.append(core.count["missing_imu"])
    assert said[5] == 0 and said[-1] == 8


# ---------------------------------------------------------------- LiDAR and IMU

STILL, SECONDS = 1.5, 9.5                                               # s at rest, s in all
BG_L, NOTHING = np.array([0.004, -0.003, 0.005]), 1e-4                  # the gyro's bias, rad/s; white noise of one sample
T_IL = np.eye(4)                                                        # the LiDAR on the IMU: a quarter turn, tipped, 25 cm ahead and above
T_IL[:3, :3], T_IL[:3, 3] = Rot.from_euler("zy", [90, 10], degrees=True).as_matrix(), (0.2, 0.05, 0.15)


def path(t):
    """R_world_imu and p at t (s, array or number): still and tipped by some degrees, then up to about 1.5 m and 40 degrees away, without a jump
    in velocity or acceleration."""
    s = np.maximum(np.asarray(t, float) - STILL, 0.0)[..., None]
    g = s**3 / (2.0 + s**3)
    p = g * np.concatenate([1.2 * np.sin(0.7 * s), 0.8 * np.sin(1.1 * s), 0.25 * np.sin(1.7 * s)], -1) + [0.5, -0.3, 1.2]
    turn = g * np.concatenate([0.10 * np.sin(1.9 * s), 0.08 * np.sin(1.3 * s + 1), 0.7 * np.sin(0.8 * s)], -1)
    tipped = Rot.from_euler("xy", [5, -4], degrees=True).as_matrix()
    return Rot.from_rotvec(turn).as_matrix() @ tipped, p


def imu_of_the_path(hz=200):
    """What an IMU on the path reads: the turn rate and the specific force in its own axes, from differences of the path, with a bias and a little noise."""
    rng, h = np.random.default_rng(1), 1e-3
    t = np.arange(int(SECONDS * hz) + 1) / hz
    (R0, p0), (R, p), (R1, p1) = path(t - h), path(t), path(t + h)
    W = np.swapaxes(R, 1, 2) @ (R1 - R0) / (2 * h)
    gyro = np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], 1) + BG_L
    acc = np.einsum("nji,nj->ni", R, (p1 - 2 * p + p0) / h**2 + [0, 0, 9.81])
    return [(int(round(s * 1e9)) + T0, w + NOTHING * rng.standard_normal(3), a + NOTHING * 10 * rng.standard_normal(3)) for s, w, a in zip(t, gyro, acc)]


def cloud_msg(ns, P, times=None):
    d = np.zeros(len(P), [(c, "f4") for c in "xyz"] + ([("t", "u4")] if times is not None else []))
    for c, v in zip("xyz", P.T):
        d[c] = v
    if times is not None:
        d["t"] = times
    fields = [Msg(name=n, offset=d.dtype.fields[n][1], datatype={"f4": 7, "u4": 6}[d.dtype[n].str[1:]], count=1) for n in d.dtype.names]
    return Msg(header=head(ns, "lidar"), height=1, width=len(d), fields=fields, is_bigendian=False, point_step=d.itemsize, row_step=d.itemsize * len(d),
               data=d.tobytes())


def room_scans(sweep=False, timed=False, hz=10):
    """[(stamp, message)]: points on the walls of a room of 12 x 8 x 3 m, 5 mm of noise, as the LiDAR sees them from the path. sweep: every point has
    its own time within 0.1 s and is seen from there; timed: the message says that time."""
    rng, out = np.random.default_rng(0), []
    walls = np.concatenate([np.stack([rng.uniform(-6, 6, 4000), rng.choice([-4.0, 4.0], 4000), rng.uniform(0, 3, 4000)], -1),
                            np.stack([rng.choice([-6.0, 6.0], 4000), rng.uniform(-4, 4, 4000), rng.uniform(0, 3, 4000)], -1),
                            np.stack([rng.uniform(-6, 6, 4000), rng.uniform(-4, 4, 4000), rng.choice([0.0, 3.0], 4000)], -1)])
    for k in range(int((SECONDS - 0.2) * hz)):
        P = walls[rng.random(len(walls)) < 0.6]
        s = rng.uniform(0, 0.1, len(P)) if sweep else np.zeros(len(P))
        R, p = path(k / hz + s)
        x = np.einsum("nji,nj->ni", R, P - p)                           # in the IMU's frame
        x = (x - T_IL[:3, 3]) @ T_IL[:3, :3] + 0.005 * rng.standard_normal(x.shape)
        stamp = T0 + k * 10**9 // hz
        out.append((stamp, cloud_msg(stamp, x, np.rint(s * 1e9) if timed else None)))
    return out


def merged(imu, scans):
    """[(kind, message)] in the order of the stamps."""
    out = [(t, "imu", imu_msg(t, w, a)) for t, w, a in imu] + [(t, "points", m) for t, m in scans]
    return [(k, m) for _, k, m in sorted(out, key=lambda m: m[0])]


def off(core):
    """The largest distance (m) and angle (degrees) of a pose from the path at its stamp. The node's world has the IMU's first pose at the origin and
    a yaw of its own, so the path is seen from there; its z is up in both, and a tilt of the node's world counts as an error."""
    traj = core.trajectory()[0]
    R, p = path((traj.stamps - T0) / 1e9)
    Q = traj.T[0, :3, :3] @ R[0].T
    yaw = Rot.from_euler("z", np.arctan2(Q[1, 0] - Q[0, 1], Q[0, 0] + Q[1, 1])).as_matrix()
    dp = np.linalg.norm(traj.T[:, :3, 3] - (p - p[0]) @ yaw.T, axis=1).max()
    dR = max(Rot.from_matrix(T[:3, :3].T @ yaw @ r).magnitude() for T, r in zip(traj.T, R))
    return dp, np.degrees(dR)


def inertial(node, T=T_IL, **kw):
    return node.Inertial(vio.Noise(), T, voxel=0.25, **kw)


@pytest.fixture(scope="module")
def still_scans():
    return imu_of_the_path(), room_scans()


def test_the_lidar_inertial_node_follows_a_known_path(monkeypatch, still_scans):
    """Fixed before the first run: from the second of rest on (scan 10 of 93), every pose within 3 cm and 0.5 degrees of the path, over more than
    1 m of it; and a node told that the LiDAR sits where the IMU does is at least 5 times further off, so that the measure can fail."""
    node = load(monkeypatch, "lidar_inertial_node")
    imu, scans = still_scans
    core = inertial(node)
    out = [r for r in feed(core, merged(imu, scans)) if r]
    dp, dR = off(core)
    traj = core.trajectory()[0]
    print(f"known path: {len(out)} poses, {dp * 100:.2f} cm, {dR:.3f} degrees")
    assert len(out) == len(traj.T) == 83 and traj.stamps[0] == T0 + 10**9 and core.count["no_imu"] == 10
    assert np.linalg.norm(np.diff(traj.T[:, :3, 3], axis=0), axis=1).sum() > 1
    assert dp < 0.03 and dR < 0.5 and all(r.health.state == "ok" for r in out)
    assert core.trouble() == {"no_imu": 10}
    wrong = inertial(node, np.eye(4))
    feed(wrong, merged(imu, scans))
    assert off(wrong)[0] > 5 * dp


def test_a_first_scan_with_three_points_gives_no_pose(monkeypatch, still_scans):
    """The first scan after the rest has three points: no map starts from it, the node says lost and gives no pose, and it goes on with the next."""
    node = load(monkeypatch, "lidar_inertial_node")
    imu, scans = still_scans
    scans = list(scans)
    scans[10] = (scans[10][0], cloud_msg(T0 + 10**9, np.eye(3) * 2))
    core = inertial(node)
    out = [r for r in feed(core, merged(imu, scans)) if r]
    assert out[0].T is None and out[0].health.state == "lost" and "too few points" in out[0].health.why
    assert len(core.trajectory()[0].T) == len(out) - 1 == 82 and out[1].health.state == "ok" and off(core)[0] < 0.03


def test_sweeps_with_a_time_per_point_are_put_where_they_were(monkeypatch, still_scans):
    """The LiDAR moves while it sweeps. With the times the poses are within 4 cm of the path, and further off without them."""
    node = load(monkeypatch, "lidar_inertial_node")
    errors = {}
    for timed in True, False:
        core = inertial(node)
        feed(core, merged(still_scans[0], room_scans(sweep=True, timed=timed)))
        if not timed:                                                   # the best stamp one could guess for a sweep
            core.stamps = [s + 5 * 10**7 for s in core.stamps]
        errors[timed] = off(core)[0]
    print(f"sweeps: {errors[True] * 100:.2f} cm with the times, {errors[False] * 100:.2f} cm without")
    assert errors[True] < 0.04 and errors[False] > 1.5 * errors[True]


def test_the_lidar_inertial_node_goes_on_over_what_is_wrong(monkeypatch, still_scans):
    """Messages out of order, without a stamp and without z, a scan of which no point is in range, and 0.3 s without the IMU while it moves."""
    node = load(monkeypatch, "lidar_inertial_node")
    imu, scans = still_scans
    at = lambda s: T0 + int(s * 1e9)
    core, refused, out = inertial(node), 0, []
    for kind, msg in merged([m for m in imu if not at(4.0) < m[0] < at(4.3)], scans):
        core.add(kind, msg)
        out += [r for r in work(core) if r]
        if msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec == at(3.0) and kind == "points":
            flat, far, unstamped, old = (cloud_msg(at(3.01), np.full((9, 3), 3.0)) for _ in range(4))
            flat.fields = flat.fields[:2]
            far = cloud_msg(at(3.01), np.full((9, 3), 500.0))
            unstamped.header.stamp = Msg(sec=0, nanosec=0)
            old.header.stamp = head(at(2.9), "lidar").stamp
            for wrong, says in (flat, "z"), (far, "no point"), (unstamped, "no stamp"), (old, "does not come after"):
                with pytest.raises((ValueError, KeyError), match=says):
                    core.add("points", wrong)
                refused += 1
            with pytest.raises(ValueError, match="finite"):
                core.add("imu", imu_msg(at(3.02), [np.nan, 0, 0], [0, 0, 9.81]))
    dp, dR = off(core)
    said = [s for r in out for s in r.said if "IMU gap" in s]
    print(f"with a gap: {dp * 100:.2f} cm, {dR:.3f} degrees; {said}")
    assert core.count["refused_points"] == refused == 4 and core.count["refused_imu"] == 1
    assert core.count["imu_gaps"] == len(said) > 0 and core.count["missing_imu"] >= 59
    assert len(out) == 83 and dp < 0.08 and dR < 2


def test_a_lidar_inertial_node_that_is_too_slow_says_what_it_left_out(monkeypatch, still_scans):
    """By count: after 20 scans taken one by one, all the others arrive before the next is worked on, so keep of them stay. Scans that find no IMU wait,
    then give way. And if that happens before the start, the scans that are left are from the motion, and the node says that it cannot start."""
    node = load(monkeypatch, "lidar_inertial_node")
    imu, scans = still_scans
    core, order = inertial(node, keep=5), merged(imu, scans)
    cut = [k for k, _ in order].index("points") + 1
    for _ in range(19):
        cut += [k for k, _ in order[cut:]].index("points") + 1
    assert sum(bool(r) for r in feed(core, order[:cut])) == 10          # 10 of the 20 are in the second of rest
    for kind, msg in order[cut:]:
        core.add(kind, msg)
    assert core.waiting() == 5 and core.count["dropped_scans"] == len(scans) - 20 - 5
    assert len([r for r in work(core) if r]) == 5 and not core.waiting() and off(core)[0] < 0.05
    core = inertial(node, keep=5)
    for kind, msg in order:
        core.add(kind, msg)
    assert not any(work(core)) and core.count["not_at_rest"] == 5
    core = inertial(node, keep=5)
    for stamp, msg in scans:
        core.add("points", msg)
    assert core.take() is None and core.waiting() == 5 and core.count["dropped_scans"] == len(scans) - 5


def test_it_does_not_start_while_the_body_moves(monkeypatch, still_scans):
    """The first seconds of the recording are left out: what is left starts in motion, and no second of it is quiet."""
    node = load(monkeypatch, "lidar_inertial_node")
    imu, scans = still_scans
    core = inertial(node)
    out = feed(core, merged([m for m in imu if m[0] >= T0 + 3 * 10**9], [m for m in scans if m[0] >= T0 + 3 * 10**9]))
    assert not any(out) and core.trajectory() is None and core.count["not_at_rest"] > 30
    assert core.count["not_at_rest"] + core.count["no_imu"] == len(out)


def test_the_imu_between_two_scans(monkeypatch):
    """By hand. Samples every 10: from 5 to 25 the first holds 5, the second 10, the third 5. With 90 without a sample, those are 9 steps of 10
    whose values go linearly from one side to the other, taken at the middle of each."""
    node = load(monkeypatch, "lidar_inertial_node")
    x = np.arange(4.0)[:, None] * np.ones(6)
    gyro, acc, dt, gap = node.held(np.array([0, 10, 20, 30]), x, 5, 25, 10)
    assert np.array_equal(gyro[:, 0], [0, 1, 2]) and np.array_equal(acc[:, 2], [0, 1, 2]) and np.allclose(dt, [5e-9, 1e-8, 5e-9]) and not gap
    gyro, acc, dt, gap = node.held(np.array([0, 10, 100, 110]), x, 0, 100, 10)
    assert len(dt) == 10 and np.allclose(dt, 1e-8) and np.allclose(gyro[1:, 0], 1 + (np.arange(9) + 0.5) / 9) and gap == 9e-8


def test_a_mount_that_is_no_rigid_transform_is_refused_at_the_start(monkeypatch):
    node = load(monkeypatch, "lidar_inertial_node")
    for wrong in 2 * np.eye(4), np.zeros((4, 4)), np.full((4, 4), np.nan), np.eye(3):
        with pytest.raises(ValueError, match="T_IMU_LIDAR"):
            node.Inertial(vio.Noise(), wrong)


# ---------------------------------------------------------------- how sure, and how fast

def motion_of(stamp, mount=np.eye(4), back=0.1):
    """(velocity, rate) of a sensor at `mount` on the path's body, in its own frame, over the `back` s up to stamp (ns)."""
    t = (stamp - T0) / 1e9
    (Ra, pa), (Rb, pb) = path(t - back), path(t)
    Sa, Sb = Ra @ mount[:3, :3], Rb @ mount[:3, :3]
    d = (pb + Rb @ mount[:3, 3]) - (pa + Ra @ mount[:3, 3])
    return Sb.T @ d / back, Rot.from_matrix(Sa.T @ Sb).as_rotvec() / back


@pytest.mark.parametrize("name, mount, back", [("lidar_inertial_node", np.eye(4), 0.002), ("lidar_odometry_node", T_IL, 0.1)])
def test_the_twist_is_the_motion_and_no_covariance_is_zero(monkeypatch, still_scans, name, mount, back):
    """The twist against the derivative of the path, in the frame of the sensor that the pose is of (the IMU's, or the LiDAR's on it); the LiDAR alone
    gives the mean over the step, the filter the value at the scan. The largest errors allowed are a third of the motion there is."""
    node = load(monkeypatch, name)
    core = inertial(node) if name == "lidar_inertial_node" else node.Scans()
    out = [r for r in feed(core, merged(*still_scans) if name == "lidar_inertial_node" else [("points", m) for _, m in still_scans[1]]) if r]
    moving = [r for r in out if r.stamp > T0 + 3 * 10**9]
    want = np.array([np.r_[motion_of(r.stamp, mount, back)] for r in moving])
    error = np.abs(np.array([r.twist for r in moving]) - want)
    print(f"{name}: motion up to {np.abs(want).max(0).round(2)}, twist off by {error.mean(0).round(3)} on average, {error.max(0).round(3)} at most")
    assert error.mean(0)[:3].max() < np.abs(want[:, :3]).max() / 10 and error.mean(0)[3:].max() < np.abs(want[:, 3:]).max() / 10
    assert error.max(0)[:3].max() < np.abs(want[:, :3]).max() / 3 and error.max(0)[3:].max() < np.abs(want[:, 3:]).max() / 3
    for r in out[1:]:
        assert np.all(np.diag(r.cov) > 0) and np.all(np.diag(r.twist_cov) > 0) and np.allclose(r.cov, r.cov.T) and np.all(np.linalg.eigvalsh(r.cov) > 0)


# ---------------------------------------------------------------- what goes out

class Publisher:
    def __init__(self):
        self.sent = []

    def publish(self, msg):
        self.sent.append(msg)


class Node:
    """As much of rclpy.node.Node as the nodes use."""
    params = {}

    def __init__(self, name):
        self.name, self.out, self.log = name, {}, MagicMock()

    def declare_parameter(self, name, default):
        return Msg(value=self.params.get(name, default))

    def create_publisher(self, kind, topic, depth):
        return self.out.setdefault(topic, Publisher())

    def create_subscription(self, *a, **kw):
        pass

    def create_timer(self, period, callback, clock=None):
        self.timer = period, clock

    def get_clock(self):
        return MagicMock()

    def get_logger(self):
        return self.log

    def get_name(self):
        return self.name


class Level:
    OK, WARN, ERROR = 0, 1, 2

    def __init__(self, **kw):
        vars(self).update(kw)


def nodes_of_ros(monkeypatch, live):
    """Give live_node stand-ins that keep what they are given."""
    def odometry_msg(child_frame_id=""):
        return Msg(child_frame_id=child_frame_id, header=Msg(stamp=Msg(sec=0, nanosec=0), frame_id=""), pose=Msg(pose=Msg(position=Msg(), orientation=Msg())),
                   twist=Msg(twist=Msg(linear=Msg(x=0.0, y=0.0, z=0.0), angular=Msg(x=0.0, y=0.0, z=0.0))))
    monkeypatch.setattr(live, "Odometry", odometry_msg)
    monkeypatch.setattr(live, "DiagnosticStatus", Level)
    monkeypatch.setattr(live, "KeyValue", Msg)
    monkeypatch.setattr(live, "DiagnosticArray", lambda status: Msg(status=status, header=Msg()))
    monkeypatch.setattr(live, "TransformBroadcaster", lambda node: Msg(sendTransform=lambda t: None))


def test_health_goes_out_and_the_node_outlives_what_is_wrong(monkeypatch, still_scans, tmp_path):
    """The node with its thread, on the made-up recording: one odometry and one report per scan, an ERROR for a message out of order and for a frame
    that fails, a WARN that names what was left out, and the trajectory file at the end."""
    module = load(monkeypatch, "lidar_inertial_node", Node)
    nodes_of_ros(monkeypatch, sys.modules["live_node"])
    imu, scans = still_scans
    (tmp_path / "imu.yaml").write_text("accelerometer_noise_density: 0.002\naccelerometer_random_walk: 0.003\ngyroscope_noise_density: 0.0002\n"
                                       "gyroscope_random_walk: 0.00002\n")
    params = {"imu_noise": str(tmp_path / "imu.yaml"), "T_imu_lidar": T_IL.ravel().tolist(), "voxel": 0.25, "trajectory": str(tmp_path / "t.txt"),
              "keep": 200}
    monkeypatch.setattr(Node, "params", params)
    node = module.LidarInertialNode()
    messages = merged(imu, scans)
    for kind, msg in messages:
        node.got(kind, msg)
    node.got(*messages[-1])                                             # once more: out of order
    core, work_of_core = node.core, node.core.work
    node.close()
    odometry_out, reports = node.out["odometry"].sent, [m.status[0] for m in node.out["/diagnostics"].sent]
    assert len(odometry_out) == 83 and odometry_out[0].child_frame_id == "imu" and odometry_out[0].header.frame_id == "odom"
    first, last = odometry_out[0], odometry_out[-1]
    assert all(m.pose.covariance.shape == m.twist.covariance.shape == (36,) and m.pose.covariance[::7].min() > 0 for m in odometry_out)
    assert np.array_equal(first.twist.covariance, sys.modules["live_node"].UNKNOWN.ravel())             # no twist before the second scan
    assert last.twist.covariance[0] < 1 and abs(last.twist.twist.linear.x) + abs(last.twist.twist.linear.y) > 0
    assert len(tum.read_trajectory(tmp_path / "t.txt").T) == 83 and work_of_core
    assert [r.level for r in reports].count(Level.ERROR) == 1 and "left out" in next(r for r in reports if r.level == Level.ERROR).message
    of_scans = [r for r in reports if r.level != Level.ERROR]            # from the thread that works; the ERROR may come before or after any of them
    values = [{v.key: v.value for v in r.values} for r in of_scans]
    assert {"share", "lost", "weak", "piece", "why", "state", "waiting", "dropped_scans", "missing_imu"} <= set(values[-1])
    assert values[-1]["state"] == "ok" and of_scans[0].level == Level.WARN and "no_imu 10" in of_scans[0].message and core.count["failed"] == 0


def test_a_camera_that_stops_is_reported_within_a_second(monkeypatch):
    """Only the left images and the IMU arrive: nothing can be worked on, and at the second tick the node says what the images wait for."""
    module = load(monkeypatch, "stereo_inertial_node", Node)
    nodes_of_ros(monkeypatch, sys.modules["live_node"])
    monkeypatch.setattr(module, "kalibr", Msg(cameras=lambda path: CAMS, imu=lambda path: Msg(noise={})))
    monkeypatch.setattr(Node, "params", {"cameras": "chain.yaml", "imu_noise": "imu.yaml"})
    node = module.StereoInertialNode()
    node.got("imu", imu_msg(T0, [0, 0, 0], [0, 0, 9.81]))
    node.got("left", image_msg(T0, np.zeros((320, 480), np.uint8)))
    node.tick()
    node.tick()
    reports = [m.status[0] for m in node.out["/diagnostics"].sent]
    node.close()
    assert [r.level for r in reports] == [Level.WARN] and "no partner" in reports[0].message and reports[0].message.startswith("1 frames wait")


# ---------------------------------------------------------------- only what the estimator stands behind

def a_node(monkeypatch, name="lidar_odometry_node", module=None, **params):
    """(module, node) with publishers that keep what they are given, /tf among them. module: one loaded with Node as its base, if it is to be
    changed first."""
    module = module or load(monkeypatch, name, Node)
    live = sys.modules["live_node"]
    nodes_of_ros(monkeypatch, live)
    tf = Publisher()
    monkeypatch.setattr(live, "TransformBroadcaster", lambda node: Msg(sendTransform=tf.publish))
    monkeypatch.setattr(live, "TransformStamped", lambda header, child_frame_id: Msg(header=header, child_frame_id=child_frame_id,
                                                                                  transform=Msg(translation=Msg(), rotation=None)))
    monkeypatch.setattr(Node, "params", params)
    node = getattr(module, {"lidar_odometry_node": "LidarOdometry", "stereo_inertial_node": "StereoInertialNode"}[name])()
    node.out["/tf"] = tf
    return module, node


def sent(node, topic):
    """[(stamp ns, frame)] of what went out on topic."""
    return [(m.header.stamp.sec * 10**9 + m.header.stamp.nanosec, m.header.frame_id) for m in node.out[topic].sent]


def result(node_module, k, state, piece=0, T=np.eye(4)):
    return sys.modules["live_node"].Result(T0 + k, T, "lidar", Health(state, piece, "" if state == "ok" else "a reason"))


def test_lost_goes_only_where_it_is_not_trusted_and_a_piece_has_its_own_frame(monkeypatch):
    """By hand: six frames, ok, weak, lost, then the same of a new piece."""
    module, node = a_node(monkeypatch)
    for k, (state, piece) in enumerate([("ok", 0), ("weak", 0), ("lost", 0), ("lost", 1), ("weak", 1), ("ok", 2)]):
        node.publish(node.core, result(module, k, state, piece))
    node.close()
    want = [(T0, "odom"), (T0 + 1, "odom"), (T0 + 4, "odom_2"), (T0 + 5, "odom_3")]
    assert sent(node, "odometry") == want == sent(node, "/tf")
    assert sent(node, "odometry_untrusted") == [(T0 + k, f) for k, f in enumerate(["odom"] * 3 + ["odom_2"] * 2 + ["odom_3"])]
    values = [{v.key: v.value for v in m.status[0].values} for m in node.out["/diagnostics"].sent]
    assert [v["state"] for v in values] == ["ok", "weak", "lost", "lost", "weak", "ok"] and [v["piece"] for v in values] == list("000112")


def test_no_piece_number_is_used_twice_after_the_odometry_falls_back(monkeypatch):
    """An old map taken up again brings its piece back. What starts after a clock jump has to lie above the highest piece that went out."""
    module, node = a_node(monkeypatch)
    for k, piece in enumerate([0, 1, 0]):
        node.publish(node.core, result(module, k, "ok", piece))
    assert node.core.next_piece == 2
    node.close()


def test_a_node_told_to_stop_does_so_at_the_first_frame_of_a_new_piece(monkeypatch):
    """A lost frame of the same piece does not stop it; the first of the next one does, lost or not, and nothing of that piece goes out."""
    module, node = a_node(monkeypatch, stop_on_new_piece=True)
    live = sys.modules["live_node"]
    stopped = MagicMock()
    monkeypatch.setattr(live, "try_shutdown", stopped)
    for k, (state, piece) in enumerate([("ok", 0), ("lost", 0), ("ok", 0)]):
        node.publish(node.core, result(module, k, state, piece))
    assert not stopped.called and node.until == float("inf")
    node.publish(node.core, result(module, 3, "lost", 1, None))
    assert stopped.call_count == 1 and node.until == 0 and sent(node, "odometry") == [(T0, "odom"), (T0 + 2, "odom")]
    last = node.out["/diagnostics"].sent[-1].status[0]
    assert last.level == Level.ERROR and "new piece" in last.message and "a reason" in last.message
    node.close()


def blocked_and_elsewhere(scans):
    """45 scans of the room, of which 15 to 17 see nothing of the map (a shell 30 m around the sensor) and those from 28 on are another place: 7 of 10
    of their points moved 30 m along x. So the estimator says lost, and then begins a new piece."""
    rng, out = np.random.default_rng(2), []
    for k, (stamp, msg) in enumerate(scans[:45]):
        d = np.frombuffer(msg.data, [(c, "f4") for c in "xyz"])
        P = np.stack([d[c] for c in "xyz"], 1).astype(float)
        if 15 <= k < 18:
            x = rng.standard_normal(P.shape)
            P = 30 * x / np.linalg.norm(x, axis=1)[:, None]
        elif k >= 28:
            P[rng.random(len(P)) < 0.7] += [30, 0, 0]
        out.append((stamp, cloud_msg(stamp, P)))
    return out


def within_the_motion(stamps, frames, positions):
    """No step of the positions (of the LiDAR, at stamps in ns) between two messages in one frame is longer than the sensor can have gone: its top
    speed on the path times the time between them, and 5 cm for the estimator."""
    R, p = path(np.arange(0, SECONDS, 1e-3))
    top = np.linalg.norm(np.diff(p + R @ T_IL[:3, 3], axis=0), axis=1).max() / 1e-3
    for k in range(1, len(stamps)):
        if frames[k] == frames[k - 1]:
            step = np.linalg.norm(np.subtract(positions[k], positions[k - 1]))
            assert step < top * (stamps[k] - stamps[k - 1]) / 1e9 + 0.05, ((stamps[k] - T0) / 1e9, step)


def test_blocked_scans_and_another_place_in_a_run_of_the_lidar_node(monkeypatch, still_scans):
    """No pose of a blocked scan and none that health calls lost on odometry or /tf; all on odometry_untrusted; every piece in its own frame; no step
    within a frame longer than the motion allows; and no twist in the first message after a silence, which it would take from the correction."""
    module, node = a_node(monkeypatch)
    scans = blocked_and_elsewhere(still_scans[1])
    core, health = node.core, {}
    for _, msg in scans:
        core.add("points", msg)
        r = core.work(core.take())
        health[r.stamp] = r.health
        node.publish(core, r)
    node.close()
    stamps = [s for s, _ in scans]
    out = node.out["odometry"].sent
    at, frames_ = [s for s, _ in sent(node, "odometry")], [f for _, f in sent(node, "odometry")]
    lost = {s for s, h in health.items() if h.state == "lost"}
    assert set(stamps[15:18]) <= lost and not set(at) & lost and sent(node, "/tf") == sent(node, "odometry")
    assert [s for s, _ in sent(node, "odometry_untrusted")] == stamps
    assert frames_ == [f"odom_{health[s].piece + 1}" if health[s].piece else "odom" for s in at]
    assert len(set(frames_)) >= 2 and at[-1] == stamps[-1]
    within_the_motion(at, frames_, [[m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z] for m in out])
    unknown = sys.modules["live_node"].UNKNOWN.ravel()
    after = [k for k in range(1, len(out) - 1) if stamps.index(at[k]) - stamps.index(at[k - 1]) > 1]
    assert after
    for k in after:
        assert np.array_equal(out[k].twist.covariance, unknown) and out[k].twist.twist.linear.x == 0
        assert not np.array_equal(out[k + 1].twist.covariance, unknown)


def test_an_estimator_without_a_pose_has_none_sent(monkeypatch, still_scans):
    """An estimator may refuse a scan to start from: it then has no pose and says lost, and the node sends no pose and keeps no stamp."""
    node = load(monkeypatch, "lidar_odometry_node")
    core = node.Scans()
    core.add("points", still_scans[1][0][1])
    monkeypatch.setattr(node.lio.Odometry, "step", lambda self, *a, **kw: None)
    r = core.work(core.take())
    assert r.T is None and r.health.state == "lost" and not core.stamps and core.trajectory() is None and not core.count["poses"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_stereo_node_over_a_covered_lens(monkeypatch):
    """test_stereo_inertial's flight with the cameras dark from 3 to 9 s, and a piece given up after 1 s of that instead of 5, so that keyframes of
    good times are still in the window then. No odometry of a lost state and none of the dark time after it was said; no keyframe of it; the
    keyframes of each piece in the frame that its odometry had."""
    module = load(monkeypatch, "stereo_inertial_node", Node)
    monkeypatch.setattr(module, "kalibr", Msg(cameras=lambda path: CAMS, imu=lambda path: Msg(noise={})))
    _, node = a_node(monkeypatch, "stereo_inertial_node", module, cameras="chain.yaml", imu_noise="imu.yaml", keep=1000)
    (t, gyro, acc), images = fly(-5.0, 14.0)
    ns = lambda s: T0 + int(round(float(s) * 1e9))
    flight = [("imu", ns(s), np.r_[w, a]) for s, w, a in zip(t, gyro, acc)]
    flight += [(side, ns(s), 0 * pair[i] if 3 <= s < 9 else pair[i]) for s, *pair in images for i, side in enumerate(("left", "right"))]
    core, lost = node.core, set()
    core.est.GIVE_UP = 1.0
    for kind, msg in messages(sorted(flight, key=lambda m: m[1])):
        core.add(kind, msg)
        for r in work(core):
            if r is not None:
                lost |= {r.stamp} if r.health.state == "lost" and r.T is not None else set()   # before a start there is no pose
                node.publish(core, r)
    node.close()
    sec = lambda s: (s - T0) / 1e9
    odo, keys, raw = (sent(node, k) for k in ("odometry", "keyframes", "odometry_untrusted"))
    assert not {s for s, _ in odo} & lost and not [s for s, _ in odo if 3.7 < sec(s) < 9]
    assert [s for s, _ in raw if 3.7 < sec(s) < 4] and {s for s, _ in odo} < {s for s, _ in raw}
    assert {f for s, f in odo if sec(s) < 9} == {"odom"} and {f for s, f in odo if sec(s) >= 9} == {"odom_2"}
    assert not [sec(s) for s, _ in keys if 3.7 < sec(s) < 9] and {f for s, f in keys if sec(s) < 4} == {"odom"}
    assert {f for s, f in keys if sec(s) >= 9} == {"odom_2"} and not {s for s, _ in keys} & lost
    assert len(core.est.pieces) == 2 and len(keys) > 40


# ---------------------------------------------------------------- the clock jumps back

def test_a_clock_that_jumps_back_starts_anew(monkeypatch, still_scans):
    """The same 9 s twice. The first message of the second run is held, the second shows that the clock has jumped, and a new Core that takes both over
    gives the poses of a fresh one, bit for bit. A single message 2 s late is refused and changes nothing."""
    node = load(monkeypatch, "lidar_odometry_node")
    scans = still_scans[1][:30]
    fresh = node.Scans()
    feed(fresh, [("points", m) for _, m in scans])
    core = node.Scans()
    for k, (_, m) in enumerate(scans):
        assert core.add("points", m) == []
        if k == 25:
            assert core.add("points", scans[2][1]) == []                 # 2.3 s late: held
        work(core)
    assert core.count["refused_points"] == 1 and core.count["received_points"] == 30 and core.count["clock_jumps"] == 0
    assert np.array_equal(core.trajectory()[0].T, fresh.trajectory()[0].T)
    assert core.add("points", scans[0][1]) == []
    again = core.add("points", scans[1][1])
    assert again == [("points", scans[0][1]), ("points", scans[1][1])]
    second = node.Scans()
    second.follow(core, again)
    feed(second, again + [("points", m) for _, m in scans[2:]])
    assert np.array_equal(second.trajectory()[0].T, fresh.trajectory()[0].T) and np.array_equal(second.trajectory()[0].stamps, fresh.trajectory()[0].stamps)
    assert second.count is core.count and core.count["clock_jumps"] == 1 and core.count["refused_points"] == 1 and second.run_number == 2


def test_the_jump_of_one_topic_takes_the_others_along(monkeypatch, still_scans):
    """The IMU shows the jump. A scan of the new run that came before it goes to the new Core with it; a scan of the old run that comes after is refused."""
    node = load(monkeypatch, "lidar_inertial_node")
    imu, scans = still_scans
    core = inertial(node)
    feed(core, merged(imu[:600], scans[:30]))                            # 3 s
    assert core.add("points", scans[0][1]) == []
    assert core.add("imu", imu_msg(*imu[0])) == []
    again = core.add("imu", imu_msg(*imu[1]))
    assert [k for k, _ in again] == ["points", "imu", "imu"] or [k for k, _ in again] == ["imu", "points", "imu"]
    second = inertial(node)
    second.follow(core, again)
    for kind, msg in again:
        second.add(kind, msg)
    assert second.waiting() == 1 and second.count["refused_points"] == 0 and second.count["refused_imu"] == 0
    third = inertial(node)                                               # as if the new run's scan had not arrived yet
    third.follow(core, again[-1:])
    with pytest.raises(ValueError, match="before the clock jumped"):
        third.add("points", scans[30][1])
    assert third.add("points", scans[0][1]) == [] and third.waiting() == 1


def test_a_node_writes_each_run_into_its_own_file(monkeypatch, still_scans, tmp_path):
    """The node with its thread: two runs of the same scans give two files with the same bytes; a file that is there is not written over."""
    module = load(monkeypatch, "lidar_odometry_node", Node)
    nodes_of_ros(monkeypatch, sys.modules["live_node"])
    monkeypatch.setattr(Node, "params", {"trajectory": str(tmp_path / "t.txt"), "keep": 200})
    (tmp_path / "t.2.txt").write_text("from an earlier day")
    node = module.LidarOdometry()
    for _ in range(2):
        for _, msg in still_scans[1][:30]:
            node.got("points", msg)
    node.close()
    assert (tmp_path / "t.txt").read_bytes() == (tmp_path / "t.3.txt").read_bytes() and len(tum.read_trajectory(tmp_path / "t.txt").T) == 30
    assert (tmp_path / "t.2.txt").read_text() == "from an earlier day" and not list(tmp_path.glob("*.part"))
    reports = [m.status[0] for m in node.out["/diagnostics"].sent]
    jumped = [r for r in reports if "jumped back" in r.message]
    assert len(jumped) == 1 and jumped[0].level == Level.WARN and "30 poses written" in jumped[0].message
    assert {v.key: v.value for v in reports[-1].values}["piece"] == "1" and node.core.count["clock_jumps"] == 1


def test_what_still_waits_when_time_is_up_is_said(monkeypatch, still_scans, tmp_path, capsys):
    """After hurry, ros2 launch's SIGTERM, close has HURRY seconds. With none, nothing more is worked on, what waits is counted in the last line, and
    nothing hangs."""
    module = load(monkeypatch, "lidar_odometry_node", Node)
    live = sys.modules["live_node"]
    nodes_of_ros(monkeypatch, live)
    monkeypatch.setattr(live, "HURRY", -1.0)
    node = module.LidarOdometry()
    node.hurry()
    for _, msg in still_scans[1][:30]:
        node.got("points", msg)
    node.close()
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("counts: "))
    assert not node.thread.is_alive() and f"waiting {node.core.waiting()}" in line


def test_the_subscriptions_are_bounded_and_losses_are_counted(monkeypatch):
    """With keep 40: 40 images of a side and 4000 IMU samples may wait in ROS, not everything. What the middleware says it lost is counted and warned."""
    module = load(monkeypatch, "stereo_inertial_node", Node)
    live = sys.modules["live_node"]
    nodes_of_ros(monkeypatch, live)
    monkeypatch.setattr(module, "kalibr", Msg(cameras=lambda path: CAMS, imu=lambda path: Msg(noise={})))
    monkeypatch.setattr(Node, "params", {"cameras": "chain.yaml", "imu_noise": "imu.yaml"})
    monkeypatch.setattr(live, "QoSProfile", Msg)
    monkeypatch.setattr(live, "SubscriptionEventCallbacks", Msg)
    subs = {}
    monkeypatch.setattr(Node, "create_subscription", lambda self, kind, topic, callback, qos, event_callbacks: subs.update({topic: (qos, event_callbacks)}))
    node = module.StereoInertialNode()
    assert {k: q.depth for k, (q, _) in subs.items()} == {"imu": 4000, "left": 40, "right": 40}
    assert all(q.history == live.HistoryPolicy.KEEP_LAST for q, _ in subs.values())
    node.got("imu", imu_msg(T0, [0, 0, 0], [0, 0, 9.81]))
    subs["left"][1].message_lost(Msg(total_count_change=3, total_count=3))
    node.tick()
    assert node.core.count["lost_left"] == 3 and "lost_left 3" in node.out["/diagnostics"].sent[-1].status[0].message
    node.close()


def test_help_starts_nothing_and_a_second_interrupt_does_not_cut_the_end_off(monkeypatch, capsys):
    """--help prints what stands at the head of the node and starts nothing. ros2 launch and Ctrl-C both send SIGINT: the one that comes while the
    trajectory is written is ignored. A SIGTERM, as ros2 launch sends to a node that takes long, says to hurry and does not end the process."""
    module = load(monkeypatch, "lidar_odometry_node")
    live = sys.modules["live_node"]
    monkeypatch.setitem(sys.modules, "lidar_odometry_node", module)
    monkeypatch.setattr(sys, "argv", ["node", "--help"])
    live.main(module.LidarOdometry)
    assert "Parameters:" in capsys.readouterr().out and not live.rclpy.init.called
    done, before = [], {n: signal.getsignal(n) for n in (signal.SIGINT, signal.SIGTERM)}

    class Stub:
        def hurry(self, *args):
            done.append("hurry")

        def close(self):
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGTERM)
            done.append("closed")
    monkeypatch.setattr(sys, "argv", ["node"])
    monkeypatch.setattr(live, "ExternalShutdownException", RuntimeError)
    try:
        live.main(Stub)
    finally:
        for n, handler in before.items():
            signal.signal(n, handler)
    assert done == ["hurry", "closed"]


# ---------------------------------------------------------------- silence, the age of the pose, missed deadlines

def on_a_clock(monkeypatch, name="lidar_odometry_node", **params):
    """(module, node, clock): the node started at 100 s of a steady clock that only the test moves, clock[0]. Its thread makes nothing of a frame."""
    module = load(monkeypatch, name, Node)
    live, clock = sys.modules["live_node"], [100.0]
    monkeypatch.setattr(live, "time", Msg(monotonic=lambda: clock[0]))
    if name == "stereo_inertial_node":
        monkeypatch.setattr(module, "kalibr", Msg(cameras=lambda path: CAMS, imu=lambda path: Msg(noise={})))
        params = dict(cameras="chain.yaml", imu_noise="imu.yaml", **params)
    _, node = a_node(monkeypatch, name, module, **params)
    node.core.work = lambda job: None
    return module, node, clock


def until(done):
    end = time.monotonic() + 10
    while not done():
        assert time.monotonic() < end
        time.sleep(0.001)


def scan_at(node, clock, t, stamp):
    """A small scan of stamp (ns) arrives at t, and the thread has taken it."""
    clock[0] = t
    node.got("points", cloud_msg(stamp, 2 * np.eye(3)))
    until(lambda: not node.core.waiting())


def pose(node, clock, t, stamp, state="ok"):
    """The estimate of the scan of stamp goes out at t."""
    clock[0] = t
    node.publish(node.core, sys.modules["live_node"].Result(stamp, np.eye(4), "lidar", Health(state, 0, "" if state == "ok" else "a reason")))


def tick(node, clock, t):
    """[(level, message, values)] of what the timer says at t."""
    clock[0], before = t, len(node.out["/diagnostics"].sent)
    node.tick()
    return [(s.level, s.message, {v.key: v.value for v in s.values}) for s in (m.status[0] for m in node.out["/diagnostics"].sent[before:])]


@pytest.mark.parametrize("phase", (0.0, 0.05, 0.5, 0.95))
def test_a_topic_that_stops_is_an_error_until_it_goes_on(monkeypatch, phase):
    """Fixed before the first run: scans every 0.1 s until 102, each with its pose, and a tick every second. Nothing is said up to 103, the first
    ERROR comes in (103, 104] and one with every tick after it, naming points, with output_age the s since 102. The scans go on at 108: the next
    tick says so once, OK and not stale although the last pose is 6 s old, and the ticks after that are quiet."""
    _, node, clock = on_a_clock(monkeypatch)
    ticks, said = [100 + phase + j for j in range(8)], []
    for k in range(21):
        while ticks and ticks[0] < 100 + k / 10:
            said += tick(node, clock, ticks.pop(0))
        scan_at(node, clock, 100 + k / 10, T0 + k * 10**8)
        pose(node, clock, 100 + k / 10, T0 + k * 10**8)
    assert not said
    for t in ticks:
        got = tick(node, clock, t)
        if t <= 103:
            assert not got, (t, got)
            continue
        (level, message, values), = got
        assert level == Level.ERROR and message == f"no message on points for {t - 102:.1f} s"
        assert values["silent"] == "points" and values["output_age"] == f"{t - 102:.1f}" and "state" not in values
    scan_at(node, clock, 108.0, T0 + 21 * 10**8)
    (level, message, values), = tick(node, clock, 108.01)
    assert level == Level.OK and message == "messages arrive on points" and values["silent"] == "" and "state" not in values
    pose(node, clock, 108.02, T0 + 21 * 10**8)
    scan_at(node, clock, 108.1, T0 + 22 * 10**8)
    assert not tick(node, clock, 108.5)
    node.close()


def test_a_slow_topic_has_a_longer_limit(monkeypatch):
    """Fixed before the first run: scans once a second, up to 0.06 s early or late, and ticks 1.04 s and more after some of them. Nothing is said.
    After the last, at 109.05, nothing up to 114.05 (5 usual steps) and an ERROR by 115.05. A new Core, as after a jump of the clock, keeps the
    limit."""
    _, node, clock = on_a_clock(monkeypatch)
    late = [0, 0, 0.05, -0.02, 0.05, -0.02, 0.05, -0.02, 0.05, 0.05]
    events = [(100 + k + d, k) for k, d in enumerate(late)] + [(100 + k + 0.04, None) for k in range(1, 10)]
    for t, k in sorted(events, key=lambda e: e[0]):
        if k is None:
            assert not tick(node, clock, t), t
        else:
            scan_at(node, clock, t, T0 + k * 10**9)
    for t in (110.04, 111.04, 112.04, 113.04, 114.04):
        assert not tick(node, clock, t)
    (level, message, _), = tick(node, clock, 115.04)
    assert level == Level.ERROR and "points for 6.0 s" in message
    node.core = node.fresh()
    assert node.limit("points") == pytest.approx(5.0)
    node.close()


def test_a_topic_of_which_nothing_comes_is_named(monkeypatch):
    """The stereo node gets the IMU only. Nothing is said at 100.9; from 101.1 both cameras are named, and the one that then sends is said to arrive.
    The timer runs on the steady clock, not on the clock of ROS."""
    _, node, clock = on_a_clock(monkeypatch, "stereo_inertial_node")
    live = sys.modules["live_node"]
    assert node.timer == (1.0, live.Clock.return_value) and live.Clock.call_args.kwargs == {"clock_type": live.ClockType.STEADY_TIME}
    for k in range(12):
        clock[0] = 100 + k / 10
        node.got("imu", imu_msg(T0 + k * 10**8, [0, 0, 0], [0, 0, 9.81]))
    assert not tick(node, clock, 100.9)
    (level, message, values), = tick(node, clock, 101.1)
    assert level == Level.ERROR and values["silent"] == "left, right" and values["output_age"] == "none"
    assert message == "no message yet on left, 1.1 s after the start, no message yet on right, 1.1 s after the start"
    clock[0] = 101.2
    node.got("left", image_msg(T0 + 12 * 10**8, np.zeros((320, 480), np.uint8)))
    (level, message, values), = tick(node, clock, 101.3)
    assert level == Level.ERROR and "messages arrive on left" in message and values["silent"] == "right"
    node.close()


def test_the_limit_of_silence_is_a_parameter(monkeypatch):
    _, node, clock = on_a_clock(monkeypatch, silence=3.0)
    assert not tick(node, clock, 102.9) and tick(node, clock, 103.1)[0][0] == Level.ERROR
    node.close()
    for wrong in 0.0, -1.0, float("nan"), float("inf"):
        with pytest.raises(ValueError, match="silence"):
            a_node(monkeypatch, silence=wrong)


def test_a_slow_estimator_is_late_and_then_stale(monkeypatch):
    """By hand. Scans 0.1 s apart by their stamps; the thread takes 50, 150, 80, 300 and 99 ms for the first five: 2 are late, the second and the
    fourth, each a WARN, and the last latency is 99 ms. Then it is held while scans go on arriving: at 103.0, 0.9 s after the last pose, nothing of
    age is said, at 103.2 an ERROR with state stale. A lost estimator that goes on is not stale; one that then stops is."""
    _, node, clock = on_a_clock(monkeypatch)
    live, gate = sys.modules["live_node"], threading.Semaphore(0)

    def work(job):
        assert gate.acquire(timeout=10)
        return live.Result(job[0], np.eye(4), "lidar", Health("ok", 0, ""))
    node.core.work = work
    for k, latency in enumerate((0.05, 0.15, 0.08, 0.3, 0.099)):
        clock[0] = 100 + k / 2
        node.got("points", cloud_msg(T0 + k * 10**8, 2 * np.eye(3)))
        clock[0] += latency
        gate.release()
        until(lambda: node.done == k + 1)
    reports = [m.status[0] for m in node.out["/diagnostics"].sent]
    values = [{v.key: v.value for v in r.values} for r in reports]
    assert [r.level for r in reports] == [Level.OK, Level.WARN, Level.OK, Level.WARN, Level.OK]
    assert [v["late_frames"] for v in values] == list("01122") and [v["latency_ms"] for v in values] == ["50", "150", "80", "300", "99"]
    assert "late_frames 2" in reports[3].message
    for j in range(12):                                                 # the last pose went out at 102.099
        clock[0] = 102.1 + j / 10
        node.got("points", cloud_msg(T0 + (5 + j) * 10**8, 2 * np.eye(3)))
        if j == 9:
            assert all("state" not in v and "no pose" not in m for _, m, v in tick(node, clock, 103.0))
    (level, message, values), = tick(node, clock, 103.2)
    assert level == Level.ERROR and values["state"] == "stale" and values["output_age"] == "1.1" and values["silent"] == ""
    assert message.startswith("no pose has gone out for 1.1 s")
    gate.release(12)
    until(lambda: node.done == 17)
    for k in range(20):                                                 # lost, and each scan says so: no pose, and not stale
        scan_time, stamp = 103.3 + k / 10, T0 + (20 + k) * 10**8
        clock[0] = scan_time
        node.core.work = lambda job: None
        node.got("points", cloud_msg(stamp, 2 * np.eye(3)))
        pose(node, clock, scan_time, stamp, "lost")
    assert all("state" not in v for _, _, v in tick(node, clock, 105.25))
    for k in range(20):                                                 # the thread stops after it: now it is
        clock[0] = 105.3 + k / 10
        node.got("points", cloud_msg(T0 + (40 + k) * 10**8, 2 * np.eye(3)))
    (level, _, values), = tick(node, clock, 107.2)
    assert level == Level.ERROR and values["state"] == "stale"
    node.close()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_stereo_node_times_its_frames_across_a_time_offset(monkeypatch, flight):
    """A camera clock 5 ms off the IMU's: the estimate is stamped on the IMU's clock, and still carries the latency of its pair, here 200 ms, which
    is more than the 50 ms between pairs."""
    module = load(monkeypatch, "stereo_inertial_node", Node)
    monkeypatch.setattr(module, "kalibr", Msg(cameras=lambda path: dict(CAMS, cam0=CAMS["cam0"]._replace(t_d=0.005)), imu=lambda path: Msg(noise={})))
    _, node = a_node(monkeypatch, "stereo_inertial_node", module, cameras="chain.yaml", imu_noise="imu.yaml", keep=1000)
    live, clock = sys.modules["live_node"], [100.0]
    monkeypatch.setattr(live, "time", Msg(monotonic=lambda: clock[0]))
    for kind, msg in messages(flight):
        node.core.add(kind, msg)                                        # not got: the node's thread sleeps, and the test works
    clock[0] = 100.2
    out = [r for r in work(node.core) if r]
    for r in out:
        node.publish(node.core, r)
    values = [{v.key: v.value for v in m.status[0].values} for m in node.out["/diagnostics"].sent]
    assert len(out) > 70 and [v["latency_ms"] for v in values] == ["200"] * len(out) and node.core.count["late_frames"] == len(out)
    node.close()


@pytest.mark.parametrize("end", ("hurry", "close"))
def test_nothing_is_said_once_the_node_is_being_stopped(monkeypatch, end):
    _, node, clock = on_a_clock(monkeypatch)
    assert tick(node, clock, 105.0)[0][0] == Level.ERROR
    getattr(node, end)()
    assert not tick(node, clock, 110.0)
    pose(node, clock, 110.1, T0)
    assert "no message" not in node.out["/diagnostics"].sent[-1].status[0].message
    node.close()
