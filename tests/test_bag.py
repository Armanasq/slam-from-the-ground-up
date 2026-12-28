"""slamfoundry.io.bag. Known answers, written down before the first run:

- ROS 2 Humble writes a bag of every type and reads it again in a process of its own (tests/ros2_reference.py): the same number of messages per topic, and
  for every message the same record time, header stamp, frame and values, bit for bit. It holds fields with COUNT 3 and 2, gaps between fields, times
  per point in float32, float64 and uint32, a cloud in rows, one with the bytes the other way round, padded images, and stamps that no float64 can hold
- the same for any ROS 2 recording named in SLAM_BAGS (paths with a colon between them), with the counts of its metadata.yaml as a second answer
- ROS 1: a reader of the file format written here with bz2 and struct only, on robot_localization's test1.bag, which comes with ROS and holds 11865 IMU messages and 989 fixes,
  and on any .bag in SLAM_BAGS. An IMU at rest reads 9.8 m/s^2
- clouds and images laid out by hand, for what ROS 2's own reader does not do: rows with padding, and a COUNT of 0"""
import bz2
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace as Msg

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from slamfoundry.io import bag

ROS = Path("/opt/ros/humble/setup.bash")
TEST1 = Path("/opt/ros/humble/share/robot_localization/test/test1.bag")
MINE = [Path(p) for p in os.environ.get("SLAM_BAGS", "").split(":") if p]
needs_ros = pytest.mark.skipif(not ROS.exists(), reason="no ROS 2 Humble here")
other_clock = pytest.mark.filterwarnings("ignore:.*another clock", "ignore:.*headers without a stamp")


def reads_bags(f):
    return pytest.mark.skipif(not __import__("importlib.util").util.find_spec("rosbags"), reason="needs the extra bags")(f)


def ros(*args):
    clean = {k: os.environ[k] for k in ("HOME", "PATH") if k in os.environ} | {"PATH": "/usr/bin:/bin"}
    subprocess.run(["bash", "-c", f'source {ROS}; exec /usr/bin/python3 "$@"', "-", str(Path(__file__).with_name("ros2_reference.py")), *map(str, args)],
                   env=clean, check=True, capture_output=True)


def digest(columns):
    h = hashlib.sha1()
    for c in columns:
        h.update(np.ascontiguousarray(c).tobytes())
    return h.hexdigest()


def same_pose(T, seven):
    return T[:3, 3].tolist() == seven[:3] and np.abs(T[:3, :3] - Rotation.from_quat(np.roll(seven[3:], -1)).as_matrix()).max() < 1e-12


def same_values(kind, d, ref):
    """Whether the data of one message are what ROS read."""
    kind = kind.split("/")[-1]
    if kind == "Imu":
        return d.tolist() == ref
    if kind == "Image":
        return [list(d.shape), str(d.dtype), digest([d])] == ref
    if kind == "CameraInfo":
        return [list(d["size"]), d["model"], d["dist"].tolist(), *(d[k].ravel().tolist() for k in "KRP")] == ref
    if kind == "PointCloud2":                                   # ROS makes a column of every value of a field and numbers them
        columns = {n if d[n].ndim == 1 else f"{n}_{k}": d[n] if d[n].ndim == 1 else d[n][:, k] for n in d.dtype.names for k in range(d[n][:1].size)}
        return [list(d.shape), list(columns), [c.dtype.str for c in columns.values()], digest(columns.values())] == ref
    if kind == "Odometry":
        return same_pose(d["T"], ref[:7]) and [*d["v"], *d["w"], d["child"]] == ref[7:]
    if kind == "PoseStamped":
        return same_pose(d["T"], ref)
    if kind == "NavSatFix":
        return [d["lat"], d["lon"], d["alt"], d["status"]] == ref[:4] and (d["cov"] is None if ref[4] == 0 else d["cov"].ravel().tolist() == ref[5])
    raise AssertionError(kind)


def against_ros(path, tmp_path):
    """Compare a ROS 2 recording message by message; the number of messages compared by type."""
    ros("read", path, tmp_path / "ref.jsonl")
    ref = {}
    for line in (tmp_path / "ref.jsonl").read_text().splitlines():
        topic, *rest = json.loads(line)
        ref.setdefault(topic, []).append(rest)
    found = bag.topics(path)
    meta = (Path(path) / "metadata.yaml").read_text()
    counts = dict(zip(re.findall(r"^ +name: (\S+)", meta, re.M), map(int, re.findall(r"^ {6}message_count: (\d+)", meta, re.M))))
    assert {k: v.messages for k, v in found.items() if v.messages} == {k: len(v) for k, v in ref.items()} == {k: n for k, n in counts.items() if n}
    mine = [k for k, v in found.items() if v.type in bag.DECODE and v.messages]
    done, compared = dict.fromkeys(mine, 0), {}
    for m, late in zip(bag.read(path, *mine), bag.read(path, *mine, record=True), strict=True):
        kind, t, stamp, frame, values = ref[m.sensor_id][done[m.sensor_id]]
        assert (m.stamp, late.stamp, m.frame) == (stamp, t, frame), m.sensor_id
        assert same_values(kind, m.data, values), f"{m.sensor_id} at {stamp}"
        done[m.sensor_id] += 1
        compared[kind] = compared.get(kind, 0) + 1
    assert done == {k: len(ref[k]) for k in mine}
    if "/tf_static" in ref:
        tf = bag.static_transforms(path)
        for parent, child, *seven in (t for m in ref["/tf_static"] for t in m[4]):
            assert same_pose(tf.lookup(parent, child), seven)
    return compared


@needs_ros
@reads_bags
def test_a_bag_that_ros_wrote(tmp_path):
    ros("write", tmp_path / "all")
    assert against_ros(tmp_path / "all", tmp_path) == {**dict.fromkeys((f"{k}" for k in bag.DECODE), 20), "sensor_msgs/msg/PointCloud2": 12, "sensor_msgs/msg/Image": 21}
    m = next(bag.read(tmp_path / "all", "/counts"))
    assert m.data["normal"].shape == (50, 3) and m.data["echo"].shape == (50, 2)
    t = bag.topics(tmp_path / "all")["/imu"]
    assert (t.messages, t.repeated, t.backward, t.unset, t.delay) == (20, 0, 0, 0, (0.003000001,) * 3)
    assert np.isclose(t.rate, 1e9 / 10_000_019) and t.gap == 0.010000019


@needs_ros
@reads_bags
@other_clock
@pytest.mark.parametrize("path", [p for p in MINE if p.suffix != ".bag"], ids=lambda p: p.name)
def test_a_recording_of_my_own(path, tmp_path):
    print(against_ros(path, tmp_path))


# ---------------------------------------------------------------- ROS 1, by the description of its file format

def records(b):
    i = 0
    while i < len(b):
        n = struct.unpack_from("<I", b, i)[0]
        head, j = {}, i + 4
        while j < i + 4 + n:
            size = struct.unpack_from("<I", b, j)[0]
            k, v = b[j + 4:j + 4 + size].split(b"=", 1)
            head[k.decode()], j = v, j + 4 + size
        size = struct.unpack_from("<I", b, j)[0]
        yield head, b[j + 4:j + 4 + size]
        i = j + 4 + size


def ros1(path):
    """(topic, type, record time, bytes) of every message of a ROS 1 bag, without rosbags."""
    b, names = Path(path).read_bytes(), {}
    assert b.startswith(b"#ROSBAG V2.0\n")
    for head, chunk in records(b[13:]):
        if head["op"] != b"\x05":
            continue
        assert head["compression"] in (b"none", b"bz2")
        for h, data in records(bz2.decompress(chunk) if head["compression"] == b"bz2" else chunk):
            c = struct.unpack("<I", h["conn"])[0]
            if h["op"] == b"\x07":
                names[c] = h["topic"].decode(), next(x for x, _ in [re.search(rb"type=([\w/]+)", data).groups() + (0,)]).decode()
            elif h["op"] == b"\x02":
                sec, nsec = struct.unpack("<II", h["time"])
                yield *names[c], sec * 10**9 + nsec, data


def against_the_format(path):
    """Compare the IMU, fixes, poses and images of a ROS 1 bag with the bytes of the file."""
    ref, counts = {}, {}
    for topic, kind, t, b in ros1(path):
        counts[topic] = counts.get(topic, 0) + 1
        if kind.split("/")[1] not in ("Imu", "NavSatFix", "Odometry", "PoseStamped", "Image"):
            continue
        _, sec, nsec, n = struct.unpack_from("<IIII", b)
        ref.setdefault(topic, []).append((t, sec * 10**9 + nsec, b[16:16 + n].decode(), kind.split("/")[1], b[16 + n:]))
    assert {k: v.messages for k, v in bag.topics(path).items()} == counts
    done = dict.fromkeys(ref, 0)
    for m, late in zip(bag.read(path, *ref), bag.read(path, *ref, record=True), strict=True):
        t, stamp, frame, kind, b = ref[m.sensor_id][done[m.sensor_id]]
        assert (late.stamp, m.stamp, m.frame) == (t, stamp, frame)
        if kind == "Imu":
            d = struct.unpack("<37d", b)
            assert m.data.tolist() == [*d[13:16], *d[25:28]]
        elif kind == "NavSatFix":
            status, _, *d, known = struct.unpack("<bH12dB", b)
            assert [m.data[k] for k in ("status", "lat", "lon", "alt")] == [status, *d[:3]] and (m.data["cov"] is None) == (known == 0)
        elif kind == "Image":
            h, w, n = struct.unpack_from("<III", b)
            assert b[12:12 + n] == b"mono8"
            assert m.data.shape == (h, w) and m.data.tobytes() == b[12 + n + 9:]
        else:
            n = struct.unpack_from("<I", b)[0] + 4 if kind == "Odometry" else 0
            x, y, z, *q = struct.unpack_from("<7d", b, n)
            assert same_pose(m.data["T"], [x, y, z, q[3], *q[:3]])
        done[m.sensor_id] += 1
    assert done == {k: len(v) for k, v in ref.items()} and done
    return counts


@reads_bags
@pytest.mark.skipif(not TEST1.exists(), reason="needs the bags of robot_localization")
def test_ros_1():
    assert against_the_format(TEST1) == {"/imu/data": 11865, "/husky_velocity_controller/odom": 3952, "/fix": 989}
    a = np.array([m.data[3:] for m in bag.read(TEST1, "/imu/data")])
    assert 9.6 < np.median(np.linalg.norm(a, axis=1)) < 10.0


@reads_bags
@other_clock
@pytest.mark.parametrize("path", [p for p in MINE if p.suffix == ".bag"], ids=lambda p: p.name)
def test_a_ros_1_recording_of_my_own(path):
    print(against_the_format(path))


# ---------------------------------------------------------------- by hand

def cloud(fields, step, height, width, row, data, big=False):
    return Msg(fields=[Msg(name=n, offset=o, datatype=k, count=c) for n, o, k, c in fields], point_step=step, height=height, width=width, row_step=row,
               data=np.frombuffer(data, np.uint8), is_bigendian=big)


def test_a_recording_that_is_not_there_is_named():
    with pytest.raises(FileNotFoundError, match="^no/such.mcap does not exist$"):
        list(bag.read("no/such.mcap", "/points"))
    with pytest.raises(FileNotFoundError, match="^no/such.mcap does not exist$"):
        bag.topics("no/such.mcap")


def test_points_by_hand():
    """Two rows of two points: x as float32, two values of uint8, one byte of nothing, and three bytes of padding behind each row."""
    b = b"".join(struct.pack("<fBBx", x, y, z) + (b"\xff" * 3 if k % 2 else b"") for k, (x, y, z) in enumerate([(1.5, 1, 2), (2.5, 3, 4), (3.5, 5, 6), (4.5, 7, 8)]))
    fields = [("x", 0, 7, 0), ("ab", 4, 2, 2)]                                                   # a COUNT of 0 is 1
    d = bag._cloud(cloud(fields, 7, 2, 2, 17, b))
    assert d["x"].tolist() == [1.5, 2.5, 3.5, 4.5] and d["ab"].tolist() == [[1, 2], [3, 4], [5, 6], [7, 8]]
    for bad in (cloud(fields, 7, 2, 2, 17, b[:-1]), cloud(fields, 5, 2, 2, 17, b), cloud(fields, 7, 2, 2, 13, b)):
        with pytest.raises(ValueError, match="a cloud of 2 x 2 points"):
            bag._cloud(bad)


def image(encoding, step, data, height=2, width=1, big=0):
    return Msg(encoding=encoding, step=step, data=np.frombuffer(data, np.uint8), height=height, width=width, is_bigendian=big)


def test_images_by_hand():
    assert bag._image(image("bgr8", 4, bytes([3, 2, 1, 0, 6, 5, 4, 0]))).tolist() == [[[1, 2, 3]], [[4, 5, 6]]]          # red first, padding gone
    assert bag._image(image("bgra8", 4, bytes([3, 2, 1, 9]), 1)).tolist() == [[[1, 2, 3, 9]]]
    assert bag._image(image("16UC1", 2, bytes([1, 0, 0, 1]), big=1)).tolist() == [[256], [1]]
    with pytest.raises(ValueError, match="'bayer_rggb8' is not read"):
        bag._image(image("bayer_rggb8", 1, bytes(2)))
    with pytest.raises(ValueError, match="holds 7 bytes"):
        bag._image(image("rgb8", 4, bytes(7)))


def test_a_sensor_that_is_not_there():
    v, some = Msg(x=1.0, y=2.0, z=3.0), np.zeros(9)
    none = np.r_[-1.0, np.zeros(8)]
    d = bag._imu(Msg(angular_velocity=v, angular_velocity_covariance=some, linear_acceleration=v, linear_acceleration_covariance=none))
    assert d[:3].tolist() == [1, 2, 3] and np.isnan(d[3:]).all()


def test_a_rotation_that_nobody_filled():
    zero = Msg(x=0.0, y=0.0, z=0.0, w=0.0)
    with pytest.raises(ValueError, match="has not the length 1"):
        bag._T(zero, zero)


STAMP = 1_700_000_000_123_456_789


@pytest.mark.parametrize("name, kind, values, expect", [
    ("time", "f4", [0.0, 0.05, 0.1], [0, 50_000_000, 100_000_000]),                    # Velodyne: seconds after the stamp
    ("time", "f4", [-0.1, -0.05, 0.0], [-100_000_000, -50_000_000, 0]),
    ("t", "u4", [0, 7, 99_999_999], [0, 7, 99_999_999]),                                # Ouster: nanoseconds after the stamp
    ("timestamp", "f8", [1_700_000_000.125, 1_700_000_000.25], [1_543_211, 126_543_211]),    # absolute seconds
    ("timestamp", "u8", [STAMP - 5, STAMP + 90_000_001], [-5, 90_000_001]),             # absolute nanoseconds, exact
    ("time", "f4", [0.0, 0.0], [0, 0]),                                                 # a simulator that fires all at once
])
def test_the_time_of_a_point(name, kind, values, expect):
    p = np.array([(v,) for v in values], [(name, kind)])
    got = bag.point_times(p, STAMP)
    assert got.dtype == np.int64 and np.abs(got - STAMP - expect).max() <= (0 if kind[0] == "u" else 10 if kind == "f4" else 0)


@pytest.mark.parametrize("name, kind, values, unit, message", [
    ("t", "u4", [0, 100_000], None, "spans 0.0001 s"),                                  # microseconds read as nanoseconds
    ("time", "f4", [0.0, 100.0], None, "spans 100 s"),                                  # milliseconds read as seconds
    ("timestamp", "f4", [1.7e9, 1.7e9], None, "too coarse"),                            # an absolute time in a float32
    ("timestamp", "f8", [12.0, 12.1], None, "another clock than the header"),
    ("time", "f8", [0.0, np.nan], None, "not finite"),
    ("time", "f8", [0.0, 1e11], None, "spans 1e.11 s"),                                 # more than int64 holds
    ("ring", "u2", [0, 1], None, "no time per point in the fields ring"),
])
def test_a_time_that_cannot_be_right(name, kind, values, unit, message):
    with pytest.raises(ValueError, match=message):
        bag.point_times(np.array([(v,) for v in values], [(name, kind)]), STAMP, unit=unit)


def test_a_time_with_its_unit():
    p = np.array([(0,), (100_000,)], [("t", "u4")])
    assert (bag.point_times(p, STAMP, unit=1000) - STAMP).tolist() == [0, 100_000_000]
    p = np.array([(1.7e18,), (1.7e18 + 1e8,)], [("timestamp", "f8")])                                         # Livox: nanoseconds in a float64
    assert (bag.point_times(p, STAMP, unit=1) - 1_700_000_000 * 10**9).tolist() == [0, 100_000_000]


# ---------------------------------------------------------------- clocks and mistakes

def written(path, stamps, late=0, topic="/imu"):
    """A ROS 1 bag with an IMU message per header stamp, recorded `late` ns after 1.7e18 + k * 10 ms."""
    from rosbags.rosbag1 import Writer
    from rosbags.typesys import Stores, get_typestore
    store = get_typestore(Stores.ROS1_NOETIC)
    t = store.types
    v, z = t["geometry_msgs/msg/Vector3"](0.0, 0.0, 9.8), np.zeros(9)
    with Writer(path) as w:
        c = w.add_connection(topic, "sensor_msgs/msg/Imu", typestore=store)
        for k, s in enumerate(stamps):
            h = t["std_msgs/msg/Header"](0, t["builtin_interfaces/msg/Time"](*divmod(s, 10**9)), "imu")
            m = t["sensor_msgs/msg/Imu"](h, t["geometry_msgs/msg/Quaternion"](0.0, 0.0, 0.0, 1.0), z, v, z, v, z)
            w.write(c, 1_700_000_000 * 10**9 + k * 10**7 + late, store.serialize_ros1(m, "sensor_msgs/msg/Imu"))
    return path


@reads_bags
def test_a_simulated_clock_is_reported(tmp_path):
    f = written(tmp_path / "sim.bag", [15 * 10**9 + k * 10**7 for k in (0, 1, 2, 2, 5, 4)])
    with pytest.warns(RuntimeWarning, match=r"another clock than the recorder's: /imu 1699999985.0\d\d s behind"):
        t = bag.topics(f)["/imu"]
    assert (t.messages, t.repeated, t.backward, t.unset) == (6, 1, 1, 0) and np.isclose(t.gap, 0.03) and np.isclose(t.rate, 100)
    with pytest.warns(RuntimeWarning, match="another clock"):
        assert [m.stamp for m in bag.read(f, "/imu")][:2] == [15 * 10**9, 15_010_000_000]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert next(bag.read(f, "/imu", record=True)).stamp == 1_700_000_000 * 10**9                         # asked for: nothing to report


@reads_bags
def test_a_header_that_nobody_filled(tmp_path):
    f = written(tmp_path / "zero.bag", [0, 0, 0])
    with pytest.warns(RuntimeWarning, match=r"headers without a stamp: /imu \(3 of 3\)"):
        assert bag.topics(f)["/imu"].delay is None
    with pytest.raises(ValueError, match="record=True takes the time of recording"):
        list(bag.read(f, "/imu"))
    assert [m.stamp % 10**9 for m in bag.read(f, "/imu", record=True)] == [0, 10**7, 2 * 10**7]


@reads_bags
def test_a_topic_that_is_not_there(tmp_path):
    f = written(tmp_path / "a.bag", [1_700_000_000 * 10**9])
    with pytest.raises(ValueError, match="has no topic /lidar; it has /imu"):
        next(bag.read(f, "/lidar"))


def test_without_rosbags():
    """slamfoundry imports, and the error names the extra."""
    code = "import sys; sys.modules['rosbags'] = None\nfrom slamfoundry.io import bag\ntry: bag.topics('a.bag')\nexcept ImportError as e: print(e)"
    assert "extra `bags`" in subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
