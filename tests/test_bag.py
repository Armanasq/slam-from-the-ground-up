"""slamfoundry.io.bag. Known answers, written down before the first run:

- ROS 2 Humble writes a bag of every type and reads it again in a process of its own (tests/ros2_reference.py): the same number of messages per topic, and
  for every message the same record time, header stamp, frame and values, bit for bit. It holds fields with COUNT 3 and 2, gaps between fields, times
  per point in float32, float64 and uint32, a cloud in rows, one with the bytes the other way round, padded images, and stamps that no float64 can hold
- the same for any ROS 2 recording named in SLAM_BAGS (paths with a colon between them), with the counts of its metadata.yaml as a second answer
- ROS 1: a reader of the file format written here with bz2 and struct only, on robot_localization's test1.bag, which comes with ROS and holds 11865 IMU messages and 989 fixes,
  and on any .bag in SLAM_BAGS. An IMU at rest reads 9.8 m/s^2
- clouds and images laid out by hand, for what ROS 2's own reader does not do: rows with padding, and a COUNT of 0"""
import bz2
import contextlib
import hashlib
import json
import os
import re
import sqlite3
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
    if kind in ("Image", "CompressedImage"):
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
    want = {**dict.fromkeys((k for k in bag.DECODE if "CustomMsg" not in k), 20),                           # ROS has not Livox' messages
            "sensor_msgs/msg/PointCloud2": 12, "sensor_msgs/msg/Image": 42, "sensor_msgs/msg/CompressedImage": 6}
    assert against_ros(tmp_path / "all", tmp_path) == want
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
    with pytest.raises(ValueError, match="'yuv444' is not read"):
        bag._image(image("yuv444", 3, bytes(6)))
    with pytest.raises(ValueError, match="holds 7 bytes"):
        bag._image(image("rgb8", 4, bytes(7)))


COLOUR = 200, 120, 40                                                           # red, green, blue


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("pattern", ["rggb", "bggr", "gbrg", "grbg"])
def test_a_bayer_mosaic_by_hand(pattern, bits):
    """A flat colour seen through the filters that the name lists, first two of the first row and first two of the second: it must come back."""
    pytest.importorskip("cv2")
    scale = 1 if bits == 8 else 256
    tile = np.array([COLOUR["rgb".index(c)] * scale for c in pattern], f"<u{bits // 8}").reshape(2, 2)
    a = np.tile(tile, (4, 5))
    rows = b"".join(r.tobytes() + b"\xff\xff" for r in a)                             # padded
    d = bag._image(image(f"bayer_{pattern}{bits}", a.shape[1] * bits // 8 + 2, rows, 8, 10))
    assert d.shape == (8, 10, 3) and d.dtype == a.dtype and (d[1:-1, 1:-1] == np.multiply(COLOUR, scale)).all()


def bt601(y, u, v):
    """BT.601 with Y from 16 to 235, U and V about 128."""
    c, d, e = y - 16, u - 128, v - 128
    return [min(max(x, 0), 255) for x in (1.164 * c + 1.596 * e, 1.164 * c - 0.392 * d - 0.813 * e, 1.164 * c + 2.017 * d)]


def test_yuv_by_hand():
    """Two pixels that share their U and V, in every order of the bytes, and two rows of them with one U and V for the four of nv12 and nv21."""
    pytest.importorskip("cv2")
    y0, y1, u, v = 81, 180, 90, 200
    want = np.array([bt601(y0, u, v), bt601(y1, u, v)])
    for encoding, b in {"yuv422": [u, y0, v, y1], "uyvy": [u, y0, v, y1], "yuv422_yuy2": [y0, u, y1, v], "yuyv": [y0, u, y1, v]}.items():
        d = bag._image(image(encoding, 6, bytes(b + [255, 255]), 1, 2))
        assert d.shape == (1, 2, 3) and np.abs(d[0] - want).max() <= 1, encoding
    for encoding, uv in {"nv12": [u, v], "nv21": [v, u]}.items():
        d = bag._image(image(encoding, 3, bytes([y0, y1, 255] * 2 + uv + [255]), 2, 2))
        assert d.shape == (2, 2, 3) and np.abs(d - want[None]).max() <= 1, encoding
    with pytest.raises(ValueError, match="a yuv422 image of 3 x 1 pixels"):
        bag._image(image("yuv422", 6, bytes(6), 1, 3))


def compressed(format_, data):
    return Msg(format=format_, data=np.frombuffer(data, np.uint8))


def test_compressed_images_by_hand():
    cv2 = pytest.importorskip("cv2")
    red_first = np.full((16, 24, 3), COLOUR, np.uint8)
    png = cv2.imencode(".png", red_first[..., ::-1])[1].tobytes()                       # OpenCV writes from blue first
    jpg = cv2.imencode(".jpg", red_first[..., ::-1])[1].tobytes()
    for format_ in ("rgb8; png compressed bgr8", "png"):
        assert np.array_equal(bag._compressed(compressed(format_, png)), red_first)
    assert np.abs(bag._compressed(compressed("bgr8; jpeg compressed bgr8", jpg + bytes(3))).astype(int) - red_first).max() <= 3
    assert np.array_equal(bag._compressed(compressed("rgb8; png compressed rgb8", png)), red_first[..., ::-1])          # written red first
    deep = np.random.default_rng(0).integers(0, 65536, (16, 24, 3), np.uint16)
    d = bag._compressed(compressed("rgb16; png compressed bgr16", cv2.imencode(".png", deep[..., ::-1])[1].tobytes()))
    assert d.dtype == np.uint16 and np.array_equal(d, deep)
    grey = np.full((16, 24), 100, np.uint8)
    d = bag._compressed(compressed("mono16; jpeg compressed mono8", cv2.imencode(".jpg", grey)[1].tobytes()))
    assert d.dtype == np.uint16 and (d == 100 * 256).all()
    mosaic = np.tile(np.array([[200, 120], [120, 40]], np.uint8), (4, 5))
    d = bag._compressed(compressed("bayer_rggb8; png compressed ", cv2.imencode(".png", mosaic)[1].tobytes()))
    assert (d[1:-1, 1:-1] == COLOUR).all()


@pytest.mark.parametrize("kind", [".jpg", ".png"])
def test_a_compressed_image_that_is_broken(kind):
    """OpenCV alone gives back a picture for half a JPEG file."""
    cv2 = pytest.importorskip("cv2")
    b = cv2.imencode(kind, np.random.default_rng(0).integers(0, 256, (64, 64), np.uint8))[1].tobytes()
    for bad in (b[:len(b) // 2], b[:-1], b[:len(b) // 2] + bytes(8)):
        with pytest.raises(ValueError, match="cut off or broken"):
            bag._compressed(compressed("mono8", bad))
    with pytest.raises(ValueError, match="only JPEG and PNG are read"):
        bag._compressed(compressed("mono8; tiff compressed ", b"II*\0" + bytes(20)))


def test_compressed_depth_by_hand():
    """12 bytes and a PNG file, as the encoder of compressed_depth_image_transport writes it: metres = 10100 / (value + 1009) for its defaults."""
    cv2 = pytest.importorskip("cv2")
    values = np.array([[0, 1], [9091, 65535]], np.uint16)
    png = cv2.imencode(".png", values)[1].tobytes()
    d = bag._compressed(compressed("32FC1; compressedDepth", struct.pack("<iff", 0, 10100.0, -1009.0) + png))
    assert d.dtype == np.float32 and np.isnan(d[0, 0]) and np.allclose(d.ravel()[1:], [10100 / 1010, 10100 / 10100, 10100 / 66544], rtol=1e-6)
    d = bag._compressed(compressed("16UC1; compressedDepth", struct.pack("<iff", 0, 0, 0) + png))
    assert d.dtype == np.uint16 and np.array_equal(d, values)
    with pytest.raises(ValueError, match="only PNG of 16UC1"):
        bag._compressed(compressed("16UC1; compressedDepth rvl", bytes(20)))
    with pytest.raises(ValueError, match="only JPEG and PNG"):
        bag._compressed(compressed("16UC1; compressedDepth", png))                       # without the 12 bytes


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


# ---------------------------------------------------------------- Livox' own message, packed by hand from its .msg files

POINTS = [(0, 1.5, -2.0, 0.25, 7, 16, 0), (50_000_000, 3.0, 4.0, -1.0, 255, 0, 3), (99_999_999, 0.0, 0.0, 0.0, 0, 0, 5)]     # offset_time x y z reflectivity tag line
MSG_POINT = "uint32 offset_time\nfloat32 x\nfloat32 y\nfloat32 z\nuint8 reflectivity\nuint8 tag\nuint8 line\n"
MSG = "std_msgs/Header header\nuint64 timebase\nuint32 point_num\nuint8 lidar_id\nuint8[3] rsvd\nCustomPoint[] points\n"


def ros1_custom(stamp, points, number):
    head = struct.pack("<IIII", 0, *divmod(stamp, 10**9), 5) + b"livox"
    return head + struct.pack("<QIB3xI", stamp, number, 1, len(points)) + b"".join(struct.pack("<IfffBBB", *p) for p in points)


def cdr_custom(stamp, points, number):
    b = bytearray(struct.pack("<iII", *divmod(stamp, 10**9), 6) + b"livox\0")
    b += bytes(-len(b) % 8) + struct.pack("<QIB3x", stamp, number, 1)
    b += bytes(-len(b) % 4) + struct.pack("<I", len(points))
    for p in points:
        b += bytes(-len(b) % 4) + struct.pack("<IfffBBB", *p)
    return b"\0\1\0\0" + bytes(b)


def livox(path, package, ros2, number=len(POINTS)):
    """A bag with one scan of Livox' driver. ros2: a .db3 as ROS 2 Humble records it, without the definitions of the messages."""
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore
    store, kind = get_typestore(Stores.ROS2_HUMBLE if ros2 else Stores.ROS1_NOETIC), f"{package}/msg/CustomMsg"
    store.register({**get_types_from_msg(MSG_POINT, f"{package}/msg/CustomPoint"), **get_types_from_msg(MSG, kind)})
    if ros2:
        from rosbags.rosbag2 import Writer
        with Writer(path, version=8) as w:
            w.write(w.add_connection("/livox/lidar", kind, typestore=store), STAMP, cdr_custom(STAMP, POINTS, number))
        with contextlib.closing(sqlite3.connect(path / f"{path.name}.db3")) as db, db:
            db.execute("DELETE FROM message_definitions")                       # the writer of rosbags keeps them, Humble's recorder does not
    else:
        from rosbags.rosbag1 import Writer
        with Writer(path) as w:
            w.write(w.add_connection("/livox/lidar", kind, typestore=store), STAMP, ros1_custom(STAMP, POINTS, number))
    return path


@reads_bags
@pytest.mark.parametrize("ros2", [False, True], ids=["ros1", "ros2"])
@pytest.mark.parametrize("package", bag.LIVOX)
def test_the_messages_of_livox_driver(tmp_path, package, ros2):
    f = livox(tmp_path / ("scan" if ros2 else "scan.bag"), package, ros2)
    m, = bag.read(f, "/livox/lidar")
    assert (m.stamp, m.frame) == (STAMP, "livox")
    assert m.data.dtype.names == ("x", "y", "z", "reflectivity", "tag", "line", "offset_time")
    assert [(p["offset_time"], p["x"], p["y"], p["z"], p["reflectivity"], p["tag"], p["line"]) for p in m.data] == POINTS
    assert (bag.point_times(m.data, m.stamp) - STAMP).tolist() == [0, 50_000_000, 99_999_999]
    assert bag.topics(f)["/livox/lidar"].delay == (0.0, 0.0, 0.0)


@reads_bags
def test_a_livox_message_with_points_missing(tmp_path):
    f = livox(tmp_path / "short.bag", "livox_ros_driver2", False, number=4)
    with pytest.raises(ValueError, match="says it has 4 points and has 3"):
        list(bag.read(f, "/livox/lidar"))


# ---------------------------------------------------------------- transforms that move

def tf_bag(path, messages):
    """A ROS 1 bag of TFMessages: (topic, [(parent, child, stamp, xyz, yaw)])."""
    from rosbags.rosbag1 import Writer
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore
    store = get_typestore(Stores.ROS1_NOETIC)
    t, kind = store.types, "tf2_msgs/msg/TFMessage"
    store.register(get_types_from_msg("geometry_msgs/TransformStamped[] transforms", kind))
    with Writer(path) as w:
        c = {}
        for k, (topic, transforms) in enumerate(messages):
            if topic not in c:
                c[topic] = w.add_connection(topic, kind, typestore=store)
            out = [t["geometry_msgs/msg/TransformStamped"](t["std_msgs/msg/Header"](0, t["builtin_interfaces/msg/Time"](*divmod(s, 10**9)), parent), child,
                   t["geometry_msgs/msg/Transform"](t["geometry_msgs/msg/Vector3"](*map(float, xyz)),
                                                    t["geometry_msgs/msg/Quaternion"](0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))))
                   for parent, child, s, xyz, yaw in transforms]
            w.write(c[topic], STAMP + k, store.serialize_ros1(store.types[kind](out), kind))
    return path


def pose(x, y, z, yaw):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_euler("z", yaw).as_matrix(), (x, y, z)
    return T


@reads_bags
def test_transforms_that_move(tmp_path):
    """map -> base drives from the origin to (2, 4, 0) and turns by 1 rad in a second; base -> arm turns the other way; arm -> camera is fixed."""
    a, b = 10**9, 2 * 10**9
    f = tf_bag(tmp_path / "tf.bag", [("/tf", [("map", "base", b, (2, 4, 0), 1.0)]),                                            # not in order
                                     ("/tf", [("map", "base", a, (0, 0, 0), 0.0), ("base", "arm", a, (1, 0, 0), 0.0)]),
                                     ("/tf", [("base", "arm", b, (1, 0, 0), -0.4), ("map", "base", b, (2, 4, 0), 1.0)]),       # said twice alike
                                     ("/tf_static", [("arm", "camera", 0, (0, 0, 0.5), 0.0), ("other", "island", 0, (0, 0, 0), 0.0)])])
    tf = bag.transforms(f)
    want = pose(0.5, 1, 0, 0.25) @ pose(1, 0, 0, -0.1) @ pose(0, 0, 0.5, 0)                          # a quarter of the way
    assert np.allclose(tf.lookup("map", "camera", a + 10**9 // 4), want, rtol=0, atol=1e-12)
    assert np.allclose(tf.lookup("camera", "map", a + 10**9 // 4), np.linalg.inv(want), rtol=0, atol=1e-12)
    for t in (a - 1, b + 1):
        with pytest.raises(LookupError, match="outside"):
            tf.lookup("map", "camera", t)
    with pytest.raises(LookupError, match="different trees"):
        tf.lookup("map", "island", a)
    for bad, message in ((("/tf", [("map", "base", a, (9, 0, 0), 0.0)]), "twice for 1000000000 ns"),
                         (("/tf_static", [("map", "base", a, (0, 0, 0), 0.0)]), "is in /tf_static and in /tf")):
        g = tf_bag(tmp_path / f"{len(message)}.bag", [("/tf", [("map", "base", a, (0, 0, 0), 0.0)]), bad])
        with pytest.raises(ValueError, match=message):
            bag.transforms(g)
    only = tf_bag(tmp_path / "only.bag", [("/tf", [("map", "base", a, (0, 0, 0), 0.0)])])               # no /tf_static: not needed
    assert np.array_equal(bag.transforms(only).lookup("map", "base", a), np.eye(4))


def test_which_topics_the_command_takes(monkeypatch):
    """A camera that records raw and compressed gives the raw ones, as before; Livox' message and compressed images are taken where there is nothing else."""
    from slamfoundry.pipeline import odometry
    raw, packed, cloud_ = "sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage", "livox_ros_driver2/msg/CustomMsg"
    have = {"/l": raw, "/r": raw, "/l/compressed": packed, "/r/compressed": packed, "/livox/lidar": cloud_}
    monkeypatch.setattr(bag, "kinds", lambda path: have)
    assert odometry._topics("x", odometry.IMAGES, [], 2) == ["/l", "/r"]
    assert odometry._topics("x", odometry.IMAGES, ["/l/compressed", "/r/compressed"], 2) == ["/l/compressed", "/r/compressed"]
    assert odometry._topics("x", odometry.CLOUDS, [], 1) == ["/livox/lidar"]
    have = {"/l/compressed": packed, "/r/compressed": packed}
    assert odometry._topics("x", odometry.IMAGES, [], 2) == ["/l/compressed", "/r/compressed"]
    with pytest.raises(ValueError, match="PointCloud2 or .*CustomMsg.* needed"):
        odometry._topics("x", odometry.CLOUDS, [], 1)
