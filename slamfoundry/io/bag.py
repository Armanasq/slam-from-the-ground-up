"""ROS 1 and ROS 2 bags, read without ROS through the package `rosbags`, which only this module needs: the extra `bags` of slamfoundry.
A path is a .bag file (ROS 1), or the folder of a ROS 2 recording, or its .mcap or .db3 file.

Look at a recording first, then read it:

    for name, t in bag.topics(path).items():
        print(name, t)
    for m in bag.read(path, "/imu/data", "/lidar/points"):
        m.sensor_id, m.stamp, m.frame, m.data              # topic, int64 ns, frame_id, and what the table at DECODE says

Compressed, Bayer and YUV images need OpenCV as well. The transforms between the frames of the robot come from `static_transforms` and `transforms`.

Two clocks. A message carries the stamp of the sensor in its header, and the bag keeps the time at which the recorder received it. The second is
later by the time the message travelled, and with simulated time, or a device that counts from its own start, the two have nothing in common.
Stamps here are those of the header, as integers. The record time comes only when it is asked for (record=True). If the two are more
than CLOCK apart, or the header was never filled, a warning says so; a clock that is wrong by less looks like a slow message."""
import re
import struct
import warnings
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple
import numpy as np
from ..core.frames import TransformBuffer
from ..core.pose import quat_to_R
from ..core.time import NS, int_ns
from ..core.types import Measurement

CLOCK = 1 * NS          # header and record time further apart than this are taken for different clocks: a message seldom waits a second to be recorded


class Topic(NamedTuple):
    """What `topics` finds. The times are seconds and concern the header stamps, in the order of recording; for messages without a header, the record times."""
    type: str
    messages: int
    rate: float         # Hz, 1 / the median step
    gap: float          # the longest step
    repeated: int       # stamps equal to the one before
    backward: int       # stamps earlier than the one before
    unset: int          # headers with stamp 0
    delay: tuple        # least, median and largest record time minus header stamp, or None without a header


# ---------------------------------------------------------------- what the messages hold

def _T(p, q):
    if not abs(q.x**2 + q.y**2 + q.z**2 + q.w**2 - 1) < 0.01:                # all zero, say, because nobody filled it
        raise ValueError(f"a pose whose quaternion ({q.x:g}, {q.y:g}, {q.z:g}, {q.w:g}) has not the length 1")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_to_R([q.w, q.x, q.y, q.z]), (p.x, p.y, p.z)
    return T


def _v(v):
    return np.array([v.x, v.y, v.z])


def _imu(m):
    parts = (m.angular_velocity, m.angular_velocity_covariance), (m.linear_acceleration, m.linear_acceleration_covariance)
    return np.concatenate([_v(v) if cov[0] != -1 else np.full(3, np.nan) for v, cov in parts])


def _cv2():
    try:
        import cv2
    except ImportError as e:
        raise ImportError(f"compressed, Bayer and YUV images need OpenCV: pip install 'opencv-python-headless' ({e})") from e
    return cv2


BAYER = dict(rggb="BG", bggr="RG", gbrg="GR", grbg="GB")         # OpenCV names a pattern by the second and third pixel of its second row, ROS by the first two of the first
YUV = {"yuv422": "UYVY", "uyvy": "UYVY", "yuv422_yuy2": "YUY2", "yuyv": "YUY2", "nv12": "NV12", "nv21": "NV21"}


def _demosaic(a, pattern):
    if not a.size:
        raise ValueError(f"an empty image {a.shape} cannot be demosaiced")
    cv2 = _cv2()
    return cv2.cvtColor(a, getattr(cv2, f"COLOR_Bayer{BAYER[pattern]}2RGB"))


def _yuv(m):
    """RGB by BT.601 with Y from 16 to 235, as cv_bridge converts. nv12 and nv21 have height rows of Y and then height / 2 rows of U and V."""
    cv2, planar = _cv2(), m.encoding.startswith("nv")
    rows, used = m.height * 3 // 2 if planar else m.height, m.width * (1 if planar else 2)
    if not m.width or not m.height or m.width % 2 or planar and m.height % 2 or m.step < used or len(m.data) != m.step * rows:
        raise ValueError(f"a {m.encoding} image of {m.width} x {m.height} pixels in rows of {m.step} bytes holds {len(m.data)} bytes")
    a = np.ndarray((rows, m.width) if planar else (rows, m.width, 2), "u1", m.data, strides=(m.step, 1) if planar else (m.step, 2, 1))
    return cv2.cvtColor(np.ascontiguousarray(a), getattr(cv2, f"COLOR_YUV2RGB_{YUV[m.encoding]}"))


def _image(m):
    if m.encoding in YUV:
        return _yuv(m)
    named = {"mono": 1, "rgb": 3, "bgr": 3, "rgba": 4, "bgra": 4}
    bayer = re.fullmatch(r"bayer_(rggb|bggr|gbrg|grbg)(8|16)", m.encoding)
    e = re.fullmatch(r"(8|16|32|64)([USF])C(\d+)", m.encoding) or re.fullmatch(r"(mono|rgba?|bgra?)(8|16)", m.encoding)
    if not e and not bayer:
        raise ValueError(f"image encoding {m.encoding!r} is not read here, only mono, rgb(a), bgr(a), Bayer, YUV 4:2:2, nv12, nv21 and the plain ones such as 16UC1")
    bits, kind, channels = (bayer[2], "U", 1) if bayer else (e[2], "U", named[e[1]]) if e[1] in named else (e[1], e[2], int(e[3]))
    size = int(bits) // 8
    if m.step < m.width * channels * size or len(m.data) != m.step * m.height:
        raise ValueError(f"an image of {m.height} rows of {m.step} bytes, {m.width} x {channels} x {size} bytes used, holds {len(m.data)} bytes")
    a = np.ndarray((m.height, m.width, channels), f"{'<>'[m.is_bigendian]}{ {'U': 'u', 'S': 'i', 'F': 'f'}[kind]}{size}", m.data, strides=(m.step, channels * size, size))
    if m.encoding.startswith("bgr"):
        a = a[..., [2, 1, 0, 3][:channels]]
    a = np.array(a[..., 0] if channels == 1 else a, a.dtype.newbyteorder("="), order="C")
    return _demosaic(a, bayer[1]) if bayer else a


def _decompress(data):
    """The pixels of a JPEG or PNG file, channels as OpenCV orders them. ValueError for anything else and for a file that does not reach its end:
    of half a JPEG file OpenCV gives back an image with no more than a remark on stderr. Bytes damaged inside a JPEG file cannot be seen: it has no checksum."""
    cv2 = _cv2()
    jpeg = data.startswith(b"\xff\xd8\xff")
    if not jpeg and not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"a compressed image that begins {data[:8]!r}: only JPEG and PNG are read")
    whole = data.rstrip(b"\0").endswith(b"\xff\xd9") if jpeg else data.endswith(b"IEND\xaeB`\x82")          # some cameras pad a JPEG file with zeros
    a = None
    if whole:
        try:
            a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        except cv2.error:
            pass
    if a is None:
        raise ValueError(f"a {'JPEG' if jpeg else 'PNG'} image of {len(data)} bytes that is cut off or broken")
    return a


def _compressed(m):
    """A CompressedImage as image_transport writes it: format "bgr8; jpeg compressed bgr8", or only "jpeg" from other drivers."""
    encoding, _, how = (s.strip() for s in m.format.partition(";"))
    data = bytes(m.data)
    if "compressedDepth" in how:                          # 12 bytes (int32 kind, float32 a, float32 b) and then a PNG file of uint16
        if "rvl" in how or encoding not in ("16UC1", "mono16", "32FC1"):
            raise ValueError(f"compressed depth of format {m.format!r} is not read, only PNG of 16UC1, mono16 and 32FC1")
        a = _decompress(data[12:])
        if a.ndim != 2 or a.dtype != np.uint16:
            raise ValueError(f"compressed depth holds an image {a.shape} {a.dtype}, not one channel of uint16")
        if encoding != "32FC1":
            return a
        qa, qb = np.frombuffer(data, "<f4", 2, 4)         # inverse depth: metres = a / (value - b), and 0 is no depth
        with np.errstate(divide="ignore"):
            return np.where(a == 0, np.float32(np.nan), qa / (a.astype(np.float32) - qb))
    a = _decompress(data)
    if a.dtype == np.uint8 and re.fullmatch(r"(mono|rgba?|bgra?|bayer_\w{4})16|16UC\d", encoding):          # JPEG has 8 bits: back to 16 as image_transport does
        a = a.astype(np.uint16) << 8
    if a.ndim == 3 and a.shape[2] >= 3 and "compressed rgb" not in how:        # "compressed rgb8": the file was written with red first
        return np.ascontiguousarray(a[..., [2, 1, 0, 3][:a.shape[2]]])
    bayer = re.fullmatch(r"bayer_(rggb|bggr|gbrg|grbg)(8|16)", encoding)
    return _demosaic(a, bayer[1]) if bayer and a.ndim == 2 else a


def _camera(m):
    d, k, r, p = (np.array(getattr(m, n) if hasattr(m, n) else getattr(m, n.lower()), float) for n in "DKRP")         # ROS 1 has capitals
    return dict(size=(m.width, m.height), model=m.distortion_model, dist=d, K=k.reshape(3, 3), R=r.reshape(3, 3), P=p.reshape(3, 4))


POINT = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}            # PointField's numbers for its types


def _cloud(m):
    unknown = [f.name for f in m.fields if f.datatype not in POINT]
    if unknown:
        raise ValueError(f"the point fields {unknown} have a type that PointField does not know")
    names = [f.name or f"unnamed{i}" for i, f in enumerate(m.fields)]
    kinds = [np.dtype((POINT[f.datatype], (f.count,)) if f.count > 1 else POINT[f.datatype]) for f in m.fields]          # a COUNT of 0 is 1, as in PCL
    ends = [f.offset + k.itemsize for f, k in zip(m.fields, kinds)]
    if max(ends, default=0) > m.point_step or m.height > 1 and m.row_step < m.width * m.point_step \
            or len(m.data) != (m.row_step * m.height if m.height > 1 else m.width * m.point_step):
        raise ValueError(f"a cloud of {m.height} x {m.width} points of {m.point_step} bytes, rows of {m.row_step}, fields up to byte {max(ends, default=0)}, "
                         f"holds {len(m.data)} bytes")
    raw = np.dtype(dict(names=names, formats=[k.newbyteorder("<>"[m.is_bigendian]) for k in kinds], offsets=[f.offset for f in m.fields], itemsize=m.point_step))
    a = np.ndarray((m.height, m.width), raw, m.data, strides=(m.row_step, m.point_step)).reshape(-1)
    return a.astype(list(zip(names, kinds)))


LIVOX = ("livox_ros_driver", "livox_ros_driver2", "livox_interfaces")             # the packages that have a CustomMsg, all of one layout
LIVOX_POINT = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("reflectivity", "u1"), ("tag", "u1"), ("line", "u1"), ("offset_time", "u4")]


def _livox(m):
    if m.point_num != len(m.points):
        raise ValueError(f"a Livox message that says it has {m.point_num} points and has {len(m.points)}")
    # one Python object per point; if that is too slow, take the columns from the bytes of the message
    return np.array([(p.x, p.y, p.z, p.reflectivity, p.tag, p.line, p.offset_time) for p in m.points], LIVOX_POINT)


def _odometry(m):
    return dict(T=_T(m.pose.pose.position, m.pose.pose.orientation), child=m.child_frame_id, v=_v(m.twist.twist.linear), w=_v(m.twist.twist.angular))


def _fix(m):
    return dict(lat=m.latitude, lon=m.longitude, alt=m.altitude, status=m.status.status,
                cov=np.array(m.position_covariance).reshape(3, 3) if m.position_covariance_type else None)


DECODE = {
    # (6,): gyro rad/s, accelerometer m/s^2, along the axes of the frame. NaN for a sensor that the message says it has not
    "sensor_msgs/msg/Imu": _imu,
    # (h, w) or (h, w, 3 or 4), in the type of the message. Colour is always RGB; Bayer and YUV images are converted to it with OpenCV.
    # Depth is as sent: by ROS custom 16UC1 in mm, 32FC1 in m
    "sensor_msgs/msg/Image": _image,
    # the same, from a JPEG or PNG file, or from the compressedDepth transport of image_transport
    "sensor_msgs/msg/CompressedImage": _compressed,
    # size (width, height), model, dist, K, and R and P of the rectified camera. ROS says plumb_bob where slamfoundry.camera says radtan
    "sensor_msgs/msg/CameraInfo": _camera,
    # one row per point, in the order of the message, with its fields by name: d["x"], or d["name"][:, k] where a field holds several values.
    # np.stack([d[k] for k in "xyz"], 1) gives (N, 3). Points without a return may be NaN or zero. For the time of each point see point_times
    "sensor_msgs/msg/PointCloud2": _cloud,
    # T takes coordinates in `child` to the frame of the message; v m/s and w rad/s of the child, along its own axes
    "nav_msgs/msg/Odometry": _odometry,
    "geometry_msgs/msg/PoseStamped": lambda m: dict(T=_T(m.pose.position, m.pose.orientation)),
    # degrees, and metres above the ellipsoid; status below 0 is no fix; cov in m^2, east north up, or None where unknown
    "sensor_msgs/msg/NavSatFix": _fix,
    # one row per point: x, y, z (m), reflectivity, tag, line, and offset_time in ns, which the driver counts from the stamp of the header
    **{f"{package}/msg/CustomMsg": _livox for package in LIVOX},
}


# ---------------------------------------------------------------- reading

def _open(path):
    try:
        from rosbags.highlevel import AnyReader
        from rosbags.typesys import Stores, get_types_from_msg, get_typestore
    except ImportError as e:
        raise ImportError(f"to read bags slamfoundry needs the package rosbags, its extra `bags`: pip install 'rosbags==0.11.11' ({e})") from e
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} does not exist")
    store = get_typestore(Stores.ROS2_HUMBLE)                        # for bags without definitions: ROS 2 before Iron, in .db3
    for p in LIVOX:                                                  # which does not have Livox' messages
        point = "uint32 offset_time\nfloat32 x\nfloat32 y\nfloat32 z\nuint8 reflectivity\nuint8 tag\nuint8 line\n"
        store.register({**get_types_from_msg(point, f"{p}/msg/CustomPoint"), **get_types_from_msg(
            "std_msgs/Header header\nuint64 timebase\nuint32 point_num\nuint8 lidar_id\nuint8[3] rsvd\nCustomPoint[] points\n", f"{p}/msg/CustomMsg")})
    return AnyReader([Path(path)], default_typestore=store)


def _choose(bag, path, names):
    missing = set(names) - set(bag.topics)
    if missing:
        raise ValueError(f"{path} has no topic {', '.join(sorted(missing))}; it has {', '.join(sorted(bag.topics))}")
    return [c for c in bag.connections if c.topic in names]


def _ns(stamp):
    return stamp.sec * NS + stamp.nanosec


def _other_clock(path, delays):
    warnings.warn(f"{path}: the header stamps are on another clock than the recorder's: "
                  + ", ".join(f"{k} {d / NS:.3f} s" for k, d in delays.items())
                  + " behind it. Simulated time, or a device that keeps its own? Topics can be compared in time only if they share a clock", RuntimeWarning, stacklevel=3)


def kinds(path):
    """{topic: message type}, without reading the messages."""
    with _open(path) as bag:
        return {c.topic: c.msgtype for c in bag.connections}


def topics(path):
    """{topic: Topic} of a whole bag, which is read once from end to end. RuntimeWarning for headers that were not filled and for a clock that
    is not the recorder's, with the difference of each topic: two topics whose differences are not alike are not on one clock either."""
    with _open(path) as bag:
        seen = {c.topic: (c.msgtype, [], []) for c in bag.connections}
        headed = {c.msgtype: c.msgtype in (defs := bag.typestore.fielddefs) and next(iter(defs[c.msgtype][1]), ("", 0))[0] == "header" for c in bag.connections}
        for c, t, raw in bag.messages():                 # the stamp comes from the bytes: to decode every event of an event camera takes minutes
            _, record, header = seen[c.topic]
            record.append(t)
            if headed[c.msgtype]:
                sec, nsec = struct.unpack_from("<II" if not bag.is2 or raw[1] & 1 else ">II", raw, 4)
                header.append(sec * NS + nsec)
    out = {}
    for name, (kind, record, header) in sorted(seen.items()):
        record, header = np.array(record, np.int64), np.array(header, np.int64)
        s = header if len(header) else record
        step, late = np.diff(s), (record - header)[header != 0] if len(header) else []
        out[name] = Topic(kind, len(s), float(NS / np.median(step[step > 0])) if (step > 0).any() else 0.0, float(step.max(initial=0) / NS), int((step == 0).sum()),
                          int((step < 0).sum()), int((header == 0).sum()), tuple(float(f(late)) / NS for f in (np.min, np.median, np.max)) if len(late) else None)
    unset = [f"{k} ({t.unset} of {t.messages})" for k, t in out.items() if t.unset]
    if unset:
        warnings.warn(f"{path}: headers without a stamp: {', '.join(unset)}", RuntimeWarning, stacklevel=2)
    other = {k: t.delay[1] * NS for k, t in out.items() if t.delay and abs(t.delay[1]) * NS > CLOCK}
    if other:
        _other_clock(path, other)
    return out


def read(path, *names, record=False):
    """The messages of these topics as Measurements, in the order of recording, which need not be the order of their stamps. DECODE lists the types.
    record=True takes the record time for the stamp. Without it a header that stays at 0 raises ValueError, and one on another clock
    than the recorder's gives a RuntimeWarning at the first message of its topic."""
    if not names:
        raise ValueError("which topics? bag.topics(path) lists them")
    with _open(path) as bag:
        chosen, last = _choose(bag, path, names), {}
        for c in chosen:
            if c.msgtype not in DECODE:
                raise ValueError(f"{c.topic} holds {c.msgtype}; read here are {', '.join(DECODE)}")
        for c, t, raw in bag.messages(chosen):
            m = bag.deserialize(raw, c.msgtype)
            stamp = _ns(m.header.stamp)
            if not record:
                if stamp == 0 == last.get(c.topic):                          # one stamp of 0 can be the start of a simulation
                    raise ValueError(f"{path}: the headers of {c.topic} have no stamp. record=True takes the time of recording")
                if stamp and c.topic not in last and abs(t - stamp) > CLOCK:
                    _other_clock(path, {c.topic: t - stamp})
                last[c.topic] = stamp
            try:
                yield Measurement(c.topic, t if record else stamp, m.header.frame_id, DECODE[c.msgtype](m))
            except ValueError as e:
                raise ValueError(f"{path}: {c.topic} at {stamp} ns: {e}") from None


def static_transforms(path, name="/tf_static"):
    """The fixed frames of the robot as a TransformBuffer: lookup("base_link", "lidar") takes coordinates in the LiDAR to the base. A
    transform that is there again with other numbers raises ValueError."""
    tf, had = TransformBuffer(), {}
    with _open(path) as bag:
        for c, _, raw in bag.messages(_choose(bag, path, [name])):
            for t in bag.deserialize(raw, c.msgtype).transforms:
                edge, T = (t.header.frame_id, t.child_frame_id), _T(t.transform.translation, t.transform.rotation)
                if edge in had and not np.allclose(had[edge], T, rtol=0, atol=1e-9):
                    raise ValueError(f"{path}: {name} holds {edge[0]} -> {edge[1]} twice, with different numbers")
                had[edge] = T
                tf.set_static(*edge, T)
    return tf


def transforms(path, name="/tf", static="/tf_static"):
    """All frames of the robot, the moving ones of `name` and the fixed ones of `static`, as a TransformBuffer:
    lookup("map", "lidar", stamp) takes coordinates in the LiDAR to the map at that time (int64 ns, or an array of them). As tf2 does it, between
    two messages of an edge the rotation goes along the geodesic and the translation along the straight line, over any gap. A stamp before the first
    or after the last message of an edge raises ExtrapolationError, frames that are not connected LookupError. A topic that the bag has not is left
    out if it has the other. Two different transforms of one edge for one stamp, and an edge that is both fixed and moving, raise ValueError."""
    edges = {}                                                   # (parent, child): {stamp, or None where fixed: T}
    with _open(path) as bag:
        there = [n for n in (name, static) if n in bag.topics]
        for c, _, raw in bag.messages(_choose(bag, path, there or [name])):
            for t in bag.deserialize(raw, c.msgtype).transforms:
                edge, T = (t.header.frame_id, t.child_frame_id), _T(t.transform.translation, t.transform.rotation)
                stamp = None if c.topic == static else _ns(t.header.stamp)
                if not np.allclose(edges.setdefault(edge, {}).setdefault(stamp, T), T, rtol=0, atol=1e-9):
                    raise ValueError(f"{path}: {c.topic} holds {edge[0]} -> {edge[1]} twice for {'all times' if stamp is None else f'{stamp} ns'}, with different numbers")
    tf = TransformBuffer("so3xr3")
    for edge, at in edges.items():
        if None not in at:
            stamps = sorted(at)
            tf.set_dynamic(*edge, stamps, np.stack([at[s] for s in stamps]))
        elif len(at) > 1:
            raise ValueError(f"{path}: {edge[0]} -> {edge[1]} is in {static} and in {name}")
        else:
            tf.set_static(*edge, at[None])
    return tf


def point_times(points, stamp, field=None, unit=None):
    """The time of every point, int64 ns on the clock of the header, from the points of a PointCloud2 and its stamp.

    field: by default the first there is of t, time, timestamp, offset_time. unit: ns per count, by default 1 for integers and 1e9
    (seconds) for floats. The message says neither the unit nor whether the times count from the stamp or are absolute. Values up to 1 s are taken to count from
    the stamp, larger ones to be absolute. A wrong guess shows and raises ValueError: a scan shorter than 1 ms or longer than 1 s, one that begins
    more than 1 s from its stamp, or a type too coarse for 0.1 ms. What does not show is a driver that stamps the end of a scan and counts from its start."""
    stamp = int(int_ns(stamp, "stamp"))
    names = [field] if field else [n for n in ("t", "time", "timestamp", "offset_time") if n in points.dtype.names]
    if not names or names[0] not in points.dtype.names:
        raise ValueError(f"no time per point in the fields {', '.join(points.dtype.names)}")
    v = points[names[0]]
    unit = unit or (1 if v.dtype.kind in "iu" else NS)
    if not len(v):
        return np.zeros(0, np.int64)
    if not np.isfinite(v).all():
        raise ValueError(f"{names[0]} is not finite at some points; take those out first")
    first = v.min()
    if v.dtype.kind == "f" and np.spacing(np.abs(v).max()) * float(unit) > 1e5:
        raise ValueError(f"{names[0]} is a {v.dtype} near {first:g}, which steps by {np.spacing(np.abs(v).max()) * float(unit):.3g} ns: too coarse for a time in this unit")
    inside = np.rint((v - first).astype(float) * unit)                                    # the difference first: exact for integers
    start = round(Fraction(first.item()) * Fraction(unit))
    if abs(start) + inside.max() > NS:
        start -= stamp
    if abs(start) > NS or not (inside.max() == 0 or 1e6 <= inside.max() <= NS):
        raise ValueError(f"{names[0]} spans {inside.max() / NS:.3g} s and begins {start / NS:.3g} s from the stamp of the scan: give the ns per count as "
                         "unit, or the times are on another clock than the header")
    return stamp + start + inside.astype(np.int64)
