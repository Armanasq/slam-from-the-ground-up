"""What ROS 2 itself reads in a bag, as JSON lines, for tests/test_bag.py. It runs under the Python of ROS, in a process of its own:

    python3 ros2_reference.py read BAG OUT          every message: topic, record time, header stamp and values, large arrays as a digest
    python3 ros2_reference.py write BAG             a bag of every type that slamfoundry.io.bag reads

The bytes are decoded by rosbag2_py, rclpy, sensor_msgs_py and cv_bridge."""
import hashlib
import json
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message, serialize_message
from rosidl_runtime_py.utilities import get_message


def digest(columns):
    h = hashlib.sha1()
    for c in columns:
        h.update(np.ascontiguousarray(c).tobytes())
    return h.hexdigest()


def values(kind, m):
    kind = kind.split("/")[-1]
    p = getattr(getattr(m, "pose", None), "pose", getattr(m, "pose", None))
    pose = p and [p.position.x, p.position.y, p.position.z, p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z]
    if kind == "Imu":
        return [m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z, m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z]
    if kind == "Image":
        from cv_bridge import CvBridge
        red_first = "rgb8" if m.encoding in ("bgr8", "yuv422", "yuv422_yuy2") or m.encoding.endswith("8") and m.encoding.startswith("bayer") else None
        a = CvBridge().imgmsg_to_cv2(m, red_first or ("rgb16" if m.encoding.startswith("bayer") else "passthrough"))
        return [list(a.shape), str(a.dtype), digest([a])]
    if kind == "CompressedImage":
        from cv_bridge import CvBridge
        a = CvBridge().compressed_imgmsg_to_cv2(m, "rgb8" if "bgr8" in m.format else "passthrough")
        return [list(a.shape), str(a.dtype), digest([a])]
    if kind == "CameraInfo":
        return [[m.width, m.height], m.distortion_model, *(np.array(x).tolist() for x in (m.d, m.k, m.r, m.p))]
    if kind == "PointCloud2":
        from sensor_msgs_py import point_cloud2
        a = point_cloud2.read_points(m)
        return [list(a.shape), list(a.dtype.names), [a.dtype[n].str for n in a.dtype.names], digest([a[n] for n in a.dtype.names])]
    if kind == "Odometry":
        t = m.twist.twist
        return pose + [t.linear.x, t.linear.y, t.linear.z, t.angular.x, t.angular.y, t.angular.z, m.child_frame_id]
    if kind == "PoseStamped":
        return pose
    if kind == "NavSatFix":
        return [m.latitude, m.longitude, m.altitude, m.status.status, m.position_covariance_type, np.array(m.position_covariance).tolist()]
    if kind == "TFMessage":
        return [[t.header.frame_id, t.child_frame_id, *(getattr(t.transform.translation, k) for k in "xyz"), *(getattr(t.transform.rotation, k) for k in "wxyz")]
                for t in m.transforms]


def read(bag, out):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id="sqlite3" if ".db3" in open(bag + "/metadata.yaml").read() else "mcap"),
                rosbag2_py.ConverterOptions("", ""))
    kinds = {t.name: t.type for t in reader.get_all_topics_and_types()}
    classes = {}
    for kind in kinds.values():
        try:
            classes[kind] = get_message(kind)
        except (ImportError, AttributeError, ValueError):                       # a package that is not installed
            classes[kind] = None
    with open(out, "w") as f:
        while reader.has_next():
            topic, raw, t = reader.read_next()
            m = classes[kinds[topic]] and deserialize_message(raw, classes[kinds[topic]])
            h = getattr(m, "header", None)
            f.write(json.dumps([topic, kinds[topic], t, h and h.stamp.sec * 10**9 + h.stamp.nanosec, h and h.frame_id, m and values(kinds[topic], m)]) + "\n")


def write(bag):
    from geometry_msgs.msg import PoseStamped, TransformStamped
    from nav_msgs.msg import Odometry
    import cv2
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Imu, NavSatFix, PointCloud2, PointField
    from tf2_msgs.msg import TFMessage
    rng, w = np.random.default_rng(0), rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=bag, storage_id="sqlite3"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    known = set()

    def put(topic, m, ns, late=3_000_001):
        kind = type(m).__module__.split(".")[0] + "/msg/" + type(m).__name__
        if topic not in known:
            w.create_topic(rosbag2_py.TopicMetadata(name=topic, type=kind, serialization_format="cdr"))
            known.add(topic)
        if hasattr(m, "header"):
            m.header.stamp.sec, m.header.stamp.nanosec, m.header.frame_id = *divmod(ns, 10**9), topic.strip("/") + "_frame"
        w.write(topic, serialize_message(m), ns + late)

    def vector(v, x):
        v.x, v.y, v.z = x.tolist()

    def pose(position, orientation):
        vector(position, rng.normal(size=3))
        q = rng.normal(size=4)
        orientation.w, orientation.x, orientation.y, orientation.z = (q / np.linalg.norm(q)).tolist()

    def cloud(fields, step, height, width, row, big=False):
        """Random bytes under the fields, so that every offset, type and count matters; floats are drawn as floats, to have no NaN."""
        data = rng.integers(0, 256, (height, row), np.uint8)
        for name, offset, kind, count in fields:
            t = {4: "u2", 6: "u4", 7: "f4", 8: "f8"}[kind]
            v = np.ndarray((height, width, count), (">" if big else "<") + t, data, offset, (row, step, int(t[1])))
            v[:] = rng.normal(size=v.shape) * 100 if t[0] == "f" else rng.integers(0, 60000, v.shape)
        return PointCloud2(height=height, width=width, fields=[PointField(name=n, offset=o, datatype=k, count=c) for n, o, k, c in fields],
                           is_bigendian=big, point_step=step, row_step=row, data=data.tobytes(), is_dense=True)

    def image(encoding, dtype, channels, pad, big=0):
        a = rng.integers(0, 200, (5, 7 * channels), np.uint8).astype(dtype)
        rows = [r.tobytes() + b"\xff" * pad for r in a]
        return Image(height=5, width=7, encoding=encoding, step=len(rows[0]), is_bigendian=big, data=b"".join(rows))

    start = 1_700_000_000_123_456_789                                                    # no float64 holds this number
    for i in range(20):
        t = start + i * 10_000_019
        m = Imu()
        vector(m.angular_velocity, rng.normal(size=3)), vector(m.linear_acceleration, rng.normal(size=3))
        put("/imu", m, t)
        m = Odometry(child_frame_id="base")
        pose(m.pose.pose.position, m.pose.pose.orientation), vector(m.twist.twist.linear, rng.normal(size=3)), vector(m.twist.twist.angular, rng.normal(size=3))
        put("/odom", m, t)
        m = PoseStamped()
        pose(m.pose.position, m.pose.orientation)
        put("/pose", m, t)
        put("/fix", NavSatFix(latitude=43.0 + rng.normal(), longitude=-80.0, altitude=300.0, position_covariance=rng.normal(size=9), position_covariance_type=i % 3), t)
        put("/camera_info", CameraInfo(width=7, height=5, distortion_model="plumb_bob", d=rng.normal(size=5).tolist(), k=rng.normal(size=9), r=rng.normal(size=9),
                                       p=rng.normal(size=12)), t)
    xyz = [("x", 0, 7, 1), ("y", 4, 7, 1), ("z", 8, 7, 1)]
    for i in range(3):
        t = start + i * 100_000_007
        put("/velodyne", cloud([*xyz, ("intensity", 12, 7, 1), ("ring", 16, 4, 1), ("time", 18, 7, 1)], 22, 1, 50, 1100), t)
        put("/counts", cloud([*xyz, ("normal", 16, 7, 3), ("echo", 28, 4, 2), ("timestamp", 32, 8, 1)], 48, 1, 50, 2400), t)      # gaps, and COUNT 3 and 2
        put("/organised", cloud([*xyz, ("t", 16, 6, 1)], 32, 4, 25, 800), t)
        put("/big_endian", cloud([*xyz, ("ring", 12, 4, 2)], 16, 1, 50, 800, big=True), t)
        for topic, args in {"mono": ("mono8", "u1", 1, 0), "mono_padded": ("mono8", "u1", 1, 9), "bgr": ("bgr8", "u1", 3, 3), "rgb": ("rgb8", "u1", 3, 0),
                            "depth_mm": ("16UC1", "<u2", 1, 2), "depth_m": ("32FC1", "<f4", 1, 0), "mono16": ("mono16", "<u2", 1, 0),
                            **{p: (f"bayer_{p}8", "u1", 1, 3) for p in ("rggb", "bggr", "gbrg", "grbg")}, "rggb16": ("bayer_rggb16", "<u2", 1, 0),
                            "uyvy": ("yuv422", "u1", 2, 4), "yuy2": ("yuv422_yuy2", "u1", 2, 0)}.items():
            m = image(*args)
            if args[2] == 2:                                                             # an even width
                m.width = 6
            put("/image/" + topic, m, t)
        for kind, format_ in ((".jpg", "rgb8; jpeg compressed bgr8"), (".png", "bgr8; png compressed bgr8")):           # cv_bridge gives no 16 bits back
            data = cv2.imencode(kind, rng.integers(0, 255, (5, 7, 3), np.uint8))[1].tobytes()
            put("/compressed/" + kind[1:], CompressedImage(format=format_, data=data), t)
    for pair in [("base", "imu"), ("base", "lidar")], [("lidar", "camera")]:
        m = TFMessage()
        for parent, child in pair:
            f = TransformStamped(child_frame_id=child)
            f.header.frame_id = parent
            pose(f.transform.translation, f.transform.rotation)
            m.transforms.append(f)
        put("/tf_static", m, start)


if __name__ == "__main__":
    {"read": read, "write": write}[sys.argv[1]](*sys.argv[2:])
