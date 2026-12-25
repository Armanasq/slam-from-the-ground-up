"""EuRoC MAV (ASL format) as slamfoundry 2 types. Frames: "world" (the Vicon/Leica frame of the ground truth), "body" (the
IMU, B = imu0 = S of imu0/sensor.yaml), and one frame per sensor named as its folder ("cam0", "cam1", "vicon0"), with
static T_body_sensor = T_BS from its sensor.yaml [@burri2016euroc]."""
from pathlib import Path
import numpy as np
from . import datasets
from ..core.pose import quat_to_R
from ..core.types import Measurement, Trajectory
from ..core.frames import TransformBuffer


def sequence_dir(seq, root=None):
    """<root>/<seq>/mav0, root defaulting to $SLAM_EUROC (datasets.euroc_dir)."""
    return Path(root) / seq / "mav0" if root is not None else datasets.euroc_dir(seq)


def _table(path, ncol):
    """A sensor csv: int64 ns stamps from the first column's digits, the other columns as float (n, ncol - 1)."""
    rows = [l.split(",") for l in Path(path).read_text().splitlines() if l.strip() and l[0] != "#"]
    if any(len(r) != ncol for r in rows):
        raise ValueError(f"{path}: expected {ncol} columns on every line")
    return np.array([int(r[0]) for r in rows], np.int64), np.array([r[1:] for r in rows], float)


def _poses(p, q_wxyz):
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, 3] = p
    T[:, :3, :3] = [quat_to_R(q) for q in q_wxyz]
    return T


def groundtruth(seq, root=None):
    """state_groundtruth_estimate0: T_world_body, with velocity and biases in meta (v_W, b_w, b_a)."""
    t, d = _table(sequence_dir(seq, root) / "state_groundtruth_estimate0" / "data.csv", 17)
    return Trajectory(t, _poses(d[:, 0:3], d[:, 3:7]), "world", "body",
                      {"v": d[:, 7:10], "b_w": d[:, 10:13], "b_a": d[:, 13:16]})


def vicon(seq, root=None):
    """vicon0/data.csv: raw T_world_vicon0 of the marker frame (the frame whose pose the motion capture measures)."""
    t, d = _table(sequence_dir(seq, root) / "vicon0" / "data.csv", 8)
    return Trajectory(t, _poses(d[:, 0:3], d[:, 3:7]), "world", "vicon0")


def imu(seq, root=None):
    """imu0 readings as Measurements: data = (gyro rad/s, accel m/s^2), 6 floats, in frame imu0 (= body)."""
    t, d = _table(sequence_dir(seq, root) / "imu0" / "data.csv", 7)
    return [Measurement("imu0", int(s), "imu0", r) for s, r in zip(t, d)]


def camera(seq, cam="cam0", root=None):
    """Image Measurements: data = the PNG's path (data.csv lists stamp and file name). Checks every file exists."""
    d = sequence_dir(seq, root) / cam
    rows = [l.split(",") for l in (d / "data.csv").read_text().splitlines() if l.strip() and l[0] != "#"]
    out = [Measurement(cam, int(r[0]), cam, d / "data" / r[1].strip()) for r in rows]
    missing = [m.data for m in out if not m.data.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images listed in {d / 'data.csv'} missing, first {missing[0]}")
    return out


def extrinsics(seq, root=None):
    """T_body_sensor for every sensor folder that has a sensor.yaml with T_BS (datasets.yaml_T)."""
    d = sequence_dir(seq, root)
    return {f.parent.name: datasets.yaml_T(f) for f in sorted(d.glob("*/sensor.yaml")) if "T_BS" in f.read_text()}


def transforms(seq, root=None, max_gap_ns=None):
    """A TransformBuffer with world -> body from the ground truth and the static body -> sensor extrinsics."""
    tf = TransformBuffer()
    gt = groundtruth(seq, root)
    tf.set_dynamic("world", "body", gt.stamps, gt.T, max_gap_ns)
    for name, T in extrinsics(seq, root).items():
        if name != "imu0":                                   # imu0 is the body frame itself (T_BS = I)
            tf.set_static("body", name, T)
    return tf
