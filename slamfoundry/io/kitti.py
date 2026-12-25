"""KITTI odometry as slamfoundry 2 types. Frames: "world" (the left grey camera at frame 0), "cam0" (the left grey camera,
whose poses poses.txt gives) and "velo" (the Velodyne), with static T_cam0_velo = Tr from calib.txt
[@geiger2012kitti]. Stamps are times.txt's seconds parsed exactly from their digits, as int64 ns after the sequence
start (KITTI gives no absolute time)."""
import numpy as np
from . import datasets
from ..core.time import parse_sec
from ..core.frames import TransformBuffer
from ..core.types import Measurement, Trajectory


def stamps(seq="00"):
    return parse_sec((datasets.kitti_dir(seq) / "times.txt").read_text().split())


def poses(seq="00"):
    """T_world_cam0 at every frame (datasets.kitti_poses: rotations projected onto SO(3), see there)."""
    T = datasets.kitti_poses(seq)
    t = stamps(seq)
    if len(t) != len(T):
        raise ValueError(f"KITTI {seq}: {len(t)} stamps but {len(T)} poses")
    return Trajectory(t, T, "world", "cam0")


def velodyne(i, seq="00"):
    """Scan i as a Measurement: data (N, 4) x, y, z (m) and reflectance in frame velo."""
    return Measurement("velo", int(stamps(seq)[i]), "velo", datasets.kitti_velodyne(i, seq))


def transforms(seq="00"):
    tf = TransformBuffer()
    gt = poses(seq)
    tf.set_dynamic("world", "cam0", gt.stamps, gt.T)
    tf.set_static("cam0", "velo", datasets.kitti_calib(seq)["T_cam0_velo"])
    return tf
