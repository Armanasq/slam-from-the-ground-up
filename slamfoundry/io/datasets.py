"""Readers for the course datasets. Paths come from environment variables, never from code:

    SLAM_KITTI   directory holding KITTI odometry sequences, e.g. <SLAM_KITTI>/00/poses.txt
    SLAM_EUROC   directory holding EuRoC sequences, e.g. <SLAM_EUROC>/V2_01_easy/mav0

Each reader checks the counts it can check, so a truncated or wrong file fails loudly instead of quietly.
"""
import os
from pathlib import Path
import numpy as np
from PIL import Image
from ..core.pose import project_to_SO3, quat_to_R


def _root(var):
    p = os.environ.get(var)
    if not p:
        raise RuntimeError(f"set {var} to the folder of the dataset")
    return Path(p)


def kitti_dir(seq="00"):
    return _root("SLAM_KITTI") / seq


def kitti_poses(seq="00"):
    """Ground-truth poses T_0i of the left camera, (N, 4, 4). The file stores rows of a 3x4 matrix with 7 significant
    digits, so rotations are projected back onto SO(3) (changes of order 1e-7)."""
    P = np.loadtxt(kitti_dir(seq) / "poses.txt")
    if P.ndim != 2 or P.shape[1] != 12:
        raise ValueError(f"poses.txt has 12 numbers on every line, not shape {P.shape}")
    T = np.tile(np.eye(4), (len(P), 1, 1))
    T[:, :3, :] = P.reshape(-1, 3, 4)
    T[:, :3, :3] = [project_to_SO3(R) for R in T[:, :3, :3]]
    return T


def kitti_times(seq="00"):
    return np.loadtxt(kitti_dir(seq) / "times.txt")


def kitti_calib(seq="00"):
    """{"P0".."P3": projection matrices (3x4, rectified), "T_cam0_velo": 4x4, the line Tr} of calib.txt."""
    out = {}
    for line in (kitti_dir(seq) / "calib.txt").read_text().splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[k.strip()] = np.array(v.split(), float).reshape(3, 4)
    Tr = np.eye(4)
    Tr[:3, :] = out.pop("Tr")
    out["T_cam0_velo"] = Tr
    return out


def kitti_velodyne(i, seq="00"):
    """Scan i as (N, 4): x, y, z in metres in the Velodyne frame, and reflectance. 16 bytes per point."""
    f = kitti_dir(seq) / "velodyne" / f"{i:06d}.bin"
    if f.stat().st_size % 16:
        raise ValueError(f"{f}: size not a multiple of 16 bytes")
    return np.fromfile(f, dtype=np.float32).reshape(-1, 4)


def kitti_image(i, cam=0, seq="00"):
    """Image i as float32 from 0 to 1, (h, w) for the grey cameras 0 and 1, (h, w, 3) for the colour cameras 2 and 3."""
    with Image.open(kitti_dir(seq) / f"image_{cam}" / f"{i:06d}.png") as f:
        return np.divide(f, 255, dtype=np.float32)


def euroc_dir(seq="V2_01_easy"):
    return _root("SLAM_EUROC") / seq / "mav0"


def _csv(path, ncol):
    d = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    if d.shape[1] != ncol:
        raise ValueError(f"{path}: expected {ncol} columns, got {d.shape[1]}")
    return d


def _yaml_T(path):
    """Read the T_BS matrix from an EuRoC sensor.yaml without a YAML dependency."""
    text = path.read_text()
    block = text[text.index("T_BS"):]
    nums = block[block.index("[") + 1: block.index("]")]
    return np.array(nums.replace("\n", " ").split(","), float).reshape(4, 4)


def euroc_groundtruth(seq="V2_01_easy"):
    """Body (IMU) frame poses T_RB in the Vicon world frame R, from state_groundtruth_estimate0.
    Returns t in seconds, T (N, 4, 4), and the raw table (velocity and biases in columns 8 to 16)."""
    d = _csv(euroc_dir(seq) / "state_groundtruth_estimate0" / "data.csv", 17)
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, 3] = d[:, 1:4]
    T[:, :3, :3] = [quat_to_R(q) for q in d[:, 4:8]]
    return d[:, 0] * 1e-9, T, d


def euroc_vicon(seq="V2_01_easy"):
    """Raw Vicon poses T_RS of the marker frame S, and T_BS from vicon0/sensor.yaml."""
    d = _csv(euroc_dir(seq) / "vicon0" / "data.csv", 8)
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, 3] = d[:, 1:4]
    T[:, :3, :3] = [quat_to_R(q) for q in d[:, 4:8]]
    return d[:, 0] * 1e-9, T, _yaml_T(euroc_dir(seq) / "vicon0" / "sensor.yaml")


def euroc_imu(seq="V2_01_easy"):
    """t in seconds, gyro (N, 3) in rad/s, accel (N, 3) in m/s^2, both in the IMU frame S (= body B here)."""
    d = _csv(euroc_dir(seq) / "imu0" / "data.csv", 7)
    return d[:, 0] * 1e-9, d[:, 1:4], d[:, 4:7]


# Public name for the sensor.yaml T_BS reader (chapter 35 and later use it).
yaml_T = _yaml_T
