"""From a recording to a trajectory in one call: LiDAR odometry or stereo-inertial odometry over a ROS bag. Behind `slamfoundry odometry`.

    traj, notes = odometry.lidar("run1.mcap")
    traj, notes = odometry.stereo_inertial("run1", "camchain-imucam.yaml", "imu.yaml")
    io.tum.write_trajectory("run1.txt", traj)

A topic that is not named is taken from the bag if there is only one of its type. notes holds what a reader of the result should know, in words.
The estimators are lio.Odometry and vio.StereoInertial; what they cannot do stands there and in docs/known-issues.md."""
import contextlib
import threading
import warnings

import numpy as np

from ..core.time import NS
from ..core.types import Trajectory
from ..estimation import lio, vio
from ..io import bag, kalibr

VOXELS = 1.5, 0.75, 0.5, 0.25      # m; the first that leaves LEAST points of the first scan
LEAST = 1000                       # KITTI 00 keeps more than that at 1.5 m. A room keeps 75, and the poses jitter
SAME = NS // 1000                  # images of a pair are taken at one time; stamps this close count as one, ns
CLOUDS = ("sensor_msgs/msg/PointCloud2", *(f"{p}/msg/CustomMsg" for p in bag.LIVOX))
IMAGES = ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage")


def _topics(path, kinds, names, n):
    """n topics of these message types: the ones named, or the only ones there are of the first type that the bag has."""
    have = bag.kinds(path)
    of = [k for k, v in have.items() if v in kinds]
    names = list(names) or next(([k for k, v in have.items() if v == kind] for kind in kinds if kind in have.values()), [])
    if len(names) != n or set(names) - set(of):
        raise ValueError(f"{path}: {n} topic{'s' * (n > 1)} of type {' or '.join(dict.fromkeys(k.rsplit('/')[-1] for k in kinds))} needed, named or the only one{'s' * (n > 1)}; the bag has {', '.join(of) or 'none'}"
                         + (f", and {', '.join(names)} was asked for" if set(names) - set(of) else ""))
    return names


def lidar(path, topic=None, voxel=None, nearest=0.5, farthest=100.0, limit=None, deskew=True):
    """Poses of the LiDAR, T_first_now, one per scan of topic. voxel: lio.Odometry's voxel_src in m, or None to choose it by the points it leaves.
    Points outside nearest to farthest (m) and without a return are left out. Where the points carry their time, the scan is put together as seen from the
    middle of the sweep, by the motion of the scan before, and the pose has that time; otherwise it has the stamp of the message. deskew=False: the points are
    corrected already, by the driver say, and their times are not used."""
    topic, = _topics(path, CLOUDS, [topic] if topic else [], 1)
    est, notes, stamps, poses, timed = None, [], [], [], None if deskew else False
    for m in bag.read(path, topic):
        if limit is not None and len(poses) == limit:
            break
        P = np.stack([m.data[c] for c in "xyz"], 1).astype(float)
        r = np.linalg.norm(P, axis=1)
        good = (r > nearest) & (r < farthest)                           # false for NaN as well
        stamp, s, P = m.stamp, None, P[good]
        if timed is not False:
            try:
                t = bag.point_times(m.data[good], m.stamp)
                middle = (int(t.min()) + int(t.max())) // 2 if len(t) else m.stamp
                stamp, s, timed = middle, t - middle, True
            except ValueError as e:
                if timed:
                    raise
                timed = False
                notes.append(f"scans are used as they are, not corrected for the motion during a sweep: {e}")
        if stamps and stamp <= stamps[-1]:
            raise ValueError(f"{path}: the scan at {stamp} ns does not come after the one before")
        if est is None:
            if voxel is None:
                left = {v: len(_thin(P, v)) for v in VOXELS}
                voxel = next((v for v in VOXELS if left[v] >= LEAST), VOXELS[-1])
                notes.append(f"voxel size {voxel} m, which leaves {left[voxel]} points of the first scan")
            est = lio.Odometry(voxel_src=voxel, voxel_merge=min(0.5, voxel), deskew=1.0 if timed else 0.0)
        if s is not None:                                               # lio counts a sweep in intervals between scans, its middle at 0.5
            s = 0.5 + s / (stamp - stamps[-1] if stamps else NS)
        T = est.step(P, s, t=stamp)
        if T is None:                                                   # no map yet: a first scan with too few points has no pose
            notes.append(f"the scan at {stamp / NS:.3f} s has no pose: {est.health().why}")
            continue
        poses.append(T)
        stamps.append(stamp)
    if not poses:
        raise ValueError(f"{path}: {topic} holds no scan")
    if any(est.lost):
        low = sum(q < est.min_share for q in est.share)
        notes.append(f"{sum(est.lost)} of {len(poses)} scans are lost, {low} because they matched too little of the map and the others because they do not hold the pose in every "
                     f"direction, the first at {stamps[est.lost.index(True)] / NS:.3f} s: do not trust the poses from there on")
    return Trajectory(np.array(stamps), np.array(poses), "odom", topic), notes


def _grey(image):
    if image.ndim == 2:
        return image
    import cv2
    return cv2.cvtColor(image[..., :3].copy(), cv2.COLOR_RGB2GRAY)


def _thin(P, voxel):
    P = P[lio.keep_first_per_voxel(P, min(0.5, voxel))]
    return P[lio.keep_first_per_voxel(P, voxel)]


def _longest(out, starts, ends):
    """The keyframes (t, state) of the piece that has the most, and what is left out as (what, first time, last time). A piece ends where it last saw
    something: after that, until it was given up, its poses are the IMU's alone."""
    piece, held = np.searchsorted(starts, [t for t, _ in out], "right") - 1, [[] for _ in starts]
    blind = [[] for _ in starts]
    for k, x in zip(piece, out):
        (held if k >= len(ends) or x[0] <= ends[k] else blind)[k].append(x)
    best = max(range(len(starts)), key=lambda k: len(held[k]))
    gone = [(f"piece {k}, {len(p)} keyframes in a world of its own", p) for k, p in enumerate(held) if k != best and p]
    gone += [("poses of the IMU alone after the last view", blind[best])] if blind[best] else []
    return held[best], [(what, p[0][0], p[-1][0]) for what, p in gone]


# catch_warnings swaps state of the whole process: of two that overlap, the second to leave puts the first one's state back, and
# warnings are then lost for good. ponytail: two recordings in one process run one after the other; per-thread capture needs Python 3.14
_ONE_CAPTURE = threading.Lock()


@contextlib.contextmanager
def _said():
    """Every warning raised inside, collected."""
    with _ONE_CAPTURE, warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        yield said


def stereo_inertial(path, cameras, noise, left=None, right=None, imu=None, limit=None):
    """Poses of the IMU, T_world_imu with z up, at the keyframes. cameras: Kalibr's camchain with T_cam_imu, whose cam0 is the left camera; noise:
    Kalibr's imu.yaml. left, right, imu: topics; by default the rostopic of the two files.
    When nothing was tracked for 5 s the estimator starts again, in a world that has no known relation to the one before. The poses are those of the piece with
    the most keyframes; notes says what was left out, and when that was."""
    chain, sensor = kalibr.cameras(cameras), kalibr.imu(noise)
    left, right = (a or chain[c].topic for a, c in ((left, "cam0"), (right, "cam1")))
    left, right = _topics(path, IMAGES, [k for k in (left, right) if k], 2)
    imu, = _topics(path, ("sensor_msgs/msg/Imu",), [k for k in (imu or sensor.topic,) if k], 1)
    est, notes, wait, pairs = vio.StereoInertial(chain, vio.Noise(**sensor.noise)), [], {left: [], right: []}, []
    first, begin, last = None, None, -np.inf                                       # stamp of the first message, times of the first and the last IMU sample
    seen, used, lonely, offset = 0, 0, 0, chain["cam0"].t_d or 0.0
    with _said() as said:
        for m in bag.read(path, left, right, imu):
            first = m.stamp if first is None else first
            t = (m.stamp - first) / NS
            if m.sensor_id == imu:
                est.imu(t, m.data[:3], m.data[3:])
                begin, last = t if begin is None else begin, t
            else:
                wait[m.sensor_id].append((m.stamp, t, _grey(m.data)))
                L, R = wait[left], wait[right]
                while L and R:
                    if abs(L[0][0] - R[0][0]) <= SAME:
                        pairs.append((L[0][1], L.pop(0)[2], R.pop(0)[2]))
                    else:
                        (L if L[0][0] < R[0][0] else R).pop(0)
                        lonely += 1
            while pairs and pairs[0][0] + offset <= last and (limit is None or used < limit):     # an image waits until the IMU has reached it
                pair = pairs.pop(0)
                if pair[0] + offset < begin:
                    continue
                used += 1
                try:
                    seen += est.images(*pair) is not None
                except ValueError as e:
                    if not str(e).startswith("IMU gap"):              # the images go on after a hole; anything else is wrong for all of them
                        raise
                    warnings.warn(str(e), RuntimeWarning)
            if used == limit:
                break
    est.window.flush()
    notes += dict.fromkeys(str(w.message) for w in said)
    if lonely:
        notes.append(f"{lonely} images had no partner with the same stamp and were left out")
    if not est.window.out:
        raise ValueError(f"{path}: no start was found in {used} image pairs. " + " ".join(notes))
    notes.append(f"{seen} of {used} image pairs have a state; the poses are those of the keyframes")
    out, left_out = _longest(est.window.out, est.pieces, est.ends)
    notes += [f"left out: {what}, {a:.3f} to {b:.3f} s" for what, a, b in left_out]
    t, X = zip(*out)
    T = np.tile(np.eye(4), (len(X), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = [x.R for x in X], [x.p for x in X]
    return Trajectory(first + np.rint(np.array(t) * NS).astype(np.int64), T, "world", imu), notes
