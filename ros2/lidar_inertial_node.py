"""A ROS 2 node around slamfoundry's LiDAR-inertial odometry (lio.LIO): PointCloud2 and Imu in; odometry, tf and diagnostics out. Written for
Humble. It has run on made-up recordings only: no recording of a real LiDAR with an IMU was at hand.

    source /opt/ros/humble/setup.bash
    PYTHONPATH=<this repository>:$PYTHONPATH /usr/bin/python3 ros2/lidar_inertial_node.py --ros-args -p imu_noise:=imu.yaml \
        -p T_imu_lidar:="[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]" -r points:=/velodyne_points -r imu:=/imu/data

T_imu_lidar, 16 numbers row by row, takes the LiDAR's points into the IMU's frame. It has no default, and a wrong one is not noticed. imu_noise is
Kalibr's imu.yaml.

The body has to be at rest when the node starts: the first scan taken is the first one with a quiet second of IMU before it (the gyroscope's mean
below 0.1 rad/s, the accelerometer's within 0.5 m/s^2 of 9.81, and neither moving more between the two halves than vio.init_at_rest allows). From
that second come the direction of gravity, its size and the gyroscope's bias. A steady speed cannot be told from rest, and is taken for it: the
filter then has to find the speed. Scans before that are left out and counted as not_at_rest or no_imu.

A scan is read as lidar_odometry_node.py reads it (range filter, choice of the voxel size) and, where its points carry their time, stamped with the
middle of the sweep and corrected for the motion with that of the step before, as `slamfoundry odometry` corrects it. The IMU does not correct the
sweep. A scan waits for the IMU to reach its stamp; every sample is held until the next.

Published, one of each per scan:
    odometry       nav_msgs/Odometry: T_odom_imu, the pose of the IMU (not of the LiDAR), with z up and the origin at the start. No twist; a
                   covariance of zeros that means "not estimated"
    /tf            odom_frame -> the frame of the IMU. tf:=false if something else gives that frame a parent
    /diagnostics   share, weak, lost, piece and why, as of lidar_odometry_node.py, state, and the counts that live_node.py explains. Here also: poses, the scans that have one;
                   dropped_scans, left out because `keep` of them were waiting; imu_gaps, scans with a gap of the IMU before them (more than 2.5
                   usual spacings), which is bridged by going linearly from one side to the other

With trajectory:=out.txt the poses are written when the node is stopped (Ctrl-C), in the TUM format.

Parameters: imu_noise, T_imu_lidar; keep (scans that may wait, 20: 2 s at 10 Hz); voxel (m, 0 to choose it
from the first scan), nearest and farthest (m, 0.5 and 100); imu_range ([gyro rad/s, acc m/s^2], [0.0, 0.0] to check nothing); odom_frame (odom);
tf (true); reliable (true); trajectory (no file).

Limits: nothing restarts it, and after the clock jumps back every message is refused; no loop closure; the map grows with the drive. Those of
lio.LIO (docs/known-issues.md)."""
from collections import deque

import numpy as np

from sensor_msgs.msg import Imu, PointCloud2

import live_node
from slamfoundry import lio, odometry, vio
from slamfoundry.core.pose import inv_T, rigid_fault
from slamfoundry.core.time import NS
from slamfoundry.core.types import Trajectory
from slamfoundry.io import bag, kalibr
from slamfoundry.sensors.imu import ImuCheck, walk_discrete, white_discrete


def at_rest(t, x, end, rest):
    """(R_odom_imu with z up, the gyro's bias, gravity in m/s^2) from the samples x (n, 6: gyro, acc) at t (ns) of the `rest` ns up to end, or None if
    the body moved, as far as an IMU alone shows it."""
    halves = [x[(t >= end - rest) & (t <= end - rest // 2)], x[(t > end - rest // 2) & (t <= end)]]
    if min(map(len, halves)) < 2:
        return None
    change = halves[0].mean(0) - halves[1].mean(0)
    mean = np.concatenate(halves).mean(0)
    w, a = mean[:3], mean[3:]
    g = float(np.linalg.norm(a))
    if np.linalg.norm(change[:3]) > 0.01 or np.linalg.norm(change[3:]) > 0.34 or np.linalg.norm(w) > 0.1 or abs(g - 9.81) > 0.5:
        return None
    return vio.gravity_rotation(-a), w, g


def held(t, x, a, b, usual):
    """The IMU from a to b (ns) as lio.LIO.step takes it: (gyro (n, 3), acc (n, 3), how long each is held (n,) in s, the longest gap in s or 0).
    A sample is held until the next. Across a gap of more than ImuCheck.GAP usual spacings (ns) the values go linearly from one side to the other in
    steps of the usual spacing, so that no sample counts for much longer than it measured."""
    edges = np.r_[a, t[(t > a) & (t < b)], b]
    values, dt, gap = [], [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = max(int(np.searchsorted(t, lo, "right")) - 1, 0)
        span = t[k + 1] - t[k] if k + 1 < len(t) else 0
        if span <= ImuCheck.GAP * usual:
            values.append(x[k])
            dt.append(hi - lo)
            continue
        gap = max(gap, span / NS)
        n = int(np.ceil((hi - lo) / usual))
        share = (lo + (np.arange(n) + 0.5) * (hi - lo) / n - t[k]) / span
        values.extend(x[k] + share[:, None] * (x[k + 1] - x[k]))
        dt.extend([(hi - lo) / n] * n)
    values = np.array(values)
    return values[:, :3], values[:, 3:], np.array(dt, float) / NS, gap


class Inertial(live_node.Core):
    """LiDAR-inertial odometry of one stream of messages. noise: continuous densities (g, a, bg, ba), a vio.Noise."""

    def __init__(self, noise, T_IMU_LIDAR, keep=20, voxel=None, nearest=0.5, farthest=100.0, imu_range=None, rest=1.0):
        super().__init__(("imu", "points"), keep, "poses", "dropped_scans", "dropped_imu", "no_imu", "not_at_rest", "imu_gaps")
        self.T_IL = np.asarray(T_IMU_LIDAR, float)
        fault = self.T_IL.shape != (4, 4) or not np.isfinite(self.T_IL).all() or rigid_fault(self.T_IL)
        if fault:
            raise ValueError(f"T_IMU_LIDAR is not a rigid transform: {'it is not a finite 4 x 4' if fault is True else fault}")
        self.noise, self.voxel, self.nearest, self.farthest, self.ranges = noise, voxel, nearest, farthest, imu_range
        self.rest = int(rest * NS)
        self.imu, self.scans, self.timed = deque(), deque(), None
        self.est, self.usual, self.stamps = None, None, []

    def read(self, kind, msg, stamp):
        if kind == "imu":
            x = bag.DECODE["sensor_msgs/msg/Imu"](msg)
            if not np.isfinite(x).all():
                raise ValueError("an IMU sample that is not finite, or that says it has no gyroscope or accelerometer")
            return stamp, x
        points = bag.DECODE["sensor_msgs/msg/PointCloud2"](msg)
        P = np.stack([points[c] for c in "xyz"], 1).astype(float)
        r = np.linalg.norm(P, axis=1)
        good = (r > self.nearest) & (r < self.farthest)                 # false for NaN as well
        P, s = P[good], None
        if not len(P):
            raise ValueError(f"no point between {self.nearest} and {self.farthest} m")
        if self.timed is not False:
            try:
                t = bag.point_times(points[good], stamp)
                stamp = (int(t.min()) + int(t.max())) // 2
                s, self.timed = t - stamp, True
            except ValueError:
                if self.timed:
                    raise
                self.timed = False
        return stamp, (P, s)

    def put(self, kind, stamp, data):
        if kind == "imu":
            self.imu.append((stamp, data))
            return self.bounded(self.imu, live_node.IMU_KEEP, "dropped_imu")
        self.scans.append((stamp, *data))
        self.bounded(self.scans, self.keep, "dropped_scans")

    def waiting(self):
        return len(self.scans)

    def waits_for(self):
        return "they wait for the IMU to reach them"

    def take(self):
        """(stamp, points, their times, IMU samples around the interval) of the oldest scan, when the IMU has reached it."""
        if not self.scans or not self.imu or self.imu[-1][0] < self.scans[0][0]:
            return None
        stamp, P, s = self.scans.popleft()
        start = self.stamps[-1] if self.stamps else stamp - self.rest
        while len(self.imu) > 1 and self.imu[1][0] <= start:            # one sample at or before the start stays
            self.imu.popleft()
        samples = []
        for sample in self.imu:
            samples.append(sample)
            if sample[0] >= stamp:
                break
        return stamp, P, s, samples

    def work(self, job):
        stamp, P, s, samples = job
        t, x = np.array([a for a, _ in samples], np.int64), np.array([b for _, b in samples])
        said, more = (), ()
        if self.est is None:
            if t[0] > stamp - self.rest:
                self.count["no_imu"] += 1
                return None
            found = at_rest(t, x, stamp, self.rest)
            if found is None:
                self.count["not_at_rest"] += 1
                return None
            R, bg, g = found
            self.usual = float(np.median(np.diff(t)))
            dt, n = self.usual / NS, self.noise
            Q = np.diag(np.repeat([white_discrete(n.g, dt), white_discrete(n.a, dt), walk_discrete(n.bg, dt), walk_discrete(n.ba, dt)], 3) ** 2)
            voxel = self.voxel or next((v for v in odometry.VOXELS if len(odometry._thin(P, v)) >= odometry.LEAST), odometry.VOXELS[-1])
            self.est = lio.LIO([0, 0, -g], Q, np.diag(np.square(vio.START_SIG)), voxel_src=voxel, voxel_merge=min(0.5, voxel),
                               T_IMU_LIDAR=self.T_IL, imu_range=self.ranges)
            self.est.x = (R, np.zeros(3), np.zeros(3), bg, np.zeros(3))
            said = (f"started after a rest: voxel size {voxel} m, gravity {g:.3f} m/s^2; " +
                    ("scans are corrected for the motion during a sweep" if s is not None else "no time per point, scans are used as they are"),)
            step = lambda: self.est.step(P)
        else:
            gyro, acc, dt, gap = held(t, x, self.stamps[-1], stamp, self.usual)
            if gap:
                self.count["imu_gaps"] += 1
                said = (f"IMU gap of {gap:.3f} s before the scan at {stamp / NS:.3f} s, bridged by interpolation",)
            if s is not None and len(self.est.poses) > 1:               # as odometry.lidar, with the motion of the LiDAR in the step before
                motion = inv_T(self.T_IL) @ inv_T(self.est.poses[-2]) @ self.est.poses[-1] @ self.T_IL
                P = lio.deskew_cv(P, 0.5 + s / (self.stamps[-1] - self.stamps[-2]), motion)
            step = lambda: self.est.step(P, gyro, acc, dt)
        T, more = live_node.warned(step)
        self.stamps.append(stamp)
        self.count["poses"] += 1
        share, weak, health = self.est.share[-1], self.est.weak[-1], self.est.health()
        values = {"share": f"{share:.3f}", "weak": len(weak)} | {f"weak_{i}": " ".join(f"{v:.3f}" for v in w) for i, w in enumerate(weak)}
        return live_node.Result(stamp, T, self.frames["imu"], health, values, said=(*said, *more))

    def trajectory(self):
        if not self.stamps:
            return None
        return Trajectory(np.array(self.stamps), np.array(self.est.poses), "odom", "imu"), []


class LidarInertialNode(live_node.LiveNode):
    def __init__(self):
        super().__init__("slamfoundry_lidar_inertial", dict(imu_noise="", T_imu_lidar=[0.0] * 16, keep=20, voxel=0.0, nearest=0.5,
                                                            farthest=100.0, imu_range=[0.0, 0.0]), self.make)

    def make(self, p):
        T = np.array(p["T_imu_lidar"], float)
        if not p["imu_noise"] or T.size != 16 or not T.any():
            raise SystemExit("give Kalibr's imu.yaml and the place of the LiDAR on the IMU, 16 numbers row by row: "
                             "--ros-args -p imu_noise:=imu.yaml -p T_imu_lidar:=\"[1.0, 0.0, ...]\"")
        noise = vio.Noise(**kalibr.imu(p["imu_noise"]).noise)
        core = Inertial(noise, T.reshape(4, 4), p["keep"], p["voxel"] or None, p["nearest"], p["farthest"],
                        tuple(p["imu_range"]) if any(p["imu_range"]) else None)
        return core, {"imu": (Imu, 2000), "points": (PointCloud2, 5)}


if __name__ == "__main__":
    live_node.main(LidarInertialNode)
