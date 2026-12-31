"""A ROS 2 node around slamfoundry's LiDAR odometry: PointCloud2 in; odometry, tf and diagnostics out. Written for Humble.

    source /opt/ros/humble/setup.bash
    PYTHONPATH=<this repository>:$PYTHONPATH /usr/bin/python3 ros2/lidar_odometry_node.py --ros-args -r points:=/velodyne_points

Each scan is taken as `slamfoundry odometry` takes it (slamfoundry/pipeline/odometry.py): the same range filter, choice of the voxel size and
correction for the motion during a sweep, so a bag played through the node gives the command's poses, if no message is lost on the way. The pose is
that of the LiDAR in the frame of the first scan, stamped with the middle of the sweep where the points carry their time, else with the message's stamp.

Published, one of each per scan; odometry and /tf are silent while the state is lost, and a new piece has a frame of its own (live_node.py):
    odometry       nav_msgs/Odometry, with the twist over the last scan in the cloud's frame; no twist after a silence or in the first of a piece.
                   The pose's covariance has gathered since the first scan:
                   it is that of the registrations, carried along the path and inflated by lio.Odometry.COV_SCALE, which comes from one LiDAR in streets
    odometry_untrusted   the same, every scan's, lost or not
    /tf            odom_frame -> the frame of the cloud. tf:=false if the robot's description already gives that frame a parent
    /diagnostics   diagnostic_msgs/DiagnosticArray. share: matched fraction of the scan; weak: directions of the pose that the scan does not hold,
                   each as (translation, rotation); lost: the pose is not to be trusted; state, piece and why: those of types.Health; and the
                   counts that live_node.py explains. Here also: poses, the scans that have one; dropped_scans, left out because `keep` of them
                   were waiting. WARN for a scan that is weak or lost and when scans are missing or left out, ERROR for a message that is refused

With trajectory:=out.txt the poses are written when the node is stopped (Ctrl-C), in the TUM format.

Parameters: odom_frame (odom), tf (true), voxel (m, 0 to choose it from the first scan), nearest and farthest (m, 0.5 and 100), keep (scans that
may wait, 20: 2 s at 10 Hz), deskew (true; false if the driver corrects the scans but leaves their times in), stop_on_new_piece (false), silence (s
without a message after which the topic is said to be silent, 1.0: see live_node.py), trajectory (no file) and reliable (true). A driver that
publishes best effort, as sensor-data QoS does, needs reliable:=false; until then nothing arrives, and ROS says in a warning that the QoS is
incompatible. Reliable is the default because clouds of this size get lost on the way without it: of 40 scans of KITTI 00, 2 MB each, at 10 Hz on one machine, a subscriber that did nothing else received 16 with best effort and 40 with reliable.

After the clock jumps back (a bag played again) the odometry starts anew, with a new map and origin: see live_node.py.

Limits: a jump of the clock is the only thing that restarts it; the map holds what lies within 100 m of the sensor and forgets the rest; no loop closure and
no IMU, for which there is lidar_inertial_node.py."""
from collections import deque

import numpy as np

from sensor_msgs.msg import PointCloud2

import live_node
from slamfoundry import lio
from slamfoundry.core.time import NS
from slamfoundry.core.types import Trajectory


class Scans(live_node.Core):
    """The odometry of one stream of PointCloud2 messages. The same steps as odometry.lidar, one message at a time."""

    def __init__(self, keep=20, voxel=None, nearest=0.5, farthest=100.0, deskew=True):
        super().__init__(("points",), keep, "poses", "dropped_scans")
        self.voxel, self.nearest, self.farthest = voxel, nearest, farthest
        self.scans, self.timed, self.est, self.stamps = deque(), None if deskew else False, None, []
        self.before = None                                             # the piece of the pose before, None if there was none or it was lost

    def read(self, kind, msg, stamp):
        stamp, P, s, self.timed = live_node.scan(msg, stamp, self.nearest, self.farthest, self.timed, empty="points" in self._last)
        return stamp, (P, s)

    def put(self, kind, stamp, data):
        self.scans.append((stamp, *data))
        self.bounded(self.scans, self.keep, "dropped_scans")

    def waiting(self):
        return len(self.scans)

    def waits_for(self):
        return "the scan before them is not done"

    def take(self):
        return self.scans.popleft() if self.scans else None

    def work(self, job):
        stamp, P, s = job
        said = ()
        if self.est is None:
            if not len(P):
                raise ValueError("no point in range to start from")
            voxel = self.voxel or live_node.voxel_size(P)
            self.est = lio.Odometry(voxel_src=voxel, voxel_merge=min(0.5, voxel), deskew=0.0 if s is None else 1.0, covariance=True)
            said = (f"voxel size {voxel} m; " + ("scans are used as they are" if s is None else
                                                 "scans are corrected for the motion during a sweep"),)
        if s is not None:                                               # lio counts a sweep in intervals between scans, its middle at 0.5
            s = 0.5 + s / (stamp - self.stamps[-1] if self.stamps else NS)
        n = len(self.est.poses)
        T, more = live_node.warned(lambda: self.est.step(P, s, t=stamp))
        health = self.est.health()
        if len(self.est.poses) == n:                                    # nothing could be started from this scan
            return live_node.Result(stamp, None, self.frames["points"], health, said=(*said, *more))
        # the twist is a difference of two poses: none after a silence, where it holds the correction, or from one piece to the next
        twist, twist_cov = self.est.twist((stamp - self.stamps[-1]) / NS) if self.stamps and self.before == health.piece else (None, None)
        self.before = None if health.state == "lost" else health.piece
        self.stamps.append(stamp)
        self.count["poses"] += 1
        weak = self.est.weak[-1]
        values = {"share": f"{self.est.share[-1]:.3f}", "weak": len(weak)} | {f"weak_{i}": " ".join(f"{v:.3f}" for v in w) for i, w in enumerate(weak)}
        return live_node.Result(stamp, T, self.frames["points"], health, values, said=(*said, *more), cov=self.est.pose_covariance(),
                                twist=twist, twist_cov=twist_cov)

    def trajectory(self):
        if not self.stamps:
            return None
        return Trajectory(np.array(self.stamps), np.array(self.est.poses), "odom", self.frames["points"]), []


class LidarOdometry(live_node.LiveNode):
    def __init__(self):
        super().__init__("slamfoundry_lidar_odometry", dict(keep=20, voxel=0.0, nearest=0.5, farthest=100.0, deskew=True), self.make)

    def make(self, p):
        return Scans(p["keep"], p["voxel"] or None, p["nearest"], p["farthest"], p["deskew"]), {"points": (PointCloud2, 5)}


if __name__ == "__main__":
    live_node.main(LidarOdometry)
