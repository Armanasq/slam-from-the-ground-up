"""A ROS 2 node around slamfoundry's stereo-inertial odometry (vio.StereoInertial): two Image topics and an Imu in; odometry, tf and diagnostics out.
Written for Humble.

    source /opt/ros/humble/setup.bash
    PYTHONPATH=<this repository>:$PYTHONPATH /usr/bin/python3 ros2/stereo_inertial_node.py --ros-args -p cameras:=camchain-imucam.yaml \
        -p imu_noise:=imu.yaml -r left:=/cam0/image_raw -r right:=/cam1/image_raw -r imu:=/imu0

The two files are Kalibr's, as for `slamfoundry odometry`. Each message is taken as that command takes it (slamfoundry/pipeline/odometry.py): images of
equal stamps (1 ms) are a pair, a pair waits for the IMU to reach it, and the estimator gets the samples up to there.

Published; odometry and /tf are silent while the state is lost, and a new piece has a frame of its own (live_node.py):
    odometry       nav_msgs/Odometry, one per image pair from the start on: the newest state, T_odom_imu with z up, at the time of the image on
                   the IMU's clock. It is the IMU's motion on top of the last keyframe, and is not corrected later. With the twist in the IMU's frame.
                   The pose's covariance has gathered since the start of the piece; it is the window's, inflated by vio.StereoInertial.COV_SCALE, which
                   is large and comes from three flights of one drone. The twist's is inflated by the same and nothing has judged it
    odometry_untrusted   the same, every pair's, the IMU's alone too
    keyframes      nav_msgs/Odometry, a keyframe when it leaves the window, about 2 s late: its pose does not change any more. None of a lost time;
                   each in the frame of its piece. No twist and no covariance (1e6)
    /tf            odom_frame -> the frame of the IMU, with each odometry. tf:=false if something else gives that frame a parent
    /diagnostics   state (ok, weak, lost), piece and why of types.Health, and the counts that live_node.py explains. Here also: pairs, given to the
                   estimator; lonely, images without a partner; dropped_pairs, pairs left out because `keep` of them were waiting; imu_gaps, pairs left
                   out because more than half of the IMU before them was missing; before_imu, pairs older than the first IMU sample
A new piece (after 5 s without tracks) is a world of its own, in the next frame. After a shorter loss the same frame goes on, with what the IMU
drifted meanwhile.

With trajectory:=out.txt the keyframes are written when the node is stopped (Ctrl-C), in the TUM format: the file that `slamfoundry odometry` writes
for a bag of the same messages, if none was lost or left out. The command takes the time of the bag's first message as zero, the node the earlier of
the first IMU sample and the first pair; where those differ, the two differ by rounding.

Parameters: cameras, imu_noise (files); keep (pairs that may wait, 40: 2 s at 20 Hz, for ROS alone held the IMU back up to 1.5 s from a subscriber
on one machine); imu_range ([gyro rad/s, acc m/s^2], the full scale of the sensor; [0.0, 0.0] to check
nothing); odom_frame (odom); tf (true); reliable (true: a driver that publishes best effort needs false); stop_on_new_piece (false);
silence (s without a message after which a topic is said to be silent, 1.0: see live_node.py); trajectory (no file).

After the clock jumps back (a bag played again) the estimator starts anew, in a new world, and has to find a start again: see live_node.py.

Limits: on a busy machine the estimator falls behind the images and pairs are left out: see /diagnostics. A jump of the clock is the only thing that
restarts it. Those of vio.StereoInertial (docs/known-issues.md)."""
from collections import deque

import numpy as np

from sensor_msgs.msg import Image, Imu

import live_node
from slamfoundry import odometry, vio
from slamfoundry.core.time import NS
from slamfoundry.core.types import Trajectory
from slamfoundry.io import bag, kalibr

AHEAD = 100                             # images of one side that may wait for a partner, 5 s at 20 Hz; the callback takes 30 of a side at once


class Stereo(live_node.Core):
    """The odometry of one stream of messages: odometry.stereo_inertial, one message at a time. calibration and noise: as of vio.StereoInertial."""

    def __init__(self, calibration, noise=vio.Noise(), keep=40, imu_range=None):
        super().__init__(("imu", "left", "right"), keep, "pairs", "lonely", "dropped_pairs", "dropped_imu", "imu_gaps", "before_imu")
        self.est = vio.StereoInertial(calibration, noise, imu_range=imu_range, covariance=True)
        self.offset = calibration["cam0"].t_d or 0.0
        self.shift = round(self.offset * NS)
        self.imu, self.sides, self.pairs = deque(), {"left": deque(), "right": deque()}, deque()
        self.first, self.begin, self.fed = None, None, -np.inf         # stamp of time zero; times of the first and the last sample given to est
        self.done, self.seen = 0, 0                                    # keyframes of est.window.out that have gone out; pairs with a state
        self.dark = set()                                              # times of the states that were lost, as the window has them

    def read(self, kind, msg, stamp):
        if kind == "imu":
            x = bag.DECODE["sensor_msgs/msg/Imu"](msg)
            if not np.isfinite(x).all():
                raise ValueError("an IMU sample that is not finite, or that says it has no gyroscope or accelerometer")
            return stamp, x
        return stamp, odometry._grey(bag.DECODE["sensor_msgs/msg/Image"](msg))

    def put(self, kind, stamp, data):
        if kind == "imu":
            self.imu.append((stamp, data))
            return self.bounded(self.imu, live_node.IMU_KEEP, "dropped_imu")
        self.sides[kind].append((stamp, data))
        L, R = self.sides["left"], self.sides["right"]
        while L and R:
            if abs(L[0][0] - R[0][0]) <= odometry.SAME:
                self.pairs.append((L[0][0], L.popleft()[1], R.popleft()[1]))
            else:
                (L if L[0][0] < R[0][0] else R).popleft()
                self.count["lonely"] += 1
        self.bounded(L, AHEAD, "lonely")                               # the other side has stopped
        self.bounded(R, AHEAD, "lonely")
        self.bounded(self.pairs, self.keep, "dropped_pairs")

    def waiting(self):
        return len(self.pairs)

    def stalled(self):
        return len(self.pairs) or len(self.sides["left"]) + len(self.sides["right"])

    def waits_for(self):
        return "they wait for the IMU to reach them" if self.pairs else "they have no partner from the other camera"

    def take(self):
        """(IMU samples up to the oldest pair, the pair), when the IMU has reached it."""
        if not self.pairs or self.first is None and not self.imu:
            return None
        stamp, left, right = self.pairs[0]
        if self.first is None:
            self.first = min(stamp, self.imu[0][0])
        t = (stamp - self.first) / NS
        newest = (self.imu[-1][0] - self.first) / NS if self.imu else self.fed
        if not t + self.offset <= newest:
            return None
        samples = []
        while self.imu and not self.fed >= t + self.offset:
            s, x = self.imu.popleft()
            self.fed = (s - self.first) / NS
            samples.append((self.fed, x))
        self.pairs.popleft()
        return samples, t, stamp, left, right

    def work(self, job):
        samples, t, stamp, left, right = job
        if self.begin is None:
            self.begin = samples[0][0]
        said = []
        for s, x in samples:
            said += live_node.warned(lambda: self.est.imu(s, x[:3], x[3:]))[1]
        if t + self.offset < self.begin:
            self.count["before_imu"] += 1
            return None
        self.count["pairs"] += 1
        stamp += self.shift
        try:
            x, more = live_node.warned(lambda: self.est.images(t, left, right))
        except ValueError as e:
            if not str(e).startswith("IMU gap"):                       # the images go on after a hole
                raise
            self.count["imu_gaps"] += 1
            x, more = None, (str(e),)
        self.seen += x is not None
        health = self.est.health()
        if x is not None and health.state == "lost":
            self.dark.add(t + self.offset)
        new, self.done = self.est.window.out[self.done:], len(self.est.window.out)
        # what leaves the window is of the newest piece that has started: health names the one to come when a piece has just been given up
        piece = len(self.est.pieces) - 1
        keyframes = tuple((self.first + int(np.rint(k * NS)), _T(state), piece) for k, state in new if k not in self.dark)
        cov, twist, twist_cov = (None, None, None) if x is None else self.est.odometry()
        return live_node.Result(stamp, None if x is None else _T(x), self.frames["imu"], health, {"with_state": self.seen},
                                keyframes, (*said, *more), cov, twist, twist_cov)

    def trajectory(self):
        """As odometry.stereo_inertial ends: the keyframes left in the window, and of all pieces the one with the most."""
        self.est.window.flush()
        if not self.est.window.out:
            return None
        out, left_out = odometry._longest(self.est.window.out, self.est.pieces, self.est.ends)
        t, X = zip(*out)
        stamps = self.first + np.rint(np.array(t) * NS).astype(np.int64)
        return (Trajectory(stamps, np.array([_T(x) for x in X]), "world", "imu"),
                [f"left out: {what}, {a:.3f} to {b:.3f} s" for what, a, b in left_out])


def _T(x):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = x.R, x.p
    return T


class StereoInertialNode(live_node.LiveNode):
    def __init__(self):
        super().__init__("slamfoundry_stereo_inertial", dict(cameras="", imu_noise="", keep=40, imu_range=[0.0, 0.0]), self.make)

    def make(self, p):
        if not p["cameras"] or not p["imu_noise"]:
            raise SystemExit("give the camchain and imu.yaml of Kalibr: --ros-args -p cameras:=camchain-imucam.yaml -p imu_noise:=imu.yaml")
        noise = vio.Noise(**kalibr.imu(p["imu_noise"]).noise)
        core = Stereo(kalibr.cameras(p["cameras"]), noise, p["keep"], tuple(p["imu_range"]) if any(p["imu_range"]) else None)
        return core, {"imu": (Imu, 2000), "left": (Image, 30), "right": (Image, 30)}


if __name__ == "__main__":
    live_node.main(StereoInertialNode)
