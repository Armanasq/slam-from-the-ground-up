"""A ROS 2 node around slamfoundry's LiDAR odometry: PointCloud2 in; odometry, tf and diagnostics out. Written for Humble.

    source /opt/ros/humble/setup.bash
    PYTHONPATH=<this repository>:$PYTHONPATH /usr/bin/python3 ros2/lidar_odometry_node.py --ros-args -r points:=/velodyne_points

Each scan is taken as `slamfoundry odometry` takes it (slamfoundry/pipeline/odometry.py): the same range filter, choice of the voxel size and
correction for the motion during a sweep, so a bag played through the node gives the command's poses, if no message is lost on the way. The pose is
that of the LiDAR in the frame of the first scan, stamped with the middle of the sweep where the points carry their time, else with the message's stamp.

Published, one of each per scan:
    odometry       nav_msgs/Odometry. No twist, and a covariance of zeros that means "not estimated", not "exact": do not fuse it as it is
    /tf            odom_frame -> the frame of the cloud. tf:=false if the robot's description already gives that frame a parent
    /diagnostics   diagnostic_msgs/DiagnosticArray. share: matched fraction of the scan; weak: directions of the pose that the scan does not hold,
                   each as (translation, rotation); lost: the pose is not to be trusted; piece and why: those of types.Health.
                   WARN for a lost scan, ERROR for a message that is left out

Parameters: odom_frame (odom), tf (true), voxel (m, 0 to choose it from the first scan), nearest and farthest (m, 0.5 and 100), depth (messages
that may wait, 5) and reliable (true). A driver that publishes best effort, as sensor-data QoS does, needs reliable:=false; until then nothing
arrives, and ROS says in a warning that the QoS is incompatible. Reliable is the default because clouds of this size get lost on the way without it:
of 40 scans of KITTI 00, 2 MB each, at 10 Hz on one machine, a subscriber that did nothing else received 16 with best effort and 40 with reliable.

Limits: the prediction takes the scans to be evenly spaced, so messages dropped because the node was too slow make it worse; nothing restarts it, and
after the clock jumps back (a bag played again) every scan is refused until the node is started anew; no loop closure and no IMU."""
import numpy as np

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from tf2_ros import TransformBroadcaster

from slamfoundry import lio, odometry
from slamfoundry.core.time import NS
from slamfoundry.io import bag
from slamfoundry.pose import R_to_quat


class Scans:
    """The odometry of one stream of PointCloud2 messages. The same steps as odometry.lidar, one message at a time."""

    def __init__(self, voxel=None, nearest=0.5, farthest=100.0):
        self.voxel, self.nearest, self.farthest = voxel, nearest, farthest
        self.est, self.timed, self.last = None, None, None

    def step(self, msg):
        """(stamp in ns, T_first_now) of one message. ValueError for a message that cannot be used; the odometry is then as it was."""
        points = bag.DECODE["sensor_msgs/msg/PointCloud2"](msg)
        stamp, s = msg.header.stamp.sec * NS + msg.header.stamp.nanosec, None
        if not stamp:
            raise ValueError("the header has no stamp")
        P = np.stack([points[c] for c in "xyz"], 1).astype(float)
        r = np.linalg.norm(P, axis=1)
        good = (r > self.nearest) & (r < self.farthest)                 # false for NaN as well
        P, timed = P[good], self.timed
        if timed is not False:
            try:
                t = bag.point_times(points[good], stamp)
                middle = (int(t.min()) + int(t.max())) // 2 if len(t) else stamp
                stamp, s, timed = middle, t - middle, True
            except ValueError:
                if timed:
                    raise
                timed = False
        if self.last is not None and stamp <= self.last:
            raise ValueError(f"the scan at {stamp} ns does not come after the one before")
        if self.est is None:
            if not len(P):
                raise ValueError(f"no point between {self.nearest} and {self.farthest} m")
            voxel = self.voxel or next((v for v in odometry.VOXELS if len(odometry._thin(P, v)) >= odometry.LEAST), odometry.VOXELS[-1])
            self.est = lio.Odometry(voxel_src=voxel, voxel_merge=min(0.5, voxel), deskew=1.0 if timed else 0.0)
        if s is not None:
            s = 0.5 + s / (stamp - self.last if self.last is not None else NS)
        T = self.est.step(P, s)
        self.last, self.timed = stamp, timed
        return stamp, T


class LidarOdometry(Node):
    def __init__(self):
        super().__init__("slamfoundry_lidar_odometry")
        p = {k: self.declare_parameter(k, v).value for k, v in
             dict(odom_frame="odom", tf=True, voxel=0.0, nearest=0.5, farthest=100.0, depth=5, reliable=True).items()}
        self.scans = Scans(p["voxel"] or None, p["nearest"], p["farthest"])
        self.frame = p["odom_frame"]
        qos = QoSProfile(depth=p["depth"], reliability=ReliabilityPolicy.RELIABLE if p["reliable"] else ReliabilityPolicy.BEST_EFFORT)
        self.odometry = self.create_publisher(Odometry, "odometry", 10)
        self.health = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.tf = TransformBroadcaster(self) if p["tf"] else None
        self.create_subscription(PointCloud2, "points", self.cloud, qos)

    def cloud(self, msg):
        try:
            stamp, T = self.scans.step(msg)
        except (ValueError, KeyError) as e:                              # KeyError: a cloud without x, y or z
            self.get_logger().error(f"scan left out: {e}", throttle_duration_sec=5.0)
            return self.report(msg.header.stamp, DiagnosticStatus.ERROR, f"scan left out: {e}", {})
        head = Odometry().header
        head.stamp.sec, head.stamp.nanosec = divmod(stamp, NS)
        head.frame_id = self.frame
        w, x, y, z = map(float, R_to_quat(T[:3, :3]))
        out = Odometry(header=head, child_frame_id=msg.header.frame_id)
        at, to = out.pose.pose.position, out.pose.pose.orientation
        at.x, at.y, at.z = map(float, T[:3, 3])
        to.w, to.x, to.y, to.z = w, x, y, z
        self.odometry.publish(out)
        if self.tf:
            t = TransformStamped(header=head, child_frame_id=msg.header.frame_id)
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = at.x, at.y, at.z
            t.transform.rotation = to
            self.tf.sendTransform(t)
        est = self.scans.est
        if len(est.poses) == 1:                                          # what the command puts into its notes
            self.get_logger().info(f"voxel size {est.voxel_src} m; " + ("scans are corrected for the motion during a sweep" if self.scans.timed
                                                                        else "no time per point, scans are used as they are"))
        share, weak, lost, health = est.share[-1], est.weak[-1], est.lost[-1], est.health()
        values = {"share": f"{share:.3f}", "lost": str(bool(lost)).lower(), "weak": str(len(weak)), "piece": str(health.piece), "why": health.why}
        values |= {f"weak_{i}": " ".join(f"{v:.3f}" for v in w) for i, w in enumerate(weak)}
        self.report(head.stamp, DiagnosticStatus.WARN if lost else DiagnosticStatus.OK, "lost" if lost else "tracking", values)

    def report(self, stamp, level, message, values):
        status = DiagnosticStatus(level=level, name=f"{self.get_name()}: odometry", message=message,
                                  values=[KeyValue(key=k, value=v) for k, v in values.items()])
        out = DiagnosticArray(status=[status])
        out.header.stamp = stamp
        self.health.publish(out)


def main():
    rclpy.init()
    try:
        rclpy.spin(LidarOdometry())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
