"""What the three nodes beside it share: stamps and counts of what arrives, a queue between the callbacks and the estimator,
and what goes out. Not a node by itself.

The callbacks only decode a message and queue it; one thread works through the queue. So a node that is slower than its sensors keeps reading them, and
what it cannot work on stays in a queue of its own, of `keep` frames: the oldest is left out when another comes, and counted. The subscriptions keep
everything until the node takes it, so ROS does not overwrite what waits without saying so. A message that was lost before it reached the node
(transport, a driver) shows as a step of its topic's stamps above 1.5 times the usual one, and is counted as missing.
/diagnostics carries every count and `waiting`, the frames that wait behind the one just done. It is a WARN when more than half of `keep` wait, a
node that falls behind says so before it leaves anything out, and whenever one of these counts has grown:
    missing_T    messages of topic T that the stamps say never arrived. It is a lower bound: a message before the first that arrived or after the
                 last one cannot be seen, and losses of half the messages or more look like a slower topic
    refused_T    messages of T that cannot be used: no stamp, not after the one before, or not decodable. Each is also an ERROR of its own
    dropped_*    frames or IMU samples left out because the queue was full
    others       said where they are counted
While frames wait and none is worked on (a sensor has stopped, say), a WARN comes once a second."""
import signal
import statistics
import sys
import threading
import warnings
from collections import Counter, deque
from typing import NamedTuple

import numpy as np

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import TransformBroadcaster

from slamfoundry import odometry
from slamfoundry.core.time import NS
from slamfoundry.io import bag, tum
from slamfoundry.pose import R_to_quat

TROUBLE = "missing_", "refused_", "dropped_", "failed", "lonely", "no_imu", "not_at_rest", "imu_gaps", "before_imu"       # counts that are a WARN
IMU_KEEP = 20000                                                       # IMU samples that may wait: 100 s at 200 Hz


class Result(NamedTuple):
    """What working on one frame gave. stamp in ns; T is None while there is no pose; health: types.Health; values: more for /diagnostics."""
    stamp: int
    T: np.ndarray
    child: str
    health: object
    values: dict = {}
    keyframes: tuple = ()                                              # (stamp, T) of poses that will not change any more
    said: tuple = ()                                                   # warnings of the library


class Core:
    """The part of a node without ROS. add takes a message in, take gives the next job or None, work does it. add and take are called with a lock held,
    work without it, and only take and work touch what work changes."""

    def __init__(self, topics, keep, *counts):
        if keep < 1:
            raise ValueError("keep has to be 1 or more")
        self.keep, self.count, self.frames = keep, Counter(), {}
        self._last, self._steps = {}, {k: deque(maxlen=20) for k in topics}
        self.count.update(dict.fromkeys(("failed", *counts), 0))        # every key from the start: two threads read this dict
        for k in topics:
            self.count.update({f"received_{k}": 0, f"missing_{k}": 0, f"refused_{k}": 0})

    def add(self, kind, msg):
        """One message of topic kind. ValueError or KeyError if it cannot be used; nothing but the count of refused ones has changed then."""
        try:
            head = msg.header.stamp.sec * NS + msg.header.stamp.nanosec
            last = self._last.get(kind)
            if not head:
                raise ValueError("the header has no stamp")
            if last and head <= last[0]:
                raise ValueError(f"the stamp {head} ns does not come after the one before")
            stamp, data = self.read(kind, msg, head)                   # stamp: the time of the data, the middle of a sweep, say
            if last and stamp <= last[1]:
                raise ValueError(f"the data of {stamp} ns do not come after those before")
        except (ValueError, KeyError):
            self.count[f"refused_{kind}"] += 1
            raise
        if last:                                                       # the first five steps are judged once the usual step is known
            step, steps = stamp - last[1], self._steps[kind]
            judged = [*steps, step] if len(steps) == 4 else [step] if len(steps) > 4 else []
            steps.append(step)
            if judged:
                usual = statistics.median(steps)
                self.count[f"missing_{kind}"] += sum(round(d / usual) - 1 for d in judged if d > 1.5 * usual)
        self._last[kind] = head, stamp
        self.frames[kind] = msg.header.frame_id
        self.count[f"received_{kind}"] += 1
        self.put(kind, stamp, data)

    def bounded(self, queue, keep, count):
        while len(queue) > keep:
            queue.popleft()
            self.count[count] += 1

    def trouble(self):
        return {k: v for k, v in self.count.items() if v and k.startswith(TROUBLE)}

    def stalled(self):
        """How many frames lie here, whatever they wait for: waiting() counts those that can become a job."""
        return self.waiting()

    def trajectory(self):
        """What is written at the end, a types.Trajectory and notes in words; or None."""
        return None


class LiveNode(Node):
    """make(parameters) gives the Core and its topics, {kind: (message type, most to take each time it wakes)}. A kind is also the name of its topic."""

    def __init__(self, name, parameters, make):
        super().__init__(name)
        p = {k: self.declare_parameter(k, v).value for k, v in
             dict(parameters, odom_frame="odom", tf=True, reliable=True, trajectory="").items()}
        self.core, topics = make(p)
        self.frame, self.file = p["odom_frame"], p["trajectory"]
        self.odometry = self.create_publisher(Odometry, "odometry", 10)
        self.keyframes = self.create_publisher(Odometry, "keyframes", 100)
        self.health = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.tf = TransformBroadcaster(self) if p["tf"] else None
        self.ready, self.stopping, self.said, self.done, self.stamp = threading.Condition(), False, {}, 0, None
        reliability = ReliabilityPolicy.RELIABLE if p["reliable"] else ReliabilityPolicy.BEST_EFFORT
        for kind, (message, most) in topics.items():
            # KEEP_ALL: with a history of fixed depth ROS overwrites what waits and does not say so. Played 40 times too fast, a depth of 5 lost
            # 88 of 93 clouds before the node saw the first, and no stamp could show it. So everything is taken, and `keep` decides what is left out
            self.listen(kind, message, QoSProfile(history=HistoryPolicy.KEEP_ALL, reliability=reliability), most)
        self.create_timer(1.0, self.tick)
        self._ticked = 0, 0
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def listen(self, kind, message, qos, most):
        """A subscription whose callback takes everything that waits. rclpy takes one message of a topic each time it wakes, and waking takes long
        while the other thread holds Python's lock, so the IMU falls behind and the frames wait for it. On a loaded machine, five plays of 30 s of
        EuRoC each way, 4241 IMU samples came in more than 0.3 s later than to a subscriber that does nothing else; with this, 1122."""
        def callback(msg):
            for _ in range(most):                                       # no more, or one topic could keep the others waiting
                self.got(kind, msg)
                with sub.handle:                                        # as rclpy's own executor takes a message (Humble)
                    more = sub.handle.take_message(sub.msg_type, sub.raw)
                if more is None:
                    return
                msg = more[0]
            self.got(kind, msg)
        sub = self.create_subscription(message, kind, callback, qos)

    def got(self, kind, msg):
        with self.ready:
            self.stamp = msg.header.stamp
            try:
                self.core.add(kind, msg)
                wrong = None
            except (ValueError, KeyError) as e:                          # KeyError: a cloud without x, y or z
                wrong, counts = f"{kind} left out: {e}", dict(self.core.count)
            self.ready.notify()
        if wrong:
            self.get_logger().error(wrong, throttle_duration_sec=5.0)
            self.report(msg.header.stamp, DiagnosticStatus.ERROR, wrong, counts)

    def run(self):
        """The thread that works. It ends when close has been called and nothing is left that can be worked on."""
        while True:
            with self.ready:
                job = self.core.take()
                if job is None:
                    if self.stopping:
                        return
                    self.ready.wait()
                    continue
            try:
                self.publish(self.core.work(job))
            except Exception as e:                                       # whatever it is: a dead thread would fall behind without a word
                self.core.count["failed"] += 1
                self.get_logger().error(f"a frame was left out: {type(e).__name__}: {e}", throttle_duration_sec=5.0)
                self.report(self.stamp, DiagnosticStatus.ERROR, f"a frame was left out: {e}", dict(self.core.count))
            self.done += 1

    def message(self, stamp, T, child):
        out = Odometry(child_frame_id=child)
        out.header.stamp.sec, out.header.stamp.nanosec = divmod(int(stamp), NS)
        out.header.frame_id = self.frame
        w, x, y, z = map(float, R_to_quat(T[:3, :3]))
        at, to = out.pose.pose.position, out.pose.pose.orientation
        at.x, at.y, at.z = map(float, T[:3, 3])
        to.w, to.x, to.y, to.z = w, x, y, z
        return out

    def publish(self, r):
        """What one frame gave. Silent once ROS has been shut down."""
        if r is None:
            return
        for said in r.said:
            self.get_logger().warning(said)
        if not rclpy.ok():
            return
        for stamp, T in r.keyframes:
            self.keyframes.publish(self.message(stamp, T, r.child))
        head = self.message(r.stamp, np.eye(4), r.child).header
        if r.T is not None:
            out = self.message(r.stamp, r.T, r.child)
            self.odometry.publish(out)
            if self.tf:
                t = TransformStamped(header=out.header, child_frame_id=r.child)
                at = out.pose.pose.position
                t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = at.x, at.y, at.z
                t.transform.rotation = out.pose.pose.orientation
                self.tf.sendTransform(t)
        with self.ready:
            counts, trouble, waiting = dict(self.core.count), self.core.trouble(), self.core.waiting()
        grown = [f"{k} {v}" for k, v in trouble.items() if v > self.said.get(k, 0)]
        self.said = trouble
        if waiting > self.core.keep // 2:
            grown.append(f"falling behind: {waiting} frames wait, {self.core.keep} are kept")
        state, piece, why = r.health
        message = {"ok": "tracking"}.get(state, state) + (": " + ", ".join(grown) if grown else "")
        level = DiagnosticStatus.WARN if state != "ok" or grown or r.said else DiagnosticStatus.OK
        values = {"state": state, "lost": str(state == "lost").lower(), "piece": piece, "why": why} | r.values | counts | {"waiting": waiting}
        self.report(head.stamp, level, message, values)

    def tick(self):
        """Once a second: frames that wait while none is worked on, and counts that have grown without a frame to carry them."""
        with self.ready:
            waiting, stalled, trouble, counts, stamp = (self.core.waiting(), self.core.stalled(), self.core.trouble(), dict(self.core.count),
                                                        self.stamp)
        stuck = stalled and self._ticked == (self.done, 1)
        self._ticked = self.done, int(bool(stalled))
        grown = [f"{k} {v}" for k, v in trouble.items() if v > self.said.get(k, 0)]
        if stamp is None or not (stuck or grown):
            return
        self.said = trouble
        why = [f"{stalled} frames wait and none was worked on for a second: {self.core.waits_for()}"] if stuck else []
        self.report(stamp, DiagnosticStatus.WARN, ", ".join(why + grown), counts | {"waiting": waiting})

    def report(self, stamp, level, message, values):
        if not rclpy.ok():
            return
        status = DiagnosticStatus(level=level, name=f"{self.get_name()}: odometry", message=message,
                                  values=[KeyValue(key=k, value=str(v)) for k, v in values.items()])
        out = DiagnosticArray(status=[status])
        out.header.stamp = stamp
        self.health.publish(out)

    def close(self):
        """Work through what is left, then write the trajectory."""
        with self.ready:
            self.stopping = True
            self.ready.notify()
        self.thread.join()
        print(f"counts: {dict(self.core.count)}, waiting {self.core.waiting()}", flush=True)     # ROS is down: no logger any more
        if self.file:
            end = self.core.trajectory()
            if end is None:
                print(f"no pose, so {self.file} is not written", flush=True)
                return
            traj, notes = end
            tum.write_trajectory(self.file, traj)
            print(*notes, f"{len(traj.T)} poses written to {self.file}", sep="\n", flush=True)


def scan(msg, stamp, nearest, farthest, timed, empty=False):
    """A PointCloud2 as odometry.lidar takes a scan: (stamp, points (n, 3) between nearest and farthest, their times, whether they carry times). With
    times the stamp is the middle of the sweep in ns and the times count from there, else they are None. timed: what the scan before said, None at the
    first. ValueError without a point in range, unless empty."""
    points = bag.DECODE["sensor_msgs/msg/PointCloud2"](msg)
    P = np.stack([points[c] for c in "xyz"], 1).astype(float)
    r = np.linalg.norm(P, axis=1)
    good = (r > nearest) & (r < farthest)                               # false for NaN as well
    P = P[good]
    if not len(P) and not empty:
        raise ValueError(f"no point between {nearest} and {farthest} m")
    if timed is not False:
        try:
            t = bag.point_times(points[good], stamp)
            middle = (int(t.min()) + int(t.max())) // 2 if len(t) else stamp
            return middle, P, t - middle, True
        except ValueError:
            if timed:
                raise
    return stamp, P, None, False


def voxel_size(P):
    """The voxel size odometry.lidar chooses for a first scan, in m."""
    return next((v for v in odometry.VOXELS if len(odometry._thin(P, v)) >= odometry.LEAST), odometry.VOXELS[-1])


def main(node):
    if {"-h", "--help"} & set(sys.argv[1:]):
        print(sys.modules[node.__module__].__doc__)
        return
    rclpy.init()
    live = node()
    try:
        rclpy.spin(live)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)                      # ros2 launch and Ctrl-C send two; the second would cut the trajectory off
        live.close()


def warned(call):
    """(what call returns, the library's warnings in words)."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        out = call()
    return out, tuple(dict.fromkeys(str(w.message) for w in said))
