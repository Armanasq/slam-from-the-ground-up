"""What the three nodes beside it share: stamps and counts of what arrives, a queue between the callbacks and the estimator,
and what goes out. Not a node by itself.

The callbacks only decode a message and queue it; one thread works through the queue. So a node that is slower than its sensors keeps reading them, and
what it cannot work on stays in a queue of its own, of `keep` frames: the oldest is left out when another comes, and counted.
The subscriptions hold a bounded history of what the node has not taken yet (KEEP_LAST): `keep` messages of a topic with frames, 10 at least, and 100
times as many of the IMU, whose rate is that much higher at most. So memory stays bounded however fast the messages come, and what the history cannot
hold, ROS writes over. A message that never reached the node, written over or lost on the way, shows as a step of its topic's stamps above 1.5 times
the usual one, the lower quartile of the last 20, and is counted as missing, from the sixth message of a topic on. The middleware's own event of lost messages is counted too, as lost: in ROS 2 Humble, Fast DDS raised it
for what the publisher had written over before it was sent (110 of 110) and for some of what a best effort subscription did not get, never for what
the subscription itself had written over, and Cyclone DDS not at all. Those losses show in the stamps as well, so the two are not to be added.
What cannot be seen: messages lost before the first that reached the node or after the last one, and part of the losses when they are many, because
long steps then pass for usual ones. With messages taken out of recorded stamps (KITTI, EuRoC, TUM) at random, nothing was missed up to 40 % lost,
1 to 2 % of them at half, about 10 % at 60 % and 30 % at 70 %. Humble gives a subscription no sequence numbers that would show the rest.

What goes out is what the estimator stands behind, judged from health() before anything is sent; what a navigation stack then sees:
    ok, weak   odometry and /tf; weak with its covariance, which is large along what is not held
    lost       both fall silent, and tf goes on answering with the last transform: whoever uses them needs a timeout. odometry_untrusted goes on
    new piece  a frame of its own: odom_frame, then odom_frame_2, odom_frame_3, ... The old one ends with no successor and nothing joins the two, so a
               map -> odom has to be found again. stop_on_new_piece:=true ends the node instead
odometry_untrusted has every estimate, as odometry would, the lost ones too; keyframes leaves out those of a lost time. The first message in a new frame,
and the first after a silence, may lie far from the last one sent. Within a frame that step is the motion during the silence and what the estimate
drifted meanwhile. A frame's number is piece in /diagnostics plus 1.

Each odometry message has the estimator's covariances in the order and frames of nav_msgs/Odometry: the pose's in the header frame, position then
rotation about that frame's axes; the twist and its covariance in the child frame. Where nothing is estimated the diagonal is 1e6, never zero, which a
filter would take for exact; the twist is then zero.

/diagnostics carries every count and `waiting`, the frames that wait behind the one just done. It is a WARN when more than half of `keep` wait, a
node that falls behind says so before it leaves anything out, and whenever one of these counts has grown:
    missing_T    messages of topic T that the stamps say never arrived: a lower bound, see above
    lost_T       messages of T that the middleware says it lost
    refused_T    messages of T that cannot be used: no stamp, not after the one before, or not decodable. Each is also an ERROR of its own
    dropped_*    frames or IMU samples left out because the queue was full
    others       said where they are counted
While frames wait and none is worked on (a sensor has stopped, say), a WARN comes once a second.

Silence and age go by the steady clock of this machine, not by stamps, so that a stopped clock or a paused simulation hides nothing. A topic is silent
when nothing has arrived on it for more than `silence` s (a parameter, 1.0), or for more than 5 of its usual steps (the lower quartile above) if that
is longer; a topic of which nothing has come yet counts from the start of the node. While a topic is silent an ERROR comes once a second with its name
and for how long, and in the values `silent`, the names, and `output_age`, the s since the last message on odometry (none before the first). Once it
goes on, one message says so. With no topic silent, but no message on odometry for longer than that limit of the frames' topic, the ERROR says state
stale: the estimator is too slow or stuck, or cannot start again. A lost estimator that goes on working is lost, not stale. No pose is made up and no
transform is sent again. Each frame has latency_ms, from its arrival in the node to its publication, and is counted in late_frames, a WARN, when that
is more than the usual step of its topic, the time there is until the next one. Nothing of all this is said once the node is being stopped.
What cannot be seen: these reports come from a timer in the thread that runs the callbacks. While that thread is held up (a callback that does not
return, Python's lock not given up), or when the process is gone, nothing comes: whoever depends on the node needs a timeout on /diagnostics too. A topic
slower than `silence` may be called silent once, between its first two messages, for its step is not known yet. The steps are those of the stamps: a bag
played much slower than it was recorded needs a larger silence, and late_frames judges by the sensor's rate, not the player's.

A clock that jumps back (a bag played again, a driver that starts over). A message more than 1 s behind the one before on its topic is held back. If the
next of its topic goes on from it, still behind where the topic was, the clock has jumped: the estimator starts anew, as a new node would, and what was estimated before is worked
through and written to the trajectory file. If not, it was a late message and is refused. Each new start writes a file of its own, out.txt, then
out.2.txt, out.3.txt and so on, and none that is there already is written over; its pieces in /diagnostics, and so the frames, go on counting. clock_jumps counts them,
and left_waiting the frames that could not be worked on any more when the clock jumped. Old messages of other topics that arrive after the jump
are refused. A jump back of 1 s or less, and one forward, are not noticed as jumps.

When the node is stopped it works through what waits and then writes the trajectory. ros2 launch sends SIGTERM 5 s after its Ctrl-C and kills 5 s after
that: from the SIGTERM on the node has 3 s more for what waits, leaves the rest (the `waiting` of the last line it prints) and writes."""
import os
import signal
import statistics
import sys
import threading
import time
import warnings
from collections import Counter, deque
from pathlib import Path
from typing import NamedTuple

import numpy as np

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos_event import SubscriptionEventCallbacks, UnsupportedEventTypeError
from rclpy.utilities import try_shutdown
from tf2_ros import TransformBroadcaster

from slamfoundry import odometry
from slamfoundry.core.time import NS
from slamfoundry.io import bag, tum
from slamfoundry.pose import R_to_quat

TROUBLE = "missing_", "lost_", "refused_", "dropped_", "failed", "lonely", "no_imu", "not_at_rest", "imu_gaps", "before_imu", "clock_", "left_", "late_"  # these WARN
UNKNOWN = 1e6 * np.eye(6)              # a covariance where nothing is estimated: large, never zero, which a filter would take for exact
JUMP = NS                              # ns: a stamp this far behind, with the next going on from it, is a clock that has jumped back
HURRY = 3.0                            # s for what waits after ros2 launch has lost patience: its SIGTERM, and 5 s later its SIGKILL
IMU_KEEP = 20000                                                       # IMU samples that may wait: 100 s at 200 Hz


class Result(NamedTuple):
    """What working on one frame gave. stamp in ns; T is None while there is no pose; health: types.Health; values: more for /diagnostics."""
    stamp: int
    T: np.ndarray
    child: str
    health: object
    values: dict = {}
    keyframes: tuple = ()                                              # (stamp, T, piece) of poses that will not change any more
    said: tuple = ()                                                   # warnings of the library
    cov: np.ndarray = None                                             # of the pose, (6, 6) as nav_msgs/Odometry has it; None: not estimated
    twist: np.ndarray = None                                           # (6,) linear then angular, in the child frame
    twist_cov: np.ndarray = None


class Core:
    """The part of a node without ROS. add takes a message in, take gives the next job or None, work does it. add and take are called with a lock held,
    work without it, and only take and work touch what work changes."""

    def __init__(self, topics, keep, *counts):
        if keep < 1:
            raise ValueError("keep has to be 1 or more")
        self.keep, self.count, self.frames = keep, Counter(), {}
        self._last, self._early, self._steps = {}, {}, {k: deque(maxlen=20) for k in topics}
        self.held, self.old, self.back = {}, {}, 0                      # see add and follow
        self.run_number, self.piece, self.next_piece = 1, 0, 0          # which start of the estimator this is, and its pieces in /diagnostics
        self.came, self.shift = {}, 0                                   # {stamp of a frame: when it arrived}; a Result's stamp is that plus shift
        every = "failed", "clock_jumps", "left_waiting", "late_frames", *counts
        self.count.update(dict.fromkeys(every, 0))                      # every key from the start: two threads read this dict
        for k in topics:
            self.count.update({f"received_{k}": 0, f"missing_{k}": 0, f"lost_{k}": 0, f"refused_{k}": 0})

    def add(self, kind, msg):
        """One message of topic kind. ValueError or KeyError if it cannot be used; nothing but the count of refused ones has changed then.
        Returns [], or, when this message shows that the clock has jumped back, the (kind, msg) that a new Core has to be given (see follow), the one
        held back before among them: this Core takes no more."""
        try:
            head = msg.header.stamp.sec * NS + msg.header.stamp.nanosec
            last = self._last.get(kind)
            if not head:
                raise ValueError("the header has no stamp")
            if kind in self.held:
                first, _ = self.held[kind]
                steps = self._steps[kind]                               # a topic slower than 1 Hz goes on after more than JUMP
                if first < head <= min(first + max(JUMP, 2 * statistics.median(steps) if steps else 0), last[0]):
                    again = sorted(((s, k, m) for k, (s, m) in self.held.items() if abs(s - first) <= JUMP), key=lambda x: x[0])
                    self.refuse_held(keep=[k for _, k, _ in again])
                    return [(k, m) for _, k, m in again] + [(kind, msg)]
                del self.held[kind]                                    # a single late message
                self.count[f"refused_{kind}"] += 1
            if last and last[0] - head > JUMP:
                self.held[kind] = head, msg
                return []
            if not last and kind in self.old and self.back + JUMP < head and self.old[kind] < head <= self.old[kind] + JUMP:
                self.old[kind] = head
                raise ValueError(f"the stamp {head} ns is of before the clock jumped back")
            if last and head <= last[0]:
                raise ValueError(f"the stamp {head} ns does not come after the one before")
            stamp, data = self.read(kind, msg, head)                   # stamp: the time of the data, the middle of a sweep, say
            if last and stamp <= last[1]:
                raise ValueError(f"the data of {stamp} ns do not come after those before")
        except (ValueError, KeyError):
            self.count[f"refused_{kind}"] += 1
            raise
        if last:
            self._judge(kind, stamp - last[1])
        self._last[kind] = head, stamp
        self.frames[kind] = msg.header.frame_id
        self.count[f"received_{kind}"] += 1
        if kind != "imu":
            self.came[stamp] = time.monotonic()
            if len(self.came) > 4 * self.keep + 400:                    # of frames that never gave a result
                del self.came[next(iter(self.came))]
        self.put(kind, stamp, data)
        return []

    def _judge(self, kind, step):
        """Counts the messages that a step between two stamps of topic kind leaves out. A lost message only lengthens a step, so the usual one is the
        lower quartile of the last 20. Nothing is said before five are known, and the first 20 are judged again with each that comes."""
        steps = self._steps[kind]
        early = len(steps) < steps.maxlen
        steps.append(step)
        if len(steps) < 5:
            return
        usual = self.usual_step(kind)
        missed = sum(round(d / usual) - 1 for d in (steps if early else [step]) if d > 1.5 * usual)
        self.count[f"missing_{kind}"] += missed - (self._early.get(kind, 0) if early else 0)
        if early:
            self._early[kind] = missed

    def usual_step(self, kind):
        """The usual step of topic kind in ns, the lower quartile of the last 20, for a lost message only lengthens a step. None before the second."""
        steps = self._steps[kind]
        return sorted(steps)[len(steps) // 4] if steps else None

    def refuse_held(self, keep=()):
        """Count what is held back and is not going to be used."""
        for kind in self.held:
            if kind not in keep:
                self.count[f"refused_{kind}"] += 1
        self.held = {}

    def follow(self, before, again):
        """Take over from the Core `before`, whose add has returned `again`: the counts go on in it."""
        stamp = again[0][1].header.stamp
        self.back = stamp.sec * NS + stamp.nanosec
        self.old = {k: v[0] for k, v in before._last.items()}
        self.count, self.run_number = before.count, before.run_number + 1
        self.count["clock_jumps"] += 1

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
             dict(parameters, odom_frame="odom", tf=True, reliable=True, trajectory="", stop_on_new_piece=False, silence=1.0).items()}
        if not 0 < p["silence"] < float("inf"):                         # false for NaN as well
            raise ValueError(f"silence has to be a number of seconds above 0, not {p['silence']}")
        self.core, topics = make(p)
        self.fresh, self.cores = lambda: make(p)[0], deque([self.core])   # self.core takes what arrives, cores[0] is worked on
        self.frame, self.file = p["odom_frame"], p["trajectory"]
        self.stops, self.sent_piece = p["stop_on_new_piece"], None     # the piece of the last message on odometry
        self.odometry = self.create_publisher(Odometry, "odometry", 10)
        self.untrusted = self.create_publisher(Odometry, "odometry_untrusted", 10)
        self.keyframes = self.create_publisher(Odometry, "keyframes", 100)
        self.health = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.tf = TransformBroadcaster(self) if p["tf"] else None
        self.ready, self.stopping, self.said, self.done, self.stamp = threading.Condition(), False, {}, 0, None
        self.until = float("inf")                                      # when close gives up on what waits: see hurry
        self.silence, self.topics, self.paced = p["silence"], list(topics), [k for k in topics if k != "imu"]    # paced: the topics of the frames
        self.started, self.heard, self.steps, self.quiet = time.monotonic(), {}, {}, []      # heard: when each last arrived; quiet: said to be silent
        self.published, self.lost_at, self.resumed = None, 0.0, 0.0    # when a pose last went out on odometry, a frame was lost, a silence ended
        reliability = ReliabilityPolicy.RELIABLE if p["reliable"] else ReliabilityPolicy.BEST_EFFORT
        for kind, (message, most) in topics.items():
            # not KEEP_ALL: fed 1.2 MB clouds for 60 s as fast as they would go, the node then held 620 MB and was still growing, the DDS history
            # alone allowing 5000 of them
            depth = max(self.core.keep, 10) * (100 if kind == "imu" else 1)
            self.listen(kind, message, QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=depth, reliability=reliability), most)
        self.create_timer(1.0, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))    # the ROS clock stands still with a paused simulation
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

        def lost(event):
            with self.ready:
                self.core.count[f"lost_{kind}"] += event.total_count_change
        try:
            sub = self.create_subscription(message, kind, callback, qos, event_callbacks=SubscriptionEventCallbacks(message_lost=lost))
        except UnsupportedEventTypeError:                               # a middleware without the event
            sub = self.create_subscription(message, kind, callback, qos)

    def limit(self, kind):
        """The s without a message after which topic kind is silent. With self.ready held."""
        step = self.core.usual_step(kind)
        if step:
            self.steps[kind] = step                                     # kept: after a jump of the clock the new Core knows none yet
        return max(self.silence, 5 * self.steps.get(kind, 0) / NS)

    def silent(self, now):
        """{topic: in words} of the topics that are silent at now, none once the node is being stopped. With self.ready held."""
        if self.stopping or self.until < float("inf"):
            return {}
        gone = {k: now - self.heard.get(k, self.started) for k in self.topics}
        return {k: f"no message on {k} for {s:.1f} s" if k in self.heard else f"no message yet on {k}, {s:.1f} s after the start"
                for k, s in gone.items() if s > self.limit(k)}

    def got(self, kind, msg):
        now = time.monotonic()
        with self.ready:
            gone = now - self.heard.get(kind, self.started)
            if gone > self.silence and gone > self.limit(kind):
                self.resumed = now                                      # the last pose is old because of the silence, not the estimator
            self.heard[kind] = now
            self.stamp = msg.header.stamp
            refused = self.core.count[f"refused_{kind}"]
            try:
                again = self.core.add(kind, msg)
                wrong = None if self.core.count[f"refused_{kind}"] == refused else f"{kind}: a message before this one came late and was left out"
            except (ValueError, KeyError) as e:                          # KeyError: a cloud without x, y or z
                again, wrong = [], f"{kind} left out: {e}"
            if again:
                before, self.core = self.core, self.fresh()
                self.core.follow(before, again)
                self.cores.append(self.core)
            counts = dict(self.core.count)
            self.ready.notify()
        if wrong:
            self.get_logger().error(wrong, throttle_duration_sec=5.0)
            self.report(msg.header.stamp, DiagnosticStatus.ERROR, wrong, counts)
        for kind, msg in again:
            self.got(kind, msg)

    def run(self):
        """The thread that works. It ends when close has been called and nothing is left that can be worked on."""
        while True:
            with self.ready:
                core = self.cores[0]
                job = None if time.monotonic() > self.until else core.take()
                if job is None:
                    if len(self.cores) == 1:
                        if self.stopping:
                            return
                        self.ready.wait()
                        continue
                    self.cores.popleft()                                 # the clock has jumped: nothing more comes to this one
            if job is None:
                self.finish(core)
                continue
            try:
                self.publish(core, core.work(job))
            except Exception as e:                                       # whatever it is: a dead thread would fall behind without a word
                core.count["failed"] += 1
                self.get_logger().error(f"a frame was left out: {type(e).__name__}: {e}", throttle_duration_sec=5.0)
                self.report(self.stamp, DiagnosticStatus.ERROR, f"a frame was left out: {e}", dict(core.count))
            self.done += 1

    def finish(self, core):
        """The end of an estimator that the clock left behind: count what it can no longer work on, write its poses, and say so."""
        with self.ready:
            core.refuse_held()
            core.count["left_waiting"] += core.waiting()
            following = self.cores[0]
            following.next_piece = following.piece = core.next_piece
        said = f"the clock jumped back: the estimator starts anew as piece {core.next_piece}; " + "; ".join(self.write(core))
        if rclpy.ok():
            self.get_logger().warning(said)
        self.report(self.stamp, DiagnosticStatus.WARN, said, dict(core.count) | {"piece": core.next_piece})

    def write(self, core):
        """core's trajectory into its file, if a file is asked for. Returns what there is to say, in words."""
        if not self.file:
            return []
        out = Path(self.file)
        if core.run_number > 1:
            n = core.run_number
            while (out := out.with_name(f"{Path(self.file).stem}.{n}{out.suffix}")).exists():
                n += 1
        try:
            end = core.trajectory()
            if end is None:
                return [f"no pose, so {out} is not written"]
            traj, notes = end
            part = out.with_name(out.name + ".part")                    # whole or not at all
            tum.write_trajectory(part, traj)
            os.replace(part, out)
            return [*notes, f"{len(traj.T)} poses written to {out}"]
        except Exception as e:                                           # a full disk must not end the thread that works
            return [f"{out} is not written: {type(e).__name__}: {e}"]

    def message(self, stamp, T, child, cov=None, twist=None, twist_cov=None, piece=0):
        out = Odometry(child_frame_id=child)
        out.pose.covariance = np.asarray(UNKNOWN if cov is None else cov, float).ravel()
        out.twist.covariance = np.asarray(UNKNOWN if twist_cov is None else twist_cov, float).ravel()
        if twist is not None:
            v, w = out.twist.twist.linear, out.twist.twist.angular
            v.x, v.y, v.z, w.x, w.y, w.z = map(float, twist)
        out.header.stamp.sec, out.header.stamp.nanosec = divmod(int(stamp), NS)
        out.header.frame_id = f"{self.frame}_{piece + 1}" if piece else self.frame
        w, x, y, z = map(float, R_to_quat(T[:3, :3]))
        at, to = out.pose.pose.position, out.pose.pose.orientation
        at.x, at.y, at.z = map(float, T[:3, 3])
        to.w, to.x, to.y, to.z = w, x, y, z
        return out

    def publish(self, core, r):
        """What one frame of core gave: see the head of this file. Silent once ROS has been shut down."""
        if r is None:
            return
        for said in r.said:
            self.get_logger().warning(said)
        if not rclpy.ok():
            return
        state, piece, why = r.health
        piece += core.piece
        core.next_piece = max(core.next_piece, piece + 1)          # a piece can fall back to an earlier one; no number is used twice
        for stamp, T, of in r.keyframes:
            self.keyframes.publish(self.message(stamp, T, r.child, piece=core.piece + of))
        head = self.message(r.stamp, np.eye(4), r.child).header
        if self.stops and self.sent_piece not in (None, piece):
            return self.stop(head.stamp, piece, why)
        if r.T is not None:
            out = self.message(r.stamp, r.T, r.child, r.cov, r.twist, r.twist_cov, piece)
            self.untrusted.publish(out)
            if state != "lost":
                self.sent_piece = piece
                self.odometry.publish(out)
                if self.tf:
                    t = TransformStamped(header=out.header, child_frame_id=r.child)
                    at = out.pose.pose.position
                    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = at.x, at.y, at.z
                    t.transform.rotation = out.pose.pose.orientation
                    self.tf.sendTransform(t)
        latency = {}
        with self.ready:
            now = time.monotonic()
            if state == "lost":
                self.lost_at = now
            elif r.T is not None:                                       # it has gone out on odometry
                self.published = now
            came, step = core.came.pop(r.stamp - core.shift, None), core.usual_step(self.paced[0])
            if came is not None:
                latency = {"latency_ms": f"{1e3 * (now - came):.0f}"}
                core.count["late_frames"] += bool(step) and now - came > step / NS
            silent = self.silent(now)
            counts, trouble, waiting = dict(self.core.count), self.core.trouble(), sum(c.waiting() for c in self.cores)
        grown = [f"{k} {v}" for k, v in trouble.items() if v > self.said.get(k, 0)]
        self.said = trouble
        if waiting > self.core.keep // 2:
            grown.append(f"falling behind: {waiting} frames wait, {self.core.keep} are kept")
        said = grown + list(silent.values())                            # a frame that waited is worked on after its sensor has stopped
        message = {"ok": "tracking"}.get(state, state) + (": " + ", ".join(said) if said else "")
        level = DiagnosticStatus.ERROR if silent else DiagnosticStatus.WARN if state != "ok" or grown or r.said else DiagnosticStatus.OK
        values = {"state": state, "lost": str(state == "lost").lower(), "piece": piece, "why": why} | r.values | counts | latency | {"waiting": waiting}
        self.report(head.stamp, level, message, values)

    def stop(self, stamp, piece, why):
        """A new piece with stop_on_new_piece: say so and end the node. What waits is not worked on, and the last line counts it."""
        said = f"a new piece begins ({why or 'no reason given'}): the node stops, as stop_on_new_piece asks"
        self.until = 0.0
        self.get_logger().error(said)
        self.report(stamp, DiagnosticStatus.ERROR, said, dict(self.core.count) | {"piece": piece})
        try_shutdown()

    def tick(self):
        """Once a second: topics that are silent, a pose that is old, frames that wait while none is worked on, and counts that have grown without a
        frame to carry them. Nothing once the node is being stopped."""
        with self.ready:
            if self.stopping or self.until < float("inf"):
                return
            now = time.monotonic()
            waiting, stalled, trouble, counts, stamp = (self.core.waiting(), self.core.stalled(), self.core.trouble(), dict(self.core.count),
                                                        self.stamp)
            silent = self.silent(now)
            age = None if self.published is None else now - self.published
            stale = not silent and age is not None and now - max(self.published, self.lost_at, self.resumed) > max(map(self.limit, self.paced))
        stuck = stalled and self._ticked == (self.done, 1)
        self._ticked = self.done, int(bool(stalled))
        grown = [f"{k} {v}" for k, v in trouble.items() if v > self.said.get(k, 0)]
        back = [k for k in self.quiet if k not in silent]
        self.quiet = list(silent)
        if not (silent or back or stale or stuck or grown):
            return
        self.said = trouble
        said = list(silent.values()) + ([f"messages arrive on {', '.join(back)}"] if back else [])
        said += [f"no pose has gone out for {age:.1f} s"] if stale else []
        said += [f"{stalled} frames wait and none was worked on for a second: {self.core.waits_for()}"] if stuck else []
        level = DiagnosticStatus.ERROR if silent or stale else DiagnosticStatus.WARN if stuck or grown else DiagnosticStatus.OK
        values = counts | {"waiting": waiting, "silent": ", ".join(silent), "output_age": "none" if age is None else f"{age:.1f}"}
        self.report(stamp or self.get_clock().now().to_msg(), level, ", ".join(said + grown), values | ({"state": "stale"} if stale else {}))

    def report(self, stamp, level, message, values):
        if not rclpy.ok():
            return
        status = DiagnosticStatus(level=level, name=f"{self.get_name()}: odometry", message=message,
                                  values=[KeyValue(key=k, value=str(v)) for k, v in values.items()])
        out = DiagnosticArray(status=[status])
        out.header.stamp = stamp
        self.health.publish(out)

    def hurry(self, *signal_and_frame):
        """Time is running out: from now HURRY seconds for what waits. It only writes a number, so it may run at any time, as a signal does."""
        self.until = min(self.until, time.monotonic() + HURRY)

    def close(self):
        """Work through what is left, then write the trajectory."""
        with self.ready:
            self.stopping = True
            self.ready.notify()
        self.thread.join()
        self.core.refuse_held()
        left = sum(c.waiting() for c in self.cores)                      # ROS is down: no logger any more
        print(f"counts: {dict(self.core.count)}, waiting {left}", flush=True)
        for c in self.cores:                                             # more than one if time ran out before a jump was worked through
            for line in self.write(c):
                print(line, flush=True)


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
        signal.signal(signal.SIGTERM, live.hurry)                         # ros2 launch sends this 5 s after its Ctrl-C if the node is still at work
        live.close()


def warned(call):
    """(what call returns, the library's warnings in words)."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        out = call()
    return out, tuple(dict.fromkeys(str(w.message) for w in said))
