"""Running in real time (chapter 17): exclusive per-stage timing, a bounded frame queue (modelled and run with a real
producer thread), and local mapping as a second thread in virtual time with ORB-SLAM3's keyframe back-pressure.

Nothing here changes what chapter 16's system computes. The profiler wraps functions from outside (monkeypatching)
and unwrap() restores them; TwoThreadModel only decides which keyframes local mapping would have refused.
"""
import threading
import time
from collections import deque
from contextlib import contextmanager
import numpy as np

from . import system
from ..core.types import one_of


# ---------------------------------------------------------------- stage timing

class Profiler:
    """Exclusive per-stage times, one row per frame and per lane. A stage that runs inside another pauses it, so the
    stages of a frame never count the same interval twice (eq-rt-exclusive); time inside a frame but outside every
    stage goes to "other". Every interval between two clock reads is charged to exactly one stage, so the stages of a
    row sum to its "wall" up to floating-point rounding. Rows: rows[lane] is a list of dicts {stage: s, "wall": s}."""

    def __init__(self, clock=time.perf_counter):
        self.clock, self.rows, self._undo = clock, {}, []
        self._tls = threading.local()

    @contextmanager
    def frame(self, lane="main", **tags):
        t = self._tls
        t.row, t.stack = dict(tags), []
        t.t0 = t.last = self.clock()
        try:
            yield t.row
        finally:
            now = self.clock()
            t.row["other"] = t.row.get("other", 0.0) + now - t.last
            t.row["wall"] = now - t.t0
            self.rows.setdefault(lane, []).append(t.row)
            t.row = None

    @contextmanager
    def stage(self, name):
        t = self._tls
        if getattr(t, "row", None) is None:                     # outside a frame: run untimed
            yield
            return
        now = self.clock()
        top = t.stack[-1] if t.stack else "other"
        t.row[top] = t.row.get(top, 0.0) + now - t.last          # charge the enclosing stage up to here
        t.stack.append(name)
        t.row["n_stages"] = t.row.get("n_stages", 0) + 1            # an int, so table() leaves it out
        t.last = now
        try:
            yield
        finally:
            now = self.clock()
            t.row[name] = t.row.get(name, 0.0) + now - t.last
            t.stack.pop()
            t.last = now

    def wrap(self, owner, attr, name):
        """Replace owner.attr (a module function or a method) by a timed copy; unwrap() restores every one."""
        fn = getattr(owner, attr)

        def timed(*a, **k):
            with self.stage(name):
                return fn(*a, **k)
        timed.__wrapped__ = fn
        setattr(owner, attr, timed)
        self._undo.append((owner, attr, fn))

    def unwrap(self):
        while self._undo:
            owner, attr, fn = self._undo.pop()
            setattr(owner, attr, fn)

    def table(self, lane="main"):
        """{stage: array of seconds per frame} for one lane, every stage present in every row (0 where absent)."""
        rows = self.rows.get(lane, [])
        keys = sorted({k for r in rows for k in r if isinstance(r[k], float)})
        return {k: np.array([r.get(k, 0.0) for r in rows]) for k in keys}


STAGES = ("features", "track", "relocalise", "stereo", "covisibility", "bow", "culling", "local_ba", "loop", "mapping")


def instrument(prof, slam_cls=system.KeyframeSLAM):
    """Wrap the stages of chapter 16's system (names in STAGES). "mapping" is what _new_keyframe does outside its
    named sub-stages (adding points and observations); loop closing runs inside it, as in system.py. Returns prof."""
    from ..frontend import vo
    from ..estimation import ba
    for owner, attr, name in ((vo, "orb_features", "features"), (vo, "track", "track"), (vo, "project_world", "track"),
                              (slam_cls, "relocalise", "relocalise"), (vo, "stereo", "stereo"),
                              (slam_cls, "_weights", "covisibility"), (slam_cls, "_bow", "bow"),
                              (slam_cls, "_cull_points", "culling"), (slam_cls, "_cull_keyframes", "culling"),
                              (ba, "local_ba", "local_ba"), (slam_cls, "_loop", "loop"),
                              (slam_cls, "_new_keyframe", "mapping")):
        prof.wrap(owner, attr, name)
    return prof


def clock_step(clock=time.perf_counter, n=200_000):
    """The smallest nonzero difference between two successive reads of clock, over n reads: the resolution a busy
    loop can see, to compare with time.get_clock_info's declared resolution."""
    best = np.inf
    last = clock()
    for _ in range(n):
        now = clock()
        if now != last:
            best = min(best, now - last)
        last = now
    return best


def busy(seconds, clock=time.perf_counter):
    """Spin until `seconds` have passed on clock; returns the time actually spent (never less than seconds)."""
    t0 = clock()
    while clock() - t0 < seconds:
        pass
    return clock() - t0


def timer_overhead(clock=time.perf_counter, n=100_000):
    """Seconds one Profiler.stage costs, measured from outside: n empty stages inside one frame, minus an empty loop."""
    p = Profiler(clock)
    t0 = time.perf_counter()
    for _ in range(n):
        pass
    t1 = time.perf_counter()
    with p.frame():
        for _ in range(n):
            with p.stage("x"):
                pass
    t2 = time.perf_counter()
    return ((t2 - t1) - (t1 - t0)) / n


# ---------------------------------------------------------------- a frame queue, modelled

POLICIES = ("drop_oldest", "drop_newest")      # of a full queue: what goes


def simulate_queue(arrive, service, depth=None, policy="drop_oldest"):
    """One consumer taking items from a queue in arrival order. arrive: arrival times (s), non-decreasing; service:
    the time each item takes once started. depth: items that may wait besides the one being served (None:
    unbounded). An item that arrives to a full queue either pushes out the oldest waiting item ('drop_oldest', ROS 2's
    keep-last history) or is discarded itself ('drop_newest'). Returns (start, finish, dropped); start and finish are
    NaN for dropped items. eq-rt-drop gives the count for constant service times."""
    one_of("policy", policy, POLICIES)
    arrive, service = np.asarray(arrive, float), np.asarray(service, float)
    n = len(arrive)
    start, finish, dropped = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
    waiting, free = deque(), -np.inf

    def serve_until(t):                                          # the consumer works through the queue up to time t
        nonlocal free
        while waiting and free <= t:
            j = waiting.popleft()
            start[j] = max(free, arrive[j])
            finish[j] = free = start[j] + service[j]

    for i in range(n):
        serve_until(arrive[i])
        if depth is not None and len(waiting) >= depth and free > arrive[i]:
            if policy == "drop_oldest" and depth > 0:
                dropped[waiting.popleft()] = True
            else:
                dropped[i] = True
                continue
        waiting.append(i)
        serve_until(arrive[i])                                   # an idle consumer starts at once
    serve_until(np.inf)
    return start, finish, dropped


def seq_gaps(seq):
    """Frames missing between consecutive received sequence numbers: the drop count a receiver can see (eq-rt-gap).
    Returns (count, positions in seq after which a gap opens)."""
    d = np.diff(np.asarray(seq))
    return int(np.sum(d - 1)), np.flatnonzero(d > 1)


def fit_power(x, y):
    """Slope and factor of log y against log x: y ~ c x^slope."""
    s, c = np.polyfit(np.log(x), np.log(y), 1)
    return float(s), float(np.exp(c))


# ---------------------------------------------------------------- local mapping as a second thread, in virtual time

class KeyframeQueue:
    """The local-mapping thread in virtual time. A keyframe offered at time t is accepted when the mapper is idle, or
    busy with fewer than max_queue keyframes waiting; otherwise it is refused and tracking asks again at its next frame
    (ORB-SLAM3 stereo, Tracking.cc lines 3191 to 3209; the InterruptBA signal of line 3197 has no counterpart here).
    Accepted keyframes are served one at a time in order (eq-rt-lindley)."""

    def __init__(self, max_queue=3):
        self.max_queue, self.free = max_queue, -np.inf
        self.arrive, self.start, self.finish, self.refused = [], [], [], []

    def waiting(self, t):
        """Keyframes accepted before t that the mapper has not started at t (ORB-SLAM3's KeyframesInQueue)."""
        return sum(1 for s in self.start if s > t)

    def accepts(self, t):
        return self.free <= t or self.waiting(t) < self.max_queue

    def push(self, t, service):
        s = max(t, self.free)
        self.free = s + service
        self.arrive.append(t), self.start.append(s), self.finish.append(self.free)

    def latency(self):
        return np.array(self.finish) - np.array(self.arrive)


class TwoThreadModel(system.KeyframeSLAM):
    """Chapter 16's system run one frame after the other, with a virtual clock that says what two threads would have
    done: frame k arrives at k * period; tracking (the step without the keyframe) starts when the frame has arrived and
    the previous one is done; a keyframe the rule asks for is offered to a KeyframeQueue at the time tracking reached
    the decision, and its measured mapping time (times `slow`, to model a slower mapping core) is queued there. A
    refused keyframe is not made, as in ORB-SLAM3. Differences from real threads: tracking always sees the map with
    every accepted keyframe in it (no staleness), and loop closing counts as mapping time."""

    def __init__(self, *a, period=0.1, max_queue=3, slow=1.0, clock=time.perf_counter, **k):
        super().__init__(*a, **k)
        self.period, self.slow, self.clock = period, slow, clock
        self.kq = KeyframeQueue(max_queue)
        self.track_free, self.t_frame = -np.inf, []         # tracking thread free at; per frame (arrive, start, done)
        self.kf_offered, self.kf_made_frame = 0, []

    def step(self, imL, imR=None, k=None, depth=None):
        self._start = max(self.i * self.period, self.track_free)
        self._t0, self._kf_s = self.clock(), 0.0
        super().step(imL, imR, k, depth)
        done = self._start + (self.clock() - self._t0 - self._kf_s)
        self.t_frame.append((self.i - 1) * self.period), self.t_frame.append(self._start), self.t_frame.append(done)
        self.track_free = done

    def _new_keyframe(self, pts, desc, oc, imL, imR, used, ik, im_g, lost):
        t = self._start + (self.clock() - self._t0)
        must = self.i == 0 or lost                               # tracking cannot go on without these
        self.kf_offered += 1
        if not must and not self.kq.accepts(t):
            self.kq.refused.append(self.i)
            return
        t1 = self.clock()
        super()._new_keyframe(pts, desc, oc, imL, imR, used, ik, im_g, lost)
        dt = self.clock() - t1
        self._kf_s += dt
        self.kq.push(t, dt * self.slow)
        self.kf_made_frame.append(self.i)

    def frame_times(self):
        """(arrive, start, done) per frame in virtual seconds."""
        return np.array(self.t_frame).reshape(-1, 3)


# ---------------------------------------------------------------- a real camera thread and a bounded queue

def run_realtime(slam, load, n, stamps, depth=1, policy="drop_oldest", prof=None, speed=1.0):
    """Replay n frames at their timestamps (s) through a bounded frame queue into slam.step, as a camera driver would.
    A producer thread loads frame k with load(k) and puts it on the queue at (stamps[k] - stamps[0]) / speed; the
    caller's thread takes the oldest waiting frame and tracks it. depth=None: unbounded, nothing dropped. The tracker
    is given each frame's index, as a camera driver's header carries it, so its motion prediction spans the frames
    dropped since the last one; its output still has one pose per tracked frame and nothing that marks a gap. Returns a dict: sent (time each
    frame was put on the queue, all n), seq (frame indices tracked, in order), dropped (the producer's own list),
    start, finish (per tracked frame, s from the start) and the wall time."""
    one_of("policy", policy, POLICIES)
    cv = threading.Condition()
    waiting, dropped, sent, done = deque(), [], np.full(n, np.nan), [False]
    t0 = time.perf_counter() + 0.2

    def producer():
        for k in range(n):
            fr = load(k)
            dt = t0 + (stamps[k] - stamps[0]) / speed - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            with cv:
                sent[k] = time.perf_counter() - t0
                if depth is not None and len(waiting) >= depth:
                    if policy == "drop_oldest" and depth > 0:
                        dropped.append(waiting.popleft()[0])
                    else:
                        dropped.append(k)
                        continue
                waiting.append((k, fr))
                cv.notify()
        with cv:
            done[0] = True
            cv.notify()

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    seq, start, finish = [], [], []
    while True:
        with cv:
            while not waiting and not done[0]:
                cv.wait()
            if not waiting:
                break
            k, (imL, imR) = waiting.popleft()
            ts = time.perf_counter() - t0
        if prof is not None:
            with prof.frame(k=k):
                slam.step(imL, imR, k)
        else:
            slam.step(imL, imR, k)
        seq.append(k), start.append(ts), finish.append(time.perf_counter() - t0)
    th.join()
    return dict(sent=sent, seq=np.array(seq), dropped=np.array(sorted(dropped), int), start=np.array(start),
                finish=np.array(finish), wall=time.perf_counter() - t0)
