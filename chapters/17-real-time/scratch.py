"""Chapter 17 from scratch: a camera, a tracker and a mapper on a virtual
clock, so that every queue, lock and race can be replayed exactly.
Run it: python scratch.py"""

import heapq
from collections import deque
from itertools import count

import numpy as np


class Clock:
    """Runs processes in the order of virtual time, in whole ms. A process
    is a generator. It yields a number of ms to work or sleep, or a Queue
    to wait for an item, which `yield` then returns."""

    def __init__(self):
        self.now, self.events, self.order = 0, [], count()

    def wake(self, process, item=None, after=0):
        # the counter decides between events at the same time
        event = (self.now + after, next(self.order), process, item)
        heapq.heappush(self.events, event)

    def run(self):
        while self.events:
            self.now, _, process, item = heapq.heappop(self.events)
            try:
                ask = process.send(item)
            except StopIteration:
                continue
            if isinstance(ask, Queue):
                ask.wait(process)
            else:
                self.wake(process, after=int(ask))


class Queue:
    """Holds at most `depth` waiting items and pushes out the oldest."""

    def __init__(self, clock, depth=None):
        self.clock, self.depth = clock, depth
        self.items, self.idle, self.dropped = deque(), deque(), []

    def put(self, item):
        if self.idle:
            self.clock.wake(self.idle.popleft(), item)
            return
        self.items.append(item)
        if self.depth is not None and len(self.items) > self.depth:
            self.dropped.append(self.items.popleft())

    def wait(self, process):
        if self.items:
            self.clock.wake(process, self.items.popleft())
        else:
            self.idle.append(process)

    def offer(self, item, limit):
        """Put, unless `limit` items are waiting already."""
        accepted = len(self.items) < limit
        if accepted:
            self.put(item)
        return accepted


def source(clock, queue, items, period):
    for item in items:
        queue.put((item, clock.now))
        yield period


def server(clock, queue, work, log):
    """Serves items for ever. The log holds (item, arrival, finish)."""
    while True:
        item, arrival = yield queue
        yield work[item]
        log.append((item, arrival, clock.now))


def percentile(x, p):
    """The smallest value that at least p % of x do not exceed."""
    return np.sort(x)[int(np.ceil(p / 100 * len(x))) - 1]


class Slam:
    """Two threads that share a map. Its two parts, poses and points, carry
    the number of the last keyframe that changed them, so a reader can
    tell whether it saw one map or a mixture of two."""

    def __init__(self, n=600, period=50, depth=1, threads=2, share="swap",
                 slow=1, limit=3, stamps=True, stop=False,
                 adjust=(150, 251)):
        rng = np.random.default_rng(0)
        # drawn per frame, so that every variant gets the same work
        self.track_ms = rng.integers(20, 41, n)
        self.map_ms = rng.integers(*adjust, n) * slow
        t = np.arange(n) * period / 1000
        self.x = 10 * t + 5 * np.sin(t / 2)  # the car, in metres
        self.threads, self.share, self.limit = threads, share, limit
        self.stamps, self.stop, self.clock = stamps, stop, Clock()
        self.frames = Queue(self.clock, depth)
        self.keyframes, self.key = Queue(self.clock), Queue(self.clock)
        self.key.put("the key")
        self.map = {"poses": 0, "points": 0}
        self.log, self.mapped = [], []
        self.lost = self.torn = self.refused = self.left_out = 0
        self.clock.wake(source(self.clock, self.frames, range(n), period))
        self.clock.wake(self.tracker())
        self.clock.wake(self.mapper())
        self.clock.run()

    def tracker(self):
        last, x, v = -1, self.x[0], 0.0
        for served in count():
            k, arrival = yield self.frames
            if "lock" in self.share:
                yield self.key
            view = self.map
            poses = view["poses"]
            yield self.track_ms[k]
            self.torn += view["points"] != poses
            if "lock" in self.share:
                self.key.put("the key")
            gap = k - last if self.stamps else 1
            # further off than the search radius: relocalise
            self.lost += abs(x + v * gap - self.x[k]) > 0.4 and served > 1
            last, x, v = k, self.x[k], (self.x[k] - x) / gap
            if served % 5 == 0:
                if self.threads == 1:
                    yield self.map_ms[k]
                elif not self.keyframes.offer((k, self.clock.now),
                                              self.limit):
                    self.refused += 1
            self.log.append((k, arrival, self.clock.now))

    def mapper(self):
        while True:
            k, arrival = yield self.keyframes
            if self.share == "lock":
                yield self.key
            left = self.map_ms[k] - 10  # adjust a private copy
            part = 50 if self.stop else left
            while left > 0 and not (self.stop and self.keyframes.items):
                yield min(part, left)
                left -= part
            self.left_out += max(left, 0)
            if self.share == "short lock":
                yield self.key
            if self.share == "swap":
                yield 10
                self.map = {"poses": k, "points": k}
            else:
                self.map["poses"] = k
                yield 10
                self.map["points"] = k
            if "lock" in self.share:
                self.key.put("the key")
            self.mapped.append((k, arrival, self.clock.now))


def serve(work, period, depth=None):
    """One source and one server. Returns the log and the dropped."""
    clock, log = Clock(), []
    queue = Queue(clock, depth)
    clock.wake(source(clock, queue, range(len(work)), period))
    clock.wake(server(clock, queue, work, log))
    clock.run()
    return np.array(log), [item for item, _ in queue.dropped]


def test_seven_frames_by_hand():
    log, dropped = serve([250] * 7, 100, depth=1)
    assert dropped == [1, 3, 5]
    assert log.tolist() == [[0, 0, 250], [2, 200, 500], [4, 400, 750],
                            [6, 600, 1000]]


def test_unbounded_queue_is_lindley():
    work = np.random.default_rng(1).integers(1, 200, 500)
    log, dropped = serve(work, 100)
    f = 0
    for k, s in enumerate(work):
        f = max(100 * k, f) + s
        assert log[k].tolist() == [k, 100 * k, f]
    assert dropped == []


def test_overload():
    for depth in (1, 3):
        log, dropped = serve([250] * 5000, 100, depth)
        assert abs(len(dropped) / 5000 - (1 - 100 / 250)) < 0.001
        assert (log[:, 2] - log[:, 1]).max() <= (depth + 1) * 250


def test_seven_keyframes_by_hand():
    clock, log = Clock(), []
    queue = Queue(clock)

    def tracker():
        for k in range(7):
            accepted.append(queue.offer((k, clock.now), 3))
            yield 100

    accepted = []
    clock.wake(server(clock, queue, [250] * 7, log))
    clock.wake(tracker())
    clock.run()
    assert accepted == [True] * 6 + [False]
    assert [f - a for _, a, f in log] == [250, 400, 550, 700, 850, 1000]


def test_percentile():
    assert percentile([5, 1, 4, 2, 3], 50) == 3
    x = np.random.default_rng(2).random(601)
    for p in (1, 50, 99, 100):
        assert percentile(x, p) == np.percentile(x, p,
                                                 method="inverted_cdf")


def test_replay_is_exact():
    a, b = Slam(share="bare"), Slam(share="bare")
    assert a.log == b.log and a.torn == b.torn > 0
    for share in ("lock", "short lock", "swap"):
        s = Slam(share=share)
        assert s.torn == 0
        # every frame is served or dropped: nobody waits for ever
        assert len(s.log) + len(s.frames.dropped) == 600


def test_prediction_across_gaps():
    # the car accelerates by at most 1.25 m/s^2: 6 frames after the last
    # one, 0.3 s, a constant velocity is wrong by about 0.1 m, not 0.4
    s = Slam(threads=1)
    assert 0 < np.diff([k for k, _, _ in s.log]).max() <= 6
    assert len(s.frames.dropped) > 100 and s.lost == 0


def torn(share):
    """Torn frames when every adjustment takes 150, 151, ... 199 ms."""
    return [Slam(share=share, adjust=(ms, ms + 1)).torn
            for ms in range(150, 200)]


def test_no_timing_tears():
    assert max(torn("swap")) == max(torn("short lock")) == 0
    # the same sweep finds the race where there is one, and one lucky
    # timing where it hides
    assert min(torn("bare")) == 0 < max(torn("bare"))


def test_stopped_mapper():
    # a keyframe every 250 ms, for each at least 440 ms of adjustment. It
    # waits for a part and a write at most, 60 ms, and is itself stopped
    # 60 ms after the next one. The tracker adds 20 ms of jitter
    s = Slam(slow=3, stop=True)
    assert Slam(stop=True).mapped == Slam().mapped  # nobody asks
    assert s.refused == 0
    assert max(f - a for _, a, f in s.mapped[:-1]) <= 60 + 250 + 20 + 60


def main():
    print(f"{'':25}frames   lost  torn    latency (ms)     keyframes")
    print(f"{'':25}dropped              p50   p99  last  refused  worst")
    for name, options in (
        ("one thread, no bound", {"threads": 1, "depth": None}),
        ("one thread, keep last", {"threads": 1}),
        ("  no frame numbers", {"threads": 1, "stamps": False}),
        ("two threads, swap", {}),
        ("two threads, lock", {"share": "lock"}),
        ("  only to write", {"share": "short lock"}),
        ("two threads, nothing", {"share": "bare"}),
        ("mapper 3 x slower", {"slow": 3}),
        ("  never refused", {"slow": 3, "limit": np.inf}),
        ("  stops when asked", {"slow": 3, "stop": True}),
    ):
        s = Slam(**options)
        ms = np.array([f - a for _, a, f in s.log])
        worst = max([f - a for _, a, f in s.mapped], default=0)
        print(f"{name:22} {len(s.frames.dropped):6} {s.lost:8} {s.torn:5}"
              f" {percentile(ms, 50):6} {percentile(ms, 99):5} {ms[-1]:5}"
              f" {s.refused:6} {worst:8}")
    asked = sum(s.map_ms[k] for k, _, _ in s.mapped)
    print(f"stopped mapper: {s.left_out / asked:.0%} of the work left out")
    print("torn frames at 150, 151, ... 199 ms, nothing shared safely:")
    row = torn("bare")
    print(*row[:25])
    print(*row[25:])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
