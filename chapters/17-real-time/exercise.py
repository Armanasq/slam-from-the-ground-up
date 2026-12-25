"""Chapter 17, your lab: the exclusive-time profiler and the bounded-queue drop rule.

Fill in the three methods and the function below, then run
    python chapters/17-real-time/exercise.py              (yours)
    python chapters/17-real-time/exercise.py --reference  (slamfoundry's, must print "all agree")
It first runs your profiler on the hand example of the text (frame 0 to 10, A from 1 to 7, B inside A from 3 to 6)
and on 200 frames of nested stages read from a seeded fake clock, and compares the per-stage sums with the book's.
Then it replays the profile's service times of KITTI 00 frames 0 to 599 (data/queue.json, written by validate.py)
at three times KITTI's rate through your drop rule, keep-last with depth 1 and drop-newest with depth 2, and compares
the drop counts. Under a second.
"""
import json
import sys
from collections import deque
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import profile

REF = "--reference" in sys.argv
HERE = Path(__file__).resolve().parent


class Exclusive:
    """eq-rt-exclusive. A stack of open stages; every interval between two clock reads goes to the stage on top of
    the stack, or to "other" when the stack is empty. self.row holds seconds per stage; self.last the last read."""

    def __init__(self, clock):
        self.clock, self.rows = clock, []

    def begin_frame(self):
        self.row, self.stack = {}, []
        self.t0 = self.last = self.clock()

    def enter(self, name):
        """Charge the time since self.last to the stage on top (or "other"), push name, move self.last."""
        raise NotImplementedError("eq-rt-exclusive: charge the enclosing stage up to now, then push")

    def leave(self):
        """Charge the time since self.last to the stage on top, pop it, move self.last."""
        raise NotImplementedError("eq-rt-exclusive: charge the stage being left, then pop")

    def end_frame(self):
        """Charge the rest to "other", store the wall time under "wall", append the row to self.rows."""
        raise NotImplementedError("eq-rt-exclusive: the rest of the frame is 'other'; wall = now - t0")


def offer(waiting, i, depth, policy):
    """eq-rt-drop. Item i arrives while the consumer is busy; waiting is a deque of item numbers. With room
    (depth None or len(waiting) < depth) append i and return None. Otherwise 'drop_oldest' removes and returns the
    oldest waiting item, then appends i; 'drop_newest' returns i and leaves waiting as it is."""
    raise NotImplementedError("eq-rt-drop: room? append. Full? keep-last pushes out the oldest")


if REF:
    class Exclusive(Exclusive):                                   # slamfoundry's Profiler, through the same interface
        def begin_frame(self):
            self.p = profile.Profiler(self.clock)
            self.cm = self.p.frame()
            self.cm.__enter__()
            self.st = []

        def enter(self, name):
            self.st.append(self.p.stage(name))
            self.st[-1].__enter__()

        def leave(self):
            self.st.pop().__exit__(None, None, None)

        def end_frame(self):
            self.cm.__exit__(None, None, None)
            r = self.p.rows["main"][0]
            r.pop("n_stages", None)
            self.rows.append(r)


def drops(arrive, service, depth, policy):
    """One consumer, served in arrival order; your offer() decides what a full queue does. Returns the dropped count."""
    if REF:
        return int(profile.simulate_queue(arrive, service, depth, policy)[2].sum())
    waiting, free, n_drop = deque(), -np.inf, 0
    for i, a in enumerate(arrive):
        while waiting and free <= a:                              # serve what can be served before this arrival
            j = waiting.popleft()
            free = max(free, arrive[j]) + service[j]
        if not waiting and free <= a:                             # idle: start at once
            free = a + service[i]
            continue
        n_drop += offer(waiting, i, depth, policy) is not None
    return n_drop


# the hand example: frame 0..10, A 1..7, B 3..6
ex = Exclusive(iter([0, 1, 3, 6, 7, 10]).__next__)
ex.begin_frame(); ex.enter("A"); ex.enter("B"); ex.leave(); ex.leave(); ex.end_frame()
h = ex.rows[0]
# 200 frames on the seeded fake clock of validate.py
rng = np.random.default_rng(17)
ticks = np.cumsum(rng.integers(1, 1000, 6 * 200)).astype(float) * 1e-6
ex = Exclusive(iter(ticks).__next__)
for _ in range(200):
    ex.begin_frame(); ex.enter("A"); ex.enter("B"); ex.leave(); ex.leave(); ex.end_frame()
tot = {s: sum(r[s] for r in ex.rows) for s in ("A", "B", "other", "wall")}
q = json.loads((HERE / "data" / "queue.json").read_text())
arr, svc = np.array(q["stamps"]) / 3, np.array(q["service_ms"]) / 1000

hand = (h["A"], h["B"], h["other"], h["wall"])
print(f"hand example: A, B, other, wall = {hand}, by hand (3, 3, 4, 10): {'agree' if hand == (3, 3, 4, 10) else 'DIFFER'}")
gap = tot["A"] + tot["B"] + tot["other"] - tot["wall"]
print(f"200 frames: stages sum to the wall time within {abs(gap):.1e} s (should be below 1e-9)")
ok = hand == (3, 3, 4, 10) and abs(gap) < 1e-9
ok &= compare([
    ("ex_A_s", f"{tot['A']:.6f}", 0, 1e-6),
    ("ex_B_s", f"{tot['B']:.6f}", 0, 1e-6),
    ("ex_other_s", f"{tot['other']:.6f}", 0, 1e-6),
    ("ex_drop_s3", drops(arr, svc, 1, "drop_oldest"), 0, 0),
    ("ex_drop_s3_newest2", drops(arr, svc, 2, "drop_newest"), 0, 0),
], __file__)
sys.exit(0 if ok else 1)
