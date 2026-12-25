"""Tests of slamfoundry.profile against answers worked by hand and against queueing formulas (chapter 17)."""
import time
import numpy as np
from slamfoundry import profile


class FakeClock:
    """A clock that reads the values given, one per call: the profiler's arithmetic can then be checked exactly."""

    def __init__(self, ticks):
        self.ticks = iter(ticks)

    def __call__(self):
        return next(self.ticks)


def test_exclusive_times_by_hand():
    # frame opens at 0; A enters at 1; B (inside A) enters at 3 and leaves at 6; A leaves at 7; frame closes at 10.
    # Exclusive: A = (3 - 1) + (7 - 6) = 3, B = 3, other = 1 + 3 = 4; they sum to the wall time 10.
    p = profile.Profiler(FakeClock([0, 1, 3, 6, 7, 10]))
    with p.frame():
        with p.stage("A"):
            with p.stage("B"):
                pass
    r = p.rows["main"][0]
    assert (r["A"], r["B"], r["other"], r["wall"]) == (3, 3, 4, 10)


def test_stage_outside_frame_is_untimed_and_wrap_restores():
    import math
    p = profile.Profiler()
    with p.stage("x"):
        pass
    assert p.rows == {}
    f = math.sqrt
    p.wrap(math, "sqrt", "sqrt")
    with p.frame():
        assert math.sqrt(4.0) == 2.0
    p.unwrap()
    assert math.sqrt is f and "sqrt" in p.rows["main"][0]


def test_busy_loop_is_charged_to_its_stage():
    p = profile.Profiler()
    with p.frame():
        with p.stage("spin"):
            profile.busy(0.002)
    r = p.rows["main"][0]
    assert r["spin"] >= 0.002 and abs(r["spin"] + r["other"] - r["wall"]) < 1e-12


def test_queue_unbounded_is_lindley():
    # unbounded queue: finish_k = max(arrive_k, finish_{k-1}) + s_k (Lindley's recursion), nothing dropped
    rng = np.random.default_rng(0)
    a = np.cumsum(rng.exponential(1.0, 500))
    s = rng.exponential(0.9, 500)
    _, fin, drop = profile.simulate_queue(a, s)
    ref, f = [], -np.inf
    for ak, sk in zip(a, s):
        f = max(ak, f) + sk
        ref.append(f)
    assert not drop.any() and np.allclose(fin, ref, atol=1e-12)


def test_queue_depth_one_by_hand():
    # frames every 100 ms, each takes 250 ms, one may wait (keep-last): frame 0 runs 0-250; 1 waits, is pushed out by
    # 2 at 200; 2 runs 250-500; 3 waits, pushed out by 4 at 400; 4 runs 500-750 ...
    a = np.arange(7) * 0.1
    _, fin, drop = profile.simulate_queue(a, np.full(7, 0.25), depth=1)
    assert list(np.flatnonzero(drop)) == [1, 3, 5]
    assert np.allclose(fin[[0, 2, 4, 6]], [0.25, 0.5, 0.75, 1.0])
    # dropping the newest instead: 1 waits and 2 is discarded at 200; 1 runs 250-500, so 3 finds room at 300 and 4 is
    # discarded at 400; 3 runs 500-750, 5 waits, 6 is discarded
    _, _, drop = profile.simulate_queue(a, np.full(7, 0.25), depth=1, policy="drop_newest")
    assert list(np.flatnonzero(drop)) == [2, 4, 6]


def test_queue_blocking_matches_mm1k():
    # Poisson arrivals, exponential service, room for K = depth + 1 items, arrivals to a full system discarded:
    # the blocking probability is (1 - rho) rho^K / (1 - rho^(K+1)) (M/M/1/K)
    rng = np.random.default_rng(1)
    n, rho, depth = 200_000, 0.9, 3
    a = np.cumsum(rng.exponential(1.0, n))
    s = rng.exponential(rho, n)
    _, _, drop = profile.simulate_queue(a, s, depth=depth, policy="drop_newest")
    K = depth + 1
    pb = (1 - rho) * rho ** K / (1 - rho ** (K + 1))
    assert abs(drop.mean() - pb) < 0.01, (drop.mean(), pb)                 # pb = 0.160; sampling spread about 0.002


def test_seq_gaps():
    assert profile.seq_gaps([0, 1, 2, 5, 6, 9])[0] == 4
    assert list(profile.seq_gaps([0, 1, 2, 5, 6, 9])[1]) == [2, 4]


def test_fit_power_exact():
    x = np.array([10.0, 20, 40, 80])
    s, c = profile.fit_power(x, 3 * x ** 2.5)
    assert abs(s - 2.5) < 1e-12 and abs(c - 3) < 1e-9


def test_keyframe_queue_by_hand():
    # a keyframe offered every 100 ms, each takes 250 ms to map, at most 3 waiting (ORB-SLAM3 stereo):
    # accepted at 0 .. 0.5 (starts 0, .25, .5, .75, 1.0, 1.25); at 0.6 three wait (starts .75, 1.0, 1.25): refused.
    q = profile.KeyframeQueue(3)
    for k in range(7):
        t = 0.1 * k
        if q.accepts(t):
            q.push(t, 0.25)
        else:
            q.refused.append(k)
    assert q.refused == [6]
    assert np.allclose(q.latency(), [0.25, 0.4, 0.55, 0.7, 0.85, 1.0])


def test_clock_step_is_positive_and_small():
    s = profile.clock_step(time.perf_counter, 20_000)
    assert 0 < s < 1e-4


def test_keep_last_drops_exactly_when_the_unbounded_latency_passes_d_plus_one_arrivals():
    """eq-rt-nodrop, with jittered arrivals: no frame is pushed out iff every frame, in an unbounded queue, finishes before
    the (d + 1)-th arrival after it. Hand case at depth 1, period 1: 2.0 alone is kept, 1.6 twice loses a frame."""
    assert not profile.simulate_queue(np.arange(5.0), [2.0, 0.1, 0.1, 0.1, 0.1], 1)[2].any()
    assert profile.simulate_queue(np.arange(5.0), [1.6, 1.6, 0.1, 0.1, 0.1], 1)[2].sum() == 1
    rng, seen = np.random.default_rng(0), set()
    for _ in range(1000):
        a, d = np.cumsum(rng.uniform(0.8, 1.2, 30)), int(rng.integers(1, 4))
        s = rng.gamma(4, rng.uniform(0.1, 0.35), 30)
        fin = profile.simulate_queue(a, s)[1]
        late = bool((fin[:-(d + 1)] > a[d + 1:]).any())
        assert late == profile.simulate_queue(a, s, d)[2].any()
        seen.add(late)
    assert seen == {True, False}
