"""Where the time of the two SLAM systems goes as the map grows: the share of the back end (loop search, pose graph, bundle adjustment).
A faster back end, such as an incremental solver or a sparse factorisation on a graphics card, can speed a run up by at most
1 / (1 - share) of what it replaces.

usage: python tools/where_time_goes.py [--smoke | --frames N] [--no-record]      one core, nothing else running

LidarSLAM on KITTI 00, KeyframeSLAM on EuRoC MH_01, each in one process and one thread. LidarSLAM solves its graph only when poses are
asked for, so the run asks after every new loop, as a user who wants corrected poses on the way would; the searches that asking makes
early are not counted. Times count only at a load of at most 4: above it the script refuses to start, unless --smoke, and records nothing.

The smoke test, --smoke (600 frames), fixed before the first run: the times of KeyframeSLAM's mapping and loop closing equal those that
the library measures itself (KeyframeSLAM.timing) within 5 %; bundle adjustment is called as often as ba_stats has rows; the parts sum
to the time of all steps within 2 %."""
import argparse
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "SLAMFOUNDRY_THREADS")})
os.environ["SLAMFOUNDRY_CUDA"] = "0"

import numpy as np                                                       # noqa: E402

import benchmark as b                                                    # noqa: E402
import compare_others as others                                          # noqa: E402

BINS = 5


class Clock:
    """Time of each named part without the named parts it calls."""

    def __init__(self):
        self.part, self.calls, self.stack, self.asking = defaultdict(float), Counter(), [], False

    def wrap(self, owner, name, part):
        f = getattr(owner, name)

        def timed(*args, **kw):
            self.stack.append(0.0)
            t = time.perf_counter()
            try:
                return f(*args, **kw)
            finally:
                took, below = time.perf_counter() - t, self.stack.pop()
                label = "asked early" if self.asking and part == "loop search" else part
                self.part[label] += took - below
                self.calls[label] += 1
                if self.stack:
                    self.stack[-1] += took
        setattr(owner, name, timed)


def system_of(s):
    """The system inside benchmark.build's step: the one name its lambda closes over."""
    return dict(zip(s["step"].__code__.co_freevars, (c.cell_contents for c in s["step"].__closure__)))["slam"]


def lidar(n):
    from slamfoundry import lidar_slam
    clock, s = Clock(), b.build("lidar_slam", "kitti_00", n)
    slam = system_of(s)
    clock.wrap(slam.odometry, "step", "odometry")
    clock.wrap(slam, "_search", "loop search")
    clock.wrap(slam, "step", "keyframes")
    clock.wrap(slam, "solve", "pose graph")
    after, total, loops = [], 0.0, 0
    for k in range(len(s["stamps"])):
        P = s["load"](k)
        t = time.perf_counter()
        slam.step(P)
        total += time.perf_counter() - t
        found = slam._ahead[2] if slam._ahead else len(slam.loops)      # without the loops of an early search
        if found > loops:
            clock.asking, before = True, clock.part["pose graph"]
            slam.solve()
            clock.asking = False
            total += clock.part["pose graph"] - before
            loops = found
        after.append(dict(clock.part))
    return clock, after, total, ["odometry", "keyframes", "loop search", "pose graph"], f"{loops} loops, {len(slam.key)} keyframes"


def stereo(n):
    from slamfoundry import ba, system
    clock, s = Clock(), b.build("keyframe_slam", "MH_01_easy", n)
    slam = system_of(s)
    clock.wrap(slam, "step", "tracking")
    clock.wrap(slam, "_new_keyframe", "rest of mapping")
    clock.wrap(slam, "_loop", "loop detection")
    clock.wrap(slam, "close", "loop correction")
    clock.wrap(system, "correct_loop", "pose graph")
    clock.wrap(ba, "local_ba", "local bundle adjustment")
    after, total = [], 0.0
    for k in range(len(s["stamps"])):
        images = s["load"](k)
        t = time.perf_counter()
        slam.step(*images)
        total += time.perf_counter() - t
        after.append(dict(clock.part))
    mapping = sum(clock.part[x] for x in ("rest of mapping", "local bundle adjustment"))
    loop = sum(clock.part[x] for x in ("loop detection", "loop correction", "pose graph"))
    clock.against = mapping / slam.timing["mapping"], loop / slam.timing["loop"], clock.calls["local bundle adjustment"], len(slam.ba_stats)
    parts = ["tracking", "rest of mapping", "local bundle adjustment", "loop detection", "loop correction", "pose graph"]
    return clock, after, total, parts, f"{len(slam.loops)} loops, {len(slam.kfT)} keyframes"


def shares(after, parts):
    """One row per fifth of the run and one for all: ms per frame and the share of each part, %."""
    n, rows = len(after), []
    for lo, hi in [(n * k // BINS, n * (k + 1) // BINS) for k in range(BINS)] + [(0, n)]:
        t = np.array([after[hi - 1].get(p, 0.0) - (after[lo - 1].get(p, 0.0) if lo else 0.0) for p in parts])
        rows.append([f"{lo} to {hi - 1}", f"{1e3 * t.sum() / (hi - lo):.1f}", *(f"{100 * x / t.sum():.1f}" for x in t)])
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--frames", type=int)
    p.add_argument("--no-record", action="store_true")
    a = p.parse_args(argv)
    start = os.getloadavg()[0]
    if start > b.BUSY and not a.smoke:
        raise SystemExit(f"load {start:.1f}: above {b.BUSY:g} a time says nothing. Run it on a quiet machine (--smoke checks the script at any load).")
    import cv2
    cv2.setNumThreads(1)
    n = a.frames or (600 if a.smoke else 0)
    loads, tables, text = [start], [], []
    for title, run, core in (("LidarSLAM, KITTI 00", lidar, ("loop search", "pose graph")),
                             ("KeyframeSLAM, MH_01", stereo, ("local bundle adjustment", "loop detection", "loop correction", "pose graph"))):
        clock, after, total, parts, map_ = run(n)
        loads.append(os.getloadavg()[0])
        rows = shares(after, parts)
        summed = sum(after[-1].get(x, 0.0) for x in parts)
        others.check(abs(summed / total - 1) <= 0.02, f"{title}: the parts sum to {100 * summed / total:.1f} % of the time of all steps")
        if run is stereo:
            m, l, calls, rows_ba = clock.against
            others.check(abs(m - 1) <= 0.05 and abs(l - 1) <= 0.05 and calls == rows_ba,
                         f"{title}: mapping {m:.3f} and loop closing {l:.3f} of the library's own times, {calls} calls of bundle adjustment for {rows_ba} rows")
        tables.append({"header": [f"{title}: frames", "ms per frame", *(f"{x}, %" for x in parts)], "rows": rows})
        share = {x: after[-1].get(x, 0.0) / summed for x in parts}
        back = sum(share.get(x, 0.0) for x in core)
        solver = share.get("pose graph", 0.0)
        adjust = solver + share.get("local bundle adjustment", 0.0)
        text.append(f"- {title}, {map_}: the back end takes {100 * back:.1f} %. An incremental solver (the pose graph, {100 * solver:.1f} %) can speed the run "
                    f"up at most {1 / (1 - solver):.3f} times" + (f", a sparse solver on a graphics card (pose graph and bundle adjustment, {100 * adjust:.1f} %) "
                                                                  f"at most {1 / (1 - adjust):.3f} times" if run is stereo else ""))
    usable = max(loads) <= b.BUSY
    for t in tables:
        print(" | ".join(t["header"]))
        for r in t["rows"]:
            print(" | ".join(r))
    print("\n".join(text))
    print(f"load {min(loads):.1f} to {max(loads):.1f}: {'times usable' if usable else 'TIMES NOT USABLE, nothing recorded'}")
    if usable and not (a.smoke or a.no_record or a.frames):
        head = [f"Time of each part without the parts it calls, one thread, load at most {max(loads):.1f}, in fifths of the run as the map grows.",
                "The factorisation is a part of the pose graph and of the bundle adjustment, so these bounds are generous.", ""]
        others.record_section("5_time_goes", {"title": "Where the time goes", "text": head + text + [""], "tables": tables}, True)


if __name__ == "__main__":
    main()
