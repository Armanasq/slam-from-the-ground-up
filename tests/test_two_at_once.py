"""Two estimators in one process, each in a thread of its own, give the bytes they give one after the other: two LiDAR odometries, two
KeyframeSLAM, one of each, two registrations, with the kernels on and 1 and 4 threads inside them, on KITTI 00. The two sides take
different frames, so that anything one of them writes into the other's memory changes bytes. What shares a Vocabulary or a target
Cloud shares it on purpose.

A race shows only now and then. As a script, `python tests/test_two_at_once.py [frames] [repeats]` runs the same pairs longer and prints them."""
import os
import sys
import threading
import time
import warnings

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from slamfoundry import camera, datasets, lio, place, registration, system, vo
from slamfoundry.evaluation import compare as cmp, eval as ev
from slamfoundry.pipeline import odometry as runs

STARTS = 0, 100                                    # the first frame of each side
PAIRS = {"lio and lio": ("lio", "lio"), "slam and slam": ("slam", "slam"), "lio and slam": ("lio", "slam"),
         "two registrations": ("register", "register"), "two registrations to one cloud": ("shared", "shared")}


def there():
    try:
        return all((datasets.kitti_dir("00") / f).exists() for f in ("velodyne/000100.bin", "image_0/000100.png", "image_1/000100.png", "poses.txt"))
    except (KeyError, FileNotFoundError):
        return False


needs_data = pytest.mark.skipif(not there(), reason="KITTI 00 is not here (SLAM_KITTI)")


def load(frames):
    """What the two sides read: scans and stereo pairs of `frames` frames from each start, the camera and one vocabulary."""
    cal = datasets.kitti_calib("00")
    K, b = cal["P0"][:, :3], camera.stereo_from_P(cal["P0"], cal["P1"])[1]
    scans = [[datasets.kitti_velodyne(i)[:, :3].astype(float) for i in range(a, a + frames)] for a in STARTS]
    images = [[[cv2.imread(str(datasets.kitti_dir("00") / f"image_{c}" / f"{i:06d}.png"), 0) for c in (0, 1)] for i in range(a, a + frames)] for a in STARTS]
    D = np.vstack([vo.orb_features(images[0][i][0], 500)[1] for i in range(0, frames, max(1, frames // 5))])
    target = registration.Cloud(registration.voxel_downsample(scans[0][0], 1.0))
    return {"K": K, "b": b, "scans": scans, "images": images, "voc": place.Vocabulary(D, 5, 3), "target": target}


def odometry(data, side):
    o = lio.Odometry()
    for P in data["scans"][side]:
        o.step(P)
    return np.asarray(o.poses), o.lmap.P, np.asarray(o.share)


def keyframe_slam(data, side):
    s = system.KeyframeSLAM(data["K"], data["b"], data["voc"])
    for left, right in data["images"][side]:
        s.step(left, right)
    return np.asarray(s.trajectory()), s.M.X, s.bow


def register(data, side, shared=False):
    """Every second scan onto the one before it, or all onto one cloud, by every method."""
    out, scans = [], [registration.voxel_downsample(P, 1.0) for P in data["scans"][side]]
    for k in range(1, len(scans), 2):
        src = registration.Cloud(scans[k])
        tgt = data["target"] if shared else registration.Cloud(scans[k - 1])
        ndt = registration.NDTMap(tgt.P, 2.0)
        for method in ("point_to_point", "point_to_plane", "gicp", "ndt"):
            T, info = registration.register(src, ndt if method == "ndt" else tgt, method=method, max_iter=20)
            out += [T, np.array([info["iterations"], info["inliers"]])]
    return out


JOBS = {"lio": odometry, "slam": keyframe_slam, "register": register, "shared": lambda data, side: register(data, side, shared=True)}


def said(arrays):
    return b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)


def together(jobs):
    """The jobs started at one moment, one thread each: their results, and the share of the shortest one during which all were running."""
    gate, out, span = threading.Barrier(len(jobs)), [None] * len(jobs), [None] * len(jobs)

    def run(k):
        gate.wait()
        start = time.perf_counter()
        try:
            out[k] = jobs[k]()
        except BaseException as e:
            out[k] = e
        span[k] = start, time.perf_counter()
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)                    # the interpreter goes from thread to thread as often as it can
    try:
        threads = [threading.Thread(target=run, args=(k,)) for k in range(len(jobs))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)
    for x in out:
        if isinstance(x, BaseException):
            raise x
    shared = min(e for _, e in span) - max(s for s, _ in span)
    return out, shared / min(e - s for s, e in span)


def jobs_of(data, pair):
    return [lambda side=side, name=name: JOBS[name](data, side) for side, name in enumerate(PAIRS[pair])]


def compare(data, pair, repeats):
    """(repeats that gave other bytes than one after the other, least overlap)."""
    jobs = jobs_of(data, pair)
    alone = [said(job()) for job in jobs]
    assert alone == [said(job()) for job in jobs], "one after the other does not give the same bytes twice"
    wrong, least = 0, 1.0
    for _ in range(repeats):
        got, overlap = together(jobs)
        wrong += [said(x) for x in got] != alone
        least = min(least, overlap)
    return wrong, least


@pytest.fixture(scope="module")
def data():
    return load(12)


@needs_data
@pytest.mark.parametrize("threads", ["1", "4"])
@pytest.mark.parametrize("pair", PAIRS)
def test_two_at_once_give_the_bytes_of_one_after_the_other(data, pair, threads, monkeypatch):
    monkeypatch.setenv("SLAMFOUNDRY_THREADS", threads)
    wrong, overlap = compare(data, pair, 2)
    assert not wrong and overlap > 0.5


@needs_data
def test_the_results_are_the_drive(data):
    """The known answer, within 1 m. From frame 100: the distance driven by KITTI's ground truth. From frame 0 that reference is too long
    (docs/known-issues.md), and the answer is what stereo cameras give for the first six frames there, 4.28 m."""
    truth = datasets.kitti_poses("00")[[100, 111], :3, 3]
    for side, (frames, metres) in enumerate([(6, 4.28), (11, np.linalg.norm(truth[1] - truth[0]))]):
        for name in ("lio", "slam"):
            T = JOBS[name](data, side)[0]
            assert abs(np.linalg.norm(T[frames][:3, 3] - T[0][:3, 3]) - metres) < 1.0, (name, side)


@needs_data
def test_a_shared_buffer_is_seen(data, monkeypatch):
    """The comparison has to fail on a library that keeps one scratch array for all callers: planted here around the odometry's step."""
    scratch, step = np.empty((200_000, 3)), lio.Odometry.step
    lock, both = threading.Lock(), threading.Barrier(2, timeout=600)

    def shared(self, P, *a, **k):
        with lock:
            scratch[:len(P)] = P
        both.wait()                                # both have written, so one of the two now reads the other's points
        try:
            return step(self, scratch[:len(P)], *a, **k)
        finally:
            both.wait()                            # nobody writes while the other still reads
    alone = [said(odometry(data, side)) for side in (0, 1)]
    monkeypatch.setattr(lio.Odometry, "step", shared)
    got, _ = together(jobs_of(data, "lio and lio"))
    assert [said(x) for x in got] != alone


# ---------- the state of the warnings, which the whole process shares ----------

def overlapping(f):
    """f(wait) in two threads so that the first enters, the second enters, the first leaves and the second leaves; the state of the warnings
    before and after."""
    before = warnings.filters[:], warnings.showwarning

    def run(k):
        time.sleep(0.1 * k)
        f(lambda: time.sleep(0.3))
    threads = [threading.Thread(target=run, args=(k,)) for k in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    after = warnings.filters[:], warnings.showwarning
    warnings.filters[:], warnings.showwarning = before                # for the tests that come after, whatever happened
    return before, after


def test_two_comparisons_leave_the_warnings_as_they_were(monkeypatch):
    local, associate = threading.local(), ev.associate

    def slow(*a):
        local.wait()
        return associate(*a)
    monkeypatch.setattr(ev, "associate", slow)
    T = np.tile(np.eye(4), (5, 1, 1))
    ref, run = (np.arange(5.0) * 1.0, T), (np.arange(5.0) + 100.0, T)           # clocks that do not meet: the warning that is silenced
    monkeypatch.setattr(cmp, "_seconds", lambda a, b: (a[0], b[0]))
    said = []

    def one(wait):
        local.wait = wait
        said.append(cmp._score(ref, run, "se3", 0.01, 0.0, 0.9)[2])
    before, after = overlapping(one)
    assert after == before and len(said) == 2 and all("0 poses within" in x for x in said)


def test_two_recordings_leave_the_warnings_as_they_were():
    kept = []

    def one(wait):
        with runs._said() as said:
            warnings.warn("of this run", RuntimeWarning)
            wait()
        kept.append([str(w.message) for w in said])
    before, after = overlapping(one)
    assert after == before and kept == [["of this run"], ["of this run"]]


if __name__ == "__main__":
    frames, repeats = (int(a) for a in (sys.argv[1:] + ["50", "5"][len(sys.argv) - 1:]))
    data, bad = load(frames), 0
    for threads in ("1", "4"):
        os.environ["SLAMFOUNDRY_THREADS"] = threads
        for pair in PAIRS:
            wrong, overlap = compare(data, pair, repeats)
            bad += wrong + (overlap <= 0.5)
            print(f"threads {threads}  {pair:32s} {repeats - wrong} of {repeats} equal, overlap at least {overlap:.2f}", flush=True)
    for side, start in enumerate(STARTS):
        truth = datasets.kitti_poses("00")[start:start + frames, :3, 3]
        for name in ("lio", "slam"):
            T = JOBS[name](data, side)[0]
            print(f"{name:5s} frames {start} to {start + frames - 1}: {np.linalg.norm(T[-1][:3, 3] - T[0][:3, 3]):.2f} m driven, "
                  f"ground truth {np.linalg.norm(truth[-1] - truth[0]):.2f} m")
    sys.exit(bool(bad))
