"""Does a system survive a bad recording? Faults are put into a recording, any system runs on each, and the table says what it
made of them: the error, the losses and what broke.

    r = stress(system, recording, ref, seed=0)      system(recording) -> types.Trajectory, or (Trajectory, lost: one bool per pose)
    print(r); r.json("stress.json")

A recording is {stream: (stamps, data)}: int64 ns, strictly increasing, and as many items. The faults know three streams: "image",
an array or a tuple of arrays per item (left, right); "scan", an (n, 3+) array of points per item; "imu", any sample. The system
is called once per case and has to start afresh each time. ref is the reference as a Trajectory, stamps on the recording's clock.

    black        the images are all zero for `size` seconds
    dropped      every stream but the IMU loses its items for `size` seconds
    blocked      for `size` seconds every point of a scan is 0.5 m from the sensor, as with something over it
    imu_gap      the IMU's samples of `size` seconds are missing
    time_offset  the IMU's stamps are all `size` seconds later, against the other streams

The place of a fault is drawn from the seed, in the middle half of the recording, so the same seed gives the same faults. The time
a fault takes away counts as the system's too: after `dropped` there is no pose for `size` seconds, which longer than `gap` is a
loss. An offset between the clocks of one sensor and the reference is another question, answered by score.offsets.

A system whose map breaks into pieces, each in a world of its own, gives the poses of every piece and leaves out the lost
frames: ate_m then carries the breaks, pieces_ate_m scores each stretch between losses on its own. A KeyframeSLAM s whose
s.trajectory() gives one piece and NaN for the rest would show the others as lost.

For another system, give a function of the recording: kiss_icp here runs KISS-ICP [@vizzo2023kiss] on the scans. Stored runs
of a system, such as ORB-SLAM3's trajectory files, need no adapter: score and compare read them.

From the command line: python -m slamfoundry stress module:function, the function giving (system, recording, ref)."""
from dataclasses import dataclass

import numpy as np

from . import score
from ..core.types import Trajectory

SIZES = {"black": 2.0, "dropped": 1.0, "blocked": 2.0, "imu_gap": 0.5, "time_offset": 0.02}     # s
NEEDS = {"black": "image", "blocked": "scan", "imu_gap": "imu", "time_offset": "imu"}


def inject(recording, fault, size=None, seed=0):
    """(the recording with one fault, the fault's onset in s after the recording's first stamp or None, the number of items it
    changed or took). size in seconds, default SIZES[fault]. The caller's recording is left as it is."""
    if fault not in SIZES:
        raise ValueError(f"the faults are {', '.join(SIZES)}, not {fault!r}")
    size = SIZES[fault] if size is None else float(size)
    if not np.isfinite(size) or size <= 0 and fault != "time_offset":
        raise ValueError(f"{fault}: a time in seconds, got {size}")
    if fault in NEEDS and NEEDS[fault] not in recording:
        raise ValueError(f"{fault} needs a stream {NEEDS[fault]!r}, the recording has {', '.join(recording)}")
    out, rng, ns = dict(recording), np.random.default_rng(seed), int(round(size * 1e9))
    if fault == "time_offset":
        t, data = recording["imu"]
        out["imu"] = np.asarray(t) + ns, data
        return out, None, len(data)
    first, last = min(int(t[0]) for t, _ in recording.values()), max(int(t[-1]) for t, _ in recording.values())
    if ns >= last - first:
        raise ValueError(f"{fault}: {size:g} s do not fit in a recording of {(last - first) / 1e9:g} s")
    on = first + int(rng.uniform(0.25, 0.75) * (last - first - ns))
    hit = 0
    for name in [NEEDS[fault]] if fault in NEEDS else [k for k in recording if k != "imu"]:
        t, data = recording[name]
        t = np.asarray(t)
        inside = (t >= on) & (t < on + ns)
        hit += int(inside.sum())
        if fault in ("dropped", "imu_gap"):
            keep = np.flatnonzero(~inside)
            out[name] = t[keep], data[keep] if isinstance(data, np.ndarray) else [data[k] for k in keep]
            continue
        data = list(data)
        for k in np.flatnonzero(inside):
            if fault == "black":
                data[k] = tuple(map(np.zeros_like, data[k])) if isinstance(data[k], tuple) else np.zeros_like(data[k])
            else:
                P = np.array(data[k])
                v = rng.normal(size=(len(P), 3))
                P[:, :3] = 0.5 * v / np.linalg.norm(v, axis=1, keepdims=True)
                data[k] = P
        out[name] = t, data
    return out, (on - first) / 1e9, hit


@dataclass
class Stress:
    """rows: one dict per case, the clean recording first. fault, size (s), onset_s, frames_hit; poses given; ate_m, cover_percent
    (score.score, lost poses left out); losses, lost_share, longest_gap_s, pieces_ate_m (score.losses); error: what the system raised or why
    there is no score, else "". A value that could not be had is None."""
    rows: list
    seed: int
    gap: float
    align: str

    def __str__(self):
        cell = lambda v, width, kind: f"{'-' if v is None else format(v, kind):>{width}s}"
        out = [f"{len(self.rows) - 1} faults, seed {self.seed}, align {self.align}, a loss is {self.gap:g} s without a pose",
               f"  {'fault':12s}{'size s':>8s}{'onset s':>9s}{'hit':>6s}{'poses':>7s}{'ATE m':>10s}{'pieces m':>10s}{'cover %':>9s}{'losses':>8s}{'lost %':>8s}{'gap s':>8s}"]
        for r in self.rows:
            share = None if r["lost_share"] is None else 100 * r["lost_share"]
            out.append(f"  {r['fault']:12s}{cell(r['size'], 8, '.3g')}{cell(r['onset_s'], 9, '.2f')}{r['frames_hit']:6d}{cell(r['poses'], 7, 'd')}"
                       f"{cell(r['ate_m'], 10, '.4g')}{cell(r['pieces_ate_m'], 10, '.4g')}{cell(r['cover_percent'], 9, '.1f')}{cell(r['losses'], 8, 'd')}{cell(share, 8, '.1f')}"
                       f"{cell(r['longest_gap_s'], 8, '.2f')}" + (f"  {r['error']}" if r["error"] else ""))
        return "\n".join(out)

    def json(self, path=None):
        return score.to_json({"seed": self.seed, "gap_s": self.gap, "align": self.align, "rows": self.rows}, path)


def stress(system, recording, ref, faults=None, seed=0, align="se3", gap=1.0):
    """The Stress of system on the clean recording and with each fault in turn. faults: names, or (name, size in s), default all
    that the recording's streams allow. gap as in score.losses."""
    if not gap > 0:
        raise ValueError(f"gap is a time above 0 s, got {gap}")
    if faults is None:
        faults = [f for f in SIZES if f not in NEEDS or NEEDS[f] in recording]
    cases = [("clean", None, recording, None, 0)]
    for f in faults:                                                    # all made first: a mistake here is the caller's
        name, size = (f, SIZES.get(f)) if isinstance(f, str) else f
        cases.append((name, size, *inject(recording, name, size, seed)))
    rows = []
    for name, size, rec, onset, hit in cases:
        row = dict(fault=name, size=size, onset_s=onset, frames_hit=hit, poses=None, ate_m=None, cover_percent=None,
                   losses=None, lost_share=None, longest_gap_s=None, pieces_ate_m=None, error="")
        rows.append(row)
        try:                                                            # that a system breaks is a result
            out = system(rec)
            traj, lost = out if isinstance(out, tuple) else (out, None)
            lost = np.zeros(len(traj), bool) if lost is None else np.asarray(lost)
            r = score.losses(ref, traj, lost, gap, align)
            row.update(poses=len(traj), losses=r["count"], lost_share=r["lost_share"], longest_gap_s=r["longest_gap_s"], pieces_ate_m=r["pieces_ate_m"])
            if lost.all():
                raise ValueError("0 poses are trusted: every one is flagged lost")
            r = score.score(ref, traj[np.flatnonzero(~lost)], align)
            row.update(ate_m=r.errors["ate_m"]["rmse"], cover_percent=r.cover)
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
    return Stress(rows, seed, gap, align)


def kiss_icp(recording, max_range=100.0, voxel=None):
    """KISS-ICP (its own package, pip install kiss-icp) on the recording's scans: the Trajectory of the sensor, one pose per scan,
    the first the identity. The scans carry no time per point, so none is de-skewed. One thread, so that the same scans give the
    same poses. voxel: m, default max_range / 100 as KISS-ICP chooses it."""
    from kiss_icp.config import load_config
    from kiss_icp.kiss_icp import KissICP
    cfg = load_config(None)
    cfg.data.max_range, cfg.data.deskew, cfg.registration.max_num_threads = max_range, False, 1
    cfg.mapping.voxel_size = voxel or max_range / 100
    od, poses = KissICP(cfg), []
    t, scans = recording["scan"]
    for P in scans:
        od.register_frame(np.asarray(P, float)[:, :3], np.zeros(0))
        poses.append(od.last_pose.copy())
    return Trajectory(t, np.array(poses), child="lidar")
