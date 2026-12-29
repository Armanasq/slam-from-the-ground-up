"""How good is one estimate: ATE, RPE and the KITTI score, how much of the reference it covers, and whether the reference holds.

    r = score(ref, est)          ref, est: types.Trajectory, or two arrays (n, 4, 4) of equal length, paired one to one
    print(r)

or from files: python -m slamfoundry score ref.csv est.txt. `table` writes one row per estimate, `plot` the path and the error
over time. A comparison of two systems over repeated runs is slamfoundry.compare.

Two more questions, asked on their own: `losses(ref, est)`, how often the estimate was lost and how long it took to come back,
and `offsets(ref, est)`, how the error depends on a time offset between the two (--losses and --offset of the command).

The alignment fits positions, and ATE translation, the KITTI translation error aside, says nothing of attitudes: a median attitude error
above 30 deg is warned of, as of a wrong body frame.

The errors are those of the matched poses, and an estimate with fewer poses is judged at fewer moments. So the report says how many of the
reference's poses in the covered seconds have one, and warns when the estimate's poses lie far apart, or are missing here and there at its own
step: taking the bad poses out of a file lowers its errors and must not pass unseen.

The numbers are those of eval.py. Errors are in metres and degrees, std is that of the population. The relative error over d
frames is taken from every pose i to pose i + d of the matched ones. Over L metres, the partner of i is the pose whose distance
along the reference's path is nearest to L further, and pairs more than a tenth of L off are left out. Both are what evo does
with --all_pairs --pairs_from_reference [@grupp2017evo], so the two can be checked against each other. On KITTI's files the
two differ by up to 5e-6 m in the relative error: the rotations there have 7 digits, evo uses them as they are and the nearest
rotation is used here. With the same rotations they agree to 1e-12.
"""
import csv
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import eval as ev, reference
from ..core.pose import inv_T, project_to_SO3, rigid_fault, rotation_angle

STATS = "rmse", "mean", "median", "std", "min", "max"
ERRORS = {"ate_m": "ATE translation m", "ate_deg": "ATE rotation deg", "rpe_m": "RPE translation m", "rpe_deg": "RPE rotation deg"}
FULL = 90                          # per cent of the reference below which the errors are said to be of a part only, as compare's --cover
SPARSE, APART = 5, 0.25            # an estimate is sparse when its step is above this many of the reference's and above this many seconds
HOLES = 0.05                       # share of the poses that its own step calls for, missing between its first and last, that is said
TURNED = 30                        # deg: a median attitude error above this is said, for the position errors do not show it


def turned_text(median_deg):
    """What to say of a median attitude error, or "" when there is nothing to say."""
    if not median_deg > TURNED:
        return ""
    return (f"the attitudes are {median_deg:.0f} deg from the reference's in the median, which the position errors do not show: are both of "
            "the same body frame, and of the body in the world rather than the reverse? (On a straight path an alignment leaves the roll "
            "about it free.)")


def _thin(t, s):
    """What to say of the density of an estimate with stamps s against a reference with stamps t, both sorted, in s: a list of sentences, empty
    for most. The estimate's own step is the lower quartile of its steps, which holes do not move until most poses are gone."""
    s = s[(s >= t[0]) & (s <= t[-1])]
    if len(s) < 3 or len(t) < 2:
        return []
    d = np.diff(s)
    own, ref = float(np.percentile(d, 25)), float(np.median(np.diff(t)))
    out = []
    if own > max(SPARSE * ref, APART):
        out.append(f"the estimate has a pose every {own:.3g} s and the reference one every {ref:.3g} s: the errors are those of these moments only")
    missing = int(np.maximum(np.rint(d / own) - 1, 0).sum())
    if missing > HOLES * (len(s) + missing):
        out.append(f"{100 * missing / (len(s) + missing):.0f} % of the poses that the estimate's own step of {own:.3g} s calls for are not there: "
                   "the errors say nothing of those moments")
    return out


def kitti_file(path):
    """The poses (n, 4, 4) of a KITTI pose file, 12 numbers on a line, or None for a file of another kind. Such a file has no
    stamps. Its few digits are made up for by taking the nearest rotation."""
    rows = [l.split() for l in Path(path).read_text().splitlines() if l.strip() and l[0] != "#"]
    if not rows or len(rows[0]) != 12:
        return None
    if any(len(r) != 12 for r in rows):
        raise ValueError(f"{path}: a KITTI pose line has 12 numbers")
    T = np.tile(np.eye(4), (len(rows), 1, 1))
    T[:, :3] = np.array(rows, float).reshape(-1, 3, 4)
    fault = rigid_fault(T) if np.isfinite(T).all() else "a value is not finite"
    if fault:
        raise ValueError(f"{path}: {fault}")
    T[:, :3, :3] = [project_to_SO3(R) for R in T[:, :3, :3]]
    return T


def pairs(T_ref, delta, metres):
    """The index pairs (i, j) of the relative error: delta frames apart, or delta metres of the reference's path apart."""
    n = len(T_ref)
    if not metres:
        i = np.arange(max(n - int(delta), 0))
        return i, i + int(delta)
    dist = ev.path_length(T_ref)
    goal = dist + delta
    k = np.searchsorted(dist, goal)                                          # the first pose at or past the goal
    short = np.searchsorted(dist, dist[np.maximum(k - 1, 0)])                # the first pose at the last distance short of it
    past = np.minimum(k, n - 1)
    j = np.where((k >= n) | (goal - dist[short] <= dist[past] - goal), short, past)
    i = np.flatnonzero((j > np.arange(n)) & (np.abs(dist[j] - goal) <= 0.1 * delta))
    return i, j[i]


def _stats(e):
    return dict(zip(STATS, map(float, (np.sqrt((e ** 2).mean()), e.mean(), np.median(e), e.std(), e.min(), e.max()))))


@dataclass
class Score:
    """errors: {"ate_m": {"rmse": .., ...}, "ate_deg", "rpe_m", "rpe_deg"}, the last two missing if no pair is delta apart.
    cover: per cent of the reference's seconds that hold a matched pose, as compare counts them. gap: (length, from, to) of the
    longest stretch without one, s after the reference's first pose. kitti: (per cent, deg per 100 m), None where the path is
    not long enough. in_cover: the reference's poses in the seconds that hold a matched one, of which `matched` have an estimate. warnings: what
    to say of the estimate's density (with stamps) and of attitudes that are far off (turned_text). x, T_ref, T_est, e: time (or frame),
    matched poses, the estimate aligned, position errors, for a figure."""
    matched: int
    of: tuple                       # poses of the estimate, of the reference
    cover: float
    gap: tuple
    scale: float
    length: float
    errors: dict
    rpe_pairs: int
    delta: str
    align: str
    kitti: tuple = None
    segments: int = 0
    reference: str = ""
    timed: bool = True
    name: str = "estimate"
    x: np.ndarray = field(default=None, repr=False)
    ref: np.ndarray = field(default=None, repr=False)
    ref_x: np.ndarray = field(default=None, repr=False)
    T_ref: np.ndarray = field(default=None, repr=False)
    T_est: np.ndarray = field(default=None, repr=False)
    e: np.ndarray = field(default=None, repr=False)
    in_cover: int = 0
    warnings: list = field(default_factory=list)

    def __str__(self):
        head = f"{self.name}: {self.matched} of {self.of[0]} poses matched with {self.of[1]} of the reference, align {self.align}" + \
               (f", scale {self.scale:.6g}" if self.align == "sim3" else "")
        if self.timed:
            covers = f"covers {self.cover:.1f} % of the reference; longest stretch without a pose {self.gap[0]:.2f} s, from {self.gap[1]:.2f} to {self.gap[2]:.2f} s"
        else:
            covers = "no stamps: paired line by line, so time covered, gaps and the reference's clock cannot be told"
        out = [head, "  " + covers]
        if self.timed:
            out.append(f"  {self.matched} of the reference's {self.in_cover} poses in the covered seconds have an estimate")
        if self.timed and self.cover < FULL:
            out.append(f"  WARNING the errors below are of {self.cover:.0f} % of the reference, not of the whole run")
        out += [f"  WARNING {w}" for w in self.warnings]
        out.append(f"  {'':19s}" + "".join(f"{s:>11s}" for s in STATS))
        for key, label in ERRORS.items():
            if key in self.errors:
                out.append(f"  {label:19s}" + "".join(f"{self.errors[key][s]:11.4g}" for s in STATS))
        out.append(f"  RPE over {self.delta}, {self.rpe_pairs} pairs" if self.rpe_pairs else f"  RPE     too short: no two matched poses are {self.delta} apart")
        out.append(f"  KITTI   {self.kitti[0]:.4g} % translation, {self.kitti[1]:.4g} deg per 100 m, {self.segments} segments of 100 to 800 m" if self.kitti else
                   f"  KITTI   too short: the matched path is {self.length:.1f} m, the shortest segment is longer than 100 m")
        if self.reference:
            out.append("  reference  " + self.reference)
        return "\n".join(out)


def score(ref, est, align="se3", delta=1, metres=False, max_diff=0.01):
    """The Score of est against ref. Trajectories are paired by their stamps, within max_diff seconds; arrays of poses are
    paired one to one and must be equally long. align as in eval.align. delta: frames, or metres of path if metres."""
    if not delta > 0 or not metres and delta != int(delta):
        raise ValueError(f"delta is a positive whole number of frames or a positive length in metres, not {delta}")
    timed = hasattr(ref, "stamps")
    if timed != hasattr(est, "stamps"):
        raise ValueError("one of the two has stamps and the other has none (KITTI), so they cannot be paired; give both with stamps or both without")
    if timed:
        t, s = ref.seconds(), est.seconds(ref.stamps[0])
        T, P = ref.T, est.T
        i, j = ev.associate(t, s, max_diff) if len(t) > 1 else (np.zeros(0, int),) * 2
    else:
        T, P = np.asarray(ref, float), np.asarray(est, float)
        if len(T) != len(P):
            raise ValueError(f"without stamps the poses are paired line by line, and there are {len(T)} of the reference and {len(P)} of the estimate")
        t = s = np.arange(len(T))
        i = j = t
    if len(i) < 3:
        apart = f"; the reference's stamps begin {s[0]:.3f} s before the estimate's" if timed and len(s) else ""
        raise ValueError(f"{len(i)} poses within {1e3 * max_diff:g} ms of the reference, 3 are needed{apart}")
    Q, (c, _, _) = ev.align(T[i], P[j], align)
    Tm = T[i]
    e = ev.ate(Tm, Q)[0]
    if not (c > 0 and np.isfinite(e).all()):                    # a scale of 0 would shrink the estimate to a point with no error
        raise ValueError(f"the {align} alignment has no answer: does the estimate move, and the reference?")
    errors = {"ate_m": _stats(e), "ate_deg": _stats(np.degrees([rotation_angle(R) for R in (inv_T(Tm) @ Q)[:, :3, :3]]))}
    a, b = pairs(Tm, delta, metres)
    if len(a):
        k = np.stack([a, b], 1).ravel()                                      # eval.rpe over neighbours: every other one is a pair
        move, turn = ev.rpe(Tm[k], Q[k])
        errors.update(rpe_m=_stats(move[::2]), rpe_deg=_stats(np.degrees(turn[::2])))
    held = np.concatenate([t[:1], t[i], t[-1:]])
    g = int(np.argmax(np.diff(held)))
    r = Score(len(i), (len(P), len(T)), 100 * len(np.unique(t[i] // 1)) / len(np.unique(t // 1)) if timed else 100 * len(i) / len(T),
              (held[g + 1] - held[g], held[g], held[g + 1]), c, float(ev.path_length(Tm)[-1]), errors, len(a),
              f"{delta:g} {'m' if metres else 'frame' + 's' * (delta != 1)}", align, timed=timed, x=t[i], ref=T, ref_x=t, T_ref=Tm, T_est=Q, e=e)
    if r.length > 100:
        rows = ev.kitti_segment_errors(Tm, Q)
        if len(rows):
            r.kitti, r.segments = (100 * rows[:, 2].mean(), 100 * np.degrees(rows[:, 3].mean())), len(rows)
    if timed:
        r.reference = _judged(t, T, s, P)
        r.in_cover = int(np.isin(t // 1, t[i] // 1).sum())
        r.warnings = _thin(t, s)
    if turned_text(r.errors["ate_deg"]["median"]):
        r.warnings.append(turned_text(r.errors["ate_deg"]["median"]))
    return r


def losses(ref, est, lost=None, gap=1.0, align="se3", max_diff=0.01):
    """How often the estimate was lost, both arguments types.Trajectory. A loss is a stretch of the reference longer than `gap`
    seconds without a trusted pose of the estimate, from the last pose before it to the first after it. A pose is not trusted
    where `lost`, one bool per pose of the estimate, is True (lio.Odometry.lost, KeyframeSLAM.pieces() < 0). Give a `gap` above
    the step of a sparse trajectory, such as keyframes.

    count, losses [{from_s, to_s, length_s, recovered}]: times in s after the reference's first pose; the last one is not
    recovered if the reference ends before a pose comes. recover_median_s and recover_max_s are over those that were.
    start_s: time before the first pose, if longer than gap; it is no loss. lost_share: the share of the reference's time in
    losses and in that start. longest_gap_s: the longest stretch without a pose, however short gap is. pieces: the runs of poses
    between the losses, each aligned to the reference on its own, because a system that started again may have started a world of
    its own: {from_s, to_s, poses, matched, length_m, ate_m}, ate_m None with fewer than three matched poses. pieces_ate_m is
    their RMSE over all matched poses. An alignment per piece hides the drift between pieces, and a short piece has a small
    error by construction."""
    t, s = ref.seconds(), est.seconds(ref.stamps[0])
    bad = np.zeros(len(s), bool) if lost is None else np.asarray(lost)
    if bad.shape != s.shape or lost is not None and bad.dtype != bool:
        raise ValueError(f"lost is one bool for each of the {len(s)} poses of the estimate")
    if not gap > 0 or len(t) < 2:
        raise ValueError(f"gap is a time above 0 s and the reference needs two poses, got {gap} and {len(t)}")
    k = np.flatnonzero(~bad & (s >= t[0] - max_diff) & (s <= t[-1] + max_diff))
    edges = np.r_[t[0], s[k].clip(t[0], t[-1]), t[-1]]
    d = np.diff(edges)
    last = len(d) - 1
    out = [{"from_s": float(edges[n]), "to_s": float(edges[n + 1]), "length_s": float(d[n]), "recovered": bool(n < last)}
           for n in np.flatnonzero(d > gap) if n > 0]
    back = [x["length_s"] for x in out if x["recovered"]]
    start = float(d[0] if len(k) else t[-1] - t[0])
    pieces, squares, matched = [], 0.0, 0
    for piece in np.split(k, np.flatnonzero(np.diff(s[k]) > gap) + 1) if len(k) else []:
        i, j = ev.associate(t, s[piece], max_diff)
        P = est.T[piece]
        e = None
        if len(i) >= 3:
            e = ev.ate(ref.T[i], ev.align(ref.T[i], P[j], align)[0])[1]
            squares, matched = squares + e * e * len(i), matched + len(i)
        pieces.append({"from_s": float(s[piece[0]]), "to_s": float(s[piece[-1]]), "poses": len(piece), "matched": len(i),
                       "length_m": float(ev.path_length(P)[-1]), "ate_m": e})
    return {"gap_s": gap, "align": align, "count": len(out), "losses": out,
            "recover_median_s": float(np.median(back)) if back else None, "recover_max_s": max(back, default=None),
            "start_s": start if start > gap else 0.0, "lost_share": float(d[d > gap].sum() / (t[-1] - t[0])),
            "longest_gap_s": float(d.max()), "pieces": pieces, "pieces_ate_m": float(np.sqrt(squares / matched)) if matched else None}


def losses_text(r):
    n = r["count"]
    out = [f"  {n} loss{'es' * (n != 1)} of more than {r['gap_s']:g} s; {100 * r['lost_share']:.1f} % of the reference's time without a pose; "
           f"longest stretch without one {r['longest_gap_s']:.2f} s" + (f"; first pose after {r['start_s']:.2f} s" if r["start_s"] else "")]
    out += [f"    lost at {x['from_s']:.2f} s for {x['length_s']:.2f} s" + ("" if x["recovered"] else ", not found again") for x in r["losses"]]
    if r["recover_median_s"] is not None:
        out.append(f"  time to recover: median {r['recover_median_s']:.2f} s, worst {r['recover_max_s']:.2f} s")
    if len(r["pieces"]) > 1:
        out += [f"    piece {x['from_s']:.2f} to {x['to_s']:.2f} s: {x['matched']} matched poses, {x['length_m']:.1f} m, " +
                ("too few to score" if x["ate_m"] is None else f"ATE rmse {x['ate_m']:.4g} m, aligned on its own") for x in r["pieces"]]
        if r["pieces_ate_m"] is not None:
            out.append(f"  ATE rmse of the pieces together, each aligned on its own: {r['pieces_ate_m']:.4g} m")
    return "\n".join(out)


def offsets(ref, est, align="se3", span=0.05, step=0.001):
    """The ATE of est against ref, both types.Trajectory, with from -span to +span seconds added to the estimate's stamps, in
    steps of `step`. The reference's position is read off at the shifted time, linearly between its two poses, so offsets far
    below its own step can be told: with every other pose of KITTI 00 as the reference (5 Hz) and the rest as the estimate, 0
    and 20 ms put in are found to 1 ms, and the straight line itself costs 1.2 cm of ATE. Poses whose span reaches past the
    reference's ends or into a hole of it (a step above 5 of its usual ones and above 0.1 s) are left out,
    so that every offset is scored on the same poses.

    offset_s: the seconds to add to the estimate's stamps that give the least error; positive: they are early. None where the
    error does not change with the offset (standing still, or a straight line at constant speed, where the alignment takes the
    shift up). rmse, rmse_0: the error there and at 0. at_edge: the least is at an end of the range, so it may be further out.
    warning, also given by the warnings module: what to think of an offset that is not 0. A small one with rmse close to
    rmse_0 is within the noise of the estimate; the two numbers are there to tell."""
    if not 0 < step <= span < np.inf:
        raise ValueError(f"0 < step <= span, got step {step} and span {span}")
    t, s = ref.seconds(), est.seconds(ref.stamps[0])
    dt = np.diff(t)
    holes = np.r_[0, np.cumsum(dt > max(5 * np.median(dt), 0.1))] if len(dt) else np.zeros(1)
    keep = np.flatnonzero((s - span >= t[0]) & (s + span <= t[-1]))
    lo, hi = np.searchsorted(t, s[keep] - span, "right") - 1, np.searchsorted(t, s[keep] + span)
    keep = keep[holes[hi] == holes[lo]]
    if len(keep) < 3:
        raise ValueError(f"{len(keep)} poses of the estimate lie {span:g} s inside the reference, 3 are needed: is it one clock?")
    n = int(round(span / step))
    d = step * np.arange(-n, n + 1)
    R, P, at = np.tile(np.eye(4), (len(keep), 1, 1)), est.T[keep], s[keep]
    rmse = np.empty(len(d))
    for k, x in enumerate(d):
        for c in range(3):
            R[:, c, 3] = np.interp(at + x, t, ref.T[:, c, 3])
        rmse[k] = ev.ate(R, ev.align(R, P, align)[0])[1]
    out = {"offset_s": None, "rmse": None, "rmse_0": float(rmse[n]), "at_edge": False, "poses": len(keep), "warning": "",
           "offsets_s": d.tolist(), "rmse_curve": rmse.tolist()}
    if np.ptp(rmse) > 1e-9 + 1e-6 * rmse.min():
        k = int(np.lexsort((np.abs(d), rmse))[0])
        out.update(offset_s=float(d[k]), rmse=float(rmse[k]), at_edge=k in (0, len(d) - 1))
        if k != n:
            out["warning"] = (f"the best time offset is not 0: with {1e3 * d[k]:+.0f} ms on the estimate's stamps the ATE is {rmse[k]:.4g} m, "
                              f"at 0 it is {rmse[n]:.4g} m" + (" (the end of the range: it may be further out)" if out["at_edge"] else ""))
            warnings.warn(out["warning"], UserWarning, stacklevel=2)
    return out


def offsets_text(r):
    span = f"{1e3 * r['offsets_s'][0]:+.0f} to {1e3 * r['offsets_s'][-1]:+.0f} ms"
    if r["offset_s"] is None:
        return f"  time offset: cannot be told, the ATE is {r['rmse_0']:.4g} m at every offset from {span} ({r['poses']} poses)"
    return (f"  time offset: best offset {1e3 * r['offset_s']:+.0f} ms of {span}, ATE rmse {r['rmse']:.4g} m there and {r['rmse_0']:.4g} m at 0 "
            f"({r['poses']} poses, reference interpolated)" + (f"\n  WARNING {r['warning']}" if r["warning"] else ""))


def to_json(data, path=None):
    """data, of dicts, lists, numbers and arrays, as JSON text, also written to path. JSON has no infinity: an infinite number
    is the string "inf" or "-inf", and NaN is null."""
    def plain(x):
        if isinstance(x, dict):
            return {str(k): plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, np.ndarray)):
            return [plain(v) for v in x]
        if isinstance(x, np.generic):
            x = x.item()
        if isinstance(x, float) and not np.isfinite(x):
            return None if x != x else str(x)
        return x
    text = json.dumps(plain(data), indent=1, allow_nan=False)
    if path:
        Path(path).write_text(text + "\n")
    return text


def _judged(t, T_ref, s, T_est):
    """One line from reference.against_poses on the whole of both: what is wrong, what cannot be told, or what would have shown."""
    try:
        q = reference.against_poses(t, T_ref, s, T_est)
    except (ValueError, np.linalg.LinAlgError) as err:
        return f"not checked: {err}"
    said = [f"FAULT {f}" for f in q.faults] + [f"UNKNOWN {u}" for u in q.unknown]
    if not said:
        c, rot, _ = q.shows
        return f"no fault found; clock errors above {1e3 * c:.0f} ms and rotations above {np.degrees(rot):.1f} deg would show"
    if q.faults:
        said.append("this compares two trajectories of what is taken to be one body and cannot say which of them is wrong" +
                    (" (times in s after the reference's first pose)" if q.stretches else ""))
    return "; ".join(said)


def rows(results):
    """[{column: value}] of Scores, or of (name, why it failed) pairs."""
    out = []
    for r in results:
        if isinstance(r, tuple):
            out.append({"estimate": r[0], "failed": r[1]})
            continue
        row = {"estimate": r.name, "matched": r.matched, "poses": r.of[0], "cover_percent": r.cover if r.timed else "",
               "longest_gap_s": r.gap[0] if r.timed else "", "align": r.align, "scale": r.scale, "rpe_delta": r.delta}
        row.update({f"{key}_{s}": r.errors[key][s] if key in r.errors else "" for key in ERRORS for s in STATS})
        row.update(kitti_percent=r.kitti[0] if r.kitti else "too short", kitti_deg_per_100m=r.kitti[1] if r.kitti else "too short", reference=r.reference, failed="")
        row.update(reference_poses_in_cover=r.in_cover if r.timed else "", warnings="; ".join(r.warnings))
        out.append(row)
    return out


def table(results, path):
    """One row per estimate: every column of rows() to .csv with all digits; to .md and .tex the rmse of each error, the
    cover, the KITTI score and why one failed, which fits a page."""
    path = Path(path)
    data = rows(results)
    names = list(dict.fromkeys(k for r in data for k in r))
    if path.suffix == ".csv":
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, names, restval="")
            w.writeheader()
            w.writerows(data)
        return
    if path.suffix not in (".md", ".tex"):
        raise ValueError(f"{path}: a table is .csv, .md or .tex")
    tex = path.suffix == ".tex"
    names = [n for n in names if n in ("estimate", "matched", "cover_percent", "warnings", "failed") or n.endswith("_rmse") or n.startswith("kitti")]

    def cell(v):
        v = f"{v:.6g}" if isinstance(v, float) else str(v)
        for c in "&%#_" if tex else "|":
            v = v.replace(c, "\\" + c)
        return v
    body = [[cell(n) for n in names]] + [[cell(r.get(n, "")) for n in names] for r in data]
    if tex:
        lines = [r"\begin{tabular}{" + "l" * len(names) + "}", r"\hline", " & ".join(body[0]) + r" \\", r"\hline",
                 *(" & ".join(r) + r" \\" for r in body[1:]), r"\hline", r"\end{tabular}"]
    else:
        lines = ["| " + " | ".join(r) + " |" for r in (body[0], ["---"] * len(names), *body[1:])]
    path.write_text("\n".join(lines) + "\n")


def plot(results, path):
    """A row per estimate: the path seen from above, coloured by the position error, and that error over time, grey where
    there is no pose. Needs Matplotlib (the extra `labs`). The file's kind follows its ending: .pdf, .png, .svg."""
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    blue = ListedColormap(colormaps["Blues"](np.linspace(0.35, 1, 256)))
    fig = Figure(figsize=(11, 3.8 * len(results)), layout="constrained")
    for r, (a, b) in zip(results, fig.subplots(len(results), 2, squeeze=False, width_ratios=(1, 1.5))):
        p, q = r.ref[:, :3, 3], r.T_est[:, :3, 3]
        u, v = sorted(np.argsort(np.ptp(p, axis=0))[1:])                     # "above": the two axes the reference spreads most along
        a.plot(p[:, u], p[:, v], "--", color="0.3", lw=0.7, label="reference", zorder=3)            # over the dots, to be seen
        dots = a.scatter(q[:, u], q[:, v], c=r.e, cmap=blue, s=5, vmin=0, label="estimate")
        fig.colorbar(dots, ax=a, label="error (m)", shrink=0.8)
        a.set(xlabel=f"{'xyz'[u]} (m)", ylabel=f"{'xyz'[v]} (m)", title="/".join(Path(r.name).parts[-2:]), aspect="equal", adjustable="datalim")
        a.legend(frameon=False, fontsize=8)
        x, e = r.x, r.e
        step = np.diff(r.ref_x)
        limit = max(5 * np.median(step), 1.0) if r.timed else 1
        holes = np.flatnonzero(np.diff(x) > limit) + 1                       # no line across a hole
        b.plot(np.insert(x.astype(float), holes, np.nan), np.insert(e, holes, np.nan), color="#1f5fa8", lw=1)
        edges = np.concatenate([r.ref_x[:1], x, r.ref_x[-1:]])
        for k in np.flatnonzero(np.diff(edges) > limit):
            b.axvspan(edges[k], edges[k + 1], color="0.88", lw=0)
        b.set(xlim=(r.ref_x[0], r.ref_x[-1]), ylim=(0, None), xlabel="s after the reference's first pose" if r.timed else "frame", ylabel="position error (m)")
        b.set_title(f"ATE rmse {r.errors['ate_m']['rmse']:.4g} m" + (f", covers {r.cover:.0f} % (grey: no pose)" if r.timed else ""), fontsize=10)
        b.grid(color="0.9", lw=0.5)
        b.set_axisbelow(True)
    fig.savefig(path, dpi=150)
