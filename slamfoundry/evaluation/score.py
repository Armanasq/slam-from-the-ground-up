"""How good is one estimate: ATE, RPE and the KITTI score, how much of the reference it covers, and whether the reference holds.

    r = score(ref, est)          ref, est: types.Trajectory, or two arrays (n, 4, 4) of equal length, paired one to one
    print(r)

or from files: python -m slamfoundry score ref.csv est.txt. `table` writes one row per estimate, `plot` the path and the error
over time. A comparison of two systems over repeated runs is slamfoundry.compare.

The numbers are those of eval.py. Errors are in metres and degrees, std is that of the population. The relative error over d
frames is taken from every pose i to pose i + d of the matched ones. Over L metres, the partner of i is the pose whose distance
along the reference's path is nearest to L further, and pairs more than a tenth of L off are left out. Both are what evo does
with --all_pairs --pairs_from_reference [@grupp2017evo], so the two can be checked against each other. On KITTI's files the
two differ by up to 5e-6 m in the relative error: the rotations there have 7 digits, evo uses them as they are and the nearest
rotation is used here. With the same rotations they agree to 1e-12.
"""
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import eval as ev, reference
from ..core.pose import inv_T, project_to_SO3, rigid_fault, rotation_angle

STATS = "rmse", "mean", "median", "std", "min", "max"
ERRORS = {"ate_m": "ATE translation m", "ate_deg": "ATE rotation deg", "rpe_m": "RPE translation m", "rpe_deg": "RPE rotation deg"}
FULL = 90                          # per cent of the reference below which the errors are said to be of a part only, as compare's --cover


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
    not long enough. x, T_ref, T_est, e: time (or frame), matched poses, the estimate aligned, position errors, for a figure."""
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

    def __str__(self):
        head = f"{self.name}: {self.matched} of {self.of[0]} poses matched with {self.of[1]} of the reference, align {self.align}" + \
               (f", scale {self.scale:.6g}" if self.align == "sim3" else "")
        if self.timed:
            covers = f"covers {self.cover:.1f} % of the reference; longest stretch without a pose {self.gap[0]:.2f} s, from {self.gap[1]:.2f} to {self.gap[2]:.2f} s"
        else:
            covers = "no stamps: paired line by line, so time covered, gaps and the reference's clock cannot be told"
        out = [head, "  " + covers]
        if self.timed and self.cover < FULL:
            out.append(f"  WARNING the errors below are of {self.cover:.0f} % of the reference, not of the whole run")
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
    return r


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
    names = [n for n in names if n in ("estimate", "matched", "cover_percent", "failed") or n.endswith("_rmse") or n.startswith("kitti")]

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
