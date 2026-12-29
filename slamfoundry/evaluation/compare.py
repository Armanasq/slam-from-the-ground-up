"""Is system A better than system B? A table of medians always names a winner; this module also says when the runs do not.

    r = compare(A, B, refs)               A, B: {sequence: [run, ...]}, a run being types.Trajectory or None; refs: {sequence: Trajectory}
    r = compare(A, B, refs, error="ate_deg")    on another error of score.score, see ERRORS; the default is the ATE of positions
    r = judge(errors_A, errors_B)         the same from numbers you have: {sequence: [error, ...]}, np.inf for a failed run
    print(r)

or from files: python -m slamfoundry compare runs/ --ref ref/. The answer is one of the two systems or CANNOT TELL, with the reason and
what would settle it.

The test. If the systems were alike, each sequence's runs could have come from either, so the labels are shuffled among the runs of each sequence, and
p is the share of all shuffles that separate the two at least as far as the true labels do. "Far" is the difference of the mean ranks,
averaged over the sequences: a failed run needs no number then, it ranks last, and one wild run counts as one. All shuffles are counted, none are drawn.
With one run per system and sequence there is nothing to shuffle within a sequence. The ratios of the errors are ranked across sequences and
their signs flipped (Wilcoxon's signed ranks); the claim is then about sequences like these, no longer about these ones.

With runs of one sequence only, the answer is about that recording: its runs are draws of it, not independent recordings, and the
verdict says "on this recording".

Two consequences are arithmetic: three runs each on one sequence never give p below 0.10, and one run each needs six sequences.

What counts as a run. A run is evidence by being independent of the others, and a system that gives the same output every time has
been run once however often it was started. So compare counts the runs of a system on a sequence as one where they are all one
trajectory to the last bit, and says so; where one system repeats itself and no run of the other gave a trajectory, those count as
one too. What is not recognised as a copy counts as a run of its own: runs that differ in any digit (sums of threads or a graphics
card are enough for that), equal runs among unequal ones, and runs without a trajectory against a system that varies, which carry
nothing to tell a crash that repeats itself from three crashes. judge and p_value see numbers only, and equal numbers are no sign
of one run repeated (errors are rounded, counts are whole): each counts, and judge notes where all of a system's are equal. One run
against ten that vary is a weak test (p is at least 2/11); that the ten all lie above one number is another test, not made here.

A run is scored at the moments it has a pose of, so two runs of unequal density are judged at different moments. compare flags that in the
verdict where the numbers of scored poses of a sequence's runs differ by more than a tenth; it does not interpolate, and it does not see two
runs with as many poses at different moments.

One error at a time. The verdict is on the error asked for and on nothing else: the default, the ATE of positions, is the same for a run with
right positions and every attitude wrong. Where the attitudes of a run are far from the reference's (score.turned_text), the verdict says so.

What it cannot do. It takes the runs it counts as independent and made alike: the same machine, the same load, the same settings. It
does not know which sensor a trajectory is of: a run of the camera scored against a reference of the IMU carries the distance between
the two as error. Files name no frame, so nothing is checked there; names that a caller's Trajectory objects give are compared.
It judges the error it is given. Of the reference it asks one thing: do the runs of both systems say that its clock is off? A run is a
second sensor, and an offset that two systems share is not the fault of one. Its positions are not checked, see slamfoundry.reference.
With a registry, a CSV file of what each sequence was used for (read_registry), it says whether the verdict rests on data used for
development."""
import csv
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata

from . import eval as ev, reference
from .score import turned_text

LEVEL, POWER = 0.05, 0.8              # of a false verdict; of finding a difference of the detectable size
SIMS = 2000                          # simulated comparisons behind each statement about power
SEEN = 0.02                          # s; a run by which only larger errors of the reference's clock would show does not count
AGREE = 0.005                        # s; clocks found from two good systems differ by up to 2.3 ms (EuRoC V2_03), smaller offsets are not reported
MOST = 50                            # runs or sequences beyond this are not recommended, the difference is called too small
UNEVEN = 1.1                         # scored runs of a sequence whose numbers of poses differ by more than this factor are flagged
USES = "development", "held-out"     # of a sequence in a registry
ERRORS = {"ate_m": "ATE translation, m: positions after the alignment, attitudes are not in it",   # the errors compare can be asked for,
          "ate_deg": "ATE rotation, deg: attitudes after the alignment of the positions",            # each as score.score computes it
          "rpe_m": "RPE translation over 1 frame, m", "rpe_deg": "RPE rotation over 1 frame, deg",
          "kitti_percent": "KITTI translation error, %", "kitti_deg": "KITTI rotation error, deg per 100 m"}


@dataclass
class Verdict:
    """answer: 'A', 'B' or 'cannot tell', with names in `names`. ratio: error of A over that of B, medians per sequence, geometric mean over the sequences where
    both are finite. detectable: the ratio (above 1) these runs would have shown four times in five; needed: runs per system and sequence, or
    sequences with one run each, that would show the ratio found, None if more than MOST."""
    answer: str
    p: float
    ratio: float
    detectable: float
    needed: int = None
    why: str = ""
    names: tuple = ("A", "B")
    single: bool = False
    errors: tuple = ()
    notes: list = field(default_factory=list)
    copies: bool = False             # some runs were copies and counted as one
    uneven: bool = False             # the runs of some sequence were not scored at as many moments
    what: str = ""                   # the error compared, a name of ERRORS; "" for numbers given to judge
    turned: tuple = ()               # the systems that have a run with attitudes far from the reference's

    def __str__(self):
        a, b = self.names
        A, B = self.errors
        out = [f"{a} against {b}, {len(A)} sequence{'s' * (len(A) > 1)}"]
        if self.what:
            out.append(f"compared    {ERRORS[self.what]}")
        for s in A:
            row = [f"{np.median(x):.4g} ({np.isfinite(x).sum()} of {len(x)} runs)" for x in (np.asarray(A[s], float), np.asarray(B[s], float))]
            out.append(f"  {s:20s} {a} {row[0]:28s} {b} {row[1]}")
        out += [f"note        {n}" for n in self.notes]
        if np.isfinite(self.ratio):
            low, high = (a, b) if self.ratio < 1 else (b, a)
            out.append(f"difference  {low} has {100 * (1 - min(self.ratio, 1 / self.ratio)):.0f} % less error than {high}, p = {self.p:.2g}" if self.ratio != 1 else f"difference  none, p = {self.p:.2g}")
        else:
            finite = any(np.isfinite(np.median(A[s]) + np.median(B[s])) for s in A)
            out.append(f"difference  {'no ratio to a median error of 0' if finite else 'no sequence has a finite median for both'}, p = {self.p:.2g}")
        here = " on this recording" if len(A) == 1 else ""      # runs of one sequence are draws of it, not new recordings
        said = "CANNOT TELL" + here if self.answer == "cannot tell" else f"{ {'A': a, 'B': b}[self.answer]} is better{here or ' on these data'}"
        out.append(f"verdict     {said}" +
                   (", from runs that are not scored at the same moments (see the notes)" if self.uneven else "") +
                   (f"; attitudes of {' and '.join(self.turned)} are far off (see the notes)" if self.turned else ""))
        if self.why:
            out.append(f"why         {self.why}")
        if self.answer == "cannot tell":
            unit = "sequences with one run each" if self.single else "runs per system and sequence"
            found = f"these runs would show a difference of {100 * (1 - 1 / self.detectable):.0f} % four times in five" if np.isfinite(self.detectable) else "these runs cannot show any difference"
            alone = self.single and np.isfinite(_log_ratio(*(np.concatenate(list(X.values())) for X in self.errors))).sum() < 2
            out.append(f"next        {found}" + (f"; about {self.needed} {unit} would show the one found" if self.needed else
                                                "; how many sequences would show the one found cannot be told, as fewer than two have a ratio and so nothing is known of how ratios spread; "
                                                "one run each needs six sequences at least" if alone else
                                                "; more runs of a system that repeats itself add nothing, other sequences would" if self.copies and not self.single else
                                                f"; the one found would take more than {MOST} {unit}" if np.isfinite(self.ratio) and self.ratio != 1 else ""))
        return "\n".join(out)


# ---------- the test ----------

def _sums(ranks, n):
    """How many ways to pick n of the ranks give each sum: (sums, ways). Ranks are doubled to be whole numbers with ties."""
    r = np.rint(2 * np.asarray(ranks)).astype(int)
    ways = np.zeros((n + 1, r.sum() + 1))
    ways[0, 0] = 1
    for v in r:
        ways[1:, v:] += ways[:-1, :ways.shape[1] - v].copy()
    s = np.flatnonzero(ways[n])
    return s / 2, ways[n, s]


def _null(parts):
    """The distribution of a sum of independent parts [(values, ways), ...]: values, probabilities. Values are kept to 1e-6."""
    v, p = np.zeros(1), np.ones(1)
    for x, w in parts:
        v, i = np.unique(np.round(np.add.outer(v, x).ravel(), 6), return_inverse=True)
        p = np.bincount(i.ravel(), np.outer(p, w / w.sum()).ravel())
    return v, p


def _separation(R, n):
    """Mean rank of the first n columns less that of the others, as a share of the number of runs."""
    return (R[..., :n].mean(-1) - R[..., n:].mean(-1)) / R.shape[-1]


def _shuffles(R, n):
    """All values _separation takes when n of the ranks R get the first label, and how often."""
    N, (s, w) = len(R), _sums(R, n)
    return (s / n - (R.sum() - s) / (N - n)) / N, w


def _log_ratio(a, b):
    """log(a / b). 0 where the two are equal, both failed and both 0 among them. A failed run against a finite one, and an error of 0
    against a positive one, give +-inf: beyond every finite ratio, which is all that ranks and signs need."""
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.log(a) - np.log(b)
    return np.where(a == b, 0.0, d)


def _signed(d):
    """Signed ranks of the ratios that are not 1, (..., S): the sum of the ranks of the positive ones less that of the others."""
    r = rankdata(np.where(d == 0, -1, np.abs(d)), axis=-1) - (d == 0).sum(-1, keepdims=True)
    return (np.sign(d) * r * (d != 0)).sum(-1)


def _flips(d):
    r = rankdata(np.abs(d[d != 0]))
    return [(np.array([-v, v]), np.ones(2)) for v in r]


def _statistic(A, B):
    """(separation, its values and probabilities if the labels mean nothing). Above 0: A has the larger errors."""
    if all(len(a) == len(b) == 1 for a, b in zip(A, B)):
        d = _log_ratio(np.concatenate(A), np.concatenate(B))
        return float(_signed(d)), *_null(_flips(d))
    R = [rankdata(np.concatenate(x)) for x in zip(A, B)]
    return (float(sum(_separation(r, len(a)) for r, a in zip(R, A))),
            *_null([_shuffles(r, len(a)) for r, a in zip(R, A)]))


def p_value(A, B):
    """Two-sided exact p. A and B: one array of errors per sequence; np.inf is a failed run. Every number counts as a run."""
    t, v, p = _statistic(*([np.asarray(x, float) for x in X] for X in (A, B)))
    return float(min(1, p[np.abs(v) >= abs(t) - 1e-5].sum()))


# ---------- what the runs could have shown ----------

def _critical(v, p):
    """The smallest separation that is a verdict; inf if none is."""
    s, i = np.unique(np.round(np.abs(v), 5), return_inverse=True)
    tail = np.cumsum(np.bincount(i.ravel(), p)[::-1])[::-1]
    ok = tail <= LEVEL + 1e-12
    return s[ok][0] - 1e-5 if ok.any() else np.inf


def _spread(A, B):
    """Per sequence the logarithms of the errors about their system's median, and inf for each failed run: where runs can fail, a difference takes
    more of them to show. A sequence without two finite runs of one system borrows from all. An error of 0 has no logarithm and says nothing
    about the spread of the others."""
    out = []
    for pair in zip(A, B):
        r = [np.log(x[np.isfinite(x) & (x > 0)]) for x in pair]
        out.append(np.concatenate([(y - np.median(y)) * np.sqrt(len(y) / (len(y) - 1)) for y in r if len(y) > 1] or [np.zeros(0)]))
    every = np.concatenate(out)
    return [np.concatenate([s if len(s) else every, np.full(sum(np.isinf(x).sum() for x in pair), np.inf)]) for s, pair in zip(out, zip(A, B))] if len(every) else []


class _Power:
    """The share of simulated comparisons in which the system with the smaller errors wins, for a ratio exp(q) between the errors."""

    def __init__(self, A, B):
        self.single = all(len(a) == len(b) == 1 for a, b in zip(A, B))
        self.sizes = [(len(a), len(b)) for a, b in zip(A, B)]
        if self.single:
            d = _log_ratio(np.concatenate(A), np.concatenate(B))
            f, one = d[np.isfinite(d)], np.full(np.isinf(d).sum(), np.inf)                                # a failure is as likely for either
            self.pool = np.concatenate([np.repeat((f - np.median(f)) * np.sqrt(len(f) / (len(f) - 1)), 2), one, -one]) if len(f) > 1 else np.zeros(0)
        else:
            self.pool = _spread(A, B)
        self.known = len(self.pool) > 0

    def __call__(self, q, n=None):
        rng = np.random.default_rng(0)
        if self.single:
            S = n or len(self.sizes)
            t = _signed(q + rng.choice(self.pool, (SIMS, S)))
            return float((t >= _critical(*_null([(np.array([-v, v]), np.ones(2)) for v in np.arange(1.0, S + 1)]))).mean())
        sizes = [(n, n)] * len(self.sizes) if n else self.sizes
        t = 0
        for (a, b), pool in zip(sizes, self.pool):
            x = rng.choice(pool, (SIMS, a + b))
            x[:, :a] += q
            t = t + _separation(rankdata(x, axis=1), a)
        return float((t >= _critical(*_null([_shuffles(np.arange(1.0, a + b + 1), a) for a, b in sizes]))).mean())

    def detectable(self):
        lo, hi = 0.0, np.log(100)
        if not self.known or self(hi) < POWER:
            return np.inf
        while hi - lo > 0.005:
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if self(mid) >= POWER else (mid, hi)
        return float(np.exp(hi))

    def needed(self, ratio):
        q = abs(np.log(ratio))
        if not self.known or not np.isfinite(q) or q == 0:
            return None
        return next((n for n in (*range(3, 13), 15, 20, 25, 30, 40, MOST) if self(q, n) >= POWER), None)


# ---------- the answer ----------

def _tables(A, B):
    if set(A) != set(B) or not A:
        raise ValueError(f"both systems need the same sequences; only one has {sorted(set(A) ^ set(B))}")
    out = []
    for X in (A, B):
        out.append([np.atleast_1d(np.asarray(X[s], float)) for s in A])
        for s, x in zip(A, out[-1]):
            if x.ndim != 1 or not len(x) or not (x >= 0).all():                                      # NaN is not 0 or above
                raise ValueError(f"{s}: one error of 0 or more per run, np.inf for a failed one, got {x}")
    return out


def read_registry(path):
    """The rows [{column: text}] of a registry: a CSV file with a line per use of a sequence, columns sequence, use (development: it
    was looked at to design, tune or choose; held-out: it was only measured on), and, for a reader, by (who opened it), date and note."""
    with open(path, newline="") as f:
        rows = [{k: (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    for n, r in enumerate(rows, 2):
        if not r.get("sequence") or r.get("use") not in USES:
            raise ValueError(f"{path}, line {n}: a sequence and a use, {' or '.join(USES)}, got {r}")
    return rows


def _registered(r, path):
    """Notes on what the sequences of the verdict r were used for, by the registry at path."""
    rows, seqs = read_registry(path), list(r.errors[0])
    of = {s: [x for x in rows if x["sequence"] == s] for s in seqs}
    dev = [s for s in seqs if any(x["use"] == "development" for x in of[s])]
    held = [s + (f" (opened by {', '.join(dict.fromkeys(x['by'] for x in of[s] if x.get('by')))})" if any(x.get("by") for x in of[s]) else "")
            for s in seqs if of[s] and s not in dev]
    unknown = [s for s in seqs if not of[s]]
    what = "the verdict rests on" if r.answer != "cannot tell" else "the comparison uses"
    if dev:
        r.notes.append(f"{what} data used for development (by the registry): {', '.join(dev)} ({len(dev)} of {len(seqs)} sequences)")
    elif not unknown:
        r.notes.append(f"{what} no data used for development, by the registry")
    if held:
        r.notes.append(f"held out from development, by the registry: {', '.join(held)}")
    if unknown:
        r.notes.append(f"not in the registry, so nothing is known of its use: {', '.join(unknown)}")


def judge(A, B, names=("A", "B"), registry=None):
    """The verdict on errors {sequence: [one per run]}, smaller being better, np.inf for a failed run. Both need the same sequences.
    An error of 0 is an error: the test ranks it first. The ratio of the errors is from the sequences that have one, where the medians are
    finite and either both above 0 or both 0: no number says how many times 0 goes into a positive error.
    registry: the file of read_registry, for a note on what the sequences were used for."""
    a, b = _tables(A, B)
    notes = [f"{name}, {s}: all {len(x)} runs have one error to the last digit; every one counts as a run here. If they are one deterministic run repeated, give it once"
             for name, X in zip(names, (a, b)) for s, x in zip(A, X) if len(x) > 1 and np.isfinite(x[0]) and (x == x[0]).all()]
    t, v, w = _statistic(a, b)
    p = float(min(1, w[np.abs(v) >= abs(t) - 1e-5].sum()))
    m = np.array([[np.median(x), np.median(y)] for x, y in zip(a, b)])
    failed = ~np.isfinite(m).all(1)
    nought = ~failed & (m == 0).any(1) & (m[:, 0] != m[:, 1])
    fine = ~failed & ~nought
    x, y = np.where(m[fine, :1] == m[fine, 1:], 1.0, m[fine]).T                                       # equal medians, 0 among them: ratio 1
    ratio = float(np.exp(np.log(x / y).mean())) if fine.any() else np.nan
    power = _Power(a, b)
    r = Verdict("cannot tell", p, ratio, power.detectable(), names=tuple(names), single=power.single, errors=(dict(zip(A, a)), dict(zip(A, b))),
                notes=notes)
    best = float(w[np.abs(v) >= np.abs(v).max() - 1e-5].sum())
    if p <= LEVEL:
        r.answer = "B" if t > 0 else "A"
        said = [f"{k.sum()} of {len(fine)} sequences have a system {what}" for k, what in
                ((failed, "whose median run failed"), (nought, "with a median error of 0 and no ratio to it")) if k.any()]
        if said:
            r.why = "; ".join([*said, "the difference in per cent is from the others" if fine.any() else "there is none in per cent"])
    elif best > LEVEL:
        r.why = f"with so few runs even a complete separation gives p = {best:.2g}"
    else:
        r.why = "the difference is no larger than the spread between " + ("sequences" if power.single else "runs")
    if r.answer == "cannot tell":
        r.needed = power.needed(ratio)
    if registry:
        _registered(r, registry)
    return r


# ---------- from trajectories ----------

def _named(ref, run, align):
    """What the frame names of two trajectories say against scoring one on the other, or ''. "world" and "body" are what a reader writes when
    its file names no frame, so they say nothing."""
    said = []
    if "body" not in (ref.child, run.child) and ref.child != run.child:
        said.append(f"the reference is of frame {ref.child} and the run of frame {run.child}: the distance between the two is scored as error")
    if align == "none" and "world" not in (ref.frame, run.frame) and ref.frame != run.frame:
        said.append(f"with no alignment the reference's poses are in frame {ref.frame} and the run's in {run.frame}")
    return "; ".join(said)


def score(ref, run, align="se3", max_dt=0.01, clock=0.0, cover=0.9, error="ate_m"):
    """(error, share of the reference covered, what is wrong or ''). The error is the ATE's RMSE, or another of ERRORS; np.inf for a run that is None, has fewer than
    three poses on the reference's clock, or covers less than `cover` of its seconds: a run that stops early would otherwise look good.
    The share is of seconds that hold a pose, not of samples: a reference at 200 Hz and a run at 20 Hz can cover all of it, and so can a run
    with one pose a second, whose error is then from those moments only. Two trajectories that name different moving frames are scored, with a
    warning. clock: seconds added to the run's stamps."""
    if run is not None and (said := _named(ref, run, align)):
        warnings.warn(said, UserWarning, stacklevel=2)
    return _score(ref, run, align, max_dt, clock, cover, error)[:3]


def _turned(T_ref, T_est):
    """The angle between the attitudes of paired poses, deg."""
    R = np.swapaxes(T_ref[:, :3, :3], 1, 2) @ T_est[:, :3, :3]
    s = np.linalg.norm([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=0) / 2
    return np.degrees(np.arctan2(s, (np.trace(R, axis1=1, axis2=2) - 1) / 2))


def _error(error, T_ref, T_est):
    """The error `error` of paired poses, the estimate already aligned."""
    rms = lambda e: float(np.sqrt((e ** 2).mean()))
    if error == "ate_m":
        return ev.ate(T_ref, T_est)[1]
    if error == "ate_deg":
        return rms(_turned(T_ref, T_est))
    if error.startswith("rpe"):
        move, turn = ev.rpe(T_ref, T_est)
        return rms(move) if error == "rpe_m" else rms(np.degrees(turn))
    rows = ev.kitti_segment_errors(T_ref, T_est)
    if not len(rows):
        raise ValueError(f"{error}: the reference's matched path is {ev.path_length(T_ref)[-1]:.1f} m, the shortest segment is longer than 100 m")
    return float(100 * rows[:, 2].mean() if error == "kitti_percent" else 100 * np.degrees(rows[:, 3].mean()))


def _score(ref, run, align, max_dt, clock, cover, error="ate_m"):
    """score, the number of pairs the error is from, and the median angle between the attitudes, deg."""
    if error not in ERRORS:
        raise ValueError(f"error {error!r} is none of {', '.join(ERRORS)}")
    if run is None:
        return np.inf, 0.0, "no trajectory", 0, np.nan
    t, s = _seconds(ref, run)
    quiet = ev._quiet.set(True)                                                                # of clocks that do not meet: said below
    try:
        i, j = ev.associate(t, s, max_dt, clock)
    finally:
        ev._quiet.reset(quiet)
    if len(i) < 3:
        why = f"{len(i)} poses within {1e3 * max_dt:g} ms of the reference, whose stamps begin {t[0] - s[0]:.3f} s after the run's"
        return np.inf, 0.0, why, len(i), np.nan
    share = len(np.unique(t[i] // 1)) / len(np.unique(t // 1))
    if share < cover:
        return np.inf, share, f"covers {100 * share:.1f} % of the reference, {100 * cover:.0f} % are asked for", len(i), np.nan
    Q = ev.align(ref.T[i], run.T[j], align)[0]
    return _error(error, ref.T[i], Q), share, "", len(i), float(np.median(_turned(ref.T[i], Q)))


def _seconds(ref, run):
    return ref.seconds(), run.seconds(ref.stamps[0])


def late(ref, runs):
    """By how much the reference's stamps are late, s, and its sigma, from the runs [Trajectory or None, ...] of one system: the median of the first
    three that tell. Runs of one system share its errors: their clocks differ by under 1 ms, and more of them do not make sigma smaller. (nan, inf) where no run turns enough to tell."""
    found = []
    for run in runs:
        if len(found) < 3 and run is not None and len(run) > 2 and len(ref) > 2:
            t, s = _seconds(ref, run)
            r = reference.against_poses(t, ref.T, s, run.T)
            if SEEN > reference.SURE * r.clock_sigma:
                found.append((r.clock, r.clock_sigma))
    return tuple(np.median(found, axis=0)) if found else (np.nan, np.inf)


def _said(v, names):
    return {"A": names[0], "B": names[1]}.get(v.answer, "that one cannot tell") + f" (p = {v.p:.2g})"


def _clocks(refs, A, B, names):
    """{sequence: offset} of the references that both systems find late or early, and what there is to say about them."""
    off, notes = {}, []
    for s in A:
        (a, sa), (b, sb) = late(refs[s], A[s]), late(refs[s], B[s])
        if not np.isfinite(a + b):
            notes.append(f"{s}: the clock of the reference is not checked, the runs of {' and '.join(n for n, x in zip(names, (a, b)) if np.isnan(x))} do not tell")
            continue
        least = lambda sigma: max(reference.SURE * sigma, AGREE)
        if abs(a - b) > least(np.hypot(sa, sb)):
            notes.append(f"{s}: the stamps of {names[0]} and {names[1]} are {1e3 * abs(a - b):.1f} ms apart ({names[0]} finds the reference {1e3 * a:+.1f} ms late, {names[1]} {1e3 * b:+.1f}): that much is the fault of one of them, not of the reference")
        if a * b > 0 and min(abs(a) - least(sa), abs(b) - least(sb)) > 0:
            off[s] = min(a, b, key=abs)                        # what they share
            notes.append(f"{s}: by the runs of both systems the reference's stamps are {1e3 * abs(off[s]):.1f} ms too {'late' if off[s] > 0 else 'early'}")
    return off, notes


def _same(runs):
    """Are these runs, more than one, a single trajectory to the last bit?"""
    return len(runs) > 1 and all(r is not None for r in runs) and \
        all(np.array_equal(r.stamps, runs[0].stamps) and np.array_equal(r.T, runs[0].T) for r in runs[1:])


def compare(A, B, refs, names=("A", "B"), align="se3", max_dt=0.01, cover=0.9, clock=0.0, registry=None, error="ate_m"):
    """The verdict on trajectories: A and B {sequence: [Trajectory or None, ...]}, refs {sequence: Trajectory}. align as in eval.align.
    error: the one error the verdict is about, a name of ERRORS. It names what is compared and nothing else is in the verdict.
    clock: by how much the reference's clock may be wrong, s. All runs are scored again with it early and late by that much, and a verdict that does
    not survive both is withdrawn. So is one that does not survive the clock that the runs of both systems give the reference.
    Whole poses are paired and none is interpolated: an offset below half the time between two poses changes no score, and its error stays in all.
    registry: the file of read_registry, for a note on what the sequences were used for."""
    missing = sorted((set(A) | set(B)) - set(refs))
    if missing:
        raise ValueError(f"no reference for {missing}")
    A, B = ({s: X.get(s) or [None] for s in {**A, **B}} for X in (A, B))
    notes, low, pairs, angles = [], 1.0, {}, {}
    same = {s: (_same(A[s]), _same(B[s])) for s in A}
    copied = [(name, X, s) for i, (name, X) in enumerate(zip(names, (A, B))) for s in X
              if same[s][i] or same[s][1 - i] and len(X[s]) > 1 and all(r is None for r in X[s])]
    for name, X, s in copied:
        notes.append(f"{name}, {s}: the {len(X[s])} runs " + ("gave no trajectory, and the other system repeats itself" if X[s][0] is None else
                     "are one trajectory to the last bit, as a deterministic system gives") + ": counted as one")
    for _, X, s in copied:
        X[s] = X[s][:1]

    def errors(shift, say=False, off={}):
        nonlocal low
        out = []
        for name, X in zip(names, (A, B)):
            out.append({})
            for s, runs in X.items():
                got = [_score(refs[s], r, align, max_dt, shift + off.get(s, 0.0), cover, error) for r in runs]
                out[-1][s] = [max(g[0], 1e-12) for g in got]
                if say:
                    notes.extend(f"{name}, {s}, run {k + 1} counts as failed: {g[2]}" for k, g in enumerate(got) if g[2])
                    low = min([low, *(g[1] for g in got if np.isfinite(g[0]))])
                    angles.setdefault((name, s), max((g[4] for g in got if np.isfinite(g[0])), default=np.nan))
                    notes.extend(f"{name}, {s}: {x}" for x in dict.fromkeys(_named(refs[s], r, align) for r in runs if r is not None) if x)
                    pairs.setdefault(s, []).append([g[3] for g in got if np.isfinite(g[0])])
        return out
    r = judge(*errors(0.0, True), names)
    if copied:
        r.copies = True
        r.needed = r.needed if r.single else None
    for s, (a, b) in pairs.items():
        if a + b and max(a + b) > UNEVEN * min(a + b):
            r.uneven = True
            said = [f"{name} on {min(x)}" + (f" to {max(x)}" if max(x) > min(x) else "") for name, x in zip(names, (a, b)) if x]
            notes.append(f"{s}: unequal density: {' and '.join(said)} poses of a run are scored, so the errors are not taken at the same moments")
    off, said = _clocks(refs, A, B, names)
    far = {k: turned_text(a) for k, a in angles.items() if turned_text(a)}
    notes.extend(f"{name}, {s}: {text}" for (name, s), text in far.items())
    r.what, r.turned = error, tuple(dict.fromkeys(name for name, _ in far))
    r.notes = notes + [f"every other run covers at least {100 * low:.0f} % of its reference", *said, "positions of the reference not checked" + (f", its clock taken as right to {1e3 * clock:g} ms" if clock else "")] + r.notes
    if off:
        q = judge(*errors(0.0, off=off), names)
        if q.answer != r.answer:
            r.why = "with the reference's clock set right the answer would be " + _said(q, names)
            r.answer, r.needed = "cannot tell", None
    if clock and r.answer != "cannot tell":
        for c in (-clock, clock):
            q = judge(*errors(c), names)
            if q.answer != r.answer:
                r.why = f"with the reference's clock {1e3 * clock:g} ms {'early' if c < 0 else 'late'} the answer would be " + _said(q, names)
                r.answer = "cannot tell"
                r.needed = None
                break
    if registry:
        _registered(r, registry)                          # the last word: the answer may have been withdrawn above
    return r
