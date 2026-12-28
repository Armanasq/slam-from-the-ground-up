"""Is system A better than system B? A table of medians always names a winner; this module also says when the runs do not.

    r = compare(A, B, refs)               A, B: {sequence: [run, ...]}, a run being types.Trajectory or None; refs: {sequence: Trajectory}
    r = judge(errors_A, errors_B)         the same from numbers you have: {sequence: [error, ...]}, np.inf for a failed run
    print(r)

or from files: python -m slamfoundry compare runs/ --ref ref/. The answer is one of the two systems or CANNOT TELL, with the reason and
what would settle it.

The test. If the systems were alike, each sequence's runs could have come from either, so the labels are shuffled among the runs of each sequence, and
p is the share of all shuffles that separate the two at least as far as the true labels do. "Far" is the difference of the mean ranks,
averaged over the sequences: a failed run needs no number then, it ranks last, and one wild run counts as one. All shuffles are counted, none are drawn.
With one run per system and sequence there is nothing to shuffle within a sequence. The ratios of the errors are ranked across sequences and
their signs flipped (Wilcoxon's signed ranks); the claim is then about sequences like these, no longer about these ones.

Two consequences are arithmetic: three runs each on one sequence never give p below 0.10, and one run each needs six sequences.

What it cannot do. It takes the runs as independent and made alike: the same machine, the same load, the same settings. It
judges the error it is given; whether the reference deserves the trust, it does not ask, except for a clock error you state."""
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata

from . import eval as ev

LEVEL, POWER = 0.05, 0.8              # of a false verdict; of finding a difference of the detectable size
SIMS = 2000                          # simulated comparisons behind each statement about power
MOST = 50                            # runs or sequences beyond this are not recommended, the difference is called too small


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

    def __str__(self):
        a, b = self.names
        A, B = self.errors
        out = [f"{a} against {b}, {len(A)} sequence{'s' * (len(A) > 1)}"]
        for s in A:
            row = [f"{np.median(x):.4g} ({np.isfinite(x).sum()} of {len(x)} runs)" for x in (np.asarray(A[s], float), np.asarray(B[s], float))]
            out.append(f"  {s:20s} {a} {row[0]:28s} {b} {row[1]}")
        out += [f"note        {n}" for n in self.notes]
        if np.isfinite(self.ratio):
            low, high = (a, b) if self.ratio < 1 else (b, a)
            out.append(f"difference  {low} has {100 * (1 - min(self.ratio, 1 / self.ratio)):.0f} % less error than {high}, p = {self.p:.2g}" if self.ratio != 1 else f"difference  none, p = {self.p:.2g}")
        else:
            out.append(f"difference  no sequence has a finite median for both, p = {self.p:.2g}")
        out.append(f"verdict     {'CANNOT TELL' if self.answer == 'cannot tell' else {'A': a, 'B': b}[self.answer] + ' is better on these data'}")
        if self.why:
            out.append(f"why         {self.why}")
        if self.answer == "cannot tell":
            unit = "sequences with one run each" if self.single else "runs per system and sequence"
            found = f"these runs would show a difference of {100 * (1 - 1 / self.detectable):.0f} % four times in five" if np.isfinite(self.detectable) else "these runs cannot show any difference"
            out.append(f"next        {found}" + (f"; about {self.needed} {unit} would show the one found" if self.needed else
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
    """log(a / b) with a failed run beyond every finite one, 0 if both failed."""
    with np.errstate(invalid="ignore"):
        d = np.log(a) - np.log(b)
    return np.where(np.isinf(a) & np.isinf(b), 0.0, d)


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
    """Two-sided exact p. A and B: one array of errors per sequence; np.inf is a failed run."""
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
    more of them to show. A sequence without two finite runs of one system borrows from all."""
    out = []
    for pair in zip(A, B):
        r = [np.log(x[np.isfinite(x)]) for x in pair]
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
            if x.ndim != 1 or not len(x) or not (x > 0).all():                                       # NaN is not above 0
                raise ValueError(f"{s}: one positive error per run, np.inf for a failed one, got {x}")
    return out


def judge(A, B, names=("A", "B")):
    """The verdict on errors {sequence: [one per run]}, smaller being better, np.inf for a failed run. Both need the same sequences."""
    a, b = _tables(A, B)
    t, v, w = _statistic(a, b)
    p = float(min(1, w[np.abs(v) >= abs(t) - 1e-5].sum()))
    m = np.array([[np.median(x), np.median(y)] for x, y in zip(a, b)])
    fine = np.isfinite(m).all(1)
    ratio = float(np.exp(np.log(m[fine, 0] / m[fine, 1]).mean())) if fine.any() else np.nan
    power = _Power(a, b)
    r = Verdict("cannot tell", p, ratio, power.detectable(), names=tuple(names), single=power.single, errors=(dict(zip(A, a)), dict(zip(A, b))))
    best = float(w[np.abs(v) >= np.abs(v).max() - 1e-5].sum())
    if p <= LEVEL:
        r.answer = "B" if t > 0 else "A"
        if (~fine).any():
            r.why = f"{(~fine).sum()} of {len(fine)} sequences have a system whose median run failed; the difference in per cent is from the others"
    elif best > LEVEL:
        r.why = f"with so few runs even a complete separation gives p = {best:.2g}"
    else:
        r.why = "the difference is no larger than the spread between " + ("sequences" if power.single else "runs")
    if r.answer == "cannot tell":
        r.needed = power.needed(ratio)
    return r


# ---------- from trajectories ----------

def score(ref, run, align="se3", max_dt=0.01, clock=0.0, cover=0.9):
    """(error, share of the reference covered, what is wrong or ''). The error is the ATE's RMSE, np.inf for a run that is None, has fewer than
    three poses on the reference's clock, or covers less than `cover` of its seconds: a run that stops early would otherwise look good.
    clock: seconds added to the run's stamps."""
    if run is None:
        return np.inf, 0.0, "no trajectory"
    t, s = ref.seconds(), run.seconds(ref.stamps[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                                        # of clocks that do not meet: said below
        i, j = ev.associate(t, s, max_dt, clock)
    if len(i) < 3:
        return np.inf, 0.0, f"{len(i)} poses within {1e3 * max_dt:g} ms of the reference, whose stamps begin {t[0] - s[0]:.3f} s after the run's"
    share = len(np.unique(t[i] // 1)) / len(np.unique(t // 1))
    e = ev.ate(ref.T[i], ev.align(ref.T[i], run.T[j], align)[0])[1]
    return (e, share, "") if share >= cover else (np.inf, share, f"covers {100 * share:.1f} % of the reference, {100 * cover:.0f} % are asked for")


def compare(A, B, refs, names=("A", "B"), align="se3", max_dt=0.01, cover=0.9, clock=0.0):
    """The verdict on trajectories: A and B {sequence: [Trajectory or None, ...]}, refs {sequence: Trajectory}. align as in eval.align.
    clock: by how much the reference's clock may be wrong, s. All runs are scored again with it early and late by that much, and a verdict that does
    not survive both is withdrawn."""
    missing = sorted((set(A) | set(B)) - set(refs))
    if missing:
        raise ValueError(f"no reference for {missing}")
    A, B = ({s: X.get(s) or [None] for s in {**A, **B}} for X in (A, B))
    notes, low = [], 1.0

    def errors(shift, say=False):
        nonlocal low
        out = []
        for name, X in zip(names, (A, B)):
            out.append({})
            for s, runs in X.items():
                got = [score(refs[s], r, align, max_dt, shift, cover) for r in runs]
                out[-1][s] = [max(e, 1e-12) for e, _, _ in got]
                if say:
                    notes.extend(f"{name}, {s}, run {k + 1} counts as failed: {why}" for k, (_, _, why) in enumerate(got) if why)
                    low = min([low, *(c for e, c, _ in got if np.isfinite(e))])
        return out
    r = judge(*errors(0.0, True), names)
    r.notes = notes + [f"every other run covers at least {100 * low:.0f} % of its reference", "reference not checked" + (f", its clock taken as right to {1e3 * clock:g} ms" if clock else "")]
    if clock and r.answer != "cannot tell":
        for c in (-clock, clock):
            q = judge(*errors(c), names)
            if q.answer != r.answer:
                r.why = f"with the reference's clock {1e3 * clock:g} ms {'early' if c < 0 else 'late'} the answer would be " + {"A": names[0], "B": names[1]}.get(q.answer, "that one cannot tell") + f" (p = {q.p:.2g})"
                r.answer = "cannot tell"
                r.needed = None
                break
    return r
