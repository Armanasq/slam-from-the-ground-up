"""Chapter 35 from scratch: a harness that compares two estimators. A
metric with its own check, runs that can be repeated, the smallest
difference the experiment can see, known before it runs, and a paired
interval. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy import stats

GYRO = np.array([1.0, 1.5])  # relative noise of the two gyros on board
OLD = 0.5  # the old estimator averages them
NEW = 1.5**2 / (1 + 1.5**2)  # the new one weights by 1 / variance


def ate(truth, estimate):
    """RMS distance after the best shift and turn. Positions in the plane
    are complex numbers x + iy, (..., steps)."""
    p = truth - truth.mean(-1, keepdims=True)
    q = estimate - estimate.mean(-1, keepdims=True)
    turn = (p * q.conj()).sum(-1, keepdims=True)
    e = p - turn / np.abs(turn) * q
    return np.sqrt((np.abs(e) ** 2).mean(-1))


def sequence(number, steps=300):
    """Data set `number`: its turn rates, and how bad its gyros are."""
    rng = np.random.default_rng([35, number])
    size, slow = rng.uniform(0, 0.05, 3), rng.uniform(5, 40, 3)
    t = np.arange(steps)[:, None] / slow + rng.uniform(0, 7, 3)
    return (size * np.sin(t)).sum(1), 10 ** rng.uniform(-3, -2)


def drive(rate):
    """Positions of a robot that moves 0.1 m a step and turns by rate."""
    return np.cumsum(0.1 * np.exp(1j * np.cumsum(rate, -1)), -1)


def one_run(weight, number, seed):
    """One run: the ATE of the estimator that trusts the first gyro with
    `weight` and the second with the rest. The same arguments give the
    same number, and two estimators with one seed get the same noise."""
    rate, sigma = sequence(number)
    rng = np.random.default_rng([number, seed])
    noise = rng.normal(size=(2, len(rate)))
    gyros = rate + sigma * GYRO[:, None] * noise
    return ate(drive(rate), drive(np.array([weight, 1 - weight]) @ gyros))


def table(weight, numbers, seeds):
    """log ATE, one row per sequence and one column per seed."""
    return np.log([[one_run(weight, n, s) for s in seeds] for n in numbers])


def detectable(sd, n, groups=1, power=0.8):
    """Smallest difference of means that n sequences find with this
    probability, at 95 %. groups=1: sd is that of the paired differences.
    groups=2: sd is that of each estimator's own column of results."""
    dof = groups * (n - 1)
    t = stats.t.ppf(0.975, dof) + stats.t.ppf(power, dof)
    return t * sd * np.sqrt(groups / n)


def needed(sd, difference, groups=1):
    """The fewest sequences for which `difference` is detectable."""
    n = 2
    while detectable(sd, n, groups) > difference:
        n += 1
    return n


def interval(a, b):
    """95 % interval of mean(b - a), one pair per sequence."""
    d = b - a
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return d.mean() - half, d.mean() + half


def unpaired(a, b):
    """The same if nobody noticed that the sequences were the same."""
    n = len(a)
    se = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / n)
    half = stats.t.ppf(0.975, 2 * n - 2) * se
    return (b - a).mean() - half, (b - a).mean() + half


def bootstrap(d, draws=1000, seed=0):
    """95 % interval of the mean of d, by drawing sequences again."""
    rng = np.random.default_rng(seed)
    means = d[rng.integers(len(d), size=(draws, len(d)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def flip_test(d, draws=1000, seed=0):
    """p-value of "the mean of d is zero". If the two estimators are equal,
    each difference could as well have had the other sign."""
    signs = np.random.default_rng(seed).choice([-1, 1], (draws, len(d)))
    chance = np.abs(signs @ d) >= abs(d.sum()) * (1 - 1e-12)
    return (1 + chance.sum()) / (1 + draws)


def test_ate_by_hand():
    square = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j])
    moved = (5 - 2j) + square * np.exp(0.7j)
    assert ate(square, moved) < 1e-12
    # 10 % too large: each corner is off by a tenth of its radius sqrt(2)
    np.testing.assert_allclose(ate(square, 1.1 * moved), 0.1 * 2**0.5)
    # a mirror image is not a motion
    kite = np.array([0, 2, 3 + 1j])
    assert ate(kite, kite.conj()) > 0.1


def test_runs_repeat():
    assert one_run(OLD, 3, 1) == one_run(OLD, 3, 1)
    assert one_run(OLD, 3, 1) != one_run(OLD, 3, 2)
    assert one_run(OLD, 3, 1) != one_run(OLD, 4, 1)


def true_difference(old, new):
    """For small errors the ATE is proportional to the noise of the rate
    it was made from, and that is known: the log of the ratio."""
    old, new = (np.hypot(w, (1 - w) * 1.5) for w in (old, new))
    return np.log(new / old)


def test_harness_finds_known_differences():
    for old, new in [(OLD, NEW), (1.0, OLD)]:  # 1.0: the first gyro alone
        a, b = (table(w, range(100), range(5)).mean(1) for w in (old, new))
        se = (b - a).std(ddof=1) / 10
        assert abs((b - a).mean() - true_difference(old, new)) < 3 * se


def test_claimed_error_is_the_real_one():
    # repeat a small experiment with new seeds: do its answers scatter as
    # much as each one says they do?
    means, claims = [], []
    for k in range(30):
        seeds = range(3 * k, 3 * k + 3)
        a, b = (table(w, range(10), seeds).mean(1) for w in (OLD, NEW))
        means.append((b - a).mean())
        claims.append((b - a).std(ddof=1) / 10**0.5)
    assert 0.6 < np.std(means) / np.mean(claims) < 1.5


def test_detectable_by_drawing():
    rng = np.random.default_rng(0)
    d = detectable(1.0, 10) + rng.normal(size=(20000, 10))
    p = stats.ttest_1samp(d, 0, axis=1).pvalue
    assert abs(np.mean(p < 0.05) - 0.8) < 0.015
    shift = detectable(1.0, 10, groups=2)
    a, b = rng.normal(size=(2, 20000, 10))
    p = stats.ttest_ind(a + shift, b, axis=1).pvalue
    assert abs(np.mean(p < 0.05) - 0.8) < 0.015


def test_intervals_against_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 500)) + [[0], [0.3]]
    ref = stats.ttest_rel(b, a).confidence_interval()
    np.testing.assert_allclose(interval(a, b), ref)
    np.testing.assert_allclose(bootstrap(b - a), ref, atol=0.015)
    ref = stats.ttest_ind(b, a).confidence_interval()
    np.testing.assert_allclose(unpaired(a, b), ref)


def test_flip_test_by_hand():
    # five differences of one sign: 2 of the 32 sign patterns are as extreme
    p = flip_test(np.array([1.0, 2, 3, 4, 5]), 100000)
    assert abs(p - 2 / 32) < 0.003


def main():
    seeds, want = range(10), 0.08
    pilot = range(1000, 1020)
    a, b = (table(w, pilot, seeds).mean(1) for w in (OLD, NEW))
    sd, own = (b - a).std(ddof=1), a.std(ddof=1)
    n = needed(sd, want)
    print(f"pilot: sd of the difference {sd:.2f}, of one method {own:.2f}")
    print(f"to see a change of 8 %: {n} sequences in pairs,",
          f"{needed(own, want, 2)} without")

    def show(name, a, b, f=interval):
        lo, hi = f(a, b)
        print(f"{name:32s} {(b - a).mean():+.2f}  [{lo:+.2f}, {hi:+.2f}]")

    print(f"log ATE, new - old, {n} new sequences; truth",
          f"{true_difference(OLD, NEW):+.2f}")
    old, new = (table(w, range(n), seeds) for w in (OLD, NEW))
    show("paired", old.mean(1), new.mean(1))
    show("the same numbers, not paired", old.mean(1), new.mean(1), unpaired)
    other = table(NEW, range(n), range(10, 20))
    show("other seeds for the new one", old.mean(1), other.mean(1))
    print("the old estimator against itself")
    again = table(OLD, range(n), range(10, 20))
    show("fresh seeds", old.mean(1), again.mean(1))
    show("best of 10 seeds, per sequence", old.mean(1), again.min(1))
    lucky = again[:, again.mean(0).argmin()]
    show("best of 10 seeds, one for all", old.mean(1), lucky)
    show("best of 10 against best of 10", old.min(1), again.min(1))
    found = np.zeros(2)
    for k in range(1, 41):
        fresh = range(n * k, n * k + n)
        a, b = (table(w, fresh, seeds).mean(1) for w in (OLD, NEW))
        found += interval(a, b)[1] < 0, unpaired(a, b)[1] < 0
    print(f"40 times all of it: found in {found[0]:.0f} with pairs,",
          f"in {found[1]:.0f} without")
    rng = np.random.default_rng(0)
    for m in (5, n):
        x = rng.normal(size=(2000, m))
        t = np.array([np.prod(interval(0 * v, v)) > 0 for v in x])
        boot = np.array([np.prod(bootstrap(v)) > 0 for v in x])
        flip = np.array([flip_test(v) < 0.05 for v in x])
        print(f"false alarms with {m:2d}: t {100 * t.mean():.1f} %,",
              f"bootstrap {100 * boot.mean():.1f} %,",
              f"sign flips {100 * flip.mean():.1f} %")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
