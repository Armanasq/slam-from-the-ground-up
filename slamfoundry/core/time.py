"""Time stamps for slamfoundry 2: int64 nanoseconds everywhere; float seconds only at input and output.

Why integers. A float64 has a 53-bit significand. Unix time in seconds (~1.4e9 for EuRoC, recorded in 2012) is
resolved only to 2^-22 s = 238 ns, and datasets.py's `stamp * 1e-9` rounds twice (1e-9 is not a float either): measured
on V2_01_easy imu0, stamps move by up to 205 ns and sample intervals by up to 178 ns (tests/test_time.py). EuRoC's nanosecond integers
themselves are multiples of 256 ns (they passed through a float64 when recorded), so they survive a float parse; text
seconds (TUM, KITTI) do not. The offset between two sensors, the quantity chapter 21 estimates, is a few milliseconds
resolved to microseconds; int64 nanoseconds hold +-292 years exactly, and the difference of two is exact.

- parse_sec(text): a decimal string of seconds ('1305031102.175304') to int64 ns, exactly, from its digits;
- to_ns(seconds) / to_sec(ns, epoch): the conversions for numbers, where float rounding is unavoidable and stated;
- shift(stamps, offset_ns): the time-offset model of chapter 21, t_reference = t_sensor + t_d, applied as integers;
- apart(a, b): |b - a| of two stamps as uint64. The difference of two int64 numbers need not fit into int64;
- int_ns(x): a stamp that someone passed in, as int64. NumPy's own casts cut a fraction off and let a large number wrap round, both
  without a word; this raises instead.
"""
import warnings
from decimal import Decimal, ROUND_HALF_EVEN
import numpy as np

NS = 1_000_000_000


def parse_sec(text):
    """Decimal seconds as text to int64 nanoseconds, exact for up to 9 decimals; more decimals are rounded half to
    even (sub-nanosecond digits do not exist in any dataset slamfoundry reads). Accepts scalars or iterables of strings."""
    if isinstance(text, (str, bytes)):
        d = Decimal(text.decode() if isinstance(text, bytes) else text.strip())
        ns = int((d * NS).to_integral_value(rounding=ROUND_HALF_EVEN))
        if not -2**63 <= ns < 2**63:
            raise OverflowError(f"{d} s does not fit into int64 nanoseconds; is it in ns, us or ms already?")
        return ns
    return np.array([parse_sec(t) for t in text], dtype=np.int64)


def to_ns(seconds):
    """Float seconds to int64 ns, rounded to the nearest nanosecond. Exact only if the float was: a float near 1.4e9 s
    carries 238 ns of rounding already. Use parse_sec on the text when the text exists. int64 ns end at 9.2e9 s, the year
    2262: a larger number, which is usually a stamp in ns, us or ms already, or NaN raises ValueError."""
    ns = np.rint(np.asarray(seconds, float) * NS)
    if not np.all(np.abs(ns) < 2.0**63):
        bad = np.asarray(seconds, float)[~(np.abs(ns) < 2.0**63)].flat[0]
        raise ValueError(f"{bad:g} s does not fit into int64 nanoseconds; is it in ns, us or ms already?")
    return ns.astype(np.int64)


def to_sec(ns, epoch=0):
    """int64 ns to float seconds after epoch (ns). Subtract an epoch near the data (its first stamp) before converting:
    the result then keeps full float64 precision (2e-16 relative of the elapsed time, not of 1.4e9 s)."""
    a, b = int_ns(ns, "ns"), int_ns(epoch, "epoch")
    if np.any((a ^ b) & (a ^ np.subtract(a, b)) < 0):
        raise OverflowError("ns - epoch does not fit into int64 nanoseconds")
    return (np.asarray(ns, np.int64) - np.int64(epoch)).astype(float) / NS


def int_ns(x, what="stamps"):
    """x, a number or an array, as a new int64 array of nanoseconds. TypeError if it is not made of integers, OverflowError if
    one does not fit."""
    a = np.asarray(x)
    if a.dtype.kind not in "iu" and not (a.dtype == object and all(isinstance(v, (int, np.integer)) for v in a.flat)):
        raise TypeError(f"{what} must be integer nanoseconds (slamfoundry.core.time), got {a.dtype}")
    if a.dtype.kind == "u" and a.size and a.max() > np.iinfo(np.int64).max:
        raise OverflowError(f"{what}: {a.max()} does not fit into int64 nanoseconds")
    return a.astype(np.int64)                                   # Python integers beyond 64 bits are objects, and raise here


def apart(a, b):
    """|b - a| of int64 stamps (any shapes that broadcast), ns, as uint64: exact over all of int64, where the int64 difference wraps round from
    2^63 ns on without a word."""
    return np.subtract(np.maximum(a, b), np.minimum(a, b), dtype=np.int64).astype(np.uint64)         # the bits of the wrapped difference


def check_step(stamps, stacklevel=3):
    """Warn when stamps (N,) are too close together (median) to be nanoseconds, just before they are used as such: under 10 ns, as
    whole seconds are, or under 10 us when they count from an epoch (above 1e9), as Unix milliseconds are, and microseconds above 100 Hz.
    No sensor or tracker gives poses at more than 100 kHz. What it lets through: a single stamp, and milliseconds from zero, which look
    like the small numbers of a test."""
    step = np.median(apart(stamps[1:], stamps[:-1])) if len(stamps) > 1 else np.inf
    if step < (10 if stamps[0] < NS else 10_000):
        warnings.warn(f"the stamps are {step:g} ns apart; are they in s, ms or us? slamfoundry counts int64 nanoseconds (core.time.to_ns)",
                      RuntimeWarning, stacklevel=stacklevel)


def shift(stamps, offset_ns):
    """The chapter 21 offset model: a sensor whose clock lags the reference by t_d stamps an event at t_sensor and the
    event happened at t_reference = t_sensor + t_d. Integers in, integers out (int64 ns), so it is exact; OverflowError where
    the sum leaves int64."""
    a, b = int_ns(stamps), int_ns(offset_ns, "offset_ns")
    out = np.add(a, b)
    if np.any((a ^ out) & (b ^ out) < 0):
        raise OverflowError("stamps + offset_ns does not fit into int64 nanoseconds")
    return out
