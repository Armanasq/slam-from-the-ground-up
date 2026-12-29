"""reference.against_poses where both trajectories are noisy: what it says of the clock must follow the noise and not move with it."""
import numpy as np

from slamfoundry import lie, reference
from test_reference import flat_road


def drive(rng, seconds=20.0, hz=10):
    """A flat drive that turns this way and that: stamps (n,) in s and poses (n, 4, 4), x forward, z up."""
    n = int(round(seconds * hz))
    ramp = np.clip(np.arange(n) / (3 * hz), 0, 1)
    v = ramp * rng.uniform(3, 15) / hz
    w = np.convolve(np.repeat(rng.normal(0, 0.4, n // (2 * hz) + 1), 2 * hz)[:n], np.ones(3 * hz // 2) / (3 * hz // 2), "same") / hz * ramp
    T = [np.eye(4)]
    for i in range(n - 1):
        T.append(T[-1] @ lie.exp_se3([v[i], 0, 0, 0, 0, w[i]]))
    return np.arange(n) / hz, np.array(T)


def noisy(T, rng, r):
    """Each pose turned by its own noise of r rad per axis and moved by 2 cm."""
    return np.array([X @ lie.exp_se3(np.r_[rng.normal(0, 0.02, 3), rng.normal(0, r, 3)]) for X in T])


def test_the_sigma_of_the_clock_grows_with_the_noise():
    """The rates of the sensor's own poses once stood for how the difference changes with the clock. Their noise then counted as information and the sigma hardly grew with the noise."""
    t, T = drive(np.random.default_rng(0))
    sigma = [np.median([reference.against_poses(t, T, t, noisy(T, np.random.default_rng(k), r)).clock_sigma for k in range(5)]) for r in (0.001, 0.01)]
    assert sigma[1] > 5 * sigma[0]


def test_noise_of_the_sensor_does_not_move_a_late_clock():
    """A clock 6.3 ms late, between two stamps: the noise that the rates shared with the difference once put the estimate about 12 ms below that."""
    off = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        t, T = drive(rng)
        off.append(reference.against_poses(t + 0.0063, T, t, noisy(T, rng, 0.003)).clock - 0.0063)
    assert abs(np.median(off)) < 1.5e-3


def test_false_alarms_of_the_clock_are_as_rare_as_meant_and_a_late_clock_is_found():
    """60 drives on the twelve flat roads of test_reference.py: 0.3 false alarms are expected, and more than 2 come once in 280 such tests. A clock 8 ms late,
    17 sigma, is found on all of them; with the noise of the rates counted as information it was found on 7 of 10. Over 2400 drives it was 10 alarms, 12 expected."""
    false = found = 0
    for road in range(12):
        t, T, _ = flat_road(road)
        rng = np.random.default_rng(road)
        for k in range(5):
            E = np.array([X @ lie.exp_se3(np.r_[rng.normal(0, 0.003, 3), rng.normal(0, 0.001, 3)]) for X in T])
            false += any("stamps are" in f or "clock runs" in f for f in reference.against_poses(t, T, t, E).faults)
            found += k < 2 and any("stamps are" in f for f in reference.against_poses(t + 0.008, T, t, E).faults)
    assert false <= 2 and found == 24
