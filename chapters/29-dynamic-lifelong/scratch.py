"""Chapter 29 from scratch: find what moves while tracking, clean a map of
it, and decide what changed between visits. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

HALF = np.array([5.0, 4.0])  # half the size of the room, in metres
BEAM = np.radians(np.arange(360.0))  # one beam per degree
SIGMA = 0.01  # noise of a range or of a coordinate, in metres
LIMIT = -2 * np.log(0.01)  # chi-square, 2 degrees of freedom, 1 percent


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def scan(pose, discs, rng, sigma=SIGMA):
    """Ranges (360,) from pose (x, y, heading) in the room with round
    objects (m, 3) = (x, y, radius), and what each beam met: the number
    of the object, or -1 for the walls."""
    o, a = np.array(pose[:2]), pose[2] + BEAM
    D = np.c_[np.cos(a), np.sin(a)]
    safe = np.where(np.abs(D) < 1e-12, 1e-12, D)
    r = [((np.sign(safe) * HALF - o) / safe).min(1)]
    for x, y, radius in discs:
        c = np.array([x, y]) - o
        along = D @ c
        half = radius**2 - (c @ c - along**2)
        hit = (half > 0) & (along > 0)
        r.append(np.where(hit, along - np.sqrt(np.maximum(half, 0)), 99))
    r = np.array(r)
    return r.min(0) + rng.normal(0, sigma, 360), r.argmin(0) - 1


def points(pose, r):
    """The end points (360, 2) of a scan, in the world."""
    a = pose[2] + BEAM
    return np.array(pose[:2]) + r[:, None] * np.c_[np.cos(a), np.sin(a)]


def look(P, pose, r, margin=0.1, around=1):
    """What the scan r from pose says about the map points P (n, 2):
    1 it met something there, -1 it saw through the place, 0 it saw
    something nearer or cannot tell. Uses `around` beams to each side."""
    d = P - np.array(pose[:2])
    dist = np.linalg.norm(d, axis=1)
    a = np.degrees(np.arctan2(d[:, 1], d[:, 0]) - pose[2])
    i = np.round(a).astype(int)[:, None] + np.arange(-around, around + 1)
    near, far = r[i % 360].min(1), r[i % 360].max(1)
    met = (near - margin < dist) & (dist < far + margin)
    return np.where(met, 1, np.where(near > dist, -1, 0))


def moved(k, poses, ranges, around=1):
    """Which points of scan k do most of the other scans see through?"""
    P = points(poses[k], ranges[k])
    votes = [look(P, poses[j], ranges[j], around=around)
             for j in range(len(poses)) if j != k]
    return np.sum(votes, 0) < 0


def align(P, Q):
    """The rotation and translation that take P (n, 2) to Q."""
    p, q = P.mean(0), Q.mean(0)
    H = (P - p).T @ (Q - q)
    R = rot(np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1]))
    return R, q - R @ p


def residual(P, Q, R, t, sigma=SIGMA):
    """Squared Mahalanobis distance of Q to where P should be. Both have
    noise, so the variance is twice sigma squared."""
    return ((Q - P @ R.T - t) ** 2).sum(1) / (2 * sigma**2)


def track(P, Q, rng, tries=100):
    """The motion that most pairs agree with, and which pairs do not."""
    best = np.zeros(len(P), bool)
    for _ in range(tries):
        i = rng.choice(len(P), 2, replace=False)
        ok = residual(P, Q, *align(P[i], Q[i])) < LIMIT
        if ok.sum() > best.sum():
            best = ok
    R, t = align(P[best], Q[best])
    return R, t, residual(P, Q, R, t) > LIMIT


def track_near(P, Q, R, t, slack=0.02, rounds=5):
    """The motion of the pairs that fit a predicted motion (R, t), whose
    error moves a point by about slack metres. No vote is taken. If
    hardly any pair fits, all are flagged: do not use that motion."""
    ok = residual(P, Q, R, t, np.hypot(SIGMA, slack)) < LIMIT
    for _ in range(rounds):
        if ok.sum() < 3:
            return R, t, np.ones(len(P), bool)
        R, t = align(P[ok], Q[ok])
        ok = residual(P, Q, R, t) < LIMIT
    return R, t, ~ok


def believe(p, seen, stay=0.98, miss=0.2, false=0.05):
    """Update the probability that an object is still there. seen is what
    look() says: 1, -1, or 0 for no evidence. Between two visits the
    object stays with probability `stay`."""
    p = p * stay
    if seen == 0:
        return p
    yes, no = (1 - miss, false) if seen == 1 else (miss, 1 - false)
    return p * yes / (p * yes + (1 - p) * no)


def pairs(step, share, rng, n=100):
    """Points before and after the robot moved, both with noise. The first
    share of them also moved by step, in metres. Returns the motion too."""
    P = rng.uniform(-4, 4, (n, 2))
    mover = np.arange(n) < share * n
    R, t = rot(0.02), np.array([0.05, 0])
    Q = (P + mover[:, None] * [step, 0]) @ R.T + t
    noise = rng.normal(0, SIGMA, (2, n, 2))
    return P + noise[0], Q + noise[1], mover, R, t


def walk(speed, rng, n=40):
    """A robot rolls through the room at 1 m/s and 10 scans per second
    while a person walks across, or without a person if speed is None.
    Returns poses, ranges and what was met; the person has number 3."""
    poses = [(-2 + 0.1 * k, -1 + 0.02 * k, 0.01 * k) for k in range(n)]
    still = [(3, 2, 0.3), (-3, -2, 0.3), (-2.5, 2.5, 0.4)]
    out = []
    for k, p in enumerate(poses):
        who = [] if speed is None else [(0, -2 + speed * 0.1 * k, 0.25)]
        out.append(scan(p, still + who, rng))
    return poses, [r for r, _ in out], np.array([m for _, m in out])


def test_scan_by_hand():
    rng = np.random.default_rng(0)
    r, met = scan((1, 0, np.pi / 2), [(1, 3, 0.5)], rng, sigma=0)
    # ahead the object, left and right the walls at x = -5 and x = 5
    np.testing.assert_allclose(r[[0, 90, 180, 270]], [2.5, 6, 4, 4])
    assert met[0] == 0 and met[90] == -1


def test_look_by_hand():
    # the robot looks along +y and meets something 2 m away everywhere
    P = np.array([[0, 2], [0, 1], [0, 3], [1.4, -1.4], [2.05, 0]])
    seen = look(P, (0, 0, np.pi / 2), np.full(360, 2.0))
    assert list(seen) == [1, -1, 0, 1, 1]
    r = np.full(360, 2.0)
    r[271] = 5  # an edge beside the beam that points along +x
    assert list(look(P[4:], (0, 0, np.pi / 2), r)) == [1]
    r[269:272] = 5  # now all three beams pass
    assert list(look(P[4:], (0, 0, np.pi / 2), r)) == [-1]


def test_align_without_noise():
    P = np.random.default_rng(0).normal(size=(5, 2))
    R, t = align(P, P @ rot(2.5).T + [1, -2])
    np.testing.assert_allclose(R, rot(2.5), atol=1e-12)
    np.testing.assert_allclose(t, [1, -2], atol=1e-12)


def test_flags_against_chi_square():
    from scipy.stats import ncx2

    step, d2 = 0.05, []
    for seed in range(300):
        P, Q, mover, R, t = pairs(step, 0.5, np.random.default_rng(seed))
        d2.append(residual(P, Q, R, t) > LIMIT)
    d2 = np.array(d2)
    power = ncx2.sf(LIMIT, 2, step**2 / (2 * SIGMA**2))
    np.testing.assert_allclose(d2[:, mover].mean(), power, atol=0.01)
    np.testing.assert_allclose(d2[:, ~mover].mean(), 0.01, atol=0.003)


def test_track_finds_the_movers():
    P, Q, mover, _, _ = pairs(0.3, 0.3, np.random.default_rng(0))
    flag = track(P, Q, np.random.default_rng(0))[2]
    assert flag[mover].all() and flag[~mover].mean() < 0.05


def test_prediction_against_a_lost_vote():
    rng = np.random.default_rng(0)
    P, Q, mover, R, t = pairs(0.3, 0.6, rng)
    flag = track(P, Q, rng)[2]
    assert flag[~mover].all() and not flag[mover].all()
    # predicted 8 cm wrong, and corrected by the static points
    _, u, flag = track_near(P, Q, R, t + [0.08, 0], slack=0.03)
    assert flag[mover].all() and flag[~mover].mean() < 0.05
    np.testing.assert_allclose(u, t, atol=0.01)
    assert track_near(P, Q, R, t + [2, 0])[2].all()  # useless, and says so


def test_map_loses_the_walker():
    poses, ranges, met = walk(1.0, np.random.default_rng(0))
    gone = np.array([moved(k, poses, ranges) for k in range(40)])
    assert gone[met == 3].mean() > 0.99 and not gone[met != 3].any()


def test_belief_by_hand():
    # odds 9 to 1, times 0.8 / 0.05 for a hit, or 0.2 / 0.95 for a miss
    np.testing.assert_allclose(believe(0.9, 1, stay=1), 144 / 145)
    np.testing.assert_allclose(believe(0.9, -1, stay=1), 36 / 55)
    np.testing.assert_allclose(believe(0.9, 0), 0.882)


def main():
    from scipy.stats import ncx2

    rng = np.random.default_rng(0)
    print("tracking: movers flagged, static flagged, predicted")
    for speed, share, gap in ((0.3, 0.2, 1), (1, 0.2, 1), (1, 0.6, 1),
                              (0.3, 0.2, 10), (0.3, 0.6, 10)):
        step, flags = speed * gap / 30, []
        for _ in range(50):
            P, Q, mover, _, _ = pairs(step, share, rng)
            f = track(P, Q, rng)[2]
            flags.append((f[mover].mean(), f[~mover].mean()))
        a, b = np.mean(flags, 0)
        c = ncx2.sf(LIMIT, 2, step**2 / (2 * SIGMA**2))
        print(f"{speed} m/s, {share:.0%} move, {gap:2} frames apart: "
              f"{a:4.0%} {b:4.0%} {c:4.0%}")

    print("the same with 60%, from a predicted motion")
    for speed, gap in ((0.3, 10), (0.45, 10), (0.6, 10)):
        flags = []
        for _ in range(50):
            P, Q, mover, R, t = pairs(speed * gap / 30, 0.6, rng)
            # the prediction is off by 0.2 degrees and 1 cm
            R = rot(np.radians(0.2) * rng.normal()) @ R
            f = track_near(P, Q, R, t + rng.normal(0, 0.01, 2))[2]
            flags.append((f[mover].mean(), f[~mover].mean()))
        a, b = np.mean(flags, 0)
        print(f"{speed:4} m/s, {gap} frames apart: {a:4.0%} {b:4.0%}")

    print("map: points on the person removed, other points removed")
    for speed in (1, 0.2, 0.05, 0):
        poses, ranges, met = walk(speed, rng)
        gone = np.array([moved(k, poses, ranges) for k in range(40)])
        one = np.array([moved(k, poses, ranges, 0) for k in range(40)])
        print(f"{speed:4} m/s: {gone[met == 3].mean():4.0%} "
              f"{(gone & (met != 3)).sum():3}   with one beam: "
              f"{one[met == 3].mean():4.0%} {(one & (met != 3)).sum():3}")

    # the person who stood has left when the robot comes again
    poses, again, _ = walk(None, rng)
    votes = [[look(points(p, r), q, a) for q, a in zip(poses, again)]
             for p, r in zip(poses, ranges)]
    gone = np.sum(votes, 1) < 0
    print(f"standing person, scans of the next visit: "
          f"{gone[met == 3].mean():.0%} {(gone & (met != 3)).sum()}")

    # second visit: object 0 was taken away, a cupboard hides object 1
    first = [(3, 0, 0.3), (0, 3, 0.3), (-3, 0, 0.3)]
    second = [(0, 1.6, 0.5), (-3, 0, 0.3)]
    r, met = scan((0, 0, 0), first, rng)
    P = points((0, 0, 0), r)
    r, _ = scan((0.2, -0.1, 0), second, rng)
    seen = look(P, (0.2, -0.1, 0), r)
    print("second visit: points met, seen through, hidden")
    for m, name in enumerate(("taken away", "hidden", "still there")):
        s = seen[met == m]
        print(f"{name:12} {(s == 1).sum():3} {(s == -1).sum():3} "
              f"{(s == 0).sum():3}")

    # twelve visits: there for 4, hidden for 4, taken away for 4
    p = q = 0.9
    print("belief, with hidden as no evidence, or as a miss")
    for visit, seen in enumerate(4 * [1] + 4 * [0] + 4 * [-1], 1):
        p, q = believe(p, seen), believe(q, seen or -1)
        if visit % 2 == 0:
            print(f"visit {visit:2}, look() says {seen:2}: {p:.3f} {q:.3f}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
