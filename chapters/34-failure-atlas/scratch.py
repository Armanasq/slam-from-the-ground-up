"""Chapter 34 from scratch: a small 2-D SLAM, six faults put into its data,
five monitors that never see the truth, and the table of who sees what.
Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

DT = 0.1  # seconds between frames
ODOMETRY = np.array([0.05, 0.02])  # noise of speed (m/s), rate (rad/s)
SENSOR = np.array([0.05, 0.01])  # noise of range (m), bearing (rad)
GATE = 13.8  # chi-square with 2 degrees of freedom, 99.9 %
FAULTS = ["none", "50 ms late", "ranges 5 % long", "10 frames lost",
          "two labels swapped", "5 % wild ranges", "all lengths 5 % long"]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def look(x, l):
    """Range and bearing of landmark l from pose x."""
    d = l - x[:2]
    return np.array([np.hypot(*d), wrap(np.arctan2(d[1], d[0]) - x[2])])


def record(seed, late=0, sensor=SENSOR, odometry=ODOMETRY, frames=400):
    """Two laps of a wavy circle inside 8 landmarks. Returns the true
    poses and the log of the robot, one entry per frame: stamp, speed and
    turn rate since the last frame, landmark numbers, [range, bearing].
    late: the landmarks are seen this many 10 ms steps after the stamp."""
    rng = np.random.default_rng(seed)
    t = np.arange(10 * frames + late) / 100
    w = 2 * np.pi / 20 + 0.6 * np.sin(2 * np.pi * t / 7)
    h = np.r_[0, np.cumsum(w)[:-1]] / 100
    mid = h + w / 200  # the heading halfway through each step
    step = np.c_[np.cos(mid), np.sin(mid)] / 100
    path = np.c_[np.r_[[[0, 0]], np.cumsum(step, 0)[:-1]], h]
    a = np.arange(8) * np.pi / 4
    r = 5 + rng.uniform(0, 2, 8)
    L = path[:2000, :2].mean(0) + np.c_[r * np.cos(a), r * np.sin(a)]
    log = []
    for k in range(0, 10 * frames, 10):
        u = np.array([1, w[max(k - 10, 0) : k + (k == 0)].mean()])
        z = np.array([look(path[k + late], l) for l in L])
        ids = np.flatnonzero(z[:, 0] < 5)
        z = z[ids] + sensor * rng.normal(size=(len(ids), 2))
        u = u + odometry * rng.normal(size=2)
        log.append([t[k], u, ids, z])
    return path[: 10 * frames : 10], log


def align(seen, known):
    """The pose from which points seen at [range, bearing] lie at known:
    the best turn and shift, with positions as complex numbers."""
    p = known[:, 0] + 1j * known[:, 1]
    q = seen[:, 0] * np.exp(1j * seen[:, 1])
    turn = ((p - p.mean()) * (q - q.mean()).conj()).sum()
    t = p.mean() - turn / abs(turn) * q.mean()
    return np.array([t.real, t.imag, np.angle(turn)])


def slam(log, sensor=SENSOR, odometry=ODOMETRY, delay=0, relocate=False):
    """EKF-SLAM from the log alone. Returns the pose after every frame and
    one row per repeated look at a landmark: frame, landmark, innovation
    (2), whitened innovation (2), NIS. delay: seconds from the stamp to the
    look. relocate: after a gap, find the pose in the map again."""
    mu, P = np.zeros(3), np.zeros((3, 3))
    slot, before, poses, rows, lost = {}, log[0][0], [], [], False
    for k, (stamp, u, ids, z) in enumerate(log):
        dt, before = stamp - before, stamp
        mid = mu[2] + u[1] * dt / 2
        c, s = np.cos(mid), np.sin(mid)
        d = u[0] * dt
        mu[:3] += [d * c, d * s, u[1] * dt]
        F = np.eye(len(mu))
        F[0, 2], F[1, 2] = -d * s, d * c
        G = np.array([[c, 0], [s, 0], [0, 1]]) * odometry * dt
        P = F @ P @ F.T
        P[:3, :3] += G @ G.T
        lost = lost or (relocate and dt > 1.5 * DT)
        if lost:
            old = [n for n, j in enumerate(ids) if j in slot]
            if len(old) < 2:  # do not touch the map before the pose is back
                poses.append(mu[:3].copy())
                continue
            at = np.array([mu[slot[j] : slot[j] + 2] for j in ids[old]])
            mu[:3], lost = align(z[old], at), False
            P[:3], P[:, :3] = 0, 0
            P[:3, :3] = np.diag([0.3, 0.3, 0.1]) ** 2  # wide: z comes again
        for j, (r, b) in zip(ids, z):
            v = np.array([u[0] * np.cos(mu[2]), u[0] * np.sin(mu[2]), u[1]])
            x = mu[:3] + delay * v
            if j not in slot:
                c, s = np.cos(x[2] + b), np.sin(x[2] + b)
                Gx = np.array([[1, 0, -r * s], [0, 1, r * c]])
                Gz = np.array([[c, -r * s], [s, r * c]]) * sensor
                row = Gx @ P[:3]
                corner = row[:, :3] @ Gx.T + Gz @ Gz.T
                P = np.block([[P, row.T], [row, corner]])
                slot[j] = len(mu)
                mu = np.r_[mu, x[0] + r * c, x[1] + r * s]
                continue
            i = slot[j]
            zhat = look(x, mu[i : i + 2])
            dx, dy = (mu[i : i + 2] - x[:2]) / zhat[0]
            H = np.zeros((2, len(mu)))
            H[:, :3] = [[-dx, -dy, 0], [dy / zhat[0], -dx / zhat[0], -1]]
            H[:, i : i + 2] = -H[:, :2]
            S = H @ P @ H.T + np.diag(sensor**2)
            nu = np.array([r, b]) - zhat
            nu[1] = wrap(nu[1])
            white = np.linalg.solve(np.linalg.cholesky(S), nu)
            rows.append([k, j, *nu, *white, white @ white])
            if white @ white < GATE:
                K = np.linalg.solve(S, H @ P).T
                mu = mu + K @ nu
                P = P - K @ H @ P
                P = (P + P.T) / 2
        poses.append(mu[:3].copy())
    return np.array(poses), np.array(rows)


def faulty(fault, seed):
    """The truth, and a log with one fault in it."""
    path, log = record(seed, late=5 if fault == "50 ms late" else 0)
    rng = np.random.default_rng(1000 + seed)
    if fault == "10 frames lost":
        k = rng.integers(100, 290)
        del log[k : k + 10]
    if fault == "two labels swapped":
        k = rng.integers(100, 290)
        a = log[k][2][0]
        b = (a + 1) % 8
        for frame in log[k : k + 10]:
            ids = frame[2]
            frame[2] = np.where(ids == a, b, np.where(ids == b, a, ids))
    for frame in log:
        if fault in ("ranges 5 % long", "all lengths 5 % long"):
            frame[3][:, 0] *= 1.05
        if fault == "all lengths 5 % long":
            frame[1][0] *= 1.05
        if fault == "5 % wild ranges":
            wild = rng.random(len(frame[2])) < 0.05
            frame[3][wild, 0] = rng.uniform(0.5, 5, wild.sum())
    return path, log


def lag_correlation(rows):
    """Correlation of the whitened innovations of a landmark with those of
    the same landmark one frame later: zero if the filter is right."""
    r = rows[np.lexsort((rows[:, 0], rows[:, 1]))]
    r = r[r[:, 6] < GATE]
    next_ = (np.diff(r[:, 1]) == 0) & (np.diff(r[:, 0]) == 1)
    a, b = r[:-1][next_, 4:6], r[1:][next_, 4:6]
    return (a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum())


def offset(rows, rates):
    """Seconds by which the landmarks were seen after their stamp: turning
    on for d seconds lowers every bearing by rate * d."""
    ok = rows[:, 6] < GATE
    w = rates[rows[ok, 0].astype(int)]
    w = w - w.mean()
    return -(w @ rows[ok, 3]) / (w @ w)


def monitors(rows, log):
    """Five numbers that need no truth: longest gap between stamps in
    frames, share of rejected looks in %, mean NIS of the others, their
    correlation from frame to frame, apparent delay in ms."""
    kept = rows[:, 6] < GATE
    gap = np.diff([frame[0] for frame in log]).max() / DT
    delay = offset(rows, np.array([frame[1][1] for frame in log]))
    return np.array([gap, 100 * np.mean(~kept), rows[kept, 6].mean(),
                     lag_correlation(rows), 1000 * delay])


def test_without_noise_the_truth_comes_out():
    path, log = record(0, 0, 0 * SENSOR, 0 * ODOMETRY)
    poses, rows = slam(log)
    # the rate changes inside a frame, which slam() ignores: 0.07 mm per
    # frame, in the same direction for half a wave, 35 frames
    np.testing.assert_allclose(poses, path, atol=3e-3)
    assert rows[:, 6].max() < 0.01


def test_second_look_by_hand():
    # one metre with bad odometry, then two looks from the same place: they
    # differ by the noise of two looks, however lost the robot is
    go, none = np.array([1.0, 0]), np.zeros((0, 2))
    log = [[0, go, [], none], [1, go, [7], np.array([[4.0, 0]])],
           [1, go, [7], np.array([[4.1, 0.02]])]]
    nis = slam(log, odometry=np.array([0.3, 0.1]))[1][0, 6]
    assert np.isclose(nis, 0.1**2 / (2 * 0.05**2) + 0.02**2 / (2 * 0.01**2))


def test_nis_of_clean_runs():
    from scipy.stats import chi2

    nis = np.concatenate([slam(record(s)[1])[1][:, 6] for s in range(3)])
    n = len(nis)
    lo, hi = chi2.ppf([0.0005, 0.9995], 2 * n) / n
    assert lo < nis.mean() < hi


def test_delay_by_hand():
    # 10 ms late, turning 0.5 rad/s faster than the mean: 5 mrad low
    rows = np.zeros((2, 7))
    rows[:, 0], rows[:, 3] = [0, 1], [-0.005, 0.005]
    assert np.isclose(offset(rows, np.array([1.5, 0.5])), 0.01)


def test_correlation_of_a_known_series():
    rng = np.random.default_rng(0)
    e = rng.normal(size=(20000, 2))
    for k in range(1, len(e)):
        e[k] = 0.5 * e[k - 1] + np.sqrt(0.75) * e[k]
    rows = np.zeros((20000, 7))
    rows[:, 0], rows[:, 4:6] = np.arange(20000), e
    assert abs(lag_correlation(rows) - 0.5) < 0.02
    # two landmarks taking turns: now the same one comes back after two
    rows[:, 0], rows[:, 1] = np.arange(20000) // 2, np.arange(20000) % 2
    assert abs(lag_correlation(rows) - 0.25) < 0.02


def test_a_wrong_ruler_is_invisible():
    log = record(1)[1]
    poses, rows = slam(log)
    big = [[t, u * [1.05, 1], i, z * [1.05, 1]] for t, u, i, z in log]
    ruler = np.array([1.05, 1])
    poses2, rows2 = slam(big, SENSOR * ruler, ODOMETRY * ruler)
    np.testing.assert_allclose(rows2[:, 4:], rows[:, 4:], atol=1e-8)
    np.testing.assert_allclose(poses2, poses * [1.05, 1.05, 1], atol=1e-9)


def find_delay(log):
    """The delay with the smallest NIS: a parabola through three runs."""
    tried = np.array([0, 0.04, 0.08])
    nis = [np.median(slam(log, delay=d)[1][:, 6]) for d in tried]
    a, b, _ = np.polyfit(tried, nis, 2)
    return -b / (2 * a)


def error(poses, path, log):
    """RMS position error in cm."""
    k = np.round([frame[0] / DT for frame in log]).astype(int)
    e = (poses - path[k])[:, :2]
    return 100 * np.sqrt((e**2).sum(1).mean())


def test_align_by_hand():
    # from (1, 2), facing +y: 3 m ahead is (1, 5), 2 m to the left (-1, 2)
    seen = np.array([[3, 0], [2, np.pi / 2]])
    pose = align(seen, np.array([[1.0, 5], [-1, 2]]))
    np.testing.assert_allclose(pose, [1, 2, np.pi / 2], atol=1e-12)


def main():
    clean = []
    for seed in range(100, 112):
        log = record(seed)[1]
        clean.append(monitors(slam(log)[1], log))
    mean, sd = np.mean(clean, 0), np.std(clean, 0, ddof=1)
    sd[0] = 0.1  # clean stamps never vary, but a clock may jitter
    print("median of 4 runs; (n) = the monitor gave an alarm in n of them")
    names = ["gap", "rejected %", "NIS", "corr.", "delay ms", "true error"]
    print(f"{'':20s}", *(f"{name:>10s}" for name in names))
    for fault in FAULTS:
        values, errors = [], []
        for seed in range(4):
            path, log = faulty(fault, seed)
            poses, rows = slam(log)
            values.append(monitors(rows, log))
            errors.append(error(poses, path, log))
        alarms = np.sum(np.abs(values - mean) > 4 * sd, 0)
        cells = [f"{v:6.2f} ({n})" if n else f"{v:6.2f}    "
                 for v, n in zip(np.median(values, 0), alarms)]
        print(f"{fault:20s}", *cells, f"{np.median(errors):7.1f} cm")
    print("repairs, median error of the same 4 runs: before, after")
    pairs = {"10 frames lost, relocated": [], "50 ms late, delay found": [],
             "all lengths 5 % long, one known": []}
    delays = []
    for seed in range(4):
        path, log = faulty("10 frames lost", seed)
        pairs["10 frames lost, relocated"].append(
            [error(slam(log, relocate=r)[0], path, log) for r in (0, 1)])
        path, log = faulty("50 ms late", seed)
        delays.append(find_delay(log))
        both = [slam(log, delay=d)[0] for d in (0, delays[-1])]
        pairs["50 ms late, delay found"].append(
            [error(p, path, log) for p in both])
        path, log = faulty("all lengths 5 % long", seed)
        poses = slam(log)[0]
        # the distance from the start to frame 70, from a tape measure
        true, ours = (np.hypot(*p[70, :2]) for p in (path, poses))
        pairs["all lengths 5 % long, one known"].append(
            [error(p, path, log) for p in (poses, poses * true / ours)])
    for name, e in pairs.items():
        before, after = np.median(e, 0)
        print(f"{name:32s} {before:5.1f} {after:5.1f} cm")
    print("delays found, ms:", *(f"{1000 * d:.0f}" for d in delays))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
