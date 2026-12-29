"""A covered sensor on KITTI 00: how often does lio.Odometry find its map again? At 40 places the map grows over 20 scans, then K scans show
only points 0.5 m around the sensor while the car drives on, then come 10 good ones. The reference is the same odometry with nothing covered.
Recovered: at most 0.5 m and 1 degree from the reference at the last scan. Usage: python chapters/26-lidar-3d/blocked_scans.py

Three versions of the first good scan: matched at 1 m as any other scan; coarse to fine (5, 2, 1 m), the correction taken for the speed; coarse to
fine, the last measured speed kept (the library until 28 December 2026). The fourth is the library now: a scan whose share is low stays out of the map too, up to three in a row.
Known answers: K = 0 gives the reference to the last bit, and no covered scan enters the map.
Written before the run on these places (27 December 2026): recovered at least 38, 34 and 26 of 40 after 5, 10 and 20 covered scans, and every place that is
not recovered has its first good scan flagged. The rule was built on 40 other places; its first form failed this test on a second 40 (ledger).

The same with lio.LIO, whose IMU runs on while the sensor is covered. The IMU is synthetic, made from the odometry's own path with the noise of
truth_jump.py; the reference is the filter with nothing covered. Written before: recovered at 36 of 40 or more after 40 scans.

Scans from elsewhere, 28 December 2026: 1, 3 and 10 scans recorded more than 150 m away in place of the covered ones, third and fourth version. Written before the run on these places, after
trials on 80 others: the fourth recovers at least as many places as the third after every number of covered scans, and at least 36 and 32 of 40 after 1 and 3 scans from elsewhere. That
was for ten scans refused in a row and passed, but ten cost a fast car its map (ledger). With three it FAILS at the last bar: 30 of 40 after 3 scans from elsewhere. With a new map after
three refusals, on the same places, so no new test: 35 (29 December 2026)."""
import copy
import multiprocessing as mp

import numpy as np
from foreign_scans import C, HERE, REF, TV, diagnostic, inv_T, lio, plt, scan, thin
from slamfoundry.lie import log_so3
from truth_jump import DENS, G0, TIMES, TR

WARM, AFTER, GAPS, LIMIT = 20, 10, (0, 5, 10, 20, 40), 0.49
PLACES = np.sort(np.random.default_rng(9).choice(4541 - WARM - max(GAPS) - AFTER, 40, replace=False)).tolist()
WAYS = ("matched at 1 m", "coarse to fine, correction taken for speed", "coarse to fine, last speed kept", "and low shares kept out of the map")
ELSEWHERE = (1, 3, 10)


def covered(seed):
    d = np.random.default_rng(seed).normal(size=(4000, 3))
    return 0.5 * d / np.linalg.norm(d, axis=1)[:, None]


def right(A, B):
    D = inv_T(A) @ B
    return np.linalg.norm(D[:3, 3]) <= 0.5 and np.degrees(np.linalg.norm(log_so3(D[:3, :3]))) <= 1


def as_before(od, way):
    """Ways 0 to 2 are the library before 28 December 2026: every scan that could be registered went into the map, whatever its share."""
    if way < 3:
        od._belongs = lambda share, good=None: share > 0


def with_imu(scans, p, path):
    """The rows of place() for lio.LIO; the last number is the distance (m) of the last blind pose from the reference."""
    g = TR[:3, :3].T @ (G0[p, :3, :3].T @ np.array([0, 9.81, 0]))
    _, gyro, acc, dt, _, _ = lio.synthetic_imu(TIMES[p:p + len(scans)], path, 10, g, DENS, np.random.default_rng(p))
    d = float(np.median(dt))
    Q = np.diag(np.r_[[DENS[0]**2 / d] * 3, [DENS[1]**2 / d] * 3, [DENS[2]**2 * d] * 3, [DENS[3]**2 * d] * 3])
    f = lio.LIO(g, Q, np.diag(np.r_[[1e-8] * 6, [100.0] * 3, [1e-4] * 3, [1e-2] * 3]), lmap=lio.LocalMap(0.5, 2))
    feed, rows = lambda f, i, P: f.step(P, *(() if i == 0 else (gyro[i - 1], acc[i - 1], d))), []
    for i in range(WARM):
        feed(f, i, scans[i])
    warm = copy.deepcopy(f)
    for i in range(WARM, len(scans)):
        feed(f, i, scans[i])
    for K in GAPS:
        o, first = copy.deepcopy(warm), WARM + K
        for k in range(K):
            feed(o, WARM + k, covered(k))
        blind = np.linalg.norm(o.poses[-1][:3, 3] - f.poses[first - 1][:3, 3])
        for i in range(first, first + AFTER):
            feed(o, i, scans[i])
        if K == 0:
            assert np.array_equal(o.poses, f.poses[:first + AFTER])
        rows.append((K, len(WAYS), right(f.poses[first + AFTER - 1], o.poses[-1]), o.share[first], blind))
    return rows


def place(p):
    """Rows (K, way, recovered, share of the first good scan, share of the same scan registered from the reference's pose)."""
    scans = [scan(p + i) for i in range(WARM + max(GAPS) + AFTER)]
    od, rows = lio.Odometry(lmap=lio.LocalMap(0.5, 2)), []
    for P in scans[:WARM]:
        od.step(P)
    warm = copy.deepcopy(od)
    for P in scans[WARM:]:
        od.step(P)
    for K in GAPS:
        blind = copy.deepcopy(warm)
        for k in range(K):
            blind.step(covered(k))
        assert len(blind.lmap.P) == len(warm.lmap.P)
        first, last = WARM + K, WARM + K + AFTER - 1
        best = lio.scan_to_map(thin(scans[first], blind), blind.lmap, od.poses[first])[1]["share"]
        for way in range(len(WAYS)):
            o = copy.deepcopy(blind)
            o.blind = o.blind and way > 0
            as_before(o, way)
            for i in range(first, last + 1):
                o.step(scans[i])
                if K and i == first and way == 1:
                    o.delta = inv_T(o.poses[-2]) @ o.poses[-1]
            if K == 0:
                assert np.array_equal(o.poses, od.poses[:last + 1])
            rows.append((K, way, right(od.poses[last], o.poses[-1]), o.share[first], best))
    far = np.random.default_rng(p).choice(np.flatnonzero(np.linalg.norm(TV[:, :3, 3] - TV[p, :3, 3], axis=1) > 150), max(ELSEWHERE))
    for K in ELSEWHERE:
        for way in (2, 3):
            o = copy.deepcopy(warm)
            as_before(o, way)
            for P in [scan(j) for j in far[:K]] + scans[WARM + K:WARM + K + AFTER]:
                o.step(P)
            rows.append((-K, way, right(od.poses[WARM + K + AFTER - 1], o.poses[-1]), o.share[WARM + K], 0.0))
    return rows + with_imu(scans, p, np.array(od.poses))


if __name__ == "__main__":
    with mp.get_context("fork").Pool(min(20, max(1, mp.cpu_count() - 2))) as pool:
        r = np.array(sum(pool.map(place, PLACES, chunksize=1), []))
    n = lambda K, way: int(r[(r[:, 0] == K) & (r[:, 1] == way), 2].sum())
    v = dict(bs_n=len(PLACES)) | {f"bs_{t}_{K}": n(K, way) for way, t in enumerate(("plain", "speed", "kept", "out", "imu")) for K in GAPS}
    v |= {f"bs_far_{t}_{K}": n(-K, way) for way, t in ((2, "kept"), (3, "out")) for K in ELSEWHERE}
    ours = r[(r[:, 1] == 3) & (r[:, 0] >= 0)]
    wrong, found = ours[ours[:, 2] == 0], ours[(ours[:, 2] == 1) & (ours[:, 0] >= 20)]
    v |= dict(bs_silent=int((wrong[:, 3] >= LIMIT).sum()), bs_wrong_high=f"{wrong[:, 3].max():.2f}", bs_right_low=f"{found[:, 3].min():.2f}",
              bs_best_low=f"{ours[ours[:, 0] == 40, 4].min():.2f}", bs_best_mid=f"{np.median(ours[ours[:, 0] == 40, 4]):.2f}")
    v["bs_imu_blind"] = f"{r[(r[:, 1] == len(WAYS)) & (r[:, 0] == 40), 4].max():.1f}"
    v["bs_pass"] = bool(v["bs_kept_5"] >= 38 and v["bs_kept_10"] >= 34 and v["bs_kept_20"] >= 26 and v["bs_silent"] == 0
                        and v["bs_imu_40"] >= 36 and all(v[f"bs_out_{K}"] >= v[f"bs_kept_{K}"] for K in GAPS) and v["bs_far_out_1"] >= 36 and v["bs_far_out_3"] >= 32)
    print(v)
    f, ax = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for way, (name, mark) in enumerate(zip((*WAYS, "with an IMU (lio.LIO)"), "os^vD")):
        ax[0].plot(GAPS, [n(K, way) for K in GAPS], mark + "-", color=(*C, REF)[way], label=name)
    ax[0].set(xlabel="covered scans (10 per second)", ylabel=f"found the map again, of {len(PLACES)}", ylim=(0, 42), xticks=GAPS)
    ax[0].legend(fontsize=8, loc="lower left")
    for ok, col, lab, dx in ((1, C[0], "found the map again", -0.8), (0, C[1], "did not", 0.8)):
        s = ours[ours[:, 2] == ok]
        ax[1].plot(s[:, 0] + dx, s[:, 3], "o", ms=4, alpha=0.6, color=col, label=lab)
    ax[1].axhline(LIMIT, color=REF, lw=1, ls="--")
    ax[1].set(xlabel="covered scans", ylabel="share of the first good scan", xticks=GAPS)
    ax[1].legend(fontsize=8, loc="lower left")
    f.savefig(HERE / "figures" / "blocked-scans.png")
    diagnostic(__file__, v)
