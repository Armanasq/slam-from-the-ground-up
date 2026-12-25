"""What tells a scan that belongs to the map from one that does not? KITTI 00, the only LiDAR data here. Along a stretch of frames the map grows with the true scans.
At every fifth frame three scans are registered from the same prediction and not added to the map: the true one, one recorded more than 100 m away,
and the true one moved by 500 m. Usage: python chapters/26-lidar-3d/foreign_scans.py

Written before the run. Known answers: the moved scan matches nothing; the true one lands within 0.5 m of the ground truth's motion.
Frames 0 to 600 choose the signal and its threshold, frames 2000 to 2300 and 3000 to 3300 judge them: no foreign scan of about 100 may pass, and at
most 3 % of the true scans may be flagged. First run 2026-12-25: the iteration cap was no signal (23 of 108 true scans reach it); the share of matched
points was (true 0.529 and more, foreign 0.450 and less), and the threshold was put in the middle, 0.49, before the second part was run.
Added after it: every scan of 20 fresh starts along the sequence, because the part above skips the first 20 frames, when the map is thin."""
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
from _common import C, REF, diagnostic, plt
from slamfoundry import datasets, lio
from slamfoundry.pose import inv_T

TR = datasets.kitti_calib("00")["T_cam0_velo"]
TV = inv_T(TR) @ datasets.kitti_poses("00") @ TR
CHOOSE, JUDGE = [(0, 200), (200, 200), (400, 200)], [(2000, 300), (3000, 300)]
LIMIT = 0.49


def scan(i):
    X = datasets.kitti_velodyne(i)[:, :3].astype(float)
    r = np.linalg.norm(X, axis=1)
    return lio.kitti_vertical_correction(X[(r > 2.5) & (r < 100)])


def thin(P, od):
    m = P[lio.keep_first_per_voxel(P, od.voxel_merge)]
    return m[lio.keep_first_per_voxel(m, od.voxel_src)]


def stretch(job):
    start, n = job
    rng, od, rows = np.random.default_rng(start), lio.Odometry(lmap=lio.LocalMap(0.5, 2)), []
    for i in range(start, start + n):
        P = scan(i)
        if i - start >= 20 and (i - start) % 5 == 0:
            T0 = od.poses[-1] @ od.delta
            j = int(rng.choice(np.flatnonzero(np.linalg.norm(TV[:, :3, 3] - TV[i, :3, 3], axis=1) > 100)))
            for kind, src in enumerate((thin(P, od), thin(scan(j), od), thin(P, od) + 500)):
                T, h = lio.scan_to_map(src, od.lmap, T0)
                E = inv_T(inv_T(od.poses[-1]) @ T) @ inv_T(TV[i - 1]) @ TV[i]
                rows.append((kind, h["share"], np.linalg.norm(E[:3, 3]), h["stopped"] == "max_iter", h["stopped"] == "too_few_pairs"))
        od.step(P)
    return rows


def start(i):
    """The matched share of the 59 scans after a fresh start at frame i."""
    od = lio.Odometry(lmap=lio.LocalMap(0.5, 2))
    for k in range(i, i + 60):
        od.step(scan(k))
    return od.share[1:]


if __name__ == "__main__":
    with mp.get_context("fork").Pool(10) as pool:
        r = pool.map(stretch, CHOOSE + JUDGE, chunksize=1)
        fresh = np.array(pool.map(start, range(0, 4400, 220), chunksize=1))
    a, b = np.array(sum(r[:3], [])), np.array(sum(r[3:], []))
    v = dict(fs_limit=LIMIT)
    for tag, x in (("a", a), ("b", b)):
        true, foreign, moved = (x[x[:, 0] == k] for k in range(3))
        assert moved[:, 1].max() == 0 and moved[:, 4].all() and true[:, 2].max() < 0.5
        v |= {f"fs_{tag}_n": len(true), f"fs_{tag}_true_low": f"{true[:, 1].min():.2f}", f"fs_{tag}_for_high": f"{foreign[:, 1].max():.2f}",
              f"fs_{tag}_flagged": int((true[:, 1] < LIMIT).sum()), f"fs_{tag}_silent": int((foreign[:, 1] >= LIMIT).sum()),
              f"fs_{tag}_cap": int(true[:, 3].sum()), f"fs_{tag}_for_cm": f"{100 * np.median(foreign[:, 2]):.0f}", f"fs_{tag}_true_cm": f"{100 * np.median(true[:, 2]):.0f}",
              f"fs_{tag}_few": int(foreign[:, 4].sum())}
    late = np.flatnonzero((fresh < LIMIT).any(0))                    # which scans after the start are ever flagged
    v |= dict(fs_starts=len(fresh), fs_fresh_n=fresh.size, fs_fresh_flagged=int((fresh < LIMIT).sum()), fs_fresh_last=int(late.max()) + 1 if len(late) else 0)
    print(v)
    f, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True, sharex=True, layout="constrained")
    for x, y, name in zip(ax, (a, b), ("frames 0 to 600: the threshold is chosen", "frames 2000 to 2300, 3000 to 3300: it is judged")):
        for k, col, lab in ((0, C[0], "scan of this place"), (1, C[1], "scan from more than 100 m away")):
            s = y[y[:, 0] == k]
            x.semilogy(s[:, 1], 100 * s[:, 2], "o", ms=4, alpha=0.7, color=col, label=lab)
        x.axvline(LIMIT, color=REF, lw=1, ls="--")
        x.set(title=name, xlabel="share of the points that found a plane")
    ax[0].set_ylabel("error of the step (cm)")
    ax[0].legend(fontsize=8, loc="lower left")
    f.savefig(HERE / "figures" / "foreign-scans.png")
    diagnostic(__file__, v)
