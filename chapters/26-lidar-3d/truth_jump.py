"""An IMU made from a ground truth that jumps. The filter LIO, started at frame 2120 of KITTI 00, ends 32 m from the ground truth, plain
odometry 1 m. Is it the filter or the IMU?

Written before the run: (1) with an IMU made from the path of plain odometry, everything else equal, the filter stays within 1 m of that path;
(2) at the scan where the matches begin to fall, the ground truth disagrees with the LiDAR; and the stereo camera (chapter 10), which shares no
measurement with either, sides with the LiDAR. Then Odometry's limit for a lost scan, 0.49, on ten stretches not looked at before: no scan from elsewhere
passes, at most 3 % of the right ones are flagged.

Run: python chapters/26-lidar-3d/truth_jump.py      (about 40 s on 12 cores; KITTI 00 images and scans needed)
"""
import sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import diagnostic
from slamfoundry import datasets, lie, lio, vo
from slamfoundry.lio import iekf_update, keep_first_per_voxel, p2pl_rows

N, A, FRESH = 60, 2120, [1000, 1060, 1120, 1180, 1240, 4000, 4060, 4120, 4180, 4240]
DENS = (1.7e-4, 2e-3, 2e-5, 3e-3)                              # the ADIS16448 of EuRoC, as in validate.py
G0, TIMES, TR = np.asarray(datasets.kitti_poses()), np.asarray(datasets.kitti_times()), datasets.kitti_calib()["T_cam0_velo"]
rel = lambda T: np.linalg.inv(T[:-1]) @ T[1:]
end = lambda X, Y: float(np.linalg.norm(X[-1][:3, 3] - Y[-1][:3, 3]))


def scan(i):
    X = datasets.kitti_velodyne(i)[:, :3].astype(float)
    r = np.linalg.norm(X, axis=1)
    return lio.kitti_vertical_correction(X[(r > 2.5) & (r < 100)])


def fly(path, s0):
    """The filter with an IMU made from `path`, and the shares of 15 scans from more than 150 m away, each offered as the next scan."""
    G = G0[s0:s0 + N]
    g = TR[:3, :3].T @ (G[0][:3, :3].T @ np.array([0, 9.81, 0]))
    _, gyro, acc, dt, _, _ = lio.synthetic_imu(TIMES[s0:s0 + N], path, 10, g, DENS, np.random.default_rng(s0))
    d = float(np.median(dt))
    Q = np.diag(np.r_[[DENS[0]**2 / d] * 3, [DENS[1]**2 / d] * 3, [DENS[2]**2 * d] * 3, [DENS[3]**2 * d] * 3])
    f = lio.LIO(g, Q, np.diag(np.r_[[1e-8] * 6, [100.0] * 3, [1e-4] * 3, [1e-2] * 3]), lmap=lio.LocalMap(0.5, 2))
    for i in range(N):
        f.step(scan(s0 + i), *(() if i == 0 else (gyro[i - 1], acc[i - 1], d)))
    foreign = []
    for j in [j for j in np.random.default_rng(1000 + s0).permutation(len(G0))
              if np.linalg.norm(G0[j, :3, 3] - G[:, :3, 3], axis=1).min() > 150][:15]:
        m = scan(j)
        m = m[keep_first_per_voxel(m, 0.5)]
        src, n = m[keep_first_per_voxel(m, 1.5)], [0]

        def rows(x):
            z, H, w = p2pl_rows(src @ x[0].T + x[1], src, x[0], f.lmap, 1.0)
            n[0] = len(z)
            return z, H, f.sigma**2 / w
        iekf_update(f.x, f.P, rows)
        foreign.append(n[0] / len(src))
    return np.array(f.poses), f.share[1:], foreign, np.linalg.norm(acc, axis=2).max(1)


def go(s0):
    truth = np.linalg.inv(TR) @ np.linalg.inv(G0[s0]) @ G0[s0:s0 + N] @ TR
    od = lio.Odometry(lmap=lio.LocalMap(0.5, 2))
    for i in range(N):
        od.step(scan(s0 + i))
    return s0, truth, np.array(od.poses), fly(np.array(od.poses), s0), fly(truth, s0) if s0 == A else None


if __name__ == "__main__":
    with get_context("spawn").Pool(11) as p:
        R = p.map(go, [A, *FRESH], chunksize=1)
    _, truth, plain, own, bad = R[0]
    cal = datasets.kitti_calib()
    K, b = cal["P0"][:, :3], -cal["P1"][0, 3] / cal["P1"][0, 0]
    grey = lambda i, cam: (datasets.kitti_image(i, cam) * 255).round().astype(np.uint8)
    cam = np.asarray(vo.stereo_vo([(grey(i, 0), grey(i, 1)) for i in range(A, A + 20)], K, b)[0])
    cam = np.linalg.inv(TR) @ cam @ TR                           # the LiDAR's motion, seen by the camera
    apart = lambda X, Y: np.array([(1e3 * np.linalg.norm(d[:3, 3]), np.degrees(np.linalg.norm(lie.log_so3(d[:3, :3]))))
                                   for d in np.linalg.inv(rel(X[:20])) @ rel(Y[:20])])
    tl, tc, cl = apart(truth, plain), apart(truth, cam), apart(cam, plain)
    k = int(tl[:, 0].argmax())
    print("scan  truth-LiDAR mm, deg   truth-camera   camera-LiDAR   share of the filter")
    for i in range(19):
        print(f"{A + i + 1}  " + "  ".join(f"{x[i, 0]:5.0f} {x[i, 1]:.2f}" for x in (tl, tc, cl)) + f"   {bad[1][i]:.2f}")
    right, foreign = (np.concatenate([r[3][j] for r in R[1:]]) for j in (1, 2))
    v = {"tj_from": A + k, "tj_to": A + k + 1, "tj_mm": f"{tl[k, 0]:.0f}", "tj_deg": f"{tl[k, 1]:.2f}", "tj_cam_mm": f"{tc[k, 0]:.0f}",
         "tj_camlidar_mm": f"{cl[k, 0]:.0f}", "tj_acc": f"{bad[3].max():.0f}", "tj_filter_m": f"{end(bad[0], truth):.0f}",
         "tj_plain_m": f"{end(plain, truth):.1f}", "tj_own_m": f"{end(own[0], plain):.2f}", "tj_share_min": f"{min(bad[1]):.2f}",
         "tj_right_n": len(right), "tj_flagged": int((right < 0.49).sum()), "tj_foreign_n": len(foreign),
         "tj_silent": int((foreign >= 0.49).sum()), "tj_foreign_high": f"{foreign.max():.3f}"}
    print(v)
    print("1 filter with its own IMU within 1 m:", end(own[0], plain) < 1, "| 2 camera sides with the LiDAR:", cl[k, 0] < 0.5 * tl[k, 0],
          "| 3 limit:", (foreign < 0.49).all() and (right < 0.49).mean() <= 0.03)
    diagnostic(__file__, v)
