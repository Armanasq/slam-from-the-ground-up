"""Why every odometry leaves the ground truth of KITTI 00 within its first frames: the speed of the car in the ground
truth, from the stereo camera (chapter 10) and from the LiDAR (this chapter). Camera and LiDAR share no measurement, so
where they agree with each other and not with the ground truth, the ground truth is the one in error.

Run: python chapters/26-lidar-3d/gt_start.py      (about 20 s; KITTI 00 images and scans needed)
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import diagnostic
from slamfoundry import datasets, lio, vo

N = 31
cal = datasets.kitti_calib()
K, b = cal["P0"][:, :3], -cal["P1"][0, 3] / cal["P1"][0, 0]
assert abs(b - 0.537) < 1e-3                                   # the baseline of the KITTI rig
grey = lambda i, cam: (datasets.kitti_image(i, cam) * 255).round().astype(np.uint8)
stereo = vo.stereo_vo([(grey(i, 0), grey(i, 1)) for i in range(N)], K, b)[0]
od = lio.Odometry(max_dist=1.0, lmap=lio.LocalMap(0.5, 2))
for i in range(N):
    od.step(lio.kitti_vertical_correction(datasets.kitti_velodyne(i)[:, :3].astype(float)))
step = {n: np.linalg.norm(np.diff(np.asarray(T)[:, :3, 3], axis=0), axis=1)
        for n, T in (("truth", datasets.kitti_poses()[:N]), ("stereo", stereo), ("lidar", od.poses))}
for a in range(0, N - 1, 5):
    print(f"steps {a:2d} to {a + 5:2d}  " + "  ".join(f"{n} {v[a:a + 5].mean():.3f} m" for n, v in step.items()))
v = {f"gs_{n}_first5_m": f"{s[:5].mean():.2f}" for n, s in step.items()}
v |= {f"gs_{n}_last5_m": f"{s[-5:].mean():.2f}" for n, s in step.items()}
v["gs_excess15_m"] = f"{(step['truth'] - step['lidar'])[:15].sum():.1f}"
v["gs_excess15_stereo_m"] = f"{(step['truth'] - step['stereo'])[:15].sum():.1f}"
print(v)
diagnostic(__file__, v)
