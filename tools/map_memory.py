"""How the memory of a map grows along a drive: KITTI 00, with the images or scans read one at a time.

usage: python tools/map_memory.py visual|lio|lidar [FRAMES, 2000 by default]

It prints the resident memory of the process along the way, the growth over the second half, and the attributes that hold most of
the arrays. Before that the meter is checked: an array of 100 MB has to show as 100 MB, within 5."""
import gc
import sys

import numpy as np

from slamfoundry import datasets, eval as ev


def resident():
    """Resident memory of this process in MB."""
    gc.collect()
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) * 1024 / 1e6 for line in f if line.startswith("VmRSS"))


def held(o, seen):
    """Bytes of the arrays that o holds, each array counted once."""
    if id(o) in seen:
        return 0
    seen.add(id(o))
    if isinstance(o, np.ndarray):
        return held(o.base, seen) if isinstance(o.base, np.ndarray) else o.nbytes
    if isinstance(o, dict):
        o = o.values()
    elif not isinstance(o, (list, tuple, set)):
        o = vars(o).values() if hasattr(o, "__dict__") else ()
    return sum(held(v, seen) for v in o)


def system(kind):
    """(the system, a function that gives it frame k)"""
    if kind == "visual":
        import cv2
        import slamfoundry_pipelines
        from slamfoundry import camera
        from slamfoundry.system import KeyframeSLAM
        calib, folder = datasets.kitti_calib("00"), datasets.kitti_dir("00")
        slam = KeyframeSLAM(calib["P0"][:, :3], camera.stereo_from_P(calib["P0"], calib["P1"])[1], slamfoundry_pipelines._voc())
        return slam, lambda k: slam.step(*(cv2.imread(str(folder / f"image_{i}" / f"{k:06d}.png"), 0) for i in (0, 1)))
    if kind == "lio":
        from slamfoundry.lio import Odometry as Lidar
    else:
        from slamfoundry.lidar_slam import LidarSLAM as Lidar
    slam = Lidar()
    return slam, lambda k: slam.step(datasets.kitti_velodyne(k)[:, :3])


def main(kind, n=2000):
    before = resident()
    block = np.ones(100_000_000 // 8)
    shown = resident() - before
    print(f"meter: an array of 100 MB shows as {shown:.1f} MB")
    if abs(shown - 100) > 5:
        raise SystemExit("the meter is wrong, nothing was measured")
    del block
    km = ev.path_length(datasets.kitti_poses()) / 1e3
    slam, step = system(kind)
    rows, every = [], max(n // 10, 1)
    for k in range(n):
        step(k)
        if k % every == every // 2:
            rows.append((k, km[k], resident()))
            print("frame %5d  %5.2f km  %6.0f MB" % rows[-1], flush=True)
    k, d, mb = np.array(rows)[len(rows) // 2:].T
    print(f"growth over the second half: {np.polyfit(d, mb, 1)[0]:.0f} MB per km, {1000 * np.polyfit(k, mb, 1)[0]:.0f} MB per 1000 frames")
    parts = sorted(((held(v, set()) / 1e6, name) for name, v in vars(slam).items()), reverse=True)[:6]
    print("arrays held, MB:", ", ".join(f"{name} {size:.0f}" for size, name in parts))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in ("visual", "lio", "lidar"):
        raise SystemExit(__doc__)
    main(sys.argv[1], *map(int, sys.argv[2:]))
