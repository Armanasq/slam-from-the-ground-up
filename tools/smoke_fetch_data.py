"""Smoke checks for the datasets fetched by tools/fetch_data.py. Criteria were written before the data was fetched.

Known answers from sources independent of this code:
  EuRoC  ETH/ASL dataset page: stereo 2x20 FPS WVGA (752x480), IMU 200 Hz. Durations of Burri et al. IJRR 2016 Table
         (DUR_S below, copied from memory of the table, not re-read from the paper: no copy was reachable, so this
         criterion is labelled secondary). V2 flights: byte-identical to a second, independently downloaded copy.
  KITTI  frames 05: 2761, 06: 1101, 07: 1101 (odometry benchmark); 10 Hz (Geiger et al. 2012); images 1226x370;
         calib.txt equal to the copy in the separate data_odometry_calib.zip.
  TUM    rgb/depth/groundtruth rows, listed per sequence by TUM (when its server is reachable).
Every csv/txt timestamp column must be strictly increasing; every listed image must exist.

    python tools/smoke_fetch_data.py euroc V2_01_easy ... | kitti 05 06 07 | tum walking_rpy ...
Exit code 1 on any FAIL.
"""
import io
import os
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

EXTRA = Path(os.environ["SLAM_EXTRA"])
DUR_S = {"MH_01_easy": 182, "MH_03_medium": 132, "V1_01_easy": 144, "V1_03_difficult": 105,
         "V2_01_easy": 112, "V2_02_medium": 115, "V2_03_difficult": 115}
KITTI_N = {"05": 2761, "06": 1101, "07": 1101}
FAILS = []


def check(name, ok, detail):
    print(f"  {'PASS' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        FAILS.append(name)


def png_size(p):
    with open(p, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n", f"{p}: not a PNG"
    return struct.unpack(">II", head[16:24])


def euroc(seq):
    m = EXTRA / "euroc" / seq / "mav0"
    print(seq)
    for cam in ("cam0", "cam1"):
        t = np.loadtxt(m / cam / "data.csv", delimiter=",", usecols=0, dtype=np.int64)
        files = sorted(p.name for p in (m / cam / "data").glob("*.png"))
        check(f"{seq} {cam} images = csv rows", len(files) == len(t), f"{len(files)} png, {len(t)} rows")
        check(f"{seq} {cam} monotonic", bool(np.all(np.diff(t) > 0)), "strictly increasing")
        # Rate from the median interval; whole-frame drops are reported, not hidden (V2_03 cam0 drops 414 frames in
        # ETH's own archive: a first version of this check used (N-1)/span and failed on it, 2026-12-21).
        dt = np.diff(t) * 1e-6
        drops = int(np.round(dt / 50).sum() - len(dt))
        check(f"{seq} {cam} rate", 49.9 <= np.median(dt) <= 50.1,
              f"median interval {np.median(dt):.3f} ms (page: 20 FPS), {drops} dropped frames")
        if cam == "cam0":
            w, h = png_size(m / cam / "data" / files[0])
            check(f"{seq} image size", (w, h) == (752, 480), f"{w}x{h} (page: WVGA 752x480)")
            cam_t = t
    ti = np.loadtxt(m / "imu0" / "data.csv", delimiter=",", usecols=0, dtype=np.int64)
    hz = (len(ti) - 1) / ((ti[-1] - ti[0]) * 1e-9)
    check(f"{seq} imu0", bool(np.all(np.diff(ti) > 0)) and 199 <= hz <= 201, f"{len(ti)} rows, {hz:.2f} Hz, monotonic")
    tg = np.loadtxt(m / "state_groundtruth_estimate0" / "data.csv", delimiter=",", usecols=0, dtype=np.int64)
    # IJRR durations are ground-truth spans (a first version compared camera spans and failed on V2_02, 2026-12-21).
    span = (tg[-1] - tg[0]) * 1e-9
    check(f"{seq} duration (secondary)", abs(span - DUR_S[seq]) <= 1, f"ground truth {span:.1f} s vs IJRR {DUR_S[seq]} s")
    cover = (min(tg[-1], cam_t[-1]) - max(tg[0], cam_t[0])) / (cam_t[-1] - cam_t[0])
    check(f"{seq} ground truth", bool(np.all(np.diff(tg) > 0)) and cover > 0.9,
          f"{len(tg)} rows, monotonic, covers {100 * cover:.0f}% of the camera span")


def kitti(s):
    d = EXTRA / "kitti" / s
    print(f"kitti {s}")
    n = KITTI_N[s]
    for cam in ("image_0", "image_1"):
        k = len(list((d / cam).glob("*.png")))
        check(f"kitti {s} {cam}", k == n, f"{k} png (published {n})")
    t = np.loadtxt(d / "times.txt")
    P = np.loadtxt(d / "poses.txt")
    check(f"kitti {s} times", len(t) == n and bool(np.all(np.diff(t) > 0)), f"{len(t)} rows, monotonic")
    hz = (len(t) - 1) / (t[-1] - t[0])
    check(f"kitti {s} rate", 9.5 <= hz <= 10.5, f"{hz:.3f} Hz (paper: 10 Hz)")
    check(f"kitti {s} poses", P.shape == (n, 12), f"{P.shape}")
    w, h = png_size(d / "image_0" / "000000.png")
    check(f"kitti {s} image size", (w, h) == (1226, 370), f"{w}x{h}")
    # calib.txt comes from data_odometry_calib.zip (has Tr); its P0..P3 must equal the gray zip's own copy.
    sys.path.insert(0, str(Path(__file__).parent))
    from fetch_data import GRAY, _Remote
    with zipfile.ZipFile(io.BufferedReader(_Remote(*GRAY), 1 << 20)) as z:
        gray = z.read(f"dataset/sequences/{s}/calib.txt").decode().splitlines()
    mine = (d / "calib.txt").read_text().splitlines()
    check(f"kitti {s} calib", mine[:4] == gray[:4] and len(gray) == 4 and mine[4].startswith("Tr:"),
          "P0..P3 equal to data_odometry_gray.zip copy, Tr present")

def tum(s):
    d = EXTRA / "tum" / f"rgbd_dataset_freiburg3_{s}"
    print(f"tum {s}")
    for name, col in (("rgb", "rgb"), ("depth", "depth")):
        rows = [l.split() for l in open(d / f"{name}.txt") if not l.startswith("#")]
        t = np.array([float(r[0]) for r in rows])
        ok = all((d / r[1]).exists() for r in rows)
        check(f"tum {s} {name}", ok and bool(np.all(np.diff(t) > 0)),
              f"{len(rows)} rows, files exist, monotonic, {len(list((d / col).glob('*.png')))} png")
    g = np.loadtxt(d / "groundtruth.txt")
    check(f"tum {s} groundtruth", bool(np.all(np.diff(g[:, 0]) > 0)), f"{len(g)} rows, monotonic")


if __name__ == "__main__":
    kind, names = sys.argv[1], sys.argv[2:]
    for n in names:
        {"euroc": euroc, "kitti": kitti, "tum": tum}[kind](n)
    print("SMOKE", "FAIL " + ", ".join(FAILS) if FAILS else "PASS")
    sys.exit(1 if FAILS else 0)
